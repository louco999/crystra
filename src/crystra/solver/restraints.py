"""Geometric restraints, atomic interactions, penalty evaluation, and bond-length reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import functools
import math
import re
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site
from crystra.inp._vm_bridge import get_native_vm as _get_native_vm
from crystra.inp.ast_nodes import (
    AstNode,
    DirectiveNode,
    InpDocument,
    ParamDef,
    RestraintNode,
    RigidNode,
    SiteNode,
    StrNode,
)
from crystra.inp.expr import EvalContext, ExprEvalError, ExprNode, compile_fast_scalar_eval
from crystra.solver.errors_svd import make_error_callback
from crystra.solver.problem import (
    ActiveParamSpec,
    OptimizationProblem,
    ParamResult,
    SolveResult,
    SolverError,
    build_scoped_eval_context,
)
from crystra.solver.rigid_body import PhaseRigidCoordinator


class RestraintError(SolverError):
    """Base error for restraint, atomic-interaction, or bond-length failures."""


_INT_RE = re.compile(r"^[+-]?\d+$")
_CELL_KEYS: tuple[str, ...] = ("a", "b", "c", "al", "be", "ga")


@dataclass(frozen=True)
class SiteRef:
    """Reference to an atomic site with optional 0-based symmetry op and cell shift."""

    label: str
    sym_op_idx: int = 0
    cell_shift: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class GeometricRestraintSpec:
    """Specification for `sites_distance`, `sites_angle`, `sites_flatten`, or `sites_geometry`."""

    name: str
    kind: Literal["sites_distance", "sites_angle", "sites_flatten", "sites_geometry"]
    phase_idx: int
    sites: tuple[SiteRef, ...]
    tol_expr: ExprNode | ParamDef | float | None = None
    scope_node: AstNode | None = None


@dataclass(frozen=True)
class AtomicInteractionSpec:
    """Specification for `atomic_interaction`, `ai_anti_bump`, or `box_interaction`."""

    name: str
    kind: Literal["atomic_interaction", "ai_anti_bump", "box_interaction"]
    phase_idx: int
    eqn: ExprNode | None
    sites_1_pattern: str
    sites_2_pattern: str
    radius_expr: ExprNode | ParamDef | float | None = None
    closest_n_expr: ExprNode | ParamDef | float | None = None
    from_n_expr: ExprNode | ParamDef | float | None = None
    to_n_expr: ExprNode | ParamDef | float | None = None
    only_eq_0: bool = False
    exclude_eq_0: bool = False
    no_self_interaction: bool = False
    anti_bump_distance_expr: ExprNode | ParamDef | float | None = None
    anti_bump_weight_expr: ExprNode | ParamDef | float | None = None
    scope_node: AstNode | None = None


@dataclass(frozen=True)
class ObjectiveTermSpec:
    """Specification for a `penalty` (summed linearly) or `restraint` (summed squared) term."""

    kind: Literal["penalty", "restraint"]
    name: str | None
    phase_idx: int | None
    eqn: ExprNode
    scope_node: AstNode | None = None
    param_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class PhaseStructureRef:
    """Phase adapter wrapping StrNode, SpaceGroup, base UnitCell, site nodes, and rigid hook."""

    phase_idx: int
    str_node: StrNode
    space_group: SpaceGroup
    base_cell: UnitCell
    site_nodes: dict[str, SiteNode]
    site_multiplicities: dict[str, int]
    eval_site_fracs: Callable[[EvalContext], dict[str, np.ndarray]] | None = None
    cell_param_defs: dict[str, ParamDef] = field(default_factory=dict)
    rigid_coordinator: PhaseRigidCoordinator | None = None
    site_nodes_seq: tuple[SiteNode, ...] = ()

    def __post_init__(self) -> None:
        if not self.site_nodes_seq:
            if self.str_node is not None and hasattr(self.str_node, "children"):
                seq = tuple(ch for ch in self.str_node.children if isinstance(ch, SiteNode))
                if seq:
                    object.__setattr__(self, "site_nodes_seq", seq)
                    return
            object.__setattr__(self, "site_nodes_seq", tuple(self.site_nodes.values()))


@dataclass(frozen=True)
class RestraintEvalResult:
    """Evaluated penalties, restraint residuals, named terms, and `sites_geometry` metrics."""

    penalty_scalars: np.ndarray
    restraint_residuals: np.ndarray
    named_values: dict[str, float]
    sites_geometry_values: dict[str, dict[str, float]]


@dataclass(frozen=True)
class BondAngleEntry:
    """Bond angle `neighbor_j - center - neighbor_i` in degrees."""

    neighbor_j: str
    neighbor_i: str
    angle: float
    angle_esd: float | None = None


@dataclass(frozen=True)
class BondEntry:
    """Structured crystallographic bond record with optional ESD and lower-triangular angles."""

    site1: str
    site2: str
    sym_op_idx: int
    cell_shift: tuple[int, int, int]
    distance: float
    distance_esd: float | None = None
    angles: tuple[BondAngleEntry, ...] = ()


@functools.lru_cache(maxsize=4096)
def match_site_pattern(label: str, pattern: str) -> bool:
    """Match a site label against TOPAS whitespace-separated globs and `!negation` tokens."""
    tokens = [tok for tok in pattern.split() if tok]
    if not tokens:
        return False
    positives = [t for t in tokens if not t.startswith("!")]
    negatives = [t[1:] for t in tokens if t.startswith("!") and len(t) > 1]
    pos_ok = True if not positives else any(fnmatch.fnmatchcase(label, pat) for pat in positives)
    neg_hit = any(fnmatch.fnmatchcase(label, neg) for neg in negatives)
    return pos_ok and not neg_hit


def _parse_site_refs(tokens: Sequence[Any]) -> tuple[SiteRef, ...]:
    """Parse flat `site_to_restrain` tokens: `$site [ep [n1 n2 n3]]`."""
    str_tokens = [str(t) for t in tokens]
    refs: list[SiteRef] = []
    i = 0
    n = len(str_tokens)
    while i < n:
        lbl = str_tokens[i]
        if _INT_RE.match(lbl):
            raise ValueError(f"Expected site label in site_to_restrain, got integer {lbl!r}")
        i += 1
        ints: list[int] = []
        while i < n and len(ints) < 4 and _INT_RE.match(str_tokens[i]):
            ints.append(int(str_tokens[i]))
            i += 1
        if len(ints) == 0:
            refs.append(SiteRef(label=lbl, sym_op_idx=0, cell_shift=(0, 0, 0)))
        elif len(ints) == 1:
            refs.append(SiteRef(label=lbl, sym_op_idx=ints[0], cell_shift=(0, 0, 0)))
        elif len(ints) == 4:
            refs.append(
                SiteRef(
                    label=lbl,
                    sym_op_idx=ints[0],
                    cell_shift=(ints[1], ints[2], ints[3]),
                )
            )
        else:
            raise ValueError(
                f"Malformed periodic cell shift for site {lbl!r}: expected [ep] or [ep n1 n2 n3], got {ints}"
            )
    return tuple(refs)


def compute_sites_distance(pts: Sequence[np.ndarray]) -> float:
    """Euclidean distance ||r1 - r0||_2 in Angstrom."""
    if len(pts) < 2:
        raise ValueError(f"sites_distance requires at least 2 sites, got {len(pts)}")
    p0, p1 = pts[0], pts[1]
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    dz = float(p1[2]) - float(p0[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def compute_sites_angle(pts: Sequence[np.ndarray]) -> float:
    """Angle (r0 - r1 - r2) at vertex r1 in degrees in [0, 180]."""
    if len(pts) < 3:
        raise ValueError(f"sites_angle requires at least 3 sites, got {len(pts)}")
    p0, p1, p2 = pts[0], pts[1], pts[2]
    ax = float(p0[0]) - float(p1[0])
    ay = float(p0[1]) - float(p1[1])
    az = float(p0[2]) - float(p1[2])
    bx = float(p2[0]) - float(p1[0])
    by = float(p2[1]) - float(p1[1])
    bz = float(p2[2]) - float(p1[2])
    n10_2 = ax * ax + ay * ay + az * az
    n12_2 = bx * bx + by * by + bz * bz
    if n10_2 < 1e-28 or n12_2 < 1e-28:
        return 0.0
    cos_a = (ax * bx + ay * by + az * bz) / math.sqrt(n10_2 * n12_2)
    if cos_a > 1.0:
        cos_a = 1.0
    elif cos_a < -1.0:
        cos_a = -1.0
    return math.degrees(math.acos(cos_a))


def compute_sites_dihedral(pts: Sequence[np.ndarray]) -> float:
    """Signed dihedral angle (r0, r1, r2, r3) in degrees in [-180, 180]."""
    if len(pts) < 4:
        raise ValueError(f"sites_dihedral requires 4 sites, got {len(pts)}")
    p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
    b1x = float(p1[0]) - float(p0[0])
    b1y = float(p1[1]) - float(p0[1])
    b1z = float(p1[2]) - float(p0[2])
    b2x = float(p2[0]) - float(p1[0])
    b2y = float(p2[1]) - float(p1[1])
    b2z = float(p2[2]) - float(p1[2])
    b3x = float(p3[0]) - float(p2[0])
    b3y = float(p3[1]) - float(p2[1])
    b3z = float(p3[2]) - float(p2[2])
    b2_norm = math.sqrt(b2x * b2x + b2y * b2y + b2z * b2z)
    if b2_norm < 1e-14:
        return 0.0
    n12x = b1y * b2z - b1z * b2y
    n12y = b1z * b2x - b1x * b2z
    n12z = b1x * b2y - b1y * b2x
    n23x = b2y * b3z - b2z * b3y
    n23y = b2z * b3x - b2x * b3z
    n23z = b2x * b3y - b2y * b3x
    y = (n12x * b3x + n12y * b3y + n12z * b3z) * b2_norm
    x = n12x * n23x + n12y * n23y + n12z * n23z
    return math.degrees(math.atan2(y, x))


_TRIPLE_IDX_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_SHIFTS_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _get_triple_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _TRIPLE_IDX_CACHE.get(n)
    if cached is not None:
        return cached
    ii, jj, kk = [], [], []
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                ii.append(i)
                jj.append(j)
                kk.append(k)
    res = (np.asarray(ii, dtype=np.intp), np.asarray(jj, dtype=np.intp), np.asarray(kk, dtype=np.intp))
    _TRIPLE_IDX_CACHE[n] = res
    return res


def compute_sites_flatten(pts: Sequence[np.ndarray], tol: float = 0.0) -> float:
    """Mean squared triple-product exceedance `6/(n(n-1)(n-2)) * sum max(|(bi x bj).bk| - tol, 0)^2`."""
    n = len(pts)
    if n < 3:
        raise ValueError(f"sites_flatten requires at least 3 sites, got {n}")
    pts_arr = np.ascontiguousarray(pts, dtype=np.float64)
    from crystra.modules._native_bridge import get_native_domain

    dom_f = get_native_domain()
    if dom_f is not None and hasattr(dom_f, "compute_sites_flatten_native"):
        return float(dom_f.compute_sites_flatten_native(pts_arr, float(tol)))
    center = pts_arr.mean(axis=0)
    d = pts_arr - center
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    u = np.where(norms > 1e-14, d / np.maximum(norms, 1e-14), 0.0)
    ii, jj, kk = _get_triple_indices(n)
    u_i = u[ii]
    u_j = u[jj]
    u_k = u[kk]
    cx = u_i[:, 1] * u_j[:, 2] - u_i[:, 2] * u_j[:, 1]
    cy = u_i[:, 2] * u_j[:, 0] - u_i[:, 0] * u_j[:, 2]
    cz = u_i[:, 0] * u_j[:, 1] - u_i[:, 1] * u_j[:, 0]
    vols = np.abs(cx * u_k[:, 0] + cy * u_k[:, 1] + cz * u_k[:, 2])
    t_val = max(0.0, float(tol))
    ex = np.maximum(vols - t_val, 0.0)
    total_ex2 = float(np.dot(ex, ex))
    return (6.0 / (n * (n - 1) * (n - 2))) * total_ex2


def _eval_opt_scalar(
    val: ExprNode | ParamDef | float | int | None,
    ctx: EvalContext,
) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, ParamDef):
        if val.expr is not None:
            return float(val.expr.eval_float(ctx))
        if not val.is_anonymous and not val.is_auto:
            try:
                return float(ctx.lookup_var(val.name))
            except ExprEvalError:
                pass
        id_vals = getattr(ctx, "_solver_id_values", None)
        if id_vals is not None and val.id in id_vals:
            return float(id_vals[val.id])
        return float(val.initial_value)
    if isinstance(val, ExprNode):
        return float(val.eval_float(ctx))
    return None


def _eval_site_fracs_from_ast(
    site_nodes: Mapping[str, SiteNode],
    ctx: EvalContext,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for sname, sn in site_nodes.items():
        xyz = np.zeros(3, dtype=np.float64)
        for ax_idx, ax in enumerate(("x", "y", "z")):
            p = sn.node_params.get(ax)
            if p is not None:
                v = _eval_opt_scalar(p, ctx)
                xyz[ax_idx] = 0.0 if v is None else v
            elif ax in sn.attrs:
                v = _eval_opt_scalar(sn.attrs[ax], ctx)
                xyz[ax_idx] = 0.0 if v is None else v
        out[sname] = xyz
    return out


def _get_param_or_attr(node: AstNode, key: str) -> Any:
    val = node.node_params.get(key)
    if val is None:
        val = node.attrs.get(key)
    return val


def _eval_phase_cell(phase: PhaseStructureRef, ctx: EvalContext) -> UnitCell:
    if not phase.cell_param_defs:
        return phase.base_cell
    vals = {
        "a": phase.base_cell.a,
        "b": phase.base_cell.b,
        "c": phase.base_cell.c,
        "al": phase.base_cell.al,
        "be": phase.base_cell.be,
        "ga": phase.base_cell.ga,
    }
    for k, pd in phase.cell_param_defs.items():
        v = _eval_opt_scalar(pd, ctx)
        if v is not None:
            vals[k] = v
    if phase.space_group is not None:
        lc = phase.space_group.lattice_constraints()
        for tied_k, master_k in lc.tied_lengths.items():
            if tied_k not in phase.cell_param_defs and master_k in vals:
                vals[tied_k] = vals[master_k]
        for tied_k, master_k in lc.tied_angles.items():
            if tied_k not in phase.cell_param_defs and master_k in vals:
                vals[tied_k] = vals[master_k]
        for fixed_k, fixed_v in lc.fixed_angles.items():
            if fixed_k not in phase.cell_param_defs:
                vals[fixed_k] = float(fixed_v)
    return UnitCell(
        a=vals["a"],
        b=vals["b"],
        c=vals["c"],
        al=vals["al"],
        be=vals["be"],
        ga=vals["ga"],
    )


def _find_periodic_neighbors(
    s1_label: str,
    f1: np.ndarray,
    r1: np.ndarray,
    site_fracs: Mapping[str, np.ndarray],
    sg: SpaceGroup,
    cell: UnitCell,
    l_mat: np.ndarray,
    *,
    sites_2_pattern: str = "*",
    radius: float | None = None,
    only_eq_0: bool = False,
    exclude_eq_0: bool = False,
    no_self_interaction: bool = False,
    allow_same_site_diff_cell: bool = False,
    min_needed: int = 0,
    max_box_mode: bool = False,
    min_dist: float = 1e-10,
    deduplicate_orbit: bool = False,
) -> list[tuple[float, str, int, tuple[int, int, int], np.ndarray]]:
    """Find sorted periodic/symmetry neighbors around asymmetric-unit site `s1_label`."""
    if radius is not None and radius <= 0.0:
        return []
    candidates_2 = [
        (s2, f2)
        for s2, f2 in site_fracs.items()
        if match_site_pattern(s2, sites_2_pattern)
    ]
    if not candidates_2:
        return []

    ops_to_check: list[tuple[int, Any]] = []
    for ep, op in enumerate(sg.ops):
        if only_eq_0 and ep != 0:
            continue
        if exclude_eq_0 and ep == 0:
            continue
        ops_to_check.append((ep, op))
    if not ops_to_check:
        return []

    rec_len = cell.reciprocal_lengths

    def _search_box(n_bounds: tuple[int, int, int]) -> list[tuple[float, str, int, tuple[int, int, int], np.ndarray]]:
        shifts = _SHIFTS_CACHE.get(n_bounds)
        if shifts is None:
            n1_lim, n2_lim, n3_lim = n_bounds
            g1, g2, g3 = np.meshgrid(
                np.arange(-n1_lim, n1_lim + 1, dtype=np.float64),
                np.arange(-n2_lim, n2_lim + 1, dtype=np.float64),
                np.arange(-n3_lim, n3_lim + 1, dtype=np.float64),
                indexing="ij",
            )
            shifts = np.column_stack((g1.ravel(), g2.ravel(), g3.ravel()))
            _SHIFTS_CACHE[n_bounds] = shifts

        pair_meta: list[tuple[str, int]] = []
        f2_eps: list[np.ndarray] = []
        base_shifts: list[np.ndarray] = []
        do_center = bool(radius is not None or min_needed > 0)
        for s2, f2 in candidates_2:
            if no_self_interaction and s2 == s1_label:
                continue
            for ep, op in ops_to_check:
                if s2 == s1_label and ep == 0 and not allow_same_site_diff_cell:
                    continue
                f2_ep = np.asarray(op.R @ f2 + op.t, dtype=np.float64)
                b_sh = np.round(f1 - f2_ep) if do_center else np.zeros(3, dtype=np.float64)
                pair_meta.append((s2, ep))
                f2_eps.append(f2_ep)
                base_shifts.append(b_sh)

        if not pair_meta:
            return []

        f2_arr = np.asarray(f2_eps, dtype=np.float64)
        bsh_arr = np.asarray(base_shifts, dtype=np.float64)
        df_all = (f2_arr[:, None, :] + bsh_arr[:, None, :] + shifts[None, :, :]) - f1[None, None, :]
        dr_all = df_all @ l_mat.T
        dists = np.linalg.norm(dr_all, axis=2)
        mask = dists > min_dist
        if radius is not None and radius > 0.0:
            mask &= dists <= radius + 1e-12

        nz_m, nz_s = np.nonzero(mask)
        if nz_m.size == 0:
            return []
        sh_hit = shifts[nz_s] + bsh_arr[nz_m]
        n_tup_arr = np.rint(sh_hit).astype(np.int64)
        pts_hit = r1[None, :] + dr_all[nz_m, nz_s]
        dists_hit = dists[nz_m, nz_s]
        found: list[tuple[float, str, int, tuple[int, int, int], np.ndarray]] = []
        nz_ml = nz_m.tolist()
        dl = dists_hit.tolist()
        nl = n_tup_arr.tolist()
        for q_i in range(len(nz_ml)):
            m_i = nz_ml[q_i]
            s2, ep = pair_meta[m_i]
            nt = nl[q_i]
            n_tup = (nt[0], nt[1], nt[2])
            if s2 == s1_label and ep == 0 and n_tup == (0, 0, 0):
                continue
            found.append((dl[q_i], s2, ep, n_tup, pts_hit[q_i]))

        found.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        if deduplicate_orbit and found:
            deduped: list[tuple[float, str, int, tuple[int, int, int], np.ndarray]] = []
            seen_pos: set[tuple[str, int, int, int]] = set()
            for item in found:
                pt = item[4]
                pkey = (
                    item[1],
                    int(round(float(pt[0]) * 1e4)),
                    int(round(float(pt[1]) * 1e4)),
                    int(round(float(pt[2]) * 1e4)),
                )
                if pkey not in seen_pos:
                    seen_pos.add(pkey)
                    deduped.append(item)
            return deduped
        return found

    if radius is not None and radius > 0.0:
        n_bounds = (
            int(math.ceil(radius * rec_len[0] + 1.5)),
            int(math.ceil(radius * rec_len[1] + 1.5)),
            int(math.ceil(radius * rec_len[2] + 1.5)),
        )
        return _search_box(n_bounds)

    if max_box_mode and min_needed <= 0:
        return _search_box((1, 1, 1))

    target_cnt = max(1, min_needed)
    for box_lim in (1, 2, 3, 5, 8):
        res = _search_box((box_lim, box_lim, box_lim))
        if len(res) >= target_cnt:
            return res
    return res


def _build_phase_ref(
    phase_idx: int,
    str_node: StrNode,
    eval_ctx: EvalContext | None,
    *,
    doc: InpDocument | None = None,
) -> PhaseStructureRef:
    if eval_ctx is None and doc is not None:
        base_ids = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        eval_ctx = build_scoped_eval_context(doc, base_ids, scope_node=str_node)
    sg_raw = str_node.space_group
    if sg_raw is None:
        sg_raw = str_node.attrs.get("space_group")
    sg = sg_raw if isinstance(sg_raw, SpaceGroup) else SpaceGroup.from_symbol(str(sg_raw or "P1"))
    cell_defs: dict[str, ParamDef] = {}
    cell_vals: dict[str, float] = {}
    for k in _CELL_KEYS:
        p = str_node.node_params.get(k)
        if isinstance(p, ParamDef):
            cell_defs[k] = p
            if eval_ctx is not None:
                v = _eval_opt_scalar(p, eval_ctx)
                cell_vals[k] = float(v) if v is not None else float(p.initial_value)
            else:
                cell_vals[k] = float(p.initial_value)
        elif k in str_node.attrs:
            attr_v = str_node.attrs[k]
            if isinstance(attr_v, ParamDef):
                cell_defs[k] = attr_v
            if eval_ctx is not None:
                v = _eval_opt_scalar(attr_v, eval_ctx)
                if v is not None:
                    cell_vals[k] = float(v)
            elif isinstance(attr_v, (int, float)):
                cell_vals[k] = float(attr_v)

    if "a" not in cell_vals:
        cell_vals["a"] = 10.0
    if str_node.is_dummy and sg.crystal_system == "triclinic":
        cell_vals.setdefault("b", 10.0)
        cell_vals.setdefault("c", 10.0)
    base_cell = UnitCell.from_space_group(sg, cell_vals, use_system_angles=True)

    site_nodes: dict[str, SiteNode] = {}
    site_nodes_list: list[SiteNode] = []
    for ch in str_node.children:
        if isinstance(ch, SiteNode):
            site_nodes[ch.site_name] = ch
            site_nodes_list.append(ch)

    rl0 = base_cell.reciprocal_lengths
    cell_res0 = {
        "a": float(base_cell.a),
        "b": float(base_cell.b),
        "c": float(base_cell.c),
        "Lpa": float(base_cell.a),
        "Lpb": float(base_cell.b),
        "Lpc": float(base_cell.c),
        "al": float(base_cell.al),
        "be": float(base_cell.be),
        "ga": float(base_cell.ga),
        "A_star": float(rl0[0]),
        "B_star": float(rl0[1]),
        "C_star": float(rl0[2]),
        "cell_volume": float(base_cell.volume),
    }
    if eval_ctx is not None:
        init_ctx = eval_ctx
        for k, v in cell_res0.items():
            init_ctx.reserved.setdefault(k, v)
    else:
        init_ctx = EvalContext(reserved=cell_res0)
    site_fracs0 = _eval_site_fracs_from_ast(site_nodes, init_ctx)
    mults: dict[str, int] = {}
    for sname, xyz0 in site_fracs0.items():
        try:
            mults[sname] = int(constrain_site(sg, xyz0).multiplicity)
        except Exception:
            mults[sname] = len(sg.ops)

    rigid_nodes = [c for c in str_node.children if isinstance(c, RigidNode)]
    eval_site_fracs: Callable[[EvalContext], dict[str, np.ndarray]] | None = None
    rigid_coord: PhaseRigidCoordinator | None = None
    if rigid_nodes:
        coord = PhaseRigidCoordinator.from_str_node(
            str_node,
            cell=base_cell,
            eval_ctx=eval_ctx,
        )
        if coord.has_rigid_bodies:
            rigid_coord = coord
            bound = coord.bound_site_names()

            def _eval_with_rigid(ctx: EvalContext, _sn=site_nodes, _coord=coord, _bound=bound) -> dict[str, np.ndarray]:
                merged = _eval_site_fracs_from_ast(_sn, ctx)
                rpos = _coord.resolve_site_positions(ctx)
                for k, v in rpos.items():
                    if k in _bound:
                        merged[k] = np.asarray(v, dtype=np.float64)
                return merged

            eval_site_fracs = _eval_with_rigid

    return PhaseStructureRef(
        phase_idx=phase_idx,
        str_node=str_node,
        space_group=sg,
        base_cell=base_cell,
        site_nodes=site_nodes,
        site_multiplicities=mults,
        eval_site_fracs=eval_site_fracs,
        cell_param_defs=cell_defs,
        rigid_coordinator=rigid_coord,
        site_nodes_seq=tuple(site_nodes_list),
    )


def _normalize_structures(
    doc: InpDocument,
    structures: Sequence[Any],
    eval_ctx: EvalContext | None,
    site_coords_provider: Callable[[int, EvalContext], dict[str, np.ndarray]] | None,
) -> list[PhaseStructureRef]:
    str_nodes = [
        n for n in doc.all_nodes("str")
        if isinstance(n, StrNode)
        and not (
            n.is_dummy
            and not any(k in n.node_params or k in n.attrs for k in ("a", "b", "c"))
        )
    ]
    if not structures:
        refs = [_build_phase_ref(idx, sn, eval_ctx, doc=doc) for idx, sn in enumerate(str_nodes)]
    else:
        refs = []
        for idx, st in enumerate(structures):
            if isinstance(st, PhaseStructureRef):
                refs.append(st)
            elif isinstance(st, StrNode):
                refs.append(_build_phase_ref(idx, st, eval_ctx, doc=doc))
            else:
                sn = getattr(st, "str_node", None) or (str_nodes[idx] if idx < len(str_nodes) else StrNode())
                sg_raw = getattr(st, "space_group", None)
                sg = (
                    sg_raw
                    if isinstance(sg_raw, SpaceGroup)
                    else SpaceGroup.from_symbol(str(sg_raw or sn.space_group or sn.attrs.get("space_group") or "P1"))
                )
                cell_raw = getattr(st, "base_cell", None) or getattr(st, "cell", None)
                if isinstance(cell_raw, UnitCell):
                    uc = cell_raw
                else:
                    uc = _build_phase_ref(idx, sn, eval_ctx).base_cell
                s_nodes = getattr(st, "site_nodes", None)
                if not isinstance(s_nodes, dict):
                    s_nodes = {c.site_name: c for c in sn.children if isinstance(c, SiteNode)}
                mults = getattr(st, "site_multiplicities", None)
                if not isinstance(mults, dict):
                    mults = _build_phase_ref(idx, sn, eval_ctx).site_multiplicities
                ev_fn = getattr(st, "eval_site_fracs", None)
                cdefs = getattr(st, "cell_param_defs", None)
                if cdefs is None:
                    cdefs = {
                        k: sn.node_params[k] for k in _CELL_KEYS if isinstance(sn.node_params.get(k), ParamDef)
                    }
                rcoord = getattr(st, "rigid_coordinator", None)
                refs.append(
                    PhaseStructureRef(
                        phase_idx=idx,
                        str_node=sn,
                        space_group=sg,
                        base_cell=uc,
                        site_nodes=s_nodes,
                        site_multiplicities=mults,
                        eval_site_fracs=ev_fn,
                        cell_param_defs=cdefs,
                        rigid_coordinator=rcoord,
                    )
                )

    if site_coords_provider is not None:
        patched: list[PhaseStructureRef] = []
        for p in refs:
            if p.eval_site_fracs is not None:
                patched.append(p)
            else:
                def _wrap_provider(ctx: EvalContext, _pi=p.phase_idx, _sn=p.site_nodes) -> dict[str, np.ndarray]:
                    base = _eval_site_fracs_from_ast(_sn, ctx)
                    ov = site_coords_provider(_pi, ctx)
                    if ov:
                        for k, v in ov.items():
                            base[k] = np.asarray(v, dtype=np.float64)
                    return base

                patched.append(
                    PhaseStructureRef(
                        phase_idx=p.phase_idx,
                        str_node=p.str_node,
                        space_group=p.space_group,
                        base_cell=p.base_cell,
                        site_nodes=p.site_nodes,
                        site_multiplicities=p.site_multiplicities,
                        eval_site_fracs=_wrap_provider,
                        cell_param_defs=p.cell_param_defs,
                        rigid_coordinator=p.rigid_coordinator,
                    )
                )
        refs = patched
    return refs


def _make_ctx_from_theta(
    doc: InpDocument,
    theta: np.ndarray,
    active_specs: Sequence[ActiveParamSpec],
    unrefined_specs: Sequence[ActiveParamSpec],
    *,
    scope_node: AstNode | None = None,
    name_overrides: dict[str, Any] | None = None,
    extra_id_values: dict[int, float] | None = None,
    callbacks: dict[str, Any] | None = None,
    reserved: dict[str, float] | None = None,
    param_esds: dict[str, float] | None = None,
    id_esds: dict[int, float] | None = None,
) -> EvalContext:
    id_values: dict[int, float] = {}
    nm_ov: dict[str, Any] = dict(name_overrides) if name_overrides else {}
    for sp in unrefined_specs:
        if sp.param_def is not None and sp.param_def.expr is not None:
            continue
        val = float(sp.value)
        if sp.param_id is not None:
            id_values[int(sp.param_id)] = val
        elif sp.name and not sp.name.startswith("__anon_"):
            nm_ov.setdefault(sp.name, val)
    for j, sp in enumerate(active_specs):
        val = float(theta[j])
        if sp.param_id is not None:
            id_values[int(sp.param_id)] = val
        elif sp.name and not sp.name.startswith("__anon_"):
            nm_ov.setdefault(sp.name, val)
    if extra_id_values:
        id_values.update(extra_id_values)
    eff_reserved: dict[str, float] = dict(reserved) if reserved else {}
    eff_reserved.setdefault("Cycle_Iter", 0.0)
    eff_reserved.setdefault("Cycle", 0.0)
    eff_reserved.setdefault("Iter", 0.0)
    eff_reserved.setdefault("T", 0.0)
    ctx = build_scoped_eval_context(
        doc,
        id_values,
        name_overrides=nm_ov or None,
        scope_node=scope_node,
        reserved=eff_reserved,
        callbacks=callbacks,
        param_esds=param_esds,
        id_esds=id_esds,
    )
    setattr(ctx, "_solver_param_names", [sp.name for sp in active_specs])
    setattr(ctx, "_solver_param_ids", [sp.param_id for sp in active_specs])
    return ctx


class RestraintSystem:
    """Unified AST-backed evaluator for geometric restraints, atomic interactions, and penalties."""

    def __init__(
        self,
        doc: InpDocument,
        phases: Sequence[PhaseStructureRef],
        geometric_specs: Sequence[GeometricRestraintSpec],
        interaction_specs: Sequence[AtomicInteractionSpec],
        objective_terms: Sequence[ObjectiveTermSpec],
        *,
        named_param_ids: Mapping[tuple[int, str], tuple[int, ...]] | None = None,
        grs_nodes_by_phase: Mapping[int, Sequence[RestraintNode]] | None = None,
    ) -> None:
        self.doc = doc
        self.phases: tuple[PhaseStructureRef, ...] = tuple(phases)
        self._phase_by_idx: dict[int, PhaseStructureRef] = {p.phase_idx: p for p in self.phases}
        self.geometric_specs: tuple[GeometricRestraintSpec, ...] = tuple(geometric_specs)
        self.interaction_specs: tuple[AtomicInteractionSpec, ...] = tuple(interaction_specs)
        self.objective_terms: tuple[ObjectiveTermSpec, ...] = tuple(objective_terms)
        self._named_param_ids: dict[tuple[int, str], tuple[int, ...]] = dict(named_param_ids or {})
        self._grs_nodes_by_phase: dict[int, tuple[RestraintNode, ...]] = {
            int(k): tuple(v) for k, v in (grs_nodes_by_phase or {}).items()
        }
        self._bound_active_specs: tuple[ActiveParamSpec, ...] = ()
        self._bound_unrefined_specs: tuple[ActiveParamSpec, ...] = ()
        self._bound_problem: OptimizationProblem | None = None
        self._bound_callbacks: dict[str, Any] = {}
        self._bound_reserved: dict[str, float] = {}
        from crystra.inp._vm_bridge import VmCacheDict as _VmCacheDict, register_vm_cache_dict as _reg_vm_cache

        self._vm_bundle_cache: dict[tuple[Any, ...], Any] = _VmCacheDict()
        _reg_vm_cache(self._vm_bundle_cache)
        self._hybrid_dep_indices_cache: dict[tuple[Any, ...], tuple[int, ...] | None] = {}
        self._vm_ai_cache: dict[int, Any] = {}

    @property
    def has_grs_terms(self) -> bool:
        """Return ``True`` if any ``grs_interaction`` nodes are registered."""
        return any(bool(nodes) for nodes in self._grs_nodes_by_phase.values())

    @property
    def has_any_terms(self) -> bool:
        """Return ``True`` if any penalty, restraint, geometric, interaction, or GRS terms exist."""
        return bool(
            self.objective_terms
            or self.geometric_specs
            or self.interaction_specs
            or self.has_grs_terms
        )

    @classmethod
    def from_ast(
        cls,
        doc: InpDocument,
        structures: Sequence[Any] = (),
        eval_ctx: EvalContext | None = None,
        *,
        site_coords_provider: Callable[[int, EvalContext], dict[str, np.ndarray]] | None = None,
    ) -> RestraintSystem:
        """Build RestraintSystem from an InpDocument and optional structure/rigid adapters."""
        phases = _normalize_structures(doc, structures, eval_ctx, site_coords_provider)
        phase_by_idx: dict[int, PhaseStructureRef] = {p.phase_idx: p for p in phases}
        str_id_to_phase: dict[int, int] = {id(p.str_node): p.phase_idx for p in phases}

        def _find_phase_idx(node: AstNode) -> int | None:
            cur: AstNode | None = node.parent
            while cur is not None:
                if id(cur) in str_id_to_phase:
                    return str_id_to_phase[id(cur)]
                cur = cur.parent
            return None

        geometric_specs: list[GeometricRestraintSpec] = []
        interaction_specs: list[AtomicInteractionSpec] = []
        objective_terms: list[ObjectiveTermSpec] = []
        named_param_ids: dict[tuple[int, str], tuple[int, ...]] = {}
        grs_nodes_by_phase: dict[int, list[RestraintNode]] = {}

        for node in doc.root.iter_subtree():
            if not isinstance(node, RestraintNode):
                continue
            p_idx = _find_phase_idx(node)
            kind = node.kind

            if kind in ("sites_distance", "sites_angle", "sites_flatten", "sites_geometry"):
                if p_idx is None:
                    raise RestraintError(f"{kind} {node.name!r} must be enclosed inside a `str` phase")
                phase = phase_by_idx[p_idx]
                raw_tokens: list[Any] = list(node.attrs.get("site_to_restrain", []))
                for ch in node.children:
                    if isinstance(ch, DirectiveNode) and ch.keyword == "site_to_restrain":
                        raw_tokens.extend(ch.args)
                refs = _parse_site_refs(raw_tokens)

                if kind == "sites_distance" and len(refs) < 2:
                    raise ValueError(f"sites_distance {node.name!r} requires at least 2 sites, got {len(refs)}")
                if kind == "sites_angle" and len(refs) < 3:
                    raise ValueError(f"sites_angle {node.name!r} requires at least 3 sites, got {len(refs)}")
                if kind == "sites_flatten" and len(refs) < 3:
                    raise ValueError(f"sites_flatten {node.name!r} requires at least 3 sites, got {len(refs)}")
                if kind == "sites_geometry" and (len(refs) < 2 or len(refs) > 4):
                    raise ValueError(f"sites_geometry {node.name!r} requires 2..4 sites, got {len(refs)}")

                n_ops = len(phase.space_group.ops)
                for sr in refs:
                    if sr.label not in phase.site_nodes:
                        raise ValueError(f"Unknown site {sr.label!r} in {kind} {node.name!r}")
                    if sr.sym_op_idx < 0 or sr.sym_op_idx >= n_ops:
                        raise ValueError(
                            f"Symmetry op index {sr.sym_op_idx} out of range [0, {n_ops}) in {kind} {node.name!r}"
                        )

                tol_expr = _get_param_or_attr(node, "sites_flatten_tol")
                rname = node.name or f"_{kind}_{len(geometric_specs)}"
                geometric_specs.append(
                    GeometricRestraintSpec(
                        name=rname,
                        kind=kind,  # type: ignore[arg-type]
                        phase_idx=p_idx,
                        sites=refs,
                        tol_expr=tol_expr,
                        scope_node=node.parent or doc.root,
                    )
                )

            elif kind in ("atomic_interaction", "ai_anti_bump", "box_interaction"):
                if p_idx is None:
                    raise RestraintError(f"{kind} {node.name!r} must be enclosed inside a `str` phase")
                rname = node.name or f"_{kind}_{len(interaction_specs)}"
                if kind == "box_interaction":
                    sites_pair = node.attrs.get("sites")
                    if isinstance(sites_pair, (tuple, list)) and len(sites_pair) >= 2:
                        s1_pat, s2_pat = str(sites_pair[0]), str(sites_pair[1])
                    else:
                        s1_pat = str(node.attrs.get("ai_sites_1", "*"))
                        s2_pat = str(node.attrs.get("ai_sites_2", "*"))
                else:
                    s1_pat = str(node.attrs.get("ai_sites_1", "*"))
                    s2_pat = str(node.attrs.get("ai_sites_2", "*"))

                rad_expr = _get_param_or_attr(node, "ai_radius")
                cn_expr = _get_param_or_attr(node, "ai_closest_N")
                fn_expr = _get_param_or_attr(node, "from_N")
                tn_expr = _get_param_or_attr(node, "to_N")
                ab_dist = _get_param_or_attr(node, "ai_anti_bump_distance")
                ab_wt = _get_param_or_attr(node, "ai_anti_bump_weight")
                only_eq0 = bool(node.attrs.get("ai_only_eq_0"))
                excl_eq0 = bool(node.attrs.get("ai_exclude_eq_0"))
                no_self = bool(
                    node.attrs.get("ai_no_self_inter")
                    or node.attrs.get("ai_no_self_interation")
                    or node.attrs.get("no_self_interaction")
                )

                # Record any ParamDef created on `node` or parent `StrNode` with name == rname
                pids: list[int] = []
                for cand_pd in (node.node_params.get(rname), node.node_params.get(kind)):
                    if isinstance(cand_pd, ParamDef):
                        pids.append(int(cand_pd.id))
                pd_scope = doc._lookup_param_in_scope(rname, node.parent or doc.root)
                if pd_scope is not None and pd_scope.id not in pids:
                    pids.append(int(pd_scope.id))
                if pids:
                    named_param_ids[(p_idx, rname)] = tuple(pids)

                interaction_specs.append(
                    AtomicInteractionSpec(
                        name=rname,
                        kind=kind,  # type: ignore[arg-type]
                        phase_idx=p_idx,
                        eqn=node.eqn,
                        sites_1_pattern=s1_pat,
                        sites_2_pattern=s2_pat,
                        radius_expr=rad_expr,
                        closest_n_expr=cn_expr,
                        from_n_expr=fn_expr,
                        to_n_expr=tn_expr,
                        only_eq_0=only_eq0,
                        exclude_eq_0=excl_eq0,
                        no_self_interaction=no_self,
                        anti_bump_distance_expr=ab_dist,
                        anti_bump_weight_expr=ab_wt,
                        scope_node=node.parent or doc.root,
                    )
                )

            elif kind == "grs_interaction":
                if p_idx is None:
                    raise RestraintError(f"grs_interaction {node.name!r} must be enclosed inside a `str` phase")
                rname = node.name or f"_grs_interaction_{len(grs_nodes_by_phase.get(p_idx, ()))}"
                grs_nodes_by_phase.setdefault(p_idx, []).append(node)
                pids = []
                for cand_pd in (node.node_params.get(rname), node.node_params.get(kind)):
                    if isinstance(cand_pd, ParamDef):
                        pids.append(int(cand_pd.id))
                pd_scope = doc._lookup_param_in_scope(rname, node.parent or doc.root)
                if pd_scope is not None and pd_scope.id not in pids:
                    pids.append(int(pd_scope.id))
                if pids:
                    named_param_ids[(p_idx, rname)] = tuple(pids)

            elif kind in ("penalty", "restraint") and node.eqn is not None:
                term_pids = tuple(
                    int(pd.id)
                    for pd in node.node_params.values()
                    if isinstance(pd, ParamDef) and pd.keyword in ("penalty", "restraint")
                )
                objective_terms.append(
                    ObjectiveTermSpec(
                        kind=kind,  # type: ignore[arg-type]
                        name=node.name,
                        phase_idx=p_idx,
                        eqn=node.eqn,
                        scope_node=node.parent or doc.root,
                        param_ids=term_pids,
                    )
                )

        return cls(
            doc=doc,
            phases=phases,
            geometric_specs=geometric_specs,
            interaction_specs=interaction_specs,
            objective_terms=objective_terms,
            named_param_ids=named_param_ids,
            grs_nodes_by_phase=grs_nodes_by_phase,
        )

    def _resolve_scope_env(
        self,
        scope_node: AstNode | None,
        base_cbs: Mapping[str, Any] | None = None,
        base_res: Mapping[str, float] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        cbs = dict(base_cbs) if base_cbs else {}
        res = dict(base_res) if base_res else {}
        resolve_env = getattr(self._bound_problem, "resolve_scope_eval_env", None)
        if callable(resolve_env):
            eff_x_range, eff_yobs_dx_cb, eff_lam_a = resolve_env(scope_node or self.doc.root)
            if eff_x_range is not None:
                res["X1"] = float(eff_x_range[0])
                res["X2"] = float(eff_x_range[1])
            if eff_lam_a is not None:
                res["Lam"] = float(eff_lam_a)
            if eff_yobs_dx_cb is not None:
                cbs["Yobs_dx_at"] = eff_yobs_dx_cb
        return cbs, res

    def _make_scoped_ctx(
        self,
        base_ctx: EvalContext,
        scope_node: AstNode | None,
        *,
        name_overrides: Mapping[str, Any] | None = None,
        extra_id_values: Mapping[int, float] | None = None,
        extra_callbacks: Mapping[str, Any] | None = None,
        extra_reserved: Mapping[str, float] | None = None,
    ) -> EvalContext:
        target_scope = scope_node or self.doc.root
        cbs, res = self._resolve_scope_env(target_scope, base_ctx.callbacks, base_ctx.reserved)
        if extra_callbacks:
            cbs.update(extra_callbacks)
        if extra_reserved:
            res.update(extra_reserved)
        if getattr(base_ctx, "_solver_doc", None) is not None:
            id_vals = dict(getattr(base_ctx, "_solver_id_values", None) or {})
            if extra_id_values:
                id_vals.update(extra_id_values)
            nm_ov = dict(getattr(base_ctx, "_solver_name_overrides", None) or {})
            if name_overrides:
                nm_ov.update(name_overrides)
            sub_ctx = build_scoped_eval_context(
                self.doc,
                id_vals,
                name_overrides=nm_ov or None,
                scope_node=target_scope,
                reserved=res,
                rng=base_ctx._rng_box[0],
                callbacks=cbs,
                param_esds=base_ctx.param_esds,
                id_esds=getattr(base_ctx, "_solver_id_esds", None),
            )
            sp_names = getattr(base_ctx, "_solver_param_names", None)
            sp_ids = getattr(base_ctx, "_solver_param_ids", None)
            if sp_names is not None:
                setattr(sub_ctx, "_solver_param_names", sp_names)
            if sp_ids is not None:
                setattr(sub_ctx, "_solver_param_ids", sp_ids)
            return sub_ctx
        merged_p = dict(base_ctx.params)
        if name_overrides:
            merged_p.update(name_overrides)
        out_ctx = EvalContext(
            params=merged_p,
            param_esds=dict(base_ctx.param_esds),
            functions=dict(base_ctx.functions),
            reserved=res,
            callbacks=cbs,
            resolve_param=base_ctx.resolve_param,
            resolve_error=base_ctx.resolve_error,
            get_attr=base_ctx.get_attr,
            prm_there=base_ctx.prm_there,
            obj_there=base_ctx.obj_there,
            eval_in_scope=base_ctx.eval_in_scope,
            is_bang_fixed=base_ctx.is_bang_fixed,
        )
        out_ctx.share_rng_from(base_ctx)
        return out_ctx

    def _eval_phase_cache(
        self,
        ctx: EvalContext,
    ) -> dict[int, tuple[UnitCell, np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
        cache: dict[int, tuple[UnitCell, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
        has_doc = getattr(ctx, "_solver_doc", None) is not None
        for p in self.phases:
            if has_doc:
                phase_ctx = self._make_scoped_ctx(ctx, p.str_node)
            else:
                phase_ctx = ctx
            cell = _eval_phase_cell(p, phase_ctx)
            l_mat = cell.orthogonalization_matrix
            l_inv = np.linalg.inv(l_mat)
            rl = cell.reciprocal_lengths
            cell_res = {
                "a": float(cell.a),
                "b": float(cell.b),
                "c": float(cell.c),
                "Lpa": float(cell.a),
                "Lpb": float(cell.b),
                "Lpc": float(cell.c),
                "al": float(cell.al),
                "be": float(cell.be),
                "ga": float(cell.ga),
                "A_star": float(rl[0]),
                "B_star": float(rl[1]),
                "C_star": float(rl[2]),
                "cell_volume": float(cell.volume),
            }
            phase_ctx.reserved.update(cell_res)
            if p.eval_site_fracs is not None:
                fracs = p.eval_site_fracs(phase_ctx)
            else:
                fracs = _eval_site_fracs_from_ast(p.site_nodes, phase_ctx)
            cache[p.phase_idx] = (cell, l_mat, l_inv, fracs)
        return cache

    @staticmethod
    def _resolve_site_ref_cart(
        ref: SiteRef,
        phase: PhaseStructureRef,
        l_mat: np.ndarray,
        site_fracs: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        op = phase.space_group.ops[ref.sym_op_idx]
        x_frac = site_fracs[ref.label]
        xf = op.R @ x_frac + op.t + np.asarray(ref.cell_shift, dtype=np.float64)
        return l_mat @ xf

    def _evaluate_geometry_and_interactions(
        self,
        base_ctx: EvalContext,
    ) -> tuple[
        dict[int, dict[str, float]],
        dict[str, float],
        dict[str, dict[str, float]],
        dict[int, float],
        dict[int, dict[str, float]],
    ]:
        phase_cache = self._eval_phase_cache(base_ctx)
        per_phase_cell_res: dict[int, dict[str, float]] = {}
        for p_idx, (cell, _l_mat, _l_inv, _fracs) in phase_cache.items():
            rl = cell.reciprocal_lengths
            per_phase_cell_res[p_idx] = {
                "a": float(cell.a),
                "b": float(cell.b),
                "c": float(cell.c),
                "Lpa": float(cell.a),
                "Lpb": float(cell.b),
                "Lpc": float(cell.c),
                "al": float(cell.al),
                "be": float(cell.be),
                "ga": float(cell.ga),
                "A_star": float(rl[0]),
                "B_star": float(rl[1]),
                "C_star": float(rl[2]),
                "cell_volume": float(cell.volume),
            }
        per_phase_named: dict[int, dict[str, float]] = {p.phase_idx: {} for p in self.phases}
        global_named: dict[str, float] = {}
        sg_values: dict[str, dict[str, float]] = {}
        extra_id_values: dict[int, float] = {}

        # 1. Geometric restraints & sites_geometry
        for gspec in self.geometric_specs:
            phase = self._phase_by_idx[gspec.phase_idx]
            _, l_mat, _, fracs = phase_cache[gspec.phase_idx]
            pts = [self._resolve_site_ref_cart(sr, phase, l_mat, fracs) for sr in gspec.sites]
            if gspec.kind == "sites_distance":
                val = compute_sites_distance(pts)
                per_phase_named[gspec.phase_idx][gspec.name] = val
                global_named[gspec.name] = val
            elif gspec.kind == "sites_angle":
                val = compute_sites_angle(pts)
                per_phase_named[gspec.phase_idx][gspec.name] = val
                global_named[gspec.name] = val
            elif gspec.kind == "sites_flatten":
                tol_ctx = (
                    self._make_scoped_ctx(base_ctx, gspec.scope_node)
                    if gspec.tol_expr is not None
                    else base_ctx
                )
                tol_val = _eval_opt_scalar(gspec.tol_expr, tol_ctx)
                val = compute_sites_flatten(pts, tol=0.0 if tol_val is None else tol_val)
                per_phase_named[gspec.phase_idx][gspec.name] = val
                global_named[gspec.name] = val
            elif gspec.kind == "sites_geometry":
                rec: dict[str, float] = {}
                if len(pts) >= 2:
                    rec["distance"] = compute_sites_distance(pts)
                if len(pts) >= 3:
                    rec["angle"] = compute_sites_angle(pts)
                if len(pts) >= 4:
                    rec["dihedral"] = compute_sites_dihedral(pts)
                sg_values[gspec.name] = rec

        # 2. Atomic interactions, ai_anti_bump, box_interaction
        for ispec in self.interaction_specs:
            phase = self._phase_by_idx[ispec.phase_idx]
            cell, l_mat, l_inv, fracs = phase_cache[ispec.phase_idx]
            i_ctx = self._make_scoped_ctx(base_ctx, ispec.scope_node)

            rad_val = _eval_opt_scalar(ispec.radius_expr, i_ctx)
            if rad_val is None and ispec.anti_bump_distance_expr is not None:
                rad_val = _eval_opt_scalar(ispec.anti_bump_distance_expr, i_ctx)
            ab_wt = _eval_opt_scalar(ispec.anti_bump_weight_expr, i_ctx)
            cn_raw = _eval_opt_scalar(ispec.closest_n_expr, i_ctx)
            closest_n = int(round(cn_raw)) if cn_raw is not None else None
            fn_raw = _eval_opt_scalar(ispec.from_n_expr, i_ctx)
            from_n = int(round(fn_raw)) if fn_raw is not None else None
            tn_raw = _eval_opt_scalar(ispec.to_n_expr, i_ctx)
            to_n = int(round(tn_raw)) if tn_raw is not None else None

            min_needed = 0
            if closest_n is not None:
                min_needed = max(min_needed, closest_n)
            if ispec.kind == "box_interaction" and to_n is not None:
                min_needed = max(min_needed, to_n + 1)

            # Fast batch neighbor precomputation for P1 `only_eq_0` `ai_closest_N`
            _p1_batch_nbrs: dict[str, list[tuple[float, str, int, tuple[int, int, int], np.ndarray]]] | None = None
            if (
                ispec.only_eq_0
                and not ispec.exclude_eq_0
                and len(phase.space_group.ops) == 1
                and rad_val is None
                and min_needed > 0
                and not (ispec.kind == "box_interaction" and from_n is None and to_n is None)
            ):
                _lbls_b = list(fracs.keys())
                _s2_mask = [i_b for i_b, l_b in enumerate(_lbls_b) if match_site_pattern(l_b, ispec.sites_2_pattern)]
                _n_b = len(_lbls_b)
                if _s2_mask and _n_b > 1:
                    _f_b = np.array([fracs[l_b] for l_b in _lbls_b], dtype=np.float64)
                    _r_b = _f_b @ l_mat.T
                    _sh1 = _SHIFTS_CACHE.get((1, 1, 1))
                    if _sh1 is None:
                        _g1, _g2, _g3 = np.meshgrid(
                            np.array([-1.0, 0.0, 1.0]),
                            np.array([-1.0, 0.0, 1.0]),
                            np.array([-1.0, 0.0, 1.0]),
                            indexing="ij",
                        )
                        _sh1 = np.column_stack((_g1.ravel(), _g2.ravel(), _g3.ravel()))
                        _SHIFTS_CACHE[(1, 1, 1)] = _sh1
                    _f2_b = _f_b[_s2_mask]
                    _bsh_b = np.round(_f_b[:, None, :] - _f2_b[None, :, :])  # (N1, N2, 3)
                    _df_b = (_f2_b[None, :, None, :] + _bsh_b[:, :, None, :] + _sh1[None, None, :, :]) - _f_b[:, None, None, :]
                    _dr_b = _df_b @ l_mat.T
                    _d_b = np.linalg.norm(_dr_b, axis=3)  # (N1, N2, 27)
                    _p1_batch_nbrs = {}
                    for _i1, _l1 in enumerate(_lbls_b):
                        if not match_site_pattern(_l1, ispec.sites_1_pattern):
                            continue
                        _di = _d_b[_i1]
                        _nz_j, _nz_s = np.nonzero(_di > 1e-6)
                        if _nz_j.size >= min_needed:
                            _d_hit = _di[_nz_j, _nz_s]
                            _ord = np.argsort(_d_hit, kind="mergesort")
                            _k_take = min(int(_ord.size), max(min_needed + 4, (closest_n or 0) + 2))
                            _sel = _ord[:_k_take]
                            _sj = _nz_j[_sel].tolist()
                            _ss = _nz_s[_sel].tolist()
                            _sd = _d_hit[_sel].tolist()
                            _sh_h = (_sh1[_nz_s[_sel]] + _bsh_b[_i1, _nz_j[_sel]]).tolist()
                            _pts_h = _r_b[_i1][None, :] + _dr_b[_i1, _nz_j[_sel], _nz_s[_sel]]
                            _lst_b: list[tuple[float, str, int, tuple[int, int, int], np.ndarray]] = []
                            for _q in range(_k_take):
                                _s2l = _lbls_b[_s2_mask[_sj[_q]]]
                                _sv = _sh_h[_q]
                                _nt = (int(round(_sv[0])), int(round(_sv[1])), int(round(_sv[2])))
                                if _s2l == _l1 and _nt == (0, 0, 0):
                                    continue
                                _lst_b.append((_sd[_q], _s2l, 0, _nt, _pts_h[_q]))
                            _lst_b.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                            if len(_lst_b) >= min_needed:
                                _p1_batch_nbrs[_l1] = _lst_b

            # Precompile ispec.eqn to C++ VM when supported (store on self._vm_ai_cache since ispec is frozen)
            _ai_vm_cache = getattr(self, "_vm_ai_cache", None)
            if _ai_vm_cache is None:
                _ai_vm_cache = {}
                self._vm_ai_cache = _ai_vm_cache
            _ai_vm_key = id(ispec)
            _ai_vm_pair = _ai_vm_cache.get(_ai_vm_key)
            if _ai_vm_pair is None and ispec.eqn is not None:
                try:
                    from crystra.inp._vm_bridge import compile_expr_to_vm, get_native_vm as _get_ai_vm

                    if _get_ai_vm() is not None:
                        _ai_res_keys = frozenset(
                            {"R", "Ri", "AI_R_CM", "a", "b", "c", "al", "be", "ga", "Lpa", "Lpb", "Lpc", "A_star", "B_star", "C_star", "cell_volume"}
                        )
                        _ai_cb_keys = frozenset(
                            {"AI_R", "AI_Angle", "AI_Cos_Angle", "AI_Flatten", "AI_Radius", "AI_No_Self_Inter_Calc", "AI_Weight"}
                        )
                        _ai_comp = compile_expr_to_vm(
                            ispec.eqn,
                            self.doc,
                            scope_node=ispec.scope_node or phase.str_node,
                            mode="scalar",
                            scalar_res_keys=_ai_res_keys,
                            callback_keys=_ai_cb_keys,
                            allow_callbacks=True,
                        )
                        _ai_vm_pair = (_ai_comp, _get_ai_vm()) if _ai_comp is not None else False
                    else:
                        _ai_vm_pair = False
                except Exception:
                    _ai_vm_pair = False
                _ai_vm_cache[_ai_vm_key] = _ai_vm_pair

            total = 0.0
            for s1_label, f1 in fracs.items():
                if not match_site_pattern(s1_label, ispec.sites_1_pattern):
                    continue
                r1 = l_mat @ f1
                if _p1_batch_nbrs is not None and s1_label in _p1_batch_nbrs:
                    nbrs = _p1_batch_nbrs[s1_label]
                else:
                    nbrs = _find_periodic_neighbors(
                        s1_label,
                        f1,
                        r1,
                        fracs,
                        phase.space_group,
                        cell,
                        l_mat,
                        sites_2_pattern=ispec.sites_2_pattern,
                        radius=rad_val,
                        only_eq_0=ispec.only_eq_0,
                        exclude_eq_0=ispec.exclude_eq_0,
                        no_self_interaction=(ispec.kind == "box_interaction" and ispec.no_self_interaction),
                        allow_same_site_diff_cell=False,
                        min_needed=min_needed,
                        max_box_mode=(ispec.kind == "box_interaction" and from_n is None and to_n is None),
                    )
                if closest_n is not None:
                    nbrs = nbrs[: max(0, closest_n)]
                if ispec.kind == "box_interaction" and (from_n is not None or to_n is not None):
                    i0 = max(0, from_n if from_n is not None else 0)
                    i1 = (to_n + 1) if to_n is not None else len(nbrs)
                    nbrs = nbrs[i0 : max(i0, i1)]

                if not nbrs:
                    continue

                dists = [n[0] for n in nbrs]
                pts_all = [r1] + [n[4] for n in nbrs]
                rel_vecs = [n[4] - r1 for n in nbrs]
                # AI_R_CM is the norm of the unweighted mean Cartesian (Angstrom) displacement from site_1
                if rel_vecs:
                    _sx = _sy = _sz = 0.0
                    for _rv in rel_vecs:
                        _sx += float(_rv[0])
                        _sy += float(_rv[1])
                        _sz += float(_rv[2])
                    _inv_cnt = 1.0 / float(len(rel_vecs) + 1)
                    ai_r_cm = math.sqrt(_sx * _sx + _sy * _sy + _sz * _sz) * _inv_cnt
                else:
                    ai_r_cm = 0.0

                def _ai_r(idx_val: float, _dists: list[float] = dists) -> float:
                    idx = int(idx_val)
                    return float(_dists[idx]) if 0 <= idx < len(_dists) else 0.0

                def _ai_cos_angle(i1_val: float, i2_val: float, _vecs: list[np.ndarray] = rel_vecs) -> float:
                    i1, i2 = int(i1_val), int(i2_val)
                    if not (0 <= i1 < len(_vecs) and 0 <= i2 < len(_vecs)):
                        return 0.0
                    v1, v2 = _vecs[i1], _vecs[i2]
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 < 1e-14 or n2 < 1e-14:
                        return 0.0
                    return max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))

                def _ai_angle(i1_val: float, i2_val: float, _cos_fn=_ai_cos_angle) -> float:
                    return math.degrees(math.acos(_cos_fn(i1_val, i2_val)))

                def _ai_flatten(tol_val: float, _pts: list[np.ndarray] = pts_all) -> float:
                    if len(_pts) < 4:
                        return 0.0
                    return compute_sites_flatten(_pts, tol=float(tol_val))

                def _ai_radius(_rv: float | None = rad_val) -> float:
                    return float(_rv) if _rv is not None else 0.0

                def _ai_no_self(_ns: bool = ispec.no_self_interaction) -> float:
                    return 1.0 if _ns else 0.0

                def _ai_weight() -> float:
                    return 1.0

                site_sum = 0.0
                if ispec.eqn is None:
                    for dist in dists:
                        if rad_val is not None and dist < rad_val:
                            term = (dist - rad_val) ** 2
                            if ab_wt is not None:
                                term *= ab_wt
                            site_sum += term
                else:
                    _used_vm_ai = False
                    if isinstance(_ai_vm_pair, tuple):
                        _ai_comp, _ai_vm_mod = _ai_vm_pair
                        try:
                            _n_bp = len(_ai_comp.base_prm_specs)
                            _bp_arr = np.empty(_n_bp, dtype=np.float64)
                            _bp_ok = True
                            _sv_map = getattr(base_ctx, "_solver_id_values", None)
                            for _sl, (_pid_a, _pnm_a, _al_a, _inv_a, _aci_a) in enumerate(_ai_comp.base_prm_specs):
                                if _sv_map is not None and _pid_a in _sv_map:
                                    _bp_arr[_sl] = float(_sv_map[_pid_a])
                                elif _al_a and _pnm_a in base_ctx.params:
                                    _bp_arr[_sl] = float(base_ctx.params[_pnm_a])
                                else:
                                    _pd_a = _ai_comp.base_pdefs[_sl] if _sl < len(_ai_comp.base_pdefs) else None
                                    _bp_arr[_sl] = float(_pd_a.initial_value) if _pd_a is not None else float(_inv_a)
                            if _bp_ok:
                                _rs_keys_a = [k for _kd, k in _ai_comp.res_scalar_specs]
                                _rs_arr = np.empty(len(_rs_keys_a), dtype=np.float64)
                                _r_sl = -1
                                _ri_sl = -1
                                _pcell_r = per_phase_cell_res.get(ispec.phase_idx, {})
                                for _si_a, _rk_a in enumerate(_rs_keys_a):
                                    if _rk_a == "R":
                                        _r_sl = _si_a
                                        _rs_arr[_si_a] = float(dists[0])
                                    elif _rk_a == "Ri":
                                        _ri_sl = _si_a
                                        _rs_arr[_si_a] = 0.0
                                    elif _rk_a == "AI_R_CM":
                                        _rs_arr[_si_a] = float(ai_r_cm)
                                    elif _rk_a in _pcell_r:
                                        _rs_arr[_si_a] = float(_pcell_r[_rk_a])
                                    elif _rk_a in base_ctx.reserved:
                                        _rs_arr[_si_a] = float(base_ctx.reserved[_rk_a])
                                    else:
                                        _bp_ok = False
                                        break
                                if _bp_ok:
                                    if _ai_comp.cb_names:
                                        _cb_map_tmp = {
                                            "AI_R": _ai_r,
                                            "AI_Angle": _ai_angle,
                                            "AI_Cos_Angle": _ai_cos_angle,
                                            "AI_Flatten": _ai_flatten,
                                            "AI_Radius": _ai_radius,
                                            "AI_No_Self_Inter_Calc": _ai_no_self,
                                            "AI_Weight": _ai_weight,
                                        }
                                        _cb_objs = [_cb_map_tmp[_ck] for _ck in _ai_comp.cb_names]
                                    else:
                                        _cb_objs = []
                                    _tmp_sum = 0.0
                                    _vm_prog = _ai_comp.program
                                    _vm_eval_fn = _ai_vm_mod.eval_scalar
                                    for ri, dist in enumerate(dists):
                                        if _r_sl >= 0:
                                            _rs_arr[_r_sl] = float(dist)
                                        if _ri_sl >= 0:
                                            _rs_arr[_ri_sl] = float(ri)
                                        _ok_e, _val_e = _vm_eval_fn(_vm_prog, _bp_arr, _rs_arr, _cb_objs)
                                        if not _ok_e or not math.isfinite(_val_e):
                                            _bp_ok = False
                                            break
                                        _tmp_sum += float(_val_e)
                                    if _bp_ok:
                                        site_sum += _tmp_sum
                                        _used_vm_ai = True
                        except Exception:
                            _used_vm_ai = False
                    if not _used_vm_ai:
                        loop_nm_ov: dict[str, Any] = {
                            "R": float(dists[0]),
                            "Ri": 0.0,
                            "AI_R_CM": float(ai_r_cm),
                        }
                        loop_cb = {
                            "AI_R": _ai_r,
                            "AI_Angle": _ai_angle,
                            "AI_Cos_Angle": _ai_cos_angle,
                            "AI_Flatten": _ai_flatten,
                            "AI_Radius": _ai_radius,
                            "AI_No_Self_Inter_Calc": _ai_no_self,
                            "AI_Weight": _ai_weight,
                        }
                        loop_ctx = self._make_scoped_ctx(
                            base_ctx,
                            ispec.scope_node,
                            name_overrides=loop_nm_ov,
                            extra_callbacks=loop_cb,
                            extra_reserved=loop_nm_ov,
                        )
                        res_dict = loop_ctx.reserved
                        p_dict = loop_ctx.params
                        for ri, dist in enumerate(dists):
                            d_f = float(dist)
                            ri_f = float(ri)
                            loop_nm_ov["R"] = d_f
                            loop_nm_ov["Ri"] = ri_f
                            res_dict["R"] = d_f
                            res_dict["Ri"] = ri_f
                            p_dict["R"] = d_f
                            p_dict["Ri"] = ri_f
                            val_ri = float(ispec.eqn.eval_float(loop_ctx))
                            if loop_ctx.break_flag:
                                break
                            site_sum += val_ri

                mult = phase.site_multiplicities.get(s1_label, 1)
                total += mult * site_sum

            per_phase_named[ispec.phase_idx][ispec.name] = total
            global_named[ispec.name] = total
            for pid in self._named_param_ids.get((ispec.phase_idx, ispec.name), ()):
                extra_id_values[pid] = total

        # 3. GRS interactions (Coelho-Cheary SIV / Ewald Coulomb + CAS repulsion)
        if self._grs_nodes_by_phase:
            from crystra.modules.grs_md import evaluate_phase_grs_interactions

            has_doc_ctx = getattr(base_ctx, "_solver_doc", None) is not None
            for p_idx, grs_nodes in self._grs_nodes_by_phase.items():
                phase = self._phase_by_idx.get(p_idx)
                if phase is None or p_idx not in phase_cache:
                    continue
                cell, _l_mat, _l_inv, fracs = phase_cache[p_idx]
                p_ctx = self._make_scoped_ctx(base_ctx, phase.str_node) if has_doc_ctx else base_ctx
                term_vals, site_vals = evaluate_phase_grs_interactions(
                    self.doc,
                    phase,
                    cell,
                    fracs,
                    p_ctx,
                    grs_nodes,
                )
                for tname, tval in term_vals.items():
                    per_phase_named[p_idx][tname] = tval
                    global_named[tname] = tval
                    for pid in self._named_param_ids.get((p_idx, tname), ()):
                        extra_id_values[pid] = tval
                for slbl, snode in phase.site_nodes.items():
                    inter_pd = snode.node_params.get("inter") or snode.attrs.get("inter")
                    if isinstance(inter_pd, ParamDef) and slbl in site_vals:
                        sval = float(site_vals[slbl])
                        extra_id_values[int(inter_pd.id)] = sval
                        per_phase_named[p_idx][inter_pd.name] = sval
                        global_named[inter_pd.name] = sval

        return per_phase_named, global_named, sg_values, extra_id_values, per_phase_cell_res

    def sites_geometry_callbacks(
        self,
        sg_values: Mapping[str, Mapping[str, float]],
    ) -> dict[str, Callable[..., float]]:
        """Return `Sites_Geometry_*` callbacks backed by pre-evaluated `sg_values`."""
        def _sg_dist(name: str) -> float:
            rec = sg_values.get(str(name))
            if rec is None or "distance" not in rec:
                raise RestraintError(f"Sites_Geometry_Distance: unknown or undersized sites_geometry {name!r}")
            return float(rec["distance"])

        def _sg_angle(name: str) -> float:
            rec = sg_values.get(str(name))
            if rec is None or "angle" not in rec:
                raise RestraintError(f"Sites_Geometry_Angle: unknown or undersized sites_geometry {name!r}")
            return float(rec["angle"])

        def _sg_dihedral(name: str) -> float:
            rec = sg_values.get(str(name))
            if rec is None or "dihedral" not in rec:
                raise RestraintError(f"Sites_Geometry_Dihedral_Angle: unknown or undersized sites_geometry {name!r}")
            return float(rec["dihedral"])

        return {
            "Sites_Geometry_Distance": _sg_dist,
            "Sites_Geometry_Angle": _sg_angle,
            "Sites_Geometry_Dihedral_Angle": _sg_dihedral,
        }

    def _resolve_bound_env(
        self,
        theta: np.ndarray,
        scope_node: AstNode | None = None,
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, float], dict[int, float]]:
        cbs = dict(self._bound_callbacks)
        res = dict(self._bound_reserved)
        qpa_names: dict[str, float] = {}
        qpa_id_vals: dict[int, float] = {}
        target_scope = scope_node or self.doc.root
        _cached_qpa_full = None
        if self._bound_problem is not None and theta.size == self._bound_problem.n_params:
            p_ctx = self._bound_problem._make_ctx(theta, scope_node=target_scope)
            if p_ctx.callbacks:
                cbs.update(p_ctx.callbacks)
            if p_ctx.reserved:
                res.update(p_ctx.reserved)
            ctx_qpa_ids = getattr(p_ctx, "_solver_qpa_id_values", None)
            if isinstance(ctx_qpa_ids, Mapping):
                qpa_id_vals.update(ctx_qpa_ids)
            _cached_qpa_full = getattr(p_ctx, "_solver_qpa_full", None)
        if _cached_qpa_full is not None:
            qn, qr, qids, qcbs = _cached_qpa_full
            if qn:
                qpa_names.update(qn)
            if qr:
                res.update(qr)
            if qids:
                qpa_id_vals.update(qids)
            if qcbs:
                cbs.update(qcbs)
        else:
            qpa_full = getattr(self._bound_problem, "qpa_full_env_provider", None)
            if callable(qpa_full):
                qn, qr, qids, qcbs = qpa_full(theta, target_scope)
                if qn:
                    qpa_names.update(qn)
                if qr:
                    res.update(qr)
                if qids:
                    qpa_id_vals.update(qids)
                if qcbs:
                    cbs.update(qcbs)
            else:
                qpa_prov = getattr(self._bound_problem, "qpa_env_provider", None)
                if callable(qpa_prov):
                    qn, qr = qpa_prov(theta, target_scope)
                    if qn:
                        qpa_names.update(qn)
                    if qr:
                        res.update(qr)
        cbs, res = self._resolve_scope_env(target_scope, cbs, res)
        return cbs, res, qpa_names, qpa_id_vals

    def _has_qpa_provider(self) -> bool:
        prob = self._bound_problem
        return prob is not None and (
            prob.qpa_env_provider is not None or prob.qpa_full_env_provider is not None
        )

    def _get_or_compile_vm_bundle(
        self,
        act: tuple[ActiveParamSpec, ...],
    ) -> Any:
        def_res_keys = getattr(self._bound_problem, "default_reserved", None)
        key = (
            len(act),
            tuple(id(sp) for sp in act),
            tuple(sorted(self._bound_reserved.keys())),
            tuple(sorted(def_res_keys.keys())) if def_res_keys else (),
        )
        cached = self._vm_bundle_cache.get(key)
        if cached is not None:
            cached_act, cached_bundle = cached
            if len(cached_act) == len(act) and all(a is b for a, b in zip(cached_act, act)):
                return cached_bundle
        from crystra.inp._vm_bridge import compile_problem_terms_bundle

        named_scalar_keys: set[str] = {
            rname for (_pidx, rname) in self._named_param_ids.keys() if rname
        }
        for gspec in self.geometric_specs:
            if gspec.kind == "sites_geometry":
                named_scalar_keys.add(f"__sg_distance__{gspec.name}")
                named_scalar_keys.add(f"__sg_angle__{gspec.name}")
                named_scalar_keys.add(f"__sg_dihedral__{gspec.name}")
            elif gspec.name:
                named_scalar_keys.add(gspec.name)
        for ispec in self.interaction_specs:
            if ispec.name:
                named_scalar_keys.add(ispec.name)
        for p in self.phases:
            for snode in p.site_nodes.values():
                ipd = snode.node_params.get("inter") or snode.attrs.get("inter")
                if isinstance(ipd, ParamDef) and ipd.name:
                    named_scalar_keys.add(ipd.name)

        _sg_geom_names = {g.name for g in self.geometric_specs if g.kind == "sites_geometry"}
        _sg_fn_prefix = {
            "Sites_Geometry_Distance": "__sg_distance__",
            "Sites_Geometry_Angle": "__sg_angle__",
            "Sites_Geometry_Dihedral_Angle": "__sg_dihedral__",
        }

        def _rewrite_sg_expr(ex_in: ExprNode) -> ExprNode:
            if not _sg_geom_names:
                return ex_in
            from dataclasses import is_dataclass, fields, replace as _dc_replace
            from crystra.inp.expr import CallNode, LiteralNode, VarNode

            def _walk(node: Any) -> Any:
                if isinstance(node, CallNode) and node.func in _sg_fn_prefix and len(node.args) == 1:
                    arg0 = node.args[0]
                    nm_arg = (
                        arg0.name
                        if isinstance(arg0, VarNode)
                        else (str(arg0.value) if isinstance(arg0, LiteralNode) else None)
                    )
                    if nm_arg is not None and nm_arg in _sg_geom_names:
                        return VarNode(
                            name=f"{_sg_fn_prefix[node.func]}{nm_arg}",
                            source_file=node.source_file,
                            source_line=node.source_line,
                        )
                if isinstance(node, (list, tuple)):
                    new_seq = [_walk(x) for x in node]
                    return tuple(new_seq) if isinstance(node, tuple) else new_seq
                if isinstance(node, dict):
                    return {k: _walk(v) for k, v in node.items()}
                if is_dataclass(node):
                    upd: dict[str, Any] = {}
                    for fld in fields(node):
                        old_v = getattr(node, fld.name)
                        new_v = _walk(old_v)
                        if new_v is not old_v:
                            upd[fld.name] = new_v
                    if upd:
                        return _dc_replace(node, **upd)
                return node

            return _walk(ex_in)

        act_names = {sp.name for sp in act if sp.name}
        res_keys = frozenset({
            "r_wp",
            "r_p",
            "r_exp",
            "gof",
            "r_wp_dash",
            "r_p_dash",
            "r_exp_dash",
            "weighted_Durbin_Watson",
            "Val",
            "Change",
            "Cycle_Iter",
            "Cycle",
            "Iter",
            "T",
            "Peak_Calculation_Step",
            "X1",
            "X2",
            "Lam",
            "Th",
            "Xo",
            "D_spacing",
            "R",
            "Ri",
            "a",
            "b",
            "c",
            "al",
            "be",
            "ga",
            "Lpa",
            "Lpb",
            "Lpc",
            "A_star",
            "B_star",
            "C_star",
            "cell_volume",
            "Cell_Volume",
            *named_scalar_keys,
            *self._bound_reserved.keys(),
            *(def_res_keys.keys() if def_res_keys else ()),
        }) - act_names
        terms = [
            (_rewrite_sg_expr(t.eqn), t.scope_node or self.doc.root, 0 if t.kind == "penalty" else 1)
            for t in self.objective_terms
        ]
        bundle = compile_problem_terms_bundle(
            terms,
            self.doc,
            act,
            scalar_res_keys=res_keys,
        )
        self._vm_bundle_cache[key] = (act, bundle)
        return bundle

    def _pack_vm_inputs(
        self,
        bundle: Any,
        theta_arr: np.ndarray,
        unref: tuple[ActiveParamSpec, ...],
        *,
        per_phase_cell_res: Mapping[int, Mapping[str, float]] | None = None,
        extra_id_vals: Mapping[int, float] | None = None,
        extra_named_vals: Mapping[str, float] | None = None,
        per_phase_named_vals: Mapping[int, Mapping[str, float]] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, float]]] | None:
        _unref_meta = getattr(bundle, "_cached_unref_idx_pids", None)
        if _unref_meta is None or _unref_meta[0] != id(unref):
            _unref_meta = (
                id(unref),
                tuple(
                    (idx_u, int(sp_u.param_id))
                    for idx_u, sp_u in enumerate(unref)
                    if sp_u.param_id is not None and (sp_u.param_def is None or sp_u.param_def.expr is None)
                ),
            )
            try:
                setattr(bundle, "_cached_unref_idx_pids", _unref_meta)
            except Exception:
                pass
        _unref_pairs_m = _unref_meta[1]
        _unref_sig_p = tuple((pid_u, float(unref[idx_u].value)) for idx_u, pid_u in _unref_pairs_m) if _unref_pairs_m else ()
        _bp_tpl_cache = getattr(bundle, "_cached_base_prm_tpl", None)
        if _bp_tpl_cache is not None and _bp_tpl_cache[0] == _unref_sig_p:
            base_prms = _bp_tpl_cache[1].copy()
            if extra_id_vals:
                _pid_slots = getattr(bundle, "_cached_pid_to_base_slots", None)
                if _pid_slots is None:
                    _pid_slots: dict[int, list[int]] = {}
                    for _sl_i, (_pid_s, _nm_s, _al_s, _iv_s, _ai_s) in enumerate(bundle.base_prm_specs):
                        _pid_slots.setdefault(int(_pid_s), []).append(_sl_i)
                    try:
                        setattr(bundle, "_cached_pid_to_base_slots", _pid_slots)
                    except Exception:
                        pass
                for _epid, _eval_p in extra_id_vals.items():
                    _sls = _pid_slots.get(int(_epid))
                    if _sls:
                        _fv_e = float(_eval_p)
                        for _sl_e in _sls:
                            base_prms[_sl_e] = _fv_e
        else:
            base_prms = np.empty(len(bundle.base_prm_specs), dtype=np.float64)
            unref_by_pid = {pid_u: val_u for pid_u, val_u in _unref_sig_p}
            for slot, (pid, _nm, _allow, init_v, _ai) in enumerate(bundle.base_prm_specs):
                base_prms[slot] = unref_by_pid.get(pid, init_v)
            try:
                setattr(bundle, "_cached_base_prm_tpl", (_unref_sig_p, base_prms.copy()))
            except Exception:
                pass
            if extra_id_vals:
                _pid_slots = getattr(bundle, "_cached_pid_to_base_slots", None)
                if _pid_slots is None:
                    _pid_slots = {}
                    for _sl_i, (_pid_s, _nm_s, _al_s, _iv_s, _ai_s) in enumerate(bundle.base_prm_specs):
                        _pid_slots.setdefault(int(_pid_s), []).append(_sl_i)
                    try:
                        setattr(bundle, "_cached_pid_to_base_slots", _pid_slots)
                    except Exception:
                        pass
                for _epid, _eval_p in extra_id_vals.items():
                    _sls = _pid_slots.get(int(_epid))
                    if _sls:
                        _fv_e = float(_eval_p)
                        for _sl_e in _sls:
                            base_prms[_sl_e] = _fv_e
        act_slots = bundle.active_to_base_slot
        if act_slots.size > 0:
            _act_slot_mode = getattr(bundle, "_cached_act_slot_mode", None)
            if _act_slot_mode is None:
                valid = act_slots >= 0
                if bool(np.all(valid)):
                    _act_slot_mode = (1, None)
                elif bool(np.any(valid)):
                    _act_slot_mode = (2, valid)
                else:
                    _act_slot_mode = (0, None)
                try:
                    setattr(bundle, "_cached_act_slot_mode", _act_slot_mode)
                except Exception:
                    pass
            if _act_slot_mode[0] == 1:
                base_prms[act_slots] = theta_arr
            elif _act_slot_mode[0] == 2:
                _v_m = _act_slot_mode[1]
                base_prms[act_slots[_v_m]] = theta_arr[_v_m]

        str_id_to_pidx = getattr(self, "_str_id_to_pidx_cache", None)
        if str_id_to_pidx is None:
            str_id_to_pidx = {id(p.str_node): p.phase_idx for p in self.phases}
            try:
                setattr(self, "_str_id_to_pidx_cache", str_id_to_pidx)
            except Exception:
                pass
        single_pidx = self.phases[0].phase_idx if len(self.phases) == 1 else None

        scope_pidxs = getattr(bundle, "_cached_scope_pidxs", None)
        if scope_pidxs is None or len(scope_pidxs) != len(bundle.unique_scopes):
            def _scope_pidx(sc_nd: AstNode | None) -> int | None:
                cur = sc_nd
                while cur is not None:
                    p_hit = str_id_to_pidx.get(id(cur))
                    if p_hit is not None:
                        return p_hit
                    cur = getattr(cur, "parent", None)
                return single_pidx
            scope_pidxs = [_scope_pidx(sc) for sc in bundle.unique_scopes]
            try:
                setattr(bundle, "_cached_scope_pidxs", scope_pidxs)
            except Exception:
                pass

        def_res = getattr(self._bound_problem, "default_reserved", None)
        live_res = getattr(self._bound_problem, "_live_solver_reserved", None)
        _env_sig_p: Any = None
        if not per_phase_named_vals and not extra_named_vals:
            _rs_tpl_cache = getattr(bundle, "_cached_rs_pack_tpl", None)
            _live_sig_p = tuple(sorted((str(k), float(v)) for k, v in live_res.items())) if live_res else ()
            if not per_phase_cell_res:
                _pcell_sig_p: Any = ()
            elif len(per_phase_cell_res) == 1:
                _pk_0, _pv_0 = next(iter(per_phase_cell_res.items()))
                _pcell_sig_p = (int(_pk_0), id(_pv_0), float(_pv_0.get("a", 0.0)), float(_pv_0.get("b", 0.0)), float(_pv_0.get("c", 0.0)))
            else:
                _pcell_sig_p = tuple((int(pk), tuple(sorted(pv.items()))) for pk, pv in sorted(per_phase_cell_res.items()))
            _env_sig_p = (
                _live_sig_p,
                _pcell_sig_p,
                id(def_res),
                id(self._bound_reserved),
            )
            if _rs_tpl_cache is not None and _rs_tpl_cache[0] == _env_sig_p:
                return base_prms, _rs_tpl_cache[1], _rs_tpl_cache[2]

        _all_empty_res = getattr(bundle, "_all_empty_res_specs_flag", None)
        if _all_empty_res is None:
            _fu_list_c = getattr(bundle, "factored_ufns", ())
            _all_empty_res = (
                all(not sp for sp in bundle.res_scalar_specs_per_term)
                and all(not fu.compiled_expr.res_scalar_specs for fu in _fu_list_c)
            )
            try:
                setattr(bundle, "_all_empty_res_specs_flag", _all_empty_res)
            except Exception:
                pass
        if _all_empty_res:
            _empty_rs_list = getattr(bundle, "_cached_empty_rs_list", None)
            if _empty_rs_list is None:
                _empty_f64 = getattr(bundle, "_empty_rs_f64", None)
                if _empty_f64 is None:
                    _empty_f64 = np.empty(0, dtype=np.float64)
                    try:
                        setattr(bundle, "_empty_rs_f64", _empty_f64)
                    except Exception:
                        pass
                _empty_rs_list = [_empty_f64] * len(bundle.res_scalar_specs_per_term)
                try:
                    setattr(bundle, "_cached_empty_rs_list", _empty_rs_list)
                except Exception:
                    pass
            return base_prms, _empty_rs_list, []

        scope_res_maps: list[dict[str, float]] = []
        _base_scope_rm_cache = getattr(self, "_base_scope_rm_cache", None)
        if _base_scope_rm_cache is None:
            _base_scope_rm_cache = {}
            setattr(self, "_base_scope_rm_cache", _base_scope_rm_cache)
        for sc, p_sc in zip(bundle.unique_scopes, scope_pidxs):
            _sc_ck = (id(sc), id(def_res), id(self._bound_reserved))
            _rm0 = _base_scope_rm_cache.get(_sc_ck)
            if _rm0 is None:
                init_res = dict(def_res) if def_res else {}
                init_res.update(self._bound_reserved)
                _cbs, _rm0 = self._resolve_scope_env(sc, self._bound_callbacks, init_res)
                _rm0.setdefault("Cycle_Iter", 0.0)
                _rm0.setdefault("Cycle", 0.0)
                _rm0.setdefault("Iter", 0.0)
                _rm0.setdefault("T", 0.0)
                _rm0.setdefault("Peak_Calculation_Step", 0.01)
                if len(_base_scope_rm_cache) < 256:
                    _base_scope_rm_cache[_sc_ck] = _rm0
            has_overlay = bool(
                (per_phase_cell_res and p_sc is not None and p_sc in per_phase_cell_res)
                or live_res
                or extra_named_vals
                or (per_phase_named_vals and p_sc is not None and p_sc in per_phase_named_vals)
            )
            if not has_overlay:
                scope_res_maps.append(_rm0)
            else:
                rm = dict(_rm0)
                if per_phase_cell_res and p_sc is not None and p_sc in per_phase_cell_res:
                    c_map = per_phase_cell_res[p_sc]
                    rm.update(c_map)
                    if "cell_volume" in c_map:
                        rm["Cell_Volume"] = float(c_map["cell_volume"])
                if live_res:
                    rm.update(live_res)
                if extra_named_vals:
                    rm.update(extra_named_vals)
                if per_phase_named_vals and p_sc is not None and p_sc in per_phase_named_vals:
                    rm.update(per_phase_named_vals[p_sc])
                scope_res_maps.append(rm)

        rs_list: list[np.ndarray] = []
        factored_keys = getattr(bundle, "factored_scalar_keys", frozenset())
        _empty_f64 = getattr(bundle, "_empty_rs_f64", None)
        if _empty_f64 is None:
            _empty_f64 = np.empty(0, dtype=np.float64)
            try:
                setattr(bundle, "_empty_rs_f64", _empty_f64)
            except Exception:
                pass
        for t_idx, specs_t in enumerate(bundle.res_scalar_specs_per_term):
            if not specs_t:
                rs_list.append(_empty_f64)
            else:
                sc = bundle.unique_scopes[bundle.scope_idx_per_term[t_idx]]
                rm = scope_res_maps[bundle.scope_idx_per_term[t_idx]]
                vals_t: list[float] = []
                for _knd, k in specs_t:
                    if k in factored_keys:
                        vals_t.append(0.0)
                    elif k in rm:
                        vals_t.append(float(rm[k]))
                    else:
                        found = self.doc._find_attr_on_scope(k, sc)
                        if isinstance(found, (int, float)) and not isinstance(found, bool):
                            vals_t.append(float(found))
                        elif found is not None:
                            return None
                        else:
                            vals_t.append(0.0)
                rs_list.append(np.asarray(vals_t, dtype=np.float64))
        if _env_sig_p is not None:
            try:
                setattr(bundle, "_cached_rs_pack_tpl", (_env_sig_p, rs_list, scope_res_maps))
            except Exception:
                pass
        return base_prms, rs_list, scope_res_maps

    def _eval_phase_site_jacobians(
        self,
        phase: PhaseStructureRef,
        cell: UnitCell,
        base_ctx: EvalContext,
        act: tuple[ActiveParamSpec, ...],
        theta_arr: np.ndarray,
    ) -> dict[int, np.ndarray]:
        """Compute exact ``(3, p_cnt)`` fractional coordinate Jacobians per ``SiteNode`` index."""
        p_cnt = len(act)
        out: dict[int, np.ndarray] = {}
        seq_sites = phase.site_nodes_seq or tuple(phase.site_nodes.values())
        if p_cnt == 0 or not seq_sites:
            return out

        if phase.rigid_coordinator is None:
            const_sj_cache = getattr(self, "_const_site_jacs_cache", None)
            if const_sj_cache is None:
                const_sj_cache = {}
                setattr(self, "_const_site_jacs_cache", const_sj_cache)
            csj_key = (id(act), p_cnt, phase.phase_idx)
            csj_hit = const_sj_cache.get(csj_key)
            if csj_hit is not None:
                return csj_hit
            all_const_expr = all(
                not isinstance(sn.node_params.get(ax_k), ParamDef) or sn.node_params.get(ax_k).expr is None
                for sn in seq_sites
                for ax_k in ("x", "y", "z")
            )
            if all_const_expr:
                pid_to_col_c: dict[int, int] = {
                    int(sp_c.param_id): j_c for j_c, sp_c in enumerate(act) if sp_c.param_id is not None
                }
                for si, sn in enumerate(seq_sites):
                    j_site_c = np.zeros((3, p_cnt), dtype=np.float64)
                    for ax_i, ax_k in enumerate(("x", "y", "z")):
                        pd = sn.node_params.get(ax_k)
                        if isinstance(pd, ParamDef):
                            cj = pid_to_col_c.get(int(pd.id))
                            if cj is not None:
                                j_site_c[ax_i, cj] = 1.0
                    out[si] = j_site_c
                const_sj_cache[csj_key] = out
                return out

        pid_to_col: dict[int, int] = {}
        for j_c, sp_c in enumerate(act):
            if sp_c.param_id is not None:
                pid_to_col[int(sp_c.param_id)] = j_c

        rigid_jacs: dict[str, np.ndarray] = {}
        if phase.rigid_coordinator is not None:
            p_ctx = self._make_scoped_ctx(base_ctx, phase.str_node)
            _rpos, rigid_jacs = phase.rigid_coordinator.evaluate_all_with_jacobian(
                p_ctx,
                param_specs=list(act),
                cell=cell,
                doc=self.doc,
            )

        p_ctx = self._make_scoped_ctx(base_ctx, phase.str_node)
        rl_c = cell.reciprocal_lengths
        cell_res = {
            "a": float(cell.a), "b": float(cell.b), "c": float(cell.c),
            "al": float(cell.al), "be": float(cell.be), "ga": float(cell.ga),
            "Lpa": float(cell.a), "Lpb": float(cell.b), "Lpc": float(cell.c),
            "A_star": float(rl_c[0]), "B_star": float(rl_c[1]), "C_star": float(rl_c[2]),
            "cell_volume": float(cell.volume), "Cell_Volume": float(cell.volume),
        }
        p_ctx.reserved.update(cell_res)

        for si, sn in enumerate(seq_sites):
            if sn.site_name in rigid_jacs:
                out[si] = np.asarray(rigid_jacs[sn.site_name], dtype=np.float64)
                continue
            j_site = np.zeros((3, p_cnt), dtype=np.float64)
            for ax_i, ax_k in enumerate(("x", "y", "z")):
                pd = sn.node_params.get(ax_k)
                if not isinstance(pd, ParamDef):
                    continue
                if pd.expr is None:
                    cj = pid_to_col.get(int(pd.id))
                    if cj is not None:
                        j_site[ax_i, cj] = 1.0
                else:
                    dep_cols: list[int] = []
                    for j_c, sp_c in enumerate(act):
                        if sp_c.name and sp_c.name in pd.expr.referenced_params(self.doc.functions):
                            dep_cols.append(j_c)
                    if not dep_cols:
                        continue
                    for j_c in dep_cols:
                        sp_c = act[j_c]
                        h_fd = max(1e-6 * max(1.0, abs(float(theta_arr[j_c]))), sp_c.del_step)
                        th_p, th_m = theta_arr.copy(), theta_arr.copy()
                        th_p[j_c] += h_fd
                        th_m[j_c] -= h_fd
                        cb_p, res_p, qn_p, qid_p = self._resolve_bound_env(th_p, scope_node=self.doc.root)
                        cb_m, res_m, qn_m, qid_m = self._resolve_bound_env(th_m, scope_node=self.doc.root)
                        bc_p = _make_ctx_from_theta(
                            self.doc, th_p, act, self._bound_unrefined_specs,
                            scope_node=self.doc.root, name_overrides=qn_p or None,
                            extra_id_values=qid_p or None, callbacks=cb_p or None, reserved=res_p or None,
                        )
                        bc_m = _make_ctx_from_theta(
                            self.doc, th_m, act, self._bound_unrefined_specs,
                            scope_node=self.doc.root, name_overrides=qn_m or None,
                            extra_id_values=qid_m or None, callbacks=cb_m or None, reserved=res_m or None,
                        )
                        cp = self._make_scoped_ctx(bc_p, sn)
                        cm = self._make_scoped_ctx(bc_m, sn)
                        cp.reserved.update(cell_res)
                        cm.reserved.update(cell_res)
                        j_site[ax_i, j_c] = (float(pd.expr.eval_float(cp)) - float(pd.expr.eval_float(cm))) / (2.0 * h_fd)
            out[si] = j_site
        return out

    def evaluate_native(
        self,
        theta: np.ndarray,
        *,
        active_specs: Sequence[ActiveParamSpec] | None = None,
        unrefined_specs: Sequence[ActiveParamSpec] | None = None,
        compute_rest_jac: bool = False,
        compute_pen_derivs: bool = False,
        compute_pen_hess: bool | None = None,
    ) -> tuple[RestraintEvalResult, np.ndarray | None, np.ndarray | None, np.ndarray | None] | None:
        """Evaluate pure ``objective_terms`` in C++ VM + sparse ``Dual<double>`` AD, or return ``None``."""
        vm_mod = _get_native_vm()
        if vm_mod is None:
            return None
        if self._has_qpa_provider():
            return None

        act = (
            self._bound_active_specs
            if (active_specs is None or active_specs is self._bound_active_specs)
            else (active_specs if isinstance(active_specs, tuple) else tuple(active_specs))
        )
        unref_raw = (
            self._bound_unrefined_specs
            if (unrefined_specs is None or unrefined_specs is self._bound_unrefined_specs)
            else unrefined_specs
        )
        unref = unref_raw if isinstance(unref_raw, tuple) else tuple(unref_raw)
        th_arr = np.asarray(theta, dtype=np.float64)
        p_cnt = len(act)
        if th_arr.shape != (p_cnt,):
            return None

        if not self.objective_terms:
            if self.geometric_specs or self.interaction_specs or self._grs_nodes_by_phase:
                return None
            empty_f = np.zeros(0, dtype=np.float64)
            res0 = RestraintEvalResult(
                penalty_scalars=empty_f,
                restraint_residuals=empty_f,
                named_values={},
                sites_geometry_values={},
            )
            return (
                res0,
                np.zeros((0, p_cnt), dtype=np.float64) if compute_rest_jac else None,
                np.zeros(p_cnt, dtype=np.float64) if compute_pen_derivs else None,
                np.zeros(p_cnt, dtype=np.float64) if compute_pen_derivs else None,
            )

        bundle = self._get_or_compile_vm_bundle(act)
        if bundle is None:
            return None

        _live_res_ref = getattr(self._bound_problem, "_live_solver_reserved", None)
        _live_res_key = (
            tuple(sorted((str(k), float(v)) for k, v in _live_res_ref.items()))
            if _live_res_ref
            else ()
        )
        if unref:
            _uk_cache = getattr(bundle, "_unref_key_meta", None)
            if _uk_cache is None or (_uk_cache[0] is not unref_raw and _uk_cache[0] is not unref) or _uk_cache[3] != len(unref):
                _dyn_u = tuple(
                    (idx_u, u_s)
                    for idx_u, u_s in enumerate(unref)
                    if u_s.val_on_continue_expr is not None
                    or u_s.update_expr is not None
                    or u_s.rand_xyz_expr is not None
                )
                _stat_u = tuple(float(u_s.value) for u_s in unref)
                _uk_cache = (unref_raw, _dyn_u, _stat_u, len(unref))
                try:
                    setattr(bundle, "_unref_key_meta", _uk_cache)
                except Exception:
                    pass
            _dyn_u, _stat_u = _uk_cache[1], _uk_cache[2]
            if not _dyn_u:
                _unref_vals_key = _stat_u
            else:
                _unref_vals_key = (_stat_u, tuple(float(u_s.value) for _iu, u_s in _dyn_u))
        else:
            _unref_vals_key = ()
        _en_base_key = (
            id(bundle),
            th_arr.tobytes(),
            _unref_vals_key,
            _live_res_key,
        )
        _en_cache = getattr(self, "_eval_native_res_cache", None)
        if _en_cache is None:
            _en_cache = {}
            setattr(self, "_eval_native_res_cache", _en_cache)
        _en_hit = _en_cache.get(_en_base_key)
        if _en_hit is not None:
            _hrj_c, _hpd_c, _out_c = _en_hit
            if (not compute_rest_jac or _hrj_c) and (not compute_pen_derivs or _hpd_c):
                if bool(compute_rest_jac) == _hrj_c and bool(compute_pen_derivs) == _hpd_c:
                    return _out_c
                return (
                    _out_c[0],
                    _out_c[1] if compute_rest_jac else None,
                    _out_c[2] if compute_pen_derivs else None,
                    _out_c[3] if compute_pen_derivs else None,
                )
        if len(_en_cache) > 64:
            _en_cache.clear()

        need_derivs = bool(compute_rest_jac or compute_pen_derivs)
        has_inter_or_grs = bool(self.geometric_specs or self.interaction_specs or self._grs_nodes_by_phase)
        _ncr_c = getattr(bundle, "_needs_cell_res_cached", None)
        if _ncr_c is None:
            _CELL_RES_KEYS = frozenset(
                {"a", "b", "c", "al", "be", "ga", "Lpa", "Lpb", "Lpc", "A_star", "B_star", "C_star", "cell_volume", "Cell_Volume"}
            )
            _ncr_c = has_inter_or_grs or any(
                k in _CELL_RES_KEYS
                for specs_t in bundle.res_scalar_specs_per_term
                for _knd, k in specs_t
            ) or any(
                k in _CELL_RES_KEYS
                for fu in getattr(bundle, "factored_ufns", ())
                for _knd, k in fu.compiled_expr.res_scalar_specs
            )
            try:
                setattr(bundle, "_needs_cell_res_cached", _ncr_c)
            except Exception:
                pass
        needs_cell_res = _ncr_c

        per_phase_cell_res: dict[int, dict[str, float]] | None = None
        extra_id_vals: dict[int, float] = {}
        extra_named_vals: dict[str, float] = {}
        per_phase_named_vals: dict[int, dict[str, float]] = {}
        sg_values_nat: dict[str, dict[str, float]] = {}
        # Map (phase_idx, name) -> (value, grad_theta, hess_diag_theta)
        named_theta_derivs: dict[tuple[int, str], tuple[float, np.ndarray, np.ndarray]] = {}
        _ai_ab_hess_calls: list[tuple[Any, ...]] = []
        _ai_sg_hess_calls: list[tuple[Any, ...]] = []

        cell_act_cols: list[int] = []
        if needs_cell_res and self.phases:
            _base_ctx_box: list[Any] = [None]
            _has_doc_box: list[bool] = [False]
            _quick_id_box: list[dict[int, float] | None] = [None]

            def _get_quick_id_vals() -> dict[int, float]:
                qmap = _quick_id_box[0]
                if qmap is not None:
                    return qmap
                if _base_ctx_box[0] is not None:
                    _bv = getattr(_base_ctx_box[0], "_solver_id_values", None)
                    if isinstance(_bv, dict):
                        _quick_id_box[0] = _bv
                        return _bv
                qmap = {}
                for _u_q in unref:
                    if _u_q.param_id is not None:
                        qmap[int(_u_q.param_id)] = float(_u_q.value)
                for _j_q, _sp_q in enumerate(act):
                    if _sp_q.param_id is not None:
                        qmap[int(_sp_q.param_id)] = float(th_arr[_j_q])
                _quick_id_box[0] = qmap
                return qmap

            def _get_base_ctx_nat() -> tuple[EvalContext, bool]:
                bctx = _base_ctx_box[0]
                if bctx is not None:
                    return bctx, _has_doc_box[0]
                eff_cbs_n, eff_res_n, _eff_qn_n, _eff_qids_n = self._resolve_bound_env(th_arr, scope_node=self.doc.root)
                bctx = _make_ctx_from_theta(
                    self.doc,
                    th_arr,
                    act,
                    unref,
                    scope_node=self.doc.root,
                    name_overrides=_eff_qn_n or None,
                    extra_id_values=_eff_qids_n or None,
                    callbacks=eff_cbs_n or None,
                    reserved=eff_res_n or None,
                )
                hd = getattr(bctx, "_solver_doc", None) is not None
                _base_ctx_box[0] = bctx
                _has_doc_box[0] = hd
                return bctx, hd
            per_phase_cell_res = {}
            phase_cache_nat: dict[int, tuple[UnitCell, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
            _fast_fracs_bufs: dict[int, np.ndarray] = {}
            _fast_fracs_lbls: dict[int, tuple[str, ...]] = {}
            _cell_mat_cache = getattr(self, "_cell_mat_cache", None)
            if _cell_mat_cache is None:
                _cell_mat_cache = {}
                setattr(self, "_cell_mat_cache", _cell_mat_cache)
            _const_cell_cache = getattr(self, "_const_cell_cache", None)
            if _const_cell_cache is None:
                _const_cell_cache = {}
                setattr(self, "_const_cell_cache", _const_cell_cache)
            _act_pid_set_c = getattr(bundle, "_act_pid_set_c", None)
            if _act_pid_set_c is None:
                _act_pid_set_c = frozenset(int(sp_c.param_id) for sp_c in act if sp_c.param_id is not None)
                try:
                    setattr(bundle, "_act_pid_set_c", _act_pid_set_c)
                except Exception:
                    pass
            for p_ref in self.phases:
                _cc_flag = getattr(p_ref, "_is_const_cell_cache_key", None)
                if _cc_flag is None or _cc_flag[0] is not _act_pid_set_c:
                    _is_cc = all(
                        (not isinstance(cp, ParamDef))
                        or (cp.expr is None and int(cp.id) not in _act_pid_set_c)
                        for cp in p_ref.cell_param_defs.values()
                    )
                    _cc_pids = tuple(
                        int(cp.id) for cp in p_ref.cell_param_defs.values() if isinstance(cp, ParamDef)
                    )
                    _cc_flag = (_act_pid_set_c, _is_cc, _cc_pids)
                    try:
                        setattr(p_ref, "_is_const_cell_cache_key", _cc_flag)
                    except Exception:
                        pass
                _is_cc, _cc_pids = _cc_flag[1], _cc_flag[2]
                if _is_cc:
                    if _cc_pids:
                        _qids_c = _get_quick_id_vals()
                        _unref_cell_sig = tuple((pid_c, _qids_c.get(pid_c)) for pid_c in _cc_pids)
                    else:
                        _unref_cell_sig = ()
                else:
                    _unref_cell_sig = None
                _cc_hit = _const_cell_cache.get((p_ref.phase_idx, _unref_cell_sig)) if _is_cc else None
                if _cc_hit is not None:
                    cell_p, c_res_p, l_mat_p, l_inv_p = _cc_hit
                    p_ctx = None
                else:
                    _fc_plan = getattr(p_ref, "_fast_cell_plan", None)
                    if _fc_plan is None or _fc_plan[0] is not _act_pid_set_c or len(_fc_plan[1]) != len(act):
                        _cell_pds_map = p_ref.cell_param_defs
                        _all_cell_plain = all(
                            (not isinstance(cp, ParamDef)) or (cp.expr is None)
                            for cp in _cell_pds_map.values()
                        )
                        if _all_cell_plain:
                            _pid_to_col_c = {
                                int(sp_c.param_id): j_c
                                for j_c, sp_c in enumerate(act)
                                if sp_c.param_id is not None
                            }
                            _c_slots: list[tuple[str, int, int, float]] = []
                            _c_lits: dict[str, float] = {}
                            for _ck_c, _cp_c in _cell_pds_map.items():
                                if isinstance(_cp_c, ParamDef):
                                    _cj_c = _pid_to_col_c.get(int(_cp_c.id), -1)
                                    _c_slots.append((str(_ck_c), _cj_c, int(_cp_c.id), float(_cp_c.initial_value)))
                                else:
                                    _c_lits[str(_ck_c)] = float(_cp_c)
                            _fc_plan = (_act_pid_set_c, act, (tuple(_c_slots), _c_lits))
                        else:
                            _fc_plan = (_act_pid_set_c, act, None)
                        try:
                            object.__setattr__(p_ref, "_fast_cell_plan", _fc_plan)
                        except Exception:
                            pass
                    if _fc_plan[2] is not None:
                        _c_slots, _c_lits = _fc_plan[2]
                        _c_vals_f = dict(_c_lits)
                        _qids_cf = _get_quick_id_vals() if any(_cj_c < 0 for _, _cj_c, _, _ in _c_slots) else None
                        for _ck_c, _cj_c, _cpid_c, _civ_c in _c_slots:
                            if _cj_c >= 0:
                                _c_vals_f[_ck_c] = float(th_arr[_cj_c])
                            else:
                                assert _qids_cf is not None
                                _c_vals_f[_ck_c] = float(_qids_cf.get(_cpid_c, _civ_c))
                        cell_p = UnitCell.from_space_group(p_ref.space_group, _c_vals_f, use_system_angles=True)
                        p_ctx = None
                    else:
                        _bctx_c, _hdoc_c = _get_base_ctx_nat()
                        p_ctx = self._make_scoped_ctx(_bctx_c, p_ref.str_node) if _hdoc_c else _bctx_c
                        cell_p = _eval_phase_cell(p_ref, p_ctx)
                    _c_dims_k = (
                        round(float(cell_p.a), 12),
                        round(float(cell_p.b), 12),
                        round(float(cell_p.c), 12),
                        round(float(cell_p.al), 12),
                        round(float(cell_p.be), 12),
                        round(float(cell_p.ga), 12),
                    )
                    _cm_hit = _cell_mat_cache.get(_c_dims_k)
                    if _cm_hit is not None:
                        c_res_p, l_mat_p, l_inv_p = _cm_hit
                    else:
                        rl_p = cell_p.reciprocal_lengths
                        c_res_p = {
                            "a": float(cell_p.a), "b": float(cell_p.b), "c": float(cell_p.c),
                            "Lpa": float(cell_p.a), "Lpb": float(cell_p.b), "Lpc": float(cell_p.c),
                            "al": float(cell_p.al), "be": float(cell_p.be), "ga": float(cell_p.ga),
                            "A_star": float(rl_p[0]), "B_star": float(rl_p[1]), "C_star": float(rl_p[2]),
                            "cell_volume": float(cell_p.volume), "Cell_Volume": float(cell_p.volume),
                        }
                        l_mat_p = cell_p.orthogonalization_matrix
                        l_inv_p = np.linalg.inv(l_mat_p)
                        if len(_cell_mat_cache) > 64:
                            _cell_mat_cache.clear()
                        _cell_mat_cache[_c_dims_k] = (c_res_p, l_mat_p, l_inv_p)
                    if _is_cc:
                        _const_cell_cache[(p_ref.phase_idx, _unref_cell_sig)] = (cell_p, c_res_p, l_mat_p, l_inv_p)
                per_phase_cell_res[p_ref.phase_idx] = c_res_p
                if has_inter_or_grs:
                    _fast_fracs_done = False
                    _can_fast_fracs_p = (p_ref.eval_site_fracs is None)
                    if not _can_fast_fracs_p and not self._has_qpa_provider() and p_ref.rigid_coordinator is None:
                        _str_ch_f = getattr(p_ref.str_node, "children", ()) if p_ref.str_node is not None else ()
                        _can_fast_fracs_p = not any(
                            getattr(ch_f, "node_type", None) in (
                                "rigid", "z_matrix", "append_cartesian", "append_fractional",
                                "point_for_site", "rotate", "translate",
                            )
                            for ch_f in _str_ch_f
                        )
                    if _can_fast_fracs_p:
                        _seq_s_f = p_ref.site_nodes_seq or tuple(p_ref.site_nodes.values())
                        _sf_plan = getattr(p_ref, "_fast_site_fracs_plan", None)
                        if _sf_plan is None or len(_sf_plan[0]) != len(act) or (_sf_plan[0] is not act and _sf_plan[0] != act):
                            if all(
                                not isinstance(sn_f.node_params.get(ax_f), ParamDef)
                                or sn_f.node_params.get(ax_f).expr is None
                                for sn_f in _seq_s_f
                                for ax_f in ("x", "y", "z")
                            ):
                                _pid_to_col_f = {
                                    int(sp_f.param_id): j_f
                                    for j_f, sp_f in enumerate(act)
                                    if sp_f.param_id is not None
                                }
                                _rows_f = []
                                _lbls_f = []
                                _cidx_mat = np.full((len(_seq_s_f), 3), -1, dtype=np.int64)
                                _init_mat = np.zeros((len(_seq_s_f), 3), dtype=np.float64)
                                _unref_slots_f: list[tuple[int, int, int, float]] = []
                                for _ri_f, sn_f in enumerate(_seq_s_f):
                                    _lbls_f.append(sn_f.site_name)
                                    _axes_f = []
                                    for _ai_f, ax_f in enumerate(("x", "y", "z")):
                                        pd_f = sn_f.node_params.get(ax_f)
                                        if isinstance(pd_f, ParamDef):
                                            cj_f = _pid_to_col_f.get(int(pd_f.id), -1)
                                            _axes_f.append((cj_f, int(pd_f.id), float(pd_f.initial_value)))
                                            _cidx_mat[_ri_f, _ai_f] = cj_f
                                            _init_mat[_ri_f, _ai_f] = float(pd_f.initial_value)
                                            if cj_f < 0:
                                                _unref_slots_f.append((_ri_f, _ai_f, int(pd_f.id), float(pd_f.initial_value)))
                                        else:
                                            _iv_f = float(pd_f) if pd_f is not None else 0.0
                                            _axes_f.append((-1, -1, _iv_f))
                                            _init_mat[_ri_f, _ai_f] = _iv_f
                                    _rows_f.append((sn_f.site_name, tuple(_axes_f)))
                                _all_act_f = bool(np.all(_cidx_mat >= 0))
                                _act_pos_mask = (_cidx_mat >= 0) if not _all_act_f else None
                                _act_cols_sel = _cidx_mat[_act_pos_mask] if _act_pos_mask is not None else None
                                _sf_plan = (act, (tuple(_lbls_f), _cidx_mat, _init_mat, tuple(_unref_slots_f), _all_act_f, _act_pos_mask, _act_cols_sel))
                            else:
                                _sf_plan = (act, None)
                            try:
                                object.__setattr__(p_ref, "_fast_site_fracs_plan", _sf_plan)
                            except Exception:
                                pass
                        if _sf_plan[1] is not None:
                            _lbls_f, _cidx_mat, _init_mat, _unref_slots_f, _all_act_f, _act_pos_mask, _act_cols_sel = _sf_plan[1]
                            if _all_act_f:
                                _buf_f = np.ascontiguousarray(th_arr[_cidx_mat], dtype=np.float64)
                            else:
                                _buf_f = _init_mat.copy()
                                if _act_cols_sel is not None and _act_cols_sel.size > 0:
                                    _buf_f[_act_pos_mask] = th_arr[_act_cols_sel]
                                if _unref_slots_f:
                                    _id_v_f = _get_quick_id_vals()
                                    for _ri_u, _ai_u, _pid_u, _iv_u in _unref_slots_f:
                                        _buf_f[_ri_u, _ai_u] = _id_v_f.get(_pid_u, _iv_u)
                            fracs_p = {_lbl_u: _buf_f[_ri_u] for _ri_u, _lbl_u in enumerate(_lbls_f)}
                            _fast_fracs_bufs[p_ref.phase_idx] = _buf_f
                            _fast_fracs_lbls[p_ref.phase_idx] = _lbls_f
                            _fast_fracs_done = True
                    if not _fast_fracs_done:
                        _bctx_f, _hdoc_f = _get_base_ctx_nat()
                        if p_ctx is None:
                            p_ctx = self._make_scoped_ctx(_bctx_f, p_ref.str_node) if _hdoc_f else _bctx_f
                        if p_ctx is not _bctx_f:
                            p_ctx.reserved.update(c_res_p)
                        if p_ref.eval_site_fracs is not None:
                            fracs_p = p_ref.eval_site_fracs(p_ctx)
                        else:
                            fracs_p = _eval_site_fracs_from_ast(p_ref.site_nodes, p_ctx)
                    phase_cache_nat[p_ref.phase_idx] = (cell_p, l_mat_p, l_inv_p, fracs_p)

            if has_inter_or_grs:
                _cell_meta = getattr(bundle, "_cached_cell_act_meta", None)
                if _cell_meta is None:
                    act_names_set = {sp.name for sp in act if sp.name}
                    cell_pid_set: set[int] = set()
                    cell_expr_names: set[str] = set()
                    _non_act_cell_deriv_blk = False
                    for p_ref in self.phases:
                        if not self.geometric_specs and not self.interaction_specs and p_ref.phase_idx not in self._grs_nodes_by_phase:
                            continue
                        for cp in p_ref.cell_param_defs.values():
                            if isinstance(cp, ParamDef):
                                cell_pid_set.add(int(cp.id))
                                if cp.expr is not None:
                                    refs_cp = cp.expr.referenced_params(self.doc.functions)
                                    if any(rn not in act_names_set for rn in refs_cp):
                                        _non_act_cell_deriv_blk = True
                                    cell_expr_names.update(refs_cp)
                    for gspec_d in self.geometric_specs:
                        if isinstance(gspec_d.tol_expr, ExprNode):
                            cell_expr_names.update(gspec_d.tol_expr.referenced_params(self.doc.functions))
                        elif isinstance(gspec_d.tol_expr, ParamDef):
                            cell_pid_set.add(int(gspec_d.tol_expr.id))
                    for ispec_d in self.interaction_specs:
                        for ex_d in (
                            ispec_d.radius_expr,
                            ispec_d.anti_bump_distance_expr,
                            ispec_d.anti_bump_weight_expr,
                            ispec_d.closest_n_expr,
                            ispec_d.from_n_expr,
                            ispec_d.to_n_expr,
                            ispec_d.eqn,
                        ):
                            if isinstance(ex_d, ExprNode):
                                cell_expr_names.update(ex_d.referenced_params(self.doc.functions))
                            elif isinstance(ex_d, ParamDef):
                                cell_pid_set.add(int(ex_d.id))
                    for g_nodes_d in self._grs_nodes_by_phase.values():
                        for g_nd in g_nodes_d:
                            if getattr(g_nd, "eqn", None) is not None:
                                cell_expr_names.update(g_nd.eqn.referenced_params(self.doc.functions))
                            for av_d in getattr(g_nd, "attrs", {}).values():
                                if isinstance(av_d, ParamDef):
                                    cell_pid_set.add(int(av_d.id))
                                    if av_d.expr is not None:
                                        cell_expr_names.update(av_d.expr.referenced_params(self.doc.functions))
                    _cac_list: list[int] = []
                    for j_ca, sp_ca in enumerate(act):
                        if (sp_ca.param_id is not None and int(sp_ca.param_id) in cell_pid_set) or (
                            sp_ca.name and sp_ca.name in cell_expr_names
                        ):
                            _cac_list.append(j_ca)
                    _cell_meta = (tuple(_cac_list), _non_act_cell_deriv_blk)
                    try:
                        setattr(bundle, "_cached_cell_act_meta", _cell_meta)
                    except Exception:
                        pass
                if need_derivs:
                    if _cell_meta[1]:
                        return None
                    cell_act_cols.extend(_cell_meta[0])

                from crystra.modules._native_bridge import get_native_domain

                dom_nat = get_native_domain()
                site_jacs_by_phase: dict[int, dict[int, np.ndarray]] = {}
                if need_derivs:
                    for p_ref in self.phases:
                        if p_ref.phase_idx in phase_cache_nat:
                            c_p = phase_cache_nat[p_ref.phase_idx][0]
                            _bctx_sj = _base_ctx_box[0]
                            if _bctx_sj is None and (p_ref.rigid_coordinator is not None or bool(getattr(p_ref, "has_local_site_exprs", False))):
                                _bctx_sj, _ = _get_base_ctx_nat()
                            site_jacs_by_phase[p_ref.phase_idx] = self._eval_phase_site_jacobians(
                                p_ref, c_p, _bctx_sj, act, th_arr
                            )

                if self.geometric_specs:
                    _g_site_ops_cache = getattr(self, "_g_site_ops_cache", None)
                    if _g_site_ops_cache is None:
                        _g_site_ops_cache = {}
                        setattr(self, "_g_site_ops_cache", _g_site_ops_cache)

                    _use_nat_gspec = dom_nat is not None and hasattr(dom_nat, "eval_gspec_batch_native")
                    _gspec_nat_plans = getattr(self, "_gspec_nat_plans", None)
                    if _gspec_nat_plans is None:
                        _gspec_nat_plans = {}
                        setattr(self, "_gspec_nat_plans", _gspec_nat_plans)

                    _gs_by_phase: dict[int, list[Any]] = {}
                    for gspec in self.geometric_specs:
                        _gs_by_phase.setdefault(gspec.phase_idx, []).append(gspec)

                    _unhandled_gspecs: list[Any] = []
                    for _pidx_g, _glist in _gs_by_phase.items():
                        p_ref_g = self._phase_by_idx[_pidx_g]
                        _cell_g, l_mat_g, _l_inv_g, fracs_g = phase_cache_nat[_pidx_g]
                        seq_sites_g = p_ref_g.site_nodes_seq or tuple(p_ref_g.site_nodes.values())
                        lbl_to_si_g = {sn.site_name: si for si, sn in enumerate(seq_sites_g)}

                        if _use_nat_gspec and _pidx_g in _gspec_nat_plans:
                            _plan_g = _gspec_nat_plans[_pidx_g]
                        elif _use_nat_gspec:
                            _sg_ops_g = p_ref_g.space_group.ops
                            _n_ops_g = len(_sg_ops_g)
                            _sg_r_g = np.empty((_n_ops_g, 3, 3), dtype=np.float64)
                            _sg_t_g = np.empty((_n_ops_g, 3), dtype=np.float64)
                            for _oi, _op in enumerate(_sg_ops_g):
                                _sg_r_g[_oi] = _op.R
                                _sg_t_g[_oi] = _op.t
                            _t_kinds: list[int] = []
                            _t_offs: list[int] = [0]
                            _pt_sidx: list[int] = []
                            _pt_oidx: list[int] = []
                            _pt_sh: list[tuple[float, float, float]] = []
                            _term_meta: list[tuple[Any, str | None, int]] = []
                            _can_plan = True
                            for gspec in _glist:
                                for sr in gspec.sites:
                                    if sr.label not in lbl_to_si_g:
                                        _can_plan = False
                                        break
                                if not _can_plan:
                                    break
                                if gspec.kind == "sites_distance":
                                    _sub_entries = [(0, None)]
                                elif gspec.kind == "sites_angle":
                                    _sub_entries = [(1, None)]
                                elif gspec.kind == "sites_dihedral":
                                    _sub_entries = [(2, None)]
                                elif gspec.kind == "sites_flatten":
                                    _sub_entries = [(3, None)]
                                else:
                                    _sub_entries = []
                                    if len(gspec.sites) >= 2:
                                        _sub_entries.append((0, "distance"))
                                    if len(gspec.sites) >= 3:
                                        _sub_entries.append((1, "angle"))
                                    if len(gspec.sites) >= 4:
                                        _sub_entries.append((2, "dihedral"))
                                for _knd_i, _sub_nm in _sub_entries:
                                    _t_kinds.append(_knd_i)
                                    for sr in gspec.sites:
                                        _pt_sidx.append(lbl_to_si_g[sr.label])
                                        _pt_oidx.append(int(sr.sym_op_idx))
                                        _pt_sh.append((float(sr.cell_shift[0]), float(sr.cell_shift[1]), float(sr.cell_shift[2])))
                                    _t_offs.append(len(_pt_sidx))
                                    _term_meta.append((gspec, _sub_nm, len(_t_kinds) - 1))
                            if _can_plan and _t_kinds:
                                _all_const_tol = True
                                _const_tols = np.zeros(len(_term_meta), dtype=np.float64)
                                for _ti_c, (gspec_c, _, _) in enumerate(_term_meta):
                                    if gspec_c.kind == "sites_flatten" and gspec_c.tol_expr is not None:
                                        if isinstance(gspec_c.tol_expr, (int, float)) and not isinstance(gspec_c.tol_expr, bool):
                                            _const_tols[_ti_c] = float(gspec_c.tol_expr)
                                        else:
                                            _all_const_tol = False
                                            break
                                _plan_g = (
                                    tuple(sn.site_name for sn in seq_sites_g),
                                    np.ascontiguousarray(_sg_r_g, dtype=np.float64),
                                    np.ascontiguousarray(_sg_t_g, dtype=np.float64),
                                    np.asarray(_t_kinds, dtype=np.int32),
                                    np.asarray(_t_offs, dtype=np.int32),
                                    np.asarray(_pt_sidx, dtype=np.int32),
                                    np.asarray(_pt_oidx, dtype=np.int32),
                                    np.asarray(_pt_sh, dtype=np.float64),
                                    tuple(_term_meta),
                                    _const_tols if _all_const_tol else None,
                                )
                            else:
                                _plan_g = False
                            _gspec_nat_plans[_pidx_g] = _plan_g
                        else:
                            _plan_g = False

                        if _plan_g:
                            (
                                _site_names_g,
                                _sg_r_g,
                                _sg_t_g,
                                _t_kinds_arr,
                                _t_offs_arr,
                                _pt_sidx_arr,
                                _pt_oidx_arr,
                                _pt_sh_arr,
                                _term_meta,
                                _const_tols_g,
                            ) = _plan_g
                            _n_sites_g = len(_site_names_g)
                            _fast_buf_g = _fast_fracs_bufs.get(_pidx_g)
                            if _fast_buf_g is not None and _fast_buf_g.shape == (_n_sites_g, 3):
                                _sites_frac_g = _fast_buf_g
                            else:
                                _sites_frac_g = np.empty((_n_sites_g, 3), dtype=np.float64)
                                for _si_g, _sn_g in enumerate(_site_names_g):
                                    _fv = fracs_g[_sn_g]
                                    _sites_frac_g[_si_g, 0] = float(_fv[0])
                                    _sites_frac_g[_si_g, 1] = float(_fv[1])
                                    _sites_frac_g[_si_g, 2] = float(_fv[2])

                            if _const_tols_g is not None:
                                _t_tols_arr = _const_tols_g
                            else:
                                _t_tols_arr = np.zeros(len(_term_meta), dtype=np.float64)
                                for _ti_g, (gspec, _sub_nm, _) in enumerate(_term_meta):
                                    if gspec.kind == "sites_flatten" and gspec.tol_expr is not None:
                                        if isinstance(gspec.tol_expr, (int, float)) and not isinstance(gspec.tol_expr, bool):
                                            _t_tols_arr[_ti_g] = float(gspec.tol_expr)
                                        else:
                                            _bctx_t1, _ = _get_base_ctx_nat()
                                            tol_ctx_g = self._make_scoped_ctx(_bctx_t1, gspec.scope_node)
                                            tv_g = _eval_opt_scalar(gspec.tol_expr, tol_ctx_g)
                                            _t_tols_arr[_ti_g] = 0.0 if tv_g is None else float(tv_g)

                            if need_derivs:
                                s_jacs_g = site_jacs_by_phase.get(_pidx_g, {})
                                _sj_pack_cache = getattr(self, "_gspec_sj_pack_cache", None)
                                if _sj_pack_cache is None:
                                    _sj_pack_cache = {}
                                    setattr(self, "_gspec_sj_pack_cache", _sj_pack_cache)
                                _sj_pk_hit = _sj_pack_cache.get((_pidx_g, p_cnt))
                                if _sj_pk_hit is not None and _sj_pk_hit[0] is s_jacs_g:
                                    _site_has_jac_g, _s_jacs_arr_g = _sj_pk_hit[1], _sj_pk_hit[2]
                                else:
                                    _site_has_jac_g = np.zeros(_n_sites_g, dtype=np.uint8)
                                    _s_jacs_arr_g = np.zeros((_n_sites_g, 3, p_cnt), dtype=np.float64)
                                    for _si_g, _j_su in s_jacs_g.items():
                                        if 0 <= _si_g < _n_sites_g and _j_su is not None and bool(_j_su.any()):
                                            _site_has_jac_g[_si_g] = 1
                                            _s_jacs_arr_g[_si_g] = _j_su
                                    if len(_sj_pack_cache) > 32:
                                        _sj_pack_cache.clear()
                                    _sj_pack_cache[(_pidx_g, p_cnt)] = (s_jacs_g, _site_has_jac_g, _s_jacs_arr_g)
                            else:
                                _sj_empty_cache = getattr(self, "_gspec_sj_empty_cache", None)
                                if _sj_empty_cache is None:
                                    _sj_empty_cache = {}
                                    setattr(self, "_gspec_sj_empty_cache", _sj_empty_cache)
                                _sj_em = _sj_empty_cache.get((_n_sites_g, p_cnt))
                                if _sj_em is None:
                                    _sj_em = (
                                        np.zeros(_n_sites_g, dtype=np.uint8),
                                        np.zeros((_n_sites_g, 3, p_cnt), dtype=np.float64),
                                    )
                                    if len(_sj_empty_cache) > 16:
                                        _sj_empty_cache.clear()
                                    _sj_empty_cache[(_n_sites_g, p_cnt)] = _sj_em
                                _site_has_jac_g, _s_jacs_arr_g = _sj_em

                            _l_mat_c = np.ascontiguousarray(l_mat_g, dtype=np.float64)
                            _vals0_g, _grads_g, _hdiag_g = dom_nat.eval_gspec_batch_native(
                                _sites_frac_g,
                                _l_mat_c,
                                _sg_r_g,
                                _sg_t_g,
                                _t_kinds_arr,
                                _t_tols_arr,
                                _t_offs_arr,
                                _pt_sidx_arr,
                                _pt_oidx_arr,
                                _pt_sh_arr,
                                bool(need_derivs),
                                _site_has_jac_g,
                                _s_jacs_arr_g,
                                1e-6,
                            )
                            _p_named_map = per_phase_named_vals.setdefault(_pidx_g, {})
                            for _ti_g, (gspec, _sub_nm, _) in enumerate(_term_meta):
                                _v0 = float(_vals0_g[_ti_g])
                                if gspec.kind == "sites_geometry":
                                    sg_values_nat.setdefault(gspec.name, {})[_sub_nm] = _v0
                                    _k_nm = f"__sg_{_sub_nm}__{gspec.name}"
                                    _p_named_map[_k_nm] = _v0
                                    extra_named_vals[_k_nm] = _v0
                                    if need_derivs:
                                        named_theta_derivs[(_pidx_g, _k_nm)] = (
                                            _v0,
                                            _grads_g[_ti_g].copy(),
                                            _hdiag_g[_ti_g].copy(),
                                        )
                                else:
                                    _p_named_map[gspec.name] = _v0
                                    extra_named_vals[gspec.name] = _v0
                                    for pid_n in self._named_param_ids.get((_pidx_g, gspec.name), ()):
                                        extra_id_vals[pid_n] = _v0
                                    if need_derivs:
                                        named_theta_derivs[(_pidx_g, gspec.name)] = (
                                            _v0,
                                            _grads_g[_ti_g].copy(),
                                            _hdiag_g[_ti_g].copy(),
                                        )
                        else:
                            _unhandled_gspecs.extend(_glist)

                    for gspec in _unhandled_gspecs:
                        p_ref_g = self._phase_by_idx[gspec.phase_idx]
                        _cell_g, l_mat_g, _l_inv_g, fracs_g = phase_cache_nat[gspec.phase_idx]
                        tol_v_g = 0.0
                        if gspec.kind == "sites_flatten" and gspec.tol_expr is not None:
                            if isinstance(gspec.tol_expr, (int, float)) and not isinstance(gspec.tol_expr, bool):
                                tol_v_g = float(gspec.tol_expr)
                            else:
                                _bctx_t2, _ = _get_base_ctx_nat()
                                tol_ctx_g = self._make_scoped_ctx(_bctx_t2, gspec.scope_node)
                                tv_g = _eval_opt_scalar(gspec.tol_expr, tol_ctx_g)
                                tol_v_g = 0.0 if tv_g is None else float(tv_g)

                        _gs_ops = _g_site_ops_cache.get(id(gspec))
                        if _gs_ops is None:
                            _sg_ops_g = p_ref_g.space_group.ops
                            _gs_list = []
                            for sr in gspec.sites:
                                op_s = _sg_ops_g[sr.sym_op_idx]
                                rm = op_s.R
                                tv = op_s.t
                                cs = sr.cell_shift
                                is_id = (
                                    sr.sym_op_idx == 0
                                    and cs[0] == 0 and cs[1] == 0 and cs[2] == 0
                                    and float(tv[0]) == 0.0 and float(tv[1]) == 0.0 and float(tv[2]) == 0.0
                                    and int(rm[0, 0]) == 1 and int(rm[0, 1]) == 0 and int(rm[0, 2]) == 0
                                    and int(rm[1, 0]) == 0 and int(rm[1, 1]) == 1 and int(rm[1, 2]) == 0
                                    and int(rm[2, 0]) == 0 and int(rm[2, 1]) == 0 and int(rm[2, 2]) == 1
                                )
                                _gs_list.append((
                                    sr.label,
                                    is_id,
                                    (
                                        float(rm[0, 0]), float(rm[0, 1]), float(rm[0, 2]),
                                        float(rm[1, 0]), float(rm[1, 1]), float(rm[1, 2]),
                                        float(rm[2, 0]), float(rm[2, 1]), float(rm[2, 2]),
                                    ),
                                    (float(tv[0]) + float(cs[0]), float(tv[1]) + float(cs[1]), float(tv[2]) + float(cs[2])),
                                ))
                            _gs_ops = tuple(_gs_list)
                            _g_site_ops_cache[id(gspec)] = _gs_ops

                        _lm00 = float(l_mat_g[0, 0]); _lm01 = float(l_mat_g[0, 1]); _lm02 = float(l_mat_g[0, 2])
                        _lm10 = float(l_mat_g[1, 0]); _lm11 = float(l_mat_g[1, 1]); _lm12 = float(l_mat_g[1, 2])
                        _lm20 = float(l_mat_g[2, 0]); _lm21 = float(l_mat_g[2, 1]); _lm22 = float(l_mat_g[2, 2])
                        _g_kind = gspec.kind
                        _g_name = gspec.name

                        def _eval_gspec_tuple(f_map: Mapping[str, Any]) -> dict[str, float]:
                            pts_g = []
                            for _lbl_s, _is_id, _rm9, _ts3 in _gs_ops:
                                _fv = f_map[_lbl_s]
                                _fx = float(_fv[0]); _fy = float(_fv[1]); _fz = float(_fv[2])
                                if not _is_id:
                                    _nx = _rm9[0]*_fx + _rm9[1]*_fy + _rm9[2]*_fz + _ts3[0]
                                    _ny = _rm9[3]*_fx + _rm9[4]*_fy + _rm9[5]*_fz + _ts3[1]
                                    _nz = _rm9[6]*_fx + _rm9[7]*_fy + _rm9[8]*_fz + _ts3[2]
                                    _fx, _fy, _fz = _nx, _ny, _nz
                                pts_g.append((
                                    _lm00*_fx + _lm01*_fy + _lm02*_fz,
                                    _lm10*_fx + _lm11*_fy + _lm12*_fz,
                                    _lm20*_fx + _lm21*_fy + _lm22*_fz,
                                ))
                            if _g_kind == "sites_distance":
                                return {_g_name: compute_sites_distance(pts_g)}
                            if _g_kind == "sites_angle":
                                return {_g_name: compute_sites_angle(pts_g)}
                            if _g_kind == "sites_flatten":
                                return {_g_name: compute_sites_flatten(pts_g, tol=tol_v_g)}
                            out_rec: dict[str, float] = {}
                            if len(pts_g) >= 2:
                                out_rec["distance"] = compute_sites_distance(pts_g)
                            if len(pts_g) >= 3:
                                out_rec["angle"] = compute_sites_angle(pts_g)
                            if len(pts_g) >= 4:
                                out_rec["dihedral"] = compute_sites_dihedral(pts_g)
                            return out_rec

                        g_vals0 = _eval_gspec_tuple(fracs_g)
                        if gspec.kind == "sites_geometry":
                            sg_values_nat[gspec.name] = g_vals0
                            key_map = {
                                "distance": f"__sg_distance__{gspec.name}",
                                "angle": f"__sg_angle__{gspec.name}",
                                "dihedral": f"__sg_dihedral__{gspec.name}",
                            }
                            for sub_k, sub_v in g_vals0.items():
                                k_nm = key_map[sub_k]
                                per_phase_named_vals.setdefault(gspec.phase_idx, {})[k_nm] = sub_v
                                extra_named_vals[k_nm] = sub_v
                        else:
                            val_g0 = g_vals0[gspec.name]
                            per_phase_named_vals.setdefault(gspec.phase_idx, {})[gspec.name] = val_g0
                            extra_named_vals[gspec.name] = val_g0
                            for pid_n in self._named_param_ids.get((gspec.phase_idx, gspec.name), ()):
                                extra_id_vals[pid_n] = val_g0

                        if need_derivs:
                            s_jacs_g = site_jacs_by_phase.get(gspec.phase_idx, {})
                            seq_sites_g = p_ref_g.site_nodes_seq or tuple(p_ref_g.site_nodes.values())
                            lbl_to_si_g = {sn.site_name: si for si, sn in enumerate(seq_sites_g)}
                            unique_lbls_g: list[str] = []
                            for sr in gspec.sites:
                                if sr.label not in unique_lbls_g and sr.label in fracs_g:
                                    unique_lbls_g.append(sr.label)
                            if gspec.kind == "sites_geometry":
                                g_vecs = {sub_k: np.zeros(p_cnt, dtype=np.float64) for sub_k in g_vals0}
                                h_vecs = {sub_k: np.zeros(p_cnt, dtype=np.float64) for sub_k in g_vals0}
                            else:
                                g_vecs = {gspec.name: np.zeros(p_cnt, dtype=np.float64)}
                                h_vecs = {gspec.name: np.zeros(p_cnt, dtype=np.float64)}
                            h_fg = 1e-6
                            fracs_tmp = {k_f: (float(v_f[0]), float(v_f[1]), float(v_f[2])) for k_f, v_f in fracs_g.items()}
                            for lbl_u in unique_lbls_g:
                                si_u = lbl_to_si_g.get(lbl_u, -1)
                                j_su = s_jacs_g.get(si_u)
                                if j_su is None:
                                    continue
                                orig_fu = fracs_tmp[lbl_u]
                                ox_u, oy_u, oz_u = orig_fu
                                for ax_u in range(3):
                                    j_row = j_su[ax_u]
                                    if not bool(j_row.any()):
                                        continue
                                    if ax_u == 0:
                                        fp = (ox_u + h_fg, oy_u, oz_u)
                                        fm = (ox_u - h_fg, oy_u, oz_u)
                                    elif ax_u == 1:
                                        fp = (ox_u, oy_u + h_fg, oz_u)
                                        fm = (ox_u, oy_u - h_fg, oz_u)
                                    else:
                                        fp = (ox_u, oy_u, oz_u + h_fg)
                                        fm = (ox_u, oy_u, oz_u - h_fg)
                                    fracs_tmp[lbl_u] = fp
                                    vp_d = _eval_gspec_tuple(fracs_tmp)
                                    fracs_tmp[lbl_u] = fm
                                    vm_d = _eval_gspec_tuple(fracs_tmp)
                                    fracs_tmp[lbl_u] = orig_fu
                                    j_row2 = j_row * j_row
                                    for sk_g, v0_g in g_vals0.items():
                                        df_g = (vp_d[sk_g] - vm_d[sk_g]) / (2.0 * h_fg)
                                        d2_g = max(0.0, (vp_d[sk_g] - 2.0 * v0_g + vm_d[sk_g]) / (h_fg * h_fg))
                                        g_vecs[sk_g] += df_g * j_row
                                        h_vecs[sk_g] += d2_g * j_row2
                            if gspec.kind == "sites_geometry":
                                key_map = {
                                    "distance": f"__sg_distance__{gspec.name}",
                                    "angle": f"__sg_angle__{gspec.name}",
                                    "dihedral": f"__sg_dihedral__{gspec.name}",
                                }
                                for sub_k, v0_g in g_vals0.items():
                                    named_theta_derivs[(gspec.phase_idx, key_map[sub_k])] = (v0_g, g_vecs[sub_k], h_vecs[sub_k])
                            else:
                                named_theta_derivs[(gspec.phase_idx, gspec.name)] = (
                                    g_vals0[gspec.name],
                                    g_vecs[gspec.name],
                                    h_vecs[gspec.name],
                                )

                if self.interaction_specs:
                    if any(isp.eqn is None for isp in self.interaction_specs) and (
                        dom_nat is None or not hasattr(dom_nat, "ai_anti_bump_eval_native")
                    ):
                        return None
                    ai_prep_cache: dict[Any, Any] = getattr(self, "_ai_prep_cache", None)
                    if ai_prep_cache is None:
                        ai_prep_cache = {}
                        setattr(self, "_ai_prep_cache", ai_prep_cache)
                    ai_vm_cache: dict[Any, Any] = getattr(self, "_vm_ai_cache", None)
                    if ai_vm_cache is None:
                        ai_vm_cache = {}
                        setattr(self, "_vm_ai_cache", ai_vm_cache)
                    for ispec in self.interaction_specs:
                        p_ref = self._phase_by_idx[ispec.phase_idx]
                        cell_p, l_mat_p, l_inv_p, fracs_p = phase_cache_nat[ispec.phase_idx]
                        _is_all_const = all(
                            _v is None or isinstance(_v, (int, float, bool))
                            for _v in (
                                ispec.radius_expr,
                                ispec.anti_bump_distance_expr,
                                ispec.anti_bump_weight_expr,
                                ispec.closest_n_expr,
                                ispec.from_n_expr,
                                ispec.to_n_expr,
                            )
                        )
                        _all_lit_ispec = _is_all_const and all(
                            (_ex is None) or (isinstance(_ex, (int, float)) and not isinstance(_ex, bool))
                            for _ex in (
                                ispec.radius_expr,
                                ispec.anti_bump_distance_expr,
                                ispec.anti_bump_weight_expr,
                                ispec.closest_n_expr,
                                ispec.from_n_expr,
                                ispec.to_n_expr,
                            )
                        )
                        if _all_lit_ispec:
                            rad_val = float(ispec.radius_expr) if ispec.radius_expr is not None else None
                            if rad_val is None and ispec.anti_bump_distance_expr is not None:
                                rad_val = float(ispec.anti_bump_distance_expr)
                            ab_wt = float(ispec.anti_bump_weight_expr) if ispec.anti_bump_weight_expr is not None else None
                            cn_raw = float(ispec.closest_n_expr) if ispec.closest_n_expr is not None else None
                            closest_n = int(round(cn_raw)) if cn_raw is not None else -1
                            fn_raw = float(ispec.from_n_expr) if ispec.from_n_expr is not None else None
                            from_n = int(round(fn_raw)) if fn_raw is not None else None
                            tn_raw = float(ispec.to_n_expr) if ispec.to_n_expr is not None else None
                            to_n = int(round(tn_raw)) if tn_raw is not None else None
                        else:
                            _isc_cache = getattr(self, "_ispec_const_scalar_cache", None)
                            if _isc_cache is None:
                                _isc_cache = {}
                                setattr(self, "_ispec_const_scalar_cache", _isc_cache)
                            _isc_dep = _isc_cache.get(("dep", id(ispec)))
                            if _isc_dep is None:
                                _act_pids_is = getattr(bundle, "_act_pid_set_c", None) or frozenset(int(sp.param_id) for sp in act if sp.param_id is not None)
                                _act_nms_is = frozenset(sp.name for sp in act if sp.name)
                                _lit_unref_nms_is = frozenset(
                                    u.name for u in unref if u.name and (u.param_def is None or u.param_def.expr is None)
                                )
                                _isc_has_dyn = False
                                for _ex_c in (
                                    ispec.radius_expr, ispec.anti_bump_distance_expr, ispec.anti_bump_weight_expr,
                                    ispec.closest_n_expr, ispec.from_n_expr, ispec.to_n_expr,
                                ):
                                    if isinstance(_ex_c, ParamDef):
                                        if int(_ex_c.id) in _act_pids_is:
                                            _isc_has_dyn = True
                                            break
                                        if _ex_c.expr is not None:
                                            _refs_pd = getattr(_ex_c.expr, "referenced_vars", None)
                                            if _refs_pd is None:
                                                _isc_has_dyn = True
                                                break
                                            _fns_pd = getattr(_ex_c.expr, "referenced_funcs", None)
                                            if _fns_pd is not None and _fns_pd():
                                                _isc_has_dyn = True
                                                break
                                            _rv_pd = _refs_pd(self.doc.functions)
                                            if (_rv_pd & _act_nms_is) or not (_rv_pd <= _lit_unref_nms_is):
                                                _isc_has_dyn = True
                                                break
                                    elif _ex_c is not None and not isinstance(_ex_c, (int, float)):
                                        _refs_ex = getattr(_ex_c, "referenced_vars", None)
                                        if _refs_ex is None:
                                            _isc_has_dyn = True
                                            break
                                        _rv_ex = _refs_ex(self.doc.functions)
                                        if (_rv_ex & _act_nms_is) or not (_rv_ex <= _lit_unref_nms_is):
                                            _isc_has_dyn = True
                                            break
                                _isc_dep = bool(_isc_has_dyn)
                                _isc_cache[("dep", id(ispec))] = _isc_dep
                            _isc_val_k = (id(ispec), _unref_vals_key, _live_res_key) if not _isc_dep else None
                            _isc_hit = _isc_cache.get(_isc_val_k) if _isc_val_k is not None else None
                            if _isc_hit is not None:
                                rad_val, ab_wt, closest_n, from_n, to_n = _isc_hit
                            else:
                                _bctx_i, _ = _get_base_ctx_nat()
                                i_ctx = self._make_scoped_ctx(_bctx_i, ispec.scope_node)
                                rad_val = _eval_opt_scalar(ispec.radius_expr, i_ctx)
                                if rad_val is None and ispec.anti_bump_distance_expr is not None:
                                    rad_val = _eval_opt_scalar(ispec.anti_bump_distance_expr, i_ctx)
                                ab_wt = _eval_opt_scalar(ispec.anti_bump_weight_expr, i_ctx)
                                cn_raw = _eval_opt_scalar(ispec.closest_n_expr, i_ctx)
                                closest_n = int(round(cn_raw)) if cn_raw is not None else -1
                                fn_raw = _eval_opt_scalar(ispec.from_n_expr, i_ctx) if ispec.eqn is not None else None
                                from_n = int(round(fn_raw)) if fn_raw is not None else None
                                tn_raw = _eval_opt_scalar(ispec.to_n_expr, i_ctx) if ispec.eqn is not None else None
                                to_n = int(round(tn_raw)) if tn_raw is not None else None
                                if _isc_val_k is not None:
                                    _isc_cache[_isc_val_k] = (rad_val, ab_wt, closest_n, from_n, to_n)
                        if ispec.eqn is not None:
                            min_needed = max(closest_n if closest_n > 0 else 0, (to_n + 1) if (ispec.kind == "box_interaction" and to_n is not None) else 0)
                            _ai_vm_pair = ai_vm_cache.get(id(ispec))
                            if _ai_vm_pair is None:
                                try:
                                    from crystra.inp._vm_bridge import compile_expr_to_vm, get_native_vm as _get_ai_vm

                                    if _get_ai_vm() is not None:
                                        _ai_res_keys = frozenset(
                                            {"R", "Ri", "AI_R_CM", "a", "b", "c", "al", "be", "ga", "Lpa", "Lpb", "Lpc", "A_star", "B_star", "C_star", "cell_volume"}
                                        )
                                        _ai_cb_keys = frozenset(
                                            {"AI_R", "AI_Angle", "AI_Cos_Angle", "AI_Flatten", "AI_Radius", "AI_No_Self_Inter_Calc", "AI_Weight"}
                                        )
                                        _ai_comp = compile_expr_to_vm(
                                            ispec.eqn,
                                            self.doc,
                                            scope_node=ispec.scope_node or p_ref.str_node,
                                            mode="scalar",
                                            scalar_res_keys=_ai_res_keys,
                                            callback_keys=_ai_cb_keys,
                                            allow_callbacks=True,
                                        )
                                        _ai_vm_pair = (_ai_comp, _get_ai_vm()) if _ai_comp is not None else False
                                    else:
                                        _ai_vm_pair = False
                                except Exception:
                                    _ai_vm_pair = False
                                ai_vm_cache[id(ispec)] = _ai_vm_pair
                            if not isinstance(_ai_vm_pair, tuple):
                                return None
                            _ai_comp, _ai_vm_mod = _ai_vm_pair
                            _bp_arr_n = np.empty(len(_ai_comp.base_prm_specs), dtype=np.float64)
                            _sv_map_n = None
                            for _sl, (_pid_a, _pnm_a, _al_a, _inv_a, _aci_a) in enumerate(_ai_comp.base_prm_specs):
                                if _aci_a >= 0:
                                    _bp_arr_n[_sl] = float(th_arr[_aci_a])
                                else:
                                    if _sv_map_n is None:
                                        _sv_map_n = _get_quick_id_vals()
                                    if _pid_a in _sv_map_n:
                                        _bp_arr_n[_sl] = float(_sv_map_n[_pid_a])
                                    elif _al_a:
                                        _bctx_ia, _ = _get_base_ctx_nat()
                                        if _pnm_a in _bctx_ia.params:
                                            _bp_arr_n[_sl] = float(_bctx_ia.params[_pnm_a])
                                        else:
                                            _pd_a = _ai_comp.base_pdefs[_sl] if _sl < len(_ai_comp.base_pdefs) else None
                                            _bp_arr_n[_sl] = float(_pd_a.initial_value) if _pd_a is not None else float(_inv_a)
                                    else:
                                        _pd_a = _ai_comp.base_pdefs[_sl] if _sl < len(_ai_comp.base_pdefs) else None
                                        _bp_arr_n[_sl] = float(_pd_a.initial_value) if _pd_a is not None else float(_inv_a)
                            _ai_prep_k = (id(ispec), tuple(fracs_p.keys()))
                            _ai_prep = ai_prep_cache.get(_ai_prep_k)
                            if _ai_prep is None:
                                _rs_keys_a = tuple(k for _kd, k in _ai_comp.res_scalar_specs)
                                _r_sl_c = -1
                                _ri_sl_c = -1
                                _rcm_sl_c = -1
                                _rs_dyn_slots: list[tuple[int, str]] = []
                                for _si_a, _rk_a in enumerate(_rs_keys_a):
                                    if _rk_a == "R":
                                        _r_sl_c = _si_a
                                    elif _rk_a == "Ri":
                                        _ri_sl_c = _si_a
                                    elif _rk_a == "AI_R_CM":
                                        _rcm_sl_c = _si_a
                                    else:
                                        _rs_dyn_slots.append((_si_a, _rk_a))
                                _lbls_c = tuple(fracs_p.keys())
                                _s1_idx_c = tuple(i for i, l in enumerate(_lbls_c) if match_site_pattern(l, ispec.sites_1_pattern))
                                _s2_idx_c = tuple(i for i, l in enumerate(_lbls_c) if match_site_pattern(l, ispec.sites_2_pattern))
                                _s1_set_c = set(_s1_idx_c)
                                _s2_set_c = set(_s2_idx_c)
                                _in1_c = np.array([1 if i in _s1_set_c else 0 for i in range(len(_lbls_c))], dtype=np.uint8)
                                _in2_c = np.array([1 if i in _s2_set_c else 0 for i in range(len(_lbls_c))], dtype=np.uint8)
                                _mults_c = np.array([p_ref.site_multiplicities.get(l, 1) for l in _lbls_c], dtype=np.float64)
                                _rank_map_c = {l: r for r, l in enumerate(sorted(_lbls_c))}
                                _rank_c = np.array([_rank_map_c[l] for l in _lbls_c], dtype=np.int64)
                                _AI_CB_CODE_MAP = {
                                    "AI_R": 0,
                                    "AI_Angle": 1,
                                    "AI_Cos_Angle": 2,
                                    "AI_Flatten": 3,
                                    "AI_Radius": 4,
                                    "AI_No_Self_Inter_Calc": 5,
                                    "AI_Weight": 6,
                                }
                                _all_cb_ok = (not _ai_comp.res_array_specs) and all(ck in _AI_CB_CODE_MAP for ck in _ai_comp.cb_names)
                                _cb_codes_c = np.array([_AI_CB_CODE_MAP[ck] for ck in _ai_comp.cb_names], dtype=np.int32) if _all_cb_ok else None
                                _seq_sites_c = p_ref.site_nodes_seq or tuple(p_ref.site_nodes.values())
                                _lbl_to_si_c = {sn.site_name: si for si, sn in enumerate(_seq_sites_c)}
                                _lbl_si_pairs_c = tuple((_si_lbl, _lbl_to_si_c.get(_lbl_s, -1)) for _si_lbl, _lbl_s in enumerate(_lbls_c))
                                _ai_prep = (
                                    _rs_keys_a, _r_sl_c, _ri_sl_c, _rcm_sl_c, tuple(_rs_dyn_slots),
                                    _lbls_c, _s1_idx_c, _s2_idx_c, _in1_c, _in2_c, _mults_c, _rank_c,
                                    _all_cb_ok, _cb_codes_c, _lbl_si_pairs_c,
                                )
                                ai_prep_cache[_ai_prep_k] = _ai_prep
                            (
                                _rs_keys_a, _r_sl, _ri_sl, _rcm_sl, _rs_dyn_slots,
                                _lbls_ai, _s1_idx_ai, _s2_idx_ai, _in1_n, _in2_n, _mults_n, _rank_n,
                                _all_cb_ok, _cb_codes_n, _lbl_si_pairs_c,
                            ) = _ai_prep
                            _rs_arr_n = np.zeros(len(_rs_keys_a), dtype=np.float64)
                            _pcell_r = per_phase_cell_res.get(ispec.phase_idx, {})
                            for _si_a, _rk_a in _rs_dyn_slots:
                                if _rk_a in _pcell_r:
                                    _rs_arr_n[_si_a] = float(_pcell_r[_rk_a])
                                else:
                                    _bctx_ir, _ = _get_base_ctx_nat()
                                    if _rk_a in _bctx_ir.reserved:
                                        _rs_arr_n[_si_a] = float(_bctx_ir.reserved[_rk_a])
                                    else:
                                        return None
                            _sh1 = _SHIFTS_CACHE.get((1, 1, 1))
                            if _sh1 is None:
                                _g1, _g2, _g3 = np.meshgrid(np.array([-1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]), indexing="ij")
                                _sh1 = np.column_stack((_g1.ravel(), _g2.ravel(), _g3.ravel()))
                                _SHIFTS_CACHE[(1, 1, 1)] = _sh1
                            _use_p1_batch = bool(
                                ispec.only_eq_0
                                and not ispec.exclude_eq_0
                                and len(p_ref.space_group.ops) == 1
                                and rad_val is None
                                and min_needed > 0
                                and not (ispec.kind == "box_interaction" and from_n is None and to_n is None)
                            )
                            _l_mat_t_ai = l_mat_p.T
                            _vm_prog_ai = _ai_comp.program
                            _vm_eval_ai = _ai_vm_mod.eval_scalar

                            _can_native_p1_ai = (
                                _use_p1_batch
                                and dom_nat is not None
                                and hasattr(dom_nat, "ai_eval_p1_with_fd_native")
                                and _all_cb_ok
                                and len(_lbls_ai) > 0
                            )
                            _can_native_sg_ai = (
                                (not _can_native_p1_ai)
                                and dom_nat is not None
                                and hasattr(dom_nat, "ai_eval_sg_with_fd_native")
                                and _all_cb_ok
                                and len(_lbls_ai) > 0
                            )
                            if _can_native_p1_ai or _can_native_sg_ai:
                                _f_arr_n = np.empty((len(_lbls_ai), 3), dtype=np.float64)
                                for _li_n, _l_n in enumerate(_lbls_ai):
                                    _fv_n = fracs_p[_l_n]
                                    _f_arr_n[_li_n, 0] = _fv_n[0]
                                    _f_arr_n[_li_n, 1] = _fv_n[1]
                                    _f_arr_n[_li_n, 2] = _fv_n[2]
                                _ax_pairs_n: list[tuple[int, int]] = []
                                _ax_jrows_n: list[np.ndarray] = []
                                if need_derivs:
                                    s_jacs = site_jacs_by_phase.get(ispec.phase_idx, {})
                                    for _si_lbl, si_s in _lbl_si_pairs_c:
                                        j_s = s_jacs.get(si_s)
                                        if j_s is None:
                                            continue
                                        for ax_s in range(3):
                                            j_row = j_s[ax_s]
                                            if bool(j_row.any()):
                                                _ax_pairs_n.append((_si_lbl, ax_s))
                                                _ax_jrows_n.append(j_row)
                                _ax_arr_n = (
                                    np.asarray(_ax_pairs_n, dtype=np.int64)
                                    if _ax_pairs_n
                                    else np.empty((0, 2), dtype=np.int64)
                                )
                                if _can_native_p1_ai:
                                    _ok_nat_ai, val_ai, g_ax_ai, h_ax_ai = dom_nat.ai_eval_p1_with_fd_native(
                                        _f_arr_n,
                                        np.ascontiguousarray(l_mat_p, dtype=np.float64),
                                        _mults_n,
                                        _in1_n,
                                        _in2_n,
                                        _rank_n,
                                        bool(ispec.kind == "box_interaction" and ispec.no_self_interaction),
                                        int(closest_n),
                                        int(from_n) if from_n is not None else -1,
                                        int(to_n) if to_n is not None else -1,
                                        int(min_needed),
                                        float(rad_val) if rad_val is not None else -1.0,
                                        _vm_prog_ai,
                                        _bp_arr_n,
                                        _rs_arr_n,
                                        int(_r_sl),
                                        int(_ri_sl),
                                        int(_rcm_sl),
                                        _cb_codes_n,
                                        _ax_arr_n,
                                        1e-5,
                                    )
                                else:
                                    _sg_k = ("sg_mats", id(p_ref.space_group))
                                    _sg_mats = ai_prep_cache.get(_sg_k)
                                    if _sg_mats is None:
                                        _sg_r_n = np.ascontiguousarray(
                                            np.stack([np.asarray(op.R, dtype=np.float64) for op in p_ref.space_group.ops], axis=0),
                                            dtype=np.float64,
                                        )
                                        _sg_t_n = np.ascontiguousarray(
                                            np.stack([np.asarray(op.t, dtype=np.float64) for op in p_ref.space_group.ops], axis=0),
                                            dtype=np.float64,
                                        )
                                        _sg_mats = (_sg_r_n, _sg_t_n)
                                        ai_prep_cache[_sg_k] = _sg_mats
                                    _sg_r_n, _sg_t_n = _sg_mats
                                    if rad_val is not None and float(rad_val) > 0.0:
                                        _rec_sg = cell_p.reciprocal_lengths
                                        _n1_sg = int(math.ceil(float(rad_val) * _rec_sg[0] + 1.5))
                                        _n2_sg = int(math.ceil(float(rad_val) * _rec_sg[1] + 1.5))
                                        _n3_sg = int(math.ceil(float(rad_val) * _rec_sg[2] + 1.5))
                                    else:
                                        _n1_sg = _n2_sg = _n3_sg = 1
                                    _ok_nat_ai, val_ai, g_ax_ai, h_ax_ai = dom_nat.ai_eval_sg_with_fd_native(
                                        _f_arr_n,
                                        np.ascontiguousarray(l_mat_p, dtype=np.float64),
                                        _mults_n,
                                        _sg_r_n,
                                        _sg_t_n,
                                        _in1_n,
                                        _in2_n,
                                        _rank_n,
                                        bool(ispec.only_eq_0),
                                        bool(ispec.exclude_eq_0),
                                        bool(ispec.kind == "box_interaction" and ispec.no_self_interaction),
                                        int(closest_n),
                                        int(from_n) if from_n is not None else -1,
                                        int(to_n) if to_n is not None else -1,
                                        int(min_needed),
                                        float(rad_val) if rad_val is not None else -1.0,
                                        _n1_sg,
                                        _n2_sg,
                                        _n3_sg,
                                        _vm_prog_ai,
                                        _bp_arr_n,
                                        _rs_arr_n,
                                        int(_r_sl),
                                        int(_ri_sl),
                                        int(_rcm_sl),
                                        _cb_codes_n,
                                        _ax_arr_n,
                                        1e-5,
                                    )
                                if _ok_nat_ai:
                                    val_ai = float(val_ai)
                                    g_ai = np.zeros(p_cnt, dtype=np.float64)
                                    h_ai = np.zeros(p_cnt, dtype=np.float64)
                                    for _k_ax, j_row in enumerate(_ax_jrows_n):
                                        g_ai += float(g_ax_ai[_k_ax]) * j_row
                                        h_ai += float(h_ax_ai[_k_ax]) * (j_row * j_row)
                                    per_phase_named_vals.setdefault(ispec.phase_idx, {})[ispec.name] = val_ai
                                    extra_named_vals[ispec.name] = val_ai
                                    for pid_n in self._named_param_ids.get((ispec.phase_idx, ispec.name), ()):
                                        extra_id_vals[pid_n] = val_ai
                                    if need_derivs:
                                        named_theta_derivs[(ispec.phase_idx, ispec.name)] = (val_ai, g_ai, h_ai)
                                        if (
                                            compute_pen_derivs
                                            and hasattr(dom_nat, "ai_eval_sg_hess_act_native")
                                            and closest_n < 0
                                            and from_n is None
                                            and to_n is None
                                            and min_needed <= 0
                                        ):
                                            if _can_native_p1_ai:
                                                _sg_r_eff = np.eye(3, dtype=np.float64)[None, :, :]
                                                _sg_t_eff = np.zeros((1, 3), dtype=np.float64)
                                                _n1_eff = _n2_eff = _n3_eff = 1
                                                _only_eq0_eff = True
                                                _excl_eq0_eff = False
                                            else:
                                                _sg_r_eff = _sg_r_n
                                                _sg_t_eff = _sg_t_n
                                                _n1_eff, _n2_eff, _n3_eff = _n1_sg, _n2_sg, _n3_sg
                                                _only_eq0_eff = bool(ispec.only_eq_0)
                                                _excl_eq0_eff = bool(ispec.exclude_eq_0)
                                            _ai_sg_hess_calls.append(
                                                (
                                                    int(ispec.phase_idx),
                                                    str(ispec.name),
                                                    _lbl_si_pairs_c,
                                                    tuple(_ax_pairs_n),
                                                    (
                                                        _f_arr_n,
                                                        np.ascontiguousarray(l_mat_p, dtype=np.float64),
                                                        _mults_n,
                                                        _sg_r_eff,
                                                        _sg_t_eff,
                                                        _in1_n,
                                                        _in2_n,
                                                        _rank_n,
                                                        _only_eq0_eff,
                                                        _excl_eq0_eff,
                                                        bool(ispec.kind == "box_interaction" and ispec.no_self_interaction),
                                                        int(closest_n),
                                                        -1,
                                                        -1,
                                                        int(min_needed),
                                                        float(rad_val) if rad_val is not None else -1.0,
                                                        int(_n1_eff),
                                                        int(_n2_eff),
                                                        int(_n3_eff),
                                                        _vm_prog_ai,
                                                        _bp_arr_n,
                                                        _rs_arr_n,
                                                        int(_r_sl),
                                                        int(_ri_sl),
                                                        int(_rcm_sl),
                                                        _cb_codes_n,
                                                        _ax_arr_n,
                                                        1e-5,
                                                    ),
                                                )
                                            )
                                    continue

                            def _eval_ispec_eqn_fast(f_map: Mapping[str, np.ndarray]) -> float:
                                _tot_ai = 0.0
                                _p1_nbrs = None
                                if _use_p1_batch and _s2_idx_ai and len(_lbls_ai) > 1:
                                    _f_b = np.array([f_map[l] for l in _lbls_ai], dtype=np.float64)
                                    _r_b = _f_b @ _l_mat_t_ai
                                    _f2_b = _f_b[_s2_idx_ai]
                                    _bsh_b = np.round(_f_b[:, None, :] - _f2_b[None, :, :])
                                    _df_b = (_f2_b[None, :, None, :] + _bsh_b[:, :, None, :] + _sh1[None, None, :, :]) - _f_b[:, None, None, :]
                                    _dr_b = _df_b @ _l_mat_t_ai
                                    _d_b = np.linalg.norm(_dr_b, axis=3)
                                    _p1_nbrs = {}
                                    _k_take_base = max(min_needed + 4, (closest_n if closest_n >= 0 else 0) + 2)
                                    for _i1 in _s1_idx_ai:
                                        _l1 = _lbls_ai[_i1]
                                        _di = _d_b[_i1]
                                        _nz_j, _nz_s = np.nonzero(_di > 1e-6)
                                        if _nz_j.size >= min_needed:
                                            _d_hit = _di[_nz_j, _nz_s]
                                            _ord = np.argsort(_d_hit, kind="mergesort")
                                            _k_take = min(int(_ord.size), _k_take_base)
                                            _sel = _ord[:_k_take]
                                            _sj = _nz_j[_sel].tolist()
                                            _sd = _d_hit[_sel].tolist()
                                            _sh_h = (_sh1[_nz_s[_sel]] + _bsh_b[_i1, _nz_j[_sel]]).tolist()
                                            _pts_h = _r_b[_i1][None, :] + _dr_b[_i1, _nz_j[_sel], _nz_s[_sel]]
                                            _lst_b = []
                                            for _q in range(_k_take):
                                                _s2l = _lbls_ai[_s2_idx_ai[_sj[_q]]]
                                                _sv = _sh_h[_q]
                                                _nt = (int(round(_sv[0])), int(round(_sv[1])), int(round(_sv[2])))
                                                if _s2l == _l1 and _nt == (0, 0, 0):
                                                    continue
                                                _lst_b.append((_sd[_q], _s2l, 0, _nt, _pts_h[_q]))
                                            _lst_b.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                                            if len(_lst_b) >= min_needed:
                                                _p1_nbrs[_l1] = _lst_b
                                for _i1 in _s1_idx_ai:
                                    _s1l = _lbls_ai[_i1]
                                    _f1 = f_map[_s1l]
                                    _r1 = l_mat_p @ _f1
                                    if _p1_nbrs is not None and _s1l in _p1_nbrs:
                                        _nbrs = _p1_nbrs[_s1l]
                                    else:
                                        _nbrs = _find_periodic_neighbors(
                                            _s1l, _f1, _r1, f_map, p_ref.space_group, cell_p, l_mat_p,
                                            sites_2_pattern=ispec.sites_2_pattern,
                                            radius=rad_val, only_eq_0=ispec.only_eq_0, exclude_eq_0=ispec.exclude_eq_0,
                                            no_self_interaction=(ispec.kind == "box_interaction" and ispec.no_self_interaction),
                                            allow_same_site_diff_cell=False, min_needed=min_needed,
                                            max_box_mode=(ispec.kind == "box_interaction" and from_n is None and to_n is None),
                                        )
                                    if closest_n >= 0:
                                        _nbrs = _nbrs[:closest_n]
                                    if ispec.kind == "box_interaction" and (from_n is not None or to_n is not None):
                                        _i0 = max(0, from_n if from_n is not None else 0)
                                        _i1_b = (to_n + 1) if to_n is not None else len(_nbrs)
                                        _nbrs = _nbrs[_i0 : max(_i0, _i1_b)]
                                    if not _nbrs:
                                        continue
                                    _dists_n = [n[0] for n in _nbrs]
                                    _pts_n = [_r1] + [n[4] for n in _nbrs]
                                    _rvecs_n = [n[4] - _r1 for n in _nbrs]
                                    if _rvecs_n:
                                        _sx = _sy = _sz = 0.0
                                        for _rv in _rvecs_n:
                                            _sx += float(_rv[0]); _sy += float(_rv[1]); _sz += float(_rv[2])
                                        _rcm_v = math.sqrt(_sx * _sx + _sy * _sy + _sz * _sz) / float(len(_rvecs_n) + 1)
                                    else:
                                        _rcm_v = 0.0
                                    if _rcm_sl >= 0:
                                        _rs_arr_n[_rcm_sl] = _rcm_v
                                    if _ai_comp.cb_names:
                                        def _c_r(iv, _d=_dists_n):
                                            ii = int(iv)
                                            return float(_d[ii]) if 0 <= ii < len(_d) else 0.0
                                        def _c_cos(i1v, i2v, _v=_rvecs_n):
                                            i1i, i2i = int(i1v), int(i2v)
                                            if not (0 <= i1i < len(_v) and 0 <= i2i < len(_v)):
                                                return 0.0
                                            v1, v2 = _v[i1i], _v[i2i]
                                            n1 = math.sqrt(float(v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]))
                                            n2 = math.sqrt(float(v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2]))
                                            if n1 < 1e-14 or n2 < 1e-14:
                                                return 0.0
                                            ca = float(v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]) / (n1 * n2)
                                            return 1.0 if ca > 1.0 else (-1.0 if ca < -1.0 else ca)
                                        def _c_ang(i1v, i2v, _cf=_c_cos):
                                            return math.degrees(math.acos(_cf(i1v, i2v)))
                                        def _c_flt(tv, _p=_pts_n):
                                            return 0.0 if len(_p) < 4 else compute_sites_flatten(_p, tol=float(tv))
                                        def _c_rad(_r=rad_val):
                                            return float(_r) if _r is not None else 0.0
                                        def _c_ns(_ns=ispec.no_self_interaction):
                                            return 1.0 if _ns else 0.0
                                        def _c_wt():
                                            return 1.0
                                        _cb_m = {"AI_R": _c_r, "AI_Angle": _c_ang, "AI_Cos_Angle": _c_cos, "AI_Flatten": _c_flt, "AI_Radius": _c_rad, "AI_No_Self_Inter_Calc": _c_ns, "AI_Weight": _c_wt}
                                        _cb_l = [_cb_m[ck] for ck in _ai_comp.cb_names]
                                    else:
                                        _cb_l = []
                                    _ssum = 0.0
                                    for _ri, _dist_v in enumerate(_dists_n):
                                        if _r_sl >= 0: _rs_arr_n[_r_sl] = float(_dist_v)
                                        if _ri_sl >= 0: _rs_arr_n[_ri_sl] = float(_ri)
                                        _ok_e, _val_e = _vm_eval_ai(_vm_prog_ai, _bp_arr_n, _rs_arr_n, _cb_l)
                                        if not _ok_e or not math.isfinite(_val_e):
                                            raise ValueError("vm_ai_fail")
                                        _ssum += float(_val_e)
                                    _tot_ai += _mults_ai[_i1] * _ssum
                                return _tot_ai

                            try:
                                val_ai = _eval_ispec_eqn_fast(fracs_p)
                                g_ai = np.zeros(p_cnt, dtype=np.float64)
                                h_ai = np.zeros(p_cnt, dtype=np.float64)
                                if need_derivs:
                                    s_jacs = site_jacs_by_phase.get(ispec.phase_idx, {})
                                    seq_sites_ai = p_ref.site_nodes_seq or tuple(p_ref.site_nodes.values())
                                    lbl_to_si_ai = {sn.site_name: si for si, sn in enumerate(seq_sites_ai)}
                                    h_ai_f = 1e-5
                                    fracs_ai_tmp = dict(fracs_p)
                                    for lbl_s in _lbls_ai:
                                        si_s = lbl_to_si_ai.get(lbl_s, -1)
                                        j_s = s_jacs.get(si_s)
                                        if j_s is None:
                                            continue
                                        orig_fs = fracs_p[lbl_s]
                                        for ax_s in range(3):
                                            j_row = j_s[ax_s]
                                            if not bool(j_row.any()):
                                                continue
                                            fp = orig_fs.copy(); fp[ax_s] += h_ai_f
                                            fm = orig_fs.copy(); fm[ax_s] -= h_ai_f
                                            fracs_ai_tmp[lbl_s] = fp
                                            vp_a = _eval_ispec_eqn_fast(fracs_ai_tmp)
                                            fracs_ai_tmp[lbl_s] = fm
                                            vm_a = _eval_ispec_eqn_fast(fracs_ai_tmp)
                                            fracs_ai_tmp[lbl_s] = orig_fs
                                            df_a = (vp_a - vm_a) / (2.0 * h_ai_f)
                                            d2_a = max(0.0, (vp_a - 2.0 * val_ai + vm_a) / (h_ai_f * h_ai_f))
                                            g_ai += df_a * j_row
                                            h_ai += d2_a * (j_row * j_row)
                            except Exception:
                                return None
                            per_phase_named_vals.setdefault(ispec.phase_idx, {})[ispec.name] = val_ai
                            extra_named_vals[ispec.name] = val_ai
                            for pid_n in self._named_param_ids.get((ispec.phase_idx, ispec.name), ()):
                                extra_id_vals[pid_n] = val_ai
                            if need_derivs:
                                named_theta_derivs[(ispec.phase_idx, ispec.name)] = (val_ai, g_ai, h_ai)
                            continue
                        if rad_val is None or rad_val <= 0.0:
                            val_ai = 0.0
                            g_ai = np.zeros(p_cnt, dtype=np.float64)
                            h_ai = np.zeros(p_cnt, dtype=np.float64)
                        else:
                            _ffb_mat = _fast_fracs_bufs.get(p_ref.phase_idx)
                            _ffb_lbls = _fast_fracs_lbls.get(p_ref.phase_idx)
                            if _ffb_mat is not None and _ffb_lbls is not None:
                                labels_p_t = _ffb_lbls
                                f1_mat = _ffb_mat
                                pk_ai = (id(ispec), p_ref.phase_idx, labels_p_t)
                            else:
                                labels_p_t = tuple(fracs_p.keys())
                                pk_ai = (id(ispec), p_ref.phase_idx, labels_p_t)
                                f1_mat = None
                            if not labels_p_t:
                                val_ai = 0.0
                                g_ai = np.zeros(p_cnt, dtype=np.float64)
                                h_ai = np.zeros(p_cnt, dtype=np.float64)
                            else:
                                hit_ai = ai_prep_cache.get(pk_ai)
                                if hit_ai is None:
                                    mults_a = np.array([float(p_ref.site_multiplicities.get(lbl, 1)) for lbl in labels_p_t], dtype=np.float64)
                                    in1_a = np.array([1 if match_site_pattern(lbl, ispec.sites_1_pattern) else 0 for lbl in labels_p_t], dtype=np.uint8)
                                    in2_a = np.array([1 if match_site_pattern(lbl, ispec.sites_2_pattern) else 0 for lbl in labels_p_t], dtype=np.uint8)
                                    sg_r_a = np.ascontiguousarray(np.stack([np.asarray(op.R, dtype=np.float64) for op in p_ref.space_group.ops], axis=0), dtype=np.float64)
                                    sg_t_a = np.ascontiguousarray(np.stack([np.asarray(op.t, dtype=np.float64) for op in p_ref.space_group.ops], axis=0), dtype=np.float64)
                                    # Map each dict site label to last SiteNode index matching _eval_site_fracs_from_ast
                                    seq_sites_ai = p_ref.site_nodes_seq or tuple(p_ref.site_nodes.values())
                                    lbl_to_si = {sn.site_name: si for si, sn in enumerate(seq_sites_ai)}
                                    si_map = [lbl_to_si.get(lbl, -1) for lbl in labels_p_t]
                                    hit_ai = (mults_a, in1_a, in2_a, sg_r_a, sg_t_a, si_map)
                                    ai_prep_cache[pk_ai] = hit_ai
                                mults_a, in1_a, in2_a, sg_r_a, sg_t_a, si_map = hit_ai
                                if f1_mat is None:
                                    f1_mat = np.empty((len(labels_p_t), 3), dtype=np.float64)
                                    for _li_a, _lbl_a in enumerate(labels_p_t):
                                        _fv_a = fracs_p[_lbl_a]
                                        f1_mat[_li_a, 0] = _fv_a[0]
                                        f1_mat[_li_a, 1] = _fv_a[1]
                                        f1_mat[_li_a, 2] = _fv_a[2]
                                rec_p = cell_p.reciprocal_lengths
                                l_mat_c = np.ascontiguousarray(l_mat_p, dtype=np.float64)
                                n1_l = int(math.ceil(float(rad_val) * rec_p[0] + 1.5))
                                n2_l = int(math.ceil(float(rad_val) * rec_p[1] + 1.5))
                                n3_l = int(math.ceil(float(rad_val) * rec_p[2] + 1.5))
                                val_ai_f, g_frac_ai, h_frac_ai = dom_nat.ai_anti_bump_eval_native(
                                    f1_mat,
                                    mults_a,
                                    sg_r_a,
                                    sg_t_a,
                                    l_mat_c,
                                    in1_a,
                                    in2_a,
                                    n1_l,
                                    n2_l,
                                    n3_l,
                                    bool(ispec.only_eq_0),
                                    bool(ispec.exclude_eq_0),
                                    bool(ispec.no_self_interaction),
                                    False,
                                    int(closest_n),
                                    float(rad_val),
                                    1.0 if ab_wt is None else float(ab_wt),
                                    bool(need_derivs),
                                )
                                val_ai = float(val_ai_f)
                                g_ai = np.zeros(p_cnt, dtype=np.float64)
                                h_ai = np.zeros(p_cnt, dtype=np.float64)
                                if need_derivs:
                                    s_jacs = site_jacs_by_phase.get(ispec.phase_idx, {})
                                    for idx_s, si_s in enumerate(si_map):
                                        j_s = s_jacs.get(si_s)
                                        if j_s is not None:
                                            g_ai += g_frac_ai[idx_s] @ j_s
                                            h_ai += h_frac_ai[idx_s] @ (j_s * j_s)
                                    if compute_pen_derivs and hasattr(dom_nat, "ai_anti_bump_eval_hess_native"):
                                        _ai_ab_hess_calls.append(
                                            (
                                                int(ispec.phase_idx),
                                                str(ispec.name),
                                                tuple(si_map),
                                                (
                                                    f1_mat,
                                                    mults_a,
                                                    sg_r_a,
                                                    sg_t_a,
                                                    l_mat_c,
                                                    in1_a,
                                                    in2_a,
                                                    int(n1_l),
                                                    int(n2_l),
                                                    int(n3_l),
                                                    bool(ispec.only_eq_0),
                                                    bool(ispec.exclude_eq_0),
                                                    bool(ispec.no_self_interaction),
                                                    False,
                                                    int(closest_n),
                                                    float(rad_val),
                                                    1.0 if ab_wt is None else float(ab_wt),
                                                    True,
                                                ),
                                            )
                                        )
                        per_phase_named_vals.setdefault(ispec.phase_idx, {})[ispec.name] = val_ai
                        extra_named_vals[ispec.name] = val_ai
                        for pid_n in self._named_param_ids.get((ispec.phase_idx, ispec.name), ()):
                            extra_id_vals[pid_n] = val_ai
                        if need_derivs:
                            named_theta_derivs[(ispec.phase_idx, ispec.name)] = (val_ai, g_ai, h_ai)

                if self._grs_nodes_by_phase:
                    from crystra.modules.grs_md import evaluate_phase_grs_with_grads

                    for p_idx, grs_nodes in self._grs_nodes_by_phase.items():
                        p_ref = self._phase_by_idx.get(p_idx)
                        if p_ref is None or p_idx not in phase_cache_nat:
                            continue
                        cell_p, _lm_p, _li_p, fracs_p = phase_cache_nat[p_idx]
                        _bctx_grs, _hdoc_grs = _get_base_ctx_nat()
                        p_ctx = self._make_scoped_ctx(_bctx_grs, p_ref.str_node) if _hdoc_grs else _bctx_grs
                        t_vals, s_vals, t_grad_f, eff_lbls = evaluate_phase_grs_with_grads(
                            self.doc,
                            p_ref,
                            cell_p,
                            fracs_p,
                            p_ctx,
                            grs_nodes,
                            need_grads=need_derivs,
                        )
                        seq_sites = p_ref.site_nodes_seq or tuple(p_ref.site_nodes.values())
                        use_seq_si = len(eff_lbls) == len(seq_sites)
                        if need_derivs and not use_seq_si and len(eff_lbls) != len(set(eff_lbls)):
                            return None
                        s_jacs = site_jacs_by_phase.get(p_idx, {})
                        lbl_to_si = {sn.site_name: si for si, sn in enumerate(seq_sites)}
                        h_grs_frac_by_term: dict[str, np.ndarray] = {}
                        _want_grs_hess = compute_pen_derivs if compute_pen_hess is None else bool(compute_pen_hess)
                        if compute_pen_derivs and _want_grs_hess and t_vals and s_jacs:
                            seen_lbls: set[str] = set()
                            active_site_axes: list[tuple[int, str, list[int]]] = []
                            n_active_axes = 0
                            for ai_s, lbl_s in enumerate(eff_lbls):
                                if lbl_s in seen_lbls or lbl_s not in fracs_p:
                                    continue
                                seen_lbls.add(lbl_s)
                                si_s = ai_s if use_seq_si else lbl_to_si.get(lbl_s, -1)
                                j_s = s_jacs.get(si_s)
                                if j_s is None:
                                    continue
                                axes_s = [ax for ax in range(3) if bool(j_s[ax].any())]
                                if axes_s:
                                    active_site_axes.append((ai_s, lbl_s, axes_s))
                                    n_active_axes += len(axes_s)
                            if 0 < n_active_axes <= 12:
                                h_f = 1e-5
                                n_eff = len(eff_lbls)
                                h_grs_frac_by_term = {tn: np.zeros((n_eff, 3), dtype=np.float64) for tn in t_vals}
                                for ai_s, lbl_s, axes_s in active_site_axes:
                                    orig_xyz = fracs_p[lbl_s].copy()
                                    try:
                                        for ax in axes_s:
                                            xyz_p = orig_xyz.copy()
                                            xyz_p[ax] += h_f
                                            fracs_p[lbl_s] = xyz_p
                                            tp_vals, _, _, _ = evaluate_phase_grs_with_grads(
                                                self.doc,
                                                p_ref,
                                                cell_p,
                                                fracs_p,
                                                p_ctx,
                                                grs_nodes,
                                                need_grads=False,
                                            )
                                            xyz_m = orig_xyz.copy()
                                            xyz_m[ax] -= h_f
                                            fracs_p[lbl_s] = xyz_m
                                            tm_vals, _, _, _ = evaluate_phase_grs_with_grads(
                                                self.doc,
                                                p_ref,
                                                cell_p,
                                                fracs_p,
                                                p_ctx,
                                                grs_nodes,
                                                need_grads=False,
                                            )
                                            for tn, tv0 in t_vals.items():
                                                d2 = (
                                                    float(tp_vals.get(tn, tv0))
                                                    - 2.0 * float(tv0)
                                                    + float(tm_vals.get(tn, tv0))
                                                ) / (h_f * h_f)
                                                if d2 > 0.0:
                                                    h_grs_frac_by_term[tn][ai_s, ax] = d2
                                    finally:
                                        fracs_p[lbl_s] = orig_xyz
                        for tname, tval in t_vals.items():
                            tv_f = float(tval)
                            per_phase_named_vals.setdefault(p_idx, {})[tname] = tv_f
                            extra_named_vals[tname] = tv_f
                            for pid_n in self._named_param_ids.get((p_idx, tname), ()):
                                extra_id_vals[pid_n] = tv_f
                            if need_derivs:
                                g_grs = np.zeros(p_cnt, dtype=np.float64)
                                h_grs = np.zeros(p_cnt, dtype=np.float64)
                                gf_mat = t_grad_f.get(tname)
                                hf_mat = h_grs_frac_by_term.get(tname)
                                if gf_mat is not None:
                                    for ai_s, lbl_s in enumerate(eff_lbls):
                                        si_s = ai_s if use_seq_si else lbl_to_si.get(lbl_s, -1)
                                        j_s = s_jacs.get(si_s)
                                        if j_s is not None:
                                            g_grs += gf_mat[ai_s] @ j_s
                                            if hf_mat is not None:
                                                h_grs += hf_mat[ai_s] @ (j_s * j_s)
                                if not bool((h_grs > 0.0).any()) and bool(g_grs.any()):
                                    h_grs = (g_grs * g_grs) / max(abs(tv_f), 1e-12)
                                named_theta_derivs[(p_idx, tname)] = (tv_f, g_grs, h_grs)
                        for slbl, snode in p_ref.site_nodes.items():
                            inter_pd = snode.node_params.get("inter") or snode.attrs.get("inter")
                            if isinstance(inter_pd, ParamDef) and slbl in s_vals:
                                sval = float(s_vals[slbl])
                                extra_id_vals[int(inter_pd.id)] = sval
                                per_phase_named_vals.setdefault(p_idx, {})[inter_pd.name] = sval
                                extra_named_vals[inter_pd.name] = sval

        packed = self._pack_vm_inputs(
            bundle,
            th_arr,
            unref,
            per_phase_cell_res=per_phase_cell_res,
            extra_id_vals=extra_id_vals or None,
            extra_named_vals=extra_named_vals or None,
            per_phase_named_vals=per_phase_named_vals or None,
        )
        if packed is None:
            return None
        base_prms, rs_list, scope_res_maps = packed
        factored_ufns = getattr(bundle, "factored_ufns", ())
        fu_evals: list[tuple[Any, np.ndarray, np.ndarray | None]] = []
        if factored_ufns:
            unref_by_pid = {
                int(sp.param_id): float(sp.value)
                for sp in unref
                if sp.param_id is not None and (sp.param_def is None or sp.param_def.expr is None)
            }
            for fu in factored_ufns:
                comp_f = fu.compiled_expr
                fu_base = np.empty(len(comp_f.base_prm_specs), dtype=np.float64)
                for slot, (pid, _nm, _al, init_v, act_i) in enumerate(comp_f.base_prm_specs):
                    if 0 <= act_i < p_cnt:
                        fu_base[slot] = float(th_arr[act_i])
                    elif pid in extra_id_vals:
                        fu_base[slot] = float(extra_id_vals[pid])
                    else:
                        fu_base[slot] = unref_by_pid.get(pid, init_v)
                if not comp_f.res_scalar_specs:
                    fu_rs = np.empty(0, dtype=np.float64)
                else:
                    sc_fu = bundle.unique_scopes[fu.scope_idx]
                    rm_fu = scope_res_maps[fu.scope_idx]
                    fu_rs_vals: list[float] = []
                    for _knd, k in comp_f.res_scalar_specs:
                        if k in rm_fu:
                            fu_rs_vals.append(float(rm_fu[k]))
                        else:
                            found_f = self.doc._find_attr_on_scope(k, sc_fu)
                            if isinstance(found_f, (int, float)) and not isinstance(found_f, bool):
                                fu_rs_vals.append(float(found_f))
                            elif found_f is not None:
                                return None
                            else:
                                fu_rs_vals.append(0.0)
                    fu_rs = np.asarray(fu_rs_vals, dtype=np.float64)
                n_u = int(fu.arg_arrays[0].size)
                u_vals = np.empty(n_u, dtype=np.float64)
                u_jac: np.ndarray | None = None
                if need_derivs:
                    u_jac = np.empty((n_u, p_cnt), dtype=np.float64)
                    if not vm_mod.eval_vm_reverse_ad_array(
                        comp_f.program,
                        fu_base,
                        fu_rs,
                        fu.arg_arrays,
                        n_u,
                        fu.active_to_base_slot,
                        u_vals,
                        u_jac,
                    ):
                        return None
                else:
                    if not vm_mod.eval_batch(
                        comp_f.program,
                        fu_base,
                        fu_rs,
                        fu.arg_arrays,
                        n_u,
                        u_vals,
                        [],
                    ):
                        return None
                # Patch placeholder slots in rs_list
                spec_pos_by_term: dict[tuple[int, str], int] = {}
                for t_idx, u_idx, s_key in fu.term_slot_refs:
                    specs_t = bundle.res_scalar_specs_per_term[t_idx]
                    pos_s = -1
                    for si, (_knd, sk) in enumerate(specs_t):
                        if sk == s_key:
                            pos_s = si
                            break
                    if pos_s >= 0:
                        rs_list[t_idx][pos_s] = u_vals[u_idx]
                        spec_pos_by_term[(t_idx, s_key)] = pos_s
                fu_evals.append((fu, u_vals, u_jac))

        if not compute_rest_jac and not compute_pen_derivs:
            out_arr = np.empty(len(self.objective_terms), dtype=np.float64)
            if not vm_mod.eval_terms_batch(bundle.programs, base_prms, rs_list, out_arr):
                return None
            pen_mask = bundle.term_kinds == 0
            res_ev = RestraintEvalResult(
                penalty_scalars=out_arr[pen_mask],
                restraint_residuals=out_arr[~pen_mask],
                named_values=extra_named_vals,
                sites_geometry_values=sg_values_nat,
            )
            _out_en_fast = (res_ev, None, None, None)
            if len(_en_cache) >= 8:
                _en_cache.clear()
            _en_cache[_en_base_key] = (False, False, _out_en_fast)
            return _out_en_fast

        rest_h = np.empty(p_cnt, dtype=np.float64)
        rest_min = np.empty(p_cnt, dtype=np.float64)
        rest_max = np.empty(p_cnt, dtype=np.float64)
        pen_h = np.empty(p_cnt, dtype=np.float64)
        for j, sp in enumerate(act):
            th_j = float(th_arr[j])
            emin = sp.min_val
            if (sp.keyword == "scale" or "scale" in sp.aliased_keywords) and th_j >= 0.0:
                if not math.isfinite(emin) or emin < 0.0:
                    emin = 0.0
            rh = max(sp.del_step, 1e-7 * max(1.0, abs(th_j)))
            if sp.keyword == "scale" or "scale" in sp.aliased_keywords:
                rh = min(rh, max(1e-12, 1e-3 * abs(th_j)))
            rest_h[j] = rh
            rest_min[j] = emin
            rest_max[j] = sp.max_val
            pen_h[j] = max(1e-5 * max(1.0, abs(th_j)), sp.del_step)

        n_p = bundle.n_pen
        n_r = bundle.n_rest
        pen_vals_out = np.empty(n_p, dtype=np.float64)
        rest_vals_out = np.empty(n_r, dtype=np.float64)
        rest_jac_flat = np.empty(n_r * p_cnt if compute_rest_jac else 0, dtype=np.float64)
        grad_p_out = np.empty(p_cnt if compute_pen_derivs else 0, dtype=np.float64)
        hess_out = np.empty(p_cnt if compute_pen_derivs else 0, dtype=np.float64)

        ok = vm_mod.eval_terms_dual_batch(
            bundle.programs,
            base_prms,
            bundle.active_to_base_slot,
            rs_list,
            bundle.term_kinds,
            th_arr,
            rest_h,
            rest_min,
            rest_max,
            pen_h,
            bool(compute_rest_jac),
            bool(compute_pen_derivs),
            pen_vals_out,
            rest_vals_out,
            rest_jac_flat,
            grad_p_out,
            hess_out,
        )
        if not ok:
            return None

        res_ev = RestraintEvalResult(
            penalty_scalars=pen_vals_out,
            restraint_residuals=rest_vals_out,
            named_values=extra_named_vals,
            sites_geometry_values=sg_values_nat,
        )
        _has_direct_act_pen = bool(compute_pen_derivs and np.any(grad_p_out))
        _pen_du_map: dict[tuple[int, str], float] = {}
        rest_jac = rest_jac_flat.reshape(n_r, p_cnt) if compute_rest_jac else None
        if fu_evals and (compute_rest_jac or compute_pen_derivs):
            rest_row_of_term = np.cumsum(bundle.term_kinds != 0) - 1
            eps_u = 1e-6
            vals_plus = np.empty(len(self.objective_terms), dtype=np.float64)
            vals_minus = np.empty(len(self.objective_terms), dtype=np.float64)
            for fu, u_vals, u_jac in fu_evals:
                if u_jac is None:
                    continue
                # Group slot perturbations so multiple u_idx inside the same t_idx never collide
                by_term_occ: dict[int, list[tuple[int, int]]] = {}
                for t_idx, u_idx, s_key in fu.term_slot_refs:
                    specs_t = bundle.res_scalar_specs_per_term[t_idx]
                    pos_s = -1
                    for si, (_knd, sk) in enumerate(specs_t):
                        if sk == s_key:
                            pos_s = si
                            break
                    if pos_s >= 0:
                        by_term_occ.setdefault(t_idx, []).append((pos_s, u_idx))
                max_occ = max((len(v) for v in by_term_occ.values()), default=0)
                for occ_i in range(max_occ):
                    rs_plus = [arr.copy() for arr in rs_list]
                    rs_minus = [arr.copy() for arr in rs_list]
                    batch_refs: list[tuple[int, int]] = []
                    for t_idx, occ_list in by_term_occ.items():
                        if occ_i < len(occ_list):
                            pos_s, u_idx = occ_list[occ_i]
                            uv = float(u_vals[u_idx])
                            rs_plus[t_idx][pos_s] = uv + eps_u
                            rs_minus[t_idx][pos_s] = uv - eps_u
                            batch_refs.append((t_idx, u_idx))
                    if not batch_refs:
                        continue
                    if not vm_mod.eval_terms_batch(bundle.programs, base_prms, rs_plus, vals_plus):
                        return None
                    if not vm_mod.eval_terms_batch(bundle.programs, base_prms, rs_minus, vals_minus):
                        return None
                    for t_idx, u_idx in batch_refs:
                        du = (float(vals_plus[t_idx]) - float(vals_minus[t_idx])) / (2.0 * eps_u)
                        if bundle.term_kinds[t_idx] != 0 and rest_jac is not None:
                            r_row = int(rest_row_of_term[t_idx])
                            rest_jac[r_row] += du * u_jac[u_idx]
                        elif bundle.term_kinds[t_idx] == 0 and compute_pen_derivs:
                            grad_p_out += du * u_jac[u_idx]

        if named_theta_derivs and (compute_rest_jac or compute_pen_derivs):
            rest_row_of_term = np.cumsum(bundle.term_kinds != 0) - 1
            eps_n = 1e-5
            inv_2eps = 1.0 / (2.0 * eps_n)
            inv_eps2 = 1.0 / (eps_n * eps_n)
            pid_to_base_slots: dict[int, list[int]] = {}
            for slot_b, (pid_b, _nm_b, _al_b, _iv_b, _ai_b) in enumerate(bundle.base_prm_specs):
                pid_to_base_slots.setdefault(int(pid_b), []).append(slot_b)

            nm_term_hits_cache = getattr(bundle, "_nm_term_hits_cache", None)
            if nm_term_hits_cache is None:
                nm_term_hits_cache = {}
                for t_idx_n, specs_tn in enumerate(bundle.res_scalar_specs_per_term):
                    for pos_sn, (_knd_n, sk_n) in enumerate(specs_tn):
                        nm_term_hits_cache.setdefault(sk_n, []).append((t_idx_n, pos_sn))
                setattr(bundle, "_nm_term_hits_cache", nm_term_hits_cache)

            sparse_progs: list[Any] = []
            sparse_rs: list[Any] = []
            sparse_meta: list[tuple[int, str, int, Any, Any]] = []
            vals_plus_n: np.ndarray | None = None
            vals_minus_n: np.ndarray | None = None

            for (p_idx_n, nm_n), (val_n, g_n, h_n) in named_theta_derivs.items():
                hit_slots: list[int] = []
                for pid_n in self._named_param_ids.get((p_idx_n, nm_n), ()):
                    hit_slots.extend(pid_to_base_slots.get(int(pid_n), ()))
                rs_hits = nm_term_hits_cache.get(nm_n, ())
                if not hit_slots and not rs_hits:
                    continue
                if not hit_slots:
                    by_term: dict[int, list[int]] = {}
                    for t_idx_n, pos_sn in rs_hits:
                        by_term.setdefault(t_idx_n, []).append(pos_sn)
                    vp = float(val_n) + eps_n
                    vm = float(val_n) - eps_n
                    for t_idx_n, pos_list in by_term.items():
                        base_arr = rs_list[t_idx_n]
                        arr_p = base_arr.copy()
                        arr_m = base_arr.copy()
                        for pos_sn in pos_list:
                            arr_p[pos_sn] = vp
                            arr_m[pos_sn] = vm
                        prog_t = bundle.programs[t_idx_n]
                        sparse_progs.append(prog_t)
                        sparse_rs.append(arr_p)
                        sparse_progs.append(prog_t)
                        sparse_rs.append(arr_m)
                        sparse_meta.append((p_idx_n, nm_n, t_idx_n, g_n, h_n))
                    continue

                bp_plus = base_prms.copy()
                bp_minus = base_prms.copy()
                for sl_b in hit_slots:
                    bp_plus[sl_b] = float(val_n) + eps_n
                    bp_minus[sl_b] = float(val_n) - eps_n
                rs_plus_n = [arr.copy() for arr in rs_list]
                rs_minus_n = [arr.copy() for arr in rs_list]
                for t_idx_n, pos_sn in rs_hits:
                    rs_plus_n[t_idx_n][pos_sn] = float(val_n) + eps_n
                    rs_minus_n[t_idx_n][pos_sn] = float(val_n) - eps_n
                if vals_plus_n is None:
                    vals_plus_n = np.empty(len(self.objective_terms), dtype=np.float64)
                    vals_minus_n = np.empty(len(self.objective_terms), dtype=np.float64)
                if not vm_mod.eval_terms_batch(bundle.programs, bp_plus, rs_plus_n, vals_plus_n):
                    return None
                if not vm_mod.eval_terms_batch(bundle.programs, bp_minus, rs_minus_n, vals_minus_n):
                    return None
                for t_idx_n in range(len(self.objective_terms)):
                    vp_t = float(vals_plus_n[t_idx_n])
                    vm_t = float(vals_minus_n[t_idx_n])
                    du_n = (vp_t - vm_t) * inv_2eps
                    if bundle.term_kinds[t_idx_n] != 0 and rest_jac is not None:
                        if du_n != 0.0:
                            r_row = int(rest_row_of_term[t_idx_n])
                            rest_jac[r_row] += du_n * g_n
                    elif bundle.term_kinds[t_idx_n] == 0 and compute_pen_derivs:
                        v0_t = float(pen_vals_out[t_idx_n])
                        d2u_n = (vp_t + vm_t - 2.0 * v0_t) * inv_eps2
                        if du_n != 0.0:
                            grad_p_out += du_n * g_n
                        if d2u_n > 0.0:
                            hess_out += d2u_n * (g_n * g_n)
                        if du_n > 0.0:
                            hess_out += du_n * h_n
                        if du_n != 0.0:
                            _pen_du_map[(p_idx_n, nm_n)] = _pen_du_map.get((p_idx_n, nm_n), 0.0) + float(du_n)

            if sparse_progs:
                sparse_vals = np.empty(len(sparse_progs), dtype=np.float64)
                if not vm_mod.eval_terms_batch(sparse_progs, base_prms, sparse_rs, sparse_vals):
                    return None
                for idx_s, (p_idx_s, nm_s, t_idx_n, g_n, h_n) in enumerate(sparse_meta):
                    vp_s = float(sparse_vals[2 * idx_s])
                    vm_s = float(sparse_vals[2 * idx_s + 1])
                    du_n = (vp_s - vm_s) * inv_2eps
                    if bundle.term_kinds[t_idx_n] != 0 and rest_jac is not None:
                        if du_n != 0.0:
                            r_row = int(rest_row_of_term[t_idx_n])
                            rest_jac[r_row] += du_n * g_n
                    elif bundle.term_kinds[t_idx_n] == 0 and compute_pen_derivs:
                        v0_t = float(pen_vals_out[t_idx_n])
                        d2u_n = (vp_s + vm_s - 2.0 * v0_t) * inv_eps2
                        if du_n != 0.0:
                            grad_p_out += du_n * g_n
                        if d2u_n > 0.0:
                            hess_out += d2u_n * (g_n * g_n)
                        if du_n > 0.0:
                            hess_out += du_n * h_n
                        if du_n != 0.0:
                            _pen_du_map[(p_idx_s, nm_s)] = _pen_du_map.get((p_idx_s, nm_s), 0.0) + float(du_n)
        if cell_act_cols and need_derivs:
            p0_sum = float(np.sum(pen_vals_out)) if compute_pen_derivs else 0.0
            for j_c in cell_act_cols:
                hc = float(pen_h[j_c]) if compute_pen_derivs else float(rest_h[j_c])
                th_p = th_arr.copy()
                th_m = th_arr.copy()
                th_p[j_c] += hc
                th_m[j_c] -= hc
                ev_p = self.evaluate_native(
                    th_p, active_specs=act, unrefined_specs=unref,
                    compute_rest_jac=False, compute_pen_derivs=False,
                )
                ev_m = self.evaluate_native(
                    th_m, active_specs=act, unrefined_specs=unref,
                    compute_rest_jac=False, compute_pen_derivs=False,
                )
                if ev_p is None or ev_m is None:
                    return None
                if compute_pen_derivs:
                    pp_s = float(np.sum(ev_p[0].penalty_scalars))
                    pm_s = float(np.sum(ev_m[0].penalty_scalars))
                    grad_p_out[j_c] = (pp_s - pm_s) / (2.0 * hc)
                    hess_out[j_c] = max(0.0, (pp_s - 2.0 * p0_sum + pm_s) / (hc * hc))
                if compute_rest_jac and rest_jac is not None and n_r > 0:
                    if compute_pen_derivs and float(rest_h[j_c]) != hc:
                        hr = float(rest_h[j_c])
                        th_rp = th_arr.copy()
                        th_rm = th_arr.copy()
                        th_rp[j_c] += hr
                        th_rm[j_c] -= hr
                        ev_rp = self.evaluate_native(
                            th_rp, active_specs=act, unrefined_specs=unref,
                            compute_rest_jac=False, compute_pen_derivs=False,
                        )
                        ev_rm = self.evaluate_native(
                            th_rm, active_specs=act, unrefined_specs=unref,
                            compute_rest_jac=False, compute_pen_derivs=False,
                        )
                        if ev_rp is None or ev_rm is None:
                            return None
                        rest_jac[:, j_c] = (ev_rp[0].restraint_residuals - ev_rm[0].restraint_residuals) / (2.0 * hr)
                    else:
                        rest_jac[:, j_c] = (ev_p[0].restraint_residuals - ev_m[0].restraint_residuals) / (2.0 * hc)

        if (
            compute_pen_derivs
            and has_inter_or_grs
            and not _has_direct_act_pen
            and not self.geometric_specs
            and not self._grs_nodes_by_phase
            and not cell_act_cols
            and not fu_evals
            and (_ai_ab_hess_calls or _ai_sg_hess_calls)
            and len(_ai_ab_hess_calls) + len(_ai_sg_hess_calls) == len(named_theta_derivs)
        ):
            _lin_flag = getattr(bundle, "_pen_linear_in_named", None)
            if _lin_flag is None:
                from crystra.inp.expr import BinaryOpNode as _BinOp, CallNode as _CallNd, UnaryOpNode as _UnOp, VarNode as _VarNd
                _named_keys_chk = {nm_k for (_pi_k, nm_k) in named_theta_derivs}

                def _expr_has_named(node_e: Any) -> bool:
                    if isinstance(node_e, _VarNd):
                        return node_e.name in _named_keys_chk
                    if isinstance(node_e, _UnOp):
                        return _expr_has_named(node_e.operand)
                    if isinstance(node_e, _BinOp):
                        return _expr_has_named(node_e.left) or _expr_has_named(node_e.right)
                    return any(_expr_has_named(a_c) for a_c in getattr(node_e, "args", ()))

                def _expr_lin_named(node_e: Any) -> bool:
                    if isinstance(node_e, _VarNd) or not _expr_has_named(node_e):
                        return True
                    if isinstance(node_e, _CallNd):
                        if node_e.func == "If" and len(node_e.args) == 3 and not _expr_has_named(node_e.args[0]):
                            return _expr_lin_named(node_e.args[1]) and _expr_lin_named(node_e.args[2])
                        return False
                    if isinstance(node_e, _UnOp):
                        return node_e.op in ("+", "-") and _expr_lin_named(node_e.operand)
                    if isinstance(node_e, _BinOp):
                        if node_e.op in ("+", "-"):
                            return _expr_lin_named(node_e.left) and _expr_lin_named(node_e.right)
                        if node_e.op == "*":
                            hl, hr = _expr_has_named(node_e.left), _expr_has_named(node_e.right)
                            if hl and hr:
                                return False
                            return (_expr_lin_named(node_e.left) if hl else True) and (_expr_lin_named(node_e.right) if hr else True)
                        if node_e.op == "/" and not _expr_has_named(node_e.right):
                            return _expr_lin_named(node_e.left)
                    return False

                _lin_flag = all(
                    _expr_lin_named(self.objective_terms[t_i].eqn)
                    for t_i in range(len(self.objective_terms))
                    if bundle.term_kinds[t_i] == 0
                )
                setattr(bundle, "_pen_linear_in_named", bool(_lin_flag))
            if _lin_flag:
                _ah_cache = getattr(self, "_ai_hess_prep_cache", None)
                if _ah_cache is None:
                    _ah_cache = {}
                    setattr(self, "_ai_hess_prep_cache", _ah_cache)
                if len(_ah_cache) >= 8:
                    _ah_cache.clear()
                _ah_cache[(id(bundle), th_arr.tobytes(), _unref_vals_key, _live_res_key)] = (
                    tuple(_ai_ab_hess_calls),
                    tuple(_ai_sg_hess_calls),
                    dict(_pen_du_map),
                    site_jacs_by_phase,
                )

        grad_p = grad_p_out if compute_pen_derivs else None
        hess_diag = hess_out if compute_pen_derivs else None
        _out_en = (res_ev, rest_jac, grad_p, hess_diag)
        if len(_en_cache) >= 8:
            _en_cache.clear()
        _en_cache[_en_base_key] = (bool(compute_rest_jac), bool(compute_pen_derivs), _out_en)
        return _out_en

    def _hybrid_dep_param_indices(self, act: tuple[ActiveParamSpec, ...]) -> tuple[int, ...] | None:
        """Conservative active param indices affecting this RestraintSystem in hybrid mode, or ``None`` for all."""
        has_qpa = self._has_qpa_provider()
        key = (len(act), tuple(id(sp) for sp in act), has_qpa)
        cached_dep = self._hybrid_dep_indices_cache.get(key)
        if cached_dep is not None:
            cached_act_d, cached_res_d = cached_dep
            if len(cached_act_d) == len(act) and all(a is b for a, b in zip(cached_act_d, act)):
                return cached_res_d

        from crystra.inp.expr import CallNode, ExprNode, VarNode

        phase_str_ids = {id(p.str_node) for p in self.phases}
        dep_pids: set[int] = set()
        dep_names: set[str] = set()
        visited_pdefs: set[int] = set()
        visited_expr_sc: set[tuple[int, int]] = set()
        visited_fn_sc: set[tuple[str, int]] = set()
        fns = getattr(self.doc, "functions", {}) or {}
        impure_funcs = frozenset({"Error", "Get_Prm_Error", "Find_Child", "Get_From_String", "To_Prm", "Pick"})
        need_all = [False]

        def _collect_expr_refs(e: Any, sc: AstNode | None) -> None:
            if need_all[0] or not isinstance(e, ExprNode):
                return
            sc_id = id(sc) if sc is not None else 0
            stack: list[ExprNode] = [e]
            while stack and not need_all[0]:
                nd = stack.pop()
                ek = (id(nd), sc_id)
                if ek in visited_expr_sc:
                    continue
                visited_expr_sc.add(ek)
                if isinstance(nd, CallNode):
                    if nd.func in impure_funcs:
                        need_all[0] = True
                        return
                    if nd.func in fns:
                        fk = (nd.func, sc_id)
                        if fk not in visited_fn_sc:
                            visited_fn_sc.add(fk)
                            fbody = fns[nd.func].body
                            if isinstance(fbody, ExprNode):
                                stack.append(fbody)
                    if nd.func == "Get" and len(nd.args) == 1:
                        a0 = nd.args[0]
                        if isinstance(a0, VarNode):
                            _mark_name(a0.name, sc)
                        elif hasattr(a0, "value") and isinstance(a0.value, str):
                            _mark_name(a0.value, sc)
                    stack.extend(nd.args)
                elif isinstance(nd, VarNode):
                    _mark_name(nd.name, sc)
                else:
                    for ch_attr in ("operand", "left", "right", "inner", "value"):
                        sub = getattr(nd, ch_attr, None)
                        if isinstance(sub, ExprNode):
                            stack.append(sub)
                    for list_attr in ("stmts", "else_stmts"):
                        sub_l = getattr(nd, list_attr, None)
                        if sub_l:
                            for sub_i in sub_l:
                                if isinstance(sub_i, ExprNode):
                                    stack.append(sub_i)
                    branches = getattr(nd, "branches", None)
                    if branches:
                        for c_b, b_sts in branches:
                            if isinstance(c_b, ExprNode):
                                stack.append(c_b)
                            if b_sts:
                                for sub_i in b_sts:
                                    if isinstance(sub_i, ExprNode):
                                        stack.append(sub_i)
                    decls = getattr(nd, "declarations", None)
                    if decls:
                        for _dn, ie in decls:
                            if isinstance(ie, ExprNode):
                                stack.append(ie)

        def _mark_pdef(pdef: ParamDef, sc: AstNode | None) -> None:
            pid = int(pdef.id)
            if pid in visited_pdefs:
                return
            visited_pdefs.add(pid)
            if pdef.expr is not None:
                _collect_expr_refs(pdef.expr, pdef.owner_node or pdef.scope_node or sc)
            else:
                dep_pids.add(pid)
                if pdef.name:
                    dep_names.add(pdef.name)

        def _mark_name(nm: str, sc: AstNode | None) -> None:
            pdef = self.doc._lookup_param_in_scope(nm, sc)
            if pdef is not None:
                _mark_pdef(pdef, sc)
            else:
                dep_names.add(nm)

        for p in self.phases:
            for pd in p.cell_param_defs.values():
                _mark_pdef(pd, p.str_node)
            for sn in p.site_nodes.values():
                for pd in sn.node_params.values():
                    _mark_pdef(pd, sn)
                for pd in sn.adps.values():
                    _mark_pdef(pd, sn)
            for sub in p.str_node.iter_subtree():
                for pd in sub.node_params.values():
                    _mark_pdef(pd, sub)
                for av in sub.attrs.values():
                    if isinstance(av, ParamDef):
                        _mark_pdef(av, sub)
                    elif isinstance(av, ExprNode):
                        _collect_expr_refs(av, sub)
                if isinstance(sub, RigidNode):
                    for dlist in (sub.points, sub.z_matrix, sub.ops):
                        for dnode in dlist:
                            for arg in dnode.args:
                                if isinstance(arg, ParamDef):
                                    _mark_pdef(arg, dnode)
                                elif isinstance(arg, ExprNode):
                                    _collect_expr_refs(arg, dnode)
                if isinstance(sub, DirectiveNode):
                    for arg in sub.args:
                        if isinstance(arg, ParamDef):
                            _mark_pdef(arg, sub)
                        elif isinstance(arg, ExprNode):
                            _collect_expr_refs(arg, sub)

        for gs in self.geometric_specs:
            if isinstance(gs.tol_expr, ParamDef):
                _mark_pdef(gs.tol_expr, gs.scope_node or self.doc.root)
            elif isinstance(gs.tol_expr, ExprNode):
                _collect_expr_refs(gs.tol_expr, gs.scope_node or self.doc.root)

        for ispec in self.interaction_specs:
            sc_i = ispec.scope_node or self.doc.root
            for ex in (
                ispec.eqn,
                ispec.radius_expr,
                ispec.closest_n_expr,
                ispec.from_n_expr,
                ispec.to_n_expr,
                ispec.anti_bump_distance_expr,
                ispec.anti_bump_weight_expr,
            ):
                if isinstance(ex, ParamDef):
                    _mark_pdef(ex, sc_i)
                elif isinstance(ex, ExprNode):
                    _collect_expr_refs(ex, sc_i)

        for grs_list in self._grs_nodes_by_phase.values():
            for rn in grs_list:
                if rn.eqn is not None:
                    _collect_expr_refs(rn.eqn, rn.parent or self.doc.root)

        if not need_all[0]:
            for t in self.objective_terms:
                _collect_expr_refs(t.eqn, t.scope_node or self.doc.root)
                if need_all[0]:
                    break

        if has_qpa and not need_all[0]:
            from crystra.inp.ast_nodes import HklIsNode, StrNode

            _qpa_kws = frozenset({
                "scale", "a", "b", "c", "al", "be", "ga", "occ",
                "brindley_diameter_mm", "brindley_r_cm", "cell_mass", "cell_volume",
                "weight_percent", "corrected_weight_percent", "weight_percent_amorphous",
                "Phase_Density_g_on_cm3", "Phase_LAC_1_on_cm", "MVW",
            })
            for nd_q in self.doc.root.iter_subtree():
                if isinstance(nd_q, (StrNode, HklIsNode)):
                    for kw_q, pv_q in nd_q.node_params.items():
                        if kw_q in _qpa_kws and isinstance(pv_q, ParamDef):
                            _mark_pdef(pv_q, nd_q)
                    for sub_q in nd_q.children:
                        if isinstance(sub_q, SiteNode):
                            for sk_q, pv_q in sub_q.node_params.items():
                                if sk_q == "occ" and isinstance(pv_q, ParamDef):
                                    _mark_pdef(pv_q, sub_q)
                            for pd_occ in self.doc.params.params_by_owner(sub_q):
                                if pd_occ.keyword == "occ":
                                    _mark_pdef(pd_occ, sub_q)
                        elif isinstance(sub_q, DirectiveNode) and (
                            sub_q.keyword in ("MVW", "Brindley", "brindley", "cell_mass")
                            or sub_q.keyword.lower().startswith("brindley")
                        ):
                            for pv_q in sub_q.node_params.values():
                                if isinstance(pv_q, ParamDef):
                                    _mark_pdef(pv_q, sub_q)
                            for av_q in sub_q.attrs.values():
                                if isinstance(av_q, ParamDef):
                                    _mark_pdef(av_q, sub_q)
                                elif isinstance(av_q, ExprNode):
                                    _collect_expr_refs(av_q, sub_q)
                            for pd_q in self.doc.params.params_by_owner(sub_q):
                                _mark_pdef(pd_q, sub_q)

        if need_all[0]:
            self._hybrid_dep_indices_cache[key] = (act, None)
            return None

        def _inside_any_phase(nd: AstNode | None) -> bool:
            cur = nd
            while cur is not None:
                if id(cur) in phase_str_ids:
                    return True
                cur = cur.parent
            return False

        indices: list[int] = []
        for j, sp in enumerate(act):
            if sp.param_id is not None and int(sp.param_id) in dep_pids:
                indices.append(j)
            elif sp.name and sp.name in dep_names:
                indices.append(j)
            elif _inside_any_phase(sp.scope_node) or (
                sp.param_def is not None and _inside_any_phase(sp.param_def.owner_node)
            ):
                indices.append(j)

        res_t = tuple(indices)
        self._hybrid_dep_indices_cache[key] = (act, res_t)
        return res_t

    def evaluate(
        self,
        theta_or_ctx: np.ndarray | EvalContext,
        *,
        active_specs: Sequence[ActiveParamSpec] | None = None,
        unrefined_specs: Sequence[ActiveParamSpec] | None = None,
    ) -> RestraintEvalResult:
        """Evaluate all geometric restraints, interactions, penalties, and restraints."""
        act = active_specs if active_specs is not None else self._bound_active_specs
        unref = unrefined_specs if unrefined_specs is not None else self._bound_unrefined_specs
        eff_cbs: dict[str, Any] = {}
        eff_res: dict[str, float] = {}

        if isinstance(theta_or_ctx, EvalContext):
            base_ctx = theta_or_ctx
            theta_arr = None
        else:
            theta_arr = np.asarray(theta_or_ctx, dtype=np.float64)
            native_out = self.evaluate_native(
                theta_arr,
                active_specs=act,
                unrefined_specs=unref,
                compute_rest_jac=False,
                compute_pen_derivs=False,
            )
            if native_out is not None:
                return native_out[0]
            eff_cbs, eff_res, _eff_qn, _eff_qids = self._resolve_bound_env(theta_arr, scope_node=self.doc.root)
            base_ctx = _make_ctx_from_theta(
                self.doc,
                theta_arr,
                act,
                unref,
                scope_node=self.doc.root,
                name_overrides=_eff_qn or None,
                extra_id_values=_eff_qids or None,
                callbacks=eff_cbs or None,
                reserved=eff_res or None,
            )

        per_phase_named, global_named, sg_values, extra_id_vals, per_phase_cell_res = self._evaluate_geometry_and_interactions(base_ctx)
        sg_cbs = self.sites_geometry_callbacks(sg_values)

        pen_vals: list[float] = []
        rest_vals: list[float] = []
        t_ctx_cache: dict[tuple[int, int | None], Any] = {}
        ext_val_cache: dict[tuple[int, int | None], dict[str, float | None]] = {}
        doc_fns = self.doc.functions

        for term in self.objective_terms:
            term_scope = term.scope_node or self.doc.root
            ctx_key = (id(term_scope), term.phase_idx)
            t_ctx = t_ctx_cache.get(ctx_key)
            if t_ctx is None:
                merged_names = dict(global_named)
                if term.phase_idx is not None and term.phase_idx in per_phase_named:
                    merged_names.update(per_phase_named[term.phase_idx])
                phase_cell_res = (
                    per_phase_cell_res.get(term.phase_idx)
                    if term.phase_idx is not None
                    else None
                )

                if theta_arr is not None:
                    term_cbs, term_res, term_qn, term_qids = self._resolve_bound_env(theta_arr, scope_node=term_scope)
                    if phase_cell_res:
                        for ck, cv in phase_cell_res.items():
                            term_res.setdefault(ck, cv)
                    if term_qn:
                        merged_names.update(term_qn)
                    term_cbs.update(sg_cbs)
                    merged_ids = {**term_qids, **extra_id_vals}
                    t_ctx = _make_ctx_from_theta(
                        self.doc,
                        theta_arr,
                        act,
                        unref,
                        scope_node=term_scope,
                        name_overrides=merged_names,
                        extra_id_values=merged_ids,
                        callbacks=term_cbs,
                        reserved=term_res or None,
                    )
                else:
                    t_ctx = self._make_scoped_ctx(
                        base_ctx,
                        term_scope,
                        name_overrides=merged_names,
                        extra_id_values=extra_id_vals,
                        extra_callbacks=sg_cbs,
                        extra_reserved=phase_cell_res,
                    )
                t_ctx_cache[ctx_key] = t_ctx
                ext_val_cache[ctx_key] = {}

            val: float | None = None
            compiled = compile_fast_scalar_eval(term.eqn, doc_fns)
            if compiled is not None:
                c_fn, ext_names = compiled
                v_map = ext_val_cache[ctx_key]
                ext_vals: list[float] = []
                ok_ext = True
                for nm in ext_names:
                    if nm in v_map:
                        cached_v = v_map[nm]
                        if cached_v is None:
                            ok_ext = False
                            break
                        ext_vals.append(cached_v)
                    else:
                        try:
                            raw_v = t_ctx.lookup_var(nm, term.eqn.source_file, term.eqn.source_line)
                        except ExprEvalError:
                            v_map[nm] = None
                            ok_ext = False
                            break
                        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                            v_map[nm] = None
                            ok_ext = False
                            break
                        fv = float(raw_v)
                        v_map[nm] = fv
                        ext_vals.append(fv)
                if ok_ext:
                    try:
                        cand_v = float(c_fn(tuple(ext_vals)))
                        if math.isfinite(cand_v):
                            val = cand_v
                    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                        val = None
            if val is None:
                val = float(term.eqn.eval_float(t_ctx))
            if term.kind == "penalty":
                pen_vals.append(val)
            else:
                rest_vals.append(val)

        return RestraintEvalResult(
            penalty_scalars=np.asarray(pen_vals, dtype=np.float64),
            restraint_residuals=np.asarray(rest_vals, dtype=np.float64),
            named_values=global_named,
            sites_geometry_values=sg_values,
        )

    def make_problem_callbacks(
        self,
        active_specs: Sequence[ActiveParamSpec],
        unrefined_specs: Sequence[ActiveParamSpec] = (),
    ) -> tuple[Callable[[np.ndarray], np.ndarray] | None, Callable[[np.ndarray], np.ndarray] | None]:
        """Return `(eval_penalty_scalars, eval_restraints)` callbacks for `OptimizationProblem`."""
        has_pen = any(t.kind == "penalty" for t in self.objective_terms)
        has_rest = any(t.kind == "restraint" for t in self.objective_terms)
        act_t = tuple(active_specs)
        unref_t = tuple(unrefined_specs)

        def _eval_pen(th: np.ndarray) -> np.ndarray:
            nat = self.evaluate_native(
                th,
                active_specs=act_t,
                unrefined_specs=unref_t,
                compute_rest_jac=False,
                compute_pen_derivs=False,
            )
            if nat is not None:
                return nat[0].penalty_scalars
            return self.evaluate(th, active_specs=act_t, unrefined_specs=unref_t).penalty_scalars

        def _eval_rest(th: np.ndarray) -> np.ndarray:
            nat = self.evaluate_native(
                th,
                active_specs=act_t,
                unrefined_specs=unref_t,
                compute_rest_jac=False,
                compute_pen_derivs=False,
            )
            if nat is not None:
                return nat[0].restraint_residuals
            return self.evaluate(th, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals

        return (_eval_pen if has_pen else None), (_eval_rest if has_rest else None)

    def bind_to_problem(self, problem: OptimizationProblem) -> OptimizationProblem:
        """Bind geometric/interaction restraint & penalty evaluators onto an `OptimizationProblem`."""
        self._bound_problem = problem
        setattr(problem, "_restraint_system", self)
        self._bound_active_specs = tuple(problem.params)
        self._bound_unrefined_specs = tuple(problem.unrefined_params)
        from crystra.inp._vm_bridge import get_native_vm

        _has_vm_pen = get_native_vm() is not None
        if (
            self.geometric_specs
            or self._has_qpa_provider()
            or self.has_grs_terms
            or any(ispec.eqn is not None for ispec in self.interaction_specs)
            or (not _has_vm_pen and self.interaction_specs)
        ):
            problem.prefer_bfgs_pen_hess = True
        setattr(problem, "_has_interaction_specs", bool(self.interaction_specs))
        setattr(problem, "_has_grs_terms", bool(self.has_grs_terms))
        bound_res: dict[str, float] = {"Peak_Calculation_Step": 0.01}
        if problem.x_range is not None:
            bound_res["X1"] = float(problem.x_range[0])
            bound_res["X2"] = float(problem.x_range[1])
        bound_cb: dict[str, Any] = {}
        yobs_dx_cb = getattr(problem, "_yobs_dx_cb", None)
        if yobs_dx_cb is not None:
            bound_cb["Yobs_dx_at"] = yobs_dx_cb
        self._bound_reserved = bound_res
        self._bound_callbacks = bound_cb
        eval_pen, eval_rest = self.make_problem_callbacks(problem.params, problem.unrefined_params)
        _last_pen_cache: list[Any] = [None, False, None, None]
        if eval_pen is not None:
            def _eval_pen_cached(th: np.ndarray) -> np.ndarray:
                th_b = np.asarray(th, dtype=np.float64).tobytes()
                _lr = getattr(self._bound_problem, "_live_solver_reserved", None)
                _lsig = tuple(sorted((str(k), float(v)) for k, v in _lr.items())) if _lr else ()
                _ck = (th_b, _lsig)
                if _last_pen_cache[0] == _ck and _last_pen_cache[3] is not None:
                    return _last_pen_cache[3].copy()
                nat = self.evaluate_native(
                    th,
                    active_specs=act_t,
                    unrefined_specs=unref_t,
                    compute_rest_jac=False,
                    compute_pen_derivs=False,
                )
                if nat is not None:
                    _ps = nat[0].penalty_scalars
                    _last_pen_cache[0] = _ck
                    _last_pen_cache[1] = False
                    _last_pen_cache[2] = None
                    _last_pen_cache[3] = _ps.copy()
                    return _ps
                return eval_pen(th)
            problem.eval_penalty_scalars = _eval_pen_cached
        if eval_rest is not None:
            problem.eval_restraints = eval_rest

        has_pen = eval_pen is not None
        has_rest = eval_rest is not None
        act_t = self._bound_active_specs
        unref_t = self._bound_unrefined_specs

        if has_rest:
            def _get_restraint_dep_cols() -> tuple[int, ...] | None:
                return self._hybrid_dep_param_indices(act_t)

            setattr(problem, "_restraint_dep_cols_fn", _get_restraint_dep_cols)
            if hasattr(problem, "restraint_dep_cols"):
                delattr(problem, "restraint_dep_cols")

            def _eval_rest_and_jac_native(th: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
                native_out = self.evaluate_native(
                    th,
                    active_specs=act_t,
                    unrefined_specs=unref_t,
                    compute_rest_jac=True,
                    compute_pen_derivs=False,
                )
                if native_out is not None and native_out[1] is not None:
                    return native_out[0].restraint_residuals, native_out[1]
                from crystra.inp._vm_bridge import get_native_vm

                if get_native_vm() is None:
                    return None
                dep_idx = self._hybrid_dep_param_indices(act_t)
                if dep_idx is None:
                    return None
                th_arr = np.asarray(th, dtype=np.float64)
                p_cnt = len(act_t)
                r0 = self.evaluate(th_arr, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                n_r = int(r0.size)
                if n_r == 0 or p_cnt == 0:
                    return r0, np.zeros((n_r, p_cnt), dtype=np.float64)
                jac = np.zeros((n_r, p_cnt), dtype=np.float64)
                for j in dep_idx:
                    sp = act_t[j]
                    th_j = float(th_arr[j])
                    emin = sp.min_val
                    if (sp.keyword == "scale" or "scale" in sp.aliased_keywords) and th_j >= 0.0:
                        if not math.isfinite(emin) or emin < 0.0:
                            emin = 0.0
                    h = max(sp.del_step, 1e-7 * max(1.0, abs(th_j)))
                    if sp.keyword == "scale" or "scale" in sp.aliased_keywords:
                        h = min(h, max(1e-12, 1e-3 * abs(th_j)))
                    avail_lo = (th_j - emin) if math.isfinite(emin) else math.inf
                    avail_hi = (sp.max_val - th_j) if math.isfinite(sp.max_val) else math.inf
                    if h <= avail_lo and h <= avail_hi:
                        th_p, th_m = th_arr.copy(), th_arr.copy()
                        th_p[j] = th_j + h
                        th_m[j] = th_j - h
                        rp = self.evaluate(th_p, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        rm = self.evaluate(th_m, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        jac[:, j] = (rp - rm) / (2.0 * h)
                    elif avail_lo >= 1e-12 and avail_hi >= 1e-12:
                        h_sym = min(h, 0.5 * avail_lo, 0.5 * avail_hi)
                        th_p, th_m = th_arr.copy(), th_arr.copy()
                        th_p[j] = th_j + h_sym
                        th_m[j] = th_j - h_sym
                        rp = self.evaluate(th_p, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        rm = self.evaluate(th_m, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        jac[:, j] = (rp - rm) / (2.0 * h_sym)
                    elif avail_hi >= 1e-12:
                        step = min(h, 0.5 * avail_hi)
                        th_p = th_arr.copy()
                        th_p[j] = th_j + step
                        rp = self.evaluate(th_p, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        jac[:, j] = (rp - r0) / step
                    elif avail_lo >= 1e-12:
                        step = min(h, 0.5 * avail_lo)
                        th_m = th_arr.copy()
                        th_m[j] = th_j - step
                        rm = self.evaluate(th_m, active_specs=act_t, unrefined_specs=unref_t).restraint_residuals
                        jac[:, j] = (r0 - rm) / step
                return r0, jac

            problem.eval_restraints_and_jac = _eval_rest_and_jac_native

        if has_pen:
            def _eval_pen_and_derivs_native(
                th: np.ndarray,
                *,
                need_hess: bool = True,
                need_grs_hess: bool = True,
            ) -> tuple[float, np.ndarray, np.ndarray] | None:
                th_bytes = np.asarray(th, dtype=np.float64).tobytes()
                _lr = getattr(self._bound_problem, "_live_solver_reserved", None)
                _lsig = tuple(sorted((str(k), float(v)) for k, v in _lr.items())) if _lr else ()
                _ck = (th_bytes, _lsig)
                _want_full_h = bool(need_hess and need_grs_hess)
                if _last_pen_cache[0] == _ck and _last_pen_cache[2] is not None and (_last_pen_cache[1] or not _want_full_h):
                    p_c, g_c, h_c = _last_pen_cache[2]
                    return p_c, g_c.copy(), h_c.copy()
                native_out = self.evaluate_native(
                    th,
                    active_specs=act_t,
                    unrefined_specs=unref_t,
                    compute_rest_jac=False,
                    compute_pen_derivs=True,
                    compute_pen_hess=_want_full_h,
                )
                if native_out is not None and native_out[2] is not None and native_out[3] is not None:
                    _ps_n = native_out[0].penalty_scalars
                    res_p = (float(np.sum(_ps_n)), native_out[2], native_out[3])
                    _last_pen_cache[0] = _ck
                    _last_pen_cache[1] = _want_full_h
                    _last_pen_cache[2] = (res_p[0], res_p[1].copy(), res_p[2].copy())
                    _last_pen_cache[3] = _ps_n.copy()
                    return res_p
                from crystra.inp._vm_bridge import get_native_vm

                if get_native_vm() is None:
                    return None
                dep_idx = self._hybrid_dep_param_indices(act_t)
                if dep_idx is None:
                    return None
                th_arr = np.asarray(th, dtype=np.float64)
                p_cnt = len(act_t)
                p0 = float(np.sum(self.evaluate(th_arr, active_specs=act_t, unrefined_specs=unref_t).penalty_scalars))
                grad_p = np.zeros(p_cnt, dtype=np.float64)
                hess_diag = np.zeros(p_cnt, dtype=np.float64)
                for j in dep_idx:
                    sp = act_t[j]
                    h = max(1e-5 * max(1.0, abs(float(th_arr[j]))), sp.del_step)
                    th_p = th_arr.copy()
                    th_p[j] += h
                    pp = float(np.sum(self.evaluate(th_p, active_specs=act_t, unrefined_specs=unref_t).penalty_scalars))
                    if need_hess:
                        th_m = th_arr.copy()
                        th_m[j] -= h
                        pm = float(np.sum(self.evaluate(th_m, active_specs=act_t, unrefined_specs=unref_t).penalty_scalars))
                        grad_p[j] = (pp - pm) / (2.0 * h)
                        hess_diag[j] = max(0.0, (pp - 2.0 * p0 + pm) / (h * h))
                    else:
                        grad_p[j] = (pp - p0) / h
                return p0, grad_p, hess_diag

            setattr(_eval_pen_and_derivs_native, "_accepts_need_hess", True)
            setattr(_eval_pen_and_derivs_native, "_accepts_need_grs_hess", True)
            problem.eval_penalty_terms_and_derivs = _eval_pen_and_derivs_native

            def _eval_pen_hess_act_native(
                th: np.ndarray,
                act_pen: np.ndarray,
                steps_act: np.ndarray,
            ) -> np.ndarray | None:
                th_arr = np.asarray(th, dtype=np.float64)
                k_act = int(act_pen.size)
                if k_act == 0:
                    return np.zeros((0, 0), dtype=np.float64)
                bundle_h = self._get_or_compile_vm_bundle(act_t)
                if bundle_h is None:
                    return None
                _live_res_ref = getattr(self._bound_problem, "_live_solver_reserved", None)
                _live_res_key = tuple(sorted((str(k), float(v)) for k, v in _live_res_ref.items())) if _live_res_ref else ()
                _unref_vals_key = tuple(float(u.value) for u in unref_t)
                _ah_key = (id(bundle_h), th_arr.tobytes(), _unref_vals_key, _live_res_key)
                _ah_cache = getattr(self, "_ai_hess_prep_cache", None)
                prep = _ah_cache.get(_ah_key) if _ah_cache is not None else None
                if prep is None:
                    if _eval_pen_and_derivs_native(th_arr, need_hess=False) is None:
                        return None
                    _ah_cache = getattr(self, "_ai_hess_prep_cache", None)
                    prep = _ah_cache.get(_ah_key) if _ah_cache is not None else None
                    if prep is None:
                        return None
                ab_calls, sg_calls, pen_du_map, sj_by_phase = prep
                from crystra.modules._native_bridge import get_native_domain
                dom_h = get_native_domain()
                if dom_h is None:
                    return None
                h_act = np.zeros((k_act, k_act), dtype=np.float64)
                for p_idx, nm, si_map, ab_args in ab_calls:
                    du_w = pen_du_map.get((p_idx, nm), 0.0)
                    if du_w == 0.0:
                        continue
                    s_jacs = sj_by_phase.get(p_idx, {})
                    n_s = len(si_map)
                    j_mat = np.zeros((n_s * 3, k_act), dtype=np.float64)
                    for idx_s, si_s in enumerate(si_map):
                        j_s = s_jacs.get(si_s)
                        if j_s is not None:
                            j_mat[idx_s * 3 : (idx_s + 1) * 3, :] = j_s[:, act_pen]
                    _v_ab, _gf_ab, _hf_ab, h_full = dom_h.ai_anti_bump_eval_hess_native(*ab_args)
                    h_act += (0.5 * du_w) * (j_mat.T @ h_full @ j_mat)
                if sg_calls:
                    for p_idx, nm, lbl_si_pairs, ax_pairs, sg_args in sg_calls:
                        du_w = pen_du_map.get((p_idx, nm), 0.0)
                        if du_w == 0.0:
                            continue
                        p_ref_h = self._phase_by_idx.get(p_idx)
                        if p_ref_h is None or p_ref_h.rigid_coord is not None or p_ref_h.has_local_site_exprs:
                            return None
                        s_jacs = sj_by_phase.get(p_idx, {})
                        si_to_lbl = {si_s: si_lbl for si_lbl, si_s in lbl_si_pairs if si_s >= 0}
                        k_ax = len(ax_pairs)
                        j_ax_act = np.zeros((k_ax, k_act), dtype=np.float64)
                        for m_i, (si_lbl_m, ax_m) in enumerate(ax_pairs):
                            si_s_m = lbl_si_pairs[si_lbl_m][1]
                            j_s = s_jacs.get(si_s_m)
                            if j_s is not None:
                                j_ax_act[m_i, :] = j_s[ax_m, act_pen]
                        pert_ii: list[int] = []
                        pert_si: list[int] = []
                        pert_ax: list[int] = []
                        pert_df: list[float] = []
                        for ii_c, j_h in enumerate(act_pen):
                            hits: list[tuple[int, int, float]] = []
                            for si_s, j_s in s_jacs.items():
                                si_lbl_c = si_to_lbl.get(si_s)
                                if si_lbl_c is None:
                                    continue
                                for ax_c in range(3):
                                    c_val = float(j_s[ax_c, j_h])
                                    if c_val != 0.0:
                                        hits.append((si_lbl_c, ax_c, c_val))
                            if len(hits) > 1:
                                return None
                            if len(hits) == 1:
                                pert_ii.append(ii_c)
                                pert_si.append(hits[0][0])
                                pert_ax.append(hits[0][1])
                                pert_df.append(hits[0][2] * float(steps_act[ii_c]))
                        if pert_ii:
                            ok_sg, dg_mat = dom_h.ai_eval_sg_hess_act_native(
                                *sg_args,
                                np.asarray(pert_si, dtype=np.int64),
                                np.asarray(pert_ax, dtype=np.int64),
                                np.asarray(pert_df, dtype=np.float64),
                            )
                            if not ok_sg:
                                return None
                            for lin_k, ii_c in enumerate(pert_ii):
                                inv_st = 0.5 * du_w / float(steps_act[ii_c])
                                h_act[:, ii_c] += inv_st * (j_ax_act.T @ dg_mat[lin_k])
                return 0.5 * (h_act + h_act.T)

            problem.eval_penalty_hessian_act = _eval_pen_hess_act_native
        return problem

    def compute_restraint_metrics(
        self,
        theta: np.ndarray,
        active_specs: Sequence[ActiveParamSpec] | None = None,
        unrefined_specs: Sequence[ActiveParamSpec] | None = None,
    ) -> dict[str, Any]:
        """Return diagnostic dictionary of evaluated terms, named values, and `sites_geometry`."""
        res = self.evaluate(theta, active_specs=active_specs, unrefined_specs=unrefined_specs)
        return {
            "penalty_terms": res.penalty_scalars,
            "restraint_terms": res.restraint_residuals,
            "named_values": res.named_values,
            "sites_geometry": res.sites_geometry_values,
        }

    def populate_solve_result(
        self,
        solve_result: SolveResult,
        active_specs: Sequence[ActiveParamSpec] | None = None,
        unrefined_specs: Sequence[ActiveParamSpec] | None = None,
    ) -> RestraintEvalResult:
        """Evaluate dependent AST equations (e.g. `Sites_Geometry_*`) at `solve_result.theta`."""
        act = active_specs if active_specs is not None else self._bound_active_specs
        unref = unrefined_specs if unrefined_specs is not None else self._bound_unrefined_specs
        theta_arr = np.asarray(solve_result.theta, dtype=np.float64)

        id_esds: dict[int, float] = {}
        name_esds: dict[str, float] = {}
        for sp in act:
            ev: float | None = None
            if sp.param_id is not None and sp.param_id in solve_result.esds:
                ev = float(solve_result.esds[sp.param_id])
            elif sp.name in solve_result.esds:
                ev = float(solve_result.esds[sp.name])
            elif sp.param_id is not None and sp.param_id in solve_result.params:
                ev = solve_result.params[sp.param_id].esd
            elif sp.name in solve_result.params:
                ev = solve_result.params[sp.name].esd
            if ev is not None and math.isfinite(ev):
                if sp.param_id is not None:
                    id_esds[int(sp.param_id)] = ev
                if not sp.name.startswith("__anon_") and (sp.param_def is None or not sp.param_def.is_local):
                    name_esds[sp.name] = ev

        err_cb = None
        if solve_result.cov_matrix is not None and solve_result.cov_matrix.size > 0:
            err_cb = make_error_callback(
                solve_result.cov_matrix,
                [sp.name for sp in act],
                [sp.param_id for sp in act],  # type: ignore[arg-type]
                doc=self.doc,
            )

        eff_cbs, eff_res, eff_qn, eff_qids = self._resolve_bound_env(theta_arr, scope_node=self.doc.root)
        if err_cb is not None:
            eff_cbs["Error"] = err_cb
        base_ctx = _make_ctx_from_theta(
            self.doc,
            theta_arr,
            act,
            unref,
            scope_node=self.doc.root,
            name_overrides=eff_qn or None,
            extra_id_values=eff_qids or None,
            callbacks=eff_cbs or None,
            reserved=eff_res or None,
            param_esds=name_esds,
            id_esds=id_esds,
        )
        per_phase_named, global_named, sg_values, extra_id_vals, per_phase_cell_res = self._evaluate_geometry_and_interactions(base_ctx)
        sg_cbs = self.sites_geometry_callbacks(sg_values)

        restraint_param_vals: dict[int, float] = {}
        if self.objective_terms:
            try:
                rs_ev = self.evaluate(theta_arr, active_specs=act, unrefined_specs=unref)
                pen_i = 0
                rest_i = 0
                for term in self.objective_terms:
                    if term.kind == "penalty":
                        if pen_i < rs_ev.penalty_scalars.size:
                            val_t = float(rs_ev.penalty_scalars[pen_i])
                            for tpid in term.param_ids:
                                restraint_param_vals[tpid] = val_t
                        pen_i += 1
                    else:
                        if rest_i < rs_ev.restraint_residuals.size:
                            val_t = float(rs_ev.restraint_residuals[rest_i])
                            for tpid in term.param_ids:
                                restraint_param_vals[tpid] = val_t
                        rest_i += 1
            except Exception:
                restraint_param_vals.clear()

        for pdef in self.doc.params.all_params:
            if pdef.is_refined or (pdef.expr is None and pdef.id not in extra_id_vals):
                continue
            if pdef.id in extra_id_vals:
                val = float(extra_id_vals[pdef.id])
            elif pdef.id in restraint_param_vals:
                val = restraint_param_vals[pdef.id]
            else:
                scope = pdef.owner_node or pdef.scope_node or self.doc.root
                merged_names = dict(global_named)
                p_cell_res: dict[str, float] | None = None
                cur = scope
                while cur is not None:
                    if isinstance(cur, StrNode):
                        for ph in self.phases:
                            if ph.str_node is cur:
                                merged_names.update(per_phase_named.get(ph.phase_idx, {}))
                                p_cell_res = per_phase_cell_res.get(ph.phase_idx)
                                break
                        break
                    cur = cur.parent
                p_cbs, p_res, p_qn, p_qids = self._resolve_bound_env(theta_arr, scope_node=scope)
                if p_cell_res:
                    for ck, cv in p_cell_res.items():
                        if scope is not cur:
                            _shadow = self.doc._lookup_param_in_scope(ck, scope)
                            if _shadow is not None and _shadow.owner_node is not cur:
                                continue
                        p_res.setdefault(ck, cv)
                if p_qn:
                    merged_names.update(p_qn)
                p_cbs.update(sg_cbs)
                if err_cb is not None:
                    p_cbs["Error"] = err_cb
                merged_ids = {**p_qids, **extra_id_vals}
                ctx = _make_ctx_from_theta(
                    self.doc,
                    theta_arr,
                    act,
                    unref,
                    scope_node=scope,
                    name_overrides=merged_names,
                    extra_id_values=merged_ids,
                    callbacks=p_cbs,
                    reserved=p_res or None,
                    param_esds=name_esds,
                    id_esds=id_esds,
                )
                try:
                    val = float(pdef.expr.eval_float(ctx))
                except ExprEvalError:
                    continue
            if math.isfinite(val):
                existing = solve_result.params.get(pdef.id)
                pr = ParamResult(
                    name=pdef.name,
                    value=val,
                    esd=existing.esd if existing is not None else None,
                    limit_tag=existing.limit_tag if existing is not None else None,
                    limit_kind=existing.limit_kind if existing is not None else None,
                    limit_val=existing.limit_val if existing is not None else None,
                    refined=False,
                    param_id=pdef.id,
                )
                solve_result.params[pdef.id] = pr
                if not pdef.is_anonymous and not pdef.is_local:
                    solve_result.params[pdef.name] = pr

        return RestraintEvalResult(
            penalty_scalars=np.zeros(0, dtype=np.float64),
            restraint_residuals=np.zeros(0, dtype=np.float64),
            named_values=global_named,
            sites_geometry_values=sg_values,
        )


def format_iucr_esd(
    val: float,
    esd: float | None,
    *,
    default_decimals: int = 5,
) -> str:
    """Format a crystallographic value with IUCr `(esd)` notation (rule of 19)."""
    v = 0.0 if abs(val) < 1e-15 else float(val)
    if esd is None or not math.isfinite(esd) or esd <= 0.0:
        return f"{v:.{default_decimals}f}"

    if esd >= 1.95:
        esd_int = int(round(esd))
        v_round = int(round(v))
        return f"{v_round}({esd_int})"

    decimals = 1
    while decimals < 12:
        scaled = esd * (10 ** decimals)
        if scaled >= 1.95:
            break
        decimals += 1
    esd_int = int(round(esd * (10 ** decimals)))
    if esd_int >= 20 and decimals > 1:
        decimals -= 1
        esd_int = int(round(esd * (10 ** decimals)))
    v_str = f"{v:.{decimals}f}"
    if v_str.startswith("-0.") and float(v_str) == 0.0:
        v_str = v_str[1:]
    return f"{v_str}({esd_int})"


def format_append_bond_lengths(
    entries_by_site: Sequence[tuple[str, Sequence[BondEntry]]],
    *,
    has_esds: bool = False,
) -> list[str]:
    """Format bond lengths & lower-triangular angles matching TOPAS V6 `append_bond_lengths`."""
    lines: list[str] = []
    for s1_label, entries in entries_by_site:
        if not entries:
            lines.append(f"{s1_label}:0")
            continue
        for row_idx, be in enumerate(entries):
            col1 = f"{s1_label}:0" if row_idx == 0 else ""
            col2 = f"{be.site2}:{be.sym_op_idx}"
            n1, n2, n3 = be.cell_shift
            d_str = format_iucr_esd(
                be.distance,
                be.distance_esd if has_esds else None,
                default_decimals=5,
            )
            ang_strs = [
                format_iucr_esd(
                    ae.angle,
                    ae.angle_esd if has_esds else None,
                    default_decimals=3,
                )
                for ae in be.angles
            ]
            line = f"{col1:<10s}{col2:<10s}{n1:4d}{n2:4d}{n3:4d}  {d_str}"
            if ang_strs:
                line += "  " + "  ".join(ang_strs)
            lines.append(line)
    return lines


def bond_length_entries(
    phase: PhaseStructureRef,
    ctx: EvalContext,
    *,
    cov_matrix: np.ndarray | None = None,
    active_specs: Sequence[ActiveParamSpec] = (),
    unrefined_specs: Sequence[ActiveParamSpec] = (),
    theta: np.ndarray | None = None,
    consider_lattice_parameters: bool = False,
    min_r: float = 0.0,
    max_r: float = 3.2,
    doc: InpDocument | None = None,
) -> list[tuple[str, list[BondEntry]]]:
    """Compute structured bond distances & angles with optional covariance ESD propagation."""
    cell0 = _eval_phase_cell(phase, ctx)
    l0 = cell0.orthogonalization_matrix
    fracs0 = (
        phase.eval_site_fracs(ctx)
        if phase.eval_site_fracs is not None
        else _eval_site_fracs_from_ast(phase.site_nodes, ctx)
    )

    eff_doc = doc or getattr(ctx, "_solver_doc", None)
    use_esd = (
        cov_matrix is not None
        and theta is not None
        and len(active_specs) > 0
        and cov_matrix.shape == (len(active_specs), len(active_specs))
    )

    def _eval_at_theta(th_vec: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if eff_doc is not None:
            sub_ctx = _make_ctx_from_theta(
                eff_doc,
                th_vec,
                active_specs,
                unrefined_specs,
                scope_node=phase.str_node,
                callbacks=dict(ctx.callbacks) or None,
                reserved=dict(ctx.reserved) or None,
            )
        else:
            p_map = dict(ctx.params)
            for j, sp in enumerate(active_specs):
                p_map[sp.name] = float(th_vec[j])
            sub_ctx = EvalContext(
                params=p_map,
                param_esds=dict(ctx.param_esds),
                functions=dict(ctx.functions),
                reserved=dict(ctx.reserved),
                callbacks=dict(ctx.callbacks),
            )
        if consider_lattice_parameters:
            c_th = _eval_phase_cell(phase, sub_ctx)
            l_th = c_th.orthogonalization_matrix
            fr_th = (
                phase.eval_site_fracs(sub_ctx)
                if phase.eval_site_fracs is not None
                else _eval_site_fracs_from_ast(phase.site_nodes, sub_ctx)
            )
        else:
            l_th = l0
            if phase.rigid_coordinator is not None:
                fr_th = _eval_site_fracs_from_ast(phase.site_nodes, sub_ctx)
                rpos = phase.rigid_coordinator.resolve_site_positions(sub_ctx, cell=cell0)
                bound = phase.rigid_coordinator.bound_site_names()
                for k, v in rpos.items():
                    if k in bound:
                        fr_th[k] = np.asarray(v, dtype=np.float64)
            elif phase.eval_site_fracs is not None:
                if theta is not None and phase.cell_param_defs:
                    th0_arr = np.asarray(theta, dtype=np.float64)
                    cell_pids = {
                        int(pd.id)
                        for pd in phase.cell_param_defs.values()
                        if isinstance(pd, ParamDef) and pd.expr is None
                    }
                    cell_pnames = {
                        pd.name
                        for pd in phase.cell_param_defs.values()
                        if isinstance(pd, ParamDef) and pd.expr is None and not pd.is_anonymous and not pd.is_local
                    }
                    frozen_vec = th_vec.copy()
                    changed = False
                    for idx_s, sp_s in enumerate(active_specs):
                        if (sp_s.param_id is not None and int(sp_s.param_id) in cell_pids) or (
                            sp_s.name in cell_pnames
                        ):
                            frozen_vec[idx_s] = float(th0_arr[idx_s])
                            changed = True
                    if changed:
                        if eff_doc is not None:
                            sub_ctx = _make_ctx_from_theta(
                                eff_doc,
                                frozen_vec,
                                active_specs,
                                unrefined_specs,
                                scope_node=phase.str_node,
                                callbacks=dict(ctx.callbacks) or None,
                                reserved=dict(ctx.reserved) or None,
                            )
                        else:
                            p_map2 = dict(ctx.params)
                            for idx_s, sp_s in enumerate(active_specs):
                                p_map2[sp_s.name] = float(frozen_vec[idx_s])
                            sub_ctx = EvalContext(
                                params=p_map2,
                                param_esds=dict(ctx.param_esds),
                                functions=dict(ctx.functions),
                                reserved=dict(ctx.reserved),
                                callbacks=dict(ctx.callbacks),
                            )
                fr_th = phase.eval_site_fracs(sub_ctx)
            else:
                fr_th = _eval_site_fracs_from_ast(phase.site_nodes, sub_ctx)
        return l_th, fr_th

    # Pre-evaluate perturbed L and site_fracs once per relevant parameter for fast ESD propagation
    p_cnt = len(active_specs)
    changed_l: dict[int, bool] = {}
    changed_sites: dict[int, set[str]] = {}
    site_changers: dict[str, list[int]] = {s: [] for s in fracs0}
    l_changers: list[int] = []
    fd_plus: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    fd_minus: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    fd_steps: dict[int, float] = {}
    if use_esd and theta is not None:
        th0 = np.asarray(theta, dtype=np.float64)
        geom_ref_names: set[str] = set()
        if eff_doc is not None:
            fns = eff_doc.functions
            for cp in phase.cell_param_defs.values():
                if isinstance(cp, ParamDef) and cp.expr is not None:
                    geom_ref_names.update(cp.expr.referenced_params(fns))
            for sn in phase.site_nodes.values():
                for ax_k in ("x", "y", "z"):
                    sp_ax = sn.node_params.get(ax_k)
                    if isinstance(sp_ax, ParamDef) and sp_ax.expr is not None:
                        geom_ref_names.update(sp_ax.expr.referenced_params(fns))
        _skip_non_geom_kws = frozenset({
            "bkg", "I", "scale", "beq", "occ", "u11", "u22", "u33", "u12", "u13", "u23",
            "ZE", "Zero_Error", "SD", "Specimen_Displacement", "Absorption",
            "CS_L", "CS_G", "Strain_L", "Strain_G", "LP_Factor", "sh_Cij_prm", "march_dollase",
        })
        for j, sp in enumerate(active_specs):
            if (
                phase.rigid_coordinator is None
                and (
                    sp.keyword.startswith("bkg")
                    or (sp.keyword in _skip_non_geom_kws and sp.name not in geom_ref_names)
                )
            ):
                continue
            h = max(1e-6 * max(1.0, abs(float(th0[j]))), sp.del_step)
            th_p = th0.copy()
            th_m = th0.copy()
            th_p[j] += h
            th_m[j] -= h
            lp_v, fp_v = _eval_at_theta(th_p)
            lm_v, fm_v = _eval_at_theta(th_m)
            l_diff = not np.array_equal(lp_v, lm_v)
            s_diff = {s for s in fracs0 if not np.array_equal(fp_v[s], fm_v[s])}
            if not l_diff and not s_diff:
                continue
            fd_steps[j] = h
            fd_plus[j] = (lp_v, fp_v)
            fd_minus[j] = (lm_v, fm_v)
            changed_l[j] = l_diff
            changed_sites[j] = s_diff
            if l_diff:
                l_changers.append(j)
            for s in s_diff:
                site_changers[s].append(j)

    def _cart_for(
        lbl: str,
        ep: int,
        shift: tuple[int, int, int],
        l_mat: np.ndarray,
        frac_map: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        op = phase.space_group.ops[ep]
        xf = op.R @ frac_map[lbl] + op.t + np.asarray(shift, dtype=np.float64)
        return l_mat @ xf

    def _prop_esd(grad: np.ndarray) -> float:
        if cov_matrix is None:
            return 0.0
        var = float(grad @ cov_matrix @ grad)
        return math.sqrt(max(0.0, var))

    out: list[tuple[str, list[BondEntry]]] = []
    min_cutoff = max(float(min_r), 1e-6)
    l_changers_set = set(l_changers)
    for s1_label, f1 in fracs0.items():
        r1 = l0 @ f1
        nbrs = _find_periodic_neighbors(
            s1_label,
            f1,
            r1,
            fracs0,
            phase.space_group,
            cell0,
            l0,
            sites_2_pattern="*",
            radius=float(max_r),
            only_eq_0=False,
            exclude_eq_0=False,
            no_self_interaction=False,
            allow_same_site_diff_cell=True,
            min_dist=min_cutoff,
            deduplicate_orbit=True,
        )
        s1_rel = l_changers_set | set(site_changers.get(s1_label, ()))
        entries: list[BondEntry] = []
        for i, (dist, s2_lbl, ep, n_tup, r2) in enumerate(nbrs):
            dist_esd: float | None = None
            s12_rel = s1_rel | set(site_changers.get(s2_lbl, ()))
            if use_esd:
                g_d = np.zeros(p_cnt, dtype=np.float64)
                for j in s12_rel:
                    lp, fp = fd_plus[j]
                    lm, fm = fd_minus[j]
                    dp = float(np.linalg.norm(_cart_for(s2_lbl, ep, n_tup, lp, fp) - (lp @ fp[s1_label])))
                    dm = float(np.linalg.norm(_cart_for(s2_lbl, ep, n_tup, lm, fm) - (lm @ fm[s1_label])))
                    g_d[j] = (dp - dm) / (2.0 * fd_steps[j])
                dist_esd = _prop_esd(g_d)

            angles: list[BondAngleEntry] = []
            for j_idx in range(i):
                _, sj_lbl, ep_j, nj_tup, rj = nbrs[j_idx]
                ang_val = compute_sites_angle([rj, r1, r2])
                ang_esd: float | None = None
                if use_esd:
                    g_a = np.zeros(p_cnt, dtype=np.float64)
                    ang_rel = s12_rel | set(site_changers.get(sj_lbl, ()))
                    for k in ang_rel:
                        lp, fp = fd_plus[k]
                        lm, fm = fd_minus[k]
                        ap = compute_sites_angle([
                            _cart_for(sj_lbl, ep_j, nj_tup, lp, fp),
                            lp @ fp[s1_label],
                            _cart_for(s2_lbl, ep, n_tup, lp, fp),
                        ])
                        am = compute_sites_angle([
                            _cart_for(sj_lbl, ep_j, nj_tup, lm, fm),
                            lm @ fm[s1_label],
                            _cart_for(s2_lbl, ep, n_tup, lm, fm),
                        ])
                        g_a[k] = (ap - am) / (2.0 * fd_steps[k])
                    ang_esd = _prop_esd(g_a)
                angles.append(
                    BondAngleEntry(
                        neighbor_j=f"{sj_lbl}:{ep_j}",
                        neighbor_i=f"{s2_lbl}:{ep}",
                        angle=ang_val,
                        angle_esd=ang_esd,
                    )
                )

            entries.append(
                BondEntry(
                    site1=s1_label,
                    site2=s2_lbl,
                    sym_op_idx=ep,
                    cell_shift=n_tup,
                    distance=dist,
                    distance_esd=dist_esd,
                    angles=tuple(angles),
                )
            )
        out.append((s1_label, entries))
    return out


def compute_bond_lengths(
    phase: PhaseStructureRef,
    ctx: EvalContext,
    *,
    cov_matrix: np.ndarray | None = None,
    active_specs: Sequence[ActiveParamSpec] = (),
    unrefined_specs: Sequence[ActiveParamSpec] = (),
    theta: np.ndarray | None = None,
    consider_lattice_parameters: bool = False,
    min_r: float = 0.0,
    max_r: float = 3.2,
    doc: InpDocument | None = None,
) -> list[str]:
    """Compute and format `append_bond_lengths` lines (with optional covariance ESDs)."""
    grouped = bond_length_entries(
        phase,
        ctx,
        cov_matrix=cov_matrix,
        active_specs=active_specs,
        unrefined_specs=unrefined_specs,
        theta=theta,
        consider_lattice_parameters=consider_lattice_parameters,
        min_r=min_r,
        max_r=max_r,
        doc=doc,
    )
    has_esds = cov_matrix is not None and theta is not None and len(active_specs) > 0
    return format_append_bond_lengths(grouped, has_esds=has_esds)


def bond_length_distances(
    phase: PhaseStructureRef,
    ctx: EvalContext,
    *,
    cov_matrix: np.ndarray | None = None,
    active_specs: Sequence[ActiveParamSpec] = (),
    unrefined_specs: Sequence[ActiveParamSpec] = (),
    theta: np.ndarray | None = None,
    consider_lattice_parameters: bool = False,
    min_r: float = 0.0,
    max_r: float = 3.2,
    doc: InpDocument | None = None,
) -> list[BondEntry]:
    """Return flat list of `BondEntry` records across all asymmetric-unit sites in `phase`."""
    grouped = bond_length_entries(
        phase,
        ctx,
        cov_matrix=cov_matrix,
        active_specs=active_specs,
        unrefined_specs=unrefined_specs,
        theta=theta,
        consider_lattice_parameters=consider_lattice_parameters,
        min_r=min_r,
        max_r=max_r,
        doc=doc,
    )
    flat: list[BondEntry] = []
    for _, entries in grouped:
        flat.extend(entries)
    return flat


__all__ = [
    "AtomicInteractionSpec",
    "BondAngleEntry",
    "BondEntry",
    "GeometricRestraintSpec",
    "ObjectiveTermSpec",
    "PhaseStructureRef",
    "RestraintError",
    "RestraintEvalResult",
    "RestraintSystem",
    "SiteRef",
    "bond_length_distances",
    "bond_length_entries",
    "compute_bond_lengths",
    "compute_sites_angle",
    "compute_sites_dihedral",
    "compute_sites_distance",
    "compute_sites_flatten",
    "format_append_bond_lengths",
    "format_iucr_esd",
    "match_site_pattern",
]
