"""Periodic symmetry-aware occupancy merging (`occ_merge` / `occ_merge_radius`)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.crystal.structure_factor import SiteModel
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site, site_multiplicity
from crystra.inp.ast_nodes import AstNode, InpDocument, ParamDef, SiteNode, StrNode
from crystra.inp.expr import EvalContext, ExprNode
from crystra.solver.problem import SolverConfigError
from crystra.solver.restraints import match_site_pattern


try:
    from crystra.modules._native_bridge import get_native_domain as _native_bridge_get_domain
except Exception:
    _native_bridge_get_domain = None  # type: ignore[assignment]


def _get_native_domain() -> Any | None:
    if _native_bridge_get_domain is None:
        return None
    try:
        return _native_bridge_get_domain()
    except Exception:
        return None


def _pack_sg_arrays(sg: SpaceGroup) -> tuple[np.ndarray, np.ndarray, int]:
    ops = sg.ops
    if not ops:
        return (
            np.zeros((0, 3, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            -1,
        )
    r_all = np.ascontiguousarray(np.stack([op.R for op in ops], axis=0), dtype=np.float64)
    t_all = np.ascontiguousarray(np.stack([op.t for op in ops], axis=0), dtype=np.float64)
    id_g_idx = -1
    eye3 = np.eye(3, dtype=np.int64)
    for g_idx, op in enumerate(ops):
        if np.array_equal(op.R, eye3) and np.allclose(op.t, 0.0, atol=1e-12):
            id_g_idx = int(g_idx)
            break
    return r_all, t_all, id_g_idx


@dataclass(frozen=True)
class OccMergeRule:
    """Single `occ_merge <site_pattern> occ_merge_radius <radius>` rule on a phase."""

    site_pattern: str
    radius_spec: ParamDef | ExprNode | float | None
    default_radius: float
    matched_site_indices: tuple[int, ...]

    def eval_radius(self, eval_ctx: EvalContext | None = None) -> float:
        """Evaluate the merge radius in Angstrom."""
        spec = self.radius_spec
        val: float
        if spec is None:
            val = float(self.default_radius)
        elif isinstance(spec, (int, float)) and not isinstance(spec, bool):
            val = float(spec)
        elif isinstance(spec, ParamDef):
            if spec.expr is not None and eval_ctx is not None:
                val = float(spec.expr.eval_float(eval_ctx))
            elif eval_ctx is not None and not spec.is_anonymous and not spec.is_auto:
                try:
                    val = float(eval_ctx.lookup_var(spec.name))
                except Exception:
                    val = float(spec.initial_value)
            else:
                id_vals = getattr(eval_ctx, "_solver_id_values", None) if eval_ctx is not None else None
                if isinstance(id_vals, Mapping) and spec.id in id_vals:
                    val = float(id_vals[spec.id])
                else:
                    val = float(spec.initial_value)
        elif isinstance(spec, ExprNode):
            val = float(spec.eval_float(eval_ctx if eval_ctx is not None else EvalContext()))
        else:
            val = float(self.default_radius)

        if not math.isfinite(val) or val < 0.0:
            raise SolverConfigError(f"occ_merge_radius must be finite and >= 0, got {val}")
        return val


def sphere_intersection_fraction(dist: float, r_i: float, r_j: float) -> float:
    """Return V_intersection(d, r_i, r_j) / ((4/3) * pi * r_i^3) for two spheres."""
    if r_i <= 0.0 or r_j <= 0.0:
        return 0.0
    if dist >= r_i + r_j:
        return 0.0
    if dist <= abs(r_i - r_j):
        return min((r_j / r_i) ** 3, 1.0)
    num = ((r_i + r_j - dist) ** 2) * (
        dist * dist + 2.0 * dist * (r_i + r_j) - 3.0 * ((r_i - r_j) ** 2)
    )
    return max(0.0, num / (16.0 * dist * (r_i ** 3)))


def _compute_occ_merge_impl(
    cell: UnitCell,
    site_coords: np.ndarray | Sequence[Sequence[float]],
    site_radii: np.ndarray | Sequence[float],
    sg: SpaceGroup,
    group_site_indices: Sequence[Sequence[int]],
    *,
    need_grads: bool = False,
    sg_arrays: tuple[np.ndarray, np.ndarray, int] | None = None,
    prepacked_groups: tuple[tuple[int, ...], np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[int, float], np.ndarray | None]:
    """Core occupancy + optional analytical coordinate-Jacobian computation."""
    coords = np.ascontiguousarray(site_coords, dtype=np.float64)
    radii = np.ascontiguousarray(site_radii, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"site_coords must have shape (N, 3), got {coords.shape}")

    ops = sg.ops
    n_sites = int(coords.shape[0])
    if not ops or n_sites == 0:
        return {}, (np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None)

    dom = _get_native_domain()
    if dom is not None and hasattr(dom, "compute_occ_merge_native"):
        r_all, t_all, id_g_idx = sg_arrays if sg_arrays is not None else _pack_sg_arrays(sg)
        if prepacked_groups is not None:
            grp_flat_list, grp_flat, grp_offs = prepacked_groups
        else:
            _grp_cache = globals().setdefault("_OCC_MERGE_GRP_CACHE", {})
            _grp_ck = tuple(tuple(int(idx) for idx in g) for g in group_site_indices if g)
            _grp_hit = _grp_cache.get(_grp_ck)
            if _grp_hit is not None:
                grp_flat_list, grp_flat, grp_offs = _grp_hit
            else:
                grp_flat_list = []
                grp_offs_list: list[int] = [0]
                for group in _grp_ck:
                    unique_group = list(dict.fromkeys(group))
                    grp_flat_list.extend(unique_group)
                    grp_offs_list.append(len(grp_flat_list))
                grp_flat = np.asarray(grp_flat_list, dtype=np.int32)
                grp_offs = np.asarray(grp_offs_list, dtype=np.int32)
                if len(_grp_cache) > 128:
                    _grp_cache.clear()
                _grp_cache[_grp_ck] = (grp_flat_list, grp_flat, grp_offs)
        if grp_offs.size <= 1:
            return {}, (np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None)
        _cell_lr = getattr(cell, "_occ_merge_l_rec_cache", None)
        if _cell_lr is not None:
            l_mat, rec_abc = _cell_lr
        else:
            l_mat = np.ascontiguousarray(cell.orthogonalization_matrix, dtype=np.float64)
            rec_abc = np.ascontiguousarray(cell.reciprocal_lengths, dtype=np.float64)
            try:
                object.__setattr__(cell, "_occ_merge_l_rec_cache", (l_mat, rec_abc))
            except Exception:
                pass
        occ_arr, grad_arr = dom.compute_occ_merge_native(
            l_mat,
            rec_abc,
            r_all,
            t_all,
            int(id_g_idx),
            coords,
            radii,
            grp_flat,
            grp_offs,
            bool(need_grads),
        )
        occ_dict: dict[int, float] = {}
        for idx in grp_flat_list:
            v = float(occ_arr[idx])
            if v >= 0.0:
                occ_dict[idx] = v
        return occ_dict, (np.asarray(grad_arr, dtype=np.float64) if need_grads else None)

    L = cell.orthogonalization_matrix  # (3, 3), columns are a, b, c in Cartesian A
    rec_a, rec_b, rec_c = cell.reciprocal_lengths
    r_all, t_all, id_g_idx = sg_arrays if sg_arrays is not None else _pack_sg_arrays(sg)

    # Precompute all |G| fractional positions wrapped into [0, 1) for every site
    all_imgs = np.einsum("gij,sj->sgi", r_all, coords) + t_all[None, :, :]
    all_imgs_wrapped = np.mod(all_imgs, 1.0)

    # Accumulate overlap sums per site across each occ_merge rule group
    overlap_sums: dict[int, float] = {}
    grad_out = np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None
    for group in group_site_indices:
        if not group:
            continue
        unique_group = list(dict.fromkeys(int(idx) for idx in group))
        r_max_grp = max(float(radii[idx]) for idx in unique_group)
        if r_max_grp <= 0.0:
            for idx in unique_group:
                overlap_sums.setdefault(idx, 0.0)
                if grad_out is not None:
                    grad_out[idx, :, :] = 0.0
            continue

        max_pair_d = 2.0 * r_max_grp
        # Conservative lattice translation bounds along a*, b*, c*
        kx = int(math.ceil(max_pair_d * rec_a + 0.5))
        ky = int(math.ceil(max_pair_d * rec_b + 0.5))
        kz = int(math.ceil(max_pair_d * rec_c + 0.5))
        shifts = np.array(
            [
                (nx, ny, nz)
                for nx in range(-kx, kx + 1)
                for ny in range(-ky, ky + 1)
                for nz in range(-kz, kz + 1)
            ],
            dtype=np.float64,
        )  # (N_shift, 3)

        # Reference image g = 0 for each site i in group
        for i in unique_group:
            ri = float(radii[i])
            if ri <= 0.0:
                overlap_sums[i] = 0.0
                if grad_out is not None:
                    grad_out[i, :, :] = 0.0
                continue
            xi_ref = np.mod(coords[i], 1.0)
            overlap_total = 0.0
            row_grad = np.zeros((n_sites, 3), dtype=np.float64) if need_grads else None

            for j in unique_group:
                rj = float(radii[j])
                if rj <= 0.0:
                    continue
                r_sum = ri + rj
                r_diff = abs(ri - rj)
                imgs_j = all_imgs_wrapped[j]  # (|G|, 3)
                base_diff = imgs_j - xi_ref[None, :]  # (|G|, 3)
                # Minimum-image offset brings diff into [-0.5, 0.5]^3 before shift enumeration
                base_diff = base_diff - np.round(base_diff)

                # Vectorized over (|G|, N_shift, 3)
                frac_vecs = base_diff[:, None, :] + shifts[None, :, :]  # (|G|, S, 3)
                cart_vecs = np.einsum("ij,gsj->gsi", L, frac_vecs)
                dists = np.linalg.norm(cart_vecs, axis=2)  # (|G|, S)

                # Exclude strict self-image (j == i, g == identity, shift == (0,0,0))
                if j == i and id_g_idx >= 0:
                    zero_shift_mask = np.all(shifts == 0.0, axis=1)
                    dists[id_g_idx, zero_shift_mask] = r_sum + 1.0

                hit_g, hit_s = np.where(dists < r_sum)
                for g_idx, s_idx in zip(hit_g, hit_s):
                    dist_v = float(dists[g_idx, s_idx])
                    frac_v = sphere_intersection_fraction(dist_v, ri, rj)
                    overlap_total += frac_v
                    if row_grad is not None and frac_v > 0.0 and r_diff < dist_v < r_sum and dist_v > 1e-14:
                        d2 = dist_v * dist_v
                        df_dd = (
                            -3.0
                            * (r_sum * r_sum - d2)
                            * (d2 - r_diff * r_diff)
                            / (16.0 * (ri ** 3) * d2)
                        )
                        cv = cart_vecs[g_idx, s_idx]
                        g_fv = (df_dd / dist_v) * (L.T @ cv)
                        row_grad[j] += r_all[g_idx].T @ g_fv
                        row_grad[i] -= g_fv

            overlap_sums[i] = overlap_sums.get(i, 0.0) + overlap_total
            if grad_out is not None and row_grad is not None:
                occ_i = 1.0 / (1.0 + overlap_sums[i])
                grad_out[i, :, :] = -(occ_i * occ_i) * row_grad

    return {
        idx: 1.0 / (1.0 + overlap_sums[idx])
        for idx in overlap_sums
    }, grad_out


def compute_occ_merge_occupancies(
    cell: UnitCell,
    site_coords: np.ndarray | Sequence[Sequence[float]],
    site_radii: np.ndarray | Sequence[float],
    sg: SpaceGroup,
    group_site_indices: Sequence[Sequence[int]],
) -> dict[int, float]:
    """Compute exact 3D periodic sphere-overlap occupancies `occ_xyz` per site index.

    Every site in a rule expands over all `|G|` operations of `sg.ops` (without
    Wyckoff special-position deduplication) and periodic lattice shifts.
    """
    occ_dict, _ = _compute_occ_merge_impl(
        cell,
        site_coords,
        site_radii,
        sg,
        group_site_indices,
        need_grads=False,
    )
    return occ_dict


def compute_occ_merge_occupancies_and_jac(
    cell: UnitCell,
    site_coords: np.ndarray | Sequence[Sequence[float]],
    site_radii: np.ndarray | Sequence[float],
    sg: SpaceGroup,
    group_site_indices: Sequence[Sequence[int]],
) -> tuple[dict[int, float], np.ndarray]:
    """Compute exact `occ_xyz` and analytical `d(occ_xyz)/d(site_coords)` of shape `(N, N, 3)`."""
    occ_dict, grad_out = _compute_occ_merge_impl(
        cell,
        site_coords,
        site_radii,
        sg,
        group_site_indices,
        need_grads=True,
    )
    n_sites = int(np.asarray(site_coords).shape[0]) if np.asarray(site_coords).ndim == 2 else 0
    return occ_dict, (grad_out if grad_out is not None else np.zeros((n_sites, n_sites, 3), dtype=np.float64))


def _extract_occ_merge_pairs(
    str_node: StrNode,
    doc: InpDocument | None = None,
) -> list[tuple[str, ParamDef | ExprNode | float | None]]:
    """Extract ordered `(site_pattern, radius_spec)` pairs from a StrNode."""
    # 1. Structured specs if parser populated them
    specs = str_node.attrs.get("occ_merge_specs")
    if isinstance(specs, list) and specs:
        out: list[tuple[str, ParamDef | ExprNode | float | None]] = []
        for item in specs:
            if isinstance(item, Mapping) and "pattern" in item:
                out.append((str(item["pattern"]), item.get("radius")))
        if out:
            return out

    patterns_raw = str_node.attrs.get("occ_merge")
    if not patterns_raw:
        return []
    patterns = [str(p) for p in patterns_raw] if isinstance(patterns_raw, (list, tuple)) else [str(patterns_raw)]

    # 2. Pair with ordered `occ_merge_radius` ParamDefs owned by `str_node`
    radius_params: list[ParamDef] = []
    if doc is not None:
        radius_params = [
            p
            for p in doc.params.all_params
            if p.owner_node is str_node and p.keyword == "occ_merge_radius"
        ]
        radius_params.sort(key=lambda p: (p.source_line or 0, p.id))

    if len(radius_params) == len(patterns):
        return list(zip(patterns, radius_params))

    # 3. Fallback when fewer/different radius params exist
    fallback_r = str_node.attrs.get("occ_merge_radius")
    pairs: list[tuple[str, ParamDef | ExprNode | float | None]] = []
    for idx, pat in enumerate(patterns):
        r_spec = radius_params[idx] if idx < len(radius_params) else fallback_r
        pairs.append((pat, r_spec))
    return pairs


@dataclass
class OccMergeCoordinator:
    """Manages `occ_merge` validation, occupancy evaluation, and SF expansion for one `StrNode`."""

    str_node: StrNode
    sg: SpaceGroup
    site_nodes: tuple[SiteNode, ...]
    rules: tuple[OccMergeRule, ...]
    merged_site_indices: frozenset[int]
    num_posns: int

    @classmethod
    def from_str_node(
        cls,
        str_node: StrNode,
        sg: SpaceGroup,
        site_nodes: Sequence[SiteNode] | None = None,
        *,
        doc: InpDocument | None = None,
    ) -> OccMergeCoordinator | None:
        """Build `OccMergeCoordinator` for `str_node`, returning `None` if no `occ_merge` present."""
        pairs = _extract_occ_merge_pairs(str_node, doc=doc)
        if not pairs:
            return None

        sites = tuple(
            site_nodes
            if site_nodes is not None
            else (ch for ch in str_node.children if isinstance(ch, SiteNode))
        )

        rules: list[OccMergeRule] = []
        merged_indices: set[int] = set()
        for pat, r_spec in pairs:
            matched: list[int] = []
            for s_idx, snode in enumerate(sites):
                if match_site_pattern(snode.site_name, pat):
                    # Validate that occ on merged sites is NOT refined (`@`)
                    for _sp, occ_p in snode.occupancies:
                        if isinstance(occ_p, ParamDef) and occ_p.is_refined:
                            raise SolverConfigError(
                                f"Site {snode.site_name!r} participates in occ_merge ({pat!r}) "
                                "and cannot have a refined 'occ' parameter."
                            )
                    matched.append(s_idx)
                    merged_indices.add(s_idx)
            default_r = 0.5
            if isinstance(r_spec, (int, float)) and not isinstance(r_spec, bool):
                default_r = float(r_spec)
            elif isinstance(r_spec, ParamDef) and r_spec.expr is None:
                default_r = float(r_spec.initial_value)
            rules.append(
                OccMergeRule(
                    site_pattern=pat,
                    radius_spec=r_spec,
                    default_radius=default_r,
                    matched_site_indices=tuple(matched),
                )
            )

        return cls(
            str_node=str_node,
            sg=sg,
            site_nodes=sites,
            rules=tuple(rules),
            merged_site_indices=frozenset(merged_indices),
            num_posns=len(sg.ops),
        )

    def _get_sg_arrays(self) -> tuple[np.ndarray, np.ndarray, int]:
        cached = getattr(self, "_sg_arrays_cache", None)
        if cached is None:
            cached = _pack_sg_arrays(self.sg)
            self._sg_arrays_cache = cached
        return cached

    def _rules_disjoint(self) -> bool:
        cached = getattr(self, "_rules_disjoint_cache", None)
        if cached is None:
            seen: set[int] = set()
            disjoint = True
            for rule in self.rules:
                for idx in rule.matched_site_indices:
                    if idx in seen:
                        disjoint = False
                        break
                    seen.add(idx)
                if not disjoint:
                    break
            cached = disjoint
            self._rules_disjoint_cache = cached
        return cached

    def compute_occupancies(
        self,
        cell: UnitCell,
        site_coords: Sequence[Sequence[float]] | np.ndarray,
        eval_ctx: EvalContext | None = None,
    ) -> dict[int, float]:
        """Compute true `occ_xyz` for every merged site index at `site_coords`."""
        occ_out, _ = self._compute_occupancies_core(
            cell, site_coords, eval_ctx=eval_ctx, need_grads=False
        )
        return occ_out

    def compute_occupancies_subset(
        self,
        cell: UnitCell,
        site_coords: np.ndarray,
        target_sites: Sequence[int],
        eval_ctx: EvalContext | None = None,
    ) -> dict[int, float]:
        """Fast path evaluating only disjoint rules touching `target_sites`."""
        if not self._rules_disjoint():
            return self.compute_occupancies(cell, site_coords, eval_ctx=eval_ctx)
        coords = np.ascontiguousarray(site_coords, dtype=np.float64)
        n_sites = int(coords.shape[0]) if coords.ndim == 2 else 0
        if n_sites == 0 or not self.merged_site_indices:
            return {}
        plan = getattr(self, "_disjoint_fast_plan", None)
        if plan is None or plan[0] != n_sites:
            return self.compute_occupancies(cell, coords, eval_ctx=eval_ctx)
        _, groups, prepack_all, r_slots, all_fast_r, site_to_gidx, per_grp_prepack = plan
        if not all_fast_r:
            return self.compute_occupancies(cell, coords, eval_ctx=eval_ctx)
        gidxs: list[int] = []
        for s_k in target_sites:
            gi_s = site_to_gidx.get(int(s_k))
            if gi_s is not None and gi_s not in gidxs:
                gidxs.append(gi_s)
        if not gidxs:
            return {}
        const_ra = getattr(self, "_disjoint_const_radii_arr", None)
        if const_ra is not None and const_ra[0] == n_sites:
            radii_arr = const_ra[1]
        elif all(sl[0] == 0 for sl in r_slots):
            radii_arr = np.zeros(n_sites, dtype=np.float64)
            for sl in r_slots:
                rv_f = float(sl[1])
                if not math.isfinite(rv_f) or rv_f < 0.0:
                    raise SolverConfigError(f"occ_merge_radius must be finite and >= 0, got {rv_f}")
                for idx in sl[-1]:
                    radii_arr[idx] = rv_f
            self._disjoint_const_radii_arr = (n_sites, radii_arr)
        else:
            id_vals = getattr(eval_ctx, "_solver_id_values", None) if eval_ctx is not None else None
            sig_r = tuple(
                (sl[1] if sl[0] == 0 else (id_vals.get(sl[1], sl[2]) if isinstance(id_vals, Mapping) else sl[2]))
                for sl in r_slots
            )
            cached_ra = getattr(self, "_cached_disjoint_radii_sig", None)
            if cached_ra is not None and cached_ra[0] == n_sites and cached_ra[1] == sig_r:
                radii_arr = cached_ra[2]
            else:
                radii_arr = np.zeros(n_sites, dtype=np.float64)
                for sl, rv in zip(r_slots, sig_r):
                    rv_f = float(rv)
                    for idx in sl[-1]:
                        radii_arr[idx] = rv_f
                self._cached_disjoint_radii_sig = (n_sites, sig_r, radii_arr)
        sg_arrays = self._get_sg_arrays()
        if len(gidxs) == 1:
            gi_0 = gidxs[0]
            prepack_sub = per_grp_prepack[gi_0]
            sub_groups = (groups[gi_0],)
        else:
            flat_sub: list[int] = []
            offs_sub: list[int] = [0]
            sub_groups_l: list[tuple[int, ...]] = []
            for gi_s in gidxs:
                ug = groups[gi_s]
                sub_groups_l.append(ug)
                flat_sub.extend(ug)
                offs_sub.append(len(flat_sub))
            sub_groups = tuple(sub_groups_l)
            prepack_sub = (tuple(flat_sub), np.asarray(flat_sub, dtype=np.int32), np.asarray(offs_sub, dtype=np.int32))
        occ_sub, _ = _compute_occ_merge_impl(
            cell,
            coords,
            radii_arr,
            self.sg,
            sub_groups,
            need_grads=False,
            sg_arrays=sg_arrays,
            prepacked_groups=prepack_sub,
        )
        return occ_sub

    def compute_occupancies_and_jac(
        self,
        cell: UnitCell,
        site_coords: Sequence[Sequence[float]] | np.ndarray,
        eval_ctx: EvalContext | None = None,
    ) -> tuple[dict[int, float], np.ndarray]:
        """Compute `occ_xyz` and analytical `d(occ_xyz)/d(site_coords)` of shape `(N, N, 3)`."""
        occ_out, grad_out = self._compute_occupancies_core(
            cell, site_coords, eval_ctx=eval_ctx, need_grads=True
        )
        n_sites = int(np.asarray(site_coords).shape[0]) if np.asarray(site_coords).ndim == 2 else 0
        return occ_out, (grad_out if grad_out is not None else np.zeros((n_sites, n_sites, 3), dtype=np.float64))

    def _compute_occupancies_core(
        self,
        cell: UnitCell,
        site_coords: Sequence[Sequence[float]] | np.ndarray,
        *,
        eval_ctx: EvalContext | None = None,
        need_grads: bool = False,
    ) -> tuple[dict[int, float], np.ndarray | None]:
        coords = np.ascontiguousarray(site_coords, dtype=np.float64)
        n_sites = int(coords.shape[0]) if coords.ndim == 2 else 0
        if n_sites == 0 or not self.merged_site_indices:
            return {}, (np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None)

        sg_arrays = self._get_sg_arrays()
        if self._rules_disjoint():
            plan = getattr(self, "_disjoint_fast_plan", None)
            if plan is None or plan[0] != n_sites:
                groups_l: list[tuple[int, ...]] = []
                grp_flat_list: list[int] = []
                grp_offs_list: list[int] = [0]
                r_slots: list[tuple[Any, ...]] = []
                site_to_gidx: dict[int, int] = {}
                per_grp_prepack: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]] = []
                all_fast_r = True
                for rule in self.rules:
                    if not rule.matched_site_indices:
                        continue
                    ug = tuple(dict.fromkeys(int(idx) for idx in rule.matched_site_indices))
                    gi_cur = len(groups_l)
                    groups_l.append(ug)
                    for idx in ug:
                        site_to_gidx[idx] = gi_cur
                    grp_flat_list.extend(ug)
                    grp_offs_list.append(len(grp_flat_list))
                    per_grp_prepack.append((ug, np.asarray(ug, dtype=np.int32), np.asarray([0, len(ug)], dtype=np.int32)))
                    sp_r = rule.radius_spec
                    if sp_r is None:
                        r_slots.append((0, float(rule.default_radius), ug))
                    elif isinstance(sp_r, (int, float)) and not isinstance(sp_r, bool):
                        r_slots.append((0, float(sp_r), ug))
                    elif isinstance(sp_r, ParamDef) and sp_r.expr is None and (sp_r.is_anonymous or sp_r.is_auto):
                        r_slots.append((1, int(sp_r.id), float(sp_r.initial_value), ug))
                    else:
                        all_fast_r = False
                        r_slots.append((2, rule, ug))
                prepack_all = (tuple(grp_flat_list), np.asarray(grp_flat_list, dtype=np.int32), np.asarray(grp_offs_list, dtype=np.int32))
                plan = (n_sites, tuple(groups_l), prepack_all, tuple(r_slots), all_fast_r, site_to_gidx, tuple(per_grp_prepack))
                self._disjoint_fast_plan = plan
            _, groups, prepack_all, r_slots, all_fast_r, _, _ = plan
            if not groups:
                return {}, (np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None)
            if all_fast_r:
                const_ra = getattr(self, "_disjoint_const_radii_arr", None)
                if const_ra is not None and const_ra[0] == n_sites:
                    radii_arr = const_ra[1]
                elif all(sl[0] == 0 for sl in r_slots):
                    radii_arr = np.zeros(n_sites, dtype=np.float64)
                    for sl in r_slots:
                        rv_f = float(sl[1])
                        if not math.isfinite(rv_f) or rv_f < 0.0:
                            raise SolverConfigError(f"occ_merge_radius must be finite and >= 0, got {rv_f}")
                        for idx in sl[-1]:
                            radii_arr[idx] = rv_f
                    self._disjoint_const_radii_arr = (n_sites, radii_arr)
                else:
                    id_vals = getattr(eval_ctx, "_solver_id_values", None) if eval_ctx is not None else None
                    sig_r = tuple(
                        (sl[1] if sl[0] == 0 else (id_vals.get(sl[1], sl[2]) if isinstance(id_vals, Mapping) else sl[2]))
                        for sl in r_slots
                    )
                    cached_ra = getattr(self, "_cached_disjoint_radii_sig", None)
                    if cached_ra is not None and cached_ra[0] == n_sites and cached_ra[1] == sig_r:
                        radii_arr = cached_ra[2]
                    else:
                        radii_arr = np.zeros(n_sites, dtype=np.float64)
                        for sl, rv in zip(r_slots, sig_r):
                            rv_f = float(rv)
                            if not math.isfinite(rv_f) or rv_f < 0.0:
                                raise SolverConfigError(f"occ_merge_radius must be finite and >= 0, got {rv_f}")
                            for idx in sl[-1]:
                                radii_arr[idx] = rv_f
                        self._cached_disjoint_radii_sig = (n_sites, sig_r, radii_arr)
            else:
                radii_arr = np.zeros(n_sites, dtype=np.float64)
                for sl in r_slots:
                    if sl[0] == 0:
                        rv_f = sl[1]
                    elif sl[0] == 1:
                        id_vals = getattr(eval_ctx, "_solver_id_values", None) if eval_ctx is not None else None
                        rv_f = float(id_vals.get(sl[1], sl[2])) if isinstance(id_vals, Mapping) else sl[2]
                    else:
                        rv_f = sl[1].eval_radius(eval_ctx)
                    for idx in sl[-1]:
                        radii_arr[idx] = rv_f
            return _compute_occ_merge_impl(
                cell,
                coords,
                radii_arr,
                self.sg,
                groups,
                need_grads=need_grads,
                sg_arrays=sg_arrays,
                prepacked_groups=prepack_all,
            )

        # Overlapping rules: evaluate in order (last rule wins)
        occ_out: dict[int, float] = {}
        grad_out = np.zeros((n_sites, n_sites, 3), dtype=np.float64) if need_grads else None
        for rule in self.rules:
            if not rule.matched_site_indices:
                continue
            r_val = rule.eval_radius(eval_ctx)
            radii_arr = np.full(n_sites, r_val, dtype=np.float64)
            grp_occ, grp_grad = _compute_occ_merge_impl(
                cell,
                coords,
                radii_arr,
                self.sg,
                [rule.matched_site_indices],
                need_grads=need_grads,
                sg_arrays=sg_arrays,
            )
            occ_out.update(grp_occ)
            if grad_out is not None and grp_grad is not None:
                for idx in grp_occ:
                    grad_out[idx, :, :] = grp_grad[idx, :, :]
        return occ_out, grad_out

    def expand_site_models_for_sf(
        self,
        site_models: Sequence[SiteModel],
        site_node_indices: Sequence[int],
        occ_by_site: Mapping[int, float],
        *,
        site_tol: float = 1e-12,
    ) -> tuple[list[SiteModel], list[SiteModel]]:
        """Split `site_models` into `(non_merged_models, merged_sf_models)`.

        `merged_sf_models` have occupancies scaled by `|G| / m_wyckoff` so that
        `compute_structure_factors(..., site_tol=1e-12)` produces the exact
        `|G|`-operator scattering sum without Wyckoff special-position loss.
        """
        non_merged: list[SiteModel] = []
        merged_sf: list[SiteModel] = []
        n_ops = len(self.sg.ops)
        _exp_ck = (
            id(self.sg),
            float(site_tol),
            tuple(site_node_indices),
            tuple(occ_by_site.items()),
            tuple((sm.xyz, sm.occupancies, sm.beq, sm.u6, sm.label) for sm in site_models),
        )
        _exp_cache = getattr(self, "_expand_sf_cache", None)
        if _exp_cache is not None:
            _exp_hit = _exp_cache.get(_exp_ck)
            if _exp_hit is not None:
                return list(_exp_hit[0]), list(_exp_hit[1])
        _wyck_batch: np.ndarray | None = None
        if len(site_models) >= 2:
            _dom_wm = _get_native_domain()
            if _dom_wm is not None and hasattr(_dom_wm, "site_multiplicities_batch_native"):
                _sg_arrs_wm = getattr(self, "_cached_sg_arrays", None)
                if _sg_arrs_wm is None:
                    _sg_arrs_wm = _pack_sg_arrays(self.sg)
                    try:
                        self._cached_sg_arrays = _sg_arrs_wm  # type: ignore[attr-defined]
                    except Exception:
                        pass
                _coords_wm = np.array([sm.xyz for sm in site_models], dtype=np.float64)
                _wyck_batch = _dom_wm.site_multiplicities_batch_native(
                    _sg_arrs_wm[0], _sg_arrs_wm[1], int(_sg_arrs_wm[2]), _coords_wm, float(site_tol)
                )
                if float(site_tol) == 1e-12:
                    self._last_wyck_batch_map = (tuple(sm.xyz for sm in site_models), _wyck_batch)  # type: ignore[attr-defined]

        _wm_cache = getattr(self, "_wyck_m_cache", None)
        if _wm_cache is None:
            _wm_cache = {}
            try:
                self._wyck_m_cache = _wm_cache  # type: ignore[attr-defined]
            except Exception:
                _wm_cache = None
        elif len(_wm_cache) > 4096:
            _wm_cache.clear()
        seen_merged_sites: set[int] = set()

        for _sm_pos_om, (sm, s_idx) in enumerate(zip(site_models, site_node_indices)):
            if s_idx not in occ_by_site:
                non_merged.append(sm)
                continue
            is_first_for_site = s_idx not in seen_merged_sites
            seen_merged_sites.add(s_idx)
            occ_xyz = float(occ_by_site[s_idx])
            xyz_s = sm.xyz
            wyck_m = -1
            if _wyck_batch is not None:
                wyck_m = int(_wyck_batch[_sm_pos_om])
            if wyck_m <= 0:
                if _wm_cache is not None:
                    _wm_k = (float(xyz_s[0]), float(xyz_s[1]), float(xyz_s[2]), float(site_tol))
                    wyck_m = _wm_cache.get(_wm_k, -1)
                    if wyck_m <= 0:
                        wyck_m = max(1, site_multiplicity(self.sg, xyz_s, tol=site_tol))
                        _wm_cache[_wm_k] = wyck_m
                else:
                    wyck_m = max(1, site_multiplicity(self.sg, xyz_s, tol=site_tol))
            if wyck_m == n_ops and (not is_first_for_site or (len(sm.occupancies) == 1 and float(sm.occupancies[0][1]) == occ_xyz)):
                merged_sf.append(sm)
                continue
            mult_ratio = float(n_ops) / float(wyck_m)
            new_occs = tuple(
                (
                    sp,
                    (occ_xyz * mult_ratio)
                    if (is_first_for_site and sp_idx == 0)
                    else (float(orig_occ) * mult_ratio),
                )
                for sp_idx, (sp, orig_occ) in enumerate(sm.occupancies)
            )
            merged_sf.append(
                SiteModel._from_validated(
                    xyz=(float(xyz_s[0]), float(xyz_s[1]), float(xyz_s[2])),
                    occupancies=new_occs,
                    beq=float(sm.beq),
                    u6=sm.u6,
                    label=str(sm.label),
                )
            )
        if _exp_cache is None:
            _exp_cache = {}
            self._expand_sf_cache = _exp_cache  # type: ignore[attr-defined]
        elif len(_exp_cache) > 16:
            _exp_cache.clear()
        _exp_cache[_exp_ck] = (tuple(non_merged), tuple(merged_sf))
        return non_merged, merged_sf


__all__ = [
    "OccMergeCoordinator",
    "OccMergeRule",
    "compute_occ_merge_occupancies",
    "compute_occ_merge_occupancies_and_jac",
    "sphere_intersection_fraction",
]
