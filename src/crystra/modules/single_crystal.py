"""Single-crystal X-ray/neutron refinement engine (xdd_scr, Flack, QUOT, merging) (#20)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell, _canonical_hkl_key, _filter_systematic_absences
from crystra.crystal.io_formats import SingleCrystalData, read_scr
from crystra.crystal.scattering import AtomAnomOverride, ScatteringFactorProvider
from crystra.crystal.structure_factor import (
    SiteModel,
    StructureFactorResult,
    assemble_sf_result,
    compute_site_sf_components,
    compute_structure_factors,
    compute_structure_factors_with_grad,
    u6_to_mat,
)
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import _get_sg_rt_entry, constrain_adp, constrain_adp_pd, constrain_site, project_site_xyz
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp._vm_bridge import VmCacheDict, compile_expr_to_vm, get_native_vm, register_vm_cache_dict
from crystra.inp.ast_nodes import AstNode, InpDocument, LamNode, ParamDef, SiteNode, StrNode, XddScrNode
from crystra.inp.expr import (
    AssignNode,
    BinaryOpNode,
    BlockExprNode,
    CallNode,
    ConstantNode,
    DefStmt,
    EvalContext,
    IfBlockStmt,
    LiteralNode,
    LocalFnStmt,
    ReturnStmt,
    ScopedExprNode,
    UnaryOpNode,
    UserFunction,
    VarNode,
    eval_expr_vectorized,
)
from crystra.physics.corrections import extract_corrections_from_ast
from crystra.physics.emission import EmissionProfile
from crystra.physics.simulator import (
    _build_unit_cell_from_phase,
    _extract_atom_overrides,
    _extract_site_models,
    _find_flag_in_chain,
)
from crystra.solver.lsq_lm import run_lm
from crystra.solver.occ_merge import OccMergeCoordinator
from crystra.solver.pawley_lebail import safe_build_param_specs
from crystra.solver.problem import (
    ActiveParamSpec,
    OptimizationProblem,
    SolverConfig,
    SolverError,
    build_scoped_eval_context,
)
from crystra.solver.restraints import PhaseStructureRef, RestraintSystem
from crystra.solver.rietveld import (
    _ADP_KEYS,
    _build_site_atoms_list,
    _collect_site_adp_params,
    _combine_sf_results,
    _node_has_adps_keep_pd,
)
from crystra.solver.rigid_body import PhaseRigidCoordinator
from crystra.solver.runner import (
    PatternResult,
    RefinementResult,
    SessionContext,
    StructureResult,
    register_mode,
)


_RIGID_PARAM_KWS: frozenset[str] = frozenset({
    "x", "y", "z", "rotate", "translate",
    "tx", "ty", "tz", "ta", "tb", "tc",
    "qx", "qy", "qz", "qa", "qb", "qc",
    "ux", "uy", "uz", "ua", "ub", "uc",
    "z_matrix", "rand_xyz",
})


def _param_touches_rigid(
    rigid_coord: PhaseRigidCoordinator | None,
    sp: ActiveParamSpec,
    doc: InpDocument | None,
) -> bool:
    if rigid_coord is None:
        return False
    r_ids, r_names = rigid_coord.referenced_param_ids_and_names(doc=doc)
    if sp.param_def is not None:
        if sp.param_def.id in r_ids:
            return True
        if sp.param_def.name and not sp.param_def.is_local and sp.param_def.name in r_names:
            return True
    if sp.name and (sp.param_def is None or not sp.param_def.is_local) and sp.name in r_names:
        return True
    return False


def _build_phase_structure_ref(
    str_node: StrNode,
    phase_idx: int,
    *,
    sg: SpaceGroup,
    base_cell: UnitCell,
    rigid_coord: PhaseRigidCoordinator | None,
) -> PhaseStructureRef:
    """Build a PhaseStructureRef adapter for RestraintSystem from AST nodes."""
    site_nodes = {ch.site_name: ch for ch in str_node.children if isinstance(ch, SiteNode)}
    cell_defs: dict[str, ParamDef] = {}
    for k in ("a", "b", "c", "al", "be", "ga"):
        cp = str_node.node_params.get(k)
        if isinstance(cp, ParamDef):
            if cp.expr is not None and not isinstance(cp.expr, ScopedExprNode):
                cell_defs[k] = replace(cp, expr=ScopedExprNode(cp.expr, str_node))
            else:
                cell_defs[k] = cp

    def _provide(ctx: EvalContext) -> dict[str, np.ndarray]:
        out_m: dict[str, np.ndarray] = {}
        id_vals = getattr(ctx, "_solver_id_values", None)
        for sname, snode in site_nodes.items():
            arr = np.zeros(3, dtype=np.float64)
            for ax_i, ax in enumerate(("x", "y", "z")):
                pd = snode.node_params.get(ax)
                if isinstance(pd, ParamDef):
                    if pd.expr is not None:
                        arr[ax_i] = float(pd.expr.eval_float(ctx))
                    elif isinstance(id_vals, Mapping) and pd.id in id_vals:
                        arr[ax_i] = float(id_vals[pd.id])
                    else:
                        arr[ax_i] = float(pd.initial_value)
            out_m[sname] = arr
        if rigid_coord is not None:
            live_c = base_cell
            if cell_defs:
                c_vals: dict[str, float] = {}
                for ck, cpd in cell_defs.items():
                    if cpd.expr is not None:
                        try:
                            c_vals[ck] = float(cpd.expr.eval_float(ctx))
                        except Exception:
                            c_vals[ck] = float(cpd.initial_value)
                    elif isinstance(id_vals, Mapping) and cpd.id in id_vals:
                        c_vals[ck] = float(id_vals[cpd.id])
                    else:
                        c_vals[ck] = float(cpd.initial_value)
                try:
                    live_c = UnitCell.from_space_group(sg, c_vals, use_system_angles=True)
                except Exception:
                    live_c = base_cell
            rpos = rigid_coord.resolve_site_positions(ctx, cell=live_c)
            for k, v in rpos.items():
                out_m[k] = np.asarray(v, dtype=np.float64)
        return out_m

    return PhaseStructureRef(
        phase_idx=phase_idx,
        str_node=str_node,
        space_group=sg,
        base_cell=base_cell,
        site_nodes=site_nodes,
        site_multiplicities={sn: 1 for sn in site_nodes},
        eval_site_fracs=_provide,
        cell_param_defs=cell_defs,
        rigid_coordinator=rigid_coord,
    )


def _sync_doc_params_from_solve_result(
    doc: InpDocument,
    solve_res: Any,
    active_specs: Sequence[ActiveParamSpec],
    unrefined_specs: Sequence[ActiveParamSpec],
) -> None:
    """Sync AST ParamDef values and ESDs from SolveResult."""
    for j, sp in enumerate(active_specs):
        if sp.param_def is not None and j < len(solve_res.theta):
            sp.param_def.initial_value = float(solve_res.theta[j])
            if sp.param_def.id in solve_res.esds:
                sp.param_def.esd = float(solve_res.esds[sp.param_def.id])
    for sp in unrefined_specs:
        if sp.param_def is not None and sp.param_def.id in solve_res.params:
            pr = solve_res.params[sp.param_def.id]
            sp.param_def.initial_value = float(pr.value)
            if pr.esd is not None:
                sp.param_def.esd = float(pr.esd)


def _constrain_site_xyz_cached(
    cache: dict[tuple[int, float, float, float, float], tuple[float, float, float]],
    sg: SpaceGroup,
    xyz: tuple[float, float, float],
    tol: float,
) -> tuple[float, float, float]:
    n_ops = len(sg.ops)
    if n_ops <= 1:
        return (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    key = (id(sg), float(xyz[0]), float(xyz[1]), float(xyz[2]), float(tol))
    hit = cache.get(key)
    if hit is not None:
        return hit
    proj_tup = project_site_xyz(sg, xyz, tol=tol)
    proj = (float(proj_tup[0]), float(proj_tup[1]), float(proj_tup[2]))
    if len(cache) > 8192:
        cache.clear()
    cache[key] = proj
    return proj


@dataclass(frozen=True)
class SingleCrystalDataset:
    """Processed single-crystal reflection dataset (raw or symmetry/Friedel merged)."""

    h: np.ndarray
    k: np.ndarray
    l: np.ndarray
    y_obs: np.ndarray
    sigma: np.ndarray
    m_obs: np.ndarray
    m_sg: np.ndarray
    d_spacing: np.ndarray
    wavelength: float
    format_name: str
    raw_data: SingleCrystalData
    merge_friedel: bool
    ignore_friedel_differences: bool
    hkl_table: HklTable

    @classmethod
    def from_scr(
        cls,
        raw_data: SingleCrystalData,
        cell: UnitCell,
        sg: SpaceGroup,
        *,
        wavelength: float,
        dont_merge_equivalent_reflections: bool = False,
        dont_merge_friedel_pairs: bool = False,
        ignore_differences_in_friedel_pairs: bool = False,
        i_on_error_ratio_tolerance: float | None = None,
        num_highest_i_values_to_keep: int | None = None,
        start_x: float | None = None,
        finish_x: float | None = None,
        exclude_ranges: Sequence[tuple[float, float]] = (),
    ) -> SingleCrystalDataset:
        """Build a filtered and optionally merged ``SingleCrystalDataset``."""
        lam_f = float(wavelength)
        if not math.isfinite(lam_f) or lam_f <= 0.0:
            raise ValueError(f"Single-crystal wavelength must be finite and positive, got {wavelength!r}.")

        h_raw = np.asarray(raw_data.h, dtype=np.int64)
        k_raw = np.asarray(raw_data.k, dtype=np.int64)
        l_raw = np.asarray(raw_data.l, dtype=np.int64)
        y_raw = np.asarray(raw_data.fo2, dtype=np.float64)
        sig_raw = np.asarray(raw_data.sigma, dtype=np.float64)
        if h_raw.size == 0:
            raise ValueError("Single-crystal dataset contains zero reflections.")
        if np.any(~np.isfinite(y_raw)) or np.any(~np.isfinite(sig_raw)):
            raise ValueError("Single-crystal dataset contains non-finite Fo^2 or sigma values.")

        no_merge_eq = bool(dont_merge_equivalent_reflections)
        no_merge_fr = bool(dont_merge_friedel_pairs)

        # Step 1: Filter systematic absences under the space group
        H_raw = np.column_stack([h_raw, k_raw, l_raw])
        H_allowed = _filter_systematic_absences(H_raw, sg)
        allowed_set = {(int(r[0]), int(r[1]), int(r[2])) for r in H_allowed}

        # Step 2 (Stage 1): Deduplicate identical (h, k, l) rows via arithmetic mean
        tol_ratio = (
            float(i_on_error_ratio_tolerance)
            if (i_on_error_ratio_tolerance is not None and float(i_on_error_ratio_tolerance) > 0.0)
            else 0.0
        )
        s1_raw: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
        for idx in range(h_raw.size):
            hkl = (int(h_raw[idx]), int(k_raw[idx]), int(l_raw[idx]))
            if hkl not in allowed_set:
                continue
            y_i = float(y_raw[idx])
            sig_i = float(sig_raw[idx])
            if tol_ratio > 0.0 and not (sig_i > 0.0 and (y_i / max(sig_i, 1e-30)) >= tol_ratio):
                continue
            s1_raw.setdefault(hkl, []).append((y_i, sig_i))
        if not s1_raw:
            if tol_ratio > 0.0:
                raise ValueError("No single-crystal reflections remain after i_on_error_ratio_tolerance filtering.")
            raise ValueError("No single-crystal reflections remain after systematic-absence filtering.")
        s1_entries: list[tuple[tuple[int, int, int], float, float]] = [
            (
                hkl,
                sum(it[0] for it in items) / len(items),
                sum(it[1] for it in items) / len(items),
            )
            for hkl, items in s1_raw.items()
        ]

        # Build proper point-group and Laue-group rotation operators for SG multiplicity & merging
        rot_proper: dict[tuple[int, ...], np.ndarray] = {}
        rot_laue: dict[tuple[int, ...], np.ndarray] = {}
        for op in sg.ops:
            rt = op.R.T
            kp = tuple(int(v) for v in rt.ravel())
            if kp not in rot_proper:
                rot_proper[kp] = rt
            if kp not in rot_laue:
                rot_laue[kp] = rt
            rt_neg = -rt
            km = tuple(int(v) for v in rt_neg.ravel())
            if km not in rot_laue:
                rot_laue[km] = rt_neg
        mats_proper = np.stack(list(rot_proper.values()), axis=0)
        mats_laue = np.stack(list(rot_laue.values()), axis=0)

        def _sg_mult_and_orbit(hkl_vec: np.ndarray, use_laue: bool) -> tuple[int, np.ndarray]:
            mats = mats_laue if use_laue else mats_proper
            orb = mats @ hkl_vec
            uniq = sorted({(int(r[0]), int(r[1]), int(r[2])) for r in orb}, key=_canonical_hkl_key)
            return len(uniq), np.asarray(uniq, dtype=np.int64)

        def _first_nonzero_positive(hkl_t: tuple[int, int, int]) -> bool:
            for v in hkl_t:
                if v != 0:
                    return v > 0
            return True

        def _merge_key_and_centric(hkl_t: tuple[int, int, int]) -> tuple[int, int, int]:
            hv = np.array(hkl_t, dtype=np.int64)
            if no_merge_fr and not sg.is_centrosymmetric:
                orb_arr = mats_proper @ hv
                orb = {(int(r[0]), int(r[1]), int(r[2])) for r in orb_arr}
                if (-hkl_t[0], -hkl_t[1], -hkl_t[2]) in orb:
                    s_flag = _first_nonzero_positive(hkl_t)
                    orb = {x for x in orb if _first_nonzero_positive(x) == s_flag}
                return min(orb, key=_canonical_hkl_key)
            orb_arr = mats_laue @ hv
            orb = {(int(r[0]), int(r[1]), int(r[2])) for r in orb_arr}
            return min(orb, key=_canonical_hkl_key)

        merge_friedel_eff = not no_merge_fr
        ignore_friedel_eff = bool(ignore_differences_in_friedel_pairs) or (merge_friedel_eff and not no_merge_eq)

        # Step 3 (Stage 2): Symmetry / Friedel grouping
        if no_merge_eq:
            n_s1 = len(s1_entries)
            h_out = np.empty(n_s1, dtype=np.int64)
            k_out = np.empty(n_s1, dtype=np.int64)
            l_out = np.empty(n_s1, dtype=np.int64)
            y_out = np.empty(n_s1, dtype=np.float64)
            sig_out = np.empty(n_s1, dtype=np.float64)
            m_obs_out = np.ones(n_s1, dtype=np.int64)
            m_sg_out = np.empty(n_s1, dtype=np.int64)
            eq_list: list[np.ndarray] = []
            for idx, (hkl_t, y_s1, sig_s1) in enumerate(s1_entries):
                h_out[idx], k_out[idx], l_out[idx] = hkl_t
                y_out[idx] = max(0.0, y_s1)
                sig_out[idx] = sig_s1
                hv = np.array(hkl_t, dtype=np.int64)
                ms, eq_arr = _sg_mult_and_orbit(hv, use_laue=True)
                m_sg_out[idx] = ms
                eq_list.append(eq_arr)
        else:
            groups: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], float, float]]] = {}
            for entry in s1_entries:
                key = _merge_key_and_centric(entry[0])
                groups.setdefault(key, []).append(entry)

            n_grp = len(groups)
            h_out = np.empty(n_grp, dtype=np.int64)
            k_out = np.empty(n_grp, dtype=np.int64)
            l_out = np.empty(n_grp, dtype=np.int64)
            y_out = np.empty(n_grp, dtype=np.float64)
            sig_out = np.empty(n_grp, dtype=np.float64)
            m_obs_out = np.empty(n_grp, dtype=np.int64)
            m_sg_out = np.empty(n_grp, dtype=np.int64)
            eq_list = []

            for g_i, (canon, items) in enumerate(groups.items()):
                h_out[g_i], k_out[g_i], l_out[g_i] = canon
                m_obs_g = len(items)
                m_obs_out[g_i] = m_obs_g
                # Clamp after summing Stage-1 means across the merged group
                y_out[g_i] = max(0.0, sum(it[1] for it in items))
                sig_out[g_i] = sum(it[2] for it in items)
                hv = np.array(canon, dtype=np.int64)
                ms, eq_arr = _sg_mult_and_orbit(hv, use_laue=True)
                m_sg_out[g_i] = m_obs_g if sg.is_centrosymmetric else ms
                eq_list.append(eq_arr)

        # Apply reflection filtering tolerances and 2theta windowing (`start_X`/`finish_X`/`exclude`)
        keep = np.ones(h_out.size, dtype=bool)
        if start_x is not None or finish_x is not None or exclude_ranges:
            d_win = np.asarray(cell.d_spacing(h_out, k_out, l_out), dtype=np.float64)
            sin_w = np.clip(0.5 * lam_f / np.maximum(d_win, 1e-12), -1.0, 1.0)
            th2_w = 2.0 * np.degrees(np.arcsin(sin_w))
            if start_x is not None:
                keep &= th2_w >= float(start_x) - 1e-9
            if finish_x is not None:
                keep &= th2_w <= float(finish_x) + 1e-9
            for ex_lo, ex_hi in exclude_ranges:
                lo_v = min(float(ex_lo), float(ex_hi))
                hi_v = max(float(ex_lo), float(ex_hi))
                keep &= ~((th2_w >= lo_v - 1e-9) & (th2_w <= hi_v + 1e-9))
            if not np.any(keep):
                raise ValueError("No single-crystal reflections remain after start_X/finish_X/exclude filtering.")
        if i_on_error_ratio_tolerance is not None and float(i_on_error_ratio_tolerance) > 0.0:
            tol_ratio = float(i_on_error_ratio_tolerance)
            keep &= (sig_out > 0.0) & ((y_out / np.maximum(sig_out, 1e-30)) >= tol_ratio)
        if not np.any(keep):
            raise ValueError("No single-crystal reflections remain after i_on_error_ratio_tolerance filtering.")

        h_out = h_out[keep]
        k_out = k_out[keep]
        l_out = l_out[keep]
        y_out = y_out[keep]
        sig_out = sig_out[keep]
        m_obs_out = m_obs_out[keep]
        m_sg_out = m_sg_out[keep]
        eq_list = [eq_list[i] for i, flag in enumerate(keep) if flag]

        if num_highest_i_values_to_keep is not None:
            n_keep = int(round(float(num_highest_i_values_to_keep)))
            if 0 < n_keep < h_out.size:
                top_idx = np.argsort(-y_out, kind="mergesort")[:n_keep]
                top_idx = np.sort(top_idx)
                h_out = h_out[top_idx]
                k_out = k_out[top_idx]
                l_out = l_out[top_idx]
                y_out = y_out[top_idx]
                sig_out = sig_out[top_idx]
                m_obs_out = m_obs_out[top_idx]
                m_sg_out = m_sg_out[top_idx]
                eq_list = [eq_list[int(i)] for i in top_idx]

        d_arr = np.asarray(cell.d_spacing(h_out, k_out, l_out), dtype=np.float64)
        centric_arr = np.full(h_out.size, bool(sg.is_centrosymmetric), dtype=bool)
        hkl_tab = HklTable(
            h=h_out,
            k=k_out,
            l=l_out,
            mult=m_sg_out,
            d_spacing=d_arr,
            is_centric=centric_arr,
            phase_angles=(None,) * h_out.size,
            eq_hkls=tuple(eq_list),
            merge_friedel=merge_friedel_eff,
        )

        return cls(
            h=h_out,
            k=k_out,
            l=l_out,
            y_obs=y_out,
            sigma=sig_out,
            m_obs=m_obs_out,
            m_sg=m_sg_out,
            d_spacing=d_arr,
            wavelength=lam_f,
            format_name=raw_data.format_name,
            raw_data=raw_data,
            merge_friedel=merge_friedel_eff,
            ignore_friedel_differences=ignore_friedel_eff,
            hkl_table=hkl_tab,
        )


@dataclass
class SingleCrystalResult:
    """Result container for single-crystal refinement."""

    solve_result: Any
    refinement_result: RefinementResult
    datasets: tuple[SingleCrystalDataset, ...] = ()
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 1.0
    r_bragg: float | None = None
    flack: float | None = None
    flack_esd: float | None = None
    n_reflections_raw: int = 0
    n_reflections_used: int = 0


def _has_cif_refln_header(text: str) -> bool:
    non_empty = [ln.strip().lower() for ln in text.splitlines() if ln.strip()][:50]
    head = "\n".join(non_empty)
    return ("_refln_index_h" in head) or ("loop_" in head and "_refln_" in head)


def _load_single_crystal_data(path: Path, fmt: str | None) -> SingleCrystalData:
    """Load and validate single-crystal reflection data, sniffing CIF-in-.hkl wrappers."""
    if not path.is_file():
        raise FileNotFoundError(f"xdd_scr reflection file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise ValueError(f"xdd_scr reflection file is empty: {path}")

    if _has_cif_refln_header(text):
        data = read_scr(path, fmt="hkl_cif")
    else:
        try:
            data = read_scr(path, fmt=fmt)
        except ValueError:
            if fmt == "shelx_hkl4" and "_refln_index_h" in text[:16384].lower():
                data = read_scr(path, fmt="hkl_cif")
            else:
                raise

    if len(data.h) == 0:
        raise ValueError(f"xdd_scr file contains zero reflections: {path}")
    if np.any(~np.isfinite(data.fo2)) or np.any(~np.isfinite(data.sigma)):
        raise ValueError(f"xdd_scr file contains non-finite Fo^2 or sigma values: {path}")
    return data


def _resolve_xdd_scr_path(raw_path: str, base_dir: Path | None) -> Path:
    p = Path(str(raw_path).strip())
    if not p.is_absolute() and base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            return cand
        return cand
    return p


def _resolve_xdd_scr_wavelength(
    doc: InpDocument,
    scr_node: XddScrNode,
    str_node: StrNode | None,
    state: Mapping[str, Any] | None = None,
) -> float:
    chain: list[AstNode] = []
    if str_node is not None:
        chain.append(str_node)
    chain.append(scr_node)
    if doc.root not in chain:
        chain.append(doc.root)

    for node in chain:
        for ch in node.children:
            if isinstance(ch, LamNode):
                em = EmissionProfile.from_lam_node(ch, doc, state=state)
                lam = float(em.effective_wavelength())
                if not math.isfinite(lam) or lam <= 0.0:
                    raise ValueError(f"xdd_scr lam effective wavelength must be > 0, got {lam!r}.")
                return lam

    for node in chain:
        lp = node.node_params.get("Lam") or node.attrs.get("Lam")
        if isinstance(lp, ParamDef):
            lam = float(lp.initial_value)
            if not math.isfinite(lam) or lam <= 0.0:
                raise ValueError(f"xdd_scr Lam must be > 0, got {lam!r}.")
            return lam
        if isinstance(lp, (int, float)) and not isinstance(lp, bool):
            lam = float(lp)
            if not math.isfinite(lam) or lam <= 0.0:
                raise ValueError(f"xdd_scr Lam must be > 0, got {lam!r}.")
            return lam

    raise ValueError("xdd_scr requires a valid positive wavelength (lam or Lam).")


def _eval_param_in_scope(
    param: ParamDef | Any,
    doc: InpDocument,
    scope_node: AstNode,
    id_values: Mapping[int, float],
    extra_state: Mapping[str, Any],
    *,
    reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Any] | None = None,
    default: float = 0.0,
    constants_cache: dict[int, float] | None = None,
    rng: random.Random | None = None,
) -> float:
    if isinstance(param, ParamDef):
        if param.expr is not None:
            ctx = build_scoped_eval_context(
                doc,
                dict(id_values),
                name_overrides={k: v for k, v in extra_state.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} or None,
                scope_node=param.owner_node or param.scope_node or scope_node,
                reserved=dict(reserved) if reserved else None,
                callbacks=dict(callbacks) if callbacks else None,
                eval_cache={},
                shared_eval_cache=True,
                constants_cache=constants_cache,
                rng=rng,
            )
            return float(param.expr.eval_float(ctx))
        if param.id in id_values:
            return float(id_values[param.id])
        return float(param.initial_value)
    if isinstance(param, (int, float)) and not isinstance(param, bool):
        return float(param)
    return float(default)


def _find_param_in_chain(chain: Sequence[AstNode], key: str) -> ParamDef | Any | None:
    for node in chain:
        if key in node.node_params:
            return node.node_params[key]
        if key in node.attrs:
            val = node.attrs[key]
            if not isinstance(val, bool):
                return val
    return None


@dataclass
class _ScrPhaseRuntime:
    xdd_idx: int
    global_phase_idx: int
    scr_node: XddScrNode
    str_node: StrNode
    sg: SpaceGroup
    radiation: str
    wavelength: float
    dataset: SingleCrystalDataset
    rigid_coord: PhaseRigidCoordinator | None
    occ_merge_coord: OccMergeCoordinator | None
    no_f11: bool
    nine_param: bool
    use_tube_dispersion: bool
    atom_overrides: dict[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None
    site_tol: float
    scale_pks_param: ParamDef | None
    weighting_param: ParamDef | None


class SingleCrystalEngine:
    """Least-squares single-crystal refinement engine for ``xdd_scr`` documents."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        mode: str = "single_crystal",
        on_iteration: Any = None,
        control_token: Any = None,
    ) -> SingleCrystalResult:
        """Execute single-crystal refinement across all ``xdd_scr`` blocks in ``doc``."""
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        scr_nodes = [n for n in doc.xdds if isinstance(n, XddScrNode)]
        if not scr_nodes:
            scr_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, XddScrNode)]
        if not scr_nodes:
            raise SolverError("No xdd_scr blocks found for single-crystal refinement.")

        all_phase_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
        phase_to_global = {id(n): i for i, n in enumerate(all_phase_nodes)}

        init_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        runtimes: list[_ScrPhaseRuntime] = []

        for x_idx, xscr in enumerate(scr_nodes):
            str_nodes = [ch for ch in xscr.children if isinstance(ch, StrNode) and not ch.is_dummy]
            if not str_nodes:
                raise SolverError(f"xdd_scr block {xscr.file_path!r} contains no str phase.")
            snode = str_nodes[0]
            g_idx = phase_to_global.get(id(snode), len(runtimes))
            chain = [snode, xscr, doc.root]

            sg_sym = str(snode.space_group or snode.attrs.get("space_group") or doc.root.attrs.get("space_group") or "P1").strip()
            sg = SpaceGroup.from_symbol(sg_sym, data_reg=self.data_reg)
            lam_val = _resolve_xdd_scr_wavelength(doc, xscr, snode)
            radiation = "neutron" if _find_flag_in_chain(chain, "neutron_data") else "xray"

            fp_raw = str(xscr.file_path or "").strip()
            if not fp_raw:
                raise ValueError("xdd_scr requires a non-empty file path.")
            scr_path = _resolve_xdd_scr_path(fp_raw, base_dir)
            raw_data = _load_single_crystal_data(scr_path, xscr.data_format)

            cell_init = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=lam_val
            )
            if cell_init is None:
                raise ValueError(f"Single-crystal phase {snode.phase_name!r} requires valid unit cell parameters.")

            no_merge_eq = bool(_find_flag_in_chain(chain, "dont_merge_equivalent_reflections"))
            no_merge_fr = bool(_find_flag_in_chain(chain, "dont_merge_Friedel_pairs"))
            ignore_fr = bool(_find_flag_in_chain(chain, "ignore_differences_in_Friedel_pairs"))
            no_f11_flag = bool(_find_flag_in_chain(chain, "no_f11"))
            flack_p_chk = _find_param_in_chain([snode], "Flack")
            if flack_p_chk is not None and getattr(flack_p_chk, "is_refined", False) and not sg.is_centrosymmetric:
                if not no_merge_fr:
                    raise ValueError(
                        "Refining Flack parameter in a non-centrosymmetric phase requires dont_merge_Friedel_pairs."
                    )
                if no_f11_flag:
                    raise ValueError(
                        "Refining Flack parameter requires anomalous dispersion f11 (incompatible with no_f11)."
                    )

            i_err_raw = _find_param_in_chain(chain, "i_on_error_ratio_tolerance")
            i_err_tol = (
                _eval_param_in_scope(i_err_raw, doc, snode, init_id_vals, {}, default=0.0)
                if i_err_raw is not None
                else None
            )
            n_keep_raw = _find_param_in_chain(chain, "num_highest_I_values_to_keep")
            n_keep_val = (
                int(round(_eval_param_in_scope(n_keep_raw, doc, snode, init_id_vals, {}, default=0.0)))
                if n_keep_raw is not None
                else None
            )
            scr_corr = extract_corrections_from_ast(doc, phase_node=snode, xdd_node=xscr, state=None)

            dataset = SingleCrystalDataset.from_scr(
                raw_data,
                cell_init,
                sg,
                wavelength=lam_val,
                dont_merge_equivalent_reflections=no_merge_eq,
                dont_merge_friedel_pairs=no_merge_fr,
                ignore_differences_in_friedel_pairs=ignore_fr,
                i_on_error_ratio_tolerance=i_err_tol,
                num_highest_i_values_to_keep=n_keep_val,
                start_x=scr_corr.start_x,
                finish_x=scr_corr.finish_x,
                exclude_ranges=scr_corr.excludes,
            )

            rc = PhaseRigidCoordinator.from_str_node(snode, cell=cell_init, data_reg=self.data_reg, doc=doc)
            rigid_coord = rc if rc.has_rigid_bodies else None
            occ_coord = OccMergeCoordinator.from_str_node(snode, sg, doc=doc)

            spks_p = _find_param_in_chain(chain, "scale_pks")
            w_p = _find_param_in_chain(chain, "weighting")
            site_tol_raw = _find_param_in_chain(chain, "site_tol")
            site_tol = (
                _eval_param_in_scope(site_tol_raw, doc, snode, init_id_vals, {}, default=1e-4)
                if site_tol_raw is not None
                else 1e-4
            )
            atom_ov = _extract_atom_overrides(snode, doc, state=None)

            runtimes.append(
                _ScrPhaseRuntime(
                    xdd_idx=x_idx,
                    global_phase_idx=g_idx,
                    scr_node=xscr,
                    str_node=snode,
                    sg=sg,
                    radiation=radiation,
                    wavelength=lam_val,
                    dataset=dataset,
                    rigid_coord=rigid_coord,
                    occ_merge_coord=occ_coord,
                    no_f11=bool(_find_flag_in_chain(chain, "no_f11")),
                    nine_param=bool(_find_flag_in_chain(chain, "nine_param")),
                    use_tube_dispersion=bool(_find_flag_in_chain(chain, "use_tube_dispersion_coefficients")),
                    atom_overrides=atom_ov,
                    site_tol=site_tol,
                    scale_pks_param=spks_p if isinstance(spks_p, ParamDef) else None,
                    weighting_param=w_p if isinstance(w_p, ParamDef) else None,
                )
            )

        active_specs, unrefined_specs = safe_build_param_specs(doc, [])
        for rt in runtimes:
            if rt.rigid_coord is not None:
                rt.rigid_coord.apply_start_value_overrides(active_specs, unrefined_specs)

        _unref_id_base: dict[int, float] = {}
        _unref_ex_base: dict[str, float] = {}
        _unref_st_base: dict[str, float] = {}
        _unref_dyn_slots: list[tuple[Any, int | None, str | None, bool, bool]] = []
        for p in unrefined_specs:
            _pd_u = p.param_def
            _has_expr_u = _pd_u is not None and _pd_u.expr is not None
            _pid_u = int(p.param_id) if p.param_id is not None else None
            _nm_u = p.name or None
            _is_st_u = (
                _pd_u is not None
                and not _pd_u.is_anonymous
                and not _pd_u.is_local
                and _pd_u.expr is None
            )
            _has_dyn_expr_u = (
                p.val_on_continue_expr is not None
                or p.update_expr is not None
                or p.rand_xyz_expr is not None
            )
            if _has_dyn_expr_u:
                _unref_dyn_slots.append((p, _pid_u, _nm_u, _has_expr_u, _is_st_u))
            else:
                val_u = float(p.value)
                if not _has_expr_u:
                    if _pid_u is not None:
                        _unref_id_base[_pid_u] = val_u
                    elif _nm_u:
                        _unref_ex_base[_nm_u] = val_u
                if _is_st_u:
                    _unref_st_base[_pd_u.name] = val_u

        _act_slots = [
            (
                j,
                p.param_def,
                int(p.param_def.id) if p.param_def is not None else (int(p.param_id) if p.param_id is not None else None),
                p.name or None,
                p.param_def.name if (p.param_def is not None and not p.param_def.is_anonymous and not p.param_def.is_local) else None,
            )
            for j, p in enumerate(active_specs)
        ]

        # Build OptimizationProblem parameter/id state helper
        def _unpack_theta(theta: np.ndarray) -> tuple[dict[int, float], dict[str, float]]:
            id_vals = dict(_unref_id_base)
            extra_st = dict(_unref_ex_base)
            for p_d, _pid_d, _nm_d, _he_d, _ in _unref_dyn_slots:
                if not _he_d:
                    val_d = float(p_d.value)
                    if _pid_d is not None:
                        id_vals[_pid_d] = val_d
                    elif _nm_d:
                        extra_st[_nm_d] = val_d
            for j, _pd_a, _pid_a, _nm_a, _st_nm_a in _act_slots:
                val = float(theta[j])
                if _pd_a is not None:
                    _pd_a.initial_value = val
                    id_vals[_pid_a] = val  # type: ignore[index]
                elif _pid_a is not None:
                    id_vals[_pid_a] = val
                elif _nm_a:
                    extra_st[_nm_a] = val
            return id_vals, extra_st

        latest_theta: list[np.ndarray] = [
            np.array([float(p.value) for p in active_specs], dtype=np.float64)
        ]
        shared_constants_cache: dict[int, float] = {}
        shared_rng = random.Random(12345 if cfg.seed is None else int(cfg.seed))

        # Build default reserved crystallographic constants from primary phase for top-level / restraint equations
        rt0 = runtimes[0]
        cell0 = _build_unit_cell_from_phase(
            rt0.str_node, doc, sg=rt0.sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=rt0.wavelength
        )
        assert cell0 is not None
        rl0 = cell0.reciprocal_lengths
        default_reserved: dict[str, float] = {
            "Lam": rt0.wavelength,
            "Lpa": float(cell0.a),
            "Lpb": float(cell0.b),
            "Lpc": float(cell0.c),
            "A_star": float(rl0[0]),
            "B_star": float(rl0[1]),
            "C_star": float(rl0[2]),
            "cell_volume": float(cell0.volume),
        }

        def _evaluate_runtime_phase(
            rt: _ScrPhaseRuntime,
            theta: np.ndarray,
            *,
            callbacks: Mapping[str, Any] | None = None,
        ) -> tuple[
            UnitCell,
            tuple[SiteModel, ...],
            dict[int, float],
            float,
            float | None,
            StructureFactorResult,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]:
            th_arr = np.asarray(theta, dtype=np.float64)
            cb_flag = callbacks is callbacks_map
            th_bytes = th_arr.tobytes()
            if callbacks is None or cb_flag:
                th_cache_map = getattr(rt, "_last_eval_th_cache_map", None)
                if isinstance(th_cache_map, dict):
                    th_cached = th_cache_map.get(cb_flag)
                    if th_cached is not None and th_cached[0] == th_bytes:
                        return th_cached[1]
            id_vals, extra_st = _unpack_theta(th_arr)
            state_map: dict[str, Any] = dict(extra_st)
            state_map.update(_unref_st_base)
            for p_d, _pid_d, _nm_d, _he_d, _is_st_d in _unref_dyn_slots:
                if _is_st_d:
                    state_map[p_d.param_def.name] = float(p_d.value)
            for j, _pd_a, _pid_a, _nm_a, _st_nm_a in _act_slots:
                if _st_nm_a is not None:
                    state_map[_st_nm_a] = float(theta[j])
            state_map["Lam"] = rt.wavelength

            cell = _build_unit_cell_from_phase(
                rt.str_node, doc, sg=rt.sg, state=state_map, rs_mm=173.0, rp_mm=173.0, lam_a=rt.wavelength
            )
            if cell is None:
                cell = cell0
            rl = cell.reciprocal_lengths
            phase_res = {
                "Lam": rt.wavelength,
                "a": float(cell.a),
                "b": float(cell.b),
                "c": float(cell.c),
                "al": float(cell.al),
                "be": float(cell.be),
                "ga": float(cell.ga),
                "Lpa": float(cell.a),
                "Lpb": float(cell.b),
                "Lpc": float(cell.c),
                "cell_volume": float(cell.volume),
                "A_star": float(rl[0]),
                "B_star": float(rl[1]),
                "C_star": float(rl[2]),
            }

            site_state = dict(state_map) if state_map is not None else {}
            site_state.update(phase_res)
            raw_sites = list(
                _extract_site_models(
                    rt.str_node,
                    doc,
                    state=site_state,
                    cell=cell,
                    rs_mm=173.0,
                    rp_mm=173.0,
                    lam_a=rt.wavelength,
                    eval_cache={},
                    callbacks=dict(callbacks) if callbacks else None,
                    constants_cache=shared_constants_cache,
                    rng=shared_rng,
                )
            )
            _sn_cache = getattr(rt, "_cached_site_nodes_meta", None)
            if _sn_cache is None:
                site_nodes = [ch for ch in rt.str_node.children if isinstance(ch, SiteNode)]
                sn_by_name = {sn.site_name: i for i, sn in enumerate(site_nodes)}
                _sn_cache = (site_nodes, sn_by_name)
                setattr(rt, "_cached_site_nodes_meta", _sn_cache)
            else:
                site_nodes, sn_by_name = _sn_cache
            site_node_indices = [sn_by_name.get(sm.label, -1) for sm in raw_sites]

            if rt.rigid_coord is not None:
                r_ctx = build_scoped_eval_context(
                    doc,
                    id_vals,
                    name_overrides=extra_st or None,
                    scope_node=rt.str_node,
                    reserved=phase_res,
                    callbacks=dict(callbacks) if callbacks else None,
                    eval_cache={},
                    shared_eval_cache=True,
                    constants_cache=shared_constants_cache,
                    rng=shared_rng,
                )
                rpos = rt.rigid_coord.resolve_site_positions(r_ctx, cell=cell)
                raw_sites = [
                    SiteModel(
                        xyz=(float(rpos[sm.label][0]), float(rpos[sm.label][1]), float(rpos[sm.label][2])),
                        occupancies=sm.occupancies,
                        beq=sm.beq,
                        u6=sm.u6,
                        label=sm.label,
                    )
                    if sm.label in rpos
                    else sm
                    for sm in raw_sites
                ]

            merged_indices = (
                rt.occ_merge_coord.merged_site_indices if rt.occ_merge_coord is not None else frozenset()
            )
            _cs_cache = getattr(rt, "_constrain_site_cache", None)
            if _cs_cache is None:
                _cs_cache = {}
                setattr(rt, "_constrain_site_cache", _cs_cache)
            constrained_sites: list[SiteModel] = []
            for sm, s_idx in zip(raw_sites, site_node_indices):
                xyz_use = sm.xyz
                u6_use = sm.u6
                if s_idx not in merged_indices:
                    xyz_use = _constrain_site_xyz_cached(_cs_cache, rt.sg, xyz_use, rt.site_tol)
                adp_params = (
                    _collect_site_adp_params(doc, rt.str_node, site_nodes, s_idx)
                    if 0 <= s_idx < len(site_nodes)
                    else {}
                )
                if u6_use is None and adp_params:
                    u_vals: list[float] = []
                    for ak in _ADP_KEYS:
                        ap = adp_params.get(ak)
                        if ap is None:
                            u_vals.append(0.0)
                        else:
                            u_vals.append(
                                _eval_param_in_scope(
                                    ap,
                                    doc,
                                    rt.str_node,
                                    id_vals,
                                    extra_st,
                                    reserved=phase_res,
                                    callbacks=callbacks,
                                    constants_cache=shared_constants_cache,
                                    rng=shared_rng,
                                )
                            )
                    u6_use = tuple(u_vals)  # type: ignore[assignment]
                if u6_use is not None and 0 <= s_idx < len(site_nodes):
                    snode = site_nodes[s_idx]
                    if _node_has_adps_keep_pd(rt.str_node, snode, adp_params=adp_params):  # type: ignore[arg-type]
                        u6_pd = constrain_adp_pd(rt.sg, xyz_use, u6_use, min_eig=1e-5, tol=rt.site_tol)
                        u6_use = tuple(float(v) for v in u6_pd)  # type: ignore[assignment]
                    elif len(rt.sg.ops) > 2 or (len(rt.sg.ops) == 2 and not rt.sg.is_centrosymmetric):
                        adp_res = constrain_adp(rt.sg, xyz_use, u6=u6_use, tol=rt.site_tol)
                        if adp_res.u6_projected is not None:
                            u6_use = tuple(float(v) for v in adp_res.u6_projected)  # type: ignore[assignment]
                if xyz_use == sm.xyz and u6_use == sm.u6:
                    constrained_sites.append(sm)
                else:
                    constrained_sites.append(
                        SiteModel(
                            xyz=xyz_use,
                            occupancies=sm.occupancies,
                            beq=sm.beq,
                            u6=u6_use,
                            label=sm.label,
                        )
                    )

            occ_by_site: dict[int, float] = {}
            if rt.occ_merge_coord is not None:
                coords_arr = np.zeros((len(site_nodes), 3), dtype=np.float64)
                for sm, s_idx in zip(constrained_sites, site_node_indices):
                    if 0 <= s_idx < len(site_nodes):
                        coords_arr[s_idx] = np.asarray(sm.xyz, dtype=np.float64)
                occ_ctx = build_scoped_eval_context(
                    doc,
                    id_vals,
                    name_overrides=extra_st or None,
                    scope_node=rt.str_node,
                    reserved=phase_res,
                    callbacks=dict(callbacks) if callbacks else None,
                    eval_cache={},
                    shared_eval_cache=True,
                    constants_cache=shared_constants_cache,
                    rng=shared_rng,
                )
                occ_by_site = rt.occ_merge_coord.compute_occupancies(cell, coords_arr, eval_ctx=occ_ctx)

            scale_p = rt.str_node.node_params.get("scale")
            scale_val = (
                _eval_param_in_scope(scale_p, doc, rt.str_node, id_vals, extra_st, reserved=phase_res, callbacks=callbacks, default=1.0, constants_cache=shared_constants_cache, rng=shared_rng)
                if isinstance(scale_p, ParamDef)
                else 1.0
            )
            flack_p = _find_param_in_chain([rt.str_node], "Flack")
            flack_val = (
                _eval_param_in_scope(flack_p, doc, rt.str_node, id_vals, extra_st, reserved=phase_res, callbacks=callbacks, constants_cache=shared_constants_cache, rng=shared_rng)
                if flack_p is not None
                else None
            )
            ds = rt.dataset
            hkls = ds.hkl_table
            # Precompute scattering cache per runtime when cell/atom_overrides are unchanged
            rt_sc_cache_attr = "_rt_sc_cache"
            sc_state_key = (
                round(float(cell.a), 10),
                round(float(cell.b), 10),
                round(float(cell.c), 10),
                round(float(cell.al), 10),
                round(float(cell.be), 10),
                round(float(cell.ga), 10),
            )
            sc_entry = getattr(rt, rt_sc_cache_attr, None)
            if sc_entry is None or sc_entry[0] != sc_state_key:
                sc_cache_rt: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                setattr(rt, rt_sc_cache_attr, (sc_state_key, sc_cache_rt))
            else:
                sc_cache_rt = sc_entry[1]

            per_site_ab: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
            A01_tot: np.ndarray | None = None
            A11_tot: np.ndarray | None = None
            B01_tot: np.ndarray | None = None
            B11_tot: np.ndarray | None = None

            if rt.occ_merge_coord is not None and occ_by_site:
                non_merged, merged_sf = rt.occ_merge_coord.expand_site_models_for_sf(
                    constrained_sites,
                    site_node_indices,
                    occ_by_site,
                    site_tol=1e-12,
                )
                sf_parts: list[StructureFactorResult] = []
                if non_merged:
                    sf_parts.append(
                        compute_structure_factors(
                            hkls,
                            non_merged,
                            cell,
                            rt.sg,
                            radiation=rt.radiation,
                            wavelength=rt.wavelength,
                            data_reg=self.data_reg,
                            flack=flack_val,
                            no_f11=rt.no_f11,
                            nine_param=rt.nine_param,
                            use_tube_dispersion=rt.use_tube_dispersion,
                            atom_overrides=rt.atom_overrides,
                            ignore_friedel_differences=ds.ignore_friedel_differences,
                            site_tol=rt.site_tol,
                        )
                    )
                if merged_sf:
                    sf_parts.append(
                        compute_structure_factors(
                            hkls,
                            merged_sf,
                            cell,
                            rt.sg,
                            radiation=rt.radiation,
                            wavelength=rt.wavelength,
                            data_reg=self.data_reg,
                            flack=flack_val,
                            no_f11=rt.no_f11,
                            nine_param=rt.nine_param,
                            use_tube_dispersion=rt.use_tube_dispersion,
                            atom_overrides=rt.atom_overrides,
                            ignore_friedel_differences=ds.ignore_friedel_differences,
                            site_tol=1e-12,
                        )
                    )
                if len(sf_parts) == 2:
                    sf_res = _combine_sf_results(
                        sf_parts[0],
                        sf_parts[1],
                        merge_friedel=ds.merge_friedel,
                        flack=flack_val,
                        ignore_friedel_differences=ds.ignore_friedel_differences,
                    )
                elif len(sf_parts) == 1:
                    sf_res = sf_parts[0]
                else:
                    sf_res = compute_structure_factors(
                        hkls, (), cell, rt.sg, radiation=rt.radiation, wavelength=rt.wavelength, data_reg=self.data_reg
                    )
            else:
                sf_res = compute_structure_factors(
                    hkls,
                    constrained_sites,
                    cell,
                    rt.sg,
                    radiation=rt.radiation,
                    wavelength=rt.wavelength,
                    data_reg=self.data_reg,
                    flack=float(flack_val) if flack_val is not None else None,
                    nine_param=rt.nine_param,
                    use_tube_dispersion=rt.use_tube_dispersion,
                    no_f11=rt.no_f11,
                    atom_overrides=rt.atom_overrides,
                    ignore_friedel_differences=ds.ignore_friedel_differences,
                    symmetrize_adp=True,
                    site_tol=rt.site_tol,
                )
                A01_tot = sf_res.A01
                A11_tot = sf_res.A11
                B01_tot = sf_res.B01
                B11_tot = sf_res.B11

            setattr(
                rt,
                "_last_sf_cache",
                (
                    sc_state_key,
                    constrained_sites,
                    per_site_ab,
                    A01_tot,
                    A11_tot,
                    B01_tot,
                    B11_tot,
                    sc_cache_rt,
                    scale_val,
                    flack_val,
                    sf_res,
                ),
            )

            f2_eff = sf_res.F2
            i_no_scale = scale_val * ds.m_obs.astype(np.float64) * f2_eff
            spks_arr = np.ones(ds.h.size, dtype=np.float64)
            if rt.scale_pks_param is not None and rt.scale_pks_param.expr is not None:
                d_arr_sp = np.asarray(ds.d_spacing, dtype=np.float64)
                sin_arr_sp = np.where(d_arr_sp > 0.0, np.clip(rt.wavelength / (2.0 * np.maximum(d_arr_sp, 1e-12)), -1.0, 1.0), 0.0)
                th_arr_sp = np.arcsin(sin_arr_sp)
                th2_arr_sp = 2.0 * np.degrees(th_arr_sp)
                sp_state = dict(id_vals)
                sp_res_arr = eval_expr_vectorized(
                    rt.scale_pks_param.expr,
                    doc,
                    scope_node=rt.scale_pks_param.owner_node or rt.str_node,
                    state=sp_state,
                    array_vars={
                        "H": ds.h.astype(np.float64),
                        "K": ds.k.astype(np.float64),
                        "L": ds.l.astype(np.float64),
                        "M": ds.m_sg.astype(np.float64),
                        "Mobs": ds.m_obs.astype(np.float64),
                        "D_spacing": d_arr_sp,
                        "Th": th_arr_sp,
                        "Xo": th2_arr_sp,
                        "I_no_scale_pks": i_no_scale,
                        "Yobs": ds.y_obs,
                        "SigmaYobs": ds.sigma,
                    },
                    scalar_reserved=phase_res,
                    callbacks=callbacks,
                )
                if sp_res_arr is not None:
                    sp_np = np.asarray(sp_res_arr, dtype=np.float64)
                    if sp_np.shape == spks_arr.shape and np.all(np.isfinite(sp_np)):
                        spks_arr = sp_np
                    else:
                        sp_res_arr = None
                if sp_res_arr is None:
                    sp_ctx = build_scoped_eval_context(
                        doc,
                        id_vals,
                        name_overrides=extra_st or None,
                        scope_node=rt.scale_pks_param.owner_node or rt.str_node,
                        reserved=dict(phase_res),
                        callbacks=dict(callbacks) if callbacks else None,
                        eval_cache={},
                        shared_eval_cache=True,
                        constants_cache=shared_constants_cache,
                        rng=shared_rng,
                    )
                    for r_i in range(ds.h.size):
                        d_v = float(ds.d_spacing[r_i])
                        s_th = min(1.0, max(-1.0, rt.wavelength / (2.0 * d_v))) if d_v > 0.0 else 0.0
                        th_r = math.asin(s_th)
                        th2_d = 2.0 * math.degrees(th_r)
                        sp_ctx.reserved["H"] = float(ds.h[r_i])
                        sp_ctx.reserved["K"] = float(ds.k[r_i])
                        sp_ctx.reserved["L"] = float(ds.l[r_i])
                        sp_ctx.reserved["M"] = float(ds.m_sg[r_i])
                        sp_ctx.reserved["Mobs"] = float(ds.m_obs[r_i])
                        sp_ctx.reserved["D_spacing"] = d_v
                        sp_ctx.reserved["Th"] = th_r
                        sp_ctx.reserved["Xo"] = th2_d
                        sp_ctx.reserved["I_no_scale_pks"] = float(i_no_scale[r_i])
                        sp_ctx.reserved["Yobs"] = float(ds.y_obs[r_i])
                        sp_ctx.reserved["SigmaYobs"] = float(ds.sigma[r_i])
                        spks_arr[r_i] = float(rt.scale_pks_param.expr.eval_float(sp_ctx))
            y_calc = i_no_scale * spks_arr
            res_tuple = (cell, tuple(constrained_sites), occ_by_site, scale_val, flack_val, sf_res, i_no_scale, spks_arr, y_calc)
            if callbacks is None or cb_flag:
                th_cache_map = getattr(rt, "_last_eval_th_cache_map", None)
                if not isinstance(th_cache_map, dict):
                    th_cache_map = {}
                    setattr(rt, "_last_eval_th_cache_map", th_cache_map)
                th_cache_map[cb_flag] = (th_bytes, res_tuple)
            return res_tuple

        quot_cache: dict[str, Any] = {"key": None, "map": {}, "ctx": None}

        def _quot_cb(h_arg: Any, k_arg: Any, l_arg: Any) -> float:
            theta_cur = latest_theta[0]
            t_key = theta_cur.tobytes()
            hv, kv, lv = int(round(float(h_arg))), int(round(float(k_arg))), int(round(float(l_arg)))
            if quot_cache["key"] != t_key:
                id_vals, extra_st = _unpack_theta(theta_cur)
                rt = runtimes[0]
                _c, _s, _o, _sc, flack_v, sf_full, _ins, _spks, _yc = _evaluate_runtime_phase(
                    rt, theta_cur, callbacks=None
                )
                qmap: dict[tuple[int, int, int], float] = {}
                ds = rt.dataset
                fl_use = float(flack_v) if flack_v is not None else 0.0
                for idx_r in range(ds.h.size):
                    q1_r = float(sf_full.Q1[idx_r])
                    q2_r = float(sf_full.Q2[idx_r])
                    qv = float((1.0 - 2.0 * fl_use) * q2_r / q1_r) if abs(q1_r) > 1e-30 else 0.0
                    qmap[(int(ds.h[idx_r]), int(ds.k[idx_r]), int(ds.l[idx_r]))] = qv
                quot_cache["key"] = t_key
                quot_cache["map"] = qmap
                quot_cache["ctx"] = (id_vals, extra_st, rt, _c, _s, _o, fl_use)
            qmap = quot_cache["map"]
            if (hv, kv, lv) in qmap:
                return qmap[(hv, kv, lv)]
            id_vals, extra_st, rt, cell, raw_sites, occ_by_site_c, flack_v = quot_cache["ctx"]
            d_v = float(cell.d_spacing(hv, kv, lv))
            one_hkl = HklTable(
                h=np.array([hv], dtype=np.int64),
                k=np.array([kv], dtype=np.int64),
                l=np.array([lv], dtype=np.int64),
                mult=np.array([1], dtype=np.int64),
                d_spacing=np.array([d_v], dtype=np.float64),
                is_centric=np.array([bool(rt.sg.is_centrosymmetric)], dtype=bool),
                phase_angles=(None,),
                eq_hkls=(np.array([[hv, kv, lv]], dtype=np.int64),),
                merge_friedel=False,
            )
            if rt.occ_merge_coord is not None and occ_by_site_c:
                site_nodes_c = [ch for ch in rt.str_node.children if isinstance(ch, SiteNode)]
                sn_by_name_c = {sn.site_name: i for i, sn in enumerate(site_nodes_c)}
                site_node_indices_c = [sn_by_name_c.get(sm.label, -1) for sm in raw_sites]
                non_merged_c, merged_sf_c = rt.occ_merge_coord.expand_site_models_for_sf(
                    list(raw_sites),
                    site_node_indices_c,
                    occ_by_site_c,
                    site_tol=1e-12,
                )
                sf1_parts: list[StructureFactorResult] = []
                if non_merged_c:
                    sf1_parts.append(
                        compute_structure_factors(
                            one_hkl,
                            non_merged_c,
                            cell,
                            rt.sg,
                            radiation=rt.radiation,
                            wavelength=rt.wavelength,
                            data_reg=self.data_reg,
                            flack=flack_v,
                            no_f11=rt.no_f11,
                            nine_param=rt.nine_param,
                            use_tube_dispersion=rt.use_tube_dispersion,
                            atom_overrides=rt.atom_overrides,
                            ignore_friedel_differences=False,
                            site_tol=rt.site_tol,
                        )
                    )
                if merged_sf_c:
                    sf1_parts.append(
                        compute_structure_factors(
                            one_hkl,
                            merged_sf_c,
                            cell,
                            rt.sg,
                            radiation=rt.radiation,
                            wavelength=rt.wavelength,
                            data_reg=self.data_reg,
                            flack=flack_v,
                            no_f11=rt.no_f11,
                            nine_param=rt.nine_param,
                            use_tube_dispersion=rt.use_tube_dispersion,
                            atom_overrides=rt.atom_overrides,
                            ignore_friedel_differences=False,
                            site_tol=1e-12,
                        )
                    )
                if len(sf1_parts) == 2:
                    sf1 = _combine_sf_results(
                        sf1_parts[0],
                        sf1_parts[1],
                        merge_friedel=False,
                        flack=flack_v,
                        ignore_friedel_differences=False,
                    )
                elif len(sf1_parts) == 1:
                    sf1 = sf1_parts[0]
                else:
                    sf1 = compute_structure_factors(
                        one_hkl, (), cell, rt.sg, radiation=rt.radiation, wavelength=rt.wavelength, data_reg=self.data_reg
                    )
            else:
                sf1 = compute_structure_factors(
                    one_hkl,
                    raw_sites,
                    cell,
                    rt.sg,
                    radiation=rt.radiation,
                    wavelength=rt.wavelength,
                    data_reg=self.data_reg,
                    flack=flack_v,
                    no_f11=rt.no_f11,
                    nine_param=rt.nine_param,
                    use_tube_dispersion=rt.use_tube_dispersion,
                    atom_overrides=rt.atom_overrides,
                    ignore_friedel_differences=False,
                    site_tol=rt.site_tol,
                )
            q1 = float(sf1.Q1[0])
            val = float((1.0 - 2.0 * flack_v) * float(sf1.Q2[0]) / q1) if abs(q1) > 1e-30 else 0.0
            qmap[(hv, kv, lv)] = val
            return val

        callbacks_map: dict[str, Any] = {"QUOT": _quot_cb}

        y_obs_all = np.concatenate([rt.dataset.y_obs for rt in runtimes])

        def _eval_yobs() -> np.ndarray:
            return y_obs_all

        def _eval_residuals(theta: np.ndarray) -> np.ndarray:
            latest_theta[0] = np.asarray(theta, dtype=np.float64)
            parts: list[np.ndarray] = []
            for rt in runtimes:
                _cell, _sites, _occ, _sc, _fl, _sf, _ins, _spks, yc = _evaluate_runtime_phase(
                    rt, latest_theta[0], callbacks=callbacks_map
                )
                parts.append(rt.dataset.y_obs - yc)
            return np.concatenate(parts)

        def _eval_weights_for_rt(rt: _ScrPhaseRuntime, y_calc_vec: np.ndarray | None, id_vals: dict[int, float], extra_st: dict[str, float]) -> np.ndarray:
            ds = rt.dataset
            if rt.weighting_param is not None:
                if rt.weighting_param.expr is not None:
                    yc_arr = np.asarray(y_calc_vec, dtype=np.float64) if y_calc_vec is not None else ds.y_obs
                    xi_arr = np.arange(ds.y_obs.size, dtype=np.float64)
                    vec_res = eval_expr_vectorized(
                        rt.weighting_param.expr,
                        doc,
                        scope_node=rt.weighting_param.owner_node or rt.scr_node,
                        state=id_vals,
                        array_vars={
                            "Yobs": ds.y_obs,
                            "SigmaYobs": ds.sigma,
                            "Ycalc": yc_arr,
                            "Xi": xi_arr,
                        },
                        scalar_reserved=default_reserved,
                        callbacks=callbacks_map,
                    )
                    if vec_res is not None:
                        w_vec = np.asarray(vec_res, dtype=np.float64)
                        if w_vec.shape == ds.y_obs.shape:
                            return np.where(np.isfinite(w_vec) & (w_vec > 0.0), w_vec, 0.0)
                    w_ctx = build_scoped_eval_context(
                        doc,
                        id_vals,
                        name_overrides=extra_st or None,
                        scope_node=rt.weighting_param.owner_node or rt.scr_node,
                        reserved=dict(default_reserved),
                        callbacks=dict(callbacks_map),
                        eval_cache={},
                        shared_eval_cache=True,
                        constants_cache=shared_constants_cache,
                        rng=shared_rng,
                    )
                    w_out = np.empty(ds.y_obs.size, dtype=np.float64)
                    for idx in range(ds.y_obs.size):
                        w_ctx.reserved["Yobs"] = float(ds.y_obs[idx])
                        w_ctx.reserved["SigmaYobs"] = float(ds.sigma[idx])
                        w_ctx.reserved["Ycalc"] = float(yc_arr[idx])
                        w_ctx.reserved["Xi"] = float(idx)
                        wv = float(rt.weighting_param.expr.eval_float(w_ctx))
                        w_out[idx] = wv if (math.isfinite(wv) and wv > 0.0) else 0.0
                    return w_out
                if rt.weighting_param.id in id_vals:
                    wv_const = float(id_vals[rt.weighting_param.id])
                else:
                    wv_const = float(rt.weighting_param.initial_value)
                if math.isfinite(wv_const) and wv_const > 0.0:
                    return np.full(ds.y_obs.size, wv_const, dtype=np.float64)
                return np.zeros(ds.y_obs.size, dtype=np.float64)
            # Default weighting: 1 / max(sigma^2, 1e-12) when sigma > 0 else 1 / max(Yobs, 1)
            sig = np.asarray(ds.sigma, dtype=np.float64)
            if np.all(sig > 0.0):
                return 1.0 / np.maximum(sig * sig, 1e-12)
            return 1.0 / np.maximum(np.abs(ds.y_obs), 1.0)

        def _eval_weights_for_theta(theta: np.ndarray | None) -> np.ndarray:
            th_use = np.asarray(theta, dtype=np.float64) if theta is not None else latest_theta[0]
            latest_theta[0] = th_use
            id_vals, extra_st = _unpack_theta(th_use)
            parts: list[np.ndarray] = []
            for rt in runtimes:
                yc: np.ndarray | None = None
                if rt.weighting_param is not None and rt.weighting_param.expr is not None:
                    wt_refs = getattr(rt, "_wt_ref_names", None)
                    if wt_refs is None:
                        wt_refs = frozenset(rt.weighting_param.expr.referenced_params(doc.functions))
                        setattr(rt, "_wt_ref_names", wt_refs)
                    if "Ycalc" in wt_refs:
                        yc = _evaluate_runtime_phase(rt, th_use, callbacks=callbacks_map)[-1]
                parts.append(_eval_weights_for_rt(rt, yc, id_vals, extra_st))
            return np.concatenate(parts)

        def _eval_weights() -> np.ndarray:
            return _eval_weights_for_theta(None)

        # Build parameter-to-site/runtime dependency map for fast analytic & partial-SF Jacobian (`T2`)
        def _expr_refs_spec(expr: Any, sp: ActiveParamSpec) -> bool:
            if expr is None:
                return False
            ref_ids = getattr(expr, "referenced_param_ids", None)
            if sp.param_def is not None and callable(ref_ids):
                if sp.param_def.id in ref_ids(doc.functions):
                    return True
            if sp.name:
                ref_vars = getattr(expr, "referenced_vars", None)
                if callable(ref_vars) and sp.name in ref_vars(doc.functions):
                    return True
            return False

        rt_offsets: list[tuple[int, int]] = []
        off_cur = 0
        for rt in runtimes:
            n_r = int(rt.dataset.y_obs.size)
            rt_offsets.append((off_cur, off_cur + n_r))
            off_cur += n_r
        m_tot_scr = off_cur

        # Precompute per-runtime site param ownership
        rt_site_nodes = [[ch for ch in rt.str_node.children if isinstance(ch, SiteNode)] for rt in runtimes]
        rt_scale_p = [rt.str_node.node_params.get("scale") for rt in runtimes]
        rt_flack_p = [_find_param_in_chain([rt.str_node], "Flack") for rt in runtimes]
        rt_cell_p = [
            [rt.str_node.node_params.get(k) for k in ("a", "b", "c", "al", "be", "ga") if isinstance(rt.str_node.node_params.get(k), ParamDef)]
            for rt in runtimes
        ]
        def _collect_find_child_deps(
            expr: Any,
            site_name_to_idx: Mapping[str, int],
        ) -> set[int]:
            from crystra.inp.expr import CallNode, ExprNode, VarNode

            deps: set[int] = set()
            if not isinstance(expr, ExprNode):
                return deps
            stack_fc: list[ExprNode] = [expr]
            while stack_fc:
                nd = stack_fc.pop()
                if isinstance(nd, CallNode):
                    if nd.func == "Find_Child" and len(nd.args) >= 2:
                        arg_nm = nd.args[1]
                        if isinstance(arg_nm, VarNode) and arg_nm.name in site_name_to_idx:
                            deps.add(site_name_to_idx[arg_nm.name])
                    for a_c in nd.args:
                        if isinstance(a_c, ExprNode):
                            stack_fc.append(a_c)
                else:
                    for ch_f in getattr(nd, "__dict__", {}).values():
                        if isinstance(ch_f, ExprNode):
                            stack_fc.append(ch_f)
            return deps

        # Map each active param j -> per-runtime action: "skip" | "scale" | "flack" | ("sites", tuple[int, ...]) | "full"
        param_rt_plan: list[list[Any]] = []
        for j, sp in enumerate(active_specs):
            per_rt: list[Any] = []
            for r_idx, rt in enumerate(runtimes):
                # If param is a direct scale param of rt and not referenced by scale_pks/sites/cell
                sc_p = rt_scale_p[r_idx]
                fl_p = rt_flack_p[r_idx]
                used_in_spks = rt.scale_pks_param is not None and (
                    rt.scale_pks_param is sp.param_def or _expr_refs_spec(rt.scale_pks_param.expr, sp)
                )
                touches_scale = isinstance(sc_p, ParamDef) and (
                    sc_p is sp.param_def or _expr_refs_spec(sc_p.expr, sp)
                )
                touches_flack = isinstance(fl_p, ParamDef) and (
                    fl_p is sp.param_def or _expr_refs_spec(fl_p.expr, sp)
                )
                if sp.param_def is not None and isinstance(sc_p, ParamDef) and sp.param_def.id == sc_p.id and not used_in_spks:
                    per_rt.append("scale")
                    continue
                if sp.param_def is not None and isinstance(fl_p, ParamDef) and sp.param_def.id == fl_p.id and not used_in_spks:
                    per_rt.append("flack")
                    continue
                # Check if param is owned by a SiteNode in rt and NOT referenced by cell, rigid, occ_merge, scale_pks, or other sites
                touches_cell = any(
                    cp is sp.param_def or _expr_refs_spec(cp.expr, sp)
                    for cp in rt_cell_p[r_idx]
                )
                touches_rigid = _param_touches_rigid(rt.rigid_coord, sp, doc)
                is_xyz_on_rigid = rt.rigid_coord is not None and sp.keyword in _RIGID_PARAM_KWS
                rt_cache = getattr(rt, "_site_ref_index_cache", None)
                if rt_cache is None:
                    sn_list = rt_site_nodes[r_idx]
                    sn_id_set = {id(sn) for sn in sn_list}
                    sn_name_to_idx = {sn.site_name: i for i, sn in enumerate(sn_list)}
                    pid_to_sites: dict[int, set[int]] = {}
                    name_to_sites: dict[str, set[int]] = {}
                    site_dependents: dict[int, set[int]] = {}
                    all_ref_names: set[str] = set()
                    fns_map = doc.functions if doc is not None else {}
                    for s_i, sn in enumerate(sn_list):
                        adp_d = _collect_site_adp_params(doc, rt.str_node, sn_list, s_i)
                        adp_items = [v for v in adp_d.values() if isinstance(v, ParamDef)]
                        for pv in list(sn.node_params.values()) + adp_items:
                            if isinstance(pv, ParamDef):
                                pid_to_sites.setdefault(pv.id, set()).add(s_i)
                                if pv.expr is not None:
                                    for rn in pv.expr.referenced_params(fns_map):
                                        name_to_sites.setdefault(rn, set()).add(s_i)
                                        all_ref_names.add(rn)
                                    for tgt_si in _collect_find_child_deps(pv.expr, sn_name_to_idx):
                                        site_dependents.setdefault(tgt_si, set()).add(s_i)
                        for _sp_n, op in sn.occupancies:
                            if isinstance(op, ParamDef):
                                pid_to_sites.setdefault(op.id, set()).add(s_i)
                                if op.expr is not None:
                                    for rn in op.expr.referenced_params(fns_map):
                                        name_to_sites.setdefault(rn, set()).add(s_i)
                                        all_ref_names.add(rn)
                                    for tgt_si in _collect_find_child_deps(op.expr, sn_name_to_idx):
                                        site_dependents.setdefault(tgt_si, set()).add(s_i)
                    rt_cache = (sn_list, sn_id_set, pid_to_sites, name_to_sites, all_ref_names, site_dependents)
                    setattr(rt, "_site_ref_index_cache", rt_cache)
                sn_list, sn_id_set, pid_to_sites, name_to_sites, all_ref_names, site_dependents = rt_cache
                cand_s: set[int] = set()
                if sp.param_def is not None:
                    if sp.param_def.owner_node is not None and id(sp.param_def.owner_node) in sn_id_set:
                        for s_i, sn in enumerate(sn_list):
                            if sp.param_def.owner_node is sn:
                                cand_s.add(s_i)
                    cand_s.update(pid_to_sites.get(sp.param_def.id, ()))
                    if sp.param_def.name:
                        cand_s.update(name_to_sites.get(sp.param_def.name, ()))
                if sp.name:
                    cand_s.update(name_to_sites.get(sp.name, ()))
                if cand_s and site_dependents:
                    queue_s = list(cand_s)
                    while queue_s:
                        cur_s = queue_s.pop()
                        for dep_s in site_dependents.get(cur_s, ()):
                            if dep_s not in cand_s:
                                cand_s.add(dep_s)
                                queue_s.append(dep_s)
                affected_sites = sorted(cand_s)

                owner_in_rt = False
                if sp.param_def is not None and sp.param_def.owner_node is not None:
                    cur_a: AstNode | None = sp.param_def.owner_node
                    while cur_a is not None:
                        if cur_a is rt.scr_node or cur_a is rt.str_node:
                            owner_in_rt = True
                            break
                        cur_a = cur_a.parent

                if (
                    not touches_cell
                    and not used_in_spks
                    and not touches_scale
                    and not touches_flack
                    and not touches_rigid
                    and not is_xyz_on_rigid
                    and rt.occ_merge_coord is None
                ):
                    if affected_sites and sp.param_def is not None and (
                        id(sp.param_def.owner_node) in sn_id_set or owner_in_rt or not sp.param_def.is_local
                    ):
                        per_rt.append(("sites", tuple(affected_sites)))
                        continue
                # Check if param is completely scoped to a different phase/XDD and not referenced in rt
                if sp.param_def is not None and sp.param_def.owner_node is not None:
                    own = sp.param_def.owner_node
                    if not owner_in_rt and (sp.param_def.is_local or (own is not doc.root and isinstance(own, (XddScrNode, StrNode)) or getattr(own, "node_type", "") == "xdd")):
                        # Only skip if not referenced by any expression in rt
                        ref_in_rt = (
                            used_in_spks
                            or touches_cell
                            or touches_scale
                            or touches_flack
                            or touches_rigid
                            or bool(affected_sites)
                            or (sp.name in all_ref_names)
                            or (sp.param_def is not None and sp.param_def.name in all_ref_names)
                        )
                        if not ref_in_rt:
                            per_rt.append("skip")
                            continue
                per_rt.append("full")
            param_rt_plan.append(per_rt)

        provider_jac = ScatteringFactorProvider(self.data_reg)
        shared_scalar_vm_cache: dict[tuple[int, int], Any] = {}
        _jac_active_id_to_idx: dict[int, int] = {}
        _jac_active_name_to_idx: dict[str, int] = {}
        for _j, _sp in enumerate(active_specs):
            if _sp.param_def is not None:
                _jac_active_id_to_idx[int(_sp.param_def.id)] = _j
                if not _sp.param_def.is_anonymous and not _sp.param_def.is_local and _sp.param_def.name:
                    _jac_active_name_to_idx[_sp.param_def.name] = _j
            elif _sp.param_id is not None:
                _jac_active_id_to_idx[int(_sp.param_id)] = _j
            if _sp.name and not _sp.name.startswith("__anon_"):
                _jac_active_name_to_idx.setdefault(_sp.name, _j)
        shared_active_maps = (_jac_active_id_to_idx, _jac_active_name_to_idx)

        def _eval_jacobian(theta: np.ndarray) -> np.ndarray:
            th = np.asarray(theta, dtype=np.float64)
            p_cnt = len(active_specs)
            if m_tot_scr == 0 or p_cnt == 0:
                return np.zeros((m_tot_scr, p_cnt), dtype=np.float64)

            fast_jac = _eval_scr_jacobian_fast(
                runtimes=runtimes,
                rt_offsets=rt_offsets,
                m_tot=m_tot_scr,
                active_specs=active_specs,
                unrefined_specs=unrefined_specs,
                doc=doc,
                data_reg=self.data_reg,
                cell0=cell0,
                unpack_theta_fn=_unpack_theta,
                evaluate_rt_fn=lambda r, t, callbacks=None: _evaluate_runtime_phase(r, t, callbacks=callbacks),
                callbacks_map=callbacks_map,
                del_approx=cfg.del_approx,
                param_rt_plan=param_rt_plan,
                th=th,
                constants_cache=shared_constants_cache,
                rng=shared_rng,
                scalar_vm_cache=shared_scalar_vm_cache,
                active_maps=shared_active_maps,
            )
            if fast_jac is not None:
                _unpack_theta(th)
                latest_theta[0] = th.copy()
                return fast_jac

            jac = np.zeros((m_tot_scr, p_cnt), dtype=np.float64)

            # Evaluate baseline across all runtimes (populating rt._last_sf_cache)
            base_evals = [_evaluate_runtime_phase(rt, th, callbacks=callbacks_map) for rt in runtimes]
            base_caches = [getattr(rt, "_last_sf_cache", None) for rt in runtimes]
            base_id_vals, base_extra_st = _unpack_theta(th)
            base_st_names: dict[str, Any] = dict(base_extra_st)
            for p_u in unrefined_specs:
                if p_u.param_def is not None and not p_u.param_def.is_anonymous and not p_u.param_def.is_local and p_u.param_def.expr is None:
                    base_st_names[p_u.param_def.name] = float(p_u.value)
            for j_p, p_a in enumerate(active_specs):
                if p_a.param_def is not None and not p_a.param_def.is_anonymous and not p_a.param_def.is_local:
                    base_st_names[p_a.param_def.name] = float(th[j_p])

            for j, spec in enumerate(active_specs):
                plan_j = param_rt_plan[j]
                h = max(float(spec.del_step), 1e-8 * max(1.0, abs(float(th[j]))))
                if cfg.del_approx is not None and cfg.del_approx > 0.0:
                    h = float(cfg.del_approx) * max(1.0, abs(float(th[j])))
                step = h
                if math.isfinite(spec.max_val) and th[j] + step > spec.max_val:
                    if not math.isfinite(spec.min_val) or th[j] - h >= spec.min_val:
                        step = -h
                    else:
                        avail_hi = spec.max_val - th[j]
                        avail_lo = th[j] - spec.min_val
                        step = avail_hi if avail_hi >= avail_lo else -avail_lo
                        if abs(step) < 1e-14:
                            continue

                th_pert = th.copy()
                th_pert[j] += step
                need_pert_sync = any(act not in ("skip", "scale", "flack") for act in plan_j)
                if need_pert_sync:
                    id_p = dict(base_id_vals)
                    extra_p = dict(base_extra_st)
                    v_j = float(th_pert[j])
                    if spec.param_def is not None:
                        spec.param_def.initial_value = v_j
                        id_p[int(spec.param_def.id)] = v_j
                    elif spec.param_id is not None:
                        id_p[int(spec.param_id)] = v_j
                    elif spec.name:
                        extra_p[spec.name] = v_j
                else:
                    id_p, extra_p = {}, {}

                for r_idx, rt in enumerate(runtimes):
                    lo_o, hi_o = rt_offsets[r_idx]
                    act = plan_j[r_idx]
                    if act == "skip":
                        continue
                    cell_b, _sites_b, _occ_b, sc_b, _fl_b, sf_b, _ins_b, spks_b, yc_b = base_evals[r_idx]
                    ds_r = rt.dataset
                    if act == "scale":
                        jac[lo_o:hi_o, j] = -(ds_r.m_obs.astype(np.float64) * sf_b.F2 * spks_b)
                        continue
                    if act == "flack":
                        if sf_b.F2_flack is not None and not ds_r.ignore_friedel_differences:
                            d_f2 = sf_b.F2_minus - sf_b.F2_plus
                            jac[lo_o:hi_o, j] = -(sc_b * ds_r.m_obs.astype(np.float64) * d_f2 * spks_b)
                        continue
                    if isinstance(act, tuple) and act[0] == "sites":
                        bcache = base_caches[r_idx]
                        if bcache is not None and bcache[2] is not None and len(bcache[1]) == len(rt_site_nodes[r_idx]):
                            _ck, _sites_c, per_site_ab, A01_b, A11_b, B01_b, B11_b, sc_cache_b, sc_v, fl_v, _sf_c = bcache
                            rl_b = cell_b.reciprocal_lengths
                            p_res_b = {
                                "Lam": rt.wavelength,
                                "a": float(cell_b.a), "b": float(cell_b.b), "c": float(cell_b.c),
                                "al": float(cell_b.al), "be": float(cell_b.be), "ga": float(cell_b.ga),
                                "Lpa": float(cell_b.a), "Lpb": float(cell_b.b), "Lpc": float(cell_b.c),
                                "cell_volume": float(cell_b.volume),
                                "A_star": float(rl_b[0]), "B_star": float(rl_b[1]), "C_star": float(rl_b[2]),
                            }
                            st_p: dict[str, Any] = dict(base_st_names)
                            if spec.param_def is not None and not spec.param_def.is_anonymous and not spec.param_def.is_local:
                                st_p[spec.param_def.name] = float(th_pert[j])
                            elif spec.name:
                                st_p[spec.name] = float(th_pert[j])
                            st_p.update(p_res_b)
                            # Re-evaluate ONLY affected sites
                            full_new_sites = _extract_site_models(
                                rt.str_node,
                                doc,
                                state=st_p,
                                cell=cell_b,
                                rs_mm=173.0,
                                rp_mm=173.0,
                                lam_a=rt.wavelength,
                                eval_cache={},
                                callbacks=dict(callbacks_map) if callbacks_map else None,
                                constants_cache=shared_constants_cache,
                                rng=shared_rng,
                            )
                            hkls_r = ds_r.hkl_table
                            hkl_mat_r = hkls_r.hkl_array.astype(np.float64)
                            s_vals_r = hkls_r.s_values
                            s2_vals_r = s_vals_r * s_vals_r
                            q_cart_r = hkl_mat_r @ np.diag(np.array(rl_b, dtype=np.float64))
                            rad_mode_r = "neutron" if str(rt.radiation).strip().lower() == "neutron" else "xray"
                            A01_n = A01_b.copy()
                            A11_n = A11_b.copy()
                            B01_n = B01_b.copy()
                            B11_n = B11_b.copy()
                            sn_list_r = rt_site_nodes[r_idx]
                            for s_idx in act[1]:
                                sm_raw = full_new_sites[s_idx]
                                if rt.rigid_coord is not None and s_idx < len(_sites_c):
                                    xyz_p = _sites_c[s_idx].xyz
                                else:
                                    s_res_p = constrain_site(rt.sg, sm_raw.xyz, tol=rt.site_tol)
                                    xyz_p = (
                                        float(s_res_p.xyz_projected[0]),
                                        float(s_res_p.xyz_projected[1]),
                                        float(s_res_p.xyz_projected[2]),
                                    )
                                u6_p = sm_raw.u6
                                adp_p = _collect_site_adp_params(doc, rt.str_node, sn_list_r, s_idx)
                                if u6_p is None and adp_p:
                                    u6_p = tuple(
                                        _eval_param_in_scope(adp_p[ak], doc, rt.str_node, id_p, extra_p, reserved=p_res_b, callbacks=callbacks_map, constants_cache=shared_constants_cache, rng=shared_rng)
                                        if ak in adp_p and adp_p[ak] is not None
                                        else 0.0
                                        for ak in _ADP_KEYS
                                    )  # type: ignore[assignment]
                                if u6_p is not None:
                                    sn_cur = sn_list_r[s_idx]
                                    if _node_has_adps_keep_pd(rt.str_node, sn_cur, adp_params=adp_p):  # type: ignore[arg-type]
                                        u6_p = tuple(float(v) for v in constrain_adp_pd(rt.sg, xyz_p, u6_p, min_eig=1e-5, tol=rt.site_tol))  # type: ignore[assignment]
                                    else:
                                        adp_r2 = constrain_adp(rt.sg, xyz_p, u6=u6_p, tol=rt.site_tol)
                                        if adp_r2.u6_projected is not None:
                                            u6_p = tuple(float(v) for v in adp_r2.u6_projected)  # type: ignore[assignment]
                                sm_con = SiteModel(xyz=xyz_p, occupancies=sm_raw.occupancies, beq=sm_raw.beq, u6=u6_p, label=sm_raw.label)
                                new_ab = compute_site_sf_components(
                                    sm_con,
                                    hkl_mat=hkl_mat_r,
                                    s_vals=s_vals_r,
                                    s2_vals=s2_vals_r,
                                    q_cart=q_cart_r,
                                    sg=rt.sg,
                                    provider=provider_jac,
                                    rad_mode=rad_mode_r,
                                    wavelength=rt.wavelength,
                                    energies_ev=None,
                                    scale_occ_f=1.0,
                                    nine_param=rt.nine_param,
                                    use_tube_dispersion=rt.use_tube_dispersion,
                                    no_f11=rt.no_f11,
                                    out_of_range_mode="clamp",
                                    atom_overrides=rt.atom_overrides,
                                    site_tol=rt.site_tol,
                                    symmetrize_adp=True,
                                    scattering_cache=sc_cache_b,
                                )
                                old_ab = per_site_ab[s_idx]
                                A01_n += new_ab[0] - old_ab[0]
                                A11_n += new_ab[1] - old_ab[1]
                                B01_n += new_ab[2] - old_ab[2]
                                B11_n += new_ab[3] - old_ab[3]
                            sf_p = assemble_sf_result(
                                A01_n,
                                A11_n,
                                B01_n,
                                B11_n,
                                flack_f=float(fl_v) if fl_v is not None else None,
                                merge_friedel=ds_r.merge_friedel,
                                ignore_friedel_differences=ds_r.ignore_friedel_differences,
                            )
                            yc_p = sc_v * ds_r.m_obs.astype(np.float64) * sf_p.F2 * spks_b
                            jac[lo_o:hi_o, j] = (yc_b - yc_p) / step
                            continue

                    # Full runtime fallback for cell / rigid body / occ_merge / scale_pks
                    yc_p = _evaluate_runtime_phase(rt, th_pert, callbacks=callbacks_map)[-1]
                    jac[lo_o:hi_o, j] = (yc_b - yc_p) / step

            # Restore baseline parameter values & caches cleanly
            _unpack_theta(th)
            latest_theta[0] = th.copy()
            for r_idx, rt in enumerate(runtimes):
                if base_caches[r_idx] is not None:
                    setattr(rt, "_last_sf_cache", base_caches[r_idx])
            return jac

        phase_refs: list[PhaseStructureRef] = []
        for rt in runtimes:
            c_rt = _build_unit_cell_from_phase(
                rt.str_node, doc, sg=rt.sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=rt.wavelength
            )
            if c_rt is not None:
                phase_refs.append(
                    _build_phase_structure_ref(
                        rt.str_node,
                        rt.global_phase_idx,
                        sg=rt.sg,
                        base_cell=c_rt,
                        rigid_coord=rt.rigid_coord,
                    )
                )
        restraint_sys = RestraintSystem.from_ast(doc, phase_refs)

        pattern_meta = [
            (rt.xdd_idx, lo, hi, np.arange(hi - lo, dtype=np.float64))
            for rt, (lo, hi) in zip(runtimes, rt_offsets)
            if hi > lo
        ]
        problem = OptimizationProblem(
            active_specs,
            _eval_residuals,
            _eval_weights,
            eval_yobs=_eval_yobs,
            eval_weights_for_theta=_eval_weights_for_theta,
            eval_jacobian=_eval_jacobian,
            doc=doc,
            config=cfg,
            unrefined_params=unrefined_specs,
            callbacks=callbacks_map,
            default_reserved=default_reserved,
            pattern_plot_meta=pattern_meta,
        )
        if restraint_sys.has_any_terms:
            restraint_sys.bind_to_problem(problem)

        if control_token is not None:
            problem.should_stop = lambda tok=control_token: bool(tok.is_stopped)
            orig_apply = problem.apply_updates_and_check_stop

            def _wrapped_apply(th: np.ndarray, prev_th: np.ndarray, reserved: Any = None, rng: Any = None):
                new_th, stop_req, reason = orig_apply(th, prev_th, reserved=reserved, rng=rng)
                if control_token.consume_break_cycle():
                    problem.last_break_cycle_requested = True
                    reason = reason or "break_cycle"
                return new_th, stop_req, reason

            problem.apply_updates_and_check_stop = _wrapped_apply  # type: ignore[method-assign]

        if (
            cfg.auto_t
            or cfg.temperature_schedule
            or cfg.temperature is not None
            or cfg.randomize_on_errors
            or cfg.continue_after_convergence
        ):
            from crystra.solver.sa import run_simulated_annealing

            solve_res = run_simulated_annealing(
                problem,
                cfg,
                on_iteration=on_iteration,
            )
        else:
            solve_res = run_lm(
                problem,
                config=cfg,
                on_iteration=on_iteration,
            )
        latest_theta[0] = solve_res.theta.copy()
        if restraint_sys.has_any_terms:
            restraint_sys.populate_solve_result(
                solve_res,
                active_specs=active_specs,
                unrefined_specs=unrefined_specs,
            )

        id_final, extra_final = _unpack_theta(solve_res.theta)
        _sync_doc_params_from_solve_result(doc, solve_res, active_specs, unrefined_specs)

        # Evaluate final state and build PatternResult & StructureResult objects
        patterns_out: list[PatternResult] = []
        structures_out: list[StructureResult] = []
        r_bragg_by_phase: dict[int, float] = {}
        flack_val_out: float | None = None
        flack_esd_out: float | None = None
        n_raw_tot = 0
        n_used_tot = 0

        for rt in runtimes:
            ds = rt.dataset
            n_raw_tot += int(len(ds.raw_data.h))
            n_used_tot += int(ds.h.size)
            cell, sites, occ_by_site, scale_val, flack_val, sf_res, i_no_scale, spks_arr, y_calc = (
                _evaluate_runtime_phase(rt, solve_res.theta, callbacks=callbacks_map)
            )
            w_rt = _eval_weights_for_rt(rt, y_calc, id_final, extra_final)
            y_diff = ds.y_obs - y_calc

            # Compute pattern statistics
            w_sum_y2 = float(np.sum(w_rt * ds.y_obs * ds.y_obs))
            chi2_rt = float(np.sum(w_rt * y_diff * y_diff))
            r_wp_rt = 100.0 * math.sqrt(chi2_rt / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            sum_abs_y = float(np.sum(np.abs(ds.y_obs)))
            r_p_rt = 100.0 * float(np.sum(np.abs(y_diff))) / sum_abs_y if sum_abs_y > 0.0 else 0.0
            dof = max(1, int(ds.y_obs.size) - len(active_specs))
            r_exp_rt = 100.0 * math.sqrt(float(dof) / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            gof_rt = math.sqrt(chi2_rt / float(dof)) if chi2_rt >= 0.0 else 0.0

            # R_Bragg on |F^2|
            denom_rb = float(np.sum(np.abs(ds.y_obs)))
            r_bragg_rt = 100.0 * float(np.sum(np.abs(ds.y_obs - y_calc))) / denom_rb if denom_rb > 0.0 else 0.0
            r_bragg_by_phase[rt.global_phase_idx] = r_bragg_rt

            patterns_out.append(
                PatternResult(
                    xdd_idx=rt.xdd_idx,
                    filename=str(rt.scr_node.file_path or ""),
                    x=np.arange(ds.h.size, dtype=np.float64),
                    y_obs=ds.y_obs.copy(),
                    y_calc=y_calc.copy(),
                    y_diff=y_diff.copy(),
                    bkg=np.zeros(ds.h.size, dtype=np.float64),
                    sigma=ds.sigma.copy(),
                    weights=w_rt.copy(),
                    fit_mask=np.ones(ds.h.size, dtype=bool),
                    phase_curves={rt.global_phase_idx: y_calc.copy()},
                    hkl_ticks={rt.global_phase_idx: np.arange(ds.h.size, dtype=np.float64)},
                    cum_chi2=np.cumsum(w_rt * y_diff * y_diff),
                    r_wp=r_wp_rt,
                    r_p=r_p_rt,
                    r_exp=r_exp_rt,
                    gof=gof_rt,
                )
            )

            refl_rows: list[dict[str, Any]] = []
            for r_i in range(ds.h.size):
                d_v = float(ds.d_spacing[r_i])
                s_th = min(1.0, max(-1.0, rt.wavelength / (2.0 * d_v))) if d_v > 0.0 else 0.0
                th_rad = math.asin(s_th)
                th2_deg = 2.0 * math.degrees(th_rad)
                spks_i = float(spks_arr[r_i])
                ins_i = float(i_no_scale[r_i])
                yo_i = float(ds.y_obs[r_i])
                sig_i = float(ds.sigma[r_i])
                yc_i = float(y_calc[r_i])
                mobs_i = int(ds.m_obs[r_i])
                iobs_ns = yo_i / max(spks_i, 1e-30)
                iobs_ns_err = sig_i / max(spks_i, 1e-30)
                f2_val = float(sf_res.F2[r_i])
                f_calc = math.sqrt(max(0.0, f2_val))
                f_obs = math.sqrt(max(0.0, iobs_ns / max(scale_val * float(mobs_i), 1e-30)))
                refl_rows.append(
                    {
                        "H": int(ds.h[r_i]),
                        "K": int(ds.k[r_i]),
                        "L": int(ds.l[r_i]),
                        "M": int(ds.m_sg[r_i]),
                        "Mobs": mobs_i,
                        "D_spacing": d_v,
                        "Th": th_rad,
                        "Xo": th2_deg,
                        "Lam": rt.wavelength,
                        "A01": float(sf_res.A01[r_i]),
                        "A11": float(sf_res.A11[r_i]),
                        "B01": float(sf_res.B01[r_i]),
                        "B11": float(sf_res.B11[r_i]),
                        "I_no_scale_pks": ins_i,
                        "I_after_scale_pks": yc_i,
                        "Iobs_no_scale_pks": iobs_ns,
                        "Iobs_no_scale_pks_err": iobs_ns_err,
                        "Fcalc": f_calc,
                        "Fobs": f_obs,
                        "Ycalc": yc_i,
                        "Yobs": yo_i,
                        "SigmaYobs": sig_i,
                    }
                )

            rigid_esds = None
            if rt.rigid_coord is not None:
                r_ctx_fin = build_scoped_eval_context(
                    doc,
                    id_final,
                    name_overrides=extra_final or None,
                    scope_node=rt.str_node,
                    reserved=default_reserved,
                    callbacks=callbacks_map,
                    eval_cache={},
                    shared_eval_cache=True,
                    constants_cache=shared_constants_cache,
                    rng=shared_rng,
                )
                if solve_res.cov_matrix is not None and solve_res.cov_matrix.size > 0:
                    rigid_esds = rt.rigid_coord.propagate_all_site_esds(
                        r_ctx_fin,
                        solve_res.cov_matrix,
                        [sp.name for sp in active_specs],
                        [sp.param_id for sp in active_specs],
                        cell=cell,
                        doc=doc,
                        correlated=True,
                    )
                else:
                    rpos_fin = rt.rigid_coord.resolve_site_positions(r_ctx_fin, cell=cell)
                    rigid_esds = {
                        k: (np.asarray(v, dtype=np.float64), np.zeros(3, dtype=np.float64))
                        for k, v in rpos_fin.items()
                    }
            p_st_proxy = (
                SimpleNamespace(
                    last_occ_by_site=occ_by_site,
                    occ_merge_coord=rt.occ_merge_coord,
                    base_ctx=SimpleNamespace(doc=doc, mag_sg=None),
                    last_mag_spec=None,
                )
                if (occ_by_site or rt.occ_merge_coord is not None)
                else None
            )
            atoms = _build_site_atoms_list(
                rt.str_node,
                p_st_proxy,  # type: ignore[arg-type]
                rt.sg,
                cell,
                solve_res,
                id_final,
                rigid_esds=rigid_esds,
                doc=doc,
            )

            cell_esds: dict[str, float] = {}
            for ck in ("a", "b", "c", "al", "be", "ga"):
                cp = rt.str_node.node_params.get(ck)
                if isinstance(cp, ParamDef):
                    pr_c = solve_res.params.get(cp.id)
                    if pr_c is not None and pr_c.esd is not None:
                        cell_esds[ck] = float(pr_c.esd)

            if flack_val_out is None and flack_val is not None:
                flack_val_out = float(flack_val)
                fl_p = _find_param_in_chain([rt.str_node], "Flack")
                if isinstance(fl_p, ParamDef):
                    pr_fl = solve_res.params.get(fl_p.id)
                    if pr_fl is not None and pr_fl.esd is not None:
                        flack_esd_out = float(pr_fl.esd)

            sp_grp_char = rt.sg.hm_symbol
            sp_xyzs_txt = "\n" + "\n".join(f"\t'{op.xyz}'" for op in rt.sg.ops)
            sp_xyzs_txt_with_id = "\n" + "\n".join(f"\t{i:3d} '{op.xyz}'" for i, op in enumerate(rt.sg.ops, 1))

            from crystra.modules.quant import compute_phase_chemistry

            cell_mass, density, phase_mac, phase_lac, elem_masses = compute_phase_chemistry(
                atoms, float(cell.volume), float(rt.wavelength), self.data_reg
            )

            structures_out.append(
                StructureResult(
                    phase_idx=rt.global_phase_idx,
                    phase_name=str(rt.str_node.phase_name or ""),
                    phase_type="str",
                    is_dummy=False,
                    r_bragg=r_bragg_rt,
                    a=float(cell.a),
                    b=float(cell.b),
                    c=float(cell.c),
                    al=float(cell.al),
                    be=float(cell.be),
                    ga=float(cell.ga),
                    cell_volume=float(cell.volume),
                    cell_mass=cell_mass if cell_mass > 0.0 else None,
                    Phase_Density_g_on_cm3=density if density > 0.0 else None,
                    phase_MAC=phase_mac if phase_mac > 0.0 else None,
                    Phase_LAC_1_on_cm=phase_lac if phase_lac > 0.0 else None,
                    esds=cell_esds,
                    sp_grp_char=sp_grp_char,
                    sp_xyzs_txt=sp_xyzs_txt,
                    sp_xyzs_txt_with_id=sp_xyzs_txt_with_id,
                    atoms=atoms,
                    reflections=refl_rows,
                    cell_obj=cell,
                    sg_obj=rt.sg,
                    hkl_table=ds.hkl_table,
                    wavelength=rt.wavelength,
                )
            )

        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode=mode,
            patterns=patterns_out,
            structures=structures_out,
            r_bragg_by_phase=r_bragg_by_phase,
        )
        if any("elemental_composition" in n.attrs or "elemental_composition" in n.node_params for n in doc.root.iter_subtree()):
            from crystra.modules.quant import PhaseQuantResult, compute_elemental_composition

            pqr_list: list[PhaseQuantResult] = []
            tot_m = sum(float(st.cell_mass or 0.0) for st in structures_out)
            for st_out in structures_out:
                cm, _dens, pmac, plac, emasses = compute_phase_chemistry(
                    st_out.atoms, float(st_out.cell_volume or 0.0), float(st_out.wavelength or 1.540596), self.data_reg
                )
                wp = (100.0 * cm / tot_m) if tot_m > 0.0 else 100.0
                pqr_list.append(
                    PhaseQuantResult(
                        phase_idx=st_out.phase_idx,
                        phase_name=st_out.phase_name,
                        xdd_idx=0,
                        is_dummy=False,
                        is_amorphous=False,
                        cell_mass=cm,
                        cell_volume=float(st_out.cell_volume or 0.0),
                        density_g_cm3=float(st_out.Phase_Density_g_on_cm3 or 0.0),
                        phase_mac=pmac,
                        phase_lac=plac,
                        weight_percent=wp,
                        element_masses=emasses,
                    )
                )
            elem_comp = compute_elemental_composition(pqr_list)
            if elem_comp:
                ref_res.extra_state["elemental_composition"] = elem_comp
        sc_res = SingleCrystalResult(
            solve_result=solve_res,
            refinement_result=ref_res,
            datasets=tuple(rt.dataset for rt in runtimes),
            r_wp=float(solve_res.r_wp),
            r_p=float(solve_res.r_p),
            r_exp=float(solve_res.r_exp),
            gof=float(solve_res.gof),
            r_bragg=r_bragg_by_phase.get(runtimes[0].global_phase_idx),
            flack=flack_val_out,
            flack_esd=flack_esd_out,
            n_reflections_raw=n_raw_tot,
            n_reflections_used=n_used_tot,
        )
        ref_res.extra_state["single_crystal_result"] = sc_res
        return sc_res


def _get_native_solver_scr() -> Any | None:
    from crystra._native import get_core

    core = get_core()
    return getattr(core, "solver", None) if core is not None else None


def _is_special_coord_val_scr(v: float, tol: float = 1e-6) -> bool:
    u = float(v) % 1.0
    for denom in (1, 2, 3, 4, 6, 8, 12):
        k = round(u * denom)
        if abs(u - k / denom) <= tol:
            return True
    return False


def _collect_scr_rt_dep_refs(
    doc: InpDocument,
    rt: _ScrPhaseRuntime,
) -> tuple[set[int], set[str]]:
    """Collect transitive ParamDef IDs and parameter names referenced by ``rt``."""
    cached = getattr(rt, "_dep_ref_cache", None)
    if cached is not None:
        return cached
    fns = doc.functions if doc is not None else {}
    dep_pids: set[int] = set()
    dep_names: set[str] = set()
    seen_pids: set[int] = set()
    queue: list[tuple[ParamDef, AstNode | None]] = []

    def _push_p(pd: ParamDef | None, sc: AstNode | None) -> None:
        if pd is None or not isinstance(pd, ParamDef):
            return
        if pd.id in seen_pids:
            return
        seen_pids.add(pd.id)
        dep_pids.add(pd.id)
        if pd.name:
            dep_names.add(pd.name)
        queue.append((pd, pd.owner_node or pd.scope_node or sc))

    for root_n in (rt.scr_node, rt.str_node):
        for nd in root_n.iter_subtree():
            for pv in nd.node_params.values():
                if isinstance(pv, ParamDef):
                    _push_p(pv, nd)
            adps_d = getattr(nd, "adps", None)
            if isinstance(adps_d, dict):
                for pv in adps_d.values():
                    if isinstance(pv, ParamDef):
                        _push_p(pv, nd)
            occs = getattr(nd, "occupancies", None)
            if occs:
                for _sp_n, op in occs:
                    if isinstance(op, ParamDef):
                        _push_p(op, nd)

    if rt.scale_pks_param is not None:
        _push_p(rt.scale_pks_param, rt.scr_node)
    cur_anc: AstNode | None = rt.scr_node.parent
    while cur_anc is not None:
        if cur_anc is not doc.root:
            for pv in cur_anc.node_params.values():
                if isinstance(pv, ParamDef):
                    _push_p(pv, cur_anc)
        cur_anc = cur_anc.parent

    if rt.rigid_coord is not None:
        for rb in getattr(rt.rigid_coord, "rigid_bodies", ()) or ():
            for pd_r in getattr(rb, "params", ()) or ():
                if isinstance(pd_r, ParamDef):
                    _push_p(pd_r, rt.str_node)

    uses_quot = False
    while queue:
        cur_p, cur_sc = queue.pop()
        if cur_p.expr is None:
            continue
        ref_ids = getattr(cur_p.expr, "referenced_param_ids", None)
        if callable(ref_ids):
            dep_pids.update(ref_ids(fns))
        for rn in cur_p.expr.referenced_params(fns):
            if rn == "QUOT":
                uses_quot = True
            dep_names.add(rn)
            sub = doc._lookup_param_in_scope(rn, cur_sc or rt.str_node)
            if sub is None:
                sub = doc.params.globals_by_name.get(rn)
            if sub is not None and sub.id not in seen_pids:
                _push_p(sub, cur_sc)
        # Also inspect raw CallNode QUOT usage
        if not uses_quot and "QUOT" in str(cur_p.expr):
            uses_quot = True

    if uses_quot:
        # QUOT reads runtimes[0]'s crystal evaluation; no unrelated powder globals needed.
        dep_names.add("QUOT")

    res = (dep_pids, dep_names)
    setattr(rt, "_dep_ref_cache", res)
    return res


def _build_scr_param_rt_plan(
    doc: InpDocument,
    active_specs: Sequence[ActiveParamSpec],
    runtimes: Sequence[_ScrPhaseRuntime],
) -> list[list[Any]]:
    rt_site_nodes = [[ch for ch in rt.str_node.children if isinstance(ch, SiteNode)] for rt in runtimes]
    rt_scale_p = [rt.str_node.node_params.get("scale") for rt in runtimes]
    rt_flack_p = [_find_param_in_chain([rt.str_node], "Flack") for rt in runtimes]
    rt_cell_p = [
        [
            rt.str_node.node_params.get(k)
            for k in ("a", "b", "c", "al", "be", "ga")
            if isinstance(rt.str_node.node_params.get(k), ParamDef)
        ]
        for rt in runtimes
    ]

    def _expr_refs_spec(expr: Any, sp: ActiveParamSpec) -> bool:
        if expr is None:
            return False
        ref_ids = getattr(expr, "referenced_param_ids", None)
        if sp.param_def is not None and callable(ref_ids) and sp.param_def.id in ref_ids(doc.functions):
            return True
        if sp.name:
            ref_vars = getattr(expr, "referenced_vars", None)
            if callable(ref_vars) and sp.name in ref_vars(doc.functions):
                return True
        return False

    plan: list[list[Any]] = []
    for sp in active_specs:
        per_rt: list[Any] = []
        for r_idx, rt in enumerate(runtimes):
            sc_p = rt_scale_p[r_idx]
            fl_p = rt_flack_p[r_idx]
            used_in_spks = rt.scale_pks_param is not None and (
                rt.scale_pks_param is sp.param_def or _expr_refs_spec(rt.scale_pks_param.expr, sp)
            )
            touches_scale = isinstance(sc_p, ParamDef) and (
                (sp.param_def is not None and sp.param_def.id == sc_p.id) or _expr_refs_spec(sc_p.expr, sp)
            )
            touches_flack = isinstance(fl_p, ParamDef) and (
                (sp.param_def is not None and sp.param_def.id == fl_p.id) or _expr_refs_spec(fl_p.expr, sp)
            )
            if sp.param_def is not None and isinstance(sc_p, ParamDef) and sp.param_def.id == sc_p.id and not used_in_spks:
                per_rt.append("scale")
                continue
            if sp.param_def is not None and isinstance(fl_p, ParamDef) and sp.param_def.id == fl_p.id and not used_in_spks:
                per_rt.append("flack")
                continue

            touches_cell = any(cp is sp.param_def or _expr_refs_spec(cp.expr, sp) for cp in rt_cell_p[r_idx])
            touches_rigid = _param_touches_rigid(rt.rigid_coord, sp, doc)
            is_xyz_on_rigid = rt.rigid_coord is not None and sp.keyword in _RIGID_PARAM_KWS

            rt_cache = getattr(rt, "_site_ref_index_cache", None)
            if rt_cache is None:
                sn_list = rt_site_nodes[r_idx]
                sn_id_set = {id(sn) for sn in sn_list}
                sn_name_to_idx = {sn.site_name: i for i, sn in enumerate(sn_list)}
                pid_to_sites: dict[int, set[int]] = {}
                name_to_sites: dict[str, set[int]] = {}
                site_dependents: dict[int, set[int]] = {}
                all_ref_names: set[str] = set()
                fns_map = doc.functions if doc is not None else {}

                def _walk_fc(expr_fc: Any) -> set[int]:
                    from crystra.inp.expr import CallNode, ExprNode, VarNode

                    deps: set[int] = set()
                    if not isinstance(expr_fc, ExprNode):
                        return deps
                    stk = [expr_fc]
                    while stk:
                        nd_c = stk.pop()
                        if isinstance(nd_c, CallNode):
                            if nd_c.func == "Find_Child" and len(nd_c.args) >= 2:
                                arg_n = nd_c.args[1]
                                if isinstance(arg_n, VarNode) and arg_n.name in sn_name_to_idx:
                                    deps.add(sn_name_to_idx[arg_n.name])
                            for ac in nd_c.args:
                                if isinstance(ac, ExprNode):
                                    stk.append(ac)
                        else:
                            for chf in getattr(nd_c, "__dict__", {}).values():
                                if isinstance(chf, ExprNode):
                                    stk.append(chf)
                    return deps

                for s_i, sn in enumerate(sn_list):
                    adp_d = _collect_site_adp_params(doc, rt.str_node, sn_list, s_i)
                    adp_items = [v for v in adp_d.values() if isinstance(v, ParamDef)]
                    seed_pvs: list[ParamDef] = [
                        pv for pv in list(sn.node_params.values()) + adp_items if isinstance(pv, ParamDef)
                    ]
                    for _sp_n, op in sn.occupancies:
                        if isinstance(op, ParamDef):
                            seed_pvs.append(op)
                    q_site: list[tuple[ParamDef, AstNode]] = [
                        (pv, pv.owner_node or pv.scope_node or sn) for pv in seed_pvs
                    ]
                    seen_site_pids: set[int] = set()
                    while q_site:
                        cur_pv, cur_sc = q_site.pop()
                        if cur_pv.id in seen_site_pids:
                            continue
                        seen_site_pids.add(cur_pv.id)
                        pid_to_sites.setdefault(cur_pv.id, set()).add(s_i)
                        if cur_pv.name:
                            name_to_sites.setdefault(cur_pv.name, set()).add(s_i)
                        if cur_pv.expr is not None:
                            for rn in cur_pv.expr.referenced_params(fns_map):
                                name_to_sites.setdefault(rn, set()).add(s_i)
                                all_ref_names.add(rn)
                                sub_p = doc._lookup_param_in_scope(rn, cur_sc)
                                if sub_p is None:
                                    sub_p = doc.params.globals_by_name.get(rn)
                                if sub_p is not None and sub_p.id not in seen_site_pids:
                                    q_site.append((sub_p, sub_p.owner_node or sub_p.scope_node or cur_sc))
                            for tgt_si in _walk_fc(cur_pv.expr):
                                site_dependents.setdefault(tgt_si, set()).add(s_i)
                rt_cache = (sn_list, sn_id_set, pid_to_sites, name_to_sites, all_ref_names, site_dependents)
                setattr(rt, "_site_ref_index_cache", rt_cache)
            sn_list, sn_id_set, pid_to_sites, name_to_sites, all_ref_names, site_dependents = rt_cache
            cand_s: set[int] = set()
            if sp.param_def is not None:
                if sp.param_def.owner_node is not None and id(sp.param_def.owner_node) in sn_id_set:
                    for s_i, sn in enumerate(sn_list):
                        if sp.param_def.owner_node is sn:
                            cand_s.add(s_i)
                cand_s.update(pid_to_sites.get(sp.param_def.id, ()))
                if sp.param_def.name:
                    cand_s.update(name_to_sites.get(sp.param_def.name, ()))
            if sp.name:
                cand_s.update(name_to_sites.get(sp.name, ()))
            if cand_s and site_dependents:
                queue_s = list(cand_s)
                while queue_s:
                    cur_s = queue_s.pop()
                    for dep_s in site_dependents.get(cur_s, ()):
                        if dep_s not in cand_s:
                            cand_s.add(dep_s)
                            queue_s.append(dep_s)
            affected_sites = sorted(cand_s)

            owner_in_rt = False
            if sp.param_def is not None and sp.param_def.owner_node is not None:
                cur_oa: AstNode | None = sp.param_def.owner_node
                while cur_oa is not None:
                    if cur_oa is rt.scr_node or cur_oa is rt.str_node:
                        owner_in_rt = True
                        break
                    cur_oa = cur_oa.parent

            if (
                not touches_cell
                and not used_in_spks
                and not touches_scale
                and not touches_flack
                and not is_xyz_on_rigid
                and rt.occ_merge_coord is None
            ):
                if (
                    (affected_sites or touches_rigid)
                    and sp.param_def is not None
                    and (id(sp.param_def.owner_node) in sn_id_set or owner_in_rt or not sp.param_def.is_local)
                ):
                    per_rt.append(("sites", tuple(affected_sites), bool(touches_rigid)))
                    continue

            if (
                used_in_spks
                and not touches_cell
                and not touches_scale
                and not touches_flack
                and not touches_rigid
                and not is_xyz_on_rigid
                and not affected_sites
                and rt.occ_merge_coord is None
            ):
                per_rt.append("scale_pks")
                continue

            if sp.param_def is not None and sp.param_def.owner_node is not None:
                own = sp.param_def.owner_node
                cur_a: AstNode | None = own
                in_rt = False
                while cur_a is not None:
                    if cur_a is rt.scr_node or cur_a is rt.str_node:
                        in_rt = True
                        break
                    cur_a = cur_a.parent
                if not in_rt and (
                    sp.param_def.is_local
                    or own is doc.root
                    or own.node_type in (
                        "xdd", "xdd_scr", "str", "hkl_Is", "d_Is", "xo_Is",
                        "bkg", "bkg_coeff", "fit_obj", "phase_penalties", "restraint", "penalty",
                    )
                ):
                    rt_dep_pids, rt_dep_names = _collect_scr_rt_dep_refs(doc, rt)
                    ref_in_rt = (
                        used_in_spks
                        or touches_cell
                        or touches_scale
                        or touches_flack
                        or touches_rigid
                        or bool(affected_sites)
                        or (sp.param_def.id in rt_dep_pids)
                        or (sp.name in rt_dep_names)
                        or (sp.param_def.name in rt_dep_names)
                    )
                    if not ref_in_rt:
                        per_rt.append("skip")
                        continue
            elif sp.param_def is None and sp.scope_node is not None:
                cur_sa: AstNode | None = sp.scope_node
                in_rt_s = False
                while cur_sa is not None:
                    if cur_sa is rt.scr_node or cur_sa is rt.str_node:
                        in_rt_s = True
                        break
                    cur_sa = cur_sa.parent
                if not in_rt_s and sp.scope_node is not doc.root:
                    rt_dep_pids, rt_dep_names = _collect_scr_rt_dep_refs(doc, rt)
                    if sp.name not in rt_dep_names:
                        per_rt.append("skip")
                        continue
            per_rt.append("full")
        plan.append(per_rt)
    return plan


def _scr_needs_vm_lowering(expr_n: Any) -> bool:
    if isinstance(expr_n, ConstantNode):
        return True
    if isinstance(expr_n, CallNode):
        if expr_n.func == "Get" and len(expr_n.args) >= 2:
            return True
        if expr_n.func == "Find_Child":
            return True
        return any(_scr_needs_vm_lowering(a) for a in expr_n.args)
    if isinstance(expr_n, BinaryOpNode):
        return _scr_needs_vm_lowering(expr_n.left) or _scr_needs_vm_lowering(expr_n.right)
    if isinstance(expr_n, UnaryOpNode):
        return _scr_needs_vm_lowering(expr_n.operand)
    if isinstance(expr_n, ScopedExprNode):
        return _scr_needs_vm_lowering(expr_n.inner)
    if isinstance(expr_n, (AssignNode, ReturnStmt)):
        return _scr_needs_vm_lowering(expr_n.value) if expr_n.value is not None else False
    if isinstance(expr_n, DefStmt):
        return any(_scr_needs_vm_lowering(init_e) for _, init_e in expr_n.declarations if init_e is not None)
    if isinstance(expr_n, LocalFnStmt):
        return _scr_needs_vm_lowering(expr_n.fn_def.body)
    if isinstance(expr_n, IfBlockStmt):
        return any(
            _scr_needs_vm_lowering(c) or any(_scr_needs_vm_lowering(s) for s in bs)
            for c, bs in expr_n.branches
        ) or any(_scr_needs_vm_lowering(s) for s in expr_n.else_stmts)
    if isinstance(expr_n, BlockExprNode):
        return any(_scr_needs_vm_lowering(s) for s in expr_n.stmts) or any(
            _scr_needs_vm_lowering(uf.body) for uf in expr_n.local_functions.values()
        )
    return False


def _lower_scr_vm_expr(
    expr_n: Any,
    sc_node: AstNode,
    phase_res: Mapping[str, float],
    get_const_ctx: Callable[[AstNode, Mapping[str, float]], Any],
) -> Any:
    if isinstance(expr_n, ConstantNode):
        cctx = get_const_ctx(sc_node, phase_res)
        val_c = float(expr_n.eval_float(cctx))
        return LiteralNode(val_c, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, CallNode) and expr_n.func == "Get" and len(expr_n.args) >= 2:
        a0 = expr_n.args[0]
        target_node: AstNode | None = None
        if isinstance(a0, CallNode) and a0.func == "Find_Child" and len(a0.args) == 2:
            cctx = get_const_ctx(sc_node, phase_res)
            parent_arg, child_arg = a0.args[0], a0.args[1]
            p_val = parent_arg.eval(cctx) if isinstance(parent_arg, CallNode) else (
                parent_arg.value if isinstance(parent_arg, LiteralNode) else (
                    parent_arg.name if isinstance(parent_arg, VarNode) else parent_arg.eval(cctx)
                )
            )
            c_name = str(
                child_arg.value if isinstance(child_arg, LiteralNode) else (
                    child_arg.name if isinstance(child_arg, VarNode) else child_arg.eval(cctx)
                )
            )
            if isinstance(p_val, AstNode):
                for ch_n in p_val.children:
                    if (
                        getattr(ch_n, "site_name", None) == c_name
                        or getattr(ch_n, "name", None) == c_name
                        or getattr(ch_n, "phase_name", None) == c_name
                    ):
                        target_node = ch_n
                        break
            if target_node is None and "Find_Child" in cctx.callbacks:
                cand_fc = cctx.callbacks["Find_Child"](p_val, c_name)
                if isinstance(cand_fc, AstNode):
                    target_node = cand_fc
            if target_node is None:
                try:
                    cand_ev = a0.eval(cctx)
                    if isinstance(cand_ev, AstNode):
                        target_node = cand_ev
                except Exception:
                    pass
            if target_node is None and isinstance(p_val, str):
                cur_s: AstNode | None = sc_node
                while cur_s is not None and target_node is None:
                    for ch_n in cur_s.children:
                        if getattr(ch_n, "name", None) == p_val or getattr(ch_n, "phase_name", None) == p_val or ch_n.node_type == p_val:
                            for sub_n in ch_n.children:
                                if getattr(sub_n, "site_name", None) == c_name or getattr(sub_n, "name", None) == c_name:
                                    target_node = sub_n
                                    break
                        if target_node is not None:
                            break
                    cur_s = cur_s.parent
        if target_node is not None and len(expr_n.args) == 2:
            f_arg = expr_n.args[1]
            f_name = str(f_arg.value) if isinstance(f_arg, LiteralNode) else (
                f_arg.name if isinstance(f_arg, VarNode) else ""
            )
            if f_name and f_name in target_node.node_params:
                np_v = target_node.node_params[f_name]
                if isinstance(np_v, ParamDef):
                    if np_v.expr is not None:
                        return ScopedExprNode(
                            _lower_scr_vm_expr(np_v.expr, np_v.owner_node or target_node, phase_res, get_const_ctx),
                            np_v.owner_node or target_node,
                            expr_n.source_file,
                            expr_n.source_line,
                        )
                    return ScopedExprNode(
                        VarNode(f_name, expr_n.source_file, expr_n.source_line),
                        target_node,
                        expr_n.source_file,
                        expr_n.source_line,
                    )
                if isinstance(np_v, (int, float)) and not isinstance(np_v, bool):
                    return LiteralNode(float(np_v), expr_n.source_file, expr_n.source_line)
            if f_name and f_name in target_node.attrs:
                av = target_node.attrs[f_name]
                if isinstance(av, (int, float)) and not isinstance(av, bool):
                    return LiteralNode(float(av), expr_n.source_file, expr_n.source_line)
        return expr_n
    if isinstance(expr_n, BinaryOpNode):
        l = _lower_scr_vm_expr(expr_n.left, sc_node, phase_res, get_const_ctx)
        r = _lower_scr_vm_expr(expr_n.right, sc_node, phase_res, get_const_ctx)
        if l is expr_n.left and r is expr_n.right:
            return expr_n
        return BinaryOpNode(expr_n.op, l, r, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, UnaryOpNode):
        inner = _lower_scr_vm_expr(expr_n.operand, sc_node, phase_res, get_const_ctx)
        if inner is expr_n.operand:
            return expr_n
        return UnaryOpNode(expr_n.op, inner, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, ScopedExprNode):
        sub_sc = expr_n.scope_node or sc_node
        inner = _lower_scr_vm_expr(expr_n.inner, sub_sc, phase_res, get_const_ctx)
        if inner is expr_n.inner:
            return expr_n
        return ScopedExprNode(inner, expr_n.scope_node, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, CallNode):
        new_args = [_lower_scr_vm_expr(a, sc_node, phase_res, get_const_ctx) for a in expr_n.args]
        if all(na is oa for na, oa in zip(new_args, expr_n.args)):
            return expr_n
        return CallNode(expr_n.func, new_args, expr_n.source_file, expr_n.source_line, expr_n.is_percent_concat)
    if isinstance(expr_n, AssignNode):
        v = _lower_scr_vm_expr(expr_n.value, sc_node, phase_res, get_const_ctx)
        return expr_n if v is expr_n.value else AssignNode(expr_n.name, expr_n.op, v, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, ReturnStmt):
        if expr_n.value is None:
            return expr_n
        v = _lower_scr_vm_expr(expr_n.value, sc_node, phase_res, get_const_ctx)
        return expr_n if v is expr_n.value else ReturnStmt(v, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, DefStmt):
        new_decls = [
            (nm, _lower_scr_vm_expr(ie, sc_node, phase_res, get_const_ctx) if ie is not None else None)
            for nm, ie in expr_n.declarations
        ]
        return DefStmt(new_decls, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, LocalFnStmt):
        uf = expr_n.fn_def
        nb = _lower_scr_vm_expr(uf.body, sc_node, phase_res, get_const_ctx)
        if nb is uf.body:
            return expr_n
        return LocalFnStmt(
            UserFunction(uf.name, list(uf.params), nb, uf.noinline, uf.source_file, uf.source_line),
            expr_n.source_file,
            expr_n.source_line,
        )
    if isinstance(expr_n, IfBlockStmt):
        n_br = [
            (_lower_scr_vm_expr(c, sc_node, phase_res, get_const_ctx), [_lower_scr_vm_expr(s, sc_node, phase_res, get_const_ctx) for s in bs])
            for c, bs in expr_n.branches
        ]
        n_el = [_lower_scr_vm_expr(s, sc_node, phase_res, get_const_ctx) for s in expr_n.else_stmts]
        return IfBlockStmt(n_br, n_el, expr_n.source_file, expr_n.source_line)
    if isinstance(expr_n, BlockExprNode):
        n_st = [_lower_scr_vm_expr(s, sc_node, phase_res, get_const_ctx) for s in expr_n.stmts]
        n_lf = {
            k: UserFunction(uf.name, list(uf.params), _lower_scr_vm_expr(uf.body, sc_node, phase_res, get_const_ctx), uf.noinline, uf.source_file, uf.source_line)
            for k, uf in expr_n.local_functions.items()
        }
        return BlockExprNode(n_st, n_lf, expr_n.source_file, expr_n.source_line, is_function_body=expr_n.is_function_body)
    return expr_n


def _eval_scr_jacobian_fast(
    *,
    runtimes: Sequence[_ScrPhaseRuntime],
    rt_offsets: Sequence[tuple[int, int]],
    m_tot: int,
    active_specs: Sequence[ActiveParamSpec],
    unrefined_specs: Sequence[ActiveParamSpec],
    doc: InpDocument,
    data_reg: DataRegistry,
    cell0: UnitCell,
    unpack_theta_fn: Callable[[np.ndarray], tuple[dict[int, float], dict[str, float]]],
    evaluate_rt_fn: Callable[..., Any],
    callbacks_map: Mapping[str, Any] | None,
    del_approx: float | None,
    param_rt_plan: Sequence[Sequence[Any]],
    th: np.ndarray,
    constants_cache: dict[int, float] | None = None,
    rng: Any = None,
    scalar_vm_cache: dict[tuple[int, int], Any] | None = None,
    active_maps: tuple[dict[int, int], dict[str, int]] | None = None,
) -> np.ndarray | None:
    native_solver = _get_native_solver_scr()
    if native_solver is None:
        return None

    p_cnt = len(active_specs)
    jac = np.zeros((m_tot, p_cnt), dtype=np.float64)
    base_evals = [evaluate_rt_fn(rt, th, callbacks=callbacks_map) for rt in runtimes]
    id_vals, extra_st = unpack_theta_fn(th)

    # Precompute FD steps per parameter
    steps = np.zeros(p_cnt, dtype=np.float64)
    for j, spec in enumerate(active_specs):
        h = max(float(spec.del_step), 1e-8 * max(1.0, abs(float(th[j]))))
        if del_approx is not None and del_approx > 0.0:
            h = float(del_approx) * max(1.0, abs(float(th[j])))
        step = h
        if math.isfinite(spec.max_val) and th[j] + step > spec.max_val:
            if not math.isfinite(spec.min_val) or th[j] - h >= spec.min_val:
                step = -h
            else:
                avail_hi = spec.max_val - th[j]
                avail_lo = th[j] - spec.min_val
                step = avail_hi if avail_hi >= avail_lo else -avail_lo
                if abs(step) < 1e-14:
                    step = 0.0
        steps[j] = step

    if active_maps is not None:
        active_id_to_idx, active_name_to_idx = active_maps
    else:
        active_id_to_idx = {}
        active_name_to_idx = {}
        for j, sp in enumerate(active_specs):
            if sp.param_def is not None:
                active_id_to_idx[int(sp.param_def.id)] = j
                if not sp.param_def.is_anonymous and not sp.param_def.is_local and sp.param_def.name:
                    active_name_to_idx[sp.param_def.name] = j
            elif sp.param_id is not None:
                active_id_to_idx[int(sp.param_id)] = j
            if sp.name and not sp.name.startswith("__anon_"):
                active_name_to_idx.setdefault(sp.name, j)

    vm_mod = get_native_vm()
    if scalar_vm_cache is None:
        scalar_vm_cache = {}
    const_ctx_cache: dict[int, Any] = {}

    def _get_const_ctx(sc_node: AstNode, phase_res: Mapping[str, float]) -> Any:
        sid = id(sc_node)
        cctx = const_ctx_cache.get(sid)
        if cctx is None:
            cctx = build_scoped_eval_context(
                doc,
                id_vals,
                name_overrides=extra_st or None,
                scope_node=sc_node,
                reserved=dict(phase_res),
                callbacks=dict(callbacks_map) if callbacks_map else None,
                eval_cache={},
                shared_eval_cache=True,
                constants_cache=constants_cache,
                rng=rng,
            )
            const_ctx_cache[sid] = cctx
        return cctx

    _scr_shared_ready_pids: set[int] = set()
    _scr_shared_derivs: dict[int, dict[int, float]] = {}
    _scr_shared_failed_cols: dict[int, set[int]] = {}
    _scr_shared_scope: AstNode | None = None

    def _eval_param_deriv_vm(
        pv: ParamDef,
        scope_node: AstNode,
        j: int,
        phase_res: Mapping[str, float],
    ) -> tuple[bool, float]:
        spec = active_specs[j]
        if pv.expr is None:
            if spec.param_def is not None and pv.id == spec.param_def.id:
                return True, 1.0
            if spec.param_id is not None and pv.id == int(spec.param_id):
                return True, 1.0
            if not pv.is_anonymous and not pv.is_local and spec.name and pv.name == spec.name:
                return True, 1.0
            return True, 0.0
        if scope_node is _scr_shared_scope and pv.id in _scr_shared_ready_pids:
            _fc_s = _scr_shared_failed_cols.get(pv.id)
            if _fc_s is not None and j in _fc_s:
                return False, 0.0
            _dm_s = _scr_shared_derivs.get(j)
            return True, (_dm_s.get(pv.id, 0.0) if _dm_s is not None else 0.0)
        if vm_mod is None:
            return False, 0.0
        ckey = (id(pv.expr), id(scope_node))
        comp = scalar_vm_cache.get(ckey)
        if comp is None and ckey not in scalar_vm_cache:
            eff_expr = _lower_scr_vm_expr(pv.expr, scope_node, phase_res, _get_const_ctx) if _scr_needs_vm_lowering(pv.expr) else pv.expr
            comp = compile_expr_to_vm(
                eff_expr,
                doc,
                scope_node=scope_node,
                mode="scalar",
                scalar_res_keys=frozenset(phase_res.keys()),
                active_id_to_idx=active_id_to_idx,
                active_name_to_idx=active_name_to_idx,
                allow_callbacks=False,
            )
            scalar_vm_cache[ckey] = comp
        if comp is None:
            return False, 0.0
        if j not in comp.dep_active_indices:
            return True, 0.0
        n_base = len(comp.base_prm_specs)
        base_prms = np.empty(n_base, dtype=np.float64)
        seed_slot = -1
        for slot, (pid, pname, allow_nm, init_v, act_i) in enumerate(comp.base_prm_specs):
            if act_i >= 0:
                base_prms[slot] = float(th[act_i])
                if act_i == j:
                    seed_slot = slot
            elif pid in id_vals:
                base_prms[slot] = float(id_vals[pid])
            elif allow_nm and pname in extra_st:
                base_prms[slot] = float(extra_st[pname])
            else:
                pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
                base_prms[slot] = float(pd.initial_value) if pd is not None else init_v
        if seed_slot < 0:
            return False, 0.0
        res_scalars = np.array([float(phase_res[k]) for _kd, k in comp.res_scalar_specs], dtype=np.float64)
        ok, _v, dx, ad_sing = vm_mod.eval_dual_scalar(comp.program, base_prms, seed_slot, res_scalars)
        if not ok or ad_sing or not math.isfinite(dx):
            return False, 0.0
        return True, float(dx)

    fd_fallback_jobs: list[tuple[int, int]] = []  # (j, r_idx)

    for r_idx, rt in enumerate(runtimes):
        lo_o, hi_o = rt_offsets[r_idx]
        ds = rt.dataset
        n_refl = int(ds.y_obs.size)
        if n_refl == 0:
            continue
        cell_b, sites_b, _occ_b, sc_b, fl_b, sf_b, ins_b, spks_b, _yc_b = base_evals[r_idx]
        rl_b = cell_b.reciprocal_lengths
        phase_res = {
            "Lam": rt.wavelength,
            "scale": float(sc_b),
            "a": float(cell_b.a),
            "b": float(cell_b.b),
            "c": float(cell_b.c),
            "al": float(cell_b.al),
            "be": float(cell_b.be),
            "ga": float(cell_b.ga),
            "Lpa": float(cell_b.a),
            "Lpb": float(cell_b.b),
            "Lpc": float(cell_b.c),
            "cell_volume": float(cell_b.volume),
            "A_star": float(rl_b[0]),
            "B_star": float(rl_b[1]),
            "C_star": float(rl_b[2]),
        }

        # Check if scale_pks references I_no_scale_pks and prepare VM program for scale_pks / chain rule
        spks_uses_i_no_sc = False
        spks_comp = None
        spks_chain_ready = False
        I_no_scale_pks: np.ndarray | None = None
        d_spks_dI: np.ndarray | None = None
        base_prms_sp: np.ndarray | None = None
        act_to_slot_sp: dict[int, int] = {}
        rs_sp: np.ndarray | None = None
        ra_sp: list[np.ndarray] | None = None
        sc_res_idx: int | None = None
        if rt.scale_pks_param is not None and rt.scale_pks_param.expr is not None:
            ref_vars_fn = getattr(rt.scale_pks_param.expr, "referenced_vars", None)
            if callable(ref_vars_fn) and "I_no_scale_pks" in ref_vars_fn(doc.functions):
                spks_uses_i_no_sc = True
                I_no_scale_pks = np.asarray(ds.m_obs, dtype=np.float64) * np.asarray(sf_b.F2, dtype=np.float64)

        has_spks_cols_planned = any(
            steps[j] != 0.0 and param_rt_plan[j][r_idx] == "scale_pks"
            for j in range(p_cnt)
        )
        if vm_mod is not None and (spks_uses_i_no_sc or has_spks_cols_planned) and rt.scale_pks_param is not None and rt.scale_pks_param.expr is not None:
            d_arr_sp = np.asarray(ds.d_spacing, dtype=np.float64)
            sin_arr_sp = np.where(
                d_arr_sp > 0.0,
                np.clip(rt.wavelength / (2.0 * np.maximum(d_arr_sp, 1e-12)), -1.0, 1.0),
                0.0,
            )
            th_arr_sp = np.arcsin(sin_arr_sp)
            arr_map_sp = {
                "H": ds.h.astype(np.float64),
                "K": ds.k.astype(np.float64),
                "L": ds.l.astype(np.float64),
                "M": ds.m_sg.astype(np.float64),
                "Mobs": ds.m_obs.astype(np.float64),
                "D_spacing": d_arr_sp,
                "Th": th_arr_sp,
                "Xo": 2.0 * np.degrees(th_arr_sp),
                "Yobs": ds.y_obs,
                "SigmaYobs": ds.sigma,
            }
            if I_no_scale_pks is not None:
                arr_map_sp["I_no_scale_pks"] = I_no_scale_pks
            _spks_cache_key = (-1 - r_idx, id(rt.scale_pks_param.expr))
            if scalar_vm_cache is not None and _spks_cache_key in scalar_vm_cache:
                spks_comp = scalar_vm_cache[_spks_cache_key]
            else:
                spks_comp = compile_expr_to_vm(
                    rt.scale_pks_param.expr,
                    doc,
                    scope_node=rt.scale_pks_param.owner_node or rt.str_node,
                    mode="vec",
                    array_keys=frozenset(arr_map_sp.keys()),
                    scalar_res_keys=frozenset(phase_res.keys()),
                    active_id_to_idx=active_id_to_idx,
                    active_name_to_idx=active_name_to_idx,
                    allow_callbacks=False,
                )
                if scalar_vm_cache is not None:
                    scalar_vm_cache[_spks_cache_key] = spks_comp
            if spks_comp is not None:
                n_base = len(spks_comp.base_prm_specs)
                base_prms_sp = np.empty(n_base, dtype=np.float64)
                for slot, (pid, pname, allow_nm, init_v, act_i) in enumerate(spks_comp.base_prm_specs):
                    if act_i >= 0:
                        base_prms_sp[slot] = float(th[act_i])
                        act_to_slot_sp[act_i] = slot
                    elif pid in id_vals:
                        base_prms_sp[slot] = float(id_vals[pid])
                    elif allow_nm and pname in extra_st:
                        base_prms_sp[slot] = float(extra_st[pname])
                    else:
                        pd = spks_comp.base_pdefs[slot] if slot < len(spks_comp.base_pdefs) else None
                        base_prms_sp[slot] = float(pd.initial_value) if pd is not None else init_v
                rs_sp = np.array([float(phase_res[k]) for _kd, k in spks_comp.res_scalar_specs], dtype=np.float64)
                ra_sp = [np.ascontiguousarray(arr_map_sp[k], dtype=np.float64) for _kd, k in spks_comp.res_array_specs]
                for idx_s, (_kd, k) in enumerate(spks_comp.res_scalar_specs):
                    if k == "scale":
                        sc_res_idx = idx_s
                        break
                if spks_uses_i_no_sc and I_no_scale_pks is not None:
                    i_arr_idx = None
                    for idx_a, (_kd, k) in enumerate(spks_comp.res_array_specs):
                        if k == "I_no_scale_pks":
                            i_arr_idx = idx_a
                            break
                    if i_arr_idx is not None:
                        h_I = np.maximum(1e-6 * np.abs(I_no_scale_pks), 1e-6)
                        ra_p = list(ra_sp)
                        ra_p[i_arr_idx] = np.ascontiguousarray(I_no_scale_pks + h_I, dtype=np.float64)
                        ra_m = list(ra_sp)
                        i_m = np.where(I_no_scale_pks >= h_I, I_no_scale_pks - h_I, I_no_scale_pks)
                        ra_m[i_arr_idx] = np.ascontiguousarray(i_m, dtype=np.float64)
                        out_p = np.empty(n_refl, dtype=np.float64)
                        out_m = np.empty(n_refl, dtype=np.float64)
                        ok_p = vm_mod.eval_batch(spks_comp.program, base_prms_sp, rs_sp, ra_p, n_refl, out_p, [])
                        ok_m = vm_mod.eval_batch(spks_comp.program, base_prms_sp, rs_sp, ra_m, n_refl, out_m, [])
                        if ok_p and ok_m and np.all(np.isfinite(out_p)) and np.all(np.isfinite(out_m)):
                            d_spks_dI = np.where(
                                I_no_scale_pks >= h_I,
                                (out_p - out_m) / (2.0 * h_I),
                                (out_p - np.asarray(spks_b, dtype=np.float64)) / h_I,
                            )
                            if np.all(np.isfinite(d_spks_dI)):
                                spks_chain_ready = True

        # Partition columns targeting this runtime
        site_cols: list[int] = []
        scale_cols: list[int] = []
        flack_cols: list[int] = []
        spks_cols: list[int] = []

        for j in range(p_cnt):
            if steps[j] == 0.0:
                continue
            act = param_rt_plan[j][r_idx]
            if act == "skip":
                continue
            if act == "full":
                fd_fallback_jobs.append((j, r_idx))
                continue
            if act == "scale":
                if spks_uses_i_no_sc and (not spks_chain_ready or (spks_comp is not None and j in spks_comp.dep_active_indices)):
                    fd_fallback_jobs.append((j, r_idx))
                else:
                    scale_cols.append(j)
            elif act == "flack":
                if spks_uses_i_no_sc and (not spks_chain_ready or (spks_comp is not None and j in spks_comp.dep_active_indices)):
                    fd_fallback_jobs.append((j, r_idx))
                else:
                    flack_cols.append(j)
            elif act == "scale_pks":
                spks_cols.append(j)
            elif isinstance(act, tuple) and act[0] == "sites":
                if spks_uses_i_no_sc and (not spks_chain_ready or (spks_comp is not None and j in spks_comp.dep_active_indices)):
                    fd_fallback_jobs.append((j, r_idx))
                elif len(act) > 2 and act[2] and rt.rigid_coord is None:
                    fd_fallback_jobs.append((j, r_idx))
                else:
                    site_cols.append(j)
            else:
                fd_fallback_jobs.append((j, r_idx))

        # Assemble scale/flack/sites via ONE compute_structure_factors_with_grad call
        need_sf_grad = bool(site_cols or flack_cols)
        grad_info: dict[str, Any] | None = None
        if need_sf_grad:
            res_g = compute_structure_factors_with_grad(
                ds.hkl_table,
                sites_b,
                cell_b,
                rt.sg,
                radiation=rt.radiation,
                wavelength=rt.wavelength,
                data_reg=data_reg,
                flack=fl_b,
                no_f11=rt.no_f11,
                nine_param=rt.nine_param,
                use_tube_dispersion=rt.use_tube_dispersion,
                atom_overrides=rt.atom_overrides,
                ignore_friedel_differences=ds.ignore_friedel_differences,
                symmetrize_adp=True,
                site_tol=rt.site_tol,
            )
            if res_g is None:
                for j in site_cols + flack_cols:
                    fd_fallback_jobs.append((j, r_idx))
                site_cols.clear()
                flack_cols.clear()
            else:
                _sf_g, grad_info = res_g

        sn_list = [ch for ch in rt.str_node.children if isinstance(ch, SiteNode)]
        # Match sites_b positions to SiteNode indices (handles duplicate site labels like 'site C ...')
        sn_to_sm_pos: dict[int, int] = {}
        if len(sites_b) == len(sn_list) and all(sm.label == sn.site_name for sm, sn in zip(sites_b, sn_list)):
            sn_to_sm_pos = {i: i for i in range(len(sn_list))}
        else:
            from collections import deque
            _sn_q_by_name: dict[str, deque[int]] = {}
            for _i_sn, _sn_v in enumerate(sn_list):
                _sn_q_by_name.setdefault(_sn_v.site_name, deque()).append(_i_sn)
            for pos, sm in enumerate(sites_b):
                q_sn = _sn_q_by_name.get(sm.label)
                if q_sn:
                    sn_to_sm_pos[q_sn.popleft()] = pos

        # Pre-check ADPs_Keep_PD clamping per site
        clamped_adp_sites: set[int] = set()
        adp_params_by_si: dict[int, dict[str, Any]] = {}
        if grad_info is not None:
            for si, pos in sn_to_sm_pos.items():
                sm = sites_b[pos]
                if sm.u6 is not None:
                    adp_p = adp_params_by_si.setdefault(si, _collect_site_adp_params(doc, rt.str_node, sn_list, si))
                    if _node_has_adps_keep_pd(rt.str_node, sn_list[si], adp_params=adp_p):  # type: ignore[arg-type]
                        min_eig = float(np.min(np.linalg.eigvalsh(u6_to_mat(sm.u6))))
                        if min_eig <= 1e-5 + 1e-7:
                            clamped_adp_sites.add(si)

        # Build compute_site_dF2_cols target lists for valid site_cols + flack_cols
        valid_dF2_global_cols: list[int] = []
        tgt_col: list[int] = []
        tgt_kind: list[int] = []
        tgt_site: list[int] = []
        tgt_comp: list[int] = []
        tgt_coeff: list[float] = []
        fd_mult_jobs: list[tuple[int, float, dict[int, list[float]]]] = []

        if grad_info is not None:
            _scr_shared_ready_pids.clear()
            _scr_shared_derivs.clear()
            _scr_shared_failed_cols.clear()
            _scr_shared_scope = None
            if vm_mod is not None and site_cols:
                from crystra.inp._vm_bridge import compile_shared_scalar_batch_to_vm

                _scr_res_fs = frozenset(phase_res.keys())
                _scr_skey: Any = ("_scr_shared_v1", id(rt.str_node), _scr_res_fs)
                _scr_centry = scalar_vm_cache.get(_scr_skey) if scalar_vm_cache is not None else None
                if _scr_centry is not None:
                    _scr_sb, _scr_orig_to_pid = _scr_centry
                else:
                    _seen_scr_pids: set[int] = set()
                    _scr_items: list[tuple[Any, Any]] = []
                    _scr_pids: list[int] = []

                    def _add_scr_pd(pd_v: Any) -> None:
                        if isinstance(pd_v, ParamDef) and pd_v.expr is not None:
                            pid_v = int(pd_v.id)
                            if pid_v not in _seen_scr_pids:
                                _seen_scr_pids.add(pid_v)
                                _scr_pids.append(pid_v)
                                eff_e = _lower_scr_vm_expr(pd_v.expr, rt.str_node, phase_res, _get_const_ctx) if _scr_needs_vm_lowering(pd_v.expr) else pd_v.expr
                                _scr_items.append((eff_e, rt.str_node))

                    for _si_s, _sn_s in enumerate(sn_list):
                        for _ak_s in ("x", "y", "z", "beq", "u11", "u22", "u33", "u12", "u13", "u23"):
                            _add_scr_pd(_sn_s.node_params.get(_ak_s))
                        for _sp_n_s, _op_s in _sn_s.occupancies:
                            _add_scr_pd(_op_s)
                    _scr_orig_to_pid = tuple(_scr_pids)
                    _scr_sb = (
                        compile_shared_scalar_batch_to_vm(
                            _scr_items,
                            doc,
                            scalar_res_keys=_scr_res_fs,
                            active_id_to_idx=active_id_to_idx,
                            active_name_to_idx=active_name_to_idx,
                            allow_callbacks=False,
                        )
                        if _scr_items
                        else None
                    )
                    if scalar_vm_cache is not None:
                        scalar_vm_cache[_scr_skey] = (_scr_sb, _scr_orig_to_pid)
                if _scr_sb is not None:
                    _scr_shared_scope = rt.str_node
                    for _orig_i in _scr_sb.orig_to_term:
                        _scr_shared_ready_pids.add(_scr_orig_to_pid[_orig_i])
                    _scr_site_set = set(site_cols)
                    _scr_union_dep = _scr_site_set.intersection(_scr_sb.union_dep_active)
                    if _scr_union_dep:
                        _n_base_scr = len(_scr_sb.base_prm_specs)
                        _base_prms_scr = np.empty(_n_base_scr, dtype=np.float64)
                        _slot_by_act_scr: dict[int, int] = {}
                        for _slot_s, (_pid_s, _pname_s, _allow_s, _init_s, _act_s) in enumerate(_scr_sb.base_prm_specs):
                            if _act_s >= 0:
                                _base_prms_scr[_slot_s] = float(th[_act_s])
                                _slot_by_act_scr[_act_s] = _slot_s
                            elif _pid_s in id_vals:
                                _base_prms_scr[_slot_s] = float(id_vals[_pid_s])
                            elif _allow_s and _pname_s in extra_st:
                                _base_prms_scr[_slot_s] = float(extra_st[_pname_s])
                            else:
                                _pd_s = _scr_sb.base_pdefs[_slot_s] if _slot_s < len(_scr_sb.base_pdefs) else None
                                _base_prms_scr[_slot_s] = float(_pd_s.initial_value) if _pd_s is not None else _init_s
                        _rs_scr = np.array([float(phase_res[k]) for _kd, k in _scr_sb.res_scalar_specs], dtype=np.float64)
                        _dep_terms_scr: dict[int, list[int]] = {}
                        for _t_i, _d_act_t in enumerate(_scr_sb.term_dep_active):
                            for _j_d in _d_act_t:
                                if _j_d in _scr_union_dep:
                                    _dep_terms_scr.setdefault(_j_d, []).append(_t_i)
                        _eval_multi_scr = getattr(vm_mod, "eval_dual_terms_shared_multi", None)
                        _sorted_j_d = sorted(_dep_terms_scr)
                        if _eval_multi_scr is not None and len(_sorted_j_d) > 1:
                            _seed_slots_s: list[int] = []
                            _term_offs_s: list[int] = [0]
                            _flat_t_s: list[int] = []
                            _flat_jd_s: list[int] = []
                            _flat_pid_s: list[int] = []
                            _seed_slices_s: list[tuple[int, int, list[int]]] = []
                            for _j_d in _sorted_j_d:
                                _t_list_s = _dep_terms_scr[_j_d]
                                _seed_s = _slot_by_act_scr.get(_j_d, -1)
                                if _seed_s < 0:
                                    for _t_i in _t_list_s:
                                        _pid_t = _scr_orig_to_pid[_scr_sb.term_to_orig[_t_i]]
                                        _scr_shared_failed_cols.setdefault(_pid_t, set()).add(_j_d)
                                    continue
                                _lo_s = len(_flat_t_s)
                                _seed_slots_s.append(_seed_s)
                                _flat_t_s.extend(_t_list_s)
                                _flat_jd_s.extend([_j_d] * len(_t_list_s))
                                _pids_t_s = [_scr_orig_to_pid[_scr_sb.term_to_orig[_t_i]] for _t_i in _t_list_s]
                                _flat_pid_s.extend(_pids_t_s)
                                _hi_s = len(_flat_t_s)
                                _term_offs_s.append(_hi_s)
                                _seed_slices_s.append((_lo_s, _hi_s, _pids_t_s))
                            if _seed_slots_s:
                                _n_fl_s = len(_flat_t_s)
                                _out_dx_s = np.empty(_n_fl_s, dtype=np.float64)
                                _out_ok_s = np.empty(_n_fl_s, dtype=np.int8)
                                _seed_ok_s = np.empty(len(_seed_slots_s), dtype=np.int8)
                                _ok_sc_m = _eval_multi_scr(
                                    _scr_sb.program,
                                    _scr_sb.pc_starts,
                                    _scr_sb.pc_ends,
                                    _scr_sb.max_locs,
                                    _base_prms_scr,
                                    np.asarray(_seed_slots_s, dtype=np.int32),
                                    np.asarray(_term_offs_s, dtype=np.int32),
                                    np.asarray(_flat_t_s, dtype=np.int32),
                                    _rs_scr,
                                    _out_dx_s,
                                    _out_ok_s,
                                    _seed_ok_s,
                                )
                                if not _ok_sc_m:
                                    for _, _, _pids_l in _seed_slices_s:
                                        for _pid_t in _pids_l:
                                            _scr_shared_ready_pids.discard(_pid_t)
                                else:
                                    for _si_m, (_lo_s, _hi_s, _pids_l) in enumerate(_seed_slices_s):
                                        if _seed_ok_s[_si_m] == 0:
                                            for _pid_t in _pids_l:
                                                _scr_shared_ready_pids.discard(_pid_t)
                                        else:
                                            for _k_res in range(_lo_s, _hi_s):
                                                _j_d = _flat_jd_s[_k_res]
                                                _pid_t = _flat_pid_s[_k_res]
                                                if _out_ok_s[_k_res] == 0:
                                                    _scr_shared_failed_cols.setdefault(_pid_t, set()).add(_j_d)
                                                else:
                                                    _dx_v = float(_out_dx_s[_k_res])
                                                    if _dx_v != 0.0:
                                                        _scr_shared_derivs.setdefault(_j_d, {})[_pid_t] = _dx_v
                        else:
                            for _j_d in _sorted_j_d:
                                _t_list_s = _dep_terms_scr[_j_d]
                                _seed_s = _slot_by_act_scr.get(_j_d, -1)
                                if _seed_s < 0:
                                    for _t_i in _t_list_s:
                                        _pid_t = _scr_orig_to_pid[_scr_sb.term_to_orig[_t_i]]
                                        _scr_shared_failed_cols.setdefault(_pid_t, set()).add(_j_d)
                                    continue
                                _t_idx_s = np.asarray(_t_list_s, dtype=np.int32)
                                _out_dx_s = np.empty(len(_t_list_s), dtype=np.float64)
                                _out_ok_s = np.empty(len(_t_list_s), dtype=np.int8)
                                _ok_sc_call = vm_mod.eval_dual_terms_shared(
                                    _scr_sb.program,
                                    _scr_sb.pc_starts,
                                    _scr_sb.pc_ends,
                                    _scr_sb.max_locs,
                                    _base_prms_scr,
                                    _seed_s,
                                    _t_idx_s,
                                    _rs_scr,
                                    _out_dx_s,
                                    _out_ok_s,
                                )
                                if not _ok_sc_call:
                                    for _t_i in _t_list_s:
                                        _pid_t = _scr_orig_to_pid[_scr_sb.term_to_orig[_t_i]]
                                        _scr_shared_ready_pids.discard(_pid_t)
                                    continue
                                _dm_j = _scr_shared_derivs.setdefault(_j_d, {})
                                for _k_res, _t_i in enumerate(_t_list_s):
                                    _pid_t = _scr_orig_to_pid[_scr_sb.term_to_orig[_t_i]]
                                    if _out_ok_s[_k_res] == 0:
                                        _scr_shared_failed_cols.setdefault(_pid_t, set()).add(_j_d)
                                    else:
                                        _dx_v = float(_out_dx_s[_k_res])
                                        if _dx_v != 0.0:
                                            _dm_j[_pid_t] = _dx_v

            site_to_sf_idx = grad_info["site_to_sf_idx"]
            sp_to_row = grad_info["sp_to_row"]

            for j in flack_cols:
                c_loc = len(valid_dF2_global_cols)
                valid_dF2_global_cols.append(j)
                tgt_col.append(c_loc)
                tgt_kind.append(3)
                tgt_site.append(0)
                tgt_comp.append(0)
                tgt_coeff.append(1.0)

            rigid_cand_cols: list[int] = [
                j_rc
                for j_rc in site_cols
                if len(param_rt_plan[j_rc][r_idx]) > 2 and param_rt_plan[j_rc][r_idx][2]
            ]
            rigid_fracs_scr: dict[str, np.ndarray] = {}
            rigid_jacs_scr: dict[str, np.ndarray] = {}
            rigid_j_to_cpos: dict[int, int] = {}
            if rt.rigid_coord is not None and rigid_cand_cols:
                rigid_j_to_cpos = {j_rc: cp_r for cp_r, j_rc in enumerate(rigid_cand_cols)}
                _r_ctx_scr = _get_const_ctx(rt.str_node, phase_res)
                rigid_fracs_scr, rigid_jacs_scr = rt.rigid_coord.evaluate_all_with_jacobian(
                    _r_ctx_scr,
                    param_specs=[active_specs[j_rc] for j_rc in rigid_cand_cols],
                    cell=cell_b,
                    doc=doc,
                )

            _sc_ready_here = (_scr_shared_scope is rt.str_node)
            for j in site_cols:
                _sp_j = active_specs[j]
                _sp_pid_j = int(_sp_j.param_def.id) if _sp_j.param_def is not None else (int(_sp_j.param_id) if _sp_j.param_id is not None else -1)
                _sp_nm_j = _sp_j.name if (_sp_j.name and not _sp_j.name.startswith("__anon_")) else ""
                _dm_j_fast = _scr_shared_derivs.get(j) if _sc_ready_here else None
                act = param_rt_plan[j][r_idx]
                affected_sites = list(act[1])
                r_cp = rigid_j_to_cpos.get(j, -1)
                if r_cp >= 0 and rigid_jacs_scr:
                    seen_s = set(affected_sites)
                    for si_r, sn_r in enumerate(sn_list):
                        if si_r in seen_s:
                            continue
                        rj_arr = rigid_jacs_scr.get(sn_r.site_name)
                        if rj_arr is not None and np.any(rj_arr[:, r_cp] != 0.0):
                            affected_sites.append(si_r)
                            seen_s.add(si_r)
                col_ok = True
                col_tgts: list[tuple[int, int, int, float]] = []
                mult_deltas: dict[int, list[float]] = {}
                for si in affected_sites:
                    if si not in sn_to_sm_pos:
                        col_ok = False
                        break
                    pos = sn_to_sm_pos[si]
                    sf_i = site_to_sf_idx[pos]
                    if sf_i < 0:
                        continue
                    sn = sn_list[si]
                    sm = sites_b[pos]

                    # Coordinates x, y, z (analytical rigid-body Jacobian or scalar site param)
                    if r_cp >= 0 and sn.site_name in rigid_fracs_scr:
                        rj_arr = rigid_jacs_scr.get(sn.site_name)
                        if rj_arr is not None:
                            for ax_i in range(3):
                                dv = float(rj_arr[ax_i, r_cp])
                                if dv != 0.0:
                                    if len(rt.sg.ops) > 1 and _is_special_coord_val_scr(float(sm.xyz[ax_i])):
                                        h_j = float(steps[j])
                                        xyz0 = list(sm.xyz)
                                        xyz_p = list(xyz0)
                                        xyz_n = list(xyz0)
                                        xyz_p[ax_i] += dv * h_j
                                        xyz_n[ax_i] -= dv * h_j
                                        m0 = constrain_site(rt.sg, tuple(xyz0), tol=rt.site_tol).multiplicity
                                        mp = constrain_site(rt.sg, tuple(xyz_p), tol=rt.site_tol).multiplicity
                                        mn = constrain_site(rt.sg, tuple(xyz_n), tol=rt.site_tol).multiplicity
                                        if mp != m0 or mn != m0:
                                            col_ok = False
                                            break
                                    col_tgts.append((0, sf_i, ax_i, dv))
                    else:
                        for ax_i, coord_k in enumerate(("x", "y", "z")):
                            pv = sn.node_params.get(coord_k)
                            if isinstance(pv, ParamDef):
                                if pv.expr is None:
                                    ok_d = True
                                    dv = 1.0 if (pv.id == _sp_pid_j or (not pv.is_anonymous and not pv.is_local and _sp_nm_j and pv.name == _sp_nm_j)) else 0.0
                                elif _sc_ready_here and pv.id in _scr_shared_ready_pids and pv.id not in _scr_shared_failed_cols:
                                    ok_d = True
                                    dv = _dm_j_fast.get(pv.id, 0.0) if _dm_j_fast is not None else 0.0
                                else:
                                    ok_d, dv = _eval_param_deriv_vm(pv, rt.str_node, j, phase_res)
                                if not ok_d:
                                    col_ok = False
                                    break
                                if dv != 0.0:
                                    # Check Wyckoff special position multiplicity stability
                                    if len(rt.sg.ops) > 1 and _is_special_coord_val_scr(float(sm.xyz[ax_i])):
                                        h_j = float(steps[j])
                                        xyz0 = list(sm.xyz)
                                        xyz_p = list(xyz0)
                                        xyz_n = list(xyz0)
                                        xyz_p[ax_i] += dv * h_j
                                        xyz_n[ax_i] -= dv * h_j
                                        m0 = constrain_site(rt.sg, tuple(xyz0), tol=rt.site_tol).multiplicity
                                        mp = constrain_site(rt.sg, tuple(xyz_p), tol=rt.site_tol).multiplicity
                                        mn = constrain_site(rt.sg, tuple(xyz_n), tol=rt.site_tol).multiplicity
                                        if mp != m0 or mn != m0:
                                            if sm.u6 is None and rt.occ_merge_coord is None:
                                                dvec = mult_deltas.setdefault(pos, [0.0, 0.0, 0.0])
                                                dvec[ax_i] += dv * h_j
                                                continue
                                            col_ok = False
                                            break
                                    col_tgts.append((0, sf_i, ax_i, dv))
                    if not col_ok:
                        break

                    # Thermal parameters: u6 or beq
                    if sm.u6 is not None:
                        adp_p = adp_params_by_si.setdefault(si, _collect_site_adp_params(doc, rt.str_node, sn_list, si))
                        for u_i, uk in enumerate(_ADP_KEYS):
                            pv = adp_p.get(uk)
                            if isinstance(pv, ParamDef):
                                if pv.expr is None:
                                    ok_d = True
                                    dv = 1.0 if (pv.id == _sp_pid_j or (not pv.is_anonymous and not pv.is_local and _sp_nm_j and pv.name == _sp_nm_j)) else 0.0
                                elif _sc_ready_here and pv.id in _scr_shared_ready_pids and pv.id not in _scr_shared_failed_cols:
                                    ok_d = True
                                    dv = _dm_j_fast.get(pv.id, 0.0) if _dm_j_fast is not None else 0.0
                                else:
                                    ok_d, dv = _eval_param_deriv_vm(pv, rt.str_node, j, phase_res)
                                if not ok_d:
                                    col_ok = False
                                    break
                                if dv != 0.0:
                                    if si in clamped_adp_sites:
                                        col_ok = False
                                        break
                                    col_tgts.append((2, sf_i, u_i, dv))
                    else:
                        pv = sn.node_params.get("beq")
                        if isinstance(pv, ParamDef):
                            if pv.expr is None:
                                ok_d = True
                                dv = 1.0 if (pv.id == _sp_pid_j or (not pv.is_anonymous and not pv.is_local and _sp_nm_j and pv.name == _sp_nm_j)) else 0.0
                            elif _sc_ready_here and pv.id in _scr_shared_ready_pids and pv.id not in _scr_shared_failed_cols:
                                ok_d = True
                                dv = _dm_j_fast.get(pv.id, 0.0) if _dm_j_fast is not None else 0.0
                            else:
                                ok_d, dv = _eval_param_deriv_vm(pv, rt.str_node, j, phase_res)
                            if not ok_d:
                                col_ok = False
                            elif dv != 0.0:
                                col_tgts.append((1, sf_i, 0, dv))
                    if not col_ok:
                        break

                    # Occupancies
                    for sp_i, (_sp_n, op) in enumerate(sn.occupancies):
                        if isinstance(op, ParamDef):
                            if op.expr is None:
                                ok_d = True
                                dv = 1.0 if (op.id == _sp_pid_j or (not op.is_anonymous and not op.is_local and _sp_nm_j and op.name == _sp_nm_j)) else 0.0
                            elif _sc_ready_here and op.id in _scr_shared_ready_pids and op.id not in _scr_shared_failed_cols:
                                ok_d = True
                                dv = _dm_j_fast.get(op.id, 0.0) if _dm_j_fast is not None else 0.0
                            else:
                                ok_d, dv = _eval_param_deriv_vm(op, rt.str_node, j, phase_res)
                            if not ok_d:
                                col_ok = False
                                break
                            if dv != 0.0:
                                sp_row = sp_to_row.get((pos, sp_i))
                                if sp_row is not None:
                                    col_tgts.append((4, sf_i, sp_row, dv))
                    if not col_ok:
                        break

                if not col_ok:
                    fd_fallback_jobs.append((j, r_idx))
                    continue
                if mult_deltas:
                    if col_tgts:
                        fd_fallback_jobs.append((j, r_idx))
                    else:
                        fd_mult_jobs.append((j, float(steps[j]), mult_deltas))
                    continue
                c_loc = len(valid_dF2_global_cols)
                valid_dF2_global_cols.append(j)
                for kd, sfi, cmpi, coeff in col_tgts:
                    tgt_col.append(c_loc)
                    tgt_kind.append(kd)
                    tgt_site.append(sfi)
                    tgt_comp.append(cmpi)
                    tgt_coeff.append(coeff)

        n_dF2_cols = len(valid_dF2_global_cols)
        dF2_cols_mat = np.zeros((n_dF2_cols, n_refl), dtype=np.float64)
        if n_dF2_cols > 0 and grad_info is not None and tgt_col:
            native_solver.compute_site_dF2_cols(
                n_dF2_cols,
                n_refl,
                grad_info["dF2_dxyz"],
                grad_info["dF2_dbeq"],
                grad_info["dF2_du6"],
                grad_info["dF2_dflack"],
                grad_info["A_sites"],
                grad_info["B_sites"],
                grad_info["A01"],
                grad_info["A11"],
                grad_info["B01"],
                grad_info["B11"],
                float(grad_info["flack"]),
                bool(grad_info["has_flack"]),
                bool(grad_info["ignore_friedel"]),
                grad_info["f_re_sp"],
                grad_info["f_im_sp"],
                np.asarray(tgt_col, dtype=np.int32),
                np.asarray(tgt_kind, dtype=np.int32),
                np.asarray(tgt_site, dtype=np.int32),
                np.asarray(tgt_comp, dtype=np.int32),
                np.asarray(tgt_coeff, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                dF2_cols_mat,
            )

        if fd_mult_jobs:
            from crystra.crystal.scattering import ScatteringFactorProvider
            from crystra.crystal.structure_factor import _validate_radiation_mode

            hkls_m = ds.hkl_table
            hkl_mat_m = np.ascontiguousarray(hkls_m.hkl_array, dtype=np.float64)
            s_vals_m = np.ascontiguousarray(hkls_m.s_values, dtype=np.float64)
            s2_vals_m = np.ascontiguousarray(s_vals_m * s_vals_m, dtype=np.float64)
            D_star_m = np.diag(np.array(cell_b.reciprocal_lengths, dtype=np.float64))
            q_cart_m = np.ascontiguousarray(hkl_mat_m @ D_star_m, dtype=np.float64)
            prov_m = ScatteringFactorProvider(data_reg=data_reg)
            rad_m = _validate_radiation_mode(rt.radiation, prov_m)
            sc_ent_m = getattr(rt, "_rt_sc_cache", None)
            sc_cache_m: dict[str, tuple[np.ndarray, np.ndarray]] = sc_ent_m[1] if sc_ent_m is not None else {}
            flack_m = float(fl_b) if fl_b is not None else None
            old_site_ab: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            mult_df2_rows: list[np.ndarray] = []
            for j_m, step_m, deltas_m in fd_mult_jobs:
                a01_p = sf_b.A01.copy()
                a11_p = sf_b.A11.copy()
                b01_p = sf_b.B01.copy()
                b11_p = sf_b.B11.copy()
                for pos_m, (dx_m, dy_m, dz_m) in deltas_m.items():
                    sm_m = sites_b[pos_m]
                    ab_old = old_site_ab.get(pos_m)
                    if ab_old is None:
                        ab_old = compute_site_sf_components(
                            sm_m,
                            hkl_mat=hkl_mat_m,
                            s_vals=s_vals_m,
                            s2_vals=s2_vals_m,
                            q_cart=q_cart_m,
                            sg=rt.sg,
                            provider=prov_m,
                            rad_mode=rad_m,
                            wavelength=rt.wavelength,
                            energies_ev=None,
                            scale_occ_f=1.0,
                            nine_param=rt.nine_param,
                            use_tube_dispersion=rt.use_tube_dispersion,
                            no_f11=rt.no_f11,
                            out_of_range_mode="zero",
                            atom_overrides=rt.atom_overrides,
                            site_tol=rt.site_tol,
                            symmetrize_adp=True,
                            scattering_cache=sc_cache_m,
                        )
                        old_site_ab[pos_m] = ab_old
                    sm_p = SiteModel(
                        xyz=(float(sm_m.xyz[0]) + dx_m, float(sm_m.xyz[1]) + dy_m, float(sm_m.xyz[2]) + dz_m),
                        occupancies=sm_m.occupancies,
                        beq=sm_m.beq,
                        u6=None,
                        label=sm_m.label,
                    )
                    ab_new = compute_site_sf_components(
                        sm_p,
                        hkl_mat=hkl_mat_m,
                        s_vals=s_vals_m,
                        s2_vals=s2_vals_m,
                        q_cart=q_cart_m,
                        sg=rt.sg,
                        provider=prov_m,
                        rad_mode=rad_m,
                        wavelength=rt.wavelength,
                        energies_ev=None,
                        scale_occ_f=1.0,
                        nine_param=rt.nine_param,
                        use_tube_dispersion=rt.use_tube_dispersion,
                        no_f11=rt.no_f11,
                        out_of_range_mode="zero",
                        atom_overrides=rt.atom_overrides,
                        site_tol=rt.site_tol,
                        symmetrize_adp=True,
                        scattering_cache=sc_cache_m,
                    )
                    a01_p += ab_new[0] - ab_old[0]
                    a11_p += ab_new[1] - ab_old[1]
                    b01_p += ab_new[2] - ab_old[2]
                    b11_p += ab_new[3] - ab_old[3]
                sf_p = assemble_sf_result(
                    a01_p,
                    a11_p,
                    b01_p,
                    b11_p,
                    flack_f=flack_m,
                    merge_friedel=hkls_m.merge_friedel,
                    ignore_friedel_differences=ds.ignore_friedel_differences,
                )
                mult_df2_rows.append((sf_p.F2 - sf_b.F2) / step_m)
                valid_dF2_global_cols.append(j_m)
            if mult_df2_rows:
                mult_mat = np.ascontiguousarray(np.vstack(mult_df2_rows), dtype=np.float64)
                dF2_cols_mat = (
                    np.ascontiguousarray(np.vstack([dF2_cols_mat, mult_mat]), dtype=np.float64)
                    if dF2_cols_mat.shape[0] > 0
                    else mult_mat
                )

        # Evaluate Tier-2 Dual VM for scale_pks columns
        valid_spks_cols: list[int] = []
        d_spks_cols_mat = np.zeros((0, n_refl), dtype=np.float64)
        if spks_cols and rt.scale_pks_param is not None and rt.scale_pks_param.expr is not None:
            if vm_mod is None or spks_comp is None or base_prms_sp is None or rs_sp is None or ra_sp is None:
                for j in spks_cols:
                    fd_fallback_jobs.append((j, r_idx))
            else:
                q_slots: list[int] = []
                q_j_cols: list[int] = []
                for j in spks_cols:
                    if j in act_to_slot_sp:
                        q_slots.append(act_to_slot_sp[j])
                        q_j_cols.append(j)
                    elif j not in spks_comp.dep_active_indices:
                        pass  # derivative is 0
                    else:
                        fd_fallback_jobs.append((j, r_idx))
                if q_slots:
                    _vals_sp, dxs_sp, ok_sp = native_solver.eval_vm_dual_array_multi(
                        spks_comp.program,
                        base_prms_sp,
                        rs_sp,
                        ra_sp,
                        np.asarray(q_slots, dtype=np.int32),
                        n_refl,
                    )
                    keep_rows: list[int] = []
                    for qi, j in enumerate(q_j_cols):
                        if ok_sp[qi] != 0:
                            valid_spks_cols.append(j)
                            keep_rows.append(qi)
                        else:
                            fd_fallback_jobs.append((j, r_idx))
                    if keep_rows:
                        d_spks_cols_mat = np.ascontiguousarray(dxs_sp[keep_rows], dtype=np.float64)

        # Scatter all Tier-1/2 columns for rt in C++
        asm_cols: list[int] = []
        asm_kinds: list[int] = []
        asm_subidx: list[int] = []
        asm_scalar: list[float] = []
        for si_c, j in enumerate(valid_dF2_global_cols):
            asm_cols.append(j)
            asm_kinds.append(0)
            asm_subidx.append(si_c)
            asm_scalar.append(0.0)
        if spks_uses_i_no_sc and spks_chain_ready and scale_cols:
            assert I_no_scale_pks is not None
            scale_ok = True
            d_spks_dsc = np.zeros(n_refl, dtype=np.float64)
            if sc_res_idx is not None and vm_mod is not None and spks_comp is not None and base_prms_sp is not None and rs_sp is not None and ra_sp is not None:
                h_sc = max(1e-6 * abs(float(sc_b)), 1e-6)
                rs_p = rs_sp.copy()
                rs_p[sc_res_idx] = float(sc_b) + h_sc
                rs_m = rs_sp.copy()
                sc_m = (float(sc_b) - h_sc) if float(sc_b) >= h_sc else float(sc_b)
                rs_m[sc_res_idx] = sc_m
                out_scp = np.empty(n_refl, dtype=np.float64)
                out_scm = np.empty(n_refl, dtype=np.float64)
                ok_scp = vm_mod.eval_batch(spks_comp.program, base_prms_sp, rs_p, ra_sp, n_refl, out_scp, [])
                ok_scm = vm_mod.eval_batch(spks_comp.program, base_prms_sp, rs_m, ra_sp, n_refl, out_scm, [])
                if ok_scp and ok_scm and np.all(np.isfinite(out_scp)) and np.all(np.isfinite(out_scm)):
                    if float(sc_b) >= h_sc:
                        d_spks_dsc = (out_scp - out_scm) / (2.0 * h_sc)
                    else:
                        d_spks_dsc = (out_scp - np.asarray(spks_b, dtype=np.float64)) / h_sc
                    if not np.all(np.isfinite(d_spks_dsc)):
                        scale_ok = False
                else:
                    scale_ok = False
            if scale_ok:
                col_vec_sc = -(np.asarray(spks_b, dtype=np.float64) + float(sc_b) * d_spks_dsc) * I_no_scale_pks
                for j in scale_cols:
                    jac[lo_o:hi_o, j] = col_vec_sc
            else:
                for j in scale_cols:
                    fd_fallback_jobs.append((j, r_idx))
        else:
            for j in scale_cols:
                asm_cols.append(j)
                asm_kinds.append(1)
                asm_subidx.append(0)
                asm_scalar.append(1.0)
        for sp_c, j in enumerate(valid_spks_cols):
            asm_cols.append(j)
            asm_kinds.append(2)
            asm_subidx.append(sp_c)
            asm_scalar.append(0.0)

        if asm_cols:
            spks_asm = (
                np.ascontiguousarray(np.asarray(spks_b, dtype=np.float64) + I_no_scale_pks * d_spks_dI, dtype=np.float64)
                if (spks_uses_i_no_sc and spks_chain_ready and I_no_scale_pks is not None and d_spks_dI is not None)
                else np.ascontiguousarray(spks_b, dtype=np.float64)
            )
            native_solver.scr_assemble_jacobian(
                n_refl,
                np.ascontiguousarray(ds.m_obs, dtype=np.float64),
                np.ascontiguousarray(sf_b.F2, dtype=np.float64),
                spks_asm,
                float(sc_b),
                np.asarray(asm_cols, dtype=np.int64),
                np.asarray(asm_kinds, dtype=np.int32),
                np.asarray(asm_subidx, dtype=np.int32),
                np.asarray(asm_scalar, dtype=np.float64),
                dF2_cols_mat,
                d_spks_cols_mat,
                int(lo_o),
                int(hi_o),
                jac,
            )

    # Group any remaining Tier-3 FD fallback jobs by column j so th_pert is prepared once per j
    if fd_fallback_jobs:
        by_col: dict[int, list[int]] = {}
        for j, r_idx in fd_fallback_jobs:
            by_col.setdefault(j, []).append(r_idx)
        for j, rt_list in by_col.items():
            step = float(steps[j])
            if step == 0.0:
                continue
            th_p = th.copy()
            th_p[j] += step
            for r_idx in rt_list:
                rt = runtimes[r_idx]
                lo_o, hi_o = rt_offsets[r_idx]
                yc_b = base_evals[r_idx][-1]
                yc_p = evaluate_rt_fn(rt, th_p, callbacks=callbacks_map)[-1]
                jac[lo_o:hi_o, j] = (yc_b - yc_p) / step

    return jac


class ScrJointBundle:
    """Adapter embedding `XddScrNode` runtimes inside a multi-pattern `RietveldModel` (`S4a`)."""

    def __init__(
        self,
        *,
        doc: InpDocument,
        data_reg: DataRegistry,
        runtimes: list[_ScrPhaseRuntime],
        active_specs: Sequence[ActiveParamSpec],
        unrefined_specs: Sequence[ActiveParamSpec],
    ) -> None:
        self.doc = doc
        self.data_reg = data_reg
        self.runtimes = runtimes
        self.active_specs = active_specs
        self.unrefined_specs = unrefined_specs
        self.y_obs_all = np.concatenate([rt.dataset.y_obs for rt in runtimes]) if runtimes else np.empty(0, dtype=np.float64)
        self.m_tot = int(self.y_obs_all.size)
        self.latest_theta = np.array([float(p.value) for p in active_specs], dtype=np.float64)
        self._constants_cache: dict[int, float] = {}
        self._shared_rng = random.Random(12345)
        self._scalar_vm_cache: VmCacheDict = VmCacheDict()
        register_vm_cache_dict(self._scalar_vm_cache)

        rt0 = runtimes[0]
        cell0 = _build_unit_cell_from_phase(
            rt0.str_node, doc, sg=rt0.sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=rt0.wavelength
        )
        assert cell0 is not None
        rl0 = cell0.reciprocal_lengths
        self.cell0 = cell0
        self.default_reserved: dict[str, float] = {
            "Lam": rt0.wavelength,
            "Lpa": float(cell0.a),
            "Lpb": float(cell0.b),
            "Lpc": float(cell0.c),
            "A_star": float(rl0[0]),
            "B_star": float(rl0[1]),
            "C_star": float(rl0[2]),
            "cell_volume": float(cell0.volume),
        }

        quot_cache: dict[str, Any] = {"key": None, "map": {}, "ctx": None}

        def _quot_cb(h_arg: Any, k_arg: Any, l_arg: Any) -> float:
            theta_cur = self.latest_theta
            t_key = theta_cur.tobytes()
            hv, kv, lv = int(round(float(h_arg))), int(round(float(k_arg))), int(round(float(l_arg)))
            if quot_cache["key"] != t_key:
                rt = self.runtimes[0]
                _c, _s, _o, _sc, flack_v, sf_full, _ins, _spks, _yc = self._evaluate_rt(rt, theta_cur, callbacks=None)
                qmap: dict[tuple[int, int, int], float] = {}
                ds = rt.dataset
                fl_use = float(flack_v) if flack_v is not None else 0.0
                for idx_r in range(ds.h.size):
                    q1_r = float(sf_full.Q1[idx_r])
                    q2_r = float(sf_full.Q2[idx_r])
                    qmap[(int(ds.h[idx_r]), int(ds.k[idx_r]), int(ds.l[idx_r]))] = (
                        float((1.0 - 2.0 * fl_use) * q2_r / q1_r) if abs(q1_r) > 1e-30 else 0.0
                    )
                quot_cache["key"] = t_key
                quot_cache["map"] = qmap
                quot_cache["ctx"] = (rt, _c, _s, _o, fl_use)
            qmap = quot_cache["map"]
            if (hv, kv, lv) in qmap:
                return qmap[(hv, kv, lv)]
            return 0.0

        self.callbacks_map: dict[str, Any] = {"QUOT": _quot_cb}

        # Map which active_specs can possibly affect each runtime (skip powder-only params!)
        self.rt_offsets: list[tuple[int, int]] = []
        off = 0
        for rt in runtimes:
            nr = int(rt.dataset.y_obs.size)
            self.rt_offsets.append((off, off + nr))
            off += nr

        def _expr_refs_spec(expr: Any, sp: ActiveParamSpec) -> bool:
            if expr is None:
                return False
            ref_ids = getattr(expr, "referenced_param_ids", None)
            if sp.param_def is not None and callable(ref_ids) and sp.param_def.id in ref_ids(doc.functions):
                return True
            if sp.name:
                ref_vars = getattr(expr, "referenced_vars", None)
                if callable(ref_vars) and sp.name in ref_vars(doc.functions):
                    return True
            return False

        self.param_rt_skip: list[list[bool]] = []
        for sp in active_specs:
            skips: list[bool] = []
            for rt in runtimes:
                if sp.param_def is not None and sp.param_def.owner_node is not None:
                    own = sp.param_def.owner_node
                    cur_a: AstNode | None = own
                    in_rt = False
                    while cur_a is not None:
                        if cur_a is rt.scr_node or cur_a is rt.str_node:
                            in_rt = True
                            break
                        cur_a = cur_a.parent
                    if not in_rt and (
                        sp.param_def.is_local
                        or own is doc.root
                        or own.node_type in ("xdd", "xdd_scr", "str", "hkl_Is", "d_Is", "xo_Is")
                    ):
                        rt_dep_pids, rt_dep_names = _collect_scr_rt_dep_refs(doc, rt)
                        ref_in = (
                            (sp.param_def.id in rt_dep_pids)
                            or (sp.name in rt_dep_names)
                            or (sp.param_def.name in rt_dep_names)
                        )
                        if not ref_in and rt.rigid_coord is not None:
                            ref_in = _param_touches_rigid(rt.rigid_coord, sp, doc)
                        skips.append(not ref_in)
                        continue
                elif sp.param_def is None and sp.scope_node is not None:
                    cur_sa: AstNode | None = sp.scope_node
                    in_rt_s = False
                    while cur_sa is not None:
                        if cur_sa is rt.scr_node or cur_sa is rt.str_node:
                            in_rt_s = True
                            break
                        cur_sa = cur_sa.parent
                    if not in_rt_s and sp.scope_node is not doc.root:
                        rt_dep_pids, rt_dep_names = _collect_scr_rt_dep_refs(doc, rt)
                        skips.append(sp.name not in rt_dep_names)
                        continue
                skips.append(False)
            self.param_rt_skip.append(skips)
        self.param_rt_plan = _build_scr_param_rt_plan(doc, active_specs, runtimes)
        self._last_rt_eval_th: np.ndarray | None = None
        self._last_rt_eval_cache: dict[int, Any] = {}

    def _unpack_theta(self, theta: np.ndarray) -> tuple[dict[int, float], dict[str, float]]:
        id_vals: dict[int, float] = {}
        extra_st: dict[str, float] = {}
        for p in self.unrefined_specs:
            if p.param_def is not None and p.param_def.expr is None:
                val = float(p.value)
                if p.param_id is not None:
                    id_vals[int(p.param_id)] = val
                elif p.name:
                    extra_st[p.name] = val
        for j, p in enumerate(self.active_specs):
            val = float(theta[j])
            if p.param_def is not None:
                p.param_def.initial_value = val
                id_vals[int(p.param_def.id)] = val
            elif p.param_id is not None:
                id_vals[int(p.param_id)] = val
            elif p.name:
                extra_st[p.name] = val
        return id_vals, extra_st

    def _evaluate_rt(
        self,
        rt: _ScrPhaseRuntime,
        theta: np.ndarray,
        *,
        callbacks: Mapping[str, Any] | None = None,
    ) -> tuple[UnitCell, tuple[SiteModel, ...], dict[int, float], float, float | None, StructureFactorResult, np.ndarray, np.ndarray, np.ndarray]:
        th_arr = np.asarray(theta, dtype=np.float64)
        _can_cache_rt = callbacks is self.callbacks_map and rt.occ_merge_coord is None
        if _can_cache_rt:
            if self._last_rt_eval_th is None or self._last_rt_eval_th.shape != th_arr.shape or not np.array_equal(self._last_rt_eval_th, th_arr):
                self._last_rt_eval_th = th_arr.copy()
                self._last_rt_eval_cache.clear()
            else:
                _hit_rt = self._last_rt_eval_cache.get(id(rt))
                if _hit_rt is not None:
                    return _hit_rt
        id_vals, extra_st = self._unpack_theta(th_arr)
        state_map: dict[str, Any] = dict(extra_st)
        for p in self.unrefined_specs:
            if p.param_def is not None and not p.param_def.is_anonymous and not p.param_def.is_local and p.param_def.expr is None:
                state_map[p.param_def.name] = float(p.value)
        for j, p in enumerate(self.active_specs):
            if p.param_def is not None and not p.param_def.is_anonymous and not p.param_def.is_local:
                state_map[p.param_def.name] = float(theta[j])
        state_map["Lam"] = rt.wavelength
        cell = _build_unit_cell_from_phase(rt.str_node, self.doc, sg=rt.sg, state=state_map, rs_mm=173.0, rp_mm=173.0, lam_a=rt.wavelength) or self.cell0
        rl = cell.reciprocal_lengths
        phase_res = {
            "Lam": rt.wavelength,
            "a": float(cell.a), "b": float(cell.b), "c": float(cell.c),
            "al": float(cell.al), "be": float(cell.be), "ga": float(cell.ga),
            "Lpa": float(cell.a), "Lpb": float(cell.b), "Lpc": float(cell.c),
            "cell_volume": float(cell.volume),
            "A_star": float(rl[0]), "B_star": float(rl[1]), "C_star": float(rl[2]),
        }
        site_state = dict(state_map)
        site_state.update(phase_res)
        raw_sites = list(
            _extract_site_models(
                rt.str_node,
                self.doc,
                state=site_state,
                cell=cell,
                rs_mm=173.0,
                rp_mm=173.0,
                lam_a=rt.wavelength,
                eval_cache={},
                callbacks=dict(callbacks) if callbacks else None,
                constants_cache=self._constants_cache,
                rng=self._shared_rng,
            )
        )
        site_nodes = [ch for ch in rt.str_node.children if isinstance(ch, SiteNode)]
        sn_by_name = {sn.site_name: i for i, sn in enumerate(site_nodes)}
        site_node_indices = [sn_by_name.get(sm.label, -1) for sm in raw_sites]
        if rt.rigid_coord is not None:
            r_ctx = build_scoped_eval_context(
                self.doc, id_vals, name_overrides=extra_st or None, scope_node=rt.str_node,
                reserved=phase_res, callbacks=dict(callbacks) if callbacks else None,
                eval_cache={}, shared_eval_cache=True,
                constants_cache=self._constants_cache, rng=self._shared_rng,
            )
            rpos = rt.rigid_coord.resolve_site_positions(r_ctx, cell=cell)
            raw_sites = [
                SiteModel(xyz=(float(rpos[sm.label][0]), float(rpos[sm.label][1]), float(rpos[sm.label][2])),
                          occupancies=sm.occupancies, beq=sm.beq, u6=sm.u6, label=sm.label)
                if sm.label in rpos else sm
                for sm in raw_sites
            ]
        merged_indices = rt.occ_merge_coord.merged_site_indices if rt.occ_merge_coord is not None else frozenset()
        _cs_cache = getattr(rt, "_constrain_site_cache", None)
        if _cs_cache is None:
            _cs_cache = {}
            setattr(rt, "_constrain_site_cache", _cs_cache)
        constrained_sites: list[SiteModel] = []
        for sm, s_idx in zip(raw_sites, site_node_indices):
            xyz_use = sm.xyz
            u6_use = sm.u6
            if s_idx not in merged_indices:
                xyz_use = _constrain_site_xyz_cached(_cs_cache, rt.sg, xyz_use, rt.site_tol)
            adp_params = _collect_site_adp_params(self.doc, rt.str_node, site_nodes, s_idx) if 0 <= s_idx < len(site_nodes) else {}
            if u6_use is None and adp_params:
                u6_use = tuple(
                    _eval_param_in_scope(adp_params[ak], self.doc, rt.str_node, id_vals, extra_st, reserved=phase_res, callbacks=callbacks, constants_cache=self._constants_cache, rng=self._shared_rng)
                    if ak in adp_params and adp_params[ak] is not None else 0.0
                    for ak in _ADP_KEYS
                )  # type: ignore[assignment]
            if u6_use is not None and 0 <= s_idx < len(site_nodes):
                snode = site_nodes[s_idx]
                if _node_has_adps_keep_pd(rt.str_node, snode, adp_params=adp_params):  # type: ignore[arg-type]
                    u6_use = tuple(float(v) for v in constrain_adp_pd(rt.sg, xyz_use, u6_use, min_eig=1e-5, tol=rt.site_tol))  # type: ignore[assignment]
                elif len(rt.sg.ops) > 2 or (len(rt.sg.ops) == 2 and not rt.sg.is_centrosymmetric):
                    adp_res = constrain_adp(rt.sg, xyz_use, u6=u6_use, tol=rt.site_tol)
                    if adp_res.u6_projected is not None:
                        u6_use = tuple(float(v) for v in adp_res.u6_projected)  # type: ignore[assignment]
            constrained_sites.append(SiteModel(xyz=xyz_use, occupancies=sm.occupancies, beq=sm.beq, u6=u6_use, label=sm.label))
        occ_by_site: dict[int, float] = {}
        if rt.occ_merge_coord is not None:
            coords_arr = np.zeros((len(site_nodes), 3), dtype=np.float64)
            for sm, s_idx in zip(constrained_sites, site_node_indices):
                if 0 <= s_idx < len(site_nodes):
                    coords_arr[s_idx] = np.asarray(sm.xyz, dtype=np.float64)
            occ_ctx = build_scoped_eval_context(self.doc, id_vals, name_overrides=extra_st or None, scope_node=rt.str_node, reserved=phase_res, callbacks=dict(callbacks) if callbacks else None, eval_cache={}, shared_eval_cache=True, constants_cache=self._constants_cache, rng=self._shared_rng)
            occ_by_site = rt.occ_merge_coord.compute_occupancies(cell, coords_arr, eval_ctx=occ_ctx)
        scale_p = rt.str_node.node_params.get("scale")
        scale_val = _eval_param_in_scope(scale_p, self.doc, rt.str_node, id_vals, extra_st, reserved=phase_res, callbacks=callbacks, default=1.0, constants_cache=self._constants_cache, rng=self._shared_rng) if isinstance(scale_p, ParamDef) else 1.0
        flack_p = _find_param_in_chain([rt.str_node], "Flack")
        flack_val = _eval_param_in_scope(flack_p, self.doc, rt.str_node, id_vals, extra_st, reserved=phase_res, callbacks=callbacks, constants_cache=self._constants_cache, rng=self._shared_rng) if flack_p is not None else None
        ds = rt.dataset
        sf_res = compute_structure_factors(
            ds.hkl_table, constrained_sites, cell, rt.sg, radiation=rt.radiation, wavelength=rt.wavelength,
            data_reg=self.data_reg, flack=flack_val, no_f11=rt.no_f11, nine_param=rt.nine_param,
            use_tube_dispersion=rt.use_tube_dispersion, atom_overrides=rt.atom_overrides,
            ignore_friedel_differences=ds.ignore_friedel_differences, site_tol=rt.site_tol,
        )
        i_no_scale = scale_val * ds.m_obs.astype(np.float64) * sf_res.F2
        spks_arr = np.ones(ds.h.size, dtype=np.float64)
        if rt.scale_pks_param is not None and rt.scale_pks_param.expr is not None:
            d_arr_sp = np.asarray(ds.d_spacing, dtype=np.float64)
            th_arr_sp = np.arcsin(np.where(d_arr_sp > 0.0, np.clip(rt.wavelength / (2.0 * np.maximum(d_arr_sp, 1e-12)), -1.0, 1.0), 0.0))
            sp_res = eval_expr_vectorized(
                rt.scale_pks_param.expr, self.doc, scope_node=rt.scale_pks_param.owner_node or rt.str_node, state=id_vals,
                array_vars={"H": ds.h.astype(np.float64), "K": ds.k.astype(np.float64), "L": ds.l.astype(np.float64),
                            "M": ds.m_sg.astype(np.float64), "Mobs": ds.m_obs.astype(np.float64), "D_spacing": d_arr_sp,
                            "Th": th_arr_sp, "Xo": 2.0 * np.degrees(th_arr_sp), "I_no_scale_pks": i_no_scale,
                            "Yobs": ds.y_obs, "SigmaYobs": ds.sigma},
                scalar_reserved=phase_res, callbacks=callbacks,
            )
            if sp_res is not None:
                sp_np = np.asarray(sp_res, dtype=np.float64)
                if sp_np.shape == spks_arr.shape and np.all(np.isfinite(sp_np)):
                    spks_arr = sp_np
        y_calc = i_no_scale * spks_arr
        _res_rt = (cell, tuple(constrained_sites), occ_by_site, scale_val, flack_val, sf_res, i_no_scale, spks_arr, y_calc)
        if _can_cache_rt:
            self._last_rt_eval_cache[id(rt)] = _res_rt
        return _res_rt

    def eval_residuals(self, theta: np.ndarray) -> np.ndarray:
        self.latest_theta = np.asarray(theta, dtype=np.float64)
        parts = [rt.dataset.y_obs - self._evaluate_rt(rt, self.latest_theta, callbacks=self.callbacks_map)[-1] for rt in self.runtimes]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    def eval_weights_for_theta(self, theta: np.ndarray | None) -> np.ndarray:
        th_use = np.asarray(theta, dtype=np.float64) if theta is not None else self.latest_theta
        self.latest_theta = th_use
        id_vals, extra_st = self._unpack_theta(th_use)
        parts: list[np.ndarray] = []
        for rt in self.runtimes:
            ds = rt.dataset
            if rt.weighting_param is not None:
                if rt.weighting_param.expr is not None:
                    yc = self._evaluate_rt(rt, th_use, callbacks=self.callbacks_map)[-1]
                    vec_res = eval_expr_vectorized(
                        rt.weighting_param.expr, self.doc, scope_node=rt.weighting_param.owner_node or rt.scr_node,
                        state=id_vals, array_vars={"Yobs": ds.y_obs, "SigmaYobs": ds.sigma, "Ycalc": yc, "Xi": np.arange(ds.y_obs.size, dtype=np.float64)},
                        scalar_reserved=self.default_reserved, callbacks=self.callbacks_map,
                    )
                    if vec_res is not None:
                        wv = np.asarray(vec_res, dtype=np.float64)
                        parts.append(np.where(np.isfinite(wv) & (wv > 0.0), wv, 0.0))
                        continue
                    w_ctx = build_scoped_eval_context(self.doc, id_vals, name_overrides=extra_st or None, scope_node=rt.weighting_param.owner_node or rt.scr_node, reserved=dict(self.default_reserved), callbacks=dict(self.callbacks_map), eval_cache={}, shared_eval_cache=True, constants_cache=self._constants_cache, rng=self._shared_rng)
                    w_out = np.empty(ds.y_obs.size, dtype=np.float64)
                    for idx in range(ds.y_obs.size):
                        w_ctx.reserved["Yobs"] = float(ds.y_obs[idx])
                        w_ctx.reserved["SigmaYobs"] = float(ds.sigma[idx])
                        w_ctx.reserved["Ycalc"] = float(yc[idx])
                        w_ctx.reserved["Xi"] = float(idx)
                        val = float(rt.weighting_param.expr.eval_float(w_ctx))
                        w_out[idx] = val if (math.isfinite(val) and val > 0.0) else 0.0
                    parts.append(w_out)
                    continue
                wv_c = float(id_vals.get(rt.weighting_param.id, rt.weighting_param.initial_value))
                parts.append(np.full(ds.y_obs.size, wv_c if (math.isfinite(wv_c) and wv_c > 0.0) else 0.0, dtype=np.float64))
                continue
            sig = np.asarray(ds.sigma, dtype=np.float64)
            parts.append((1.0 / np.maximum(sig * sig, 1e-12)) if np.all(sig > 0.0) else (1.0 / np.maximum(np.abs(ds.y_obs), 1.0)))
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    def eval_jacobian_block(self, theta: np.ndarray, del_approx: float | None = None) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        p_cnt = len(self.active_specs)
        if self.m_tot == 0 or p_cnt == 0:
            return np.zeros((self.m_tot, p_cnt), dtype=np.float64)

        _scr_maps = getattr(self, "_active_idx_maps", None)
        if _scr_maps is None:
            _aid_s: dict[int, int] = {}
            _anm_s: dict[str, int] = {}
            for _j_s, _sp_s in enumerate(self.active_specs):
                if _sp_s.param_def is not None:
                    _aid_s[int(_sp_s.param_def.id)] = _j_s
                    if not _sp_s.param_def.is_anonymous and not _sp_s.param_def.is_local and _sp_s.param_def.name:
                        _anm_s[_sp_s.param_def.name] = _j_s
                elif _sp_s.param_id is not None:
                    _aid_s[int(_sp_s.param_id)] = _j_s
                if _sp_s.name and not _sp_s.name.startswith("__anon_"):
                    _anm_s.setdefault(_sp_s.name, _j_s)
            _scr_maps = (_aid_s, _anm_s)
            setattr(self, "_active_idx_maps", _scr_maps)
        fast_jac = _eval_scr_jacobian_fast(
            runtimes=self.runtimes,
            rt_offsets=self.rt_offsets,
            m_tot=self.m_tot,
            active_specs=self.active_specs,
            unrefined_specs=self.unrefined_specs,
            doc=self.doc,
            data_reg=self.data_reg,
            cell0=self.cell0,
            unpack_theta_fn=self._unpack_theta,
            evaluate_rt_fn=self._evaluate_rt,
            callbacks_map=self.callbacks_map,
            del_approx=del_approx,
            param_rt_plan=self.param_rt_plan,
            th=th,
            constants_cache=self._constants_cache,
            rng=self._shared_rng,
            scalar_vm_cache=self._scalar_vm_cache,
            active_maps=_scr_maps,
        )
        if fast_jac is not None:
            self._unpack_theta(th)
            self.latest_theta = th.copy()
            return fast_jac

        jac = np.zeros((self.m_tot, p_cnt), dtype=np.float64)
        base_yc = [self._evaluate_rt(rt, th, callbacks=self.callbacks_map)[-1] for rt in self.runtimes]
        for j, spec in enumerate(self.active_specs):
            skips = self.param_rt_skip[j]
            if all(skips):
                continue
            h = max(float(spec.del_step), 1e-8 * max(1.0, abs(float(th[j]))))
            if del_approx is not None and del_approx > 0.0:
                h = float(del_approx) * max(1.0, abs(float(th[j])))
            _is_spec_xyz = spec.keyword in ("x", "y", "z") and (
                abs(th[j]) <= 1e-12
                or abs(th[j] - 0.5) <= 1e-12
                or abs(th[j] - 0.25) <= 1e-12
                or abs(th[j] - 0.75) <= 1e-12
                or abs(th[j] - 1.0 / 3.0) <= 1e-12
                or abs(th[j] - 2.0 / 3.0) <= 1e-12
            )
            _can_central_scr = (
                (not _is_spec_xyz)
                and spec.keyword not in ("z_matrix", "rotate", "tx", "ty", "tz")
                and (not math.isfinite(spec.min_val) or th[j] - h >= spec.min_val)
                and (not math.isfinite(spec.max_val) or th[j] + h <= spec.max_val)
            )
            if _can_central_scr:
                th_p = th.copy()
                th_n = th.copy()
                th_p[j] += h
                th_n[j] -= h
                for r_idx, rt in enumerate(self.runtimes):
                    if skips[r_idx]:
                        continue
                    lo_o, hi_o = self.rt_offsets[r_idx]
                    yc_p = self._evaluate_rt(rt, th_p, callbacks=self.callbacks_map)[-1]
                    yc_n = self._evaluate_rt(rt, th_n, callbacks=self.callbacks_map)[-1]
                    jac[lo_o:hi_o, j] = (yc_n - yc_p) / (2.0 * h)
                continue
            step = h
            if math.isfinite(spec.max_val) and th[j] + step > spec.max_val:
                if not math.isfinite(spec.min_val) or th[j] - h >= spec.min_val:
                    step = -h
                else:
                    step = (spec.max_val - th[j]) if (spec.max_val - th[j]) >= (th[j] - spec.min_val) else -(th[j] - spec.min_val)
                    if abs(step) < 1e-14:
                        continue
            th_p = th.copy()
            th_p[j] += step
            for r_idx, rt in enumerate(self.runtimes):
                if skips[r_idx]:
                    continue
                lo_o, hi_o = self.rt_offsets[r_idx]
                yc_p = self._evaluate_rt(rt, th_p, callbacks=self.callbacks_map)[-1]
                jac[lo_o:hi_o, j] = (base_yc[r_idx] - yc_p) / step
        self._unpack_theta(th)
        self.latest_theta = th.copy()
        return jac

    def build_pattern_results(self, theta: np.ndarray) -> list[PatternResult]:
        self.latest_theta = np.asarray(theta, dtype=np.float64)
        w_all = self.eval_weights_for_theta(self.latest_theta)
        out: list[PatternResult] = []
        for r_idx, rt in enumerate(self.runtimes):
            lo_o, hi_o = self.rt_offsets[r_idx]
            ds = rt.dataset
            yc = self._evaluate_rt(rt, self.latest_theta, callbacks=self.callbacks_map)[-1]
            yd = ds.y_obs - yc
            w_rt = w_all[lo_o:hi_o]
            w_sum_y2 = float(np.sum(w_rt * ds.y_obs * ds.y_obs))
            chi2_rt = float(np.sum(w_rt * yd * yd))
            r_wp_rt = 100.0 * math.sqrt(chi2_rt / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            sum_abs_y = float(np.sum(np.abs(ds.y_obs)))
            r_p_rt = 100.0 * float(np.sum(np.abs(yd))) / sum_abs_y if sum_abs_y > 0.0 else 0.0
            dof = max(1, int(ds.y_obs.size) - len(self.active_specs))
            r_exp_rt = 100.0 * math.sqrt(float(dof) / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            gof_rt = math.sqrt(chi2_rt / float(dof)) if chi2_rt >= 0.0 else 0.0
            out.append(
                PatternResult(
                    xdd_idx=rt.xdd_idx,
                    filename=str(rt.scr_node.file_path or ""),
                    x=np.arange(ds.h.size, dtype=np.float64),
                    y_obs=ds.y_obs.copy(),
                    y_calc=yc.copy(),
                    y_diff=yd.copy(),
                    bkg=np.zeros(ds.h.size, dtype=np.float64),
                    sigma=ds.sigma.copy(),
                    weights=w_rt.copy(),
                    fit_mask=np.ones(ds.h.size, dtype=bool),
                    phase_curves={rt.global_phase_idx: yc.copy()},
                    hkl_ticks={rt.global_phase_idx: np.arange(ds.h.size, dtype=np.float64)},
                    cum_chi2=np.cumsum(w_rt * yd * yd),
                    r_wp=r_wp_rt,
                    r_p=r_p_rt,
                    r_exp=r_exp_rt,
                    gof=gof_rt,
                )
            )
        return out


def build_scr_joint_bundle(
    doc: InpDocument,
    scr_nodes: Sequence[XddScrNode],
    active_specs: Sequence[ActiveParamSpec],
    unrefined_specs: Sequence[ActiveParamSpec],
    *,
    xdd_idx_offset: int = 0,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
) -> ScrJointBundle | None:
    """Build a joint single-crystal evaluation bundle for powder+`xdd_scr` refinements (`S4a`)."""
    if not scr_nodes:
        return None
    reg = data_reg if data_reg is not None else get_default_registry()
    all_phase_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
    phase_to_global = {id(n): i for i, n in enumerate(all_phase_nodes)}
    init_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    runtimes: list[_ScrPhaseRuntime] = []
    for k_i, xscr in enumerate(scr_nodes):
        str_nodes = [ch for ch in xscr.children if isinstance(ch, StrNode) and not ch.is_dummy]
        if not str_nodes:
            continue
        snode = str_nodes[0]
        g_idx = phase_to_global.get(id(snode), len(runtimes))
        chain = [snode, xscr, doc.root]
        sg_sym = str(snode.space_group or snode.attrs.get("space_group") or doc.root.attrs.get("space_group") or "P1").strip()
        sg = SpaceGroup.from_symbol(sg_sym, data_reg=reg)
        lam_val = _resolve_xdd_scr_wavelength(doc, xscr, snode)
        radiation = "neutron" if _find_flag_in_chain(chain, "neutron_data") else "xray"
        fp_raw = str(xscr.file_path or "").strip()
        if not fp_raw:
            continue
        scr_path = _resolve_xdd_scr_path(fp_raw, base_dir)
        raw_data = _load_single_crystal_data(scr_path, xscr.data_format)
        cell_init = _build_unit_cell_from_phase(snode, doc, sg=sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=lam_val)
        if cell_init is None:
            continue
        no_merge_eq = bool(_find_flag_in_chain(chain, "dont_merge_equivalent_reflections"))
        no_merge_fr = bool(_find_flag_in_chain(chain, "dont_merge_Friedel_pairs"))
        ignore_fr = bool(_find_flag_in_chain(chain, "ignore_differences_in_Friedel_pairs"))
        i_err_raw = _find_param_in_chain(chain, "i_on_error_ratio_tolerance")
        i_err_tol = _eval_param_in_scope(i_err_raw, doc, snode, init_id_vals, {}, default=0.0) if i_err_raw is not None else None
        n_keep_raw = _find_param_in_chain(chain, "num_highest_I_values_to_keep")
        n_keep_val = int(round(_eval_param_in_scope(n_keep_raw, doc, snode, init_id_vals, {}, default=0.0))) if n_keep_raw is not None else None
        scr_corr = extract_corrections_from_ast(doc, phase_node=snode, xdd_node=xscr, state=None)
        dataset = SingleCrystalDataset.from_scr(
            raw_data, cell_init, sg, wavelength=lam_val,
            dont_merge_equivalent_reflections=no_merge_eq,
            dont_merge_friedel_pairs=no_merge_fr,
            ignore_differences_in_friedel_pairs=ignore_fr,
            i_on_error_ratio_tolerance=i_err_tol,
            num_highest_i_values_to_keep=n_keep_val,
            start_x=scr_corr.start_x,
            finish_x=scr_corr.finish_x,
            exclude_ranges=scr_corr.excludes,
        )
        rc = PhaseRigidCoordinator.from_str_node(snode, cell=cell_init, data_reg=reg, doc=doc)
        rigid_coord = rc if rc.has_rigid_bodies else None
        occ_coord = OccMergeCoordinator.from_str_node(snode, sg, doc=doc)
        spks_p = _find_param_in_chain(chain, "scale_pks")
        w_p = _find_param_in_chain(chain, "weighting")
        site_tol_raw = _find_param_in_chain(chain, "site_tol")
        site_tol = _eval_param_in_scope(site_tol_raw, doc, snode, init_id_vals, {}, default=1e-4) if site_tol_raw is not None else 1e-4
        atom_ov = _extract_atom_overrides(snode, doc, state=None)
        runtimes.append(
            _ScrPhaseRuntime(
                xdd_idx=xdd_idx_offset + k_i,
                global_phase_idx=g_idx,
                scr_node=xscr,
                str_node=snode,
                sg=sg,
                radiation=radiation,
                wavelength=lam_val,
                dataset=dataset,
                rigid_coord=rigid_coord,
                occ_merge_coord=occ_coord,
                no_f11=bool(_find_flag_in_chain(chain, "no_f11")),
                nine_param=bool(_find_flag_in_chain(chain, "nine_param")),
                use_tube_dispersion=bool(_find_flag_in_chain(chain, "use_tube_dispersion_coefficients")),
                atom_overrides=atom_ov,
                site_tol=site_tol,
                scale_pks_param=spks_p if isinstance(spks_p, ParamDef) else None,
                weighting_param=w_p if isinstance(w_p, ParamDef) else None,
            )
        )
    if not runtimes:
        return None
    return ScrJointBundle(
        doc=doc, data_reg=reg, runtimes=runtimes, active_specs=active_specs, unrefined_specs=unrefined_specs
    )


def handle_single_crystal(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler for ``xdd_scr`` single-crystal refinement."""
    engine = SingleCrystalEngine(data_reg=session_ctx.data_reg)
    sc_res = engine.run(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        mode=session_ctx.mode or "single_crystal",
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
    )
    return sc_res.refinement_result


register_mode("single_crystal", handle_single_crystal)


__all__ = [
    "SingleCrystalDataset",
    "SingleCrystalEngine",
    "SingleCrystalResult",
    "handle_single_crystal",
]
