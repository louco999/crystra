"""Laue (.hkl-lam), EDXRD (pk_xo + dynamic .nff energy), and Neutron TOF refinement engines (#20)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell, _canonical_hkl_key, _filter_systematic_absences
from crystra.crystal.io_formats import (
    PatternData,
    SingleCrystalData,
    parse_inline_xdd,
    read_scr,
    read_xdd,
)
from crystra.crystal.structure_factor import (
    SiteModel,
    StructureFactorResult,
    compute_structure_factors,
    compute_structure_factors_with_grad,
    u6_to_mat,
)
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_adp, constrain_adp_pd, constrain_site
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import AstNode, InpDocument, LamNode, ParamDef, SiteNode, StrNode, XddNode, XddScrNode
from crystra.inp.expr import CallNode, ExprNode, VarNode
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
    OptimizationProblem,
    SolverConfig,
    SolverError,
    build_scoped_eval_context,
)
from crystra.solver.restraints import PhaseStructureRef, RestraintSystem
from crystra.modules.single_crystal import (
    _build_phase_structure_ref,
    _sync_doc_params_from_solve_result,
)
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


@dataclass
class TofLaueEdxrdResult:
    """Unified result wrapper for Laue, EDXRD, and Neutron TOF refinements."""

    mode: str
    refinement_result: RefinementResult
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 1.0
    n_patterns: int = 0
    n_reflections: int = 0


_EXPR_REF_NAME_CACHE: dict[tuple[int, str], tuple[ExprNode, bool]] = {}


def _expr_references_name(expr: ExprNode | None, target: str) -> bool:
    if expr is None:
        return False
    ckey = (id(expr), target)
    hit = _EXPR_REF_NAME_CACHE.get(ckey)
    if hit is not None and hit[0] is expr:
        return hit[1]
    res = _expr_references_name_uncached(expr, target)
    if len(_EXPR_REF_NAME_CACHE) > 8192:
        _EXPR_REF_NAME_CACHE.clear()
    _EXPR_REF_NAME_CACHE[ckey] = (expr, res)
    return res


def _expr_references_name_uncached(expr: ExprNode | None, target: str) -> bool:
    if expr is None:
        return False
    if isinstance(expr, VarNode):
        return expr.name == target
    if isinstance(expr, CallNode):
        return any(_expr_references_name_uncached(a, target) for a in expr.args)
    for attr in ("left", "right", "operand", "inner", "cond", "true_expr", "false_expr"):
        sub = getattr(expr, attr, None)
        if isinstance(sub, ExprNode) and _expr_references_name_uncached(sub, target):
            return True
    stmts = getattr(expr, "stmts", None)
    if stmts:
        for st in stmts:
            if isinstance(st, ExprNode) and _expr_references_name_uncached(st, target):
                return True
    return False


def _resolve_file_path(raw_path: str, base_dir: Path | None) -> Path:
    p = Path(str(raw_path).strip())
    if not p.is_absolute() and base_dir is not None:
        return base_dir / p
    return p


def _parse_6col_hkl_lam(path: Path) -> SingleCrystalData:
    text = path.read_text(encoding="utf-8", errors="replace")
    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    fo2s: list[float] = []
    sigs: list[float] = []
    mults: list[int] = []
    lams: list[float] = []

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 6:
            raise ValueError(f"Laue .hkl-lam row requires 6 or 7 columns in {path}: {line!r}")
        h = int(toks[0])
        k = int(toks[1])
        l = int(toks[2])
        if h == 0 and k == 0 and l == 0:
            break
        f2 = float(toks[3])
        sig = float(toks[4])
        if len(toks) >= 7:
            batch = int(toks[5])
            lam = float(toks[6])
        else:
            batch = 1
            lam = float(toks[5])
        if not (math.isfinite(f2) and math.isfinite(sig) and math.isfinite(lam)):
            raise ValueError(f"Non-finite Laue .hkl-lam row in {path}: {line!r}")
        if lam <= 0.0:
            raise ValueError(f"Non-positive Laue wavelength {lam} in {path}.")
        hs.append(h)
        ks.append(k)
        ls.append(l)
        fo2s.append(f2)
        sigs.append(sig)
        mults.append(batch)
        lams.append(lam)

    if not hs:
        raise ValueError(f"No reflections found in Laue .hkl-lam file {path}.")

    return SingleCrystalData(
        h=np.asarray(hs, dtype=np.int64),
        k=np.asarray(ks, dtype=np.int64),
        l=np.asarray(ls, dtype=np.int64),
        fo2=np.asarray(fo2s, dtype=np.float64),
        sigma=np.asarray(sigs, dtype=np.float64),
        wavelength=np.asarray(lams, dtype=np.float64),
        mult=np.asarray(mults, dtype=np.int64),
        format_name="hkl_lam",
    )


def _load_laue_data(path: Path) -> SingleCrystalData:
    """Load and validate ``.hkl-lam`` Laue reflection data (7-col or 6-col fallback)."""
    if not path.is_file():
        raise FileNotFoundError(f"Laue .hkl-lam file not found: {path}")
    if not path.read_text(encoding="utf-8", errors="replace").strip():
        raise ValueError(f"Laue .hkl-lam file is empty: {path}")

    try:
        data = read_scr(path, fmt="hkl_lam")
    except ValueError as exc:
        if "requires 7 columns" in str(exc):
            data = _parse_6col_hkl_lam(path)
        else:
            raise

    if len(data.h) == 0:
        raise ValueError(f"Laue .hkl-lam file contains zero reflections: {path}")
    if data.wavelength is None:
        raise ValueError(f"Laue .hkl-lam file is missing per-reflection wavelengths: {path}")
    lam_arr = np.asarray(data.wavelength, dtype=np.float64)
    if lam_arr.shape != (len(data.h),) or np.any(~np.isfinite(lam_arr)) or np.any(lam_arr <= 0.0):
        raise ValueError(f"Laue .hkl-lam contains invalid or non-positive wavelengths: {path}")
    if np.any(~np.isfinite(data.fo2)) or np.any(~np.isfinite(data.sigma)):
        raise ValueError(f"Laue .hkl-lam contains non-finite Fo^2 or sigma values: {path}")
    return data


def _find_param_in_node_chain(nodes: Sequence[AstNode], key: str) -> ParamDef | None:
    for node in nodes:
        p = node.node_params.get(key)
        if isinstance(p, ParamDef):
            return p
        a = node.attrs.get(key)
        if isinstance(a, ParamDef):
            return a
    return None


def validate_tof_edxrd_doc(doc: InpDocument, base_dir: Path | None = None) -> None:
    """Validate Laue_Lam usage, TOF calibration ``difc != 0``, and non-negative TOF X-axis."""
    has_hkl_lam_scr = any(
        isinstance(n, XddScrNode)
        and (
            (n.data_format or "").lower() in ("hkl_lam", "laue")
            or str(n.file_path or "").strip().lower().endswith(".hkl-lam")
        )
        for n in doc.root.iter_subtree()
    )
    if not has_hkl_lam_scr:
        for p in doc.params.all_params:
            if _expr_references_name(p.expr, "Laue_Lam"):
                raise ValueError("Laue_Lam can only be used with a Laue (.hkl-lam) xdd_scr dataset.")
        for n in doc.root.iter_subtree():
            for p_raw in list(n.node_params.values()) + list(n.attrs.values()):
                if isinstance(p_raw, ParamDef) and _expr_references_name(p_raw.expr, "Laue_Lam"):
                    raise ValueError("Laue_Lam can only be used with a Laue (.hkl-lam) xdd_scr dataset.")

    eff_base = base_dir
    if eff_base is None and getattr(doc, "source_name", None) and not str(doc.source_name).startswith("<"):
        cand_p = Path(str(doc.source_name)).parent
        if cand_p.exists():
            eff_base = cand_p

    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    powder_xdds = [n for n in doc.xdds if isinstance(n, XddNode)]
    if not powder_xdds and not doc.xdds:
        powder_xdds = [doc.root] if isinstance(doc.root, AstNode) else []

    for xnode in powder_xdds:
        sub_nodes = [xnode, *xnode.children, doc.root]
        has_tof_cal = any(
            ("gui_tof_t0" in n.node_params or "gui_tof_t1" in n.node_params or "gui_tof_t0" in n.attrs or "gui_tof_t1" in n.attrs)
            for n in sub_nodes
        )
        is_neutron = bool(
            getattr(xnode, "is_neutron", False)
            or "neutron_data" in xnode.attrs
            or "neutron_data" in doc.root.attrs
        )
        pk_xo_p = _find_param_in_node_chain(sub_nodes, "pk_xo")
        has_zero_lam = any(
            isinstance(ch, LamNode)
            and any(
                isinstance(ln.get("lo"), ParamDef) and ln["lo"].expr is None and float(ln["lo"].initial_value) == 0.0
                for ln in ch.lines
            )
            for ch in xnode.children
        )
        is_tof = has_tof_cal or (is_neutron and pk_xo_p is not None and has_zero_lam)
        if not is_tof:
            continue

        # Check gui_tof_t1 (difc) != 0
        t1_p = _find_param_in_node_chain(sub_nodes, "gui_tof_t1")
        if t1_p is not None:
            res_t1 = {"X1": 1000.0, "X2": 10000.0, "Peak_Calculation_Step": 1.0, "D_spacing": 1.0}
            ctx_t1 = build_scoped_eval_context(
                doc, id_vals, scope_node=t1_p.owner_node or xnode, reserved=res_t1
            )
            t1_val = float(t1_p.expr.eval_float(ctx_t1)) if t1_p.expr is not None else float(t1_p.initial_value)
            if not math.isfinite(t1_val) or abs(t1_val) <= 1e-12:
                raise ValueError("TOF x-axis calibration difc (t1) must be non-zero.")

        # Check pk_xo varies with D_spacing
        if pk_xo_p is not None and pk_xo_p.expr is not None:
            ctx_1 = build_scoped_eval_context(
                doc,
                id_vals,
                scope_node=pk_xo_p.owner_node or xnode,
                reserved={"X1": 1000.0, "X2": 10000.0, "Peak_Calculation_Step": 1.0, "D_spacing": 1.0},
            )
            ctx_2 = build_scoped_eval_context(
                doc,
                id_vals,
                scope_node=pk_xo_p.owner_node or xnode,
                reserved={"X1": 1000.0, "X2": 10000.0, "Peak_Calculation_Step": 1.0, "D_spacing": 2.0},
            )
            xo_1 = float(pk_xo_p.expr.eval_float(ctx_1))
            xo_2 = float(pk_xo_p.expr.eval_float(ctx_2))
            if not (math.isfinite(xo_1) and math.isfinite(xo_2)) or abs(xo_2 - xo_1) <= 1e-12:
                raise ValueError("TOF calibration pk_xo has zero slope with respect to D_spacing (difc == 0).")

        # Check observed TOF x-axis for negative values
        if isinstance(xnode, XddNode) and (xnode.inline_data is not None or xnode.file_path is not None):
            pd: PatternData
            if xnode.inline_data is not None:
                pd = parse_inline_xdd(xnode.inline_data, fmt=xnode.data_format, range_idx=xnode.range_idx)
            else:
                assert xnode.file_path is not None
                fpath = _resolve_file_path(xnode.file_path, eff_base)
                pd = read_xdd(fpath, fmt=xnode.data_format, range_idx=xnode.range_idx)
            x_arr = np.asarray(pd.x, dtype=np.float64)
            if x_arr.size == 0 or np.any(~np.isfinite(x_arr)) or np.any(x_arr < 0.0):
                raise ValueError("TOF dataset X-axis contains invalid or negative time-of-flight values.")


class LaueEngine:
    """Refinement engine for multi-wavelength Laue ``.hkl-lam`` datasets."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        mode: str = "laue",
        on_iteration: Any = None,
        control_token: Any = None,
    ) -> TofLaueEdxrdResult:
        """Execute Laue refinement on all ``xdd_scr *.hkl-lam`` blocks in ``doc``."""
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        scr_nodes = [n for n in doc.xdds if isinstance(n, XddScrNode)]
        if not scr_nodes:
            scr_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, XddScrNode)]
        if not scr_nodes:
            raise SolverError("No xdd_scr blocks found for Laue refinement.")

        all_phase_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
        phase_to_global = {id(n): i for i, n in enumerate(all_phase_nodes)}
        init_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

        runtimes: list[dict[str, Any]] = []
        for x_idx, xscr in enumerate(scr_nodes):
            str_nodes = [ch for ch in xscr.children if isinstance(ch, StrNode) and not ch.is_dummy]
            if not str_nodes:
                raise SolverError(f"Laue xdd_scr block {xscr.file_path!r} contains no str phase.")
            snode = str_nodes[0]
            g_idx = phase_to_global.get(id(snode), len(runtimes))
            chain = [snode, xscr, doc.root]
            sg_sym = str(snode.space_group or snode.attrs.get("space_group") or doc.root.attrs.get("space_group") or "P1").strip()
            sg = SpaceGroup.from_symbol(sg_sym, data_reg=self.data_reg)
            radiation = "neutron" if _find_flag_in_chain(chain, "neutron_data") else "xray"

            fp_raw = str(xscr.file_path or "").strip()
            if not fp_raw:
                raise ValueError("Laue xdd_scr requires a non-empty .hkl-lam file path.")
            data = _load_laue_data(_resolve_file_path(fp_raw, base_dir))
            assert data.wavelength is not None
            lam_arr = np.asarray(data.wavelength, dtype=np.float64)

            cell_init = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=float(np.mean(lam_arr))
            )
            if cell_init is None:
                raise ValueError(f"Laue phase {snode.phase_name!r} requires valid unit cell parameters.")

            h_raw = np.asarray(data.h, dtype=np.int64)
            k_raw = np.asarray(data.k, dtype=np.int64)
            l_raw = np.asarray(data.l, dtype=np.int64)
            H_raw = np.column_stack([h_raw, k_raw, l_raw])
            H_allowed = _filter_systematic_absences(H_raw, sg)
            allowed_set = {(int(r[0]), int(r[1]), int(r[2])) for r in H_allowed}

            s1_groups: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
            for idx in range(h_raw.size):
                hkl = (int(h_raw[idx]), int(k_raw[idx]), int(l_raw[idx]))
                if hkl not in allowed_set:
                    continue
                s1_groups.setdefault(hkl, []).append(
                    (float(data.fo2[idx]), float(data.sigma[idx]), float(lam_arr[idx]))
                )
            if not s1_groups:
                raise ValueError(f"No Laue reflections remain after systematic absence filtering: {fp_raw}")

            hs: list[int] = []
            ks: list[int] = []
            ls: list[int] = []
            ys: list[float] = []
            sigs: list[float] = []
            lams: list[float] = []
            for (hv, kv, lv), items in s1_groups.items():
                n_it = float(len(items))
                hs.append(hv)
                ks.append(kv)
                ls.append(lv)
                ys.append(max(0.0, sum(it[0] for it in items) / n_it))
                sigs.append(sum(it[1] for it in items) / n_it)
                lams.append(sum(it[2] for it in items) / n_it)

            h_arr = np.asarray(hs, dtype=np.int64)
            k_arr = np.asarray(ks, dtype=np.int64)
            l_arr = np.asarray(ls, dtype=np.int64)
            y_arr = np.asarray(ys, dtype=np.float64)
            sig_arr = np.asarray(sigs, dtype=np.float64)
            lam_arr = np.asarray(lams, dtype=np.float64)
            d_arr = np.asarray(cell_init.d_spacing(h_arr, k_arr, l_arr), dtype=np.float64)

            # Laue-group multiplicities (Laue enforces dont_merge_equivalent_reflections & dont_merge_Friedel_pairs)
            rot_laue: dict[tuple[int, ...], np.ndarray] = {}
            for op in sg.ops:
                rt = op.R.T
                kp = tuple(int(v) for v in rt.ravel())
                if kp not in rot_laue:
                    rot_laue[kp] = rt
                rt_neg = -rt
                km = tuple(int(v) for v in rt_neg.ravel())
                if km not in rot_laue:
                    rot_laue[km] = rt_neg
            mats_laue = np.stack(list(rot_laue.values()), axis=0)
            m_sg = np.empty(h_arr.size, dtype=np.int64)
            eq_list: list[np.ndarray] = []
            for idx in range(h_arr.size):
                hv = np.array([h_arr[idx], k_arr[idx], l_arr[idx]], dtype=np.int64)
                orb = np.einsum("gij,j->gi", mats_laue, hv)
                uniq = sorted({(int(r[0]), int(r[1]), int(r[2])) for r in orb}, key=_canonical_hkl_key)
                m_sg[idx] = len(uniq)
                eq_list.append(np.asarray(uniq, dtype=np.int64))

            hkl_table = HklTable(
                h=h_arr,
                k=k_arr,
                l=l_arr,
                mult=m_sg,
                d_spacing=d_arr,
                is_centric=np.full(h_arr.size, bool(sg.is_centrosymmetric), dtype=bool),
                phase_angles=(None,) * h_arr.size,
                eq_hkls=tuple(eq_list),
                merge_friedel=False,
            )

            rc = PhaseRigidCoordinator.from_str_node(snode, cell=cell_init, data_reg=self.data_reg, doc=doc)
            occ_coord = OccMergeCoordinator.from_str_node(snode, sg, doc=doc)
            spks_p = _find_param_in_node_chain([snode, xscr, doc.root], "scale_pks")
            w_p = _find_param_in_node_chain([xscr, snode, doc.root], "weighting")
            atom_ov = _extract_atom_overrides(snode, doc, state=None)

            # Group by unique wavelength for X-ray anomalous dispersion speed
            lam_groups: dict[float, np.ndarray] = {}
            if radiation != "neutron":
                tmp_grp: dict[float, list[int]] = {}
                for idx in range(h_arr.size):
                    tmp_grp.setdefault(round(float(lam_arr[idx]), 7), []).append(idx)
                lam_groups = {lk: np.asarray(idxs, dtype=np.int64) for lk, idxs in tmp_grp.items()}

            runtimes.append(
                {
                    "xdd_idx": x_idx,
                    "global_phase_idx": g_idx,
                    "scr_node": xscr,
                    "str_node": snode,
                    "sg": sg,
                    "radiation": radiation,
                    "data": data,
                    "h": h_arr,
                    "k": k_arr,
                    "l": l_arr,
                    "y_obs": y_arr,
                    "sigma": sig_arr,
                    "lam_arr": lam_arr,
                    "m_sg": m_sg,
                    "hkl_table": hkl_table,
                    "lam_groups": lam_groups,
                    "rigid_coord": rc if rc.has_rigid_bodies else None,
                    "occ_merge_coord": occ_coord,
                    "no_f11": bool(_find_flag_in_chain(chain, "no_f11")),
                    "nine_param": bool(_find_flag_in_chain(chain, "nine_param")),
                    "use_tube_dispersion": bool(_find_flag_in_chain(chain, "use_tube_dispersion_coefficients")),
                    "atom_overrides": atom_ov,
                    "scale_pks_param": spks_p,
                    "weighting_param": w_p,
                    "site_tol": 1e-4,
                }
            )

        active_specs, unrefined_specs = safe_build_param_specs(doc, [])
        for rt in runtimes:
            if rt["rigid_coord"] is not None:
                rt["rigid_coord"].apply_start_value_overrides(active_specs, unrefined_specs)

        def _unpack_theta(theta: np.ndarray) -> tuple[dict[int, float], dict[str, float]]:
            id_vals: dict[int, float] = {}
            extra_st: dict[str, float] = {}
            for p in unrefined_specs:
                if p.param_def is not None and p.param_def.expr is not None:
                    continue
                val = float(p.value)
                if p.param_id is not None:
                    id_vals[int(p.param_id)] = val
                elif p.name:
                    extra_st[p.name] = val
            for j, p in enumerate(active_specs):
                val = float(theta[j])
                if p.param_def is not None:
                    p.param_def.initial_value = val
                    id_vals[int(p.param_def.id)] = val
                elif p.param_id is not None:
                    id_vals[int(p.param_id)] = val
                elif p.name:
                    extra_st[p.name] = val
            return id_vals, extra_st

        rt0 = runtimes[0]
        lam0_mean = float(np.mean(rt0["lam_arr"]))
        cell0 = _build_unit_cell_from_phase(
            rt0["str_node"], doc, sg=rt0["sg"], state=None, rs_mm=173.0, rp_mm=173.0, lam_a=lam0_mean
        )
        assert cell0 is not None
        rl0 = cell0.reciprocal_lengths
        default_reserved = {
            "Lam": lam0_mean,
            "Lpa": float(cell0.a),
            "Lpb": float(cell0.b),
            "Lpc": float(cell0.c),
            "A_star": float(rl0[0]),
            "B_star": float(rl0[1]),
            "C_star": float(rl0[2]),
            "cell_volume": float(cell0.volume),
        }

        def _eval_rt(
            rt: dict[str, Any],
            theta: np.ndarray,
        ) -> tuple[
            UnitCell,
            tuple[SiteModel, ...],
            float,
            StructureFactorResult,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]:
            id_vals, extra_st = _unpack_theta(theta)
            state_map: dict[str, Any] = dict(extra_st)
            for p in unrefined_specs:
                if p.param_def is not None and not p.param_def.is_anonymous and not p.param_def.is_local and p.param_def.expr is None:
                    state_map[p.param_def.name] = float(p.value)
            for j, p in enumerate(active_specs):
                if p.param_def is not None and not p.param_def.is_anonymous and not p.param_def.is_local:
                    state_map[p.param_def.name] = float(theta[j])
            lam_arr: np.ndarray = rt["lam_arr"]
            lam_mean = float(np.mean(lam_arr))
            state_map["Lam"] = lam_mean

            snode: StrNode = rt["str_node"]
            sg: SpaceGroup = rt["sg"]
            cell = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=state_map, rs_mm=173.0, rp_mm=173.0, lam_a=lam_mean
            ) or cell0
            d_arr = np.asarray(cell.d_spacing(rt["h"], rt["k"], rt["l"]), dtype=np.float64)
            rl = cell.reciprocal_lengths
            phase_res = {
                "Lam": lam_mean,
                "a": float(cell.a),
                "b": float(cell.b),
                "c": float(cell.c),
                "Lpa": float(cell.a),
                "Lpb": float(cell.b),
                "Lpc": float(cell.c),
                "al": float(cell.al),
                "be": float(cell.be),
                "ga": float(cell.ga),
                "cell_volume": float(cell.volume),
                "A_star": float(rl[0]),
                "B_star": float(rl[1]),
                "C_star": float(rl[2]),
            }

            raw_sites = list(
                _extract_site_models(
                    snode,
                    doc,
                    state=state_map,
                    cell=cell,
                    rs_mm=173.0,
                    rp_mm=173.0,
                    lam_a=lam_mean,
                )
            )
            site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
            sn_by_name = {sn.site_name: i for i, sn in enumerate(site_nodes)}
            site_node_indices = [sn_by_name.get(sm.label, -1) for sm in raw_sites]
            if rt["rigid_coord"] is not None:
                r_ctx = build_scoped_eval_context(
                    doc, id_vals, name_overrides=extra_st or None, scope_node=snode, reserved=phase_res
                )
                rpos = rt["rigid_coord"].resolve_site_positions(r_ctx, cell=cell)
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

            constrained_sites: list[SiteModel] = []
            for sm, s_idx in zip(raw_sites, site_node_indices):
                s_res = constrain_site(sg, sm.xyz, tol=rt["site_tol"])
                xyz_use = (
                    float(s_res.xyz_projected[0]),
                    float(s_res.xyz_projected[1]),
                    float(s_res.xyz_projected[2]),
                )
                u6_use = sm.u6
                adp_params = (
                    _collect_site_adp_params(doc, snode, site_nodes, s_idx)
                    if 0 <= s_idx < len(site_nodes)
                    else {}
                )
                if u6_use is None and adp_params:
                    u_vals: list[float] = []
                    for ak in _ADP_KEYS:
                        ap = adp_params.get(ak)
                        if ap is None:
                            u_vals.append(0.0)
                        elif ap.expr is not None:
                            u_ctx = build_scoped_eval_context(
                                doc, id_vals, name_overrides=extra_st or None, scope_node=snode, reserved=phase_res
                            )
                            u_vals.append(float(ap.expr.eval_float(u_ctx)))
                        else:
                            u_vals.append(float(id_vals.get(ap.id, ap.initial_value)))
                    u6_use = tuple(u_vals)  # type: ignore[assignment]
                if u6_use is not None and 0 <= s_idx < len(site_nodes):
                    sn_cur = site_nodes[s_idx]
                    if _node_has_adps_keep_pd(snode, sn_cur, adp_params=adp_params):  # type: ignore[arg-type]
                        u6_pd = constrain_adp_pd(sg, xyz_use, u6_use, min_eig=1e-5, tol=rt["site_tol"])
                        u6_use = tuple(float(v) for v in u6_pd)  # type: ignore[assignment]
                    else:
                        adp_res = constrain_adp(sg, xyz_use, u6=u6_use, tol=rt["site_tol"])
                        if adp_res.u6_projected is not None:
                            u6_use = tuple(float(v) for v in adp_res.u6_projected)  # type: ignore[assignment]
                constrained_sites.append(
                    SiteModel(xyz=xyz_use, occupancies=sm.occupancies, beq=sm.beq, u6=u6_use, label=sm.label)
                )

            scale_p = snode.node_params.get("scale")
            if isinstance(scale_p, ParamDef):
                if scale_p.expr is not None:
                    sc_ctx = build_scoped_eval_context(
                        doc, id_vals, name_overrides=extra_st or None, scope_node=snode, reserved=phase_res
                    )
                    scale_val = float(scale_p.expr.eval_float(sc_ctx))
                else:
                    scale_val = float(id_vals.get(scale_p.id, scale_p.initial_value))
            else:
                scale_val = 1.0

            hkl_tab = HklTable(
                h=rt["h"],
                k=rt["k"],
                l=rt["l"],
                mult=rt["m_sg"],
                d_spacing=d_arr,
                is_centric=rt["hkl_table"].is_centric,
                phase_angles=rt["hkl_table"].phase_angles,
                eq_hkls=rt["hkl_table"].eq_hkls,
                merge_friedel=False,
            )

            if rt["radiation"] == "neutron":
                sf_res = compute_structure_factors(
                    hkl_tab,
                    constrained_sites,
                    cell,
                    sg,
                    radiation="neutron",
                    wavelength=lam_mean,
                    data_reg=self.data_reg,
                    no_f11=rt["no_f11"],
                    nine_param=rt["nine_param"],
                    use_tube_dispersion=rt["use_tube_dispersion"],
                    atom_overrides=rt["atom_overrides"],
                    ignore_friedel_differences=False,
                    site_tol=rt["site_tol"],
                )
            else:
                n_r = rt["h"].size
                a01 = np.empty(n_r, dtype=np.float64)
                a11 = np.empty(n_r, dtype=np.float64)
                b01 = np.empty(n_r, dtype=np.float64)
                b11 = np.empty(n_r, dtype=np.float64)
                f_re = np.empty(n_r, dtype=np.float64)
                f_im = np.empty(n_r, dtype=np.float64)
                f2_arr = np.empty(n_r, dtype=np.float64)
                f2_p = np.empty(n_r, dtype=np.float64)
                f2_m = np.empty(n_r, dtype=np.float64)
                f2_mrg = np.empty(n_r, dtype=np.float64)
                q1_arr = np.empty(n_r, dtype=np.float64)
                q2_arr = np.empty(n_r, dtype=np.float64)
                ph_arr = np.empty(n_r, dtype=np.float64)
                for lam_u, idxs in rt["lam_groups"].items():
                    sub_tab = HklTable(
                        h=rt["h"][idxs],
                        k=rt["k"][idxs],
                        l=rt["l"][idxs],
                        mult=rt["m_sg"][idxs],
                        d_spacing=d_arr[idxs],
                        is_centric=hkl_tab.is_centric[idxs],
                        phase_angles=tuple(hkl_tab.phase_angles[int(i)] for i in idxs),
                        eq_hkls=tuple(hkl_tab.eq_hkls[int(i)] for i in idxs),
                        merge_friedel=False,
                    )
                    sub_sf = compute_structure_factors(
                        sub_tab,
                        constrained_sites,
                        cell,
                        sg,
                        radiation=rt["radiation"],
                        wavelength=float(lam_u),
                        data_reg=self.data_reg,
                        no_f11=rt["no_f11"],
                        nine_param=rt["nine_param"],
                        use_tube_dispersion=rt["use_tube_dispersion"],
                        atom_overrides=rt["atom_overrides"],
                        ignore_friedel_differences=False,
                        site_tol=rt["site_tol"],
                    )
                    a01[idxs] = sub_sf.A01
                    a11[idxs] = sub_sf.A11
                    b01[idxs] = sub_sf.B01
                    b11[idxs] = sub_sf.B11
                    f_re[idxs] = sub_sf.F_real
                    f_im[idxs] = sub_sf.F_imag
                    f2_arr[idxs] = sub_sf.F2
                    f2_p[idxs] = sub_sf.F2_plus
                    f2_m[idxs] = sub_sf.F2_minus
                    f2_mrg[idxs] = sub_sf.F2_merged
                    q1_arr[idxs] = sub_sf.Q1
                    q2_arr[idxs] = sub_sf.Q2
                    ph_arr[idxs] = sub_sf.phase_angles
                sf_res = StructureFactorResult(
                    A01=a01,
                    A11=a11,
                    B01=b01,
                    B11=b11,
                    F_real=f_re,
                    F_imag=f_im,
                    F2=f2_arr,
                    F2_plus=f2_p,
                    F2_minus=f2_m,
                    F2_merged=f2_mrg,
                    F2_flack=None,
                    Q1=q1_arr,
                    Q2=q2_arr,
                    phase_angles=ph_arr,
                )

            i_no_scale = scale_val * sf_res.F2
            spks_arr = np.ones(rt["h"].size, dtype=np.float64)
            spks_p: ParamDef | None = rt["scale_pks_param"]
            if spks_p is not None and spks_p.expr is not None:
                sp_ctx = build_scoped_eval_context(
                    doc,
                    id_vals,
                    name_overrides=extra_st or None,
                    scope_node=spks_p.owner_node or snode,
                    reserved=dict(phase_res),
                )
                for r_i in range(rt["h"].size):
                    d_v = float(d_arr[r_i])
                    lam_i = float(lam_arr[r_i])
                    s_th = min(1.0, max(-1.0, lam_i / (2.0 * d_v))) if d_v > 0.0 else 0.0
                    th_r = math.asin(s_th)
                    th2_d = 2.0 * math.degrees(th_r)
                    sp_ctx.reserved["H"] = float(rt["h"][r_i])
                    sp_ctx.reserved["K"] = float(rt["k"][r_i])
                    sp_ctx.reserved["L"] = float(rt["l"][r_i])
                    sp_ctx.reserved["M"] = float(rt["m_sg"][r_i])
                    sp_ctx.reserved["Mobs"] = 1.0
                    sp_ctx.reserved["D_spacing"] = d_v
                    sp_ctx.reserved["Th"] = th_r
                    sp_ctx.reserved["Xo"] = th2_d
                    sp_ctx.reserved["Lam"] = lam_i
                    sp_ctx.reserved["Laue_Lam"] = lam_i
                    sp_ctx.reserved["I_no_scale_pks"] = float(i_no_scale[r_i])
                    sp_ctx.reserved["Yobs"] = float(rt["y_obs"][r_i])
                    sp_ctx.reserved["SigmaYobs"] = float(rt["sigma"][r_i])
                    spks_arr[r_i] = float(spks_p.expr.eval_float(sp_ctx))

            y_calc = i_no_scale * spks_arr
            return cell, tuple(constrained_sites), scale_val, sf_res, i_no_scale, spks_arr, y_calc, d_arr, site_node_indices, hkl_tab

        y_obs_all = np.concatenate([rt["y_obs"] for rt in runtimes])

        def _eval_yobs() -> np.ndarray:
            return y_obs_all

        def _eval_residuals(theta: np.ndarray) -> np.ndarray:
            parts = [rt["y_obs"] - _eval_rt(rt, theta)[6] for rt in runtimes]
            return np.concatenate(parts)

        def _eval_jacobian(theta: np.ndarray) -> np.ndarray:
            th_arr = np.asarray(theta, dtype=np.float64)
            n_tot = int(y_obs_all.size)
            p_cnt = len(active_specs)
            jac = np.zeros((n_tot, p_cnt), dtype=np.float64)
            if n_tot == 0 or p_cnt == 0:
                return jac

            from crystra.solver.rietveld import _get_native_solver_rietveld, _collect_site_adp_params, _ADP_KEYS, _node_has_adps_keep_pd
            from crystra.solver.problem import _is_special_coord_val

            native_solver = _get_native_solver_rietveld()
            pdef_to_cols: dict[int, list[int]] = {}
            pname_to_cols: dict[str, list[int]] = {}
            for j, sp in enumerate(active_specs):
                if sp.param_def is not None:
                    pdef_to_cols.setdefault(int(sp.param_def.id), []).append(j)
                elif sp.param_id is not None:
                    pdef_to_cols.setdefault(int(sp.param_id), []).append(j)
                if sp.name:
                    pname_to_cols.setdefault(sp.name, []).append(j)

            def _direct_cols(pv: Any) -> list[int] | None:
                if not isinstance(pv, ParamDef):
                    return []
                if pv.expr is not None:
                    return None
                hits = pdef_to_cols.get(int(pv.id))
                if hits:
                    return hits
                if not pv.is_anonymous and not pv.is_local and pv.name:
                    nhits = pname_to_cols.get(pv.name)
                    if nhits:
                        return nhits
                return []

            row_off = 0
            for rt in runtimes:
                n_r = int(rt["y_obs"].size)
                row_lo, row_hi = row_off, row_off + n_r
                row_off = row_hi
                if n_r == 0:
                    continue
                rt_res = _eval_rt(rt, th_arr)
                cell, constrained_sites, scale_val, sf_res, i_no_scale, spks_arr, y_calc0, _d_arr, site_node_indices, hkl_tab = rt_res
                snode = rt["str_node"]
                sg = rt["sg"]
                site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]

                # Identify columns that affect cell / scale_pks / rigid bodies / unsupported exprs -> FD per runtime
                cell_param_cols: set[int] = set()
                for ck in ("a", "b", "c", "al", "be", "ga", "volume"):
                    cp = snode.node_params.get(ck)
                    if isinstance(cp, ParamDef):
                        if cp.expr is not None:
                            for rn in cp.expr.referenced_vars(doc.functions):
                                cell_param_cols.update(pname_to_cols.get(rn, ()))
                        else:
                            cell_param_cols.update(pdef_to_cols.get(int(cp.id), ()))
                spks_cols: set[int] = set()
                spks_p = rt["scale_pks_param"]
                if spks_p is not None and spks_p.expr is not None:
                    for rn in spks_p.expr.referenced_vars(doc.functions):
                        spks_cols.update(pname_to_cols.get(rn, ()))

                scale_cols: list[int] = []
                scale_p = snode.node_params.get("scale")
                if isinstance(scale_p, ParamDef) and scale_p.expr is None:
                    sc_hits = _direct_cols(scale_p)
                    if sc_hits:
                        scale_cols = [c for c in sc_hits if c not in cell_param_cols and c not in spks_cols]

                site_cand_cols: dict[int, list[tuple[int, int, int, float]]] = {}
                fd_cols_rt: set[int] = set(cell_param_cols) | set(spks_cols)
                sn_to_sm: dict[int, list[int]] = {}
                for sm_pos, s_idx in enumerate(site_node_indices):
                    if 0 <= s_idx < len(site_nodes):
                        sn_to_sm.setdefault(s_idx, []).append(sm_pos)

                clamped_adp_sites: set[int] = set()
                for s_idx, sm_list in sn_to_sm.items():
                    adp_d = _collect_site_adp_params(doc, snode, site_nodes, s_idx)
                    if adp_d:
                        for sm_pos in sm_list:
                            u6_v = constrained_sites[sm_pos].u6
                            if u6_v is not None and _node_has_adps_keep_pd(snode, site_nodes[s_idx], adp_params=adp_d):  # type: ignore[arg-type]
                                if float(np.min(np.linalg.eigvalsh(u6_to_mat(u6_v)))) <= 1e-5 + 1e-7:
                                    clamped_adp_sites.add(s_idx)
                                    break

                rigid_site_names: set[str] = set()
                if rt["rigid_coord"] is not None:
                    rigid_site_names = set(rt["rigid_coord"].bound_site_names())

                n_sg_ops = len(sg.ops)
                has_non_ident_rot = n_sg_ops > 1 and any(not np.allclose(op.R, np.eye(3), atol=1e-9) for op in sg.ops)

                # Inspect each active parameter targeting this phase or matching direct site params
                covered_direct: set[int] = set(scale_cols)
                for s_idx, sm_list in sn_to_sm.items():
                    sn = site_nodes[s_idx]
                    sm0 = constrained_sites[sm_list[0]]
                    adp_d = _collect_site_adp_params(doc, snode, site_nodes, s_idx)
                    spec_ax = (
                        (_is_special_coord_val(float(sm0.xyz[0])), _is_special_coord_val(float(sm0.xyz[1])), _is_special_coord_val(float(sm0.xyz[2])))
                        if has_non_ident_rot
                        else (False, False, False)
                    )
                    if sn.site_name in rigid_site_names:
                        for ck in ("x", "y", "z"):
                            pv = sn.node_params.get(ck)
                            cols_c = _direct_cols(pv)
                            if cols_c is None:
                                pass
                    else:
                        for ax_i, ck in enumerate(("x", "y", "z")):
                            pv = sn.node_params.get(ck)
                            cols_c = _direct_cols(pv)
                            if cols_c is None:
                                if isinstance(pv, ParamDef) and pv.expr is not None:
                                    for rn in pv.expr.referenced_vars(doc.functions):
                                        fd_cols_rt.update(pname_to_cols.get(rn, ()))
                            elif cols_c:
                                for c_j in cols_c:
                                    if spec_ax[ax_i] or c_j in fd_cols_rt:
                                        fd_cols_rt.add(c_j)
                                    else:
                                        covered_direct.add(c_j)
                                        for smp in sm_list:
                                            site_cand_cols.setdefault(c_j, []).append((0, smp, ax_i, 1.0))

                    if sm0.u6 is not None and adp_d:
                        for u_i, uk in enumerate(_ADP_KEYS):
                            pv = adp_d.get(uk)
                            cols_u = _direct_cols(pv)
                            if cols_u is None:
                                if isinstance(pv, ParamDef) and pv.expr is not None:
                                    for rn in pv.expr.referenced_vars(doc.functions):
                                        fd_cols_rt.update(pname_to_cols.get(rn, ()))
                            elif cols_u:
                                for c_j in cols_u:
                                    if s_idx in clamped_adp_sites or c_j in fd_cols_rt:
                                        fd_cols_rt.add(c_j)
                                    else:
                                        covered_direct.add(c_j)
                                        for smp in sm_list:
                                            site_cand_cols.setdefault(c_j, []).append((2, smp, u_i, 1.0))
                    else:
                        beq_p = sn.node_params.get("beq")
                        cols_b = _direct_cols(beq_p)
                        if cols_b is None:
                            if isinstance(beq_p, ParamDef) and beq_p.expr is not None:
                                for rn in beq_p.expr.referenced_vars(doc.functions):
                                    fd_cols_rt.update(pname_to_cols.get(rn, ()))
                        elif cols_b:
                            for c_j in cols_b:
                                if c_j in fd_cols_rt:
                                    fd_cols_rt.add(c_j)
                                else:
                                    covered_direct.add(c_j)
                                    for smp in sm_list:
                                        site_cand_cols.setdefault(c_j, []).append((1, smp, 0, 1.0))

                    occ_ps = [op_s if isinstance(op_s, ParamDef) else None for _snm, op_s in sn.occupancies]
                    if len(sm_list) == 1:
                        smp0 = sm_list[0]
                        for sp_i, op in enumerate(occ_ps):
                            cols_o = _direct_cols(op)
                            if cols_o is None:
                                if isinstance(op, ParamDef) and op.expr is not None:
                                    for rn in op.expr.referenced_vars(doc.functions):
                                        fd_cols_rt.update(pname_to_cols.get(rn, ()))
                            elif cols_o:
                                for c_j in cols_o:
                                    if c_j in fd_cols_rt:
                                        fd_cols_rt.add(c_j)
                                    else:
                                        covered_direct.add(c_j)
                                        site_cand_cols.setdefault(c_j, []).append((4, smp0, sp_i, 1.0))

                # Any remaining active column potentially touching this runtime -> FD
                for j_rem in range(p_cnt):
                    if j_rem not in covered_direct and j_rem not in site_cand_cols:
                        sp_r = active_specs[j_rem]
                        if sp_r.scope_node is snode or rt["rigid_coord"] is not None or sp_r.scope_node in (doc.root, rt["scr_node"]):
                            fd_cols_rt.add(j_rem)

                for c_sc in scale_cols:
                    if c_sc not in fd_cols_rt:
                        jac[row_lo:row_hi, c_sc] = -(sf_res.F2 * spks_arr)

                valid_site_cols = sorted(c_j for c_j in site_cand_cols if c_j not in fd_cols_rt)
                if valid_site_cols:
                    lam_mean = float(np.mean(rt["lam_arr"]))
                    lam_groups_grad = [(lam_mean, np.arange(n_r, dtype=np.intp))] if (rt["radiation"] == "neutron" or len(rt["lam_groups"]) <= 1) else list(rt["lam_groups"].items())
                    for lam_u, g_idxs in lam_groups_grad:
                        sub_hkl = hkl_tab if g_idxs.size == n_r else HklTable(
                            h=rt["h"][g_idxs], k=rt["k"][g_idxs], l=rt["l"][g_idxs],
                            mult=rt["m_sg"][g_idxs], d_spacing=_d_arr[g_idxs],
                            is_centric=hkl_tab.is_centric[g_idxs],
                            phase_angles=tuple(hkl_tab.phase_angles[int(i)] for i in g_idxs),
                            eq_hkls=tuple(hkl_tab.eq_hkls[int(i)] for i in g_idxs),
                            merge_friedel=False,
                        )
                        res_g = compute_structure_factors_with_grad(
                            sub_hkl,
                            constrained_sites,
                            cell,
                            sg,
                            radiation=rt["radiation"],
                            wavelength=float(lam_u),
                            data_reg=self.data_reg,
                            no_f11=rt["no_f11"],
                            nine_param=rt["nine_param"],
                            use_tube_dispersion=rt["use_tube_dispersion"],
                            atom_overrides=rt["atom_overrides"],
                            ignore_friedel_differences=False,
                            symmetrize_adp=True,
                            site_tol=rt["site_tol"],
                        )
                        if res_g is None:
                            fd_cols_rt.update(valid_site_cols)
                            break
                        _sfg, ginfo = res_g
                        sfi_map = ginfo["site_to_sf_idx"]
                        sp_row_map = ginfo["sp_to_row"]
                        tgt_col: list[int] = []
                        tgt_kind: list[int] = []
                        tgt_site: list[int] = []
                        tgt_comp: list[int] = []
                        tgt_coeff: list[float] = []
                        sub_ok = True
                        for c_pos, c_j in enumerate(valid_site_cols):
                            for kd, smp, cmpi, coeff in site_cand_cols[c_j]:
                                sfi = sfi_map[smp] if smp < len(sfi_map) else -1
                                if sfi < 0:
                                    continue
                                if kd == 4:
                                    sp_r_idx = sp_row_map.get((smp, cmpi))
                                    if sp_r_idx is None:
                                        sub_ok = False
                                        break
                                    cmp_use = sp_r_idx
                                else:
                                    cmp_use = cmpi
                                tgt_col.append(c_pos)
                                tgt_kind.append(kd)
                                tgt_site.append(sfi)
                                tgt_comp.append(cmp_use)
                                tgt_coeff.append(coeff)
                            if not sub_ok:
                                break
                        if not sub_ok:
                            fd_cols_rt.update(valid_site_cols)
                            break
                        n_sub = int(g_idxs.size)
                        r_sc = np.ascontiguousarray(scale_val * spks_arr[g_idxs], dtype=np.float64)
                        dI_sub = np.zeros((len(valid_site_cols), n_sub), dtype=np.float64)
                        if tgt_col:
                            if native_solver is not None and hasattr(native_solver, "compute_site_dF2_cols"):
                                native_solver.compute_site_dF2_cols(
                                    len(valid_site_cols), n_sub,
                                    ginfo["dF2_dxyz"], ginfo["dF2_dbeq"], ginfo["dF2_du6"], ginfo["dF2_dflack"],
                                    ginfo["A_sites"], ginfo["B_sites"],
                                    ginfo["A01"], ginfo["A11"], ginfo["B01"], ginfo["B11"],
                                    float(ginfo["flack"]), bool(ginfo["has_flack"]), bool(ginfo["ignore_friedel"]),
                                    ginfo["f_re_sp"], ginfo["f_im_sp"],
                                    np.asarray(tgt_col, dtype=np.int32),
                                    np.asarray(tgt_kind, dtype=np.int32),
                                    np.asarray(tgt_site, dtype=np.int32),
                                    np.asarray(tgt_comp, dtype=np.int32),
                                    np.asarray(tgt_coeff, dtype=np.float64),
                                    r_sc, dI_sub,
                                )
                            else:
                                dF2_xyz = ginfo["dF2_dxyz"]
                                dF2_beq = ginfo["dF2_dbeq"]
                                dF2_u6 = ginfo["dF2_du6"]
                                A_s = ginfo["A_sites"]
                                B_s = ginfo["B_sites"]
                                A01, A11 = ginfo["A01"], ginfo["A11"]
                                B01, B11 = ginfo["B01"], ginfo["B11"]
                                f_re_sp, f_im_sp = ginfo["f_re_sp"], ginfo["f_im_sp"]
                                fl_v = float(ginfo["flack"])
                                has_fl = bool(ginfo["has_flack"])
                                ign_f = bool(ginfo["ignore_friedel"])
                                for ci_l, kd, sfi, cmpi, coeff in zip(tgt_col, tgt_kind, tgt_site, tgt_comp, tgt_coeff):
                                    if kd == 0:
                                        dI_sub[ci_l] += coeff * r_sc * dF2_xyz[sfi, cmpi]
                                    elif kd == 1:
                                        dI_sub[ci_l] += coeff * r_sc * dF2_beq[sfi]
                                    elif kd == 2:
                                        dI_sub[ci_l] += coeff * r_sc * dF2_u6[sfi, cmpi]
                                    elif kd == 4:
                                        fre = f_re_sp[cmpi]
                                        fim = f_im_sp[cmpi]
                                        dA = A_s[sfi]
                                        dB = B_s[sfi]
                                        dA01 = fre * dA - fim * dB
                                        dB01 = fim * dA + fre * dB
                                        if not ign_f and has_fl:
                                            dF2 = 2.0 * ((1.0 - fl_v) * ((A01 + A11) * dA01 + (B01 + B11) * dB01) + fl_v * ((A01 - A11) * dA01 + (B01 - B11) * dB01))
                                        else:
                                            dF2 = 2.0 * (A01 * dA01 + B01 * dB01)
                                        dI_sub[ci_l] += coeff * r_sc * dF2
                        for c_pos, c_j in enumerate(valid_site_cols):
                            if g_idxs.size == n_r:
                                jac[row_lo:row_hi, c_j] = -dI_sub[c_pos]
                            else:
                                jac[row_lo + g_idxs, c_j] = -dI_sub[c_pos]

                # Exact central FD for any remaining / special / cell / rigid / scale_pks columns
                for c_j in sorted(fd_cols_rt):
                    if c_j < 0 or c_j >= p_cnt:
                        continue
                    sp_fd = active_specs[c_j]
                    th_j0 = float(th_arr[c_j])
                    h_fd = max(float(sp_fd.del_step), 1e-6 * max(1.0, abs(th_j0)))
                    avail_lo = th_j0 - float(sp_fd.min_val) if math.isfinite(sp_fd.min_val) else math.inf
                    avail_hi = float(sp_fd.max_val) - th_j0 if math.isfinite(sp_fd.max_val) else math.inf
                    if h_fd <= avail_lo and h_fd <= avail_hi:
                        th_p, th_m = th_arr.copy(), th_arr.copy()
                        th_p[c_j] += h_fd
                        th_m[c_j] -= h_fd
                        yp = _eval_rt(rt, th_p)[6]
                        ym = _eval_rt(rt, th_m)[6]
                        jac[row_lo:row_hi, c_j] = -(yp - ym) / (2.0 * h_fd)
                    elif h_fd <= avail_hi:
                        th_p = th_arr.copy()
                        th_p[c_j] += h_fd
                        yp = _eval_rt(rt, th_p)[6]
                        jac[row_lo:row_hi, c_j] = -(yp - y_calc0) / h_fd
                    elif h_fd <= avail_lo:
                        th_m = th_arr.copy()
                        th_m[c_j] -= h_fd
                        ym = _eval_rt(rt, th_m)[6]
                        jac[row_lo:row_hi, c_j] = -(y_calc0 - ym) / h_fd
            return jac

        def _eval_weights_rt(rt: dict[str, Any], y_calc: np.ndarray | None, id_vals: dict[int, float], extra_st: dict[str, float]) -> np.ndarray:
            wp: ParamDef | None = rt["weighting_param"]
            if wp is not None and wp.expr is not None:
                w_ctx = build_scoped_eval_context(
                    doc,
                    id_vals,
                    name_overrides=extra_st or None,
                    scope_node=wp.owner_node or rt["scr_node"],
                    reserved=dict(default_reserved),
                )
                w_out = np.empty(rt["y_obs"].size, dtype=np.float64)
                for idx in range(rt["y_obs"].size):
                    w_ctx.reserved["Yobs"] = float(rt["y_obs"][idx])
                    w_ctx.reserved["SigmaYobs"] = float(rt["sigma"][idx])
                    w_ctx.reserved["Ycalc"] = float(y_calc[idx]) if y_calc is not None else float(rt["y_obs"][idx])
                    w_ctx.reserved["Xi"] = float(idx)
                    wv = float(wp.expr.eval_float(w_ctx))
                    w_out[idx] = wv if (math.isfinite(wv) and wv > 0.0) else 0.0
                return w_out
            sig = np.asarray(rt["sigma"], dtype=np.float64)
            if np.all(sig > 0.0):
                return 1.0 / np.maximum(sig * sig, 1e-12)
            return 1.0 / np.maximum(np.abs(rt["y_obs"]), 1.0)

        def _eval_weights() -> np.ndarray:
            id_v, ex_s = _unpack_theta(np.array([float(p.value) for p in active_specs], dtype=np.float64))
            return np.concatenate([_eval_weights_rt(rt, None, id_v, ex_s) for rt in runtimes])

        phase_refs: list[PhaseStructureRef] = []
        for rt in runtimes:
            c_rt = _build_unit_cell_from_phase(
                rt["str_node"], doc, sg=rt["sg"], state=None, rs_mm=173.0, rp_mm=173.0, lam_a=lam0_mean
            )
            if c_rt is not None:
                phase_refs.append(
                    _build_phase_structure_ref(
                        rt["str_node"],
                        rt["global_phase_idx"],
                        sg=rt["sg"],
                        base_cell=c_rt,
                        rigid_coord=rt["rigid_coord"],
                    )
                )
        restraint_sys = RestraintSystem.from_ast(doc, phase_refs)

        pattern_meta: list[tuple[int, int, int, np.ndarray]] = []
        off_p = 0
        for rt in runtimes:
            n_r = int(rt["y_obs"].size)
            if n_r > 0:
                pattern_meta.append((int(rt["xdd_idx"]), off_p, off_p + n_r, np.arange(n_r, dtype=np.float64)))
                off_p += n_r

        problem = OptimizationProblem(
            active_specs,
            _eval_residuals,
            _eval_weights,
            eval_yobs=_eval_yobs,
            eval_jacobian=_eval_jacobian,
            doc=doc,
            config=cfg,
            unrefined_params=unrefined_specs,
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
        if restraint_sys.has_any_terms:
            restraint_sys.populate_solve_result(
                solve_res,
                active_specs=active_specs,
                unrefined_specs=unrefined_specs,
            )

        id_final, extra_final = _unpack_theta(solve_res.theta)
        _sync_doc_params_from_solve_result(doc, solve_res, active_specs, unrefined_specs)

        patterns_out: list[PatternResult] = []
        structures_out: list[StructureResult] = []
        r_bragg_by_phase: dict[int, float] = {}
        total_refls = 0

        for rt in runtimes:
            cell, sites, scale_val, sf_res, i_no_scale, spks_arr, y_calc, d_arr, _sni_f, _hkl_f = _eval_rt(rt, solve_res.theta)
            w_rt = _eval_weights_rt(rt, y_calc, id_final, extra_final)
            y_obs = rt["y_obs"]
            sig = rt["sigma"]
            y_diff = y_obs - y_calc
            total_refls += int(y_obs.size)

            w_sum_y2 = float(np.sum(w_rt * y_obs * y_obs))
            chi2_rt = float(np.sum(w_rt * y_diff * y_diff))
            r_wp_rt = 100.0 * math.sqrt(chi2_rt / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            sum_abs_y = float(np.sum(np.abs(y_obs)))
            r_p_rt = 100.0 * float(np.sum(np.abs(y_diff))) / sum_abs_y if sum_abs_y > 0.0 else 0.0
            dof = max(1, int(y_obs.size) - len(active_specs))
            r_exp_rt = 100.0 * math.sqrt(float(dof) / w_sum_y2) if w_sum_y2 > 0.0 else 0.0
            gof_rt = math.sqrt(chi2_rt / float(dof)) if chi2_rt >= 0.0 else 0.0
            r_bragg_rt = 100.0 * float(np.sum(np.abs(y_diff))) / sum_abs_y if sum_abs_y > 0.0 else 0.0
            r_bragg_by_phase[rt["global_phase_idx"]] = r_bragg_rt

            patterns_out.append(
                PatternResult(
                    xdd_idx=rt["xdd_idx"],
                    filename=str(rt["scr_node"].file_path or ""),
                    x=np.arange(y_obs.size, dtype=np.float64),
                    y_obs=y_obs.copy(),
                    y_calc=y_calc.copy(),
                    y_diff=y_diff.copy(),
                    bkg=np.zeros(y_obs.size, dtype=np.float64),
                    sigma=sig.copy(),
                    weights=w_rt.copy(),
                    fit_mask=np.ones(y_obs.size, dtype=bool),
                    phase_curves={rt["global_phase_idx"]: y_calc.copy()},
                    hkl_ticks={rt["global_phase_idx"]: np.arange(y_obs.size, dtype=np.float64)},
                    cum_chi2=np.cumsum(w_rt * y_diff * y_diff),
                    r_wp=r_wp_rt,
                    r_p=r_p_rt,
                    r_exp=r_exp_rt,
                    gof=gof_rt,
                )
            )

            lam_arr = rt["lam_arr"]
            refl_rows: list[dict[str, Any]] = []
            for r_i in range(y_obs.size):
                d_v = float(d_arr[r_i])
                lam_i = float(lam_arr[r_i])
                s_th = min(1.0, max(-1.0, lam_i / (2.0 * d_v))) if d_v > 0.0 else 0.0
                th_rad = math.asin(s_th)
                th2_deg = 2.0 * math.degrees(th_rad)
                spks_i = float(spks_arr[r_i])
                ins_i = float(i_no_scale[r_i])
                yo_i = float(y_obs[r_i])
                sig_i = float(sig[r_i])
                yc_i = float(y_calc[r_i])
                iobs_ns = yo_i / max(spks_i, 1e-30)
                iobs_ns_err = sig_i / max(spks_i, 1e-30)
                f2_val = float(sf_res.F2[r_i])
                refl_rows.append(
                    {
                        "H": int(rt["h"][r_i]),
                        "K": int(rt["k"][r_i]),
                        "L": int(rt["l"][r_i]),
                        "M": int(rt["m_sg"][r_i]),
                        "Mobs": 1,
                        "D_spacing": d_v,
                        "Th": th_rad,
                        "Xo": th2_deg,
                        "Lam": lam_i,
                        "Laue_Lam": lam_i,
                        "A01": float(sf_res.A01[r_i]),
                        "A11": float(sf_res.A11[r_i]),
                        "B01": float(sf_res.B01[r_i]),
                        "B11": float(sf_res.B11[r_i]),
                        "I_no_scale_pks": ins_i,
                        "I_after_scale_pks": yc_i,
                        "Iobs_no_scale_pks": iobs_ns,
                        "Iobs_no_scale_pks_err": iobs_ns_err,
                        "Fcalc": math.sqrt(max(0.0, f2_val)),
                        "Fobs": math.sqrt(max(0.0, iobs_ns / max(scale_val, 1e-30))),
                        "Ycalc": yc_i,
                        "Yobs": yo_i,
                        "SigmaYobs": sig_i,
                    }
                )

            rigid_esds = None
            if rt["rigid_coord"] is not None:
                r_ctx_fin = build_scoped_eval_context(
                    doc,
                    id_final,
                    name_overrides=extra_final or None,
                    scope_node=rt["str_node"],
                    reserved=default_reserved,
                )
                if solve_res.cov_matrix is not None and solve_res.cov_matrix.size > 0:
                    rigid_esds = rt["rigid_coord"].propagate_all_site_esds(
                        r_ctx_fin,
                        solve_res.cov_matrix,
                        [sp.name for sp in active_specs],
                        [sp.param_id for sp in active_specs],
                        cell=cell,
                        doc=doc,
                        correlated=True,
                    )
                else:
                    rpos_fin = rt["rigid_coord"].resolve_site_positions(r_ctx_fin, cell=cell)
                    rigid_esds = {
                        k: (np.asarray(v, dtype=np.float64), np.zeros(3, dtype=np.float64))
                        for k, v in rpos_fin.items()
                    }
            atoms = _build_site_atoms_list(
                rt["str_node"],
                None,
                rt["sg"],
                cell,
                solve_res,
                id_final,
                rigid_esds=rigid_esds,
                doc=doc,
            )
            cell_esds: dict[str, float] = {}
            for ck in ("a", "b", "c", "al", "be", "ga"):
                cp = rt["str_node"].node_params.get(ck)
                if isinstance(cp, ParamDef):
                    pr_c = solve_res.params.get(cp.id)
                    if pr_c is not None and pr_c.esd is not None:
                        cell_esds[ck] = float(pr_c.esd)

            sp_grp_char = rt["sg"].hm_symbol
            sp_xyzs_txt = "\n" + "\n".join(f"\t'{op.xyz}'" for op in rt["sg"].ops)
            sp_xyzs_txt_with_id = "\n" + "\n".join(f"\t{i:3d} '{op.xyz}'" for i, op in enumerate(rt["sg"].ops, 1))

            structures_out.append(
                StructureResult(
                    phase_idx=rt["global_phase_idx"],
                    phase_name=str(rt["str_node"].phase_name or ""),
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
                    esds=cell_esds,
                    sp_grp_char=sp_grp_char,
                    sp_xyzs_txt=sp_xyzs_txt,
                    sp_xyzs_txt_with_id=sp_xyzs_txt_with_id,
                    atoms=atoms,
                    reflections=refl_rows,
                    cell_obj=cell,
                    sg_obj=rt["sg"],
                    hkl_table=rt["hkl_table"],
                    wavelength=float(np.mean(lam_arr)),
                )
            )

        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode=mode,
            patterns=patterns_out,
            structures=structures_out,
            r_bragg_by_phase=r_bragg_by_phase,
        )
        res_wrap = TofLaueEdxrdResult(
            mode=mode,
            refinement_result=ref_res,
            r_wp=float(solve_res.r_wp),
            r_p=float(solve_res.r_p),
            r_exp=float(solve_res.r_exp),
            gof=float(solve_res.gof),
            n_patterns=len(patterns_out),
            n_reflections=total_refls,
        )
        ref_res.extra_state["laue_result"] = res_wrap
        return res_wrap


class EdxrdEngine:
    """Energy-dispersive X-ray diffraction (EDXRD) refinement engine."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        zoomed_range: tuple[float, float] | None = None,
        mode: str = "edxrd",
        on_iteration: Any = None,
        control_token: Any = None,
        model_cache: dict[str, Any] | None = None,
    ) -> TofLaueEdxrdResult:
        """Execute EDXRD refinement via the unified ``solve_rietveld`` pipeline."""
        from crystra.solver.rietveld import solve_rietveld

        validate_tof_edxrd_doc(doc, base_dir=base_dir)
        _solve_res, ref_res = solve_rietveld(
            doc,
            base_dir=base_dir,
            config=config,
            zoomed_range=zoomed_range,
            on_iteration=on_iteration,
            data_reg=self.data_reg,
            control_token=control_token,
            model_cache=model_cache,
        )
        ref_res.mode = mode
        n_refl = sum(len(st.reflections) for st in ref_res.structures)
        res_wrap = TofLaueEdxrdResult(
            mode=mode,
            refinement_result=ref_res,
            r_wp=float(ref_res.r_wp),
            r_p=float(ref_res.r_p),
            r_exp=float(ref_res.r_exp),
            gof=float(ref_res.gof),
            n_patterns=len(ref_res.patterns),
            n_reflections=n_refl,
        )
        ref_res.extra_state["edxrd_result"] = res_wrap
        return res_wrap


class TofEngine:
    """Neutron Time-of-Flight (TOF) powder refinement engine."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        zoomed_range: tuple[float, float] | None = None,
        mode: str = "tof",
        on_iteration: Any = None,
        control_token: Any = None,
        model_cache: dict[str, Any] | None = None,
    ) -> TofLaueEdxrdResult:
        """Execute Neutron TOF refinement via the unified ``solve_rietveld`` pipeline."""
        from crystra.solver.rietveld import solve_rietveld

        validate_tof_edxrd_doc(doc, base_dir=base_dir)
        _solve_res, ref_res = solve_rietveld(
            doc,
            base_dir=base_dir,
            config=config,
            zoomed_range=zoomed_range,
            on_iteration=on_iteration,
            data_reg=self.data_reg,
            control_token=control_token,
            model_cache=model_cache,
        )
        ref_res.mode = mode
        n_refl = sum(len(st.reflections) for st in ref_res.structures)
        res_wrap = TofLaueEdxrdResult(
            mode=mode,
            refinement_result=ref_res,
            r_wp=float(ref_res.r_wp),
            r_p=float(ref_res.r_p),
            r_exp=float(ref_res.r_exp),
            gof=float(ref_res.gof),
            n_patterns=len(ref_res.patterns),
            n_reflections=n_refl,
        )
        ref_res.extra_state["tof_result"] = res_wrap
        return res_wrap


def handle_laue(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler for Laue ``xdd_scr *.hkl-lam`` refinement."""
    engine = LaueEngine(data_reg=session_ctx.data_reg)
    res = engine.run(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        mode=session_ctx.mode or "laue",
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
    )
    return res.refinement_result


def handle_edxrd(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler for Energy-Dispersive X-ray Diffraction (EDXRD)."""
    engine = EdxrdEngine(data_reg=session_ctx.data_reg)
    res = engine.run(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        mode=session_ctx.mode or "edxrd",
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
        model_cache=session_ctx.extra.get("_rietveld_model_cache"),
    )
    return res.refinement_result


def handle_tof(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler for Neutron Time-of-Flight (TOF) powder refinement."""
    engine = TofEngine(data_reg=session_ctx.data_reg)
    res = engine.run(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        mode=session_ctx.mode or "tof",
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
        model_cache=session_ctx.extra.get("_rietveld_model_cache"),
    )
    return res.refinement_result


register_mode("laue", handle_laue)
register_mode("edxrd", handle_edxrd)
register_mode("tof", handle_tof)


__all__ = [
    "EdxrdEngine",
    "LaueEngine",
    "TofEngine",
    "TofLaueEdxrdResult",
    "handle_edxrd",
    "handle_laue",
    "handle_tof",
    "validate_tof_edxrd_doc",
]
