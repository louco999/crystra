"""Headless CLI runner for Crystra (`run`, `check`, `batch`)."""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from crystra.inp.ast_nodes import InpDocument
    from crystra.solver.problem import SolverConfig

_LIVE_QPA_GET_KEYS: frozenset[str] = frozenset(
    {
        "sum_smvs_minus_this",
        "sum_smvs",
        "smv",
        "cell_mass",
        "cell_volume",
        "weight_percent",
        "corrected_weight_percent",
        "weight_percent_amorphous",
        "phase_MAC",
        "mixture_MAC",
        "mixture_density_g_on_cm3",
        "Mixture_LAC_1_on_cm",
        "Phase_Density_g_on_cm3",
        "Phase_LAC_1_on_cm",
    }
)
_LIVE_QPA_PARAM_KEYWORDS: frozenset[str] = frozenset(
    {
        "cell_mass",
        "cell_volume",
        "weight_percent",
        "corrected_weight_percent",
        "weight_percent_amorphous",
        "phase_MAC",
        "mixture_MAC",
        "mixture_density_g_on_cm3",
        "Mixture_LAC_1_on_cm",
        "Phase_Density_g_on_cm3",
        "Phase_LAC_1_on_cm",
    }
)
_INDEXING_ATTR_KEYS: tuple[str, ...] = (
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
_INDEXING_PARAM_KEYS: tuple[str, ...] = ("index_lam", "index_zero_error", "index_x0")
_GRS_MD_KEYS: tuple[str, ...] = (
    "molecular_dynamics",
    "md_time_step",
    "md_time",
    "md_scale",
    "grs_interaction_r_max",
    "siv_s1_s2",
)
_MAG_SITE_KEYS: tuple[str, ...] = ("mlx", "mly", "mlz", "mg")


def _handled_errors() -> tuple[type[BaseException], ...]:
    from crystra.inp.expr import ExprEvalError
    from crystra.inp.out_writer import OutWriteError
    from crystra.inp.parser import InpParseError
    from crystra.inp.preprocessor import PreprocessorError
    from crystra.solver.problem import SolverError

    return (
        PreprocessorError,
        InpParseError,
        SolverError,
        OutWriteError,
        ExprEvalError,
        KeyError,
        OSError,
        ValueError,
        ZeroDivisionError,
        NotImplementedError,
    )


def _doc_may_use_live_qpa(doc: InpDocument) -> bool:
    from crystra.inp.ast_nodes import FitObjNode, RestraintNode
    from crystra.inp.expr import (
        AssignNode,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        ExprNode,
        IfBlockStmt,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
    )

    elem_targets: set[str] = set()
    for node in doc.root.iter_subtree():
        entries = node.attrs.get("element_weight_percent")
        if isinstance(entries, list):
            for it in entries:
                if isinstance(it, (tuple, list)) and len(it) >= 2 and it[1]:
                    elem_targets.add(str(it[1]))
    if elem_targets:
        return True

    for pdef in doc.params.all_params:
        if pdef.keyword in _LIVE_QPA_PARAM_KEYWORDS:
            return True

    seen_exprs: set[tuple[int, int]] = set()
    active_pds: set[int] = set()
    active_fns: set[str] = set()

    def _walk(node: ExprNode | None, sc: Any) -> bool:
        if node is None:
            return False
        sc_id = id(sc) if sc is not None else 0
        key = (id(node), sc_id)
        if key in seen_exprs:
            return False
        seen_exprs.add(key)

        if isinstance(node, CallNode):
            if node.func == "Get_Element_Weight":
                return True
            if node.func == "Get" and node.args:
                a0 = node.args[0]
                if isinstance(a0, VarNode) and a0.name in _LIVE_QPA_GET_KEYS:
                    return True
            for a in node.args:
                if _walk(a, sc):
                    return True
            if node.func in doc.functions and node.func not in active_fns:
                active_fns.add(node.func)
                try:
                    if _walk(doc.functions[node.func].body, sc):
                        return True
                finally:
                    active_fns.discard(node.func)
            return False
        if isinstance(node, UnaryOpNode):
            return _walk(node.operand, sc)
        if isinstance(node, BinaryOpNode):
            return _walk(node.left, sc) or _walk(node.right, sc)
        if isinstance(node, ConstantNode):
            return _walk(node.inner, sc)
        if isinstance(node, ScopedExprNode):
            return _walk(node.inner, node.scope_node or sc)
        if isinstance(node, (ReturnStmt, AssignNode)):
            return _walk(node.value, sc)
        if isinstance(node, DefStmt):
            return any(_walk(init, sc) for _nm, init in node.declarations if init is not None)
        if isinstance(node, LocalFnStmt):
            return _walk(node.fn_def.body, sc)
        if isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                if _walk(cond, sc) or any(_walk(s, sc) for s in stmts):
                    return True
            return any(_walk(s, sc) for s in node.else_stmts)
        if isinstance(node, BlockExprNode):
            return any(_walk(s, sc) for s in node.stmts)
        if isinstance(node, VarNode):
            if node.name in _LIVE_QPA_GET_KEYS:
                return True
            pdef = doc._lookup_param_in_scope(node.name, sc)
            if pdef is not None:
                if pdef.keyword in _LIVE_QPA_PARAM_KEYWORDS:
                    return True
                if pdef.expr is not None and pdef.id not in active_pds:
                    active_pds.add(pdef.id)
                    try:
                        if _walk(pdef.expr, pdef.owner_node or pdef.scope_node or sc):
                            return True
                    finally:
                        active_pds.discard(pdef.id)
        return False

    for pdef in doc.params.all_params:
        sc = pdef.owner_node or pdef.scope_node or doc.root
        for attr in pdef.attrs.values():
            if attr.expr is not None and _walk(attr.expr, sc):
                return True
        if pdef.expr is not None and pdef.keyword not in ("prm", "local", "out_eqn", "existing_prm"):
            if _walk(pdef.expr, sc):
                return True

    for node in doc.root.iter_subtree():
        if isinstance(node, (RestraintNode, FitObjNode)) and node.eqn is not None:
            if _walk(node.eqn, node):
                return True
    return False


def _detect_needed_module_validators(doc: InpDocument) -> dict[str, bool]:
    from crystra.inp.ast_nodes import (
        ChargeFlippingNode,
        DIsNode,
        DirectiveNode,
        HklIsNode,
        IndexingNode,
        ParamDef,
        RestraintNode,
        SiteNode,
        StrNode,
        XddScrNode,
    )

    needs_quant = False
    needs_magnetic = False
    needs_tof_laue_edxrd = False
    needs_indexing = False
    needs_cf = False
    needs_pdf = False
    needs_sf_gss = False
    needs_grs_md = False

    has_hkl_lam_scr = False
    has_neutron = False
    has_pk_xo = False
    has_laue_lam_ref = False

    for p in doc.params.all_params:
        if p.name in ("k_factor_k_local_", "k_factor_mac_local_"):
            needs_quant = True
        if p.expr is not None and "Laue_Lam" in p.expr.referenced_vars(doc.functions):
            has_laue_lam_ref = True

    for node in doc.root.iter_subtree():
        if not needs_quant:
            if (
                "element_weight_percent_known" in node.attrs
                or "element_weight_percent" in node.attrs
                or "spiked_phase_measured_weight_percent" in node.node_params
                or "spiked_phase_measured_weight_percent" in node.attrs
                or "brindley_spherical_r_cm" in node.node_params
                or "brindley_spherical_r_cm" in node.attrs
            ):
                needs_quant = True

        if isinstance(node, StrNode) and not node.is_dummy:
            if not needs_magnetic:
                if node.mag_space_group or node.attrs.get("mag_space_group"):
                    needs_magnetic = True
                else:
                    for ch in node.children:
                        if isinstance(ch, SiteNode) and any(
                            k in ch.node_params or k in ch.attrs for k in _MAG_SITE_KEYS
                        ):
                            needs_magnetic = True
                            break
            if not needs_sf_gss:
                for ch in node.children:
                    if isinstance(ch, DirectiveNode) and ch.keyword == "generate_stack_sequences":
                        needs_sf_gss = True
                        break

        if isinstance(node, XddScrNode):
            if (node.data_format or "").lower() in ("hkl_lam", "laue") or str(
                node.file_path or ""
            ).strip().lower().endswith(".hkl-lam"):
                has_hkl_lam_scr = True
                needs_tof_laue_edxrd = True

        if not needs_tof_laue_edxrd:
            if (
                "gui_tof_t0" in node.node_params
                or "gui_tof_t1" in node.node_params
                or "gui_tof_t0" in node.attrs
                or "gui_tof_t1" in node.attrs
            ):
                needs_tof_laue_edxrd = True
            if getattr(node, "is_neutron", False) or "neutron_data" in node.attrs:
                has_neutron = True
            if "pk_xo" in node.node_params or "pk_xo" in node.attrs:
                has_pk_xo = True
            if not has_laue_lam_ref:
                for p_raw in list(node.node_params.values()) + list(node.attrs.values()):
                    if isinstance(p_raw, ParamDef) and p_raw.expr is not None:
                        if "Laue_Lam" in p_raw.expr.referenced_vars(doc.functions):
                            has_laue_lam_ref = True
                            break

        if not needs_indexing:
            if (
                isinstance(node, IndexingNode)
                or node.node_type == "indexing"
                or any(k in node.attrs for k in _INDEXING_ATTR_KEYS)
                or any(k in node.node_params for k in _INDEXING_PARAM_KEYS)
            ):
                needs_indexing = True
            elif isinstance(node, (HklIsNode, DIsNode)):
                raw_lp = node.node_params.get("lp_search", node.attrs.get("lp_search"))
                if raw_lp is not None and raw_lp is not False:
                    needs_indexing = True

        if not needs_cf:
            if isinstance(node, ChargeFlippingNode) or node.node_type == "charge_flipping":
                needs_cf = True

        if not needs_pdf:
            if (
                (isinstance(node, DirectiveNode) and node.keyword == "pdf_generate")
                or "pdf_generate" in node.attrs
                or "pdf_ymin_on_ymax" in node.node_params
                or "pdf_ymin_on_ymax" in node.attrs
                or "pdf_data" in node.node_params
                or "pdf_data" in node.attrs
            ):
                needs_pdf = True

        if not needs_grs_md:
            if (isinstance(node, RestraintNode) and node.kind == "grs_interaction") or any(
                k in node.attrs or k in node.node_params for k in _GRS_MD_KEYS
            ):
                needs_grs_md = True

    if not needs_tof_laue_edxrd:
        if (not has_hkl_lam_scr and has_laue_lam_ref) or (has_neutron and has_pk_xo):
            needs_tof_laue_edxrd = True

    return {
        "quant": needs_quant,
        "magnetic": needs_magnetic,
        "tof_laue_edxrd": needs_tof_laue_edxrd,
        "indexing": needs_indexing,
        "charge_flipping": needs_cf,
        "pdf": needs_pdf,
        "stacking_faults": needs_sf_gss,
        "grs_md": needs_grs_md,
    }


def _err(msg: str) -> int:
    print(f"Error: {msg}", file=sys.stderr)
    return 1


def _validate_inp_document(inp_path: Path) -> tuple[InpDocument, SolverConfig, str]:
    """Preprocess, parse, and statically validate an `.inp` file without running refinement."""
    from crystra.crystal.scattering import ScatteringFactorProvider
    from crystra.data.registry import get_default_registry
    from crystra.inp.ast_nodes import (
        AstNode,
        ChargeFlippingNode,
        DIsNode,
        DirectiveNode,
        HklIsNode,
        IndexingNode,
        LamNode,
        ParamDef,
        SiteNode,
        StrNode,
        XddNode,
        XddScrNode,
    )
    from crystra.inp.expr import ExprEvalError
    from crystra.inp.parser import parse_inp
    from crystra.inp.preprocessor import preprocess_inp
    from crystra.solver.pawley_lebail import (
        _find_xdd_for_scope,
        safe_build_param_specs,
        safe_build_xdd_context,
    )
    from crystra.solver.problem import (
        SolverConfig,
        build_scoped_eval_context,
        validate_param_equations,
    )
    from crystra.solver.rietveld import _with_doc_eval_env
    from crystra.solver.runner import detect_mode

    prep = preprocess_inp(inp_path)
    doc = parse_inp(prep)
    cfg = SolverConfig.from_inp(doc)
    reg = get_default_registry()

    flags = _detect_needed_module_validators(doc)
    if flags["quant"]:
        from crystra.modules.quant import validate_quant_inp

        validate_quant_inp(doc, reg)
    if flags["magnetic"]:
        from crystra.modules.magnetic import validate_magnetic_inp

        validate_magnetic_inp(doc, reg)
    if flags["tof_laue_edxrd"]:
        from crystra.modules.tof_laue_edxrd import validate_tof_edxrd_doc

        validate_tof_edxrd_doc(doc, base_dir=inp_path.parent)
    if flags["indexing"]:
        from crystra.modules.indexing import validate_indexing_inp

        validate_indexing_inp(doc, data_reg=reg)
    if flags["charge_flipping"]:
        from crystra.modules.charge_flipping import validate_charge_flipping_inp

        validate_charge_flipping_inp(doc, base_dir=inp_path.parent, data_reg=reg)
    if flags["pdf"]:
        from crystra.modules.pdf import validate_pdf_inp

        validate_pdf_inp(doc, base_dir=inp_path.parent, data_reg=reg)
    if flags["stacking_faults"]:
        from crystra.modules.stacking_faults import validate_stacking_faults_inp

        validate_stacking_faults_inp(doc, base_dir=inp_path.parent)
    if flags["grs_md"]:
        from crystra.modules.grs_md import validate_grs_md_inp

        validate_grs_md_inp(doc)

    # Validate XDD inputs & standalone yobs_eqn ranges (skip XddScrNode from powder read_xdd)
    xdd_contexts = []
    powder_xdds = [xn for xn in doc.xdds if isinstance(xn, XddNode)]
    init_qpa_names: dict[str, float] = {}
    init_qpa_cbs: dict[str, Any] = {}
    init_qpa_ov: dict[int, dict[str, Any]] | None = None
    if powder_xdds and _doc_may_use_live_qpa(doc):
        from crystra.modules.quant import doc_uses_live_qpa
        from crystra.solver.rietveld import _build_initial_phase_qpa_overrides

        if doc_uses_live_qpa(doc):
            init_qpa_ov = _build_initial_phase_qpa_overrides(
                doc,
                powder_xdds,
                reg,
                out_name_overrides=init_qpa_names,
                out_callbacks=init_qpa_cbs,
            )

    if flags["stacking_faults"]:
        from crystra.modules.stacking_faults import build_initial_sf_overrides

        sf_targets = powder_xdds if powder_xdds else [doc.root]
        init_sf_ov, init_sf_names = build_initial_sf_overrides(doc, sf_targets, base_dir=inp_path.parent)
        if init_sf_ov:
            if init_qpa_ov is None:
                init_qpa_ov = init_sf_ov
            else:
                for pid_k, ov_d in init_sf_ov.items():
                    init_qpa_ov.setdefault(pid_k, {}).update(ov_d)
        if init_sf_names:
            init_qpa_names.update(init_sf_names)

    with _with_doc_eval_env(
        doc,
        reserved={"X": 1.0, "X1": 10.0, "X2": 90.0, "Peak_Calculation_Step": 0.01},
        callbacks=init_qpa_cbs or None,
        phase_attr_overrides=init_qpa_ov,
        name_overrides=init_qpa_names or None,
    ):
        for xnode in powder_xdds:
            xctx = safe_build_xdd_context(doc, xnode, base_dir=inp_path.parent, data_reg=reg)
            xdd_contexts.append(xctx)

    if not doc.xdds and "yobs_eqn" in doc.root.attrs:
        from crystra.solver.fit_modes import _synthesize_validated_yobs_eqn

        _synthesize_validated_yobs_eqn(doc, doc.root)
        xctx = safe_build_xdd_context(doc, doc.root, base_dir=inp_path.parent, data_reg=reg)
        xdd_contexts.append(xctx)

    # Validate parameter specs & box bounds (catches min > max conflicts)
    safe_build_param_specs(doc, xdd_contexts)

    # Validate Bragg dispersion wavelengths (preserve TOF_LAM, EDXRD, Laue, fit_obj, xo_Is, d_Is, only_penalties)
    if not cfg.only_penalties:
        for xctx in xdd_contexts:
            for p_ctx in xctx.phases:
                if (
                    p_ctx.phase_kind not in ("str", "hkl_Is")
                    or getattr(p_ctx.phase_node, "is_dummy", False)
                    or p_ctx.pk_xo_param is not None
                ):
                    continue
                em = p_ctx.emission
                lam_ref = (
                    float(p_ctx.wavelength)
                    if p_ctx.wavelength is not None
                    else (em.effective_wavelength() if em is not None else float(xctx.lam_a))
                )
                min_lo = (
                    min((float(ln.lo) for ln in em.lines), default=lam_ref)
                    if (em is not None and em.lines)
                    else lam_ref
                )
                if (
                    not math.isfinite(min_lo)
                    or min_lo <= 0.0
                    or not math.isfinite(lam_ref)
                    or lam_ref <= 0.0
                ):
                    raise ValueError(
                        f"Bragg diffraction phase {p_ctx.phase_name or p_ctx.phase_kind!r} requires positive emission wavelength > 0 (got lo={min_lo}, lam={lam_ref})."
                    )

    id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

    def _make_pre_solve_param_ctx(pdef: ParamDef) -> Any:
        scope = pdef.owner_node or pdef.scope_node or doc.root
        xctx = _find_xdd_for_scope(doc, scope, xdd_contexts)
        p_res: dict[str, float] = {
            "Val": float(pdef.initial_value),
            "Peak_Calculation_Step": 0.01,
            "X1": float(xctx.x_grid.min()) if (xctx is not None and xctx.x_grid.size > 0) else 10.0,
            "X2": float(xctx.x_grid.max()) if (xctx is not None and xctx.x_grid.size > 0) else 90.0,
        }
        if xctx is not None and getattr(xctx, "lam_a", None) is not None:
            p_res["Lam"] = float(xctx.lam_a)
        return build_scoped_eval_context(doc, id_values, scope_node=scope, reserved=p_res)

    validate_param_equations(doc, _make_pre_solve_param_ctx, allow_deferred_callbacks=True)

    def _eval_node_scalar(node: AstNode, key: str) -> float | None:
        raw = node.node_params.get(key, node.attrs.get(key))
        if raw is None or isinstance(raw, bool):
            return None
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, ParamDef):
            if raw.expr is None:
                return float(raw.initial_value)
            ev_c = build_scoped_eval_context(doc, id_values, scope_node=raw.owner_node or node)
            try:
                return float(raw.expr.eval_float(ev_c))
            except ExprEvalError:
                return None
        return None

    def _resolve_check_file(raw_path: str) -> Path:
        fp = Path(raw_path)
        if not fp.is_absolute():
            fp = inp_path.parent / fp
        return fp

    # Validate StrNode / HklIsNode / XddScrNode / ChargeFlippingNode / Indexing / PDF settings
    for node in doc.root.iter_subtree():
        if isinstance(node, XddScrNode):
            fp_raw = str(node.file_path or "").strip()
            if not fp_raw:
                raise ValueError("xdd_scr requires a non-empty reflection file path.")
            scr_path = _resolve_check_file(fp_raw)
            if not scr_path.is_file():
                raise ValueError(f"xdd_scr file not found: {scr_path}")
            is_laue_file = fp_raw.lower().endswith(".hkl-lam") or (node.data_format or "").lower() in ("hkl_lam", "laue")
            has_lam = any(isinstance(ch, LamNode) for ch in node.children) or any(
                isinstance(ch, LamNode) for ch in doc.root.children
            )
            if not is_laue_file and not has_lam and "Lam" not in doc.root.node_params and "Lam" not in node.node_params:
                raise ValueError("xdd_scr requires wavelength specification (lam or *.hkl-lam).")
            if is_laue_file:
                from crystra.modules.tof_laue_edxrd import _load_laue_data

                _load_laue_data(scr_path)
            else:
                from crystra.modules.single_crystal import _load_single_crystal_data

                _load_single_crystal_data(scr_path, node.data_format)

        elif isinstance(node, ChargeFlippingNode):
            cf_hkl = node.attrs.get("cf_hkl_file")
            cf_a = node.attrs.get("cf_in_A_matrix")
            use_fc = node.attrs.get("use_Fc")
            if cf_hkl and cf_a:
                raise ValueError("Cannot define both cf_in_A_matrix and cf_hkl_file in charge_flipping.")
            if not cf_hkl and not cf_a and not use_fc:
                raise ValueError("charge_flipping requires cf_hkl_file, cf_in_A_matrix, or use_Fc.")
            for src_val in (cf_hkl, cf_a, use_fc if isinstance(use_fc, str) else None):
                if isinstance(src_val, str) and src_val.strip():
                    fp = _resolve_check_file(src_val.strip())
                    if not fp.is_file():
                        raise ValueError(f"charge_flipping input file not found: {fp}")
            mgs = _eval_node_scalar(node, "min_grid_spacing")
            if mgs is not None and (not math.isfinite(mgs) or mgs <= 0.0):
                raise ValueError(f"charge_flipping min_grid_spacing must be > 0, got {mgs!r}.")
            fdf = _eval_node_scalar(node, "fraction_density_to_flip")
            if fdf is not None and (not math.isfinite(fdf) or fdf <= 0.0 or fdf > 1.0):
                raise ValueError(f"charge_flipping fraction_density_to_flip must be in (0, 1], got {fdf!r}.")
            regimes = [
                rk for rk in ("flip_regime_2", "flip_regime_3")
                if rk in node.attrs or rk in node.node_params
            ]
            if len(regimes) > 1:
                raise ValueError("Can only define one flip_regime in charge_flipping.")

        elif isinstance(node, IndexingNode) or any(
            k in node.attrs for k in ("index_d", "index_th2", "index_peaks", "try_space_groups", "index_lam")
        ) or "index_lam" in node.node_params:
            min_lp = _eval_node_scalar(node, "index_min_lp")
            max_lp = _eval_node_scalar(node, "index_max_lp")
            if min_lp is not None and max_lp is not None and min_lp > max_lp:
                raise ValueError(f"Indexing index_min_lp ({min_lp}) > index_max_lp ({max_lp}).")
            idx_lam = _eval_node_scalar(node, "index_lam")
            if idx_lam is not None and (not math.isfinite(idx_lam) or idx_lam <= 0.0):
                raise ValueError(f"Indexing index_lam must be > 0, got {idx_lam!r}.")
            for row in node.attrs.get("index_d", []) or []:
                if isinstance(row, dict) and "index_d" in row:
                    dv = float(row["index_d"])
                    if not math.isfinite(dv) or dv <= 0.0:
                        raise ValueError(f"Indexing index_d must be > 0, got {dv!r}.")
            for row in node.attrs.get("index_th2", []) or []:
                if isinstance(row, dict) and "index_th2" in row:
                    tv = float(row["index_th2"])
                    if not math.isfinite(tv) or tv <= 0.0 or tv >= 180.0:
                        raise ValueError(f"Indexing index_th2 must be in (0, 180), got {tv!r}.")
            for row in node.attrs.get("index_peaks", []) or []:
                if isinstance(row, dict):
                    if "index_d" in row:
                        dv = float(row["index_d"])
                        if not math.isfinite(dv) or dv <= 0.0:
                            raise ValueError(f"Indexing index_d must be > 0, got {dv!r}.")
                    if "index_th2" in row:
                        tv = float(row["index_th2"])
                        if not math.isfinite(tv) or tv <= 0.0 or tv >= 180.0:
                            raise ValueError(f"Indexing index_th2 must be in (0, 180), got {tv!r}.")

        elif isinstance(node, StrNode):
            if node.is_dummy:
                continue
            if (
                not cfg.only_penalties
                and "hkl_m_d_th2" not in node.attrs
                and not any(isinstance(ch, SiteNode) for ch in node.iter_subtree())
            ):
                raise ValueError(
                    f"str phase {node.phase_name or '<unnamed>'!r} requires at least one site."
                )
            if not cfg.only_penalties:
                f0_override_keys: set[str] = set()
                for anc in (doc.root, node.parent, node):
                    if anc is None:
                        continue
                    for ch in anc.children:
                        if isinstance(ch, DirectiveNode) and ch.keyword == "f0_f1_f11_atom":
                            if "f0" in ch.node_params or "f0" in ch.attrs:
                                sp_ov = str(ch.name or (ch.args[0] if ch.args else "")).strip().strip('"').lower()
                                if sp_ov:
                                    f0_override_keys.add(sp_ov)
                    for row in anc.attrs.get("f0_f1_f11_atom", []) or []:
                        if isinstance(row, dict) and row.get("f0") is not None:
                            sp_ov = str(row.get("f0_f1_f11_atom") or "").strip().strip('"').lower()
                            if sp_ov:
                                f0_override_keys.add(sp_ov)
                is_neutron = any(
                    bool(
                        getattr(anc, "is_neutron", False)
                        or anc.attrs.get("neutron_data")
                        or "neutron_data" in anc.node_params
                    )
                    for anc in (node, node.parent, doc.root)
                    if anc is not None
                )
                sf_prov = ScatteringFactorProvider(reg)
                for ch in node.iter_subtree():
                    if not isinstance(ch, SiteNode):
                        continue
                    for sp_raw, _occ in ch.occupancies:
                        sp_clean = str(sp_raw).strip().strip('"').strip("'")
                        sp_low = sp_clean.lower()
                        if sp_low in ("", "dummy") or sp_low in f0_override_keys:
                            continue
                        try:
                            if is_neutron:
                                sf_prov.neutron_b(sp_clean)
                            else:
                                sf_prov._get_xray_f0_entry(sp_clean, nine_param=False)
                        except KeyError as exc:
                            msg = str(exc.args[0]) if len(exc.args) == 1 else str(exc)
                            raise ValueError(msg) from exc
            from crystra.physics.simulator import _build_unit_cell_from_phase

            mag_sym = str(node.mag_space_group or node.attrs.get("mag_space_group") or "").strip()
            sg_sym = str(node.space_group or node.attrs.get("space_group") or "P1").strip()
            if mag_sym:
                from crystra.crystal.symmetry import ShubnikovGroup
                from crystra.modules.magnetic import spatial_space_group_from_shubnikov

                mag_sg = ShubnikovGroup.from_symbol(mag_sym, data_reg=reg)
                sg = spatial_space_group_from_shubnikov(mag_sg, data_reg=reg)
            else:
                from crystra.crystal.symmetry import SpaceGroup

                sg = SpaceGroup.from_symbol(sg_sym)
            sf_phase_state = init_qpa_ov.get(id(node)) if init_qpa_ov else None
            cell = _build_unit_cell_from_phase(
                node, doc, sg=sg, state=sf_phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
            )
            if cell is None and any(k in node.node_params for k in ("a", "b", "c")):
                raise ValueError(f"Invalid unit cell parameters in str phase {node.phase_name!r}.")
            if "occ_merge" in node.attrs or "occ_merge_specs" in node.attrs:
                from crystra.solver.occ_merge import OccMergeCoordinator

                OccMergeCoordinator.from_str_node(node, sg, doc=doc)
            if "fourier_map" in node.attrs or "fourier_map" in node.node_params:
                ev_ctx = build_scoped_eval_context(doc, id_values, scope_node=node)
                mgs = node.node_params.get("min_grid_spacing") or node.attrs.get("min_grid_spacing")
                if isinstance(mgs, ParamDef):
                    gs_val = float(mgs.expr.eval_float(ev_ctx)) if mgs.expr is not None else float(mgs.initial_value)
                    if not math.isfinite(gs_val) or gs_val <= 0.0:
                        raise ValueError(f"fourier_map min_grid_spacing must be > 0, got {gs_val!r}.")
                ext = node.node_params.get("extend_calculated_sphere_to") or node.attrs.get("extend_calculated_sphere_to")
                if isinstance(ext, ParamDef):
                    ext_val = float(ext.expr.eval_float(ev_ctx)) if ext.expr is not None else float(ext.initial_value)
                    if not math.isfinite(ext_val) or ext_val <= 0.0:
                        raise ValueError(
                            f"fourier_map extend_calculated_sphere_to must be > 0, got {ext_val!r}."
                        )
        elif isinstance(node, HklIsNode) and (node.space_group or "space_group" in node.attrs):
            sg_sym = str(node.space_group or node.attrs.get("space_group") or "").strip()
            if sg_sym:
                from crystra.crystal.symmetry import SpaceGroup
                from crystra.physics.simulator import _build_unit_cell_from_phase

                sg = SpaceGroup.from_symbol(sg_sym)
                _build_unit_cell_from_phase(
                    node, doc, sg=sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
                )
        elif isinstance(node, DIsNode):
            pass

        if (isinstance(node, DirectiveNode) and node.keyword == "pdf_generate") or "pdf_generate" in node.attrs:
            dr_v = _eval_node_scalar(node, "dr")
            if dr_v is not None and (not math.isfinite(dr_v) or dr_v <= 0.0):
                raise ValueError(f"pdf_generate dr must be > 0, got {dr_v!r}.")
            rmax_v = _eval_node_scalar(node, "r_max")
            if rmax_v is not None and (not math.isfinite(rmax_v) or rmax_v <= 0.0):
                raise ValueError(f"pdf_generate r_max must be > 0, got {rmax_v!r}.")

        if "pdf_ymin_on_ymax" in node.node_params or "pdf_ymin_on_ymax" in node.attrs:
            py_v = _eval_node_scalar(node, "pdf_ymin_on_ymax")
            if py_v is not None and (not math.isfinite(py_v) or py_v < 0.0 or py_v > 1.0):
                raise ValueError(f"pdf_ymin_on_ymax must be in [0, 1], got {py_v!r}.")

    mode = detect_mode(doc)
    return doc, cfg, mode


def _cmd_run(args: argparse.Namespace) -> int:
    inp_path = Path(args.inp_path).resolve()
    if not inp_path.is_file():
        return _err(f"Input file not found: {inp_path}")

    if args.iters is not None and args.iters < 0:
        return _err(f"--iters must be >= 0, got {args.iters}")

    out_path: Path | None = None
    if args.out is not None:
        out_path = Path(args.out).resolve()
        if out_path.exists() and out_path.is_dir():
            return _err(f"--out target is an existing directory: {out_path}")
        if not out_path.parent.exists():
            return _err(f"Output directory does not exist: {out_path.parent}")

    from crystra.solver.runner import run_inp

    _t0_inproc = time.perf_counter()
    res = run_inp(
        inp_path,
        iters_override=args.iters,
        out_path=out_path,
        allow_system_hooks=not args.no_system_hooks,
    )
    _inproc_s = time.perf_counter() - _t0_inproc
    for msg in getattr(res, "messages", ()) or ():
        print(f"Warning: {msg}", file=sys.stderr)
    out_disp = res.out_path if res.out_path is not None else inp_path.with_suffix(".out")
    if res.cf_result is not None and getattr(res.cf_result, "fc_path", None) is not None:
        print(f"Best Fcalc saved to file {res.cf_result.fc_path.name}")
    else:
        print(f"{res.iters_run} Time {_inproc_s:.4f} Rwp {res.r_wp:.6f}")
    print(
        f"Mode: {res.mode} | Converged: {res.converged} | Iters: {res.iters_run}\n"
        f"Rwp: {res.r_wp:.4f}%  Rp: {res.r_p:.4f}%  Rexp: {res.r_exp:.4f}%  GoF: {res.gof:.4f}\n"
        f"Out: {out_disp}"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    inp_path = Path(args.inp_path)
    if not inp_path.is_file():
        return _err(f"Input file not found: {inp_path}")

    doc, _cfg, mode = _validate_inp_document(inp_path)
    n_total = len(doc.params.all_params)
    n_refined = len(list(doc.params.refined_params()))
    print(
        f"OK: {inp_path} (mode={mode}, xdds={len(doc.xdds)}, params={n_total}, refined={n_refined})"
    )
    return 0


def _expand_batch_globs(patterns: Sequence[str]) -> list[Path]:
    matched: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        for h in hits:
            p = Path(h)
            if p.is_file():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    matched.append(p)
    return matched


def _cmd_batch(args: argparse.Namespace) -> int:
    if args.iters is not None and args.iters < 0:
        return _err(f"--iters must be >= 0, got {args.iters}")

    files = _expand_batch_globs(args.patterns)
    if not files:
        joined = ", ".join(args.patterns)
        return _err(f"No input files matched pattern(s): {joined}")

    from crystra.solver.runner import run_inp

    handled = _handled_errors()
    ok_count = 0
    fail_count = 0
    for inp_path in files:
        try:
            res = run_inp(
                inp_path.resolve(),
                iters_override=args.iters,
                allow_system_hooks=not args.no_system_hooks,
            )
            for msg in getattr(res, "messages", ()) or ():
                print(f"[WARN] {inp_path}: {msg}", file=sys.stderr)
            ok_count += 1
            print(
                f"[OK]   {inp_path} | Rwp={res.r_wp:.4f}% GoF={res.gof:.4f} Iters={res.iters_run}"
            )
        except handled as exc:
            fail_count += 1
            msg = str(exc.args[0]) if isinstance(exc, KeyError) and len(exc.args) == 1 else str(exc)
            print(f"[FAIL] {inp_path}: {msg}", file=sys.stderr)

    print(f"Batch complete: {ok_count}/{len(files)} succeeded, {fail_count} failed.")
    return 0 if fail_count == 0 else 1


def _cmd_info(_args: argparse.Namespace) -> int:
    import platform
    from crystra import __edition__, __release_tag__, __version__
    from crystra._native import capabilities, is_available, is_disabled_by_env, unavailable_reason

    print(f"Crystra {__version__} ({__release_tag__}, edition={__edition__})")
    print(f"Python:   {platform.python_version()} ({platform.machine()})")
    print(f"Platform: {platform.platform()}")
    if is_available():
        caps = capabilities()
        print(
            f"Native:   ENABLED (C++20 / {caps.get('compiler', 'unknown')}, "
            f"Eigen {caps.get('eigen_version', '?')}, "
            f"OpenMP={caps.get('openmp', False)}, threads={caps.get('omp_max_threads', 1)})"
        )
    else:
        reason = "disabled by CRYSTRA_DISABLE_NATIVE" if is_disabled_by_env() else (unavailable_reason() or "not built")
        print(f"Native:   PURE-PYTHON FALLBACK ({reason})")
    print(
        "Modalities (v0.3.0 full suite): Rietveld (FPA/TCHZ/PV), Pawley, Le Bail, QPA, "
        "Microstructure & WPPM, Indexing, Single-Crystal, Rigid Bodies & Continuous SA, Charge Flipping, "
        "PDF G(r), Magnetic, TOF/Laue/EDXRD, Stacking Faults, Parametric 3D, fit_obj"
    )
    print(
        "AI Coach: ENABLED (Physics-grounded Sanity/BVS monitor + Multi-API Coach/Explainer/Operator; "
        "CLI: `crystra ai check|diagnose|ask`, `crystra skill list|export`)"
    )
    return 0


def _cmd_ai_check(args: argparse.Namespace) -> int:
    import json
    from crystra.ai.sanity import evaluate_physical_sanity
    from crystra.ai.tools import HeadlessWorkspaceAdapter

    inp_path = Path(args.inp_path).resolve()
    if not inp_path.is_file():
        return _err(f"Input file not found: {inp_path}")

    ws = HeadlessWorkspaceAdapter(inp_path=inp_path)
    if args.run:
        ok, msg, _res = ws.run_refinement(iters=args.iters)
        if not ok:
            return _err(msg)
    rep = evaluate_physical_sanity(ws.get_doc(), ws.get_last_result())
    if args.json:
        print(json.dumps(rep.to_compact_dict(), indent=2, ensure_ascii=False))
    else:
        print(rep.to_markdown())
    return 0 if rep.overall_status != "FAIL" or not args.strict else 2


def _cmd_ai_diagnose(args: argparse.Namespace) -> int:
    from crystra.ai.agent import CrystraAIAgent
    from crystra.ai.config import AIMode, load_ai_config
    from crystra.ai.providers import ProviderError
    from crystra.ai.tools import HeadlessWorkspaceAdapter

    inp_path = Path(args.inp_path).resolve() if args.inp_path else None
    if inp_path is not None and not inp_path.is_file():
        return _err(f"Input file not found: {inp_path}")

    ws = HeadlessWorkspaceAdapter(inp_path=inp_path)
    if inp_path is not None and args.run:
        ws.run_refinement(iters=args.iters)

    cfg = load_ai_config()
    if args.provider:
        cfg.provider_id = args.provider
    if args.model:
        cfg.model = args.model
    if args.base_url:
        cfg.base_url = args.base_url
    if args.mode:
        cfg.mode = AIMode(args.mode).value
    if args.auto_apply:
        cfg.auto_apply_edits = True

    agent = CrystraAIAgent(ws, cfg)
    if args.offline or not cfg.safe_summary()["api_key_configured"]:
        if ws.get_last_error():
            print(agent.offline_error_summary())
        print(agent.offline_sanity_summary())
        if not args.offline:
            print(
                "\n[Note] Configure an API key in GUI `AI -> API Settings` or environment variable "
                f"({cfg.preset().env_var or 'CRYSTRA_AI_API_KEY'}) for full LLM coaching.",
                file=sys.stderr,
            )
        return 0

    prompt = args.prompt or (
        "Diagnose this Crystra workspace: explain any errors or physical sanity issues "
        "(Beq, occ-Beq correlation, zero shift, bonds/BVS, unindexed peaks) and recommend the next step."
    )
    try:
        turn = agent.send_message(prompt)
    except ProviderError as exc:
        msg = f"{exc}\nHint: {exc.hint}" if exc.hint else str(exc)
        return _err(msg)
    if turn.tool_traces:
        for tr in turn.tool_traces:
            print(f"[tool {'OK' if tr.ok else 'ERR'}] {tr.name}: {tr.summary}", file=sys.stderr)
    print(turn.text)
    return 0


def _cmd_skill_list(_args: argparse.Namespace) -> int:
    from crystra.ai.skill_registry import list_skills

    for sk in list_skills():
        print(f"- {sk.topic:20s} ({sk.filename}): {sk.title}")
        print(f"    {sk.summary}")
    return 0


def _cmd_skill_export(args: argparse.Namespace) -> int:
    from crystra.ai.skill_registry import export_external_skill

    out = export_external_skill(Path(args.dest_dir))
    print(f"Exported standalone Crystra Agent Skill to: {out}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    from crystra import __release_tag__

    parser = argparse.ArgumentParser(
        prog="crystra",
        description="Crystra AI Edition open-source crystallographic refinement & AI Coach CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__release_tag__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print Crystra version, environment, and native backend status.")
    p_info.set_defaults(func=_cmd_info)

    p_run = sub.add_parser("run", help="Run refinement on an .inp file.")
    p_run.add_argument("inp_path", help="Path to input .inp file.")
    p_run.add_argument("--iters", type=int, default=None, help="Override iteration count (>= 0).")
    p_run.add_argument("--out", default=None, help="Optional output .out file path.")
    p_run.add_argument(
        "--no-system-hooks",
        action="store_true",
        help="Disable system_before_save_OUT / system_after_save_OUT shell execution.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_chk = sub.add_parser("check", help="Validate an .inp file without running refinement.")
    p_chk.add_argument("inp_path", help="Path to input .inp file.")
    p_chk.set_defaults(func=_cmd_check)

    p_batch = sub.add_parser("batch", help="Run refinement over one or more .inp glob patterns.")
    p_batch.add_argument("patterns", nargs="+", help="File paths or glob patterns (e.g. 'cases/*.inp').")
    p_batch.add_argument("--iters", type=int, default=None, help="Override iteration count (>= 0).")
    p_batch.add_argument(
        "--no-system-hooks",
        action="store_true",
        help="Disable system_before_save_OUT / system_after_save_OUT shell execution.",
    )
    p_batch.set_defaults(func=_cmd_batch)

    # AI Coach & Operator CLI subcommands
    p_ai = sub.add_parser("ai", help="Physics-grounded AI sanity checks, error diagnosis, and LLM coaching.")
    ai_sub = p_ai.add_subparsers(dest="ai_command", required=True)

    p_ai_chk = ai_sub.add_parser("check", help="Run offline deterministic physical sanity & BVS check on an .inp file.")
    p_ai_chk.add_argument("inp_path", help="Path to input .inp file.")
    p_ai_chk.add_argument("--run", action="store_true", help="Run refinement first before evaluating BVS & residuals.")
    p_ai_chk.add_argument("--iters", type=int, default=None, help="Optional iteration override when using --run.")
    p_ai_chk.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    p_ai_chk.add_argument("--strict", action="store_true", help="Exit with code 2 if overall sanity status is FAIL.")
    p_ai_chk.set_defaults(func=_cmd_ai_check)

    for sub_name, help_txt in (
        ("diagnose", "Diagnose an .inp script/fit using offline physics checks or configured LLM API."),
        ("ask", "Ask the Crystra AI Coach / Explainer / Operator a question about an .inp file."),
    ):
        p_ai_ask = ai_sub.add_parser(sub_name, help=help_txt)
        p_ai_ask.add_argument("inp_path", nargs="?", default=None, help="Optional .inp file path.")
        p_ai_ask.add_argument("-p", "--prompt", default=None, help="Question or task for the AI Coach/Operator.")
        p_ai_ask.add_argument("--mode", choices=["coach", "explain", "operator"], default=None)
        p_ai_ask.add_argument("--provider", default=None, help="Override provider preset (e.g. google_gemini, openai, deepseek, qwen, anthropic, ollama).")
        p_ai_ask.add_argument("--model", default=None, help="Override model ID.")
        p_ai_ask.add_argument("--base-url", default=None, help="Override API base URL.")
        p_ai_ask.add_argument("--run", action="store_true", help="Run refinement before coaching.")
        p_ai_ask.add_argument("--iters", type=int, default=None, help="Optional iteration override when using --run.")
        p_ai_ask.add_argument("--auto-apply", action="store_true", help="Allow AI Operator to apply syntax-verified edits directly.")
        p_ai_ask.add_argument("--offline", action="store_true", help="Use offline deterministic sanity & error diagnostics only.")
        p_ai_ask.set_defaults(func=_cmd_ai_diagnose)

    # Built-in & External Skill Pack subcommands
    p_skill = sub.add_parser("skill", help="List bundled Crystra AI skills or export standalone SKILL.md pack.")
    sk_sub = p_skill.add_subparsers(dest="skill_command", required=True)
    p_sk_list = sk_sub.add_parser("list", help="List bundled Crystra AI skill modules.")
    p_sk_list.set_defaults(func=_cmd_skill_list)
    p_sk_exp = sk_sub.add_parser("export", help="Export standalone SKILL.md + references for external AI agents.")
    p_sk_exp.add_argument("dest_dir", help="Destination directory (e.g. ./crystra-ai-skill).")
    p_sk_exp.set_defaults(func=_cmd_skill_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning OS exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else (0 if code is None else 1)

    try:
        return int(args.func(args))
    except _handled_errors() as exc:
        msg = str(exc.args[0]) if isinstance(exc, KeyError) and len(exc.args) == 1 else str(exc)
        return _err(msg)


app = main


if __name__ == "__main__":
    sys.exit(app())
