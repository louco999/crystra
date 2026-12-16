"""Unified forward diffraction pattern simulator integrating M1, M2, and M3.1-M3.4."""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Sequence
import weakref

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell, generate_hkls
from crystra.crystal.io_formats import PatternData, parse_inline_xdd, read_xdd
from crystra.crystal.scattering import AtomAnomOverride
from crystra.crystal.structure_factor import SiteModel, compute_structure_factors
from crystra.crystal.symmetry import ShubnikovGroup, SpaceGroup, SymOp
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    BinaryOpNode,
    CallNode,
    ConstantNode,
    ConvNode,
    DIsNode,
    DirectiveNode,
    FitObjNode,
    HklIsNode,
    InpDocument,
    LamNode,
    LiteralNode,
    ParamAttr,
    ParamDef,
    PeakTypeNode,
    SiteNode,
    StrNode,
    TopNode,
    UnaryOpNode,
    VarNode,
    XddNode,
    XoIsNode,
)
from crystra.inp.expr import (
    AssignNode,
    BlockExprNode,
    DefStmt,
    ExprEvalError,
    ExprNode,
    IfBlockStmt,
    LocalFnStmt,
    ReturnStmt,
    ScopedExprNode,
    _IMPURE_CALL_FUNCS,
    eval_expr_vectorized,
)

_IMPURE_VEC_CALLS_LOWER: frozenset[str] = frozenset(
    {fn.lower() for fn in _IMPURE_CALL_FUNCS} | {"get", "val", "lor", "for", "sum"}
)
from crystra.inp._vm_bridge import (
    VmCacheDict,
    compile_expr_to_vm,
    get_native_vm,
    register_vm_cache_dict,
)
from crystra.inp.preprocessor import strip_comments
from crystra.physics.background import (
    BkgContext,
    UserYContext,
    evaluate_background,
    extract_background_from_ast,
    make_bkg_at_callback,
)
from crystra.physics.corrections import (
    CorrectionsSpec,
    CorrectionsTemplate,
    XWindowResult,
    apply_x_window_and_excludes,
    evaluate_phase_scale_pks,
    evaluate_phase_scale_pks_batch,
    evaluate_phase_scale_x,
    evaluate_phase_th2_offset,
    evaluate_phase_th2_offset_batch,
    extract_corrections_from_ast,
)
from crystra.physics.emission import EmissionComponent2Th, EmissionProfile
from crystra.physics.fpa_conv import (
    AxialConvOp,
    BoundConvPipeline,
    CapillaryConvOp,
    CirclesConvOp,
    ConvOp,
    ConvPipelineTemplate,
    ConvolutionKernel,
    ExpConvConstOp,
    FpaPipelineSpec,
    FtConvOp,
    GaussConvOp,
    HatConvOp,
    LorConvOp,
    LpsdConvOp,
    ModifyPeakOp,
    OneOnXConvOp,
    PeakBuffer,
    StackOp,
    UserDefinedConvOp,
    _batch_pb_synthesize_njit,
    _build_kernel_for_op,
    _estimate_op_half_width,
    convolve_peak_pipeline,
    convolve_with_kernel,
    delta_kernel,
    extract_conv_ops_from_ast,
    modify_peak,
)
from crystra.physics.microstructure import (
    MicrostructureSpec,
    WppmConvOp,
    _build_scope_chain as _build_micro_scope_chain,
    _resolve_lam_from_ast as _resolve_micro_lam_from_ast,
    extract_microstructure_from_ast,
    extract_wppm_ops_from_ast,
    wppm_ft_conv_re_im,
)
from crystra.physics.peak_types import BoundPeakType, PeakTypeSpec, PeakTypeTemplate
from crystra.physics.texture import (
    MarchDollaseSpec,
    SphericalHarmonicsSpec,
    evaluate_march_dollase_values,
    evaluate_spherical_harmonics_values,
    extract_march_dollase_from_ast,
    extract_spherical_harmonics_from_ast,
    march_dollase_factor,
    spherical_harmonics_factor,
)

_DEFAULT_GONIOMETER_RADIUS_MM = 173.0
_DEFAULT_LAM_A = 1.540596
_RAD_TO_DEG = 180.0 / math.pi

_PHASE_NODE_CLASSES = (StrNode, HklIsNode, DIsNode, XoIsNode)
_PHASE_NODE_TYPES = ("str", "hkl_Is", "d_Is", "xo_Is")

_CAP_PARALLEL_RE = re.compile(r"\bcapillary_parallel_beam\b")
_CAP_DIVERGENT_RE = re.compile(r"\bcapillary_divergent_beam\b")
_LPSD_SPILL_RE = re.compile(r"\blpsd_beam_spill_correct_intensity\s+([+-]?\d+(?:\.\d+)?)")

_HKL_RESERVED_NAMES = frozenset({"H", "K", "L", "D_spacing"})
_VOLATILE_ANGLE_STATE_KEYS = frozenset({"Th", "Xo", "2Th", "D_spacing", "Peak_Calculation_Step"})

class _LazySimNjit:
    """Defer ``import numba`` until first fallback call while keeping ``.py_func``."""

    def __init__(self, py_func: Callable[..., Any]) -> None:
        self.py_func = py_func
        self._compiled: Any = None
        self._tried = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._tried:
            self._tried = True
            try:
                from numba import njit as _sim_njit  # type: ignore[import-untyped]

                self._compiled = _sim_njit(cache=True)(self.py_func)
            except ImportError:
                self._compiled = None
        fn = self._compiled if self._compiled is not None else self.py_func
        return fn(*args, **kwargs)


def _bin_ud_kernel_trapezoids_py(
    x0_v: np.ndarray,
    x1_v: np.ndarray,
    sl_v: np.ndarray,
    f0_v: np.ndarray,
    f1_v: np.ndarray,
    dx_f: float,
    j_min: int,
    n_vals: int,
) -> np.ndarray:
    vals = np.zeros(n_vals, dtype=np.float64)
    inv_dx = 1.0 / dx_f
    n_seg = x0_v.shape[0]
    for i in range(n_seg):
        x0_i = x0_v[i]
        x1_i = x1_v[i]
        sl_i = sl_v[i]
        f0_i = f0_v[i]
        f1_i = f1_v[i]
        m = int(math.floor(0.5 * (x0_i + x1_i) * inv_dx))
        s0 = (x0_i - m * dx_f) * inv_dx
        s1 = (x1_i - m * dx_f) * inv_dx
        ir = (sl_i * inv_dx) * ((f0_i * (2.0 * s0 + s1) + f1_i * (s0 + 2.0 * s1)) / 6.0)
        il = (sl_i * inv_dx) * (0.5 * (f0_i + f1_i)) - ir
        idx_l = m - j_min
        if 0 <= idx_l < n_vals:
            vals[idx_l] += il
        idx_r = idx_l + 1
        if 0 <= idx_r < n_vals:
            vals[idx_r] += ir
    return vals


_bin_ud_kernel_trapezoids_njit = _LazySimNjit(_bin_ud_kernel_trapezoids_py)


def _bin_ud_kernel_trapezoids(
    x0_v: np.ndarray,
    x1_v: np.ndarray,
    sl_v: np.ndarray,
    f0_v: np.ndarray,
    f1_v: np.ndarray,
    dx_f: float,
    j_min: int,
    n_vals: int,
) -> np.ndarray:
    from crystra.physics._native_bridge import get_native_physics

    phys = get_native_physics()
    if phys is not None:
        return phys.bin_ud_kernel_trapezoids_native(
            np.ascontiguousarray(x0_v, dtype=np.float64),
            np.ascontiguousarray(x1_v, dtype=np.float64),
            np.ascontiguousarray(sl_v, dtype=np.float64),
            np.ascontiguousarray(f0_v, dtype=np.float64),
            np.ascontiguousarray(f1_v, dtype=np.float64),
            float(dx_f),
            int(j_min),
            int(n_vals),
        )
    return _bin_ud_kernel_trapezoids_njit(x0_v, x1_v, sl_v, f0_v, f1_v, dx_f, j_min, n_vals)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeakRecord:
    """Single evaluated Bragg/profile reflection record inside a simulated phase."""

    h: int | None
    k: int | None
    l: int | None
    mult: int
    d_spacing: float | None
    two_theta_unshifted: float
    two_theta_deg: float
    f2: float
    scale_pks: float
    intensity: float


@dataclass(frozen=True)
class PhaseProfile:
    """Simulated per-phase diffraction profile and peak metadata."""

    phase_name: str
    phase_kind: Literal["str", "hkl_Is", "d_Is", "xo_Is"]
    y_calc: np.ndarray
    peaks: tuple[PeakRecord, ...]
    hkls: HklTable | None = None
    f2: np.ndarray | None = None
    scale_x: np.ndarray | None = None
    used_peak_buffer: bool = False


class _ScopedParamsView:
    __slots__ = ("_inner", "all_params")

    def __init__(self, inner: Any, scoped_params: list[ParamDef]) -> None:
        self._inner = inner
        self.all_params = scoped_params

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ScopedDocView:
    __slots__ = ("_inner", "params")

    def __init__(self, inner: Any, scoped_params: list[ParamDef]) -> None:
        self._inner = inner
        self.params = _ScopedParamsView(inner.params, scoped_params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "params"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


def _get_scoped_doc_for_compile(
    doc: InpDocument,
    target_xdd: AstNode | None,
    phase_node: AstNode,
) -> Any:
    all_params = doc.params.all_params
    cached_n = getattr(doc, "_sim_params_count", -1)
    by_owner = getattr(doc, "_sim_params_by_owner", None)
    root_ids = getattr(doc, "_sim_root_conv_ids", None)
    root_params = getattr(doc, "_sim_root_conv_params", None)
    if by_owner is None or cached_n != len(all_params) or root_params is None or root_ids is None:
        by_owner = {}
        for p in all_params:
            by_owner.setdefault(id(p.owner_node), []).append(p)
        root_ids = {id(doc.root), id(None)}
        for ch in doc.root.children:
            if not isinstance(ch, (XddNode, StrNode, HklIsNode, DIsNode, XoIsNode)) and ch.node_type != "xdd_scr":
                for sub in ch.iter_subtree():
                    root_ids.add(id(sub))
        root_params = []
        for nid in root_ids:
            root_params.extend(by_owner.get(nid, ()))
        setattr(doc, "_sim_params_by_owner", by_owner)
        setattr(doc, "_sim_params_count", len(all_params))
        setattr(doc, "_sim_root_conv_ids", root_ids)
        setattr(doc, "_sim_root_conv_params", root_params)

    scoped: list[ParamDef] = list(root_params)
    seen_ids: set[int] = set(root_ids)
    if target_xdd is not None:
        tx_id = id(target_xdd)
        if tx_id not in seen_ids:
            seen_ids.add(tx_id)
            scoped.extend(by_owner.get(tx_id, ()))
        for ch in target_xdd.children:
            if not isinstance(ch, (StrNode, HklIsNode, DIsNode, XoIsNode)):
                for sub in ch.iter_subtree():
                    nid = id(sub)
                    if nid not in seen_ids:
                        seen_ids.add(nid)
                        scoped.extend(by_owner.get(nid, ()))
    for sub in phase_node.iter_subtree():
        nid = id(sub)
        if nid not in seen_ids:
            seen_ids.add(nid)
            scoped.extend(by_owner.get(nid, ()))
    return _ScopedDocView(doc, scoped)


@dataclass
class PhaseContext:
    """Complete physical, structural, and instrumental context for simulating one phase."""

    phase_kind: Literal["str", "hkl_Is", "d_Is", "xo_Is"] = "str"
    phase_name: str = ""
    doc: InpDocument | None = None
    phase_node: AstNode | None = None
    xdd_node: AstNode | None = None
    state: dict[str, Any] = field(default_factory=dict)
    cell: UnitCell | None = None
    sg: SpaceGroup | None = None
    mag_sg: ShubnikovGroup | None = None
    sites: tuple[SiteModel, ...] = ()
    scale: float = 1.0
    scale_occ: float = 1.0
    radiation: str = "xray"
    wavelength: float | None = None
    flack: float | None = None
    no_f11: bool = False
    nine_param: bool = False
    use_tube_dispersion: bool = False
    ignore_friedel_differences: bool | None = None
    merge_friedel: bool = True
    site_tol: float = 1e-6
    omit_hkls: tuple[tuple[int, int, int], ...] = ()
    atom_overrides: dict[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None
    emission: EmissionProfile | None = None
    peak_type: PeakTypeSpec | None = None
    fpa_spec: FpaPipelineSpec | None = None
    corr_spec: CorrectionsSpec | None = None
    march_dollase: MarchDollaseSpec | None = None
    spherical_harmonics: SphericalHarmonicsSpec | None = None
    wppm_ops: tuple[WppmConvOp, ...] = ()
    explicit_peaks: tuple[dict[str, Any], ...] = ()
    use_peak_buffer: bool = False
    rs_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM
    rp_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM
    x_calculation_step: float | None = None
    convolution_step: float = 1.0
    peak_calc_step: float | None = None
    extra_x_left: float = 0.5
    extra_x_right: float = 0.5
    capillary_beam_mode: Literal["parallel", "divergent", "convergent"] | None = None
    lpsd_spill_correct: bool | None = None
    has_hkl_dependent_profile: bool = False
    has_hkl_dependent_wppm: bool = False
    _has_angle_dependent_wppm: bool = False
    pk_xo_param: ParamDef | None = None
    energy_f1_f11_param: ParamDef | None = None
    x_calc_step_param: ParamDef | None = None
    conv_step_param: ParamDef | None = None
    _peak_type_template: PeakTypeTemplate | None = field(default=None, repr=False, compare=False)
    _conv_template: ConvPipelineTemplate | None = field(default=None, repr=False, compare=False)
    _bound_peak_type: BoundPeakType | None = field(default=None, repr=False, compare=False)
    _bound_conv: BoundConvPipeline | None = field(default=None, repr=False, compare=False)
    _eval_cache: dict[int, float] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_ast(
        cls,
        doc: InpDocument,
        phase_node: AstNode,
        *,
        xdd_node: AstNode | None = None,
        state: Mapping[str, Any] | None = None,
        lam_a: float | None = None,
        emission: EmissionProfile | None = None,
        radiation: str | None = None,
        data_reg: DataRegistry | None = None,
        use_peak_buffer: bool | None = None,
    ) -> PhaseContext:
        """Build a ``PhaseContext`` from a parsed ``InpDocument`` phase AST node."""
        target_xdd = _resolve_xdd_for_phase(doc, phase_node, xdd_node)
        scope_chain = _build_lookup_chain(doc, phase_node=phase_node, xdd_node=target_xdd)
        merged_state = dict(state) if state is not None else {}

        # 1. Resolve goniometer radii (default Rs = Rp = 173.0 mm when omitted)
        rs_mm, rp_mm, _has_rs, _has_rp = _resolve_radii_from_chain(
            scope_chain, doc, state=merged_state
        )

        # 2. Resolve radiation mode
        if radiation is not None:
            eff_radiation = str(radiation)
        elif (
            _find_flag_in_chain(scope_chain, "neutron_data")
            or getattr(target_xdd, "is_neutron", False)
            or (
                not _find_flag_in_chain(scope_chain, "x_ray_data")
                and (
                    str(getattr(target_xdd, "data_format", None) or "").lower() in ("tof_xye", "tof_gsas")
                    or _find_param_in_chain(scope_chain, "TOF_LAM") is not None
                    or _find_flag_in_chain(scope_chain, "TOF_x_axis_calibration")
                )
            )
        ):
            eff_radiation = "neutron"
        else:
            eff_radiation = "xray"

        # 3. Resolve EmissionProfile
        if emission is not None:
            eff_emission = emission
        else:
            lam_node = _find_lam_node_in_chain(scope_chain)
            if lam_node is not None:
                eff_emission = EmissionProfile.from_lam_node(
                    lam_node,
                    doc,
                    xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                    state=merged_state,
                )
            else:
                seed_lam = float(lam_a) if lam_a is not None else _DEFAULT_LAM_A
                _em_c = globals().setdefault("_UNIT_EMISSION_CACHE", {})
                eff_emission = _em_c.get(seed_lam)
                if eff_emission is None:
                    eff_emission = EmissionProfile.from_lines([(1.0, seed_lam, 0.001)])
                    if len(_em_c) > 64:
                        _em_c.clear()
                    _em_c[seed_lam] = eff_emission

        eff_lam = float(lam_a) if lam_a is not None else eff_emission.effective_wavelength()

        # 4. Resolve SpaceGroup and optional ShubnikovGroup
        sg: SpaceGroup | None = None
        mag_sg: ShubnikovGroup | None = None
        mag_sym_raw = getattr(phase_node, "mag_space_group", None) or phase_node.attrs.get("mag_space_group")
        if isinstance(mag_sym_raw, str) and mag_sym_raw.strip():
            mag_sg = ShubnikovGroup.from_symbol(mag_sym_raw.strip(), data_reg=data_reg)

        sg_sym_raw = getattr(phase_node, "space_group", None) or phase_node.attrs.get("space_group")
        if mag_sg is not None:
            sg = _space_group_from_shubnikov(mag_sg, data_reg=data_reg)
        elif isinstance(sg_sym_raw, str) and sg_sym_raw.strip():
            sg = SpaceGroup.from_symbol(sg_sym_raw.strip(), data_reg=data_reg)

        # 5. Evaluate lattice parameters via CAS and construct UnitCell
        cell = _build_unit_cell_from_phase(
            phase_node,
            doc,
            sg=sg,
            state=merged_state,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            lam_a=eff_lam,
        )
        if cell is not None:
            merged_state.setdefault("a", cell.a)
            merged_state.setdefault("b", cell.b)
            merged_state.setdefault("c", cell.c)
            merged_state.setdefault("al", cell.al)
            merged_state.setdefault("be", cell.be)
            merged_state.setdefault("ga", cell.ga)
            merged_state.setdefault("Lpa", cell.a)
            merged_state.setdefault("Lpb", cell.b)
            merged_state.setdefault("Lpc", cell.c)
            rl_m = cell.reciprocal_lengths
            merged_state.setdefault("A_star", rl_m[0])
            merged_state.setdefault("B_star", rl_m[1])
            merged_state.setdefault("C_star", rl_m[2])
            if not merged_state.get("cell_volume"):
                merged_state["cell_volume"] = cell.volume
            merged_state.setdefault("D_spacing", float(cell.d_spacing(1, 1, 1)))

        # 6. Build SiteModels with declaration-order occ -> trailing beq splitting
        sites = _extract_site_models(
            phase_node,
            doc,
            state=merged_state,
            cell=cell,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            lam_a=eff_lam,
            eval_cache={},
        )

        # 7. Phase kind, name, scale & structure-factor flags
        kind_raw = getattr(phase_node, "node_type", "str")
        if kind_raw not in _PHASE_NODE_TYPES:
            kind_raw = "str"
        phase_kind: Literal["str", "hkl_Is", "d_Is", "xo_Is"] = kind_raw  # type: ignore[assignment]
        phase_name = str(getattr(phase_node, "phase_name", None) or phase_node.attrs.get("phase_name") or phase_node.name or "")

        scale_val = 1.0
        scale_p = phase_node.node_params.get("scale")
        if isinstance(scale_p, ParamDef):
            scale_val = _eval_param(
                scale_p,
                doc,
                scope_node=phase_node,
                state=merged_state,
                cell=cell,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                lam_a=eff_lam,
            )

        flack_val: float | None = None
        flack_p = phase_node.node_params.get("Flack") or phase_node.attrs.get("Flack")
        if isinstance(flack_p, ParamDef):
            flack_val = _eval_param(
                flack_p,
                doc,
                scope_node=phase_node,
                state=merged_state,
                cell=cell,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                lam_a=eff_lam,
            )

        no_f11 = bool(_find_flag_in_chain(scope_chain, "no_f11"))
        use_tube_disp = bool(_find_flag_in_chain(scope_chain, "use_tube_dispersion_coefficients"))
        ignore_friedel: bool | None = (
            True if _find_flag_in_chain(scope_chain, "ignore_differences_in_Friedel_pairs") else None
        )
        dont_merge = bool(
            _find_flag_in_chain(scope_chain, "dont_merge_Friedel_pairs")
            or _find_flag_in_chain(scope_chain, "dont_merge_equivalent_reflections")
        )
        merge_friedel = not dont_merge

        omit_hkls = _extract_omit_hkls(phase_node)
        atom_overrides = _extract_atom_overrides(phase_node, doc, state=merged_state, lam_a=eff_lam)

        # 8. Grid/step attributes and defensive capillary/LPSD flags
        clean_state = (
            {k: v for k, v in merged_state.items() if k not in _VOLATILE_ANGLE_STATE_KEYS}
            if merged_state
            else merged_state
        )
        try:
            x_calc_step = _eval_opt_chain_param(
                scope_chain, "x_calculation_step", doc, state=clean_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam, th_rad=0.0
            )
        except (ExprEvalError, ZeroDivisionError):
            try:
                x_calc_step = _eval_opt_chain_param(
                    scope_chain, "x_calculation_step", doc, state=merged_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam
                )
            except (ExprEvalError, ZeroDivisionError):
                x_calc_step = None
        try:
            conv_step_v = _eval_opt_chain_param(
                scope_chain, "convolution_step", doc, state=clean_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam, th_rad=0.0
            )
        except (ExprEvalError, ZeroDivisionError):
            try:
                conv_step_v = _eval_opt_chain_param(
                    scope_chain, "convolution_step", doc, state=merged_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam
                )
            except (ExprEvalError, ZeroDivisionError):
                conv_step_v = None
        conv_step = conv_step_v if (conv_step_v is not None and conv_step_v > 0.0) else 1.0
        pk_step = (x_calc_step / conv_step) if (x_calc_step is not None and x_calc_step > 0.0) else None

        cap_beam_mode = _detect_capillary_beam_mode(scope_chain, doc)
        lpsd_spill = _detect_lpsd_spill(scope_chain, doc, state=merged_state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam)

        # 9. Corrections, Texture, FPA pipeline, PeakType, WPPM
        corr_raw = extract_corrections_from_ast(
            doc, phase_node=phase_node, xdd_node=target_xdd, state=clean_state
        )
        corr_spec = replace(corr_raw, rs_mm=rs_mm, lam_a=eff_lam)

        md_spec = extract_march_dollase_from_ast(
            doc, phase_node=phase_node, xdd_node=target_xdd, state=merged_state, cell=cell, sg=sg
        )
        sh_spec = extract_spherical_harmonics_from_ast(
            doc, phase_node=phase_node, xdd_node=target_xdd, state=merged_state, cell=cell, sg=sg
        )

        for sc_n in scope_chain:
            for idl_nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                merged_state.setdefault(str(idl_nm), 0.1)
                if clean_state is not None:
                    clean_state.setdefault(str(idl_nm), 0.1)
        merged_state.setdefault("__hkl_I_d2Th_dL_offset__", 0.0)
        if clean_state is not None:
            clean_state.setdefault("__hkl_I_d2Th_dL_offset__", 0.0)
        # Seed state with cell/lam/radii and fallback HKL/texture values for initial PeakType & FPA extraction
        seed_state = dict(clean_state) if clean_state is not None else {}
        seed_state["Lam"] = eff_lam
        seed_state["Rs"] = rs_mm
        seed_state["Rp"] = rp_mm

        phase_eval_cache: dict[int, float] = {}
        compile_doc = _get_scoped_doc_for_compile(doc, target_xdd, phase_node)
        pt_tmpl = PeakTypeTemplate.compile(None, compile_doc, phase_node=phase_node, xdd_node=target_xdd)
        x_calc_step_param = _find_param_or_attr_in_chain(scope_chain, "x_calculation_step")
        if x_calc_step_param is None and isinstance(pt_tmpl.x_calc_raw, ParamDef):
            x_calc_step_param = pt_tmpl.x_calc_raw
        conv_step_param = _find_param_or_attr_in_chain(scope_chain, "convolution_step")
        if conv_step_param is None and isinstance(pt_tmpl.conv_raw, ParamDef):
            conv_step_param = pt_tmpl.conv_raw
        has_dyn_x_calc = bool(
            (x_calc_step_param is not None and x_calc_step_param.expr is not None)
            or pt_tmpl.x_calc_angle_dep
        )
        has_dyn_conv_step = bool(
            (conv_step_param is not None and conv_step_param.expr is not None)
            or pt_tmpl.conv_angle_dep
        )
        has_dyn_pk_step = has_dyn_x_calc or has_dyn_conv_step
        seed_pk_step = None if has_dyn_pk_step else pk_step
        fallback_pk_step = (
            pk_step
            if (pk_step is not None and pk_step > 0.0)
            else (
                float(merged_state["Peak_Calculation_Step"])
                if (
                    merged_state
                    and "Peak_Calculation_Step" in merged_state
                    and isinstance(merged_state["Peak_Calculation_Step"], (int, float))
                )
                else 0.01
            )
        )
        seed_state["Peak_Calculation_Step"] = seed_pk_step if seed_pk_step is not None else fallback_pk_step
        if cell is not None:
            seed_state.setdefault("a", cell.a)
            seed_state.setdefault("b", cell.b)
            seed_state.setdefault("c", cell.c)
            seed_state.setdefault("al", cell.al)
            seed_state.setdefault("be", cell.be)
            seed_state.setdefault("ga", cell.ga)
            seed_state.setdefault("Lpa", cell.a)
            seed_state.setdefault("Lpb", cell.b)
            seed_state.setdefault("Lpc", cell.c)
            rl_seed = cell.reciprocal_lengths
            seed_state.setdefault("A_star", rl_seed[0])
            seed_state.setdefault("B_star", rl_seed[1])
            seed_state.setdefault("C_star", rl_seed[2])
            if not seed_state.get("cell_volume"):
                seed_state["cell_volume"] = cell.volume
            seed_state.setdefault("D_spacing", float(cell.d_spacing(1, 1, 1)))
        else:
            seed_state.setdefault("D_spacing", 2.0)
        seed_state.setdefault("H", 1.0)
        seed_state.setdefault("K", 1.0)
        seed_state.setdefault("L", 1.0)
        for sc_n in scope_chain:
            for idl_nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                seed_state.setdefault(str(idl_nm), 0.1)
        seed_state.setdefault("__hkl_I_d2Th_dL_offset__", 0.0)
        if md_spec is not None:
            for md_name in md_spec.param_names:
                seed_state.setdefault(md_name, 1.0)
        if sh_spec is not None:
            seed_state.setdefault(sh_spec.sh_name, 1.0)

        bound_pt = pt_tmpl.bind_theta(
            doc,
            state=seed_state,
            lam_a=eff_lam,
            eval_cache=phase_eval_cache,
            default_th_rad=math.radians(20.0),
        )
        pt_spec = bound_pt.eval_at(math.radians(20.0), peak_calc_step=seed_pk_step)
        _conv_cache = getattr(compile_doc, "_conv_tmpl_cache", None)
        if _conv_cache is None:
            _conv_cache = {}
            try:
                setattr(compile_doc, "_conv_tmpl_cache", _conv_cache)
            except Exception:
                _conv_cache = None
        _conv_ckey = (
            id(phase_node),
            id(target_xdd),
            True,
            cap_beam_mode,
            lpsd_spill,
            len(phase_node.children) if phase_node is not None else 0,
            len(target_xdd.children) if target_xdd is not None else 0,
        )
        conv_tmpl = _conv_cache.get(_conv_ckey) if _conv_cache is not None else None
        if conv_tmpl is None:
            conv_tmpl = ConvPipelineTemplate.compile(
                compile_doc,
                phase_node=phase_node,
                xdd_node=target_xdd,
                include_xdd_fit_objs=True,
                cap_beam_mode=cap_beam_mode,
                lpsd_spill=lpsd_spill,
                skip_absorption_edge=True,
                apply_capillary_attenuation=True,
                use_rp_for_capillary=True,
                capillary_discrete_step_scaling=True,
            )
            if _conv_cache is not None:
                _conv_cache[_conv_ckey] = conv_tmpl

        fpa_spec = _build_simulator_fpa_spec(
            doc,
            phase_node=phase_node,
            xdd_node=target_xdd,
            state=seed_state,
            peak_calc_step=seed_pk_step,
            lam_a=eff_lam,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            cap_beam_mode=cap_beam_mode,
            lpsd_spill=lpsd_spill,
            pt_template=pt_tmpl,
            conv_template=conv_tmpl,
            bound_pt=bound_pt,
            eval_cache=phase_eval_cache,
        )

        wppm_ops: tuple[WppmConvOp, ...] = ()
        has_wppm_nodes = any(
            isinstance(ch, ConvNode) and ch.conv_kind == "WPPM_ft_conv"
            for n in scope_chain
            for ch in n.children
        )
        if has_wppm_nodes:
            if not _scope_has_hkl_dependence(scope_chain, doc, set(), include_wppm=True):
                wppm_ops = tuple(
                    extract_wppm_ops_from_ast(
                        doc,
                        phase_node=phase_node,
                        xdd_node=target_xdd,
                        state=seed_state,
                        th_rad=math.radians(20.0),
                        lam_a=eff_lam,
                        cell=cell,
                    )
                )
            else:
                wppm_seed_state = dict(seed_state)
                wppm_seed_state.setdefault("H", 1.0)
                wppm_seed_state.setdefault("K", 1.0)
                wppm_seed_state.setdefault("L", 1.0)
                if cell is not None:
                    wppm_seed_state.setdefault("D_spacing", float(cell.d_spacing(1, 1, 1)))
                wppm_ops = tuple(
                    extract_wppm_ops_from_ast(
                        doc,
                        phase_node=phase_node,
                        xdd_node=target_xdd,
                        state=wppm_seed_state,
                        hkl=(1.0, 1.0, 1.0),
                        d_spacing=wppm_seed_state.get("D_spacing"),
                        th_rad=math.radians(20.0),
                        lam_a=eff_lam,
                        cell=cell,
                    )
                )

        explicit_peaks = _extract_explicit_peaks(phase_node, phase_kind)

        tex_names: set[str] = set()
        if md_spec is not None:
            tex_names.update(md_spec.param_names)
        if sh_spec is not None:
            tex_names.add(sh_spec.sh_name)

        has_hkl_prof = _scope_has_hkl_dependence(scope_chain, doc, tex_names, include_wppm=False)
        has_hkl_wppm = bool(has_wppm_nodes and _scope_has_hkl_dependence(scope_chain, doc, tex_names, include_wppm=True))
        has_ang_wppm = bool(has_wppm_nodes and _wppm_has_angle_dependence(scope_chain, doc))
        pk_xo_param = None if phase_kind == "xo_Is" else _find_param_or_attr_in_chain(scope_chain, "pk_xo")
        energy_f1_f11_param = _find_param_or_attr_in_chain(scope_chain, "d_spacing_to_energy_in_eV_for_f1_f11")

        if use_peak_buffer is None:
            eff_peak_buffer = bool(
                (
                    (pt_spec.peak_buffer_step is not None and pt_spec.peak_buffer_step > 0.0)
                    or (fpa_spec is not None and fpa_spec.peak_buffer_based_on is not None)
                )
                and pk_xo_param is None
                and not has_dyn_pk_step
            )
        else:
            eff_peak_buffer = bool(use_peak_buffer) and (pk_xo_param is None) and (not has_dyn_pk_step)

        return cls(
            phase_kind=phase_kind,
            phase_name=phase_name,
            doc=doc,
            phase_node=phase_node,
            xdd_node=target_xdd,
            state=clean_state if clean_state is not None else {},
            cell=cell,
            sg=sg,
            mag_sg=mag_sg,
            sites=sites,
            scale=scale_val,
            scale_occ=1.0,
            radiation=eff_radiation,
            wavelength=eff_lam,
            flack=flack_val,
            no_f11=no_f11,
            nine_param=False,
            use_tube_dispersion=use_tube_disp,
            ignore_friedel_differences=ignore_friedel,
            merge_friedel=merge_friedel,
            omit_hkls=omit_hkls,
            atom_overrides=atom_overrides,
            emission=eff_emission,
            peak_type=pt_spec,
            fpa_spec=fpa_spec,
            corr_spec=corr_spec,
            march_dollase=md_spec,
            spherical_harmonics=sh_spec,
            wppm_ops=wppm_ops,
            explicit_peaks=explicit_peaks,
            use_peak_buffer=eff_peak_buffer,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            x_calculation_step=x_calc_step,
            convolution_step=conv_step,
            peak_calc_step=pk_step,
            extra_x_left=corr_spec.extra_x_left,
            extra_x_right=corr_spec.extra_x_right,
            capillary_beam_mode=cap_beam_mode,
            lpsd_spill_correct=lpsd_spill,
            has_hkl_dependent_profile=has_hkl_prof,
            has_hkl_dependent_wppm=has_hkl_wppm,
            _has_angle_dependent_wppm=has_ang_wppm,
            pk_xo_param=pk_xo_param,
            energy_f1_f11_param=energy_f1_f11_param,
            x_calc_step_param=x_calc_step_param,
            conv_step_param=conv_step_param,
            _peak_type_template=pt_tmpl,
            _conv_template=conv_tmpl,
            _bound_peak_type=bound_pt,
            _bound_conv=fpa_spec._bound_conv,
            _eval_cache=phase_eval_cache,
        )


@dataclass(frozen=True)
class _SiteTemplate:
    site_node: SiteNode
    site_name: str
    x_p: ParamDef | None
    y_p: ParamDef | None
    z_p: ParamDef | None
    has_adps: bool
    adp_ps: tuple[ParamDef | None, ...]
    site_params: tuple[ParamDef, ...]
    occupancies: tuple[tuple[str, Any], ...]
    fallback_beq_p: ParamDef | None


@dataclass
class PhaseTemplate:
    """One-time compiled static/structural template for fast per-theta ``PhaseContext`` binding."""

    doc: InpDocument
    phase_node: AstNode
    target_xdd: AstNode | None
    scope_chain: tuple[AstNode, ...]
    phase_kind: Literal["str", "hkl_Is", "d_Is", "xo_Is"]
    phase_name: str
    sg: SpaceGroup | None
    mag_sg: ShubnikovGroup | None
    eff_radiation: str
    lam_node: LamNode | None
    rs_p: ParamDef | None
    rp_p: ParamDef | None
    rad_p: ParamDef | None
    scale_p: ParamDef | None
    flack_p: ParamDef | None
    no_f11: bool
    use_tube_disp: bool
    ignore_friedel: bool | None
    merge_friedel: bool
    omit_hkls: tuple[tuple[int, int, int], ...]
    has_atom_overrides: bool
    cell_entries: dict[str, ParamDef | float]
    any_cell_expr: bool
    site_templates: tuple[_SiteTemplate, ...]
    explicit_peaks: tuple[dict[str, Any], ...]
    cap_beam_mode: Literal["parallel", "divergent", "convergent"] | None
    lpsd_spill_param: ParamDef | None
    lpsd_spill_const: bool | None
    x_calc_entry: ParamDef | float | None
    conv_step_entry: ParamDef | float | None
    corr_template: CorrectionsTemplate
    has_md: bool
    has_sh: bool
    pt_template: PeakTypeTemplate
    conv_template: ConvPipelineTemplate
    has_wppm_nodes: bool
    has_hkl_prof: bool
    has_hkl_wppm: bool
    has_ang_wppm: bool
    pk_xo_param: ParamDef | None
    energy_f1_f11_param: ParamDef | None
    x_calc_step_param: ParamDef | None
    conv_step_param: ParamDef | None
    idl_names: tuple[str, ...]
    tol_p: ParamDef | None
    based_on_p: ParamDef | None
    arca_p: ParamDef | None
    ymin_p: ParamDef | None
    static_emission: EmissionProfile | None = None
    _site_eval_warnings_done: bool = False
    sites_dep_cell: bool = True

    @classmethod
    def compile(
        cls,
        doc: InpDocument,
        phase_node: AstNode,
        *,
        xdd_node: AstNode | None = None,
        data_reg: DataRegistry | None = None,
    ) -> PhaseTemplate:
        target_xdd = _resolve_xdd_for_phase(doc, phase_node, xdd_node)
        scope_chain = tuple(_build_lookup_chain(doc, phase_node=phase_node, xdd_node=target_xdd))

        rs_p = _find_param_in_chain(scope_chain, "Rs")
        rp_p = _find_param_in_chain(scope_chain, "Rp")
        rad_p = _find_param_in_chain(scope_chain, "Radius")

        if (
            _find_flag_in_chain(scope_chain, "neutron_data")
            or getattr(target_xdd, "is_neutron", False)
            or (
                not _find_flag_in_chain(scope_chain, "x_ray_data")
                and (
                    str(getattr(target_xdd, "data_format", None) or "").lower() in ("tof_xye", "tof_gsas")
                    or _find_param_in_chain(scope_chain, "TOF_LAM") is not None
                    or _find_flag_in_chain(scope_chain, "TOF_x_axis_calibration")
                )
            )
        ):
            eff_radiation = "neutron"
        else:
            eff_radiation = "xray"

        lam_node = _find_lam_node_in_chain(scope_chain)

        sg: SpaceGroup | None = None
        mag_sg: ShubnikovGroup | None = None
        mag_sym_raw = getattr(phase_node, "mag_space_group", None) or phase_node.attrs.get("mag_space_group")
        if isinstance(mag_sym_raw, str) and mag_sym_raw.strip():
            mag_sg = ShubnikovGroup.from_symbol(mag_sym_raw.strip(), data_reg=data_reg)
        sg_sym_raw = getattr(phase_node, "space_group", None) or phase_node.attrs.get("space_group")
        if mag_sg is not None:
            sg = _space_group_from_shubnikov(mag_sg, data_reg=data_reg)
        elif isinstance(sg_sym_raw, str) and sg_sym_raw.strip():
            sg = SpaceGroup.from_symbol(sg_sym_raw.strip(), data_reg=data_reg)

        kind_raw = getattr(phase_node, "node_type", "str")
        if kind_raw not in _PHASE_NODE_TYPES:
            kind_raw = "str"
        phase_kind: Literal["str", "hkl_Is", "d_Is", "xo_Is"] = kind_raw  # type: ignore[assignment]
        phase_name = str(getattr(phase_node, "phase_name", None) or phase_node.attrs.get("phase_name") or phase_node.name or "")

        scale_p_raw = phase_node.node_params.get("scale")
        scale_p = scale_p_raw if isinstance(scale_p_raw, ParamDef) else None
        flack_raw = phase_node.node_params.get("Flack") or phase_node.attrs.get("Flack")
        flack_p = flack_raw if isinstance(flack_raw, ParamDef) else None

        no_f11 = bool(_find_flag_in_chain(scope_chain, "no_f11"))
        use_tube_disp = bool(_find_flag_in_chain(scope_chain, "use_tube_dispersion_coefficients"))
        ignore_friedel: bool | None = (
            True if _find_flag_in_chain(scope_chain, "ignore_differences_in_Friedel_pairs") else None
        )
        dont_merge = bool(
            _find_flag_in_chain(scope_chain, "dont_merge_Friedel_pairs")
            or _find_flag_in_chain(scope_chain, "dont_merge_equivalent_reflections")
        )
        merge_friedel = not dont_merge
        omit_hkls = _extract_omit_hkls(phase_node)
        has_atom_overrides = any(
            isinstance(ch, DirectiveNode) and ch.keyword == "f0_f1_f11_atom"
            for ch in phase_node.children
        )

        # Pre-collect cell entries once
        cell_entries: dict[str, ParamDef | float] = {}
        _phase_owner_params = doc.params.params_by_owner_id(id(phase_node))
        for key in ("a", "b", "c", "al", "be", "ga"):
            p = phase_node.node_params.get(key)
            if isinstance(p, ParamDef):
                cell_entries[key] = p
            elif (
                key in phase_node.attrs
                and isinstance(phase_node.attrs[key], (int, float))
                and not isinstance(phase_node.attrs[key], bool)
            ):
                cell_entries[key] = float(phase_node.attrs[key])
            else:
                for gp in _phase_owner_params:
                    if gp.keyword == key:
                        cell_entries[key] = gp
                        break
        any_cell_expr = any(isinstance(entry, ParamDef) and entry.expr is not None for entry in cell_entries.values())

        # Pre-index site nodes & their owner params once (avoids scanning doc.params.all_params per eval)
        site_nodes: list[SiteNode] = [ch for ch in phase_node.children if isinstance(ch, SiteNode)]
        site_id_map: dict[int, list[ParamDef]] = {
            id(ch): list(doc.params.params_by_owner_id(id(ch))) for ch in site_nodes
        }

        adp_keys = ("u11", "u22", "u33", "u12", "u13", "u23")
        site_tmpls: list[_SiteTemplate] = []
        for ch in site_nodes:
            has_adps = bool(ch.adps) or any(k in ch.node_params for k in adp_keys)
            adp_ps: tuple[ParamDef | None, ...] = ()
            if has_adps:
                adp_list: list[ParamDef | None] = []
                for k in adp_keys:
                    ap = ch.adps.get(k)
                    if ap is None:
                        np_v = ch.node_params.get(k)
                        ap = np_v if isinstance(np_v, ParamDef) else None
                    adp_list.append(ap)
                adp_ps = tuple(adp_list)
            xp = ch.node_params.get("x")
            yp = ch.node_params.get("y")
            zp = ch.node_params.get("z")
            fb_beq = ch.node_params.get("beq")
            site_tmpls.append(
                _SiteTemplate(
                    site_node=ch,
                    site_name=ch.site_name,
                    x_p=xp if isinstance(xp, ParamDef) else None,
                    y_p=yp if isinstance(yp, ParamDef) else None,
                    z_p=zp if isinstance(zp, ParamDef) else None,
                    has_adps=has_adps,
                    adp_ps=adp_ps,
                    site_params=tuple(site_id_map[id(ch)]),
                    occupancies=tuple(ch.occupancies),
                    fallback_beq_p=fb_beq if isinstance(fb_beq, ParamDef) else None,
                )
            )

        explicit_peaks = _extract_explicit_peaks(phase_node, phase_kind)

        def _chain_entry(key: str) -> ParamDef | float | None:
            for node in scope_chain:
                p = node.node_params.get(key)
                if isinstance(p, ParamDef):
                    return p
                if key in node.attrs and isinstance(node.attrs[key], (int, float)) and not isinstance(node.attrs[key], bool):
                    return float(node.attrs[key])
            return None

        x_calc_entry = _chain_entry("x_calculation_step")
        conv_step_entry = _chain_entry("convolution_step")

        cap_beam_mode = _detect_capillary_beam_mode(scope_chain, doc)
        lpsd_spill_param = _find_param_in_chain(scope_chain, "lpsd_beam_spill_correct_intensity")
        lpsd_spill_const: bool | None = None
        if lpsd_spill_param is None:
            lpsd_spill_const = _detect_lpsd_spill(scope_chain, doc, state=None, rs_mm=_DEFAULT_GONIOMETER_RADIUS_MM, rp_mm=_DEFAULT_GONIOMETER_RADIUS_MM, lam_a=_DEFAULT_LAM_A)

        corr_template = CorrectionsTemplate.compile(doc, phase_node=phase_node, xdd_node=target_xdd)

        search_tex = phase_node or target_xdd or doc.root
        has_md = any(isinstance(ch, DirectiveNode) and ch.keyword == "march_dollase" for ch in search_tex.children)
        has_sh = any(isinstance(ch, DirectiveNode) and ch.keyword == "spherical_harmonics_hkl" for ch in search_tex.children)

        pt_template = PeakTypeTemplate.compile(None, doc, phase_node=phase_node, xdd_node=target_xdd)
        _conv_cache2 = getattr(doc, "_conv_tmpl_cache", None)
        if _conv_cache2 is None:
            _conv_cache2 = {}
            try:
                setattr(doc, "_conv_tmpl_cache", _conv_cache2)
            except Exception:
                _conv_cache2 = None
        _conv_ckey2 = (
            id(phase_node),
            id(target_xdd),
            True,
            cap_beam_mode,
            lpsd_spill_const,
            len(phase_node.children) if phase_node is not None else 0,
            len(target_xdd.children) if target_xdd is not None else 0,
        )
        conv_template = _conv_cache2.get(_conv_ckey2) if _conv_cache2 is not None else None
        if conv_template is None:
            conv_template = ConvPipelineTemplate.compile(
                doc,
                phase_node=phase_node,
                xdd_node=target_xdd,
                include_xdd_fit_objs=True,
                cap_beam_mode=cap_beam_mode,
                lpsd_spill=lpsd_spill_const,
                skip_absorption_edge=True,
                apply_capillary_attenuation=True,
                use_rp_for_capillary=True,
                capillary_discrete_step_scaling=True,
            )
            if _conv_cache2 is not None:
                _conv_cache2[_conv_ckey2] = conv_template

        has_wppm_nodes = any(
            isinstance(ch, ConvNode) and ch.conv_kind == "WPPM_ft_conv"
            for n in scope_chain
            for ch in n.children
        )

        tex_names: set[str] = set()
        if has_md:
            for ch in search_tex.children:
                if isinstance(ch, DirectiveNode) and ch.keyword == "march_dollase" and len(ch.args) >= 5:
                    tex_names.add(str(ch.name or ch.args[0]))
        if has_sh:
            for ch in search_tex.children:
                if isinstance(ch, DirectiveNode) and ch.keyword == "spherical_harmonics_hkl":
                    tex_names.add(str(ch.name or "sh"))

        has_hkl_prof = _scope_has_hkl_dependence(scope_chain, doc, tex_names, include_wppm=False)
        has_hkl_wppm = bool(has_wppm_nodes and _scope_has_hkl_dependence(scope_chain, doc, tex_names, include_wppm=True))
        has_ang_wppm = bool(has_wppm_nodes and _wppm_has_angle_dependence(scope_chain, doc))
        pk_xo_param = None if phase_kind == "xo_Is" else _find_param_or_attr_in_chain(scope_chain, "pk_xo")
        energy_f1_f11_param = _find_param_or_attr_in_chain(scope_chain, "d_spacing_to_energy_in_eV_for_f1_f11")
        x_calc_step_param = _find_param_or_attr_in_chain(scope_chain, "x_calculation_step")
        if x_calc_step_param is None and isinstance(pt_template.x_calc_raw, ParamDef):
            x_calc_step_param = pt_template.x_calc_raw
        conv_step_param = _find_param_or_attr_in_chain(scope_chain, "convolution_step")
        if conv_step_param is None and isinstance(pt_template.conv_raw, ParamDef):
            conv_step_param = pt_template.conv_raw
        if x_calc_entry is None and pt_template.x_calc_raw is not None:
            x_calc_entry = pt_template.x_calc_raw
        if conv_step_entry is None and pt_template.conv_raw is not None:
            conv_step_entry = pt_template.conv_raw

        idl_list: list[str] = []
        for sc_n in scope_chain:
            for idl_nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                if str(idl_nm) not in idl_list:
                    idl_list.append(str(idl_nm))

        # Pre-find FpaPipelineSpec params once
        fpa_chain: list[AstNode] = []
        for cand in (phase_node, target_xdd, doc.root):
            if cand is not None and all(cand is not s for s in fpa_chain):
                fpa_chain.append(cand)

        def _fpa_p(key: str) -> ParamDef | None:
            for n in fpa_chain:
                v = n.node_params.get(key)
                if isinstance(v, ParamDef):
                    return v
            return None

        sites_dep_cell = _site_templates_depend_on_cell(site_tmpls, doc, phase_node)
        return cls(
            doc=doc,
            phase_node=phase_node,
            target_xdd=target_xdd,
            scope_chain=scope_chain,
            phase_kind=phase_kind,
            phase_name=phase_name,
            sg=sg,
            mag_sg=mag_sg,
            eff_radiation=eff_radiation,
            lam_node=lam_node,
            rs_p=rs_p,
            rp_p=rp_p,
            rad_p=rad_p,
            scale_p=scale_p,
            flack_p=flack_p,
            no_f11=no_f11,
            use_tube_disp=use_tube_disp,
            ignore_friedel=ignore_friedel,
            merge_friedel=merge_friedel,
            omit_hkls=omit_hkls,
            has_atom_overrides=has_atom_overrides,
            cell_entries=cell_entries,
            any_cell_expr=any_cell_expr,
            site_templates=tuple(site_tmpls),
            explicit_peaks=explicit_peaks,
            cap_beam_mode=cap_beam_mode,
            lpsd_spill_param=lpsd_spill_param,
            lpsd_spill_const=lpsd_spill_const,
            x_calc_entry=x_calc_entry,
            conv_step_entry=conv_step_entry,
            corr_template=corr_template,
            has_md=has_md,
            has_sh=has_sh,
            pt_template=pt_template,
            conv_template=conv_template,
            has_wppm_nodes=has_wppm_nodes,
            has_hkl_prof=has_hkl_prof,
            has_hkl_wppm=has_hkl_wppm,
            has_ang_wppm=has_ang_wppm,
            pk_xo_param=pk_xo_param,
            energy_f1_f11_param=energy_f1_f11_param,
            x_calc_step_param=x_calc_step_param,
            conv_step_param=conv_step_param,
            idl_names=tuple(idl_list),
            tol_p=_fpa_p("peak_buffer_based_on_tol"),
            based_on_p=_fpa_p("peak_buffer_based_on"),
            arca_p=_fpa_p("aberration_range_change_allowed"),
            ymin_p=_fpa_p("numerical_lor_ymin_on_ymax"),
            sites_dep_cell=sites_dep_cell,
        )

    def eval_sites_only(
        self,
        *,
        state: Mapping[str, Any] | None = None,
        cell: UnitCell | None = None,
        rs_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
        rp_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
        lam_a: float = _DEFAULT_LAM_A,
        eval_cache: dict[int, float] | None = None,
    ) -> tuple[SiteModel, ...]:
        doc = self.doc
        merged_state = state if state is not None else {}
        phase_cache = eval_cache if eval_cache is not None else {}

        _sites_have_expr = getattr(self, "_sites_have_any_expr", None)
        if _sites_have_expr is None:
            _sites_have_expr = False
            for _st_r in self.site_templates:
                if (
                    (_st_r.x_p is not None and _st_r.x_p.expr is not None)
                    or (_st_r.y_p is not None and _st_r.y_p.expr is not None)
                    or (_st_r.z_p is not None and _st_r.z_p.expr is not None)
                    or (_st_r.fallback_beq_p is not None and _st_r.fallback_beq_p.expr is not None)
                    or (_st_r.has_adps and any(_ap is not None and _ap.expr is not None for _ap in _st_r.adp_ps))
                    or any(_sp_r.keyword in ("occ", "beq") and _sp_r.expr is not None for _sp_r in _st_r.site_params)
                    or any(isinstance(_occ_r, ParamDef) and _occ_r.expr is not None for _, _occ_r in _st_r.occupancies)
                ):
                    _sites_have_expr = True
                    break
            object.__setattr__(self, "_sites_have_any_expr", _sites_have_expr)

        _act_ao_b = getattr(doc, "_active_attr_overrides", None)
        _can_sites_cache = (
            not _sites_have_expr
            and not _act_ao_b
            and not getattr(doc, "_active_phase_attr_overrides", None)
            and not getattr(doc, "_active_name_overrides", None)
        )
        _sites_ck: tuple[Any, ...] | None = None
        if _can_sites_cache:
            _sc_meta = getattr(self, "_sites_cache_meta", None)
            _doc_ver_sc = getattr(doc.params, "_version", 0)
            if _sc_meta is None or _sc_meta[0] != id(doc) or _sc_meta[1] != _doc_ver_sc:
                _s_pds: list[ParamDef] = []
                _s_seen: set[int] = set()
                _s_nms: set[str] = set()
                _s_ok = True
                _dyn_s_vars = frozenset({"Iter", "Cycle", "Cycle_Iter", "T", "R", "Rand"})
                _dyn_s_fns = frozenset({"Get", "Get_From_String", "Rand"})
                _q_s: list[ParamDef] = []

                def _push_spd(pd_x: Any) -> None:
                    nonlocal _s_ok
                    if not _s_ok or pd_x is None:
                        return
                    if isinstance(pd_x, ParamDef):
                        if "val_on_continue" in pd_x.attrs:
                            _s_ok = False
                            return
                        if id(pd_x) not in _s_seen:
                            _s_seen.add(id(pd_x))
                            _s_pds.append(pd_x)
                            _q_s.append(pd_x)

                for _st_r in self.site_templates:
                    _push_spd(_st_r.x_p)
                    _push_spd(_st_r.y_p)
                    _push_spd(_st_r.z_p)
                    _push_spd(_st_r.fallback_beq_p)
                    if _st_r.has_adps:
                        for _ap_r in _st_r.adp_ps:
                            _push_spd(_ap_r)
                    for _sp_r in _st_r.site_params:
                        if _sp_r.keyword in ("occ", "beq"):
                            _push_spd(_sp_r)
                    for _, _occ_r in _st_r.occupancies:
                        if isinstance(_occ_r, ParamDef):
                            _push_spd(_occ_r)
                while _q_s and _s_ok:
                    _pd_cur = _q_s.pop()
                    if _pd_cur.expr is not None:
                        _sc_cur = _pd_cur.owner_node or _pd_cur.scope_node
                        _fns_fn = getattr(_pd_cur.expr, "referenced_funcs", None)
                        if _fns_fn is not None and any(_fn in _dyn_s_fns for _fn in _fns_fn()):
                            _s_ok = False
                            break
                        for _rn_s in _pd_cur.expr.referenced_vars(doc.functions):
                            if _rn_s in _dyn_s_vars:
                                _s_ok = False
                                break
                            _s_nms.add(_rn_s)
                            _sub_s = doc._lookup_param_in_scope(_rn_s, _sc_cur)
                            _push_spd(_sub_s)
                _sc_meta = (
                    id(doc),
                    _doc_ver_sc,
                    _s_ok,
                    tuple(_s_pds),
                    tuple(sorted(_s_nms)),
                )
                object.__setattr__(self, "_sites_cache_meta", _sc_meta)
            if _sc_meta[2]:
                _c_cell_k = (
                    (cell.a, cell.b, cell.c, cell.al, cell.be, cell.ga)
                    if (self.sites_dep_cell and cell is not None)
                    else None
                )
                _sites_ck = (
                    id(doc),
                    _doc_ver_sc,
                    tuple(float(_pd.initial_value) for _pd in _sc_meta[3]),
                    tuple((_nm, merged_state[_nm]) for _nm in _sc_meta[4] if _nm in merged_state),
                    _c_cell_k,
                    float(rs_mm),
                    float(rp_mm),
                    float(lam_a),
                )
                _sites_hit = getattr(self, "_last_sites_cache", None)
                if _sites_hit is not None and _sites_hit[0] == _sites_ck:
                    return _sites_hit[1]
            else:
                _sites_ck = None

        if _act_ao_b is None:
            _act_ao_b = getattr(doc, "_active_attr_overrides", None)
        _ao_vm_ok = _sites_have_expr and not _act_ao_b
        if _sites_have_expr and _act_ao_b:
            _ao_vm_ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in _act_ao_b.values())
            if _ao_vm_ok:
                _s_ref_info = getattr(self, "_site_vm_ao_ref_info", None)
                if _s_ref_info is None:
                    _ref_names_b: set[str] = set()
                    _has_get_call_b = False
                    for _st_r in self.site_templates:
                        _pds_r: list[ParamDef | None] = [_st_r.x_p, _st_r.y_p, _st_r.z_p, _st_r.fallback_beq_p]
                        if _st_r.has_adps:
                            _pds_r.extend(_st_r.adp_ps)
                        for _sp_r in _st_r.site_params:
                            if _sp_r.keyword in ("occ", "beq"):
                                _pds_r.append(_sp_r)
                        for _, _occ_r in _st_r.occupancies:
                            if isinstance(_occ_r, ParamDef):
                                _pds_r.append(_occ_r)
                        for _pd_r in _pds_r:
                            if _pd_r is not None and _pd_r.expr is not None:
                                _rv = getattr(_pd_r.expr, "referenced_vars", None)
                                if _rv is not None:
                                    _ref_names_b.update(_rv())
                                else:
                                    _has_get_call_b = True
                                _fns = getattr(_pd_r.expr, "referenced_funcs", None)
                                if _fns is not None:
                                    if "Get" in _fns() or "Get_From_String" in _fns():
                                        _has_get_call_b = True
                                elif "Get(" in (_pd_r.expr_text or "") or "Get_From_String(" in (_pd_r.expr_text or ""):
                                    _has_get_call_b = True
                    _s_ref_info = (_has_get_call_b, frozenset(_ref_names_b))
                    object.__setattr__(self, "_site_vm_ao_ref_info", _s_ref_info)
                _has_get_call_b, _ref_names_fs = _s_ref_info
                if _has_get_call_b or any(str(ak) in _ref_names_fs for ak in _act_ao_b):
                    _ao_vm_ok = False
        if (
            _ao_vm_ok
            and not getattr(doc, "_active_phase_attr_overrides", None)
            and not getattr(doc, "_active_name_overrides", None)
        ):
            vm_mod_s = get_native_vm()
            if vm_mod_s is not None:
                scalar_res_b: dict[str, float] = {}
                act_res_b = getattr(doc, "_active_reserved", None)
                if act_res_b:
                    for rk, rv in act_res_b.items():
                        if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                            scalar_res_b[str(rk)] = float(rv)
                scalar_res_b["Lam"] = float(lam_a)
                scalar_res_b["Rs"] = float(rs_mm)
                scalar_res_b["Rp"] = float(rp_mm)
                if cell is not None:
                    rl_b = cell.reciprocal_lengths
                    cell_map_b = {
                        "a": float(cell.a),
                        "b": float(cell.b),
                        "c": float(cell.c),
                        "Lpa": float(cell.a),
                        "Lpb": float(cell.b),
                        "Lpc": float(cell.c),
                        "al": float(cell.al),
                        "be": float(cell.be),
                        "ga": float(cell.ga),
                        "A_star": float(rl_b[0]),
                        "B_star": float(rl_b[1]),
                        "C_star": float(rl_b[2]),
                        "cell_volume": float(cell.volume),
                    }
                    for ck, cv in cell_map_b.items():
                        sv_c = merged_state.get(ck) if merged_state else None
                        if sv_c is not None and isinstance(sv_c, (int, float)) and not isinstance(sv_c, bool):
                            scalar_res_b[ck] = float(sv_c)
                        else:
                            scalar_res_b[ck] = cv
                sres_fs_b = frozenset(scalar_res_b.keys())
                st_str_fs_b = (
                    frozenset(
                        k
                        for k, v in merged_state.items()
                        if isinstance(k, str)
                        and isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and k not in scalar_res_b
                    )
                    if merged_state
                    else frozenset()
                )
                b_cache = getattr(self, "_site_vm_batch_cache", None)
                if b_cache is None:
                    from crystra.inp._vm_bridge import VmCacheDict, register_vm_cache_dict

                    b_cache = VmCacheDict()
                    register_vm_cache_dict(b_cache)
                    object.__setattr__(self, "_site_vm_batch_cache", b_cache)
                b_hits = getattr(self, "_site_vm_batch_hits", None)
                if b_hits is None:
                    b_hits = {}
                    object.__setattr__(self, "_site_vm_batch_hits", b_hits)
                bkey = (sres_fs_b, st_str_fs_b)
                batch_entry = b_cache.get(bkey)
                if batch_entry is None:
                    hc_b = b_hits.get(bkey, 0) + 1
                    b_hits[bkey] = hc_b
                    if hc_b >= 2:
                        from crystra.inp._vm_bridge import compile_shared_scalar_batch_to_vm

                        globals_by_name_b = doc.params.globals_by_name
                        seen_pids_b: set[int] = set()
                        cand_pdefs_b: list[ParamDef] = []
                        cand_items_b: list[tuple[Any, Any]] = []

                        def _add_site_cand(pd_c: ParamDef | None, sc_c: AstNode) -> None:
                            if (
                                pd_c is not None
                                and pd_c.expr is not None
                                and pd_c.id not in seen_pids_b
                                and not (
                                    pd_c.name in merged_state
                                    and (not pd_c.is_local or pd_c.name not in globals_by_name_b)
                                )
                            ):
                                seen_pids_b.add(pd_c.id)
                                cand_pdefs_b.append(pd_c)
                                cand_items_b.append((pd_c.expr, pd_c.owner_node or pd_c.scope_node or sc_c))

                        for st_c in self.site_templates:
                            sc_c = st_c.site_node
                            _add_site_cand(st_c.x_p, sc_c)
                            _add_site_cand(st_c.y_p, sc_c)
                            _add_site_cand(st_c.z_p, sc_c)
                            if st_c.has_adps:
                                for adp_c in st_c.adp_ps:
                                    _add_site_cand(adp_c, sc_c)
                            for sp_c in st_c.site_params:
                                if sp_c.keyword in ("occ", "beq"):
                                    _add_site_cand(sp_c, sc_c)
                            _add_site_cand(st_c.fallback_beq_p, sc_c)
                            for _, occ_c in st_c.occupancies:
                                if isinstance(occ_c, ParamDef):
                                    _add_site_cand(occ_c, sc_c)

                        comp_b = (
                            compile_shared_scalar_batch_to_vm(
                                cand_items_b,
                                doc,
                                scalar_res_keys=sres_fs_b,
                                state_str_keys=st_str_fs_b,
                                allow_callbacks=False,
                            )
                            if cand_items_b
                            else None
                        )
                        if comp_b is not None:
                            out_pids_b = tuple(cand_pdefs_b[oi].id for oi in comp_b.term_to_orig)
                            empty_rs_b = np.empty(0, dtype=np.float64)
                            batch_entry = (comp_b, out_pids_b, empty_rs_b)
                        else:
                            batch_entry = False
                        b_cache[bkey] = batch_entry

                if batch_entry and batch_entry is not False:
                    comp_b, out_pids_b, empty_rs_b = batch_entry
                    specs_b = comp_b.base_prm_specs
                    pdefs_b = comp_b.base_pdefs
                    n_base_b = len(specs_b)
                    base_prms_b = np.empty(n_base_b, dtype=np.float64)
                    pack_ok_b = True
                    for slot_b, (pid_b, pname_b, allow_nm_b, init_v_b, _act_b) in enumerate(specs_b):
                        if merged_state and pid_b in merged_state:
                            sv_b = merged_state[pid_b]
                            if isinstance(sv_b, bool) or not isinstance(sv_b, (int, float)):
                                pack_ok_b = False
                                break
                            base_prms_b[slot_b] = float(sv_b)
                        elif merged_state and allow_nm_b and pname_b in merged_state:
                            sv_b = merged_state[pname_b]
                            if isinstance(sv_b, bool) or not isinstance(sv_b, (int, float)):
                                pack_ok_b = False
                                break
                            base_prms_b[slot_b] = float(sv_b)
                        else:
                            pd_b = pdefs_b[slot_b]
                            base_prms_b[slot_b] = float(pd_b.initial_value) if pd_b is not None else init_v_b

                    if pack_ok_b:
                        sp_r = comp_b.res_scalar_specs
                        if not sp_r:
                            rs_arr_b = empty_rs_b
                        else:
                            rs_arr_b = np.empty(len(sp_r), dtype=np.float64)
                            for i_r, (_k_r, key_r) in enumerate(sp_r):
                                if key_r in scalar_res_b:
                                    rs_arr_b[i_r] = scalar_res_b[key_r]
                                elif merged_state and key_r in merged_state:
                                    sv_r = merged_state[key_r]
                                    if isinstance(sv_r, bool) or not isinstance(sv_r, (int, float)):
                                        pack_ok_b = False
                                        break
                                    rs_arr_b[i_r] = float(sv_r)
                                else:
                                    pack_ok_b = False
                                    break

                    if pack_ok_b:
                        out_arr_b = np.empty(len(out_pids_b), dtype=np.float64)
                        if vm_mod_s.eval_terms_shared(
                            comp_b.program,
                            comp_b.pc_starts,
                            comp_b.pc_ends,
                            comp_b.max_locs,
                            base_prms_b,
                            rs_arr_b,
                            out_arr_b,
                        ):
                            for k_o, pid_o in enumerate(out_pids_b):
                                v_o = float(out_arr_b[k_o])
                                if math.isfinite(v_o):
                                    phase_cache[pid_o] = v_o

        eval_site_fn: Callable[[ParamDef | None, AstNode, float], float] | None = None
        globals_by_name_loc = doc.params.globals_by_name

        def _eval_sp(pdef: ParamDef | None, default: float = 0.0, _sc: AstNode = doc.root) -> float:
            nonlocal eval_site_fn
            if pdef is None:
                return default
            if (
                merged_state
                and pdef.name in merged_state
                and (not pdef.is_local or pdef.name not in globals_by_name_loc)
            ):
                return float(merged_state[pdef.name])
            if pdef.expr is None:
                return float(pdef.initial_value)
            cached_v = phase_cache.get(pdef.id)
            if cached_v is not None:
                return cached_v
            if eval_site_fn is None:
                eval_site_fn = _make_site_param_evaluator(
                    doc,
                    state=merged_state,
                    cell=cell,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=lam_a,
                    eval_cache=phase_cache,
                )
            return eval_site_fn(pdef, _sc, default)

        sites_list: list[SiteModel] = []
        for st in self.site_templates:
            sc_n = st.site_node
            xyz = (_eval_sp(st.x_p, 0.0, sc_n), _eval_sp(st.y_p, 0.0, sc_n), _eval_sp(st.z_p, 0.0, sc_n))
            if not st.has_adps and len(st.occupancies) == 1:
                _sp0, _occ_p0 = st.occupancies[0]
                _occ_pd0 = None
                _beq_pd0 = st.fallback_beq_p
                _ok_fast_st = True
                for _p_f in st.site_params:
                    if _p_f.keyword == "occ":
                        if _occ_pd0 is None:
                            _occ_pd0 = _p_f
                        else:
                            _ok_fast_st = False
                            break
                    elif _p_f.keyword == "beq":
                        _beq_pd0 = _p_f
                if _ok_fast_st:
                    _ov0 = (
                        _eval_sp(_occ_pd0, 1.0, sc_n)
                        if _occ_pd0 is not None
                        else (_eval_sp(_occ_p0, 1.0, sc_n) if isinstance(_occ_p0, ParamDef) else float(_occ_p0))
                    )
                    _bv0 = _eval_sp(_beq_pd0, 0.0, sc_n) if _beq_pd0 is not None else 0.0
                    sites_list.append(
                        SiteModel._from_validated(
                            xyz=xyz,
                            occupancies=((str(_sp0), float(_ov0)),),
                            beq=float(_bv0),
                            u6=None,
                            label=str(st.site_name),
                        )
                    )
                    continue
            u6: tuple[float, float, float, float, float, float] | None = None
            if st.has_adps:
                u6 = (
                    _eval_sp(st.adp_ps[0], 0.0, sc_n),
                    _eval_sp(st.adp_ps[1], 0.0, sc_n),
                    _eval_sp(st.adp_ps[2], 0.0, sc_n),
                    _eval_sp(st.adp_ps[3], 0.0, sc_n),
                    _eval_sp(st.adp_ps[4], 0.0, sc_n),
                    _eval_sp(st.adp_ps[5], 0.0, sc_n),
                )
            pairs: list[list[Any]] = []
            fallback_beq: float | None = None
            has_site_beq = False
            occ_idx = 0
            for p in st.site_params:
                if p.keyword == "occ":
                    species = st.occupancies[occ_idx][0] if occ_idx < len(st.occupancies) else str(p.attrs.get("species", ""))
                    occ_idx += 1
                    ov = _eval_sp(p, 1.0, sc_n)
                    pairs.append([species, ov, None])
                elif p.keyword == "beq":
                    has_site_beq = True
                    bv = _eval_sp(p, 0.0, sc_n)
                    if pairs:
                        pairs[-1][2] = bv
                    else:
                        fallback_beq = bv
            if not has_site_beq:
                fallback_beq = _eval_sp(st.fallback_beq_p, 0.0, sc_n) if st.fallback_beq_p is not None else 0.0
            elif fallback_beq is None:
                fallback_beq = 0.0
            if len(pairs) < len(st.occupancies) and st.occupancies:
                existing_by_sp = {str(sp): bv for sp, _, bv in pairs if bv is not None}
                pairs = []
                for sp, occ_p in st.occupancies:
                    ov = _eval_sp(occ_p, 1.0, sc_n) if isinstance(occ_p, ParamDef) else float(occ_p)
                    pairs.append([sp, ov, existing_by_sp.get(str(sp), fallback_beq)])
            if not pairs:
                continue
            resolved_pairs = [(str(sp), float(ov), fallback_beq if bv is None else float(bv)) for sp, ov, bv in pairs]
            beqs = {bv for _, _, bv in resolved_pairs}
            if len(resolved_pairs) == 1 or u6 is not None or len(beqs) == 1:
                sites_list.append(
                    SiteModel._from_validated(
                        xyz=xyz,
                        occupancies=tuple((sp, ov) for sp, ov, _ in resolved_pairs),
                        beq=float(resolved_pairs[0][2]),
                        u6=u6,
                        label=str(st.site_name),
                    )
                )
            else:
                for sp, ov, bv in resolved_pairs:
                    sites_list.append(
                        SiteModel._from_validated(xyz=xyz, occupancies=((sp, ov),), beq=float(bv), u6=None, label=str(st.site_name))
                    )
        out_sites_t = tuple(sites_list)
        if _sites_ck is not None:
            try:
                object.__setattr__(self, "_last_sites_cache", (_sites_ck, out_sites_t))
            except Exception:
                pass
        return out_sites_t

    def eval_context(
        self,
        *,
        state: Mapping[str, Any] | None = None,
        lam_a: float | None = None,
        emission: EmissionProfile | None = None,
        radiation: str | None = None,
        use_peak_buffer: bool | None = None,
        eval_cache: dict[int, float] | None = None,
        prebuilt_fpa: PhaseContext | None = None,
        prebuilt_conv: PhaseContext | None = None,
        prebuilt_base: PhaseContext | None = None,
        prebuilt_env: PhaseContext | None = None,
        prebuilt_sites: tuple[SiteModel, ...] | None = None,
        prebuilt_cell: UnitCell | None = None,
    ) -> PhaseContext:
        doc = self.doc
        phase_node = self.phase_node
        target_xdd = self.target_xdd
        phase_cache = eval_cache if eval_cache is not None else {}

        if prebuilt_env is not None:
            merged_state = dict(state) if state is not None else {}
            prebuilt_fpa = prebuilt_env
            rs_mm = float(prebuilt_env.rs_mm)
            rp_mm = float(prebuilt_env.rp_mm)
            eff_radiation = str(radiation) if radiation is not None else prebuilt_env.radiation
            eff_emission = emission if emission is not None else prebuilt_env.emission
            eff_lam = float(lam_a) if lam_a is not None else float(prebuilt_env.wavelength)
            cell = prebuilt_cell if prebuilt_cell is not None else prebuilt_env.cell
            if prebuilt_sites is not None:
                sites = prebuilt_sites
            else:
                sites = self.eval_sites_only(
                    state=merged_state,
                    cell=cell,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=eff_lam,
                    eval_cache=phase_cache,
                )
            sc_p = self.scale_p
            if sc_p is None:
                scale_val = 1.0
            elif sc_p.expr is None:
                if (
                    merged_state
                    and sc_p.name in merged_state
                    and (not sc_p.is_local or sc_p.name not in doc.params.globals_by_name)
                ):
                    scale_val = float(merged_state[sc_p.name])
                else:
                    scale_val = float(sc_p.initial_value)
            else:
                scale_val = _eval_param(
                    sc_p, doc, scope_node=phase_node, state=merged_state,
                    cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                    eval_cache=phase_cache, shared_eval_cache=True,
                )
            flack_val = prebuilt_env.flack
            atom_overrides = prebuilt_env.atom_overrides
            if any(k in merged_state for k in _VOLATILE_ANGLE_STATE_KEYS):
                clean_state = {k: v for k, v in merged_state.items() if k not in _VOLATILE_ANGLE_STATE_KEYS}
            else:
                clean_state = merged_state
            if (
                prebuilt_conv is not None
                and self.pk_xo_param is None
                and (
                    self.x_calc_step_param is None
                    or self.x_calc_step_param.expr is None
                    or isinstance(self.x_calc_step_param.expr, LiteralNode)
                )
                and (
                    self.conv_step_param is None
                    or self.conv_step_param.expr is None
                    or isinstance(self.conv_step_param.expr, LiteralNode)
                )
                and not self.has_wppm_nodes
                and eff_radiation == prebuilt_env.radiation
                and eff_lam == prebuilt_env.wavelength
                and (use_peak_buffer is None or bool(use_peak_buffer) == prebuilt_env.use_peak_buffer)
            ):
                p_ctx_fast = copy.copy(prebuilt_env)
                p_ctx_fast.state = clean_state
                p_ctx_fast.cell = cell
                p_ctx_fast.sites = sites
                p_ctx_fast.scale = scale_val
                p_ctx_fast.emission = eff_emission
                p_ctx_fast.peak_type = prebuilt_fpa.peak_type
                p_ctx_fast.fpa_spec = prebuilt_fpa.fpa_spec
                p_ctx_fast._bound_peak_type = prebuilt_fpa._bound_peak_type
                p_ctx_fast._bound_conv = prebuilt_conv._bound_conv
                p_ctx_fast._eval_cache = phase_cache
                return p_ctx_fast
            x_calc_step = prebuilt_env.x_calculation_step
            conv_step = prebuilt_env.convolution_step
            pk_step = prebuilt_env.peak_calc_step
            lpsd_spill = prebuilt_env.lpsd_spill_correct
            corr_spec = prebuilt_env.corr_spec
            md_spec = prebuilt_env.march_dollase
            sh_spec = prebuilt_env.spherical_harmonics
        elif prebuilt_base is not None:
            merged_state = dict(state) if state is not None else {}
            rs_mm = float(prebuilt_base.rs_mm)
            rp_mm = float(prebuilt_base.rp_mm)
            eff_radiation = str(radiation) if radiation is not None else prebuilt_base.radiation
            eff_emission = emission if emission is not None else prebuilt_base.emission
            eff_lam = float(lam_a) if lam_a is not None else float(prebuilt_base.wavelength)
            cell = prebuilt_base.cell
            sites = prebuilt_base.sites
            scale_val = prebuilt_base.scale
            flack_val = prebuilt_base.flack
            atom_overrides = prebuilt_base.atom_overrides
            if any(k in merged_state for k in _VOLATILE_ANGLE_STATE_KEYS):
                clean_state = {k: v for k, v in merged_state.items() if k not in _VOLATILE_ANGLE_STATE_KEYS}
            else:
                clean_state = merged_state
            x_calc_step = prebuilt_base.x_calculation_step
            conv_step = prebuilt_base.convolution_step
            pk_step = prebuilt_base.peak_calc_step
            lpsd_spill = prebuilt_base.lpsd_spill_correct
            corr_spec = prebuilt_base.corr_spec
            md_spec = prebuilt_base.march_dollase
            sh_spec = prebuilt_base.spherical_harmonics
        else:
            merged_state = dict(state) if state is not None else {}
            # 1. Radii
            _fast_globs_s = doc.params.globals_by_name
            if self.rs_p is not None:
                if self.rs_p.expr is None:
                    if (
                        merged_state
                        and self.rs_p.name in merged_state
                        and (not self.rs_p.is_local or self.rs_p.name not in _fast_globs_s)
                    ):
                        rs_val = float(merged_state[self.rs_p.name])
                    else:
                        rs_val = float(self.rs_p.initial_value)
                else:
                    rs_val = _eval_param(
                        self.rs_p, doc, scope_node=self.rs_p.owner_node or self.scope_chain[0],
                        state=merged_state, rs_mm=_DEFAULT_GONIOMETER_RADIUS_MM, rp_mm=_DEFAULT_GONIOMETER_RADIUS_MM,
                        eval_cache=phase_cache, shared_eval_cache=True,
                    )
            elif self.rad_p is not None:
                if self.rad_p.expr is None:
                    if (
                        merged_state
                        and self.rad_p.name in merged_state
                        and (not self.rad_p.is_local or self.rad_p.name not in _fast_globs_s)
                    ):
                        rs_val = float(merged_state[self.rad_p.name])
                    else:
                        rs_val = float(self.rad_p.initial_value)
                else:
                    rs_val = _eval_param(
                        self.rad_p, doc, scope_node=self.rad_p.owner_node or self.scope_chain[0],
                        state=merged_state, rs_mm=_DEFAULT_GONIOMETER_RADIUS_MM, rp_mm=_DEFAULT_GONIOMETER_RADIUS_MM,
                        eval_cache=phase_cache, shared_eval_cache=True,
                    )
            else:
                rs_val = _DEFAULT_GONIOMETER_RADIUS_MM
            rp_val = rs_val
            if self.rp_p is not None:
                if self.rp_p.expr is None:
                    if (
                        merged_state
                        and self.rp_p.name in merged_state
                        and (not self.rp_p.is_local or self.rp_p.name not in _fast_globs_s)
                    ):
                        rp_val = float(merged_state[self.rp_p.name])
                    else:
                        rp_val = float(self.rp_p.initial_value)
                else:
                    rp_val = _eval_param(
                        self.rp_p, doc, scope_node=self.rp_p.owner_node or self.scope_chain[0],
                        state=merged_state, rs_mm=rs_val, rp_mm=rs_val,
                        eval_cache=phase_cache, shared_eval_cache=True,
                    )
            rs_mm = float(rs_val)
            rp_mm = float(rp_val)

            eff_radiation = str(radiation) if radiation is not None else self.eff_radiation

            # 2. Emission & wavelength
            _cached_eff_lam: float | None = None
            if emission is not None:
                eff_emission = emission
            elif self.lam_node is not None:
                lam_cache = getattr(self, "_static_lam_cache", None)
                if lam_cache is None:
                    lam_pdefs: list[ParamDef] = []
                    can_cache_lam = True
                    for _ln in self.lam_node.iter_subtree():
                        for _lp in _ln.node_params.values():
                            if _lp.is_refined or _lp.expr is not None or _lp.attrs.get("val_on_continue") is not None:
                                can_cache_lam = False
                                break
                            lam_pdefs.append(_lp)
                        if not can_cache_lam:
                            break
                    if can_cache_lam:
                        dep_keys = tuple((_lp.id, _lp.name) for _lp in lam_pdefs)
                        init_sig = tuple(float(_lp.initial_value) for _lp in lam_pdefs)
                        eff_emission = EmissionProfile.from_lam_node(
                            self.lam_node,
                            doc,
                            xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                            state=merged_state,
                        )
                        if not any((k[0] in merged_state or k[1] in merged_state) for k in dep_keys):
                            lam_cache = (lam_pdefs, dep_keys, init_sig, eff_emission, eff_emission.effective_wavelength())
                            object.__setattr__(self, "_static_lam_cache", lam_cache)
                    else:
                        object.__setattr__(self, "_static_lam_cache", False)
                        eff_emission = EmissionProfile.from_lam_node(
                            self.lam_node,
                            doc,
                            xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                            state=merged_state,
                        )
                elif lam_cache is False:
                    eff_emission = EmissionProfile.from_lam_node(
                        self.lam_node,
                        doc,
                        xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                        state=merged_state,
                    )
                else:
                    lam_pdefs, dep_keys, init_sig, cached_em, cached_lam = lam_cache
                    if (
                        all(float(_lp.initial_value) == sv for _lp, sv in zip(lam_pdefs, init_sig))
                        and not any((k[0] in merged_state or k[1] in merged_state) for k in dep_keys)
                    ):
                        eff_emission = cached_em
                        _cached_eff_lam = cached_lam
                    else:
                        eff_emission = EmissionProfile.from_lam_node(
                            self.lam_node,
                            doc,
                            xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                            state=merged_state,
                        )
            else:
                seed_lam = float(lam_a) if lam_a is not None else _DEFAULT_LAM_A
                _em_c = globals().setdefault("_UNIT_EMISSION_CACHE", {})
                eff_emission = _em_c.get(seed_lam)
                if eff_emission is None:
                    eff_emission = EmissionProfile.from_lines([(1.0, seed_lam, 0.001)])
                    if len(_em_c) > 64:
                        _em_c.clear()
                    _em_c[seed_lam] = eff_emission
            eff_lam = float(lam_a) if lam_a is not None else (_cached_eff_lam if _cached_eff_lam is not None else eff_emission.effective_wavelength())

            # 3. UnitCell (reusing pre-collected cell_entries)
            if prebuilt_cell is not None:
                cell = prebuilt_cell
            elif not self.cell_entries:
                cell: UnitCell | None = None
            else:
                cell = _build_unit_cell_from_phase(
                    phase_node,
                    doc,
                    sg=self.sg,
                    state=merged_state,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=eff_lam,
                    cell_entries_override=self.cell_entries,
                    any_cell_expr_override=self.any_cell_expr,
                    eval_cache=phase_cache,
                )

            if prebuilt_sites is not None:
                sites = prebuilt_sites
            else:
                sites = self.eval_sites_only(
                    state=merged_state,
                    cell=cell,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=eff_lam,
                    eval_cache=phase_cache,
                )

            if self.scale_p is None:
                scale_val = 1.0
            elif self.scale_p.expr is None:
                if (
                    merged_state
                    and self.scale_p.name in merged_state
                    and (not self.scale_p.is_local or self.scale_p.name not in _fast_globs_s)
                ):
                    scale_val = float(merged_state[self.scale_p.name])
                else:
                    scale_val = float(self.scale_p.initial_value)
            else:
                scale_val = _eval_param(
                    self.scale_p, doc, scope_node=phase_node, state=merged_state,
                    cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                    eval_cache=phase_cache, shared_eval_cache=True,
                )
            flack_val = (
                _eval_param(
                    self.flack_p, doc, scope_node=phase_node, state=merged_state,
                    cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                    eval_cache=phase_cache, shared_eval_cache=True,
                )
                if self.flack_p is not None
                else None
            )
            atom_overrides = (
                _extract_atom_overrides(phase_node, doc, state=merged_state, cell=cell, lam_a=eff_lam)
                if self.has_atom_overrides
                else None
            )

            # 5. Step & flags (do not let dummy Th=0.5 pollute x_calculation_step; use th_rad=0.0 so Xo/Th/2Th stay defined for Yobs_dx_at(Xo))
            if any(k in merged_state for k in _VOLATILE_ANGLE_STATE_KEYS):
                clean_state = {k: v for k, v in merged_state.items() if k not in _VOLATILE_ANGLE_STATE_KEYS}
            else:
                clean_state = merged_state
            if isinstance(self.x_calc_entry, ParamDef):
                if self.x_calc_entry.expr is None:
                    x_calc_step = float(
                        merged_state[self.x_calc_entry.name]
                        if (
                            merged_state
                            and self.x_calc_entry.name in merged_state
                            and (not self.x_calc_entry.is_local or self.x_calc_entry.name not in _fast_globs_s)
                        )
                        else self.x_calc_entry.initial_value
                    )
                elif isinstance(self.x_calc_entry.expr, LiteralNode):
                    x_calc_step = float(self.x_calc_entry.expr.value)
                else:
                    try:
                        x_calc_step = _eval_param(
                            self.x_calc_entry, doc, scope_node=self.x_calc_entry.owner_node or phase_node,
                            state=clean_state, cell=cell, th_rad=0.0, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                            eval_cache=phase_cache, shared_eval_cache=True,
                        )
                    except (ExprEvalError, ZeroDivisionError):
                        try:
                            x_calc_step = _eval_param(
                                self.x_calc_entry, doc, scope_node=self.x_calc_entry.owner_node or phase_node,
                                state=merged_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                                eval_cache=phase_cache, shared_eval_cache=True,
                            )
                        except (ExprEvalError, ZeroDivisionError):
                            x_calc_step = None
            else:
                x_calc_step = self.x_calc_entry

            if isinstance(self.conv_step_entry, ParamDef):
                if self.conv_step_entry.expr is None:
                    conv_step_v = float(
                        merged_state[self.conv_step_entry.name]
                        if (
                            merged_state
                            and self.conv_step_entry.name in merged_state
                            and (not self.conv_step_entry.is_local or self.conv_step_entry.name not in _fast_globs_s)
                        )
                        else self.conv_step_entry.initial_value
                    )
                elif isinstance(self.conv_step_entry.expr, LiteralNode):
                    conv_step_v = float(self.conv_step_entry.expr.value)
                else:
                    try:
                        conv_step_v = _eval_param(
                            self.conv_step_entry, doc, scope_node=self.conv_step_entry.owner_node or phase_node,
                            state=clean_state, cell=cell, th_rad=0.0, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                            eval_cache=phase_cache, shared_eval_cache=True,
                        )
                    except (ExprEvalError, ZeroDivisionError):
                        try:
                            conv_step_v = _eval_param(
                                self.conv_step_entry, doc, scope_node=self.conv_step_entry.owner_node or phase_node,
                                state=merged_state, cell=cell, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                                eval_cache=phase_cache, shared_eval_cache=True,
                            )
                        except (ExprEvalError, ZeroDivisionError):
                            conv_step_v = None
            else:
                conv_step_v = self.conv_step_entry
            conv_step = conv_step_v if (conv_step_v is not None and conv_step_v > 0.0) else 1.0
            pk_step = (x_calc_step / conv_step) if (x_calc_step is not None and x_calc_step > 0.0) else None

            if self.lpsd_spill_param is not None:
                lpsd_spill: bool | None = (
                    _eval_param(
                        self.lpsd_spill_param, doc,
                        scope_node=self.lpsd_spill_param.owner_node or self.scope_chain[0],
                        state=merged_state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=eff_lam,
                        eval_cache=phase_cache, shared_eval_cache=True,
                    )
                    != 0.0
                )
            else:
                lpsd_spill = self.lpsd_spill_const

            # 6. Corrections, Texture, PeakType, ConvPipeline
            corr_cache = getattr(self, "_static_corr_cache", None)
            if corr_cache is None:
                _ct_handles = (
                    self.corr_template.start_x_handle,
                    self.corr_template.finish_x_handle,
                    self.corr_template.extra_x_left_handle,
                    self.corr_template.extra_x_right_handle,
                    self.corr_template.rs_handle,
                    self.corr_template.x_angle_scaler_handle,
                    self.corr_template.x_scaler_handle,
                )
                _corr_bind_pds: list[ParamDef] = []
                for _ch in _ct_handles:
                    if _ch is not None and isinstance(_ch[1], ParamDef):
                        _corr_bind_pds.append(_ch[1])
                for _, _lo_ch, _hi_ch in self.corr_template.exclude_handles:
                    if isinstance(_lo_ch, ParamDef):
                        _corr_bind_pds.append(_lo_ch)
                    if isinstance(_hi_ch, ParamDef):
                        _corr_bind_pds.append(_hi_ch)
                _corr_bind_refs: set[str] = set()
                can_cache_corr = True
                for _cbp in _corr_bind_pds:
                    if (
                        _cbp.is_refined
                        or _cbp.attrs.get("val_on_continue") is not None
                        or (_cbp.expr is not None and not self.doc.is_pdef_deterministic(_cbp))
                    ):
                        can_cache_corr = False
                        break
                    if _cbp.name:
                        _corr_bind_refs.add(_cbp.name)
                    if _cbp.expr is not None:
                        _corr_bind_refs.update(_cbp.expr.referenced_vars(self.doc.functions))
                corr_raw = self.corr_template.bind_theta(
                    doc, state=clean_state, lam_a_override=eff_lam, eval_cache=phase_cache
                )
                corr_spec = replace(corr_raw, rs_mm=rs_mm)
                if can_cache_corr and not any(k in clean_state for k in _corr_bind_refs):
                    object.__setattr__(self, "_static_corr_cache", ((eff_lam, rs_mm), frozenset(_corr_bind_refs), corr_spec))
                else:
                    object.__setattr__(self, "_static_corr_cache", False)
            elif corr_cache is False:
                corr_raw = self.corr_template.bind_theta(
                    doc, state=clean_state, lam_a_override=eff_lam, eval_cache=phase_cache
                )
                corr_spec = replace(corr_raw, rs_mm=rs_mm)
            else:
                _ck_key, _ck_refs, _ck_spec = corr_cache
                if _ck_key == (eff_lam, rs_mm) and not any(
                    k in clean_state for k in _ck_refs
                ):
                    corr_spec = replace(_ck_spec, state=dict(clean_state))
                else:
                    corr_raw = self.corr_template.bind_theta(
                        doc, state=clean_state, lam_a_override=eff_lam, eval_cache=phase_cache
                    )
                    corr_spec = replace(corr_raw, rs_mm=rs_mm)

            md_spec = (
                extract_march_dollase_from_ast(
                    doc, phase_node=phase_node, xdd_node=target_xdd, state=merged_state, cell=cell, sg=self.sg
                )
                if self.has_md
                else None
            )
            sh_spec = (
                extract_spherical_harmonics_from_ast(
                    doc, phase_node=phase_node, xdd_node=target_xdd, state=merged_state, cell=cell, sg=self.sg
                )
                if self.has_sh
                else None
            )

        for idl_nm in self.idl_names:
            merged_state.setdefault(idl_nm, 0.1)
            clean_state.setdefault(idl_nm, 0.1)
        merged_state.setdefault("__hkl_I_d2Th_dL_offset__", 0.0)
        clean_state.setdefault("__hkl_I_d2Th_dL_offset__", 0.0)
        has_dyn_x_calc = bool(
            (self.x_calc_step_param is not None and self.x_calc_step_param.expr is not None)
            or self.pt_template.x_calc_angle_dep
        )
        has_dyn_conv_step = bool(
            (self.conv_step_param is not None and self.conv_step_param.expr is not None)
            or self.pt_template.conv_angle_dep
        )
        has_dyn_pk_step = has_dyn_x_calc or has_dyn_conv_step

        if prebuilt_fpa is not None:
            bound_pt = prebuilt_fpa._bound_peak_type  # type: ignore[assignment]
            pt_spec = prebuilt_fpa.peak_type  # type: ignore[assignment]
            eff_conv_tmpl = prebuilt_fpa._conv_template  # type: ignore[assignment]
            fpa_spec = prebuilt_fpa.fpa_spec
            wppm_ops = prebuilt_fpa.wppm_ops
        else:
            seed_pk_step = None if has_dyn_pk_step else pk_step
            fallback_pk_step = (
                pk_step
                if (pk_step is not None and pk_step > 0.0)
                else (
                    float(merged_state["Peak_Calculation_Step"])
                    if (
                        merged_state
                        and "Peak_Calculation_Step" in merged_state
                        and isinstance(merged_state["Peak_Calculation_Step"], (int, float))
                    )
                    else 0.01
                )
            )
            seed_state = dict(clean_state)
            seed_state["Lam"] = eff_lam
            seed_state["Rs"] = rs_mm
            seed_state["Rp"] = rp_mm
            seed_state["Peak_Calculation_Step"] = seed_pk_step if seed_pk_step is not None else fallback_pk_step
            if cell is not None:
                seed_state.setdefault("a", cell.a)
                seed_state.setdefault("b", cell.b)
                seed_state.setdefault("c", cell.c)
                seed_state.setdefault("al", cell.al)
                seed_state.setdefault("be", cell.be)
                seed_state.setdefault("ga", cell.ga)
                seed_state.setdefault("Lpa", cell.a)
                seed_state.setdefault("Lpb", cell.b)
                seed_state.setdefault("Lpc", cell.c)
                rl_seed = cell.reciprocal_lengths
                seed_state.setdefault("A_star", rl_seed[0])
                seed_state.setdefault("B_star", rl_seed[1])
                seed_state.setdefault("C_star", rl_seed[2])
                if not seed_state.get("cell_volume"):
                    seed_state["cell_volume"] = cell.volume
                seed_state.setdefault("D_spacing", float(cell.d_spacing(1, 1, 1)))
            else:
                seed_state.setdefault("D_spacing", 2.0)
            seed_state.setdefault("H", 1.0)
            seed_state.setdefault("K", 1.0)
            seed_state.setdefault("L", 1.0)
            if md_spec is not None:
                for md_name in md_spec.param_names:
                    seed_state.setdefault(md_name, 1.0)
            if sh_spec is not None:
                seed_state.setdefault(sh_spec.sh_name, 1.0)

            th_init = math.radians(20.0)
            bound_pt = self.pt_template.bind_theta(
                doc, state=seed_state, lam_a=eff_lam, eval_cache=phase_cache, default_th_rad=th_init
            )
            if bound_pt.const_spec is not None:
                pt_spec = bound_pt.const_spec
            else:
                pt_spec = bound_pt.eval_at(th_init, peak_calc_step=seed_pk_step)

            if (
                prebuilt_conv is not None
                and prebuilt_conv.fpa_spec is not None
                and prebuilt_conv.lpsd_spill_correct == lpsd_spill
                and prebuilt_conv.rs_mm == rs_mm
                and prebuilt_conv.rp_mm == rp_mm
                and (
                    prebuilt_conv.peak_calc_step == seed_pk_step
                    or (seed_pk_step is None and prebuilt_conv.peak_calc_step == pk_step)
                )
            ):
                eff_conv_tmpl = prebuilt_conv._conv_template  # type: ignore[assignment]
                fpa_spec = replace(
                    prebuilt_conv.fpa_spec,
                    peak_type=pt_spec,
                    peak_buffer_step=pt_spec.peak_buffer_step,
                    _bound_peak_type=bound_pt,
                )
                wppm_ops = prebuilt_conv.wppm_ops
            else:
                eff_conv_tmpl = self.conv_template
                if lpsd_spill != self.lpsd_spill_const:
                    eff_conv_tmpl = ConvPipelineTemplate.compile(
                        doc,
                        phase_node=phase_node,
                        xdd_node=target_xdd,
                        include_xdd_fit_objs=True,
                        cap_beam_mode=self.cap_beam_mode,
                        lpsd_spill=lpsd_spill,
                        skip_absorption_edge=True,
                        apply_capillary_attenuation=True,
                        use_rp_for_capillary=True,
                        capillary_discrete_step_scaling=True,
                    )

                fpa_cache = getattr(self, "_static_fpa_cache", None)
                if fpa_cache is None:
                    def _pdef_tree_static(pd: ParamDef | None) -> bool:
                        if pd is None:
                            return True
                        if pd.is_refined or pd.attrs.get("val_on_continue") is not None:
                            return False
                        if pd.expr is not None:
                            if not self.doc.is_pdef_deterministic(pd):
                                return False
                            for _rn in pd.expr.referenced_params(self.doc.functions):
                                if _rn in ("D_spacing", "H", "K", "L", "M", "cell_volume", "a", "b", "c", "al", "be", "ga", "Iter", "Cycle"):
                                    return False
                                if _rn in ("Th", "Xo", "2Th", "Rs", "Rp", "Lam", "Peak_Calculation_Step"):
                                    continue
                                _sub = self.doc._lookup_param_in_scope(_rn, pd.owner_node or pd.scope_node or phase_node)
                                if _sub is not None and not _pdef_tree_static(_sub):
                                    return False
                        return True

                    def _slot_static(sl: Any) -> bool:
                        if getattr(sl, "kind", "") not in ("one_on_x", "hat", "circles", "exp_conv", "axial_conv", "capillary", "lpsd"):
                            return False
                        payload = getattr(sl, "payload", ())
                        items = payload if isinstance(payload, tuple) else (payload,)
                        for it in items:
                            if isinstance(it, ParamDef):
                                if not _pdef_tree_static(it):
                                    return False
                            elif isinstance(it, AstNode):
                                for _pv in it.node_params.values():
                                    if isinstance(_pv, ParamDef) and not _pdef_tree_static(_pv):
                                        return False
                                for _av in it.attrs.values():
                                    if isinstance(_av, ParamDef) and not _pdef_tree_static(_av):
                                        return False
                        return True

                    can_cache_fpa = (
                        lpsd_spill == self.lpsd_spill_const
                        and _pdef_tree_static(self.tol_p)
                        and _pdef_tree_static(self.based_on_p)
                        and _pdef_tree_static(self.arca_p)
                        and _pdef_tree_static(self.ymin_p)
                        and all(_slot_static(_sl) for _sl in eff_conv_tmpl.slots)
                    )
                    fpa_spec = _build_simulator_fpa_spec(
                        doc,
                        phase_node=phase_node,
                        xdd_node=target_xdd,
                        state=seed_state,
                        peak_calc_step=seed_pk_step,
                        lam_a=eff_lam,
                        rs_mm=rs_mm,
                        rp_mm=rp_mm,
                        cap_beam_mode=self.cap_beam_mode,
                        lpsd_spill=lpsd_spill,
                        pt_template=self.pt_template,
                        conv_template=eff_conv_tmpl,
                        bound_pt=bound_pt,
                        pt_spec_override=pt_spec,
                        eval_cache=phase_cache,
                        tol_p=self.tol_p,
                        based_on_p=self.based_on_p,
                        arca_p=self.arca_p,
                        ymin_p=self.ymin_p,
                        lpsd_mod_cache_owner=self,
                    )
                    if can_cache_fpa and fpa_spec.peak_calc_step == seed_pk_step:
                        fpa_cache = ((rs_mm, rp_mm, eff_lam, seed_pk_step, lpsd_spill), fpa_spec)
                        object.__setattr__(self, "_static_fpa_cache", fpa_cache)
                    else:
                        object.__setattr__(self, "_static_fpa_cache", False)
                elif fpa_cache is False:
                    fpa_spec = _build_simulator_fpa_spec(
                        doc,
                        phase_node=phase_node,
                        xdd_node=target_xdd,
                        state=seed_state,
                        peak_calc_step=seed_pk_step,
                        lam_a=eff_lam,
                        rs_mm=rs_mm,
                        rp_mm=rp_mm,
                        cap_beam_mode=self.cap_beam_mode,
                        lpsd_spill=lpsd_spill,
                        pt_template=self.pt_template,
                        conv_template=eff_conv_tmpl,
                        bound_pt=bound_pt,
                        pt_spec_override=pt_spec,
                        eval_cache=phase_cache,
                        tol_p=self.tol_p,
                        based_on_p=self.based_on_p,
                        arca_p=self.arca_p,
                        ymin_p=self.ymin_p,
                        lpsd_mod_cache_owner=self,
                    )
                else:
                    cached_fpa_key, cached_fpa = fpa_cache
                    if cached_fpa_key == (rs_mm, rp_mm, eff_lam, seed_pk_step, lpsd_spill):
                        fpa_spec = replace(
                            cached_fpa,
                            peak_type=pt_spec,
                            peak_buffer_step=pt_spec.peak_buffer_step,
                            _bound_peak_type=bound_pt,
                        )
                    else:
                        fpa_spec = _build_simulator_fpa_spec(
                            doc,
                            phase_node=phase_node,
                            xdd_node=target_xdd,
                            state=seed_state,
                            peak_calc_step=seed_pk_step,
                            lam_a=eff_lam,
                            rs_mm=rs_mm,
                            rp_mm=rp_mm,
                            cap_beam_mode=self.cap_beam_mode,
                            lpsd_spill=lpsd_spill,
                            pt_template=self.pt_template,
                            conv_template=eff_conv_tmpl,
                            bound_pt=bound_pt,
                            pt_spec_override=pt_spec,
                            eval_cache=phase_cache,
                            tol_p=self.tol_p,
                            based_on_p=self.based_on_p,
                            arca_p=self.arca_p,
                            ymin_p=self.ymin_p,
                            lpsd_mod_cache_owner=self,
                        )

                wppm_ops = ()
                if self.has_wppm_nodes:
                    if not self.has_hkl_wppm:
                        wppm_ops = tuple(
                            extract_wppm_ops_from_ast(
                                doc, phase_node=phase_node, xdd_node=target_xdd, state=seed_state,
                                th_rad=th_init, lam_a=eff_lam, cell=cell,
                            )
                        )
                    else:
                        wppm_seed_state = dict(seed_state)
                        if cell is not None:
                            wppm_seed_state.setdefault("D_spacing", float(cell.d_spacing(1, 1, 1)))
                        wppm_ops = tuple(
                            extract_wppm_ops_from_ast(
                                doc, phase_node=phase_node, xdd_node=target_xdd, state=wppm_seed_state,
                                hkl=(1.0, 1.0, 1.0), d_spacing=wppm_seed_state.get("D_spacing"),
                                th_rad=th_init, lam_a=eff_lam, cell=cell,
                            )
                        )

        if use_peak_buffer is None:
            eff_peak_buffer = bool(
                (
                    (pt_spec.peak_buffer_step is not None and pt_spec.peak_buffer_step > 0.0)
                    or (fpa_spec is not None and fpa_spec.peak_buffer_based_on is not None)
                )
                and self.pk_xo_param is None
                and not has_dyn_pk_step
            )
        else:
            eff_peak_buffer = bool(use_peak_buffer) and (self.pk_xo_param is None) and (not has_dyn_pk_step)

        return PhaseContext(
            phase_kind=self.phase_kind,
            phase_name=self.phase_name,
            doc=doc,
            phase_node=phase_node,
            xdd_node=target_xdd,
            state=clean_state,
            cell=cell,
            sg=self.sg,
            mag_sg=self.mag_sg,
            sites=sites,
            scale=scale_val,
            scale_occ=1.0,
            radiation=eff_radiation,
            wavelength=eff_lam,
            flack=flack_val,
            no_f11=self.no_f11,
            nine_param=False,
            use_tube_dispersion=self.use_tube_disp,
            ignore_friedel_differences=self.ignore_friedel,
            merge_friedel=self.merge_friedel,
            omit_hkls=self.omit_hkls,
            atom_overrides=atom_overrides,
            emission=eff_emission,
            peak_type=pt_spec,
            fpa_spec=fpa_spec,
            corr_spec=corr_spec,
            march_dollase=md_spec,
            spherical_harmonics=sh_spec,
            wppm_ops=wppm_ops,
            explicit_peaks=self.explicit_peaks,
            use_peak_buffer=eff_peak_buffer,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            x_calculation_step=x_calc_step,
            convolution_step=conv_step,
            peak_calc_step=pk_step,
            extra_x_left=corr_spec.extra_x_left,
            extra_x_right=corr_spec.extra_x_right,
            capillary_beam_mode=self.cap_beam_mode,
            lpsd_spill_correct=lpsd_spill,
            has_hkl_dependent_profile=self.has_hkl_prof,
            has_hkl_dependent_wppm=self.has_hkl_wppm,
            _has_angle_dependent_wppm=self.has_ang_wppm,
            pk_xo_param=self.pk_xo_param,
            energy_f1_f11_param=self.energy_f1_f11_param,
            x_calc_step_param=self.x_calc_step_param,
            conv_step_param=self.conv_step_param,
            _peak_type_template=self.pt_template,
            _conv_template=eff_conv_tmpl,
            _bound_peak_type=bound_pt,
            _bound_conv=fpa_spec._bound_conv,
            _eval_cache=phase_cache,
        )


@dataclass
class XddContext:
    """Complete dataset, background, window, and multi-phase context for one XDD pattern."""

    x_grid: np.ndarray
    y_obs: np.ndarray | None = None
    sigma: np.ndarray | None = None
    x_unit: str = "2theta"
    phases: tuple[PhaseContext, ...] = ()
    bkg_ctx: BkgContext | None = None
    user_y_ctx: UserYContext | None = None
    window: XWindowResult | None = None
    doc: InpDocument | None = None
    xdd_node: AstNode | None = None
    state: dict[str, Any] = field(default_factory=dict)
    x_calculation_step: float | None = None
    is_xye_weighting: bool = False
    weighting_param: ParamDef | None = None
    num_refined_params: int = 0
    lam_a: float = _DEFAULT_LAM_A
    rs_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM
    rp_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM

    @classmethod
    def from_ast(
        cls,
        doc: InpDocument,
        xdd_node: AstNode | None = None,
        *,
        base_dir: Path | str | None = None,
        x_obs: Sequence[float] | np.ndarray | None = None,
        y_obs: Sequence[float] | np.ndarray | None = None,
        sigma: Sequence[float] | np.ndarray | None = None,
        state: Mapping[str, Any] | None = None,
        data_reg: DataRegistry | None = None,
        use_peak_buffer: bool | None = None,
        include_phases: bool = True,
    ) -> XddContext:
        """Build an ``XddContext`` from an ``InpDocument`` (XDD or top-level ``TopNode``)."""
        if xdd_node is not None:
            target_xdd = xdd_node
        elif doc.xdds:
            target_xdd = doc.xdds[0]
        else:
            target_xdd = doc.root

        merged_state = dict(state) if state is not None else {}
        xdd_chain = _build_lookup_chain(doc, phase_node=None, xdd_node=target_xdd)
        rs_mm, rp_mm, _, _ = _resolve_radii_from_chain(xdd_chain, doc, state=merged_state)

        lam_node = _find_lam_node_in_chain(xdd_chain)
        shared_emission: EmissionProfile | None = None
        if lam_node is not None:
            shared_emission = EmissionProfile.from_lam_node(
                lam_node,
                doc,
                xdd_node=target_xdd if isinstance(target_xdd, XddNode) else None,
                state=merged_state,
            )
            lam_a = shared_emission.effective_wavelength()
        else:
            lam_a = float(merged_state.get("Lam", _DEFAULT_LAM_A))

        resolved_base_dir: Path | None = None
        if base_dir is not None:
            resolved_base_dir = Path(base_dir)
        elif doc.source_name and doc.source_name not in ("<inline>", "<lam>"):
            cand = Path(doc.source_name).parent
            if cand.exists():
                resolved_base_dir = cand

        # Extract start_X / finish_X / extra_X / exclude via CorrectionsSpec
        xdd_corr = extract_corrections_from_ast(
            doc, phase_node=None, xdd_node=target_xdd, state=merged_state
        )
        start_x = xdd_corr.start_x
        finish_x = xdd_corr.finish_x

        rebin_dx = _eval_opt_chain_param(
            xdd_chain, "rebin_with_dx_of", doc, state=merged_state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a
        )
        rebin_start_at = _eval_opt_chain_param(
            xdd_chain, "rebin_start_x_at", doc, state=merged_state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a
        )
        x_calc_step = _eval_opt_chain_param(
            xdd_chain, "x_calculation_step", doc, state=merged_state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a
        )

        # Load or synthesize observed grid
        is_xye = False
        x_unit = "2theta"
        y_arr_obs: np.ndarray | None = None
        sig_arr: np.ndarray | None = None

        if x_obs is not None:
            x_arr = np.asarray(x_obs, dtype=np.float64)
            y_arr_obs = np.asarray(y_obs, dtype=np.float64) if y_obs is not None else None
            sig_arr = np.asarray(sigma, dtype=np.float64) if sigma is not None else None
            is_xye = bool(sig_arr is not None or _find_flag_in_chain(xdd_chain, "xye_format"))
        elif isinstance(target_xdd, XddNode) and (
            target_xdd.inline_data is not None or target_xdd.file_path is not None
        ):
            pd: PatternData
            if target_xdd.inline_data is not None:
                pd = parse_inline_xdd(
                    target_xdd.inline_data,
                    fmt=target_xdd.data_format,
                    range_idx=target_xdd.range_idx,
                )
            else:
                assert target_xdd.file_path is not None
                fpath = Path(target_xdd.file_path)
                if not fpath.is_absolute() and resolved_base_dir is not None:
                    cand_file = resolved_base_dir / fpath
                    if cand_file.is_file():
                        fpath = cand_file
                pd = read_xdd(fpath, fmt=target_xdd.data_format, range_idx=target_xdd.range_idx)

            x_arr = np.asarray(pd.x, dtype=np.float64)
            y_arr_obs = np.asarray(pd.y, dtype=np.float64) if y_obs is None else np.asarray(y_obs, dtype=np.float64)
            sig_arr = (
                (np.asarray(pd.sigma, dtype=np.float64) if pd.sigma is not None else None)
                if sigma is None
                else np.asarray(sigma, dtype=np.float64)
            )
            x_unit = pd.x_unit
            is_xye = bool(
                sig_arr is not None
                or _find_flag_in_chain(xdd_chain, "xye_format")
                or _find_flag_in_chain(xdd_chain, "gsas_format")
                or (target_xdd.data_format or "").lower() in ("xye", "xye_format", "tof_xye", "gsas", "gsas_format", "tof_gsas")
            )

            if rebin_dx is not None and rebin_dx > 0.0:
                if x_arr.size >= 2 and np.any(np.diff(x_arr) < 0.0):
                    r_idx = np.argsort(x_arr, kind="mergesort")
                    x_arr = x_arr[r_idx]
                    if y_arr_obs is not None:
                        y_arr_obs = y_arr_obs[r_idx]
                    if sig_arr is not None:
                        sig_arr = sig_arr[r_idx]
                x_arr, y_arr_obs, sig_arr = _rebin_pattern_linear_avg(
                    x_arr,
                    y_arr_obs,
                    sig_arr,
                    dx_new=rebin_dx,
                    start_x=start_x,
                    finish_x=finish_x,
                    rebin_start_at=rebin_start_at,
                )
        else:
            # Synthesize from yobs_eqn (or default grid if absent)
            yobs_p = _find_param_in_chain(xdd_chain, "yobs_eqn")
            x_arr, y_synthesized = _synthesize_yobs_eqn_grid(
                yobs_p,
                doc,
                scope_node=target_xdd,
                state=merged_state,
                x_calc_step=x_calc_step,
                lam_a=lam_a,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
            )
            y_arr_obs = np.asarray(y_obs, dtype=np.float64) if y_obs is not None else y_synthesized
            sig_arr = np.asarray(sigma, dtype=np.float64) if sigma is not None else None
            is_xye = bool(sig_arr is not None or _find_flag_in_chain(xdd_chain, "xye_format"))

        if x_arr.ndim != 1 or x_arr.size == 0:
            raise ValueError("x_grid must be a non-empty 1D array.")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("x_grid must contain only finite values.")

        x_sort_idx: np.ndarray | None = None
        if x_arr.size >= 2 and np.any(np.diff(x_arr) < 0.0):
            x_sort_idx = np.argsort(x_arr, kind="mergesort")
            x_sorted = x_arr[x_sort_idx]
        else:
            x_sorted = x_arr

        # Compute XWindowResult (fit_mask, bkg_domain, hkl_th2_bounds)
        window = apply_x_window_and_excludes(
            x_sorted,
            start_x=start_x,
            finish_x=finish_x,
            extra_x_left=xdd_corr.extra_x_left,
            extra_x_right=xdd_corr.extra_x_right,
            excludes=xdd_corr.excludes,
            exclude_pad_step=True,
            snap_to_grid=True,
        )
        if x_sort_idx is not None:
            fit_mask_orig = np.zeros(x_arr.shape, dtype=bool)
            excl_mask_orig = np.zeros(x_arr.shape, dtype=bool)
            fit_mask_orig[x_sort_idx] = window.fit_mask
            excl_mask_orig[x_sort_idx] = window.excluded_mask
            window = replace(
                window,
                x=x_arr,
                fit_mask=fit_mask_orig,
                excluded_mask=excl_mask_orig,
                x_fit=x_arr[fit_mask_orig],
            )

        # Extract background and user_y
        bkg_ctx, user_y_ctx = extract_background_from_ast(
            doc,
            xdd_node=target_xdd,
            x_obs=x_sorted,
            state=merged_state,
            base_dir=resolved_base_dir,
            include_phase_fit_objs=False,
        )
        if bkg_ctx is not None:
            new_x_min = max(float(window.bkg_domain[0]), float(x_sorted[0])) if start_x is not None else bkg_ctx.x_min
            new_x_max = min(float(window.bkg_domain[1]), float(x_sorted[-1])) if finish_x is not None else bkg_ctx.x_max
            if new_x_min != bkg_ctx.x_min or new_x_max != bkg_ctx.x_max:
                bkg_ctx = replace(bkg_ctx, x_min=new_x_min, x_max=new_x_max)

        # Build PhaseContexts for all active phases under target_xdd
        phases: list[PhaseContext] = []
        if include_phases:
            phase_nodes = _collect_phase_nodes(target_xdd)
            for pnode in phase_nodes:
                if isinstance(pnode, StrNode) and pnode.is_dummy:
                    continue
                p_lam_node = _find_direct_lam_node(pnode)
                p_em = shared_emission if p_lam_node is None else None
                phases.append(
                    PhaseContext.from_ast(
                        doc,
                        pnode,
                        xdd_node=target_xdd,
                        state=merged_state,
                        lam_a=None if p_lam_node is not None else lam_a,
                        emission=p_em,
                        data_reg=data_reg,
                        use_peak_buffer=use_peak_buffer,
                    )
                )

        weighting_p = _find_param_in_chain(xdd_chain, "weighting")
        n_refined = _count_refined_params_for_xdd(doc, target_xdd, phases=phases) if include_phases else 0

        return cls(
            x_grid=x_arr,
            y_obs=y_arr_obs,
            sigma=sig_arr,
            x_unit=x_unit,
            phases=tuple(phases),
            bkg_ctx=bkg_ctx,
            user_y_ctx=user_y_ctx,
            window=window,
            doc=doc,
            xdd_node=target_xdd,
            state=merged_state,
            x_calculation_step=x_calc_step,
            is_xye_weighting=is_xye,
            weighting_param=weighting_p,
            num_refined_params=n_refined,
            lam_a=lam_a,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
        )


@dataclass(frozen=True)
class PatternSimulationResult:
    """Full simulated XDD pattern result with background, phase curves, and fit statistics."""

    x: np.ndarray
    y_calc: np.ndarray
    y_bkg: np.ndarray
    y_obs: np.ndarray | None
    sigma: np.ndarray | None
    phase_profiles: tuple[PhaseProfile, ...]
    window: XWindowResult | None = None
    r_wp: float | None = None
    r_p: float | None = None
    r_exp: float | None = None
    gof: float | None = None


# ---------------------------------------------------------------------------
# AST / Rebinning / Evaluation Helpers
# ---------------------------------------------------------------------------


def _resolve_xdd_for_phase(
    doc: InpDocument,
    phase_node: AstNode,
    xdd_node: AstNode | None,
) -> AstNode:
    if xdd_node is not None:
        return xdd_node
    cur = phase_node.parent
    while cur is not None:
        if isinstance(cur, (XddNode, TopNode)):
            return cur
        cur = cur.parent
    if doc.xdds:
        return doc.xdds[0]
    return doc.root


def _build_lookup_chain(
    doc: InpDocument,
    *,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
) -> list[AstNode]:
    """Build innermost-first lookup chain including FitObjNode siblings."""
    base_chain: list[AstNode] = []
    for cand in (phase_node, xdd_node, doc.root):
        cur = cand
        while cur is not None:
            if all(cur is not existing for existing in base_chain):
                base_chain.append(cur)
            cur = cur.parent

    out: list[AstNode] = []
    seen: set[int] = set()

    def _add(n: AstNode) -> None:
        nid = id(n)
        if nid not in seen:
            seen.add(nid)
            out.append(n)

    for node in base_chain:
        if node is phase_node or node is xdd_node or node is doc.root:
            fit_siblings = [ch for ch in node.children if isinstance(ch, FitObjNode)]
            for fch in reversed(fit_siblings):
                _add(fch)
        _add(node)
    return out


_SIM_EVAL_RES_KEYS = frozenset((
    "Th",
    "Xo",
    "2Th",
    "Lam",
    "Rs",
    "Rp",
    "D_spacing",
    "H",
    "K",
    "L",
    "Peak_Calculation_Step",
    "a",
    "b",
    "c",
    "Lpa",
    "Lpb",
    "Lpc",
    "al",
    "be",
    "ga",
    "A_star",
    "B_star",
    "C_star",
    "cell_volume",
))


def _make_sim_eval_context(
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    rs_mm: float | None = None,
    rp_mm: float | None = None,
    lam_a: float | None = None,
    peak_calc_step: float | None = None,
    extra_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    evaluating_guard: set[int] | None = None,
    eval_cache: dict[int, float] | None = None,
    shared_eval_cache: bool = False,
    constants_cache: dict[int, float] | None = None,
    rng: Any = None,
):
    eval_state: dict[str, Any] = dict(state) if state is not None else {}
    if lam_a is not None:
        eval_state["Lam"] = float(lam_a)
    if rs_mm is not None:
        eval_state["Rs"] = float(rs_mm)
    if rp_mm is not None:
        eval_state["Rp"] = float(rp_mm)
    if th_rad is not None:
        eval_state["Th"] = float(th_rad)
        xo = 2.0 * math.degrees(float(th_rad))
        eval_state["Xo"] = xo
        eval_state["2Th"] = xo
    if d_spacing is not None:
        eval_state["D_spacing"] = float(d_spacing)
    elif th_rad is not None and lam_a is not None:
        s_th = math.sin(float(th_rad))
        if abs(s_th) > 1e-12:
            eval_state["D_spacing"] = float(lam_a) / (2.0 * s_th)
    if hkl is not None:
        eval_state["H"] = float(hkl[0])
        eval_state["K"] = float(hkl[1])
        eval_state["L"] = float(hkl[2])
    if peak_calc_step is not None:
        eval_state["Peak_Calculation_Step"] = float(peak_calc_step)
    if cell is not None:
        _cm_tup = getattr(cell, "_sim_eval_cell_items", None)
        if _cm_tup is None:
            rl = cell.reciprocal_lengths
            _cm_tup = (
                ("a", float(cell.a)),
                ("b", float(cell.b)),
                ("c", float(cell.c)),
                ("Lpa", float(cell.a)),
                ("Lpb", float(cell.b)),
                ("Lpc", float(cell.c)),
                ("al", float(cell.al)),
                ("be", float(cell.be)),
                ("ga", float(cell.ga)),
                ("A_star", float(rl[0])),
                ("B_star", float(rl[1])),
                ("C_star", float(rl[2])),
                ("cell_volume", float(cell.volume)),
            )
            try:
                object.__setattr__(cell, "_sim_eval_cell_items", _cm_tup)
            except Exception:
                pass
        if not eval_state:
            for _ck_s, _cv_s in _cm_tup:
                eval_state[_ck_s] = _cv_s
        else:
            for _ck_s, _cv_s in _cm_tup:
                eval_state.setdefault(_ck_s, _cv_s)
    if extra_reserved:
        for k, v in extra_reserved.items():
            eval_state[k] = float(v)

    guard = evaluating_guard if evaluating_guard is not None else set()
    ctx = doc.make_eval_context(
        scope_node=scope_node,
        state=eval_state,
        evaluating_guard=guard,
        eval_cache=eval_cache,
        shared_eval_cache=shared_eval_cache,
        constants_cache=constants_cache,
        rng=rng,
    )
    if eval_state:
        ctx_res = ctx.reserved
        for k in _SIM_EVAL_RES_KEYS & eval_state.keys():
            ctx_res[k] = float(eval_state[k])
    if extra_reserved:
        for k, v in extra_reserved.items():
            ctx.reserved[k] = float(v)
    if callbacks:
        ctx.callbacks.update(callbacks)

    base_get_attr = ctx.get_attr

    def _wrapped_get_attr(*args: Any) -> Any:
        if args and isinstance(args[0], str):
            key = args[0]
            if extra_reserved and key in extra_reserved:
                return float(extra_reserved[key])
            if key in eval_state and key not in ("Th", "Xo", "2Th"):
                val = base_get_attr(*args)
                if val == 0.0 and key in eval_state:
                    return eval_state[key]
                return val
            if (
                len(args) == 1
                and key in ("a", "b", "c", "al", "be", "ga")
                and key not in eval_state
                and key not in ctx.reserved
            ):
                val = base_get_attr(*args)
                if val != 0.0 or doc._find_attr_on_scope(key, scope_node) is not None:
                    return val
                sc = scope_node
                while sc is not None and not isinstance(sc, _PHASE_NODE_CLASSES):
                    sc = sc.parent
                if sc is not None:
                    from crystra.solver.problem import resolve_phase_lattice_default

                    val_def = resolve_phase_lattice_default(
                        doc,
                        sc,
                        key,
                        eval_param_fn=lambda p, _sc=sc: _eval_param(
                            p,
                            doc,
                            scope_node=p.owner_node or p.scope_node or _sc,
                            state=eval_state,
                            cell=cell,
                            hkl=hkl,
                            d_spacing=d_spacing,
                            th_rad=th_rad,
                            rs_mm=rs_mm,
                            rp_mm=rp_mm,
                            lam_a=lam_a,
                            peak_calc_step=peak_calc_step,
                            extra_reserved=extra_reserved,
                            callbacks=callbacks,
                            evaluating_guard=guard,
                        ),
                    )
                    if val_def is not None:
                        return val_def
                return val
        return base_get_attr(*args)

    ctx.get_attr = _wrapped_get_attr
    return ctx


def _eval_param(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    rs_mm: float | None = None,
    rp_mm: float | None = None,
    lam_a: float | None = None,
    peak_calc_step: float | None = None,
    extra_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    evaluating_guard: set[int] | None = None,
    eval_cache: dict[int, float] | None = None,
    shared_eval_cache: bool = False,
    constants_cache: dict[int, float] | None = None,
    rng: Any = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        guard = evaluating_guard if evaluating_guard is not None else set()
        if param.id in guard:
            raise ExprEvalError(
                f"Cyclic reference for parameter '{param.name}'",
                param.source_file,
                param.source_line,
            )
        guard.add(param.id)
        try:
            ctx = _make_sim_eval_context(
                doc,
                scope_node=param.owner_node or param.scope_node or scope_node,
                state=state,
                cell=cell,
                hkl=hkl,
                d_spacing=d_spacing,
                th_rad=th_rad,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved=extra_reserved,
                callbacks=callbacks,
                evaluating_guard=guard,
                eval_cache=eval_cache,
                shared_eval_cache=shared_eval_cache,
                constants_cache=constants_cache,
                rng=rng,
            )
            return float(param.expr.eval_float(ctx))
        finally:
            guard.discard(param.id)
    return float(param.initial_value)


def _make_site_param_evaluator(
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    cell: UnitCell | None,
    rs_mm: float,
    rp_mm: float,
    lam_a: float,
    eval_cache: dict[int, float] | None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    constants_cache: dict[int, float] | None = None,
    rng: Any = None,
) -> Callable[[ParamDef | None, AstNode, float], float]:
    vm_mod = get_native_vm()
    can_vm = (
        vm_mod is not None
        and not getattr(doc, "_active_attr_overrides", None)
        and not getattr(doc, "_active_phase_attr_overrides", None)
        and not getattr(doc, "_active_name_overrides", None)
    )
    scalar_res_f: dict[str, float] = {}
    if can_vm:
        act_res = getattr(doc, "_active_reserved", None)
        if act_res:
            for rk, rv in act_res.items():
                if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    scalar_res_f[str(rk)] = float(rv)
        scalar_res_f["Lam"] = float(lam_a)
        scalar_res_f["Rs"] = float(rs_mm)
        scalar_res_f["Rp"] = float(rp_mm)
        if cell is not None:
            rl = cell.reciprocal_lengths
            cell_map = {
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
            for ck, cv in cell_map.items():
                if state is not None and ck in state:
                    sv_c = state[ck]
                    if isinstance(sv_c, (int, float)) and not isinstance(sv_c, bool):
                        scalar_res_f[ck] = float(sv_c)
                    else:
                        scalar_res_f[ck] = cv
                else:
                    scalar_res_f[ck] = cv
        sres_fs = frozenset(scalar_res_f.keys())
        st_str_fs = (
            frozenset(
                k
                for k, v in state.items()
                if isinstance(k, str)
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and k not in scalar_res_f
            )
            if state
            else frozenset()
        )
        site_vm_cache = getattr(doc, "_site_scalar_vm_cache", None)
        if site_vm_cache is None:
            site_vm_cache = VmCacheDict()
            register_vm_cache_dict(site_vm_cache)
            setattr(doc, "_site_scalar_vm_cache", site_vm_cache)
        site_vm_hits: dict[Any, int] = getattr(doc, "_site_scalar_vm_hits", None)  # type: ignore[assignment]
        if site_vm_hits is None:
            site_vm_hits = {}
            setattr(doc, "_site_scalar_vm_hits", site_vm_hits)
    else:
        sres_fs = frozenset()
        st_str_fs = frozenset()
        site_vm_cache = None
        site_vm_hits = None

    ctx_cache: dict[int, Any] = {}
    guard: set[int] = set()
    shared_ec = eval_cache is not None
    globals_by_name = doc.params.globals_by_name

    def _eval_site_p(pdef: ParamDef | None, scope_node: AstNode, default: float = 0.0) -> float:
        if pdef is None:
            return default
        if (
            state is not None
            and pdef.name in state
            and (not pdef.is_local or pdef.name not in globals_by_name)
        ):
            return float(state[pdef.name])
        if pdef.expr is None:
            return float(pdef.initial_value)
        if eval_cache is not None and pdef.id in eval_cache:
            return eval_cache[pdef.id]

        eff_scope = pdef.owner_node or pdef.scope_node or scope_node
        if can_vm and site_vm_cache is not None:
            ckey = (id(pdef.expr), id(eff_scope), len(sres_fs), len(st_str_fs))
            entry = site_vm_cache.get(ckey)
            if (
                entry is not None
                and entry[1] is pdef.expr
                and entry[2] is eff_scope
                and entry[3] == sres_fs
                and entry[4] == st_str_fs
            ):
                comp = entry[0]
            else:
                assert site_vm_hits is not None
                _hc = site_vm_hits.get(ckey, 0) + 1
                site_vm_hits[ckey] = _hc
                if _hc < 2:
                    comp = None
                else:
                    comp = compile_expr_to_vm(
                        pdef.expr,
                        doc,
                        scope_node=eff_scope,
                        mode="scalar",
                        scalar_res_keys=sres_fs,
                        state_str_keys=st_str_fs,
                        allow_callbacks=False,
                    )
                    if len(site_vm_cache) < 8192:
                        site_vm_cache[ckey] = (comp, pdef.expr, eff_scope, sres_fs, st_str_fs)
            if comp is not None and not (constants_cache is not None and comp.has_constant):
                n_base = len(comp.base_prm_specs)
                if n_base > 0:
                    base_prms = np.empty(n_base, dtype=np.float64)
                    pdefs = comp.base_pdefs
                    pack_ok = True
                    for slot, (pid, pname, allow_nm, init_v, _act_i) in enumerate(comp.base_prm_specs):
                        if state is not None and pid in state:
                            sv = state[pid]
                            if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                                pack_ok = False
                                break
                            base_prms[slot] = float(sv)
                        elif state is not None and allow_nm and pname in state:
                            sv = state[pname]
                            if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                                pack_ok = False
                                break
                            base_prms[slot] = float(sv)
                        else:
                            pd = pdefs[slot] if slot < len(pdefs) else None
                            base_prms[slot] = float(pd.initial_value) if pd is not None else init_v
                else:
                    base_prms = np.empty(0, dtype=np.float64)
                    pack_ok = True

                if pack_ok:
                    n_rs = len(comp.res_scalar_specs)
                    if n_rs > 0:
                        res_scalars = np.empty(n_rs, dtype=np.float64)
                        for i_r, (_kind_r, key_r) in enumerate(comp.res_scalar_specs):
                            if key_r in scalar_res_f:
                                res_scalars[i_r] = scalar_res_f[key_r]
                            elif state is not None and key_r in state:
                                sv_r = state[key_r]
                                if isinstance(sv_r, bool) or not isinstance(sv_r, (int, float)):
                                    pack_ok = False
                                    break
                                res_scalars[i_r] = float(sv_r)
                            else:
                                pack_ok = False
                                break
                    else:
                        res_scalars = np.empty(0, dtype=np.float64)

                if pack_ok:
                    ok_vm, out_vm = vm_mod.eval_scalar(comp.program, base_prms, res_scalars, [])
                    if ok_vm and math.isfinite(out_vm):
                        fval = float(out_vm)
                        if eval_cache is not None:
                            eval_cache[pdef.id] = fval
                        return fval

        if pdef.id in guard:
            raise ExprEvalError(
                f"Cyclic reference for parameter '{pdef.name}'",
                pdef.source_file,
                pdef.source_line,
            )
        guard.add(pdef.id)
        try:
            sc_id = id(eff_scope)
            ctx = ctx_cache.get(sc_id)
            if ctx is None:
                ctx = _make_sim_eval_context(
                    doc,
                    scope_node=eff_scope,
                    state=state,
                    cell=cell,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=lam_a,
                    callbacks=callbacks,
                    evaluating_guard=guard,
                    eval_cache=eval_cache,
                    shared_eval_cache=shared_ec,
                    constants_cache=constants_cache,
                    rng=rng,
                )
                ctx_cache[sc_id] = ctx
            val = float(pdef.expr.eval_float(ctx))
            if eval_cache is not None:
                eval_cache[pdef.id] = val
            return val
        finally:
            guard.discard(pdef.id)

    return _eval_site_p


def _find_flag_in_chain(chain: Sequence[AstNode], key: str) -> bool:
    for node in chain:
        if node.attrs.get(key):
            return True
    return False


def _find_param_in_chain(chain: Sequence[AstNode], key: str) -> ParamDef | None:
    for node in chain:
        p = node.node_params.get(key)
        if isinstance(p, ParamDef):
            return p
    return None


def _find_param_or_attr_in_chain(chain: Sequence[AstNode], key: str) -> ParamDef | None:
    for node in chain:
        p = node.node_params.get(key)
        if isinstance(p, ParamDef):
            return p
        a = node.attrs.get(key)
        if isinstance(a, ParamDef):
            return a
    return None


def _resolve_pk_xo_d_bounds(
    phase_ctx: PhaseContext,
    eff_lo: float,
    eff_hi: float,
    base_state: Mapping[str, Any],
    lam_ref: float,
    callbacks: Mapping[str, Callable[..., Any]] | None,
) -> tuple[float, float | None]:
    """Probe ``pk_xo(D_spacing)`` to find active ``(d_min, d_max)`` covering ``[eff_lo, eff_hi]``."""
    pk_p = phase_ctx.pk_xo_param
    doc = phase_ctx.doc
    if pk_p is None or doc is None:
        return 0.25, None
    d_probe = np.geomspace(0.15, 60.0, 512)
    xo_vals = _eval_pk_xo_for_hkls(phase_ctx, None, d_probe, base_state, lam_ref, callbacks)
    in_win = np.isfinite(xo_vals) & (xo_vals >= eff_lo) & (xo_vals <= eff_hi)
    if np.any(in_win):
        d_in = d_probe[in_win]
        d_min_req = max(0.05, 0.90 * float(np.min(d_in)))
        d_max_req = min(200.0, 1.15 * float(np.max(d_in)))
        return d_min_req, d_max_req
    return 0.25, None


def _collect_pk_xo_deps(
    expr_node: Any,
    doc: InpDocument,
    scope: AstNode,
) -> tuple[bool, bool, tuple[str, ...]] | None:
    """Return (uses_th, uses_hkl, sorted_param_names) or None if uncacheable."""
    builtins = {
        "D_spacing", "Th", "H", "K", "L", "Lam", "Rs", "Rp",
        "a", "b", "c", "al", "be", "ga", "cell_volume", "Xo", "2Th",
    }
    uses_th = False
    uses_hkl = False
    param_names: set[str] = set()
    visited_exprs: set[tuple[int, int]] = set()
    stack: list[tuple[Any, AstNode]] = [(expr_node, scope)]
    while stack:
        node, cur_sc = stack.pop()
        if node is None:
            continue
        nid = (id(node), id(cur_sc))
        if nid in visited_exprs:
            continue
        visited_exprs.add(nid)
        tname = type(node).__name__
        if tname == "LiteralNode":
            continue
        if tname == "ConstantNode":
            stack.append((getattr(node, "inner", None), cur_sc))
            continue
        if tname == "ScopedExprNode":
            stack.append((getattr(node, "inner", None), getattr(node, "scope_node", None) or cur_sc))
            continue
        if tname == "UnaryOpNode":
            stack.append((getattr(node, "operand", None), cur_sc))
            continue
        if tname == "BinaryOpNode":
            stack.append((getattr(node, "left", None), cur_sc))
            stack.append((getattr(node, "right", None), cur_sc))
            continue
        if tname == "TernaryOpNode":
            stack.append((getattr(node, "cond", None), cur_sc))
            stack.append((getattr(node, "true_expr", None), cur_sc))
            stack.append((getattr(node, "false_expr", None), cur_sc))
            continue
        if tname == "CallNode":
            fn = str(getattr(node, "func", "")).lower()
            if fn in ("rand", "get", "lor", "val"):
                return None
            for a_node in getattr(node, "args", ()):
                stack.append((a_node, cur_sc))
            continue
        if tname == "VarNode":
            vname = str(getattr(node, "name", ""))
            if vname in ("Th", "Xo", "2Th"):
                uses_th = True
            elif vname in ("H", "K", "L"):
                uses_hkl = True
            elif vname not in builtins:
                param_names.add(vname)
                pdef = doc._lookup_param_in_scope(vname, cur_sc)
                if pdef is not None and pdef.expr is not None:
                    stack.append((pdef.expr, pdef.owner_node or cur_sc))
            continue
        return None
    return (uses_th, uses_hkl, tuple(sorted(param_names)))


def _collect_vec_expr_deps(
    expr_node: Any,
    doc: InpDocument,
    scope: AstNode,
) -> tuple[bool, bool, bool, bool, tuple[tuple[ParamDef, bool], ...], tuple[str, ...]] | None:
    """Return (uses_xo, uses_th, uses_d, uses_pk_step, tracked_pdefs, sorted_state_names) or None if uncacheable."""
    builtins_no_track = {"Pi", "Deg", "Rad", "Lam", "Rs", "Rp"}
    volatile_no_cache = {
        "H", "K", "L", "M", "Xi", "X",
        "Iter", "Cycle", "Cycle_Iter", "T", "r_wp", "r_p", "r_exp", "gof",
        "Get", "Rand", "Val", "Change",
    }
    uses_xo = False
    uses_th = False
    uses_d = False
    uses_pk_step = False
    tracked_pdefs: list[tuple[ParamDef, bool]] = []
    seen_pdef_ids: set[int] = set()
    state_names: set[str] = set()
    visited_exprs: set[tuple[int, int]] = set()
    doc_funcs = getattr(doc, "functions", None) or {}
    globals_by_name = doc.params.globals_by_name
    stack: list[tuple[Any, AstNode]] = [(expr_node, scope)]
    while stack:
        node, cur_sc = stack.pop()
        if node is None:
            continue
        nid = (id(node), id(cur_sc))
        if nid in visited_exprs:
            continue
        visited_exprs.add(nid)
        tname = type(node).__name__
        if tname == "LiteralNode":
            continue
        if tname == "ConstantNode":
            stack.append((getattr(node, "inner", None), cur_sc))
            continue
        if tname == "ScopedExprNode":
            stack.append((getattr(node, "inner", None), getattr(node, "scope_node", None) or cur_sc))
            continue
        if tname == "UnaryOpNode":
            stack.append((getattr(node, "operand", None), cur_sc))
            continue
        if tname == "BinaryOpNode":
            stack.append((getattr(node, "left", None), cur_sc))
            stack.append((getattr(node, "right", None), cur_sc))
            continue
        if tname == "TernaryOpNode":
            stack.append((getattr(node, "cond", None), cur_sc))
            stack.append((getattr(node, "true_expr", None), cur_sc))
            stack.append((getattr(node, "false_expr", None), cur_sc))
            continue
        if tname == "CallNode":
            raw_fn = str(getattr(node, "func", ""))
            if raw_fn in doc_funcs or raw_fn.lower() in _IMPURE_VEC_CALLS_LOWER:
                return None
            for a_node in getattr(node, "args", ()):
                stack.append((a_node, cur_sc))
            continue
        if tname == "VarNode":
            vname = str(getattr(node, "name", ""))
            if vname in ("Xo", "2Th"):
                uses_xo = True
            elif vname == "Th":
                uses_th = True
            elif vname == "D_spacing":
                uses_d = True
            elif vname == "Peak_Calculation_Step":
                uses_pk_step = True
            elif vname in volatile_no_cache:
                return None
            elif vname not in builtins_no_track:
                pdef = doc._lookup_param_in_scope(vname, cur_sc)
                if pdef is None:
                    state_names.add(vname)
                else:
                    if "val_on_continue" in pdef.attrs:
                        return None
                    allow_nm = (not pdef.is_local or pdef.name not in globals_by_name)
                    pid_k = id(pdef)
                    if pid_k not in seen_pdef_ids:
                        seen_pdef_ids.add(pid_k)
                        tracked_pdefs.append((pdef, allow_nm))
                    if pdef.expr is not None:
                        stack.append((pdef.expr, pdef.owner_node or pdef.scope_node or cur_sc))
            continue
        return None
    return (uses_xo, uses_th, uses_d, uses_pk_step, tuple(tracked_pdefs), tuple(sorted(state_names)))


def _eval_vec_pdef_cached_ops(
    p: ParamDef,
    sc: AstNode | None,
    inner: Any,
    n: int,
    th_arr: np.ndarray,
    d_arr: np.ndarray,
    eff_pk_step: float | None,
    pk_step_arr: np.ndarray | None,
    arr_vars: dict[str, np.ndarray],
    sc_res: dict[str, float],
) -> np.ndarray | None:
    doc = inner.doc
    doc_ver = getattr(doc.params, "_version", 0)
    if "val_on_continue" in p.attrs:
        deps = None
    else:
        deps_cache = getattr(doc, "_ops_vec_deps_cache", None)
        if deps_cache is None:
            deps_cache = {}
            setattr(doc, "_ops_vec_deps_cache", deps_cache)
        dkey = (id(p.expr), id(sc), doc_ver)
        deps = deps_cache.get(dkey, _MISSING_OPS_DEPS)
        if deps is _MISSING_OPS_DEPS:
            deps = _collect_vec_expr_deps(p.expr, doc, sc or doc.root)
            deps_cache[dkey] = deps

    if deps is not None:
        uses_xo, uses_th, uses_d, uses_pk_step, tracked_pdefs, state_names = deps
        st = inner.base_state
        pdef_vals = tuple(
            float(st[pd.id]) if pd.id in st
            else (
                float(st[pd.name]) if (allow_nm and pd.name in st)
                else (float(pd.initial_value) if pd.expr is None else None)
            )
            for pd, allow_nm in tracked_pdefs
        )
        st_vals = tuple(st.get(sn) for sn in state_names)
        pk_st_val = (
            st.get("Peak_Calculation_Step")
            if (uses_pk_step and pk_step_arr is None and eff_pk_step is None)
            else None
        )
        val_cache = getattr(doc, "_ops_vec_val_cache", None)
        if val_cache is None:
            val_cache = {}
            setattr(doc, "_ops_vec_val_cache", val_cache)
        vkey = (
            p.id,
            id(sc),
            doc_ver,
            n,
            float(inner.rs),
            float(inner.rp),
            float(inner.lam_a),
            float(eff_pk_step) if (uses_pk_step and pk_step_arr is None and eff_pk_step is not None) else None,
            pk_st_val,
            pdef_vals,
            st_vals,
        )
        hit = val_cache.get(vkey)
        if hit is not None:
            c_th, c_d, c_pk, c_arr = hit
            if (
                ((not uses_th and not uses_xo) or c_th is th_arr)
                and (not uses_d or c_d is d_arr)
                and (not uses_pk_step or c_pk is pk_step_arr)
            ):
                return c_arr
        res = eval_expr_vectorized(
            p.expr,
            doc,
            scope_node=sc,
            state=inner.base_state,
            array_vars=arr_vars,
            scalar_reserved=sc_res,
            eval_cache=inner.eval_cache,
        )
        if res is None:
            return None
        res_arr = np.asarray(res, dtype=np.float64)
        if res_arr.ndim == 0:
            res_arr = np.full(n, float(res_arr), dtype=np.float64)
        if not res_arr.flags.writeable:
            out_cached = res_arr
        else:
            out_cached = res_arr.copy()
            out_cached.setflags(write=False)
        if len(val_cache) > 4096:
            val_cache.clear()
        val_cache[vkey] = (
            th_arr if (uses_th or uses_xo) else None,
            d_arr if uses_d else None,
            pk_step_arr if uses_pk_step else None,
            out_cached,
        )
        return out_cached

    res = eval_expr_vectorized(
        p.expr,
        doc,
        scope_node=sc,
        state=inner.base_state,
        array_vars=arr_vars,
        scalar_reserved=sc_res,
        eval_cache=inner.eval_cache,
    )
    if res is None:
        return None
    return np.asarray(res, dtype=np.float64)


_MISSING_OPS_DEPS = object()


def _eval_pk_xo_for_hkls(
    phase_ctx: PhaseContext,
    hkls: HklTable | None,
    d_arr: np.ndarray,
    base_state: Mapping[str, Any],
    lam_ref: float,
    callbacks: Mapping[str, Callable[..., Any]] | None,
) -> np.ndarray:
    """Evaluate ``pk_xo`` across all reflections in ``hkls`` or ``d_arr``."""
    pk_p = phase_ctx.pk_xo_param
    doc = phase_ctx.doc
    n = len(d_arr)
    if pk_p is None or doc is None or n == 0:
        return np.full(n, np.nan, dtype=np.float64)
    if pk_p.expr is None:
        return np.full(n, float(pk_p.initial_value), dtype=np.float64)

    scope = pk_p.owner_node or phase_ctx.phase_node or phase_ctx.xdd_node or doc.root
    deps_cache = getattr(doc, "_pk_xo_deps_cache", None)
    if deps_cache is None:
        deps_cache = {}
        setattr(doc, "_pk_xo_deps_cache", deps_cache)
    deps_key = (id(pk_p.expr), id(scope))
    deps_info = deps_cache.get(deps_key)
    if deps_key not in deps_cache:
        deps_info = _collect_pk_xo_deps(pk_p.expr, doc, scope)
        deps_cache[deps_key] = deps_info

    cell = phase_ctx.cell
    cell_key = (
        (float(cell.a), float(cell.b), float(cell.c), float(cell.al), float(cell.be), float(cell.ga))
        if cell is not None
        else None
    )
    if deps_info is not None and not callbacks:
        uses_th, uses_hkl, pnames = deps_info
        dep_vals = tuple(base_state.get(pn) for pn in pnames)
        if all(v is not None for v in dep_vals):
            _doc_pk_xo_cache = getattr(doc, "_pk_xo_doc_cache", None)
            if _doc_pk_xo_cache is not None:
                _d_hit = _doc_pk_xo_cache.get((pk_p.id, id(scope), n))
                if _d_hit is not None:
                    c_d_arr, c_hkls, c_lam, c_rs, c_rp, c_cell, c_dep_vals, c_out = _d_hit
                    if (
                        c_lam == lam_ref
                        and c_rs == phase_ctx.rs_mm
                        and c_rp == phase_ctx.rp_mm
                        and c_cell == cell_key
                        and c_dep_vals == dep_vals
                        and (c_d_arr is d_arr or np.array_equal(c_d_arr, d_arr))
                        and (not uses_hkl or c_hkls is hkls)
                    ):
                        return c_out
            eval_cache = getattr(phase_ctx, "_pk_xo_eval_cache", None)
            if eval_cache is not None:
                c_pk_id, c_d_arr, c_hkls, c_lam, c_rs, c_rp, c_cell, c_dep_vals, c_out = eval_cache
                if (
                    c_pk_id == pk_p.id
                    and c_d_arr is d_arr
                    and (not uses_hkl or c_hkls is hkls)
                    and c_lam == lam_ref
                    and c_rs == phase_ctx.rs_mm
                    and c_rp == phase_ctx.rp_mm
                    and c_cell == cell_key
                    and c_dep_vals == dep_vals
                ):
                    return c_out
    else:
        uses_th = True
        uses_hkl = True

    st_base = dict(base_state)
    st_base["Lam"] = lam_ref
    st_base["Rs"] = phase_ctx.rs_mm
    st_base["Rp"] = phase_ctx.rp_mm
    if cell is not None:
        st_base.setdefault("a", cell.a)
        st_base.setdefault("b", cell.b)
        st_base.setdefault("c", cell.c)
        st_base.setdefault("al", cell.al)
        st_base.setdefault("be", cell.be)
        st_base.setdefault("ga", cell.ga)
        st_base.setdefault("cell_volume", cell.volume)
    d_vec = np.asarray(d_arr, dtype=np.float64)
    valid_d = d_vec > 0.0
    arr_vars_pk: dict[str, np.ndarray] = {"D_spacing": d_vec}
    if uses_th:
        if lam_ref > 0.0:
            safe_d = np.where(valid_d, d_vec, 1.0)
            ratio = np.clip(lam_ref / (2.0 * safe_d), -1.0, 1.0)
            th_vec = np.where(valid_d & (lam_ref <= 2.0 * safe_d), np.arcsin(ratio), 0.0)
        else:
            th_vec = np.zeros(n, dtype=np.float64)
        arr_vars_pk["Th"] = th_vec
    if uses_hkl and hkls is not None:
        arr_vars_pk["H"] = np.asarray(hkls.h, dtype=np.float64)
        arr_vars_pk["K"] = np.asarray(hkls.k, dtype=np.float64)
        arr_vars_pk["L"] = np.asarray(hkls.l, dtype=np.float64)
    if deps_info is not None:
        sc_res_pk = {
            k: float(st_base[k])
            for k in ("Lam", "Rs", "Rp", "a", "b", "c", "al", "be", "ga", "cell_volume", *deps_info[2])
            if k in st_base and isinstance(st_base[k], (int, float)) and not isinstance(st_base[k], bool)
        }
    else:
        sc_res_pk = {
            k: float(v)
            for k, v in st_base.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    vec_res = eval_expr_vectorized(
        pk_p.expr,
        doc,
        scope_node=scope,
        state=st_base,
        array_vars=arr_vars_pk,
        scalar_reserved=sc_res_pk,
        callbacks=callbacks,
    )
    if vec_res is not None:
        res_arr = np.asarray(vec_res, dtype=np.float64)
        if res_arr.ndim == 0:
            res_arr = np.full(n, float(res_arr), dtype=np.float64)
        out_vec = np.where(valid_d, res_arr, np.nan)
        if deps_info is not None and not callbacks and all(v is not None for v in dep_vals):
            out_vec.setflags(write=False)
            setattr(
                phase_ctx,
                "_pk_xo_eval_cache",
                (pk_p.id, d_arr, hkls, lam_ref, phase_ctx.rs_mm, phase_ctx.rp_mm, cell_key, dep_vals, out_vec),
            )
            _doc_pk_xo_cache2 = getattr(doc, "_pk_xo_doc_cache", None)
            if _doc_pk_xo_cache2 is None:
                _doc_pk_xo_cache2 = {}
                setattr(doc, "_pk_xo_doc_cache", _doc_pk_xo_cache2)
            elif len(_doc_pk_xo_cache2) >= 256:
                _doc_pk_xo_cache2.clear()
            _doc_pk_xo_cache2[(pk_p.id, id(scope), n)] = (
                np.array(d_arr, copy=True),
                hkls,
                lam_ref,
                phase_ctx.rs_mm,
                phase_ctx.rp_mm,
                cell_key,
                dep_vals,
                out_vec,
            )
        return out_vec
    out = np.full(n, np.nan, dtype=np.float64)
    for idx in range(n):
        dv = float(d_arr[idx])
        if dv <= 0.0:
            continue
        hkl_tup = (
            (float(hkls.h[idx]), float(hkls.k[idx]), float(hkls.l[idx]))
            if hkls is not None
            else (1.0, 0.0, 0.0)
        )
        th_r = (
            math.asin(min(1.0, max(-1.0, lam_ref / (2.0 * dv))))
            if lam_ref > 0.0 and lam_ref <= 2.0 * dv
            else 0.0
        )
        try:
            out[idx] = _eval_param(
                pk_p,
                doc,
                scope_node=scope,
                state=st_base,
                cell=phase_ctx.cell,
                hkl=hkl_tup,
                d_spacing=dv,
                th_rad=th_r,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_a=lam_ref,
                callbacks=callbacks,
            )
        except Exception:
            out[idx] = np.nan
    return out


def _compute_hkl_energies_ev(
    phase_ctx: PhaseContext,
    hkls: HklTable,
    base_state: Mapping[str, Any],
    lam_ref: float,
    callbacks: Mapping[str, Callable[..., Any]] | None,
) -> np.ndarray | None:
    """Evaluate ``d_spacing_to_energy_in_eV_for_f1_f11`` per reflection if present."""
    e_p = phase_ctx.energy_f1_f11_param
    doc = phase_ctx.doc
    if e_p is None or doc is None or len(hkls) == 0:
        return None
    n = len(hkls)
    out = np.empty(n, dtype=np.float64)
    st_base = dict(base_state)
    st_base["Lam"] = lam_ref
    st_base["Rs"] = phase_ctx.rs_mm
    st_base["Rp"] = phase_ctx.rp_mm
    if phase_ctx.cell is not None:
        st_base.setdefault("a", phase_ctx.cell.a)
        st_base.setdefault("b", phase_ctx.cell.b)
        st_base.setdefault("c", phase_ctx.cell.c)
        st_base.setdefault("al", phase_ctx.cell.al)
        st_base.setdefault("be", phase_ctx.cell.be)
        st_base.setdefault("ga", phase_ctx.cell.ga)
        st_base.setdefault("cell_volume", phase_ctx.cell.volume)
    scope = e_p.owner_node or phase_ctx.phase_node or phase_ctx.xdd_node or doc.root
    for idx in range(n):
        dv = float(hkls.d_spacing[idx])
        hkl_tup = (float(hkls.h[idx]), float(hkls.k[idx]), float(hkls.l[idx]))
        out[idx] = max(
            1.0,
            _eval_param(
                e_p,
                doc,
                scope_node=scope,
                state=st_base,
                cell=phase_ctx.cell,
                hkl=hkl_tup,
                d_spacing=dv,
                th_rad=0.0,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_a=lam_ref,
                callbacks=callbacks,
            ),
        )
    return out


def _local_grid_dx(x_eval: np.ndarray, x0: float, fallback_dx: float) -> float:
    n = x_eval.size
    if n < 2:
        return fallback_dx
    pos = int(np.searchsorted(x_eval, x0))
    if pos <= 0:
        dx = float(x_eval[1] - x_eval[0])
    elif pos >= n:
        dx = float(x_eval[-1] - x_eval[-2])
    else:
        dx = float(x_eval[pos] - x_eval[pos - 1])
    return dx if dx > 0.0 else fallback_dx


def _has_dynamic_peak_calc_step(phase_ctx: PhaseContext) -> bool:
    if phase_ctx.x_calc_step_param is not None and phase_ctx.x_calc_step_param.expr is not None:
        return True
    if phase_ctx.conv_step_param is not None and phase_ctx.conv_step_param.expr is not None:
        return True
    pt_tmpl = phase_ctx._peak_type_template
    if pt_tmpl is not None and (pt_tmpl.x_calc_angle_dep or pt_tmpl.conv_angle_dep):
        return True
    return False


def _eval_reflection_pk_step(
    phase_ctx: PhaseContext,
    x_eval: np.ndarray,
    tth_k: float,
    th_r: float,
    d_val: float | None,
    refl_state: Mapping[str, Any],
    lam_ref: float,
    default_pk_step: float,
    grid_dx: float,
    callbacks: Mapping[str, Callable[..., Any]] | None,
    *,
    hkl: tuple[float, float, float] | None = None,
) -> tuple[float, float]:
    """Return ``(eff_pk_step_for_reflection, local_grid_dx)``."""
    loc_dx = _local_grid_dx(x_eval, tth_k, grid_dx)
    base_conv_s = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
    conv_s = base_conv_s
    cs_p = phase_ctx.conv_step_param
    if cs_p is None and phase_ctx._peak_type_template is not None:
        raw_cv = phase_ctx._peak_type_template.conv_raw
        if isinstance(raw_cv, ParamDef):
            cs_p = raw_cv
    xc_p = phase_ctx.x_calc_step_param
    if xc_p is None and phase_ctx._peak_type_template is not None:
        raw_xc = phase_ctx._peak_type_template.x_calc_raw
        if isinstance(raw_xc, ParamDef):
            xc_p = raw_xc

    st_step: dict[str, Any] | None = None
    if phase_ctx.doc is not None and (
        (cs_p is not None and cs_p.expr is not None)
        or (xc_p is not None and xc_p.expr is not None)
    ):
        st_step = dict(refl_state)
        st_step["Xo"] = tth_k
        st_step["2Th"] = tth_k
        st_step["Th"] = th_r

    if cs_p is not None and cs_p.expr is not None and phase_ctx.doc is not None:
        assert st_step is not None
        try:
            c_val = _eval_param(
                cs_p,
                phase_ctx.doc,
                scope_node=cs_p.owner_node or phase_ctx.phase_node or phase_ctx.xdd_node or phase_ctx.doc.root,
                state=st_step,
                cell=phase_ctx.cell,
                hkl=hkl,
                d_spacing=d_val,
                th_rad=th_r,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_a=lam_ref,
                callbacks=callbacks,
            )
            if math.isfinite(c_val) and c_val > 0.0:
                conv_s = float(c_val)
        except Exception:
            pass

    if xc_p is not None and xc_p.expr is not None and phase_ctx.doc is not None:
        assert st_step is not None
        try:
            val = _eval_param(
                xc_p,
                phase_ctx.doc,
                scope_node=xc_p.owner_node or phase_ctx.phase_node or phase_ctx.xdd_node or phase_ctx.doc.root,
                state=st_step,
                cell=phase_ctx.cell,
                hkl=hkl,
                d_spacing=d_val,
                th_rad=th_r,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_a=lam_ref,
                callbacks=callbacks,
            )
            if math.isfinite(val) and val > 0.0:
                return float(val) / conv_s, loc_dx
        except Exception:
            pass
    if (phase_ctx.pk_xo_param is not None or tth_k > 180.0) and (
        phase_ctx.x_calculation_step is None or phase_ctx.x_calculation_step <= 0.0
    ):
        return loc_dx / conv_s, loc_dx
    if phase_ctx.x_calculation_step is not None and phase_ctx.x_calculation_step > 0.0:
        return float(phase_ctx.x_calculation_step) / conv_s, loc_dx
    return (float(default_pk_step) * base_conv_s) / conv_s, loc_dx


def _eval_opt_chain_param(
    chain: Sequence[AstNode],
    key: str,
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    th_rad: float | None = None,
    rs_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
    rp_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
    lam_a: float = _DEFAULT_LAM_A,
) -> float | None:
    for node in chain:
        p = node.node_params.get(key)
        if isinstance(p, ParamDef):
            return _eval_param(
                p,
                doc,
                scope_node=node,
                state=state,
                cell=cell,
                th_rad=th_rad,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                lam_a=lam_a,
            )
        if key in node.attrs and isinstance(node.attrs[key], (int, float)) and not isinstance(node.attrs[key], bool):
            return float(node.attrs[key])
    return None


def _resolve_radii_from_chain(
    chain: Sequence[AstNode],
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None = None,
) -> tuple[float, float, bool, bool]:
    rs_p = _find_param_in_chain(chain, "Rs")
    rp_p = _find_param_in_chain(chain, "Rp")
    rad_p = _find_param_in_chain(chain, "Radius")
    has_rs = rs_p is not None or rad_p is not None
    has_rp = rp_p is not None or rad_p is not None

    rs_val = _DEFAULT_GONIOMETER_RADIUS_MM
    if rs_p is not None:
        rs_val = _eval_param(
            rs_p, doc, scope_node=rs_p.owner_node or chain[0], state=state, rs_mm=_DEFAULT_GONIOMETER_RADIUS_MM, rp_mm=_DEFAULT_GONIOMETER_RADIUS_MM
        )
    elif rad_p is not None:
        rs_val = _eval_param(
            rad_p, doc, scope_node=rad_p.owner_node or chain[0], state=state, rs_mm=_DEFAULT_GONIOMETER_RADIUS_MM, rp_mm=_DEFAULT_GONIOMETER_RADIUS_MM
        )

    rp_val = rs_val
    if rp_p is not None:
        rp_val = _eval_param(
            rp_p, doc, scope_node=rp_p.owner_node or chain[0], state=state, rs_mm=rs_val, rp_mm=rs_val
        )
    elif rad_p is not None and rs_p is None:
        rp_val = rs_val

    return float(rs_val), float(rp_val), has_rs, has_rp


def _find_direct_lam_node(node: AstNode) -> LamNode | None:
    for ch in node.children:
        if isinstance(ch, LamNode):
            return ch
    for ch in node.children:
        if isinstance(ch, FitObjNode):
            for sub in ch.children:
                if isinstance(sub, LamNode):
                    return sub
    return None


def _find_lam_node_in_chain(chain: Sequence[AstNode]) -> LamNode | None:
    for node in chain:
        for ch in node.children:
            if isinstance(ch, LamNode):
                return ch
    return None


def _space_group_from_shubnikov(
    mag_sg: ShubnikovGroup,
    data_reg: DataRegistry | None = None,
) -> SpaceGroup:
    sym_ops = [SymOp(R=op.R, t=op.t, t_twelfths=op.t_twelfths) for op in mag_sg.ops]
    return SpaceGroup.from_sym_ops(sym_ops, hm_symbol=mag_sg.symbol, data_reg=data_reg)


_UNIT_CELL_SG_CACHE: dict[int, tuple[weakref.ref[SpaceGroup], dict[tuple[tuple[str, float], ...], UnitCell]]] = {}
_UNIT_CELL_NONE_CACHE: dict[tuple[tuple[str, float], ...], UnitCell] = {}
_PB_REL_U_TEMPLATE_CACHE: OrderedDict[tuple[float, float, float], tuple[int, np.ndarray, float, float, float]] = OrderedDict()


def clear_simulator_caches() -> None:
    """Clear bounded simulator caches at session boundaries."""
    _UNIT_CELL_SG_CACHE.clear()
    _UNIT_CELL_NONE_CACHE.clear()
    _SITE_EXTRACT_PLAN_CACHE.clear()
    _OP_OFFSETS_CACHE.clear()
    _EVAL_GRID_CACHE.clear()
    _UNIF_GRID_CACHE.clear()
    _PB_REL_U_TEMPLATE_CACHE.clear()


def _build_unit_cell_from_phase(
    phase_node: AstNode,
    doc: InpDocument,
    *,
    sg: SpaceGroup | None,
    state: Mapping[str, Any] | None,
    rs_mm: float,
    rp_mm: float,
    lam_a: float,
    cell_entries_override: Mapping[str, ParamDef | float] | None = None,
    any_cell_expr_override: bool | None = None,
    eval_cache: dict[int, float] | None = None,
) -> UnitCell | None:
    if cell_entries_override is not None:
        cell_entries: dict[str, ParamDef | float] = dict(cell_entries_override)
    else:
        cell_entries = {}
        _phase_owner_params_uc = doc.params.params_by_owner_id(id(phase_node))
        for key in ("a", "b", "c", "al", "be", "ga"):
            p = phase_node.node_params.get(key)
            if isinstance(p, ParamDef):
                cell_entries[key] = p
            elif (
                key in phase_node.attrs
                and isinstance(phase_node.attrs[key], (int, float))
                and not isinstance(phase_node.attrs[key], bool)
            ):
                cell_entries[key] = float(phase_node.attrs[key])
            else:
                for gp in _phase_owner_params_uc:
                    if gp.keyword == key:
                        cell_entries[key] = gp
                        break

    if not cell_entries:
        return None

    cell_vals: dict[str, float] = {}
    use_shared_cache = eval_cache is not None
    any_cell_expr = (
        any_cell_expr_override
        if any_cell_expr_override is not None
        else any(isinstance(entry, ParamDef) and entry.expr is not None for entry in cell_entries.values())
    )
    if any_cell_expr:
        cell_guard: set[int] = set()
        had_instance_attr = "make_eval_context" in doc.__dict__
        orig_make_eval_context = doc.make_eval_context

        def _cell_make_eval_context(*args: Any, **kwargs: Any) -> Any:
            eff_guard = kwargs.get("evaluating_guard")
            if eff_guard is None:
                eff_guard = cell_guard
                kwargs["evaluating_guard"] = eff_guard
            sub_ctx = orig_make_eval_context(*args, **kwargs)
            sub_scope = kwargs.get("scope_node")
            if sub_scope is None and args:
                sub_scope = args[0]
            sub_state = kwargs.get("state")
            if sub_state is None and len(args) > 1:
                sub_state = args[1]
            orig_ga = sub_ctx.get_attr

            def _cell_get_attr(*ga_args: Any) -> Any:
                if len(ga_args) == 1 and isinstance(ga_args[0], str):
                    key = ga_args[0]
                    found = doc._find_attr_on_scope(key, sub_scope)
                    if isinstance(found, ParamDef) and found.expr is not None:
                        in_state = (
                            sub_state is not None
                            and found.name in sub_state
                            and (not found.is_local or found.name not in doc.params.globals_by_name)
                        )
                        if not in_state:
                            if found.id in eff_guard:
                                raise ExprEvalError(
                                    f"Cyclic reference for parameter '{found.name}'",
                                    found.source_file,
                                    found.source_line,
                                )
                            eff_guard.add(found.id)
                            try:
                                return orig_ga(*ga_args)
                            finally:
                                eff_guard.discard(found.id)
                    if (
                        found is None
                        and key in ("a", "b", "c", "al", "be", "ga")
                        and key not in sub_ctx.reserved
                        and (sub_state is None or key not in sub_state)
                    ):
                        val = orig_ga(*ga_args)
                        if val != 0.0:
                            return val
                        sc = sub_scope
                        while sc is not None and not isinstance(sc, _PHASE_NODE_CLASSES):
                            sc = sc.parent
                        target_phase = sc if sc is not None else phase_node
                        from crystra.solver.problem import resolve_phase_lattice_default

                        val_def = resolve_phase_lattice_default(
                            doc,
                            target_phase,
                            key,
                            eval_param_fn=lambda p, _sc=target_phase: _eval_param(
                                p,
                                doc,
                                scope_node=p.owner_node or p.scope_node or _sc,
                                state=sub_state if sub_state is not None else state,
                                rs_mm=rs_mm,
                                rp_mm=rp_mm,
                                lam_a=lam_a,
                                evaluating_guard=eff_guard,
                            ),
                        )
                        if val_def is not None:
                            return val_def
                        return val
                return orig_ga(*ga_args)

            sub_ctx.get_attr = _cell_get_attr
            return sub_ctx

        doc.make_eval_context = _cell_make_eval_context  # type: ignore[method-assign]
        try:
            for key, entry in cell_entries.items():
                if isinstance(entry, ParamDef):
                    cell_vals[key] = _eval_param(
                        entry,
                        doc,
                        scope_node=phase_node,
                        state=state,
                        rs_mm=rs_mm,
                        rp_mm=rp_mm,
                        lam_a=lam_a,
                        eval_cache=eval_cache,
                        shared_eval_cache=use_shared_cache,
                        evaluating_guard=cell_guard,
                    )
                else:
                    cell_vals[key] = entry
        finally:
            if had_instance_attr:
                doc.make_eval_context = orig_make_eval_context  # type: ignore[method-assign]
            else:
                doc.__dict__.pop("make_eval_context", None)
    else:
        for key, entry in cell_entries.items():
            if isinstance(entry, ParamDef):
                cell_vals[key] = _eval_param(
                    entry,
                    doc,
                    scope_node=phase_node,
                    state=state,
                    rs_mm=rs_mm,
                    rp_mm=rp_mm,
                    lam_a=lam_a,
                    eval_cache=eval_cache,
                    shared_eval_cache=use_shared_cache,
                )
            else:
                cell_vals[key] = entry

    if sg is not None:
        sg_id = id(sg)
        uc_entry = _UNIT_CELL_SG_CACHE.get(sg_id)
        if uc_entry is None or uc_entry[0]() is not sg:
            uc_map: dict[tuple[tuple[str, float], ...], UnitCell] = {}
            try:
                sg_ref = weakref.ref(sg)
                weakref.finalize(sg, _UNIT_CELL_SG_CACHE.pop, sg_id, None)
            except TypeError:
                sg_ref = None  # type: ignore[assignment]
            if sg_ref is not None:
                _UNIT_CELL_SG_CACHE[sg_id] = (sg_ref, uc_map)
        else:
            uc_map = uc_entry[1]
        ckey = tuple(sorted((k, float(v)) for k, v in cell_vals.items()))
        uc_hit = uc_map.get(ckey)
        if uc_hit is not None:
            return uc_hit
        uc_val = UnitCell.from_space_group(sg, cell_vals, use_system_angles=True)
        if len(uc_map) >= 512:
            uc_map.clear()
        uc_map[ckey] = uc_val
        return uc_val
    if "a" not in cell_vals:
        return None
    ckey_n = tuple(sorted((k, float(v)) for k, v in cell_vals.items()))
    uc_hit_n = _UNIT_CELL_NONE_CACHE.get(ckey_n)
    if uc_hit_n is not None:
        return uc_hit_n
    a_v = cell_vals["a"]
    uc_val_n = UnitCell(
        a=a_v,
        b=cell_vals.get("b", a_v),
        c=cell_vals.get("c", a_v),
        al=cell_vals.get("al", 90.0),
        be=cell_vals.get("be", 90.0),
        ga=cell_vals.get("ga", 90.0),
    )
    if len(_UNIT_CELL_NONE_CACHE) >= 512:
        _UNIT_CELL_NONE_CACHE.clear()
    _UNIT_CELL_NONE_CACHE[ckey_n] = uc_val_n
    return uc_val_n


_SITE_EXTRACT_PLAN_CACHE: dict[tuple[int, int], tuple[Any, ...]] = {}


def _extract_site_models(
    phase_node: AstNode,
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    cell: UnitCell | None,
    rs_mm: float,
    rp_mm: float,
    lam_a: float,
    eval_cache: dict[int, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    constants_cache: dict[int, float] | None = None,
    rng: Any = None,
) -> tuple[SiteModel, ...]:
    plan_key = (id(phase_node), id(doc))
    site_plan_entry = _SITE_EXTRACT_PLAN_CACHE.get(plan_key)
    if site_plan_entry is None:
        adp_keys = ("u11", "u22", "u33", "u12", "u13", "u23")
        entries: list[Any] = []
        all_static_exprs = True
        for ch in phase_node.children:
            if not isinstance(ch, SiteNode):
                continue
            px = ch.node_params.get("x")
            py = ch.node_params.get("y")
            pz = ch.node_params.get("z")
            if (px is not None and px.expr is not None) or (py is not None and py.expr is not None) or (pz is not None and pz.expr is not None):
                all_static_exprs = False
            has_adps = bool(ch.adps) or any(k in ch.node_params for k in adp_keys)
            adp_pdefs: tuple[ParamDef | None, ...] | None = None
            if has_adps:
                adp_pdefs = tuple(
                    ch.adps.get(ak)
                    or (ch.node_params[ak] if ak in ch.node_params and isinstance(ch.node_params[ak], ParamDef) else None)
                    for ak in adp_keys
                )
                if any(ap is not None and ap.expr is not None for ap in adp_pdefs):
                    all_static_exprs = False
            raw_pairs: list[list[Any]] = []
            has_site_beq = False
            fallback_beq_p: ParamDef | None = None
            occ_idx = 0
            site_params = doc.params.params_by_owner(ch)
            for p in site_params:
                if p.keyword == "occ":
                    if occ_idx < len(ch.occupancies):
                        species = ch.occupancies[occ_idx][0]
                    else:
                        species = str(p.attrs.get("species", ""))
                    occ_idx += 1
                    raw_pairs.append([str(species), p, None])
                    if p.expr is not None:
                        all_static_exprs = False
                elif p.keyword == "beq":
                    has_site_beq = True
                    if p.expr is not None:
                        all_static_exprs = False
                    if raw_pairs:
                        raw_pairs[-1][2] = p
                    else:
                        fallback_beq_p = p
            use_occ_fallback = len(raw_pairs) < len(ch.occupancies) and bool(ch.occupancies)
            if use_occ_fallback and any(isinstance(op, ParamDef) and op.expr is not None for _, op in ch.occupancies):
                all_static_exprs = False
            if not has_site_beq:
                beq_p = ch.node_params.get("beq")
                fallback_beq_p = beq_p if isinstance(beq_p, ParamDef) else None
                if fallback_beq_p is not None and fallback_beq_p.expr is not None:
                    all_static_exprs = False
            entries.append((
                ch,
                ch.site_name,
                px,
                py,
                pz,
                adp_pdefs,
                tuple((sp, op, bp) for sp, op, bp in raw_pairs),
                fallback_beq_p,
                has_site_beq,
                use_occ_fallback,
                tuple((str(sp), occ_p) for sp, occ_p in ch.occupancies) if use_occ_fallback else (),
            ))
        site_plan_entry = (tuple(entries), all_static_exprs)
        if len(_SITE_EXTRACT_PLAN_CACHE) > 2048:
            _SITE_EXTRACT_PLAN_CACHE.clear()
        _SITE_EXTRACT_PLAN_CACHE[plan_key] = site_plan_entry

    site_plan, all_static_exprs = site_plan_entry
    if all_static_exprs:
        globals_by_name = doc.params.globals_by_name
        if state is None:
            def eval_site_fn(pdef: ParamDef | None, _scope_node: AstNode, default: float = 0.0) -> float:
                return default if pdef is None else float(pdef.initial_value)
        else:
            def eval_site_fn(pdef: ParamDef | None, _scope_node: AstNode, default: float = 0.0) -> float:
                if pdef is None:
                    return default
                if pdef.name in state and (not pdef.is_local or pdef.name not in globals_by_name):
                    return float(state[pdef.name])
                return float(pdef.initial_value)
    else:
        if eval_cache is None and constants_cache is None and rng is None:
            eval_cache = {}
        eval_site_fn = _make_site_param_evaluator(
            doc,
            state=state,
            cell=cell,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            lam_a=lam_a,
            eval_cache=eval_cache,
            callbacks=callbacks,
            constants_cache=constants_cache,
            rng=rng,
        )

    models: list[SiteModel] = []
    for (
        ch,
        site_name,
        px,
        py,
        pz,
        adp_pdefs,
        raw_pairs_tpl,
        fallback_beq_p,
        has_site_beq,
        use_occ_fallback,
        ch_occs_tpl,
    ) in site_plan:
        xyz = (
            eval_site_fn(px, ch, 0.0),
            eval_site_fn(py, ch, 0.0),
            eval_site_fn(pz, ch, 0.0),
        )
        u6: tuple[float, float, float, float, float, float] | None = None
        if adp_pdefs is not None:
            u6 = (
                eval_site_fn(adp_pdefs[0], ch, 0.0),
                eval_site_fn(adp_pdefs[1], ch, 0.0),
                eval_site_fn(adp_pdefs[2], ch, 0.0),
                eval_site_fn(adp_pdefs[3], ch, 0.0),
                eval_site_fn(adp_pdefs[4], ch, 0.0),
                eval_site_fn(adp_pdefs[5], ch, 0.0),
            )
        fallback_beq = eval_site_fn(fallback_beq_p, ch, 0.0) if fallback_beq_p is not None else 0.0
        if use_occ_fallback:
            existing_by_sp: dict[str, float] = {}
            for sp_r, _op_r, bp_r in raw_pairs_tpl:
                if bp_r is not None:
                    existing_by_sp[sp_r] = eval_site_fn(bp_r, ch, 0.0)
            resolved_pairs = [
                (
                    sp,
                    eval_site_fn(occ_p, ch, 1.0) if isinstance(occ_p, ParamDef) else float(occ_p),
                    existing_by_sp.get(sp, fallback_beq),
                )
                for sp, occ_p in ch_occs_tpl
            ]
        else:
            resolved_pairs = [
                (
                    sp_r,
                    eval_site_fn(op_r, ch, 1.0),
                    fallback_beq if bp_r is None else eval_site_fn(bp_r, ch, 0.0),
                )
                for sp_r, op_r, bp_r in raw_pairs_tpl
            ]
        if not resolved_pairs:
            continue
        if len(resolved_pairs) == 1 or u6 is not None:
            models.append(
                SiteModel(
                    xyz=xyz,
                    occupancies=tuple((sp, ov) for sp, ov, _ in resolved_pairs),
                    beq=resolved_pairs[0][2],
                    u6=u6,
                    label=site_name,
                )
            )
        else:
            b0 = resolved_pairs[0][2]
            if all(bv == b0 for _, _, bv in resolved_pairs[1:]):
                models.append(
                    SiteModel(
                        xyz=xyz,
                        occupancies=tuple((sp, ov) for sp, ov, _ in resolved_pairs),
                        beq=b0,
                        u6=None,
                        label=site_name,
                    )
                )
            else:
                for sp, ov, bv in resolved_pairs:
                    models.append(
                        SiteModel(
                            xyz=xyz,
                            occupancies=((sp, ov),),
                            beq=bv,
                            u6=None,
                            label=site_name,
                        )
                    )
    return tuple(models)


def _extract_omit_hkls(phase_node: AstNode) -> tuple[tuple[int, int, int], ...]:
    raw = phase_node.attrs.get("omit_hkls")
    if not raw:
        return ()
    out: list[tuple[int, int, int]] = []
    for item in raw:
        if isinstance(item, (tuple, list)) and len(item) == 3:
            out.append((int(item[0]), int(item[1]), int(item[2])))
    return tuple(out)


def _extract_atom_overrides(
    phase_node: AstNode,
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    cell: UnitCell | None = None,
    lam_a: float | None = None,
) -> dict[str, AtomAnomOverride] | None:
    # Check DirectiveNode or attrs for f0_f1_f11_atom
    overrides: dict[str, AtomAnomOverride] = {}
    for ch in phase_node.children:
        if isinstance(ch, DirectiveNode) and ch.keyword == "f0_f1_f11_atom":
            sp = str(ch.name or (ch.args[0] if ch.args else "")).strip()
            if not sp:
                continue

            def _get_f(kw: str) -> float | Callable[[np.ndarray], np.ndarray] | None:
                p = ch.node_params.get(kw)
                if not isinstance(p, ParamDef):
                    return None
                if p.expr is not None:
                    vdeps, _ = doc.collect_pdef_volatile_deps(p)
                    if any(k in vdeps for k in ("D_spacing", "Th", "Xo", "X", "2Th")):
                        base_st = dict(state) if state is not None else {}

                        def _eval_s_arr(
                            s_arr: np.ndarray,
                            _p: ParamDef = p,
                            _ch: DirectiveNode = ch,
                            _st: dict[str, Any] = base_st,
                        ) -> np.ndarray:
                            out = np.empty(len(s_arr), dtype=np.float64)
                            cache_s: dict[float, float] = {}
                            for idx_s, sv in enumerate(s_arr):
                                sf = float(sv)
                                if sf not in cache_s:
                                    dv = 0.5 / sf if sf > 1e-12 else 1.0e6
                                    st_i = dict(_st)
                                    st_i["D_spacing"] = dv
                                    if lam_a is not None and lam_a > 0.0 and dv > 0.0:
                                        sin_th = min(1.0, max(-1.0, lam_a / (2.0 * dv)))
                                        th_v = math.asin(sin_th)
                                        st_i["Th"] = th_v
                                        xo_v = math.degrees(2.0 * th_v)
                                        st_i["Xo"] = xo_v
                                        st_i["2Th"] = xo_v
                                        st_i["X"] = xo_v
                                    cache_s[sf] = float(_eval_param(_p, doc, scope_node=_ch, state=st_i, cell=cell, lam_a=lam_a))
                                out[idx_s] = cache_s[sf]
                            return out

                        return _eval_s_arr
                return _eval_param(p, doc, scope_node=ch, state=state, cell=cell, lam_a=lam_a)

            overrides[sp] = AtomAnomOverride(f0=_get_f("f0"), f1=_get_f("f1"), f11=_get_f("f11"))
    return overrides or None


def _detect_capillary_beam_mode(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
) -> Literal["parallel", "divergent", "convergent"] | None:
    if _find_flag_in_chain(scope_chain, "capillary_divergent_beam"):
        return "divergent"
    if _find_flag_in_chain(scope_chain, "capillary_parallel_beam"):
        return "parallel"
    for node in scope_chain:
        for ch in node.children:
            if isinstance(ch, DirectiveNode):
                if ch.keyword == "capillary_divergent_beam":
                    return "divergent"
                if ch.keyword == "capillary_parallel_beam":
                    return "parallel"
    has_cap = any("capillary_diameter_mm" in n.node_params for n in scope_chain)
    if has_cap and doc.source_text:
        cleaned = strip_comments(doc.source_text)
        if _CAP_DIVERGENT_RE.search(cleaned):
            return "divergent"
        if _CAP_PARALLEL_RE.search(cleaned):
            return "parallel"
    return None


def _detect_lpsd_spill(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    rs_mm: float,
    rp_mm: float,
    lam_a: float,
) -> bool | None:
    p = _find_param_in_chain(scope_chain, "lpsd_beam_spill_correct_intensity")
    if p is not None:
        return _eval_param(p, doc, scope_node=p.owner_node or scope_chain[0], state=state, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a) != 0.0
    for node in scope_chain:
        if "lpsd_beam_spill_correct_intensity" in node.attrs:
            return bool(node.attrs["lpsd_beam_spill_correct_intensity"])
        for ch in node.children:
            if isinstance(ch, DirectiveNode) and ch.keyword == "lpsd_beam_spill_correct_intensity":
                if ch.args:
                    try:
                        return float(ch.args[0]) != 0.0
                    except (TypeError, ValueError):
                        pass
                return True
    has_lpsd = any("lpsd_th2_angular_range_degrees" in n.node_params for n in scope_chain)
    if has_lpsd and doc.source_text:
        cleaned = strip_comments(doc.source_text)
        m = _LPSD_SPILL_RE.search(cleaned)
        if m is not None:
            return float(m.group(1)) != 0.0
    return None


def _make_fast_ud_fn(
    orig_fn: Callable[[np.ndarray], np.ndarray],
    ud_expr: ExprNode,
    doc: InpDocument,
    cnode: AstNode,
    state: Mapping[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None,
    eval_cache: dict[int, float] | None,
) -> Callable[[np.ndarray], np.ndarray]:
    xo_deg = 2.0 * math.degrees(float(th_rad))
    scalar_res: dict[str, float] = {
        "Th": float(th_rad),
        "Xo": xo_deg,
        "2Th": xo_deg,
        "Rs": float(rs),
        "Rp": float(rp),
        "Lam": float(lam_a),
    }
    if d_spacing is not None:
        scalar_res["D_spacing"] = float(d_spacing)
    elif abs(math.sin(float(th_rad))) > 1e-12 and lam_a > 0.0:
        scalar_res["D_spacing"] = float(lam_a) / (2.0 * math.sin(float(th_rad)))
    if peak_calc_step is not None:
        scalar_res["Peak_Calculation_Step"] = float(peak_calc_step)
    eff_st = dict(state) if state is not None else {}

    def _fast_u_fn(x_arr: Any) -> Any:
        x_in = np.asarray(x_arr, dtype=np.float64)
        if x_in.ndim == 0:
            res = eval_expr_vectorized(
                ud_expr,
                doc,
                scope_node=cnode,
                state=eff_st,
                array_vars={"X": np.array([float(x_in)], dtype=np.float64)},
                scalar_reserved=scalar_res,
                eval_cache=eval_cache,
            )
            if res is not None:
                return float(res[0])
            return orig_fn(x_arr)
        if x_in.ndim == 1:
            res = eval_expr_vectorized(
                ud_expr,
                doc,
                scope_node=cnode,
                state=eff_st,
                array_vars={"X": x_in},
                scalar_reserved=scalar_res,
                eval_cache=eval_cache,
            )
            if res is not None:
                return res
        return orig_fn(x_arr)

    return _fast_u_fn


def _make_fast_ft_fn(
    orig_fn: Callable[[np.ndarray], np.ndarray],
    ft_expr: ExprNode,
    doc: InpDocument,
    cnode: AstNode,
    state: Mapping[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None,
    eval_cache: dict[int, float] | None,
    vm_cache: dict[tuple[int, int, frozenset[str]], Any] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    xo_deg = 2.0 * math.degrees(float(th_rad))
    scalar_res: dict[str, float] = {
        "Th": float(th_rad),
        "Xo": xo_deg,
        "2Th": xo_deg,
        "Rs": float(rs),
        "Rp": float(rp),
        "Lam": float(lam_a),
    }
    if d_spacing is not None:
        scalar_res["D_spacing"] = float(d_spacing)
    elif abs(math.sin(float(th_rad))) > 1e-12 and lam_a > 0.0:
        scalar_res["D_spacing"] = float(lam_a) / (2.0 * math.sin(float(th_rad)))
    if peak_calc_step is not None:
        scalar_res["Peak_Calculation_Step"] = float(peak_calc_step)
    eff_st = dict(state) if state is not None else {}
    st_keys = frozenset(
        k for k, v in eff_st.items()
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
    )
    sc_keys = frozenset(scalar_res.keys())
    vm_slot: list[Any] = [None]

    def _fast_re_fn(k_arr: Any) -> Any:
        k_in = np.asarray(k_arr, dtype=np.float64)
        if k_in.ndim == 1:
            if vm_slot[0] is None:
                from crystra.inp._vm_bridge import compile_expr_to_vm, get_native_vm

                vm_mod = get_native_vm()
                if vm_mod is not None and doc is not None:
                    ckey = (id(ft_expr), id(cnode), st_keys)
                    comp = vm_cache.get(ckey) if vm_cache is not None else None
                    if comp is None and (vm_cache is None or ckey not in vm_cache):
                        comp = compile_expr_to_vm(
                            ft_expr,
                            doc,
                            scope_node=cnode,
                            mode="vec",
                            array_keys=frozenset({"FT_K"}),
                            scalar_res_keys=sc_keys,
                            state_str_keys=st_keys,
                            allow_callbacks=False,
                        )
                        if vm_cache is not None:
                            vm_cache[ckey] = comp
                    vm_slot[0] = (vm_mod, comp)
                else:
                    vm_slot[0] = (None, None)
            vm_mod, comp = vm_slot[0]
            if vm_mod is not None and comp is not None:
                from crystra.inp._vm_bridge import pack_vm_inputs_for_vec

                packed = pack_vm_inputs_for_vec(
                    comp,
                    state=eff_st,
                    arr_map={"FT_K": k_in},
                    scalar_res_f=scalar_res,
                    callbacks=None,
                )
                if packed is not None:
                    base_prms, res_scalars, res_arrays, cb_objs = packed
                    out = np.empty(k_in.size, dtype=np.float64)
                    if vm_mod.eval_batch(comp.program, base_prms, res_scalars, res_arrays, int(k_in.size), out, cb_objs):
                        return out
            res = eval_expr_vectorized(
                ft_expr,
                doc,
                scope_node=cnode,
                state=eff_st,
                array_vars={"FT_K": k_in},
                scalar_reserved=scalar_res,
                eval_cache=eval_cache,
            )
            if res is not None:
                return res
        return orig_fn(k_arr)

    return _fast_re_fn


def _expr_refs_lam(node: Any) -> bool:
    if node is None:
        return False
    if isinstance(node, VarNode) and node.name == "Lam":
        return True
    for fld in ("left", "right", "operand", "inner", "expr", "cond", "true_expr", "false_expr"):
        child = getattr(node, fld, None)
        if child is not None and _expr_refs_lam(child):
            return True
    for fld in ("args", "stmts", "items"):
        children = getattr(node, fld, None)
        if children:
            for child in children:
                if _expr_refs_lam(child):
                    return True
    return False


def _make_fast_mod_fn(
    orig_fn: Callable[[Any, Any], Any],
    mod_expr: ExprNode,
    doc: InpDocument,
    owner_node: AstNode,
    state: Mapping[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None,
    eval_cache: dict[int, float] | None,
) -> Callable[[Any, Any], Any]:
    xo_deg = 2.0 * math.degrees(float(th_rad))
    scalar_res: dict[str, float] = {
        "Th": float(th_rad),
        "Xo": xo_deg,
        "2Th": xo_deg,
        "Rs": float(rs),
        "Rp": float(rp),
        "Lam": float(lam_a),
    }
    if d_spacing is not None:
        scalar_res["D_spacing"] = float(d_spacing)
    elif abs(math.sin(float(th_rad))) > 1e-12 and lam_a > 0.0:
        scalar_res["D_spacing"] = float(lam_a) / (2.0 * math.sin(float(th_rad)))
    if peak_calc_step is not None:
        scalar_res["Peak_Calculation_Step"] = float(peak_calc_step)
    eff_st = dict(state) if state is not None else {}

    def _fast_mod(xv: Any, yv: Any) -> Any:
        if isinstance(xv, np.ndarray) or isinstance(yv, np.ndarray):
            x_in = np.asarray(xv, dtype=np.float64)
            y_in = np.asarray(yv, dtype=np.float64)
            if x_in.ndim == 1 and x_in.shape == y_in.shape:
                res = eval_expr_vectorized(
                    mod_expr,
                    doc,
                    scope_node=owner_node,
                    state=eff_st,
                    array_vars={"current_peak_x": x_in, "current_peak": y_in},
                    scalar_reserved=scalar_res,
                    eval_cache=eval_cache,
                )
                if res is not None:
                    return res
        return orig_fn(xv, yv)

    return _fast_mod


def _is_lam_scoped(node: AstNode | None) -> bool:
    cur = node
    while cur is not None:
        if isinstance(cur, LamNode):
            return True
        if getattr(cur, "node_type", None) in ("str", "hkl_Is", "d_Is", "xo_Is", "xdd", "xdd_scr", "fit_obj"):
            return False
        cur = getattr(cur, "parent", None)
    return False


_ZERO_I32_4 = (0, 0, 0, 0)
_ZERO_F64_8 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _encode_static_conv_op(
    op: ConvOp,
    rs_mm: float,
    rp_mm: float,
) -> tuple[int, tuple[float, float, float, float, float, float, float, float], tuple[int, int, int, int]] | None:
    """Encode a simple static ``ConvOp`` into CSR ``(kind, f64_8, i32_4)`` or ``None``."""
    t_op = type(op)
    if t_op is StackOp:
        sk = str(op.kind)
        if sk == "push":
            return (11, _ZERO_F64_8, _ZERO_I32_4)
        if sk == "bring_2nd_to_top":
            return (12, _ZERO_F64_8, _ZERO_I32_4)
        if sk == "add_pop_1st_2nd":
            return (13, _ZERO_F64_8, _ZERO_I32_4)
        if sk == "scale_top":
            return (14, (float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _ZERO_I32_4)
        if sk == "set_top_area":
            return (15, (float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _ZERO_I32_4)
        return None
    if t_op is ExpConvConstOp:
        has_lim = 1 if op.limit is not None else 0
        lim_v = float(op.limit) if has_lim else 0.0
        return (5, (float(op.const), lim_v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (has_lim, 0, 0, 0))
    if t_op is HatConvOp:
        return (2, (float(op.width), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (int(op.num_hats), 0, 0, 0))
    if t_op is AxialConvOp:
        eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
        eff_rp = float(op.rp) if op.rp is not None else (float(rp_mm) if rp_mm is not None else eff_rs)
        has_p = 1 if op.primary_soller_angle is not None else 0
        has_s = 1 if op.secondary_soller_angle is not None else 0
        psol = float(op.primary_soller_angle) if has_p else -1.0
        ssol = float(op.secondary_soller_angle) if has_s else -1.0
        return (
            0,
            (float(op.filament_length), float(op.sample_length), float(op.receiving_slit_length), psol, ssol, eff_rs, eff_rp, 0.0),
            (int(op.axial_n_beta), has_p, has_s, 0),
        )
    if t_op is CirclesConvOp:
        return (1, (float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _ZERO_I32_4)
    if t_op is OneOnXConvOp:
        return (4, (float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _ZERO_I32_4)
    if t_op is CapillaryConvOp:
        eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
        bcode = 0 if op.beam_mode == "parallel" else (1 if op.beam_mode == "divergent" else 2)
        return (
            6,
            (float(op.diameter_mm), float(op.u_cm_inv), eff_rs, 0.0, 0.0, 0.0, 0.0, 0.0),
            (bcode, 1 if op.apply_attenuation else 0, 1 if op.discrete_step_scaling else 0, 0),
        )
    if t_op is LpsdConvOp:
        eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
        return (
            7,
            (float(op.th2_range_deg), float(op.eq_div_deg), float(op.eq_sample_len_mm), eff_rs, 0.0, 0.0, 0.0, 0.0),
            (1 if op.beam_spill_correct_intensity else 0, 0, 0, 0),
        )
    if t_op is GaussConvOp:
        return (8, (float(op.fwhm), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1 if op.force_positive_fwhm else 0, 0, 0, 0))
    if t_op is LorConvOp:
        has_ym = 1 if op.ymin_on_ymax is not None else 0
        ym = float(op.ymin_on_ymax) if has_ym else -1.0
        return (9, (float(op.fwhm), ym, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (has_ym, 1 if op.force_positive_fwhm else 0, 0, 0))
    return None


class _PrepackedOpsRow:
    """Lazy ``Sequence[ConvOp]`` proxy referencing a row in ``_PrepackedOpsList``."""

    __slots__ = ("_prepacked_parent", "_row_idx", "_cached_tuple")
    _no_modify_peak = True

    def __init__(self, parent: _PrepackedOpsList, row_idx: int) -> None:
        self._prepacked_parent = parent
        self._row_idx = int(row_idx)
        self._cached_tuple: tuple[ConvOp, ...] | None = None

    def _materialize(self) -> tuple[ConvOp, ...]:
        t = self._cached_tuple
        if t is None:
            t = self._prepacked_parent._materialize_row(self._row_idx)
            self._cached_tuple = t
        return t

    def __len__(self) -> int:
        return self._prepacked_parent._k_ops

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, idx: int | slice):
        return self._materialize()[idx]


_EMPTY_SHAT_CSR = np.empty((0, 3), dtype=np.float64)
_OP_OFFSETS_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_cached_op_offsets(n_items: int, k_ops: int) -> np.ndarray:
    k = (n_items, k_ops)
    arr = _OP_OFFSETS_CACHE.get(k)
    if arr is None:
        arr = np.arange(0, (n_items + 1) * k_ops, k_ops, dtype=np.int32)
        if len(_OP_OFFSETS_CACHE) < 256:
            _OP_OFFSETS_CACHE[k] = arr
    return arr


class _PrepackedOpsList:
    """Lazy ``Sequence[tuple[ConvOp, ...]]`` carrying prepacked NumPy CSR arrays."""

    __slots__ = (
        "_n_items",
        "_k_ops",
        "_pre_ops",
        "_col_specs",
        "_rs_mm",
        "_rp_mm",
        "_op_kinds_2d",
        "_op_f64_3d",
        "_op_i32_3d",
        "_prepacked_csr",
        "_ft_ud_encs",
        "_no_modify_peak",
        "_row_cache",
    )

    def __init__(
        self,
        *,
        n_items: int,
        k_ops: int,
        pre_ops: tuple[ConvOp, ...],
        col_specs: list[tuple[Any, ...]],
        rs_mm: float,
        rp_mm: float,
        op_kinds_2d: np.ndarray,
        op_f64_3d: np.ndarray,
        op_i32_3d: np.ndarray,
        ft_ud_encs: list[tuple[int, tuple[Any, ...]]] = (),
        no_modify_peak: bool | None = None,
    ) -> None:
        self._n_items = int(n_items)
        self._k_ops = int(k_ops)
        self._pre_ops = pre_ops
        self._col_specs = col_specs
        self._rs_mm = float(rs_mm)
        self._rp_mm = float(rp_mm)
        self._op_kinds_2d = op_kinds_2d if (op_kinds_2d.dtype == np.int32 and op_kinds_2d.flags.c_contiguous) else np.ascontiguousarray(op_kinds_2d, dtype=np.int32)
        self._op_f64_3d = op_f64_3d if (op_f64_3d.dtype == np.float64 and op_f64_3d.flags.c_contiguous) else np.ascontiguousarray(op_f64_3d, dtype=np.float64)
        self._op_i32_3d = op_i32_3d if (op_i32_3d.dtype == np.int32 and op_i32_3d.flags.c_contiguous) else np.ascontiguousarray(op_i32_3d, dtype=np.int32)
        self._ft_ud_encs: tuple[tuple[int, tuple[Any, ...]], ...] = tuple(ft_ud_encs)
        if not self._ft_ud_encs:
            op_offsets = _get_cached_op_offsets(self._n_items, self._k_ops)
            self._prepacked_csr: tuple[Any, ...] | None = (
                op_offsets,
                self._op_kinds_2d.reshape(-1),
                self._op_f64_3d.reshape(-1, 8),
                self._op_i32_3d.reshape(-1, 4),
                _EMPTY_SHAT_CSR,
                None,
                None,
                None,
            )
        else:
            self._prepacked_csr = None
        if no_modify_peak is None:
            self._no_modify_peak = (
                not any(isinstance(op, ModifyPeakOp) for op in pre_ops)
                and not any(sp[0] == "static" and isinstance(sp[1], ModifyPeakOp) for sp in col_specs)
            )
        else:
            self._no_modify_peak = bool(no_modify_peak)
        self._row_cache: dict[int, tuple[ConvOp, ...]] = {}

    def __len__(self) -> int:
        return self._n_items

    def _materialize_row(self, i: int) -> tuple[ConvOp, ...]:
        hit = self._row_cache.get(i)
        if hit is not None:
            return hit
        seq: list[ConvOp] = list(self._pre_ops)
        for sp in self._col_specs:
            sk = sp[0]
            if sk == "static":
                seq.append(sp[1])
            elif sk == "circles":
                seq.append(CirclesConvOp(value=float(sp[1][i]), aberration_range_change_allowed=float(sp[2][i]) if sp[2] is not None else None))
            elif sk == "one_on_x":
                seq.append(OneOnXConvOp(value=float(sp[1][i]), aberration_range_change_allowed=float(sp[2][i]) if sp[2] is not None else None))
            elif sk == "hat":
                seq.append(HatConvOp(width=float(sp[1][i]), num_hats=int(sp[2][i]) if sp[2] is not None else 1, aberration_range_change_allowed=float(sp[3][i]) if sp[3] is not None else None))
            elif sk == "lor":
                seq.append(LorConvOp(fwhm=float(sp[1][i]), force_positive_fwhm=bool(sp[2])))
            elif sk == "gauss":
                seq.append(GaussConvOp(fwhm=float(sp[1][i]), force_positive_fwhm=bool(sp[2])))
            elif sk == "exp_conv":
                seq.append(
                    ExpConvConstOp(
                        const=float(sp[1][i]),
                        limit=float(sp[2][i]) if sp[2] is not None else None,
                        aberration_range_change_allowed=float(sp[3][i]) if sp[3] is not None else None,
                    )
                )
            elif sk == "scale_top":
                seq.append(StackOp("scale_top", value=float(sp[1][i])))
            elif sk == "set_top_area":
                seq.append(StackOp("set_top_area", value=float(sp[1][i])))
            elif sk == "ft":
                _, _vm, _prog, _bp, _rs_mat, _rngs, _mins, _hfk, _cb = sp
                _rs_i = _rs_mat[i]

                def _vm_ft_fn_m(
                    k_arr: Any,
                    _vm_m: Any = _vm,
                    _prog_m: Any = _prog,
                    _bp_m: Any = _bp,
                    _rs_m: np.ndarray = _rs_i,
                    _hfk_m: bool = _hfk,
                    _cb_m: Any = _cb,
                ) -> np.ndarray:
                    k_in = np.ascontiguousarray(k_arr, dtype=np.float64)
                    out = np.empty(k_in.size, dtype=np.float64)
                    if not _vm_m.eval_batch(_prog_m, _bp_m, _rs_m, [k_in] if _hfk_m else [], int(k_in.size), out, _cb_m):
                        raise RuntimeError("VM FT eval failed")
                    return out

                _vm_ft_fn_m._ft_vm_meta = (_vm, _prog, _bp, _rs_i, _hfk, _cb)  # type: ignore[attr-defined]
                seq.append(
                    FtConvOp(
                        re_fn=_vm_ft_fn_m,
                        x_axis_range=float(_rngs[i]),
                        im_fn=None,
                        ft_min=float(_mins[i]),
                    )
                )
            elif sk == "ud":
                _, _vm_u, _prog_u, _bp_u, _rs_mat_u, _mins_u, _maxs_u, _hx_u, _cb_u = sp
                _rs_i_u = _rs_mat_u[i]

                def _vm_ud_fn_m(
                    x_arr: Any,
                    _vm_m: Any = _vm_u,
                    _prog_m: Any = _prog_u,
                    _bp_m: Any = _bp_u,
                    _rs_m: np.ndarray = _rs_i_u,
                    _hx_m: bool = _hx_u,
                    _cb_m: Any = _cb_u,
                ) -> np.ndarray:
                    x_in = np.ascontiguousarray(x_arr, dtype=np.float64)
                    out = np.empty(x_in.size, dtype=np.float64)
                    if not _vm_m.eval_batch(_prog_m, _bp_m, _rs_m, [x_in] if _hx_m else [], int(x_in.size), out, _cb_m):
                        raise RuntimeError("VM UD eval failed")
                    return out

                _vm_ud_fn_m._ud_vm_meta = (_vm_u, _prog_u, _bp_u, _rs_i_u, _hx_u, _cb_u)  # type: ignore[attr-defined]
                seq.append(
                    UserDefinedConvOp(
                        fn=_vm_ud_fn_m,
                        x_min=-abs(float(_mins_u[i])),
                        x_max=max(0.0, float(_maxs_u[i])),
                    )
                )
        t = tuple(seq)
        self._row_cache[i] = t
        return t

    def row_ref(self, i: int) -> _PrepackedOpsRow:
        return _PrepackedOpsRow(self, i)

    def slice_csr(self, row_idxs: np.ndarray) -> tuple[Any, ...]:
        m = int(row_idxs.size)
        k = self._k_ops
        op_offsets = np.arange(0, (m + 1) * k, k, dtype=np.int32)
        return (
            op_offsets,
            np.ascontiguousarray(self._op_kinds_2d[row_idxs], dtype=np.int32).reshape(-1),
            np.ascontiguousarray(self._op_f64_3d[row_idxs], dtype=np.float64).reshape(-1, 8),
            np.ascontiguousarray(self._op_i32_3d[row_idxs], dtype=np.int32).reshape(-1, 4),
            np.empty((0, 3), dtype=np.float64),
            None,
            None,
            None,
        )

    def __getitem__(self, idx: int | slice):
        if isinstance(idx, slice):
            return [self._materialize_row(i) for i in range(*idx.indices(self._n_items))]
        ii = idx if idx >= 0 else self._n_items + idx
        if ii < 0 or ii >= self._n_items:
            raise IndexError(idx)
        return self._materialize_row(ii)

    def __iter__(self):
        for i in range(self._n_items):
            yield self._materialize_row(i)


_VOLATILE_OB_NAMES: frozenset[str] = frozenset({
    "Iter", "Cycle", "Cycle_Iter", "T", "r_wp", "r_p", "r_exp", "gof",
    "Get", "Rand", "Val", "Change",
})


def _get_ob_dep_closure(inner: Any) -> tuple[int, int, bool, tuple[tuple[ParamDef, bool], ...], tuple[str, ...], frozenset[str]]:
    """Compute/fetch cached dependency closure across all template slots for BoundConvPipeline."""
    _tpl_obj = inner.template
    _doc = inner.doc
    _doc_ver = getattr(_doc.params, "_version", 0)
    _cl_info = getattr(_tpl_obj, "_ob_dep_closure", None)
    if _cl_info is not None and _cl_info[0] == id(_doc) and _cl_info[1] == _doc_ver:
        return _cl_info

    _dep_pds_list: list[ParamDef] = []
    _dep_pds_seen: set[int] = set()
    _dep_nms_set: set[str] = set()
    _cl_ok = True
    _globals_by_name = _doc.params.globals_by_name

    def _expr_is_pure(ex: Any, sc: AstNode | None) -> bool:
        vol, impure = _doc.collect_expr_volatile_deps(ex, sc)
        if impure or (vol & _VOLATILE_OB_NAMES):
            return False
        st_c = [ex]
        while st_c:
            nd = st_c.pop()
            if nd is None:
                continue
            tn = type(nd).__name__
            if tn == "CallNode":
                fn_low = str(getattr(nd, "func", "")).lower()
                if fn_low in _IMPURE_VEC_CALLS_LOWER:
                    return False
                st_c.extend(getattr(nd, "args", ()))
            elif tn == "UnaryOpNode":
                st_c.append(getattr(nd, "operand", None))
            elif tn == "BinaryOpNode":
                st_c.append(getattr(nd, "left", None))
                st_c.append(getattr(nd, "right", None))
            elif tn == "TernaryOpNode":
                st_c.append(getattr(nd, "cond", None))
                st_c.append(getattr(nd, "true_expr", None))
                st_c.append(getattr(nd, "false_expr", None))
            elif tn in ("ConstantNode", "ScopedExprNode"):
                st_c.append(getattr(nd, "inner", None))
        return True

    def _walk_ob_obj(obj: Any, cur_sc: AstNode | None = None) -> None:
        nonlocal _cl_ok
        if not _cl_ok or obj is None or isinstance(obj, (bool, int, float, str, StackOp)):
            return
        if isinstance(obj, ParamDef):
            if "val_on_continue" in obj.attrs:
                _cl_ok = False
                return
            if id(obj) not in _dep_pds_seen:
                _dep_pds_seen.add(id(obj))
                _dep_pds_list.append(obj)
            for _ak in ("min", "max"):
                _at = obj.attrs.get(_ak)
                if _at is not None:
                    _walk_ob_obj(_at, obj.owner_node or obj.scope_node or cur_sc)
        elif isinstance(obj, ParamAttr):
            _walk_ob_obj(obj.expr, cur_sc)
        elif hasattr(obj, "referenced_vars"):
            if not _expr_is_pure(obj, cur_sc):
                _cl_ok = False
                return
            _dep_nms_set.update(obj.referenced_vars(_doc.functions))
        elif isinstance(obj, AstNode):
            for _pv in obj.node_params.values():
                _walk_ob_obj(_pv, obj)
        elif isinstance(obj, (tuple, list)):
            for _it in obj:
                _walk_ob_obj(_it, cur_sc)
        else:
            _cl_ok = False

    for _sl in _tpl_obj.slots:
        if _sl.kind == "ft_conv":
            _cn, _ft_p, _rng_p, _min_p, _arca_p, *_rest_ft = _sl.payload
            _walk_ob_obj((_cn, _ft_p, _rng_p, _min_p, _arca_p), _cn if isinstance(_cn, AstNode) else None)
            if isinstance(_cn, AstNode):
                _walk_ob_obj(_cn.node_params.get("ft_im"), _cn)
        elif _sl.kind == "conv_node_dynamic":
            _cn_d = _sl.payload[0] if isinstance(_sl.payload, (tuple, list)) and _sl.payload else _sl.payload
            _walk_ob_obj(_sl.payload, _cn_d if isinstance(_cn_d, AstNode) else None)
        elif _sl.kind == "direct_modify":
            _own_n, _mp_def, _before = _sl.payload
            _walk_ob_obj(_mp_def, _own_n if isinstance(_own_n, AstNode) else None)
        else:
            _walk_ob_obj(_sl.payload, None)

    if _cl_ok:
        _q_pds = list(_dep_pds_list)
        for _rn0 in list(_dep_nms_set):
            _sub0 = _doc._lookup_param_in_scope(_rn0, None)
            if _sub0 is not None and id(_sub0) not in _dep_pds_seen:
                if "val_on_continue" in _sub0.attrs:
                    _cl_ok = False
                    break
                _dep_pds_seen.add(id(_sub0))
                _dep_pds_list.append(_sub0)
                _q_pds.append(_sub0)
        while _cl_ok and _q_pds:
            _dq = _q_pds.pop()
            if "val_on_continue" in _dq.attrs:
                _cl_ok = False
                break
            if _dq.name:
                _dep_nms_set.add(_dq.name)
            if _dq.expr is not None:
                _scq = _dq.owner_node or _dq.scope_node
                if not _expr_is_pure(_dq.expr, _scq):
                    _cl_ok = False
                    break
                for _rnq in _dq.expr.referenced_vars(_doc.functions):
                    _dep_nms_set.add(_rnq)
                    _subq = _doc._lookup_param_in_scope(_rnq, _scq)
                    if _subq is not None and id(_subq) not in _dep_pds_seen:
                        if "val_on_continue" in _subq.attrs:
                            _cl_ok = False
                            break
                        _dep_pds_seen.add(id(_subq))
                        _dep_pds_list.append(_subq)
                        _q_pds.append(_subq)

    if _cl_ok and not (_dep_nms_set & _VOLATILE_OB_NAMES):
        _dp_pairs = tuple(
            (_pd, (not _pd.is_local or _pd.name not in _globals_by_name))
            for _pd in _dep_pds_list
        )
        _cl_info = (id(_doc), _doc_ver, True, _dp_pairs, tuple(sorted(_dep_nms_set)), frozenset(_dep_nms_set))
    else:
        _cl_info = (id(_doc), _doc_ver, False, (), (), frozenset())
    try:
        object.__setattr__(_tpl_obj, "_ob_dep_closure", _cl_info)
    except Exception:
        pass
    return _cl_info


def _eval_ob_dep_vals(
    inner: Any,
    cl_info: tuple[int, int, bool, tuple[tuple[ParamDef, bool], ...], tuple[str, ...], frozenset[str]],
) -> tuple[tuple[float | None, ...], tuple[tuple[str, Any], ...]]:
    _st_b = inner.base_state
    _pdef_vals = tuple(
        float(_st_b[_pd.id]) if _pd.id in _st_b
        else (
            float(_st_b[_pd.name]) if (_allow_nm and _pd.name in _st_b)
            else (float(_pd.initial_value) if _pd.expr is None else None)
        )
        for _pd, _allow_nm in cl_info[3]
    )
    _st_vals = tuple((_nm, _st_b[_nm]) for _nm in cl_info[4] if _nm in _st_b)
    return _pdef_vals, _st_vals


class _FastBoundConvWrapper:
    """Proxy around ``BoundConvPipeline`` replacing scalar conv callbacks with ``eval_expr_vectorized``."""

    def __init__(self, inner: BoundConvPipeline) -> None:
        self._inner = inner
        self.template = inner.template
        self._ud_specs: list[tuple[AstNode, ExprNode]] = []
        self._ft_specs: list[tuple[AstNode, ExprNode]] = []
        self._mod_specs: list[tuple[AstNode, ExprNode]] = []
        for slot in inner.template.slots:
            if slot.kind == "ft_conv":
                cnode, ft_p, *_ = slot.payload
                if ft_p is not None and ft_p.expr is not None:
                    self._ft_specs.append((cnode, ft_p.expr))
            elif slot.kind == "conv_node_dynamic":
                cnode = slot.payload[0]
                if cnode.conv_kind == "user_defined_convolution":
                    ud_p = cnode.node_params.get("user_defined_convolution")
                    if ud_p is not None and ud_p.expr is not None:
                        self._ud_specs.append((cnode, ud_p.expr))
                elif cnode.conv_kind == "modify_peak":
                    eqn_p = cnode.node_params.get("modify_peak_eqn")
                    if eqn_p is not None and eqn_p.expr is not None:
                        self._mod_specs.append((cnode, eqn_p.expr))
            elif slot.kind == "direct_modify":
                owner_n, mp_def, _before = slot.payload
                if mp_def is not None and mp_def.expr is not None:
                    self._mod_specs.append((owner_n, mp_def.expr))

        self.has_targets = bool(self._ud_specs or self._ft_specs or self._mod_specs)
        self._ft_vm_cache: VmCacheDict = VmCacheDict()
        register_vm_cache_dict(self._ft_vm_cache)
        self._static_patched: tuple[ConvOp, ...] | None = None
        if self.has_targets and inner.static_ops is not None:
            self._static_patched = self._patch_ops(
                inner.static_ops,
                math.radians(20.0),
                inner.default_pk_step,
                None,
                None,
            )

    def rebind(
        self,
        *,
        state: Mapping[str, Any] | None = None,
        bound_pt: BoundPeakType | None = None,
        eval_cache: dict[int, float] | None = None,
    ) -> _FastBoundConvWrapper:
        inner = self._inner
        return _FastBoundConvWrapper(
            inner.template.bind_theta(
                inner.doc,
                state=state,
                lam_a=inner.lam_a,
                rs=inner.rs,
                rp=inner.rp,
                peak_calc_step=inner.default_pk_step,
                eval_cache=eval_cache,
                bound_pt=bound_pt if bound_pt is not None else inner.bound_pt,
            )
        )

    def _patch_ops(
        self,
        ops: Sequence[ConvOp],
        th_rad: float,
        pk_step: float | None,
        d_spacing: float | None,
        state: Mapping[str, Any] | None,
    ) -> tuple[ConvOp, ...]:
        if not self.has_targets or not ops:
            return tuple(ops)
        inner = self._inner
        eff_st = state if state is not None else inner.base_state
        ec = inner.eval_cache if state is None else None
        ud_i = 0
        ft_i = 0
        mod_i = 0
        out: list[ConvOp] = []
        for op in ops:
            if isinstance(op, UserDefinedConvOp) and ud_i < len(self._ud_specs):
                cnode, uexpr = self._ud_specs[ud_i]
                ud_i += 1
                out.append(
                    replace(
                        op,
                        fn=_make_fast_ud_fn(
                            op.fn, uexpr, inner.doc, cnode, eff_st, th_rad, inner.rs, inner.rp, inner.lam_a, pk_step, d_spacing, ec
                        ),
                    )
                )
            elif isinstance(op, FtConvOp) and ft_i < len(self._ft_specs):
                cnode, fexpr = self._ft_specs[ft_i]
                ft_i += 1
                out.append(
                    replace(
                        op,
                        re_fn=_make_fast_ft_fn(
                            op.re_fn, fexpr, inner.doc, cnode, eff_st, th_rad, inner.rs, inner.rp, inner.lam_a, pk_step, d_spacing, ec,
                            vm_cache=self._ft_vm_cache,
                        ),
                    )
                )
            elif isinstance(op, ModifyPeakOp) and mod_i < len(self._mod_specs):
                owner_n, mexpr = self._mod_specs[mod_i]
                mod_i += 1
                is_lam_mod = _is_lam_scoped(owner_n) or _expr_refs_lam(mexpr)
                out.append(
                    replace(
                        op,
                        x_in_wavelength=is_lam_mod,
                        eqn_fn=_make_fast_mod_fn(
                            op.eqn_fn, mexpr, inner.doc, owner_n, eff_st, th_rad, inner.rs, inner.rp, inner.lam_a, pk_step, d_spacing, ec
                        ),
                    )
                )
            else:
                out.append(op)
        return tuple(out)

    def ops_batch(
        self,
        th_rad_arr: np.ndarray,
        peak_calc_step: float | np.ndarray | None = None,
        d_spacing_arr: np.ndarray | None = None,
        state: Mapping[str, Any] | None = None,
        extra_array_vars: Mapping[str, np.ndarray] | None = None,
    ) -> list[tuple[ConvOp, ...]] | None:
        """Vectorized batch evaluation of `ConvOp` tuples across ``th_rad_arr``."""
        if state is not None:
            return None
        inner = self._inner
        if (
            inner.template.has_rpn
            and inner.bound_pt is not None
            and inner.bound_pt.template.kind in ("spv", "spvii", "pvii")
            and (inner.bound_pt.template.is_angle_dependent or inner.bound_pt.template.is_hkl_dependent)
        ):
            return None
        th_arr = np.asarray(th_rad_arr, dtype=np.float64)
        n = int(th_arr.size)
        if n == 0:
            return []
        if self._static_patched is not None:
            return [self._static_patched] * n
        if inner.static_ops is not None:
            return [inner.static_ops] * n

        d_arr: np.ndarray | None = (
            np.asarray(d_spacing_arr, dtype=np.float64) if d_spacing_arr is not None else None
        )
        pk_step_arr: np.ndarray | None = None
        eff_pk_step_val: float | None = None
        if isinstance(peak_calc_step, np.ndarray):
            pk_step_arr = np.asarray(peak_calc_step, dtype=np.float64)
        else:
            eff_pk_step = peak_calc_step if peak_calc_step is not None else inner.default_pk_step
            if eff_pk_step is not None:
                eff_pk_step_val = float(eff_pk_step)

        _ob_key: tuple[Any, ...] | None = None
        _doc_ob_key: tuple[Any, ...] | None = None
        if n <= 4096:
            _pk_key = (
                (1, pk_step_arr.tobytes())
                if pk_step_arr is not None
                else (0, eff_pk_step_val)
            )
            _d_key = None if d_arr is None else d_arr.tobytes()
            _doc_ver = getattr(inner.doc.params, "_version", 0)
            _cl_info = _get_ob_dep_closure(inner)
            _pdef_vals_ob: tuple[float | None, ...] = ()
            _st_vals_ob: tuple[tuple[str, Any], ...] = ()
            if _cl_info[2]:
                _pdef_vals_ob, _st_vals_ob = _eval_ob_dep_vals(inner, _cl_info)
            if not self.has_targets and _cl_info[2]:
                _dp_nms_fs = _cl_info[5]
                _extra_doc_key = (
                    tuple(
                        (ek, np.asarray(ev, dtype=np.float64).tobytes())
                        for ek, ev in sorted(extra_array_vars.items())
                        if ek in _dp_nms_fs
                    )
                    if extra_array_vars
                    else ()
                )
                _doc_ob_key = (
                    id(inner.template),
                    float(inner.rs),
                    float(inner.rp),
                    float(inner.lam_a),
                    inner.pre_rpn_lg_ops,
                    _pdef_vals_ob,
                    _st_vals_ob,
                    n,
                    th_arr.tobytes(),
                    _d_key,
                    _pk_key,
                    _extra_doc_key,
                    _doc_ver,
                )
                _doc_ob_cache = getattr(inner.doc, "_ops_batch_doc_cache", None)
                if _doc_ob_cache is not None:
                    _doc_hit = _doc_ob_cache.get(_doc_ob_key)
                    if _doc_hit is not None:
                        return _doc_hit
            _extra_key = (
                tuple(
                    (ek, np.asarray(ev, dtype=np.float64).tobytes())
                    for ek, ev in sorted(extra_array_vars.items())
                    if (self.has_targets or not _cl_info[2] or ek in _cl_info[5])
                )
                if extra_array_vars
                else ()
            )
            if _cl_info[2]:
                _ob_key = (
                    n,
                    th_arr.tobytes(),
                    _d_key,
                    _pk_key,
                    _extra_key,
                    _doc_ver,
                    float(inner.rs),
                    float(inner.rp),
                    float(inner.lam_a),
                    _pdef_vals_ob,
                    _st_vals_ob,
                )
                _ob_cache = getattr(self, "_full_ops_batch_cache", None)
                if _ob_cache is not None:
                    _ob_hit = _ob_cache.get(_ob_key)
                    if _ob_hit is not None:
                        return _ob_hit

        xo_arr = 2.0 * np.degrees(th_arr)
        if d_arr is None:
            s_th = np.sin(th_arr)
            d_arr = (
                np.where(np.abs(s_th) > 1e-12, inner.lam_a / (2.0 * np.where(np.abs(s_th) > 1e-12, s_th, 1.0)), 1.5)
                if inner.lam_a > 0.0
                else np.full(n, 1.5, dtype=np.float64)
            )
        arr_vars = {"Th": th_arr, "Xo": xo_arr, "2Th": xo_arr, "D_spacing": d_arr}
        if extra_array_vars:
            for ek, ev in extra_array_vars.items():
                arr_vars[ek] = np.asarray(ev, dtype=np.float64)
        sc_res: dict[str, float] = {
            "Rs": float(inner.rs),
            "Rp": float(inner.rp),
            "Lam": float(inner.lam_a),
        }
        if pk_step_arr is not None:
            arr_vars["Peak_Calculation_Step"] = pk_step_arr
        elif eff_pk_step_val is not None:
            sc_res["Peak_Calculation_Step"] = eff_pk_step_val

        def _cache_ops_batch_res(_res: Any) -> Any:
            if _ob_key is not None:
                _ob_cache2 = getattr(self, "_full_ops_batch_cache", None)
                if _ob_cache2 is None:
                    _ob_cache2 = {}
                    object.__setattr__(self, "_full_ops_batch_cache", _ob_cache2)
                elif len(_ob_cache2) >= 32:
                    _ob_cache2.clear()
                _ob_cache2[_ob_key] = _res
            if _doc_ob_key is not None:
                _doc_ob_cache2 = getattr(inner.doc, "_ops_batch_doc_cache", None)
                if _doc_ob_cache2 is None:
                    _doc_ob_cache2 = {}
                    try:
                        setattr(inner.doc, "_ops_batch_doc_cache", _doc_ob_cache2)
                    except Exception:
                        return _res
                elif len(_doc_ob_cache2) >= (64 if n * len(slots) > 4096 else 1024):
                    _doc_ob_cache2.clear()
                _doc_ob_cache2[_doc_ob_key] = _res
            return _res

        can_cache_vec_pdef = (not extra_array_vars) or all(
            k in ("H", "K", "L", "M") for k in extra_array_vars
        )

        def _eval_vec_pdef(p: ParamDef, fallback_sc: AstNode | None) -> np.ndarray | None:
            if p.name in arr_vars:
                return arr_vars[p.name]
            if p.id in inner.base_state:
                return np.full(n, float(inner.base_state[p.id]), dtype=np.float64)
            if (
                p.name in inner.base_state
                and (not p.is_local or p.name not in inner.doc.params.globals_by_name)
            ):
                return np.full(n, float(inner.base_state[p.name]), dtype=np.float64)
            if p.expr is None:
                return np.full(n, float(p.initial_value), dtype=np.float64)
            sc = p.owner_node or p.scope_node or fallback_sc
            if can_cache_vec_pdef:
                return _eval_vec_pdef_cached_ops(
                    p, sc, inner, n, th_arr, d_arr, eff_pk_step_val, pk_step_arr, arr_vars, sc_res
                )
            res = eval_expr_vectorized(
                p.expr,
                inner.doc,
                scope_node=sc,
                state=inner.base_state,
                array_vars=arr_vars,
                scalar_reserved=sc_res,
                eval_cache=inner.eval_cache,
            )
            if res is None:
                return None
            return np.asarray(res, dtype=np.float64)

        force_pos = inner.template.force_positive_fwhm
        slots = inner.template.slots
        per_slot_vals: list[list[ConvOp | None]] | None = None
        col_specs: list[tuple[Any, ...]] = []
        col_encs: list[tuple[Any, ...]] = []
        _can_prepack = True
        pre = inner.pre_rpn_lg_ops
        for _po in pre:
            _pe = _encode_static_conv_op(_po, inner.rs, inner.rp)
            if _pe is None:
                _can_prepack = False
                break
            col_encs.append(("static", _pe[0], _pe[1], _pe[2]))

        def _flush_to_per_slot() -> list[list[ConvOp | None]]:
            nonlocal per_slot_vals, _can_prepack
            if per_slot_vals is not None:
                return per_slot_vals
            _can_prepack = False
            out_s: list[list[ConvOp | None]] = []
            for sp in col_specs:
                sk = sp[0]
                if sk == "static":
                    out_s.append([sp[1]] * n)
                elif sk == "circles":
                    vals_c, arca_c = sp[1], sp[2]
                    if arca_c is not None:
                        out_s.append([CirclesConvOp(value=float(vals_c[i]), aberration_range_change_allowed=float(arca_c[i])) for i in range(n)])
                    else:
                        out_s.append([CirclesConvOp(value=float(vals_c[i]), aberration_range_change_allowed=None) for i in range(n)])
                elif sk == "one_on_x":
                    vals_c, arca_c = sp[1], sp[2]
                    if arca_c is not None:
                        out_s.append([OneOnXConvOp(value=float(vals_c[i]), aberration_range_change_allowed=float(arca_c[i])) for i in range(n)])
                    else:
                        out_s.append([OneOnXConvOp(value=float(vals_c[i]), aberration_range_change_allowed=None) for i in range(n)])
                elif sk == "hat":
                    vals_c, nh_c, arca_c = sp[1], sp[2], sp[3]
                    nh_l = [int(nh_c[i]) for i in range(n)] if nh_c is not None else [1] * n
                    if arca_c is not None:
                        out_s.append([HatConvOp(width=float(vals_c[i]), num_hats=nh_l[i], aberration_range_change_allowed=float(arca_c[i])) for i in range(n)])
                    else:
                        out_s.append([HatConvOp(width=float(vals_c[i]), num_hats=nh_l[i], aberration_range_change_allowed=None) for i in range(n)])
                elif sk == "lor":
                    vals_c, fp_c = sp[1], sp[2]
                    out_s.append([LorConvOp(fwhm=float(vals_c[i]), force_positive_fwhm=bool(fp_c)) for i in range(n)])
                elif sk == "gauss":
                    vals_c, fp_c = sp[1], sp[2]
                    out_s.append([GaussConvOp(fwhm=float(vals_c[i]), force_positive_fwhm=bool(fp_c)) for i in range(n)])
                elif sk == "exp_conv":
                    vals_c, lim_c, arca_c = sp[1], sp[2], sp[3]
                    out_s.append([
                        ExpConvConstOp(
                            const=float(vals_c[i]),
                            limit=float(lim_c[i]) if lim_c is not None else None,
                            aberration_range_change_allowed=float(arca_c[i]) if arca_c is not None else None,
                        )
                        for i in range(n)
                    ])
                elif sk == "scale_top":
                    vals_c = sp[1]
                    out_s.append([StackOp("scale_top", value=float(vals_c[i])) for i in range(n)])
                elif sk == "set_top_area":
                    vals_c = sp[1]
                    out_s.append([StackOp("set_top_area", value=float(vals_c[i])) for i in range(n)])
            per_slot_vals = out_s
            return per_slot_vals

        ft_i = 0

        for si, slot in enumerate(slots):
            kind = slot.kind
            pl = slot.payload
            if not slot.is_th_dependent and not slot.is_hkl_dependent and kind not in ("ft_conv", "conv_node_dynamic", "direct_modify"):
                sv = inner.slot_values[si]
                if _can_prepack:
                    if sv is not None:
                        _se = _encode_static_conv_op(sv, inner.rs, inner.rp)
                        if _se is None:
                            _flush_to_per_slot().append([sv] * n)
                        else:
                            col_specs.append(("static", sv))
                            col_encs.append(("static", _se[0], _se[1], _se[2]))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([sv] * n)
                continue
            if kind == "circles":
                p, arca_p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                arcas = _eval_vec_pdef(arca_p, arca_p.owner_node) if arca_p is not None else None
                if arca_p is not None and arcas is None:
                    return None
                if _can_prepack:
                    col_specs.append(("circles", vals, arcas))
                    col_encs.append(("vec1", 1, vals))
                else:
                    assert per_slot_vals is not None
                    if arcas is not None:
                        per_slot_vals.append([CirclesConvOp(value=float(vals[i]), aberration_range_change_allowed=float(arcas[i])) for i in range(n)])
                    else:
                        per_slot_vals.append([CirclesConvOp(value=float(vals[i]), aberration_range_change_allowed=None) for i in range(n)])
            elif kind == "one_on_x":
                p, arca_p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                arcas = _eval_vec_pdef(arca_p, arca_p.owner_node) if arca_p is not None else None
                if arca_p is not None and arcas is None:
                    return None
                if _can_prepack:
                    col_specs.append(("one_on_x", vals, arcas))
                    col_encs.append(("vec1", 4, vals))
                else:
                    assert per_slot_vals is not None
                    if arcas is not None:
                        per_slot_vals.append([OneOnXConvOp(value=float(vals[i]), aberration_range_change_allowed=float(arcas[i])) for i in range(n)])
                    else:
                        per_slot_vals.append([OneOnXConvOp(value=float(vals[i]), aberration_range_change_allowed=None) for i in range(n)])
            elif kind == "hat":
                p, num_hats_p, arca_p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                if num_hats_p is not None:
                    nhs = _eval_vec_pdef(num_hats_p, num_hats_p.owner_node)
                    if nhs is None:
                        return None
                    nh_arr = np.rint(nhs).astype(np.int32)
                else:
                    nh_arr = None
                arcas = _eval_vec_pdef(arca_p, arca_p.owner_node) if arca_p is not None else None
                if arca_p is not None and arcas is None:
                    return None
                if _can_prepack:
                    col_specs.append(("hat", vals, nh_arr, arcas))
                    col_encs.append(("hat", vals, nh_arr))
                else:
                    assert per_slot_vals is not None
                    nh_list = [int(nh_arr[i]) for i in range(n)] if nh_arr is not None else [1] * n
                    if arcas is not None:
                        per_slot_vals.append([HatConvOp(width=float(vals[i]), num_hats=nh_list[i], aberration_range_change_allowed=float(arcas[i])) for i in range(n)])
                    else:
                        per_slot_vals.append([HatConvOp(width=float(vals[i]), num_hats=nh_list[i], aberration_range_change_allowed=None) for i in range(n)])
            elif kind == "lor":
                p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                if _can_prepack:
                    col_specs.append(("lor", vals, force_pos))
                    col_encs.append(("lor", vals, 1 if force_pos else 0))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([LorConvOp(fwhm=float(vals[i]), force_positive_fwhm=force_pos) for i in range(n)])
            elif kind == "gauss":
                p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                if _can_prepack:
                    col_specs.append(("gauss", vals, force_pos))
                    col_encs.append(("gauss", vals, 1 if force_pos else 0))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([GaussConvOp(fwhm=float(vals[i]), force_positive_fwhm=force_pos) for i in range(n)])
            elif kind == "exp_conv":
                p, lim_p, arca_p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                lims = _eval_vec_pdef(lim_p, lim_p.owner_node) if lim_p is not None else None
                if lim_p is not None and lims is None:
                    return None
                arcas = _eval_vec_pdef(arca_p, arca_p.owner_node) if arca_p is not None else None
                if arca_p is not None and arcas is None:
                    return None
                if _can_prepack:
                    col_specs.append(("exp_conv", vals, lims, arcas))
                    col_encs.append(("exp_conv", vals, lims))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([
                        ExpConvConstOp(
                            const=float(vals[i]),
                            limit=float(lims[i]) if lims is not None else None,
                            aberration_range_change_allowed=float(arcas[i]) if arcas is not None else None,
                        )
                        for i in range(n)
                    ])
            elif kind == "ft_conv":
                cnode, ft_p, rng_p, min_p, _arca_p, ft_vars = pl
                if rng_p is None or ft_p is None or ft_p.expr is None or not hasattr(inner, "_ft_conv_compile_check") and False:
                    pass
                if rng_p is None or ft_p is None or ft_p.expr is None:
                    return None
                if isinstance(rng_p, ParamDef):
                    rngs = _eval_vec_pdef(rng_p, cnode)
                    if rngs is None:
                        return None
                else:
                    rngs = np.full(n, float(rng_p), dtype=np.float64)
                if isinstance(min_p, ParamDef):
                    mins = _eval_vec_pdef(min_p, cnode)
                    if mins is None:
                        return None
                else:
                    mins = np.zeros(n, dtype=np.float64)

                # Pre-compile ft_expr to native VM once for all n reflections
                from crystra.inp._vm_bridge import compile_expr_to_vm, get_native_vm, pack_vm_inputs_for_vec

                vm_mod = get_native_vm()
                if vm_mod is None:
                    return None
                st_keys = frozenset(
                    k for k, v in inner.base_state.items()
                    if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
                )
                extra_keys = tuple(extra_array_vars.keys()) if extra_array_vars else ()
                base_sc_names = {"Th", "Xo", "2Th", "Rs", "Rp", "Lam", "D_spacing", "Peak_Calculation_Step"}
                allowed_sc_names = base_sc_names | set(extra_keys)
                sc_keys = frozenset(allowed_sc_names)
                ckey = (id(ft_p.expr), id(cnode), st_keys, extra_keys)
                comp = self._ft_vm_cache.get(ckey)
                if comp is None and ckey not in self._ft_vm_cache:
                    comp = compile_expr_to_vm(
                        ft_p.expr,
                        inner.doc,
                        scope_node=cnode,
                        mode="vec",
                        array_keys=frozenset({"FT_K"}),
                        scalar_res_keys=sc_keys,
                        state_str_keys=st_keys,
                        allow_callbacks=False,
                    )
                    self._ft_vm_cache[ckey] = comp
                if comp is None:
                    return None
                dummy_k = np.zeros(1, dtype=np.float64)
                sc_dummy = dict(sc_res)
                sc_dummy["Th"] = float(th_arr[0])
                sc_dummy["Xo"] = float(xo_arr[0])
                sc_dummy["2Th"] = float(xo_arr[0])
                sc_dummy["D_spacing"] = float(d_arr[0])
                if pk_step_arr is not None:
                    sc_dummy["Peak_Calculation_Step"] = float(pk_step_arr[0])
                for _ek in extra_keys:
                    sc_dummy[_ek] = float(arr_vars[_ek][0])
                packed = pack_vm_inputs_for_vec(
                    comp,
                    state=inner.base_state,
                    arr_map={"FT_K": dummy_k},
                    scalar_res_f=sc_dummy,
                    callbacks=None,
                )
                if packed is None:
                    return None
                base_prms, base_res_scalars, _res_arrays, cb_objs = packed
                has_ft_k = any(nm == "FT_K" for _kind_s, nm in getattr(comp, "res_array_specs", ()))
                th_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs) if nm_s == "Th"), -1)
                xo_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs) if nm_s == "Xo"), -1)
                tth_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs) if nm_s == "2Th"), -1)
                d_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs) if nm_s == "D_spacing"), -1)
                pk_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs) if nm_s == "Peak_Calculation_Step"), -1)
                extra_slots = [
                    (idx_s, arr_vars[nm_s])
                    for idx_s, (_ks, nm_s) in enumerate(comp.res_scalar_specs)
                    if nm_s in extra_keys and nm_s not in base_sc_names
                ]
                if any(
                    nm_s not in allowed_sc_names
                    for _ks, nm_s in comp.res_scalar_specs
                ):
                    return None

                im_p = cnode.node_params.get("ft_im") if hasattr(cnode, "node_params") else None
                if im_p is not None and im_p.expr is not None:
                    return None

                rs_mat_ft = np.repeat(base_res_scalars[None, :], n, axis=0)
                if th_slot >= 0:
                    rs_mat_ft[:, th_slot] = th_arr
                if xo_slot >= 0:
                    rs_mat_ft[:, xo_slot] = xo_arr
                if tth_slot >= 0:
                    rs_mat_ft[:, tth_slot] = xo_arr
                if d_slot >= 0:
                    rs_mat_ft[:, d_slot] = d_arr
                if pk_slot >= 0 and pk_step_arr is not None:
                    rs_mat_ft[:, pk_slot] = pk_step_arr
                for _eslot, _earr in extra_slots:
                    rs_mat_ft[:, _eslot] = _earr

                if _can_prepack and not cb_objs:
                    _ft_ent = ("ft", vm_mod, comp.program, base_prms, rs_mat_ft, rngs, mins, has_ft_k, cb_objs)
                    col_specs.append(_ft_ent)
                    col_encs.append(_ft_ent)
                else:
                    _flush_to_per_slot()
                    ft_ops_slot: list[ConvOp | None] = []
                    for i in range(n):
                        rs_i = rs_mat_ft[i]

                        def _vm_ft_fn(
                            k_arr: Any,
                            _vm: Any = vm_mod,
                            _prog: Any = comp.program,
                            _bp: Any = base_prms,
                            _rs: np.ndarray = rs_i,
                            _hfk: bool = has_ft_k,
                            _cb: Any = cb_objs,
                        ) -> np.ndarray:
                            k_in = np.ascontiguousarray(k_arr, dtype=np.float64)
                            out = np.empty(k_in.size, dtype=np.float64)
                            if not _vm.eval_batch(_prog, _bp, _rs, [k_in] if _hfk else [], int(k_in.size), out, _cb):
                                raise RuntimeError("VM FT eval failed")
                            return out

                        _vm_ft_fn._ft_vm_meta = (vm_mod, comp.program, base_prms, rs_i, has_ft_k, cb_objs)  # type: ignore[attr-defined]
                        ft_ops_slot.append(
                            FtConvOp(
                                re_fn=_vm_ft_fn,
                                x_axis_range=float(rngs[i]),
                                im_fn=None,
                                ft_min=float(mins[i]),
                            )
                        )
                    per_slot_vals.append(ft_ops_slot)
                ft_i += 1
            elif kind == "scale_top":
                p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                if _can_prepack:
                    col_specs.append(("scale_top", vals))
                    col_encs.append(("vec1", 14, vals))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([StackOp("scale_top", value=float(vals[i])) for i in range(n)])
            elif kind == "set_top_area":
                p = pl
                vals = _eval_vec_pdef(p, p.owner_node)
                if vals is None:
                    return None
                if _can_prepack:
                    col_specs.append(("set_top_area", vals))
                    col_encs.append(("vec1", 15, vals))
                else:
                    assert per_slot_vals is not None
                    per_slot_vals.append([StackOp("set_top_area", value=float(vals[i])) for i in range(n)])
            elif kind == "conv_node_dynamic":
                cnode = pl[0]
                if getattr(cnode, "conv_kind", None) != "user_defined_convolution":
                    return None
                ud_p = cnode.node_params.get("user_defined_convolution")
                if ud_p is None or ud_p.expr is None:
                    return None
                min_attr = ud_p.attrs.get("min")
                max_attr = ud_p.attrs.get("max")

                def _eval_ud_bound(attr_b: Any, default_b: float) -> np.ndarray | None:
                    if attr_b is None:
                        return np.full(n, default_b, dtype=np.float64)
                    if getattr(attr_b, "expr", None) is not None:
                        v_b = eval_expr_vectorized(
                            attr_b.expr,
                            inner.doc,
                            scope_node=cnode,
                            state=inner.base_state,
                            array_vars=arr_vars,
                            scalar_reserved=sc_res,
                            eval_cache=inner.eval_cache,
                        )
                        if v_b is None:
                            return None
                        return np.asarray(v_b, dtype=np.float64)
                    val_b = getattr(attr_b, "value", None)
                    return np.full(n, float(val_b) if val_b is not None else default_b, dtype=np.float64)

                mins_u = _eval_ud_bound(min_attr, -1.0)
                maxs_u = _eval_ud_bound(max_attr, 1.0)
                if mins_u is None or maxs_u is None:
                    return None

                from crystra.inp._vm_bridge import compile_expr_to_vm, get_native_vm, pack_vm_inputs_for_vec

                vm_mod = get_native_vm()
                if vm_mod is None:
                    return None
                st_keys = frozenset(
                    k for k, v in inner.base_state.items()
                    if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
                )
                extra_keys = tuple(extra_array_vars.keys()) if extra_array_vars else ()
                base_sc_names = {"Th", "Xo", "2Th", "Rs", "Rp", "Lam", "D_spacing", "Peak_Calculation_Step"}
                allowed_sc_names = base_sc_names | set(extra_keys)
                sc_keys = frozenset(allowed_sc_names)
                ckey_u = ("ud", id(ud_p.expr), id(cnode), st_keys, extra_keys)
                comp_u = self._ft_vm_cache.get(ckey_u)
                if comp_u is None and ckey_u not in self._ft_vm_cache:
                    comp_u = compile_expr_to_vm(
                        ud_p.expr,
                        inner.doc,
                        scope_node=cnode,
                        mode="vec",
                        array_keys=frozenset({"X"}),
                        scalar_res_keys=sc_keys,
                        state_str_keys=st_keys,
                        allow_callbacks=False,
                    )
                    self._ft_vm_cache[ckey_u] = comp_u
                if comp_u is None:
                    return None
                dummy_x = np.zeros(1, dtype=np.float64)
                sc_dummy = dict(sc_res)
                sc_dummy["Th"] = float(th_arr[0])
                sc_dummy["Xo"] = float(xo_arr[0])
                sc_dummy["2Th"] = float(xo_arr[0])
                sc_dummy["D_spacing"] = float(d_arr[0])
                if pk_step_arr is not None:
                    sc_dummy["Peak_Calculation_Step"] = float(pk_step_arr[0])
                for _ek in extra_keys:
                    sc_dummy[_ek] = float(arr_vars[_ek][0])
                packed_u = pack_vm_inputs_for_vec(
                    comp_u,
                    state=inner.base_state,
                    arr_map={"X": dummy_x},
                    scalar_res_f=sc_dummy,
                    callbacks=None,
                )
                if packed_u is None:
                    return None
                base_prms_u, base_res_scalars_u, _res_arrays_u, cb_objs_u = packed_u
                has_ud_x = any(nm == "X" for _kind_s, nm in getattr(comp_u, "res_array_specs", ()))
                th_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs) if nm_s == "Th"), -1)
                xo_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs) if nm_s == "Xo"), -1)
                tth_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs) if nm_s == "2Th"), -1)
                d_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs) if nm_s == "D_spacing"), -1)
                pk_slot = next((idx_s for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs) if nm_s == "Peak_Calculation_Step"), -1)
                extra_slots = [
                    (idx_s, arr_vars[nm_s])
                    for idx_s, (_ks, nm_s) in enumerate(comp_u.res_scalar_specs)
                    if nm_s in extra_keys and nm_s not in base_sc_names
                ]
                if any(nm_s not in allowed_sc_names for _ks, nm_s in comp_u.res_scalar_specs):
                    return None

                rs_mat_ud = np.repeat(base_res_scalars_u[None, :], n, axis=0)
                if th_slot >= 0:
                    rs_mat_ud[:, th_slot] = th_arr
                if xo_slot >= 0:
                    rs_mat_ud[:, xo_slot] = xo_arr
                if tth_slot >= 0:
                    rs_mat_ud[:, tth_slot] = xo_arr
                if d_slot >= 0:
                    rs_mat_ud[:, d_slot] = d_arr
                if pk_slot >= 0 and pk_step_arr is not None:
                    rs_mat_ud[:, pk_slot] = pk_step_arr
                for _eslot, _earr in extra_slots:
                    rs_mat_ud[:, _eslot] = _earr

                if _can_prepack and not cb_objs_u:
                    _ud_ent = ("ud", vm_mod, comp_u.program, base_prms_u, rs_mat_ud, mins_u, maxs_u, has_ud_x, cb_objs_u)
                    col_specs.append(_ud_ent)
                    col_encs.append(_ud_ent)
                else:
                    _flush_to_per_slot()
                    ud_ops_slot: list[ConvOp | None] = []
                    for i in range(n):
                        rs_i = rs_mat_ud[i]

                        def _vm_ud_fn(
                            x_arr: Any,
                            _vm: Any = vm_mod,
                            _prog: Any = comp_u.program,
                            _bp: Any = base_prms_u,
                            _rs: np.ndarray = rs_i,
                            _hx: bool = has_ud_x,
                            _cb: Any = cb_objs_u,
                        ) -> np.ndarray:
                            x_in = np.ascontiguousarray(x_arr, dtype=np.float64)
                            out = np.empty(x_in.size, dtype=np.float64)
                            if not _vm.eval_batch(_prog, _bp, _rs, [x_in] if _hx else [], int(x_in.size), out, _cb):
                                raise RuntimeError("VM UD eval failed")
                            return out

                        _vm_ud_fn._ud_vm_meta = (vm_mod, comp_u.program, base_prms_u, rs_i, has_ud_x, cb_objs_u)  # type: ignore[attr-defined]
                        ud_ops_slot.append(
                            UserDefinedConvOp(
                                fn=_vm_ud_fn,
                                x_min=-abs(float(mins_u[i])),
                                x_max=max(0.0, float(maxs_u[i])),
                            )
                        )
                    per_slot_vals.append(ud_ops_slot)
            else:
                return None

        if _can_prepack and per_slot_vals is None:
            k_ops = len(col_encs)
            _tpl_cache = getattr(self, "_ops_tpl_cache", None)
            if _tpl_cache is None:
                _tpl_cache = {}
                object.__setattr__(self, "_ops_tpl_cache", _tpl_cache)
            if not self.has_targets:
                _tpl_sig: Any = (n, k_ops)
            else:
                _tpl_sig = (
                    n,
                    k_ops,
                    tuple(
                        (ce[0], ce[1], ce[2], ce[3])
                        if ce[0] == "static"
                        else (
                            (ce[0], bool(ce[2])) if ce[0] in ("lor", "gauss")
                            else ((ce[0], int(ce[1])) if ce[0] == "vec1" else ((ce[0], ce[2] is not None) if ce[0] in ("hat", "exp_conv") else (ce[0],)))
                        )
                        for ce in col_encs
                    ),
                )
            _tpl = _tpl_cache.get(_tpl_sig)
            if _tpl is not None:
                op_kinds_2d, _base_f64_3d, _base_i32_3d, _dyn_hat_i32, _no_mp = _tpl
                op_f64_3d = _base_f64_3d.copy()
                op_i32_3d = _base_i32_3d.copy() if _dyn_hat_i32 else _base_i32_3d
                ft_ud_encs: list[tuple[int, tuple[Any, ...]]] = []
                for ci, ce in enumerate(col_encs):
                    ek = ce[0]
                    if ek in ("ft", "ud"):
                        ft_ud_encs.append((ci, ce))
                    elif ek == "vec1":
                        op_f64_3d[:, ci, 0] = ce[2]
                    elif ek == "hat":
                        op_f64_3d[:, ci, 0] = ce[1]
                        if ce[2] is not None:
                            op_i32_3d[:, ci, 0] = ce[2]
                    elif ek == "lor":
                        op_f64_3d[:, ci, 0] = ce[1]
                    elif ek == "gauss":
                        op_f64_3d[:, ci, 0] = ce[1]
                    elif ek == "exp_conv":
                        op_f64_3d[:, ci, 0] = ce[1]
                        if ce[2] is not None:
                            op_f64_3d[:, ci, 1] = ce[2]
                return _cache_ops_batch_res(_PrepackedOpsList(
                    n_items=n,
                    k_ops=k_ops,
                    pre_ops=pre,
                    col_specs=col_specs,
                    rs_mm=inner.rs,
                    rp_mm=inner.rp,
                    op_kinds_2d=op_kinds_2d,
                    op_f64_3d=op_f64_3d,
                    op_i32_3d=op_i32_3d,
                    ft_ud_encs=ft_ud_encs,
                    no_modify_peak=_no_mp,
                ))  # type: ignore[return-value]

            op_kinds_2d = np.empty((n, k_ops), dtype=np.int32)
            _base_f64_3d = np.zeros((n, k_ops, 8), dtype=np.float64)
            _base_i32_3d = np.zeros((n, k_ops, 4), dtype=np.int32)
            _dyn_hat_i32 = False
            for ci, ce in enumerate(col_encs):
                ek = ce[0]
                if ek in ("ft", "ud"):
                    op_kinds_2d[:, ci] = 10
                elif ek == "static":
                    op_kinds_2d[:, ci] = ce[1]
                    if ce[2] != _ZERO_F64_8:
                        _base_f64_3d[:, ci, :] = ce[2]
                    if ce[3] != _ZERO_I32_4:
                        _base_i32_3d[:, ci, :] = ce[3]
                elif ek == "vec1":
                    op_kinds_2d[:, ci] = ce[1]
                elif ek == "hat":
                    op_kinds_2d[:, ci] = 2
                    if ce[2] is None:
                        _base_i32_3d[:, ci, 0] = 1
                    else:
                        _dyn_hat_i32 = True
                elif ek == "lor":
                    op_kinds_2d[:, ci] = 9
                    _base_f64_3d[:, ci, 1] = -1.0
                    if ce[2]:
                        _base_i32_3d[:, ci, 1] = 1
                elif ek == "gauss":
                    op_kinds_2d[:, ci] = 8
                    if ce[2]:
                        _base_i32_3d[:, ci, 0] = 1
                elif ek == "exp_conv":
                    op_kinds_2d[:, ci] = 5
                    if ce[2] is not None:
                        _base_i32_3d[:, ci, 0] = 1
            _no_mp = (
                not any(isinstance(op, ModifyPeakOp) for op in pre)
                and not any(sp[0] == "static" and isinstance(sp[1], ModifyPeakOp) for sp in col_specs)
            )
            if len(_tpl_cache) < 32:
                _tpl_cache[_tpl_sig] = (op_kinds_2d, _base_f64_3d, _base_i32_3d, _dyn_hat_i32, _no_mp)
            op_f64_3d = _base_f64_3d.copy()
            op_i32_3d = _base_i32_3d.copy() if _dyn_hat_i32 else _base_i32_3d
            ft_ud_encs = []
            for ci, ce in enumerate(col_encs):
                ek = ce[0]
                if ek in ("ft", "ud"):
                    ft_ud_encs.append((ci, ce))
                elif ek == "vec1":
                    op_f64_3d[:, ci, 0] = ce[2]
                elif ek == "hat":
                    op_f64_3d[:, ci, 0] = ce[1]
                    if ce[2] is not None:
                        op_i32_3d[:, ci, 0] = ce[2]
                elif ek == "lor":
                    op_f64_3d[:, ci, 0] = ce[1]
                elif ek == "gauss":
                    op_f64_3d[:, ci, 0] = ce[1]
                elif ek == "exp_conv":
                    op_f64_3d[:, ci, 0] = ce[1]
                    if ce[2] is not None:
                        op_f64_3d[:, ci, 1] = ce[2]
            return _cache_ops_batch_res(_PrepackedOpsList(
                n_items=n,
                k_ops=k_ops,
                pre_ops=pre,
                col_specs=col_specs,
                rs_mm=inner.rs,
                rp_mm=inner.rp,
                op_kinds_2d=op_kinds_2d,
                op_f64_3d=op_f64_3d,
                op_i32_3d=op_i32_3d,
                ft_ud_encs=ft_ud_encs,
                no_modify_peak=_no_mp,
            ))  # type: ignore[return-value]

        assert per_slot_vals is not None
        out_list: list[tuple[ConvOp, ...]] = []
        for i in range(n):
            seq: list[ConvOp] = list(pre)
            for s_vals in per_slot_vals:
                v = s_vals[i]
                if v is not None:
                    seq.append(v)
            out_list.append(tuple(seq))
        return _cache_ops_batch_res(out_list)

    def ops_at(
        self,
        th_rad: float,
        peak_calc_step: float | None = None,
        d_spacing: float | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> tuple[ConvOp, ...]:
        if self._static_patched is not None and state is None:
            return self._static_patched
        can_cache_at = (
            state is None
            and not self._ud_specs
            and not self._ft_specs
            and not self._mod_specs
        )
        if can_cache_at:
            _cl_at = _get_ob_dep_closure(self._inner)
            if _cl_at[2]:
                _pdef_vals_at, _st_vals_at = _eval_ob_dep_vals(self._inner, _cl_at)
                _doc_ver_at = _cl_at[1]
                cache = getattr(self, "_ops_at_cache", None)
                if cache is None:
                    cache = {}
                    object.__setattr__(self, "_ops_at_cache", cache)
                ckey = (
                    float(th_rad),
                    peak_calc_step,
                    d_spacing,
                    _doc_ver_at,
                    float(self._inner.rs),
                    float(self._inner.rp),
                    float(self._inner.lam_a),
                    _pdef_vals_at,
                    _st_vals_at,
                )
                hit = cache.get(ckey)
                if hit is not None:
                    return hit
                raw_ops = self._inner.ops_at(
                    th_rad, peak_calc_step=peak_calc_step, d_spacing=d_spacing, state=None
                )
                out = self._patch_ops(raw_ops, float(th_rad), peak_calc_step or self._inner.default_pk_step, d_spacing, None)
                if len(cache) > 1024:
                    cache.clear()
                cache[ckey] = out
                return out
        raw_ops = self._inner.ops_at(
            th_rad, peak_calc_step=peak_calc_step, d_spacing=d_spacing, state=state
        )
        return self._patch_ops(raw_ops, float(th_rad), peak_calc_step or self._inner.default_pk_step, d_spacing, state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _extract_conv_ops_with_defaults(
    doc: InpDocument,
    *,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
    th_rad: float,
    state: dict[str, Any] | None,
    peak_calc_step: float | None,
    lam_a: float,
    rs_mm: float,
    rp_mm: float,
    cap_beam_mode: Literal["parallel", "divergent", "convergent"] | None,
    lpsd_spill: bool | None,
) -> list[ConvOp]:
    """Invoke ``extract_conv_ops_from_ast`` enforcing 173.0 mm default radii & capillary/LPSD geometry."""
    scope_target = xdd_node if xdd_node is not None else doc.root
    added_rs = False
    added_rp = False
    prev_rs = scope_target.node_params.get("Rs")
    prev_rp = scope_target.node_params.get("Rp")

    # Check whether Rs/Rp/Radius already exist anywhere in scope chain
    chain = _build_lookup_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
    if _find_param_in_chain(chain, "Rs") is None and _find_param_in_chain(chain, "Radius") is None:
        scope_target.node_params["Rs"] = ParamDef(
            id=-1, name="Rs", keyword="Rs", owner_node=scope_target, initial_value=rs_mm
        )
        added_rs = True
    if _find_param_in_chain(chain, "Rp") is None and _find_param_in_chain(chain, "Radius") is None:
        scope_target.node_params["Rp"] = ParamDef(
            id=-2, name="Rp", keyword="Rp", owner_node=scope_target, initial_value=rp_mm
        )
        added_rp = True

    try:
        xdd_fit_objs = (
            [
                ch
                for ch in xdd_node.children
                if isinstance(ch, FitObjNode) and ch is not phase_node
            ]
            if xdd_node is not None
            else []
        )
        has_fit_obj_convs = any(
            any(isinstance(sub, ConvNode) for sub in fch.children)
            or any(
                kw in fch.node_params
                for kw in (
                    "hat",
                    "circles_conv",
                    "one_on_x_conv",
                    "exp_conv_const",
                    "exp_limit",
                    "capillary_diameter_mm",
                    "lpsd_th2_angular_range_degrees",
                    "user_defined_convolution",
                    "modify_peak_eqn",
                )
            )
            for fch in xdd_fit_objs
        )

        if has_fit_obj_convs:
            base_xdd_ops = extract_conv_ops_from_ast(
                doc,
                phase_node=None,
                xdd_node=xdd_node,
                th_rad=th_rad,
                state=state,
                peak_calc_step=peak_calc_step,
                lam_a=lam_a,
                skip_absorption_edge=True,
                apply_capillary_attenuation=True,
            )
            n_base = len(base_xdd_ops)
            merged_ops: list[ConvOp] = list(base_xdd_ops)
            for fch in xdd_fit_objs:
                fch_ops = extract_conv_ops_from_ast(
                    doc,
                    phase_node=fch,
                    xdd_node=xdd_node,
                    th_rad=th_rad,
                    state=state,
                    peak_calc_step=peak_calc_step,
                    lam_a=lam_a,
                    skip_absorption_edge=True,
                    apply_capillary_attenuation=True,
                )
                merged_ops.extend(fch_ops[n_base:])
            if phase_node is not None and phase_node is not xdd_node:
                ph_ops = extract_conv_ops_from_ast(
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad=th_rad,
                    state=state,
                    peak_calc_step=peak_calc_step,
                    lam_a=lam_a,
                    skip_absorption_edge=True,
                    apply_capillary_attenuation=True,
                )
                merged_ops.extend(ph_ops[n_base:])
            raw_ops = merged_ops
        else:
            raw_ops = extract_conv_ops_from_ast(
                doc,
                phase_node=phase_node,
                xdd_node=xdd_node,
                th_rad=th_rad,
                state=state,
                peak_calc_step=peak_calc_step,
                lam_a=lam_a,
                skip_absorption_edge=True,
                apply_capillary_attenuation=True,
            )
    finally:
        if added_rs:
            if prev_rs is None:
                scope_target.node_params.pop("Rs", None)
            else:
                scope_target.node_params["Rs"] = prev_rs
        if added_rp:
            if prev_rp is None:
                scope_target.node_params.pop("Rp", None)
            else:
                scope_target.node_params["Rp"] = prev_rp

    axial_nodes = [
        ch
        for node in reversed(chain)
        for ch in node.children
        if isinstance(ch, ConvNode) and ch.conv_kind == "axial_conv"
    ]
    axial_idx = 0

    has_lpsd_eq_len_spec = any(
        "lpsd_equitorial_sample_length_mm" in n.node_params
        or "lpsd_equitorial_sample_length_mm" in n.attrs
        for n in chain
    )
    lam_nodes_in_scope = [
        ch
        for n in chain
        for ch in getattr(n, "children", ())
        if isinstance(ch, LamNode)
    ] + [n for n in chain if isinstance(n, LamNode)]
    lam_has_mod = any(
        "modify_peak_eqn" in n.node_params
        or any(isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak" for ch in n.children)
        for n in lam_nodes_in_scope
    )
    non_lam_has_mod = any(
        not isinstance(n, LamNode) and (
            "modify_peak_eqn" in n.node_params
            or any(isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak" for ch in n.children)
        )
        for n in chain
    )
    any_mod_refs_lam = any(
        _expr_refs_lam(mp.expr)
        for n in chain
        for cand in [n] + [
            ch
            for ch in getattr(n, "children", ())
            if isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak"
        ]
        for mp in (cand.node_params.get("modify_peak_eqn"),)
        if isinstance(mp, ParamDef)
    )

    patched: list[ConvOp] = []
    for op in raw_ops:
        if isinstance(op, CapillaryConvOp):
            mode = cap_beam_mode if cap_beam_mode is not None else op.beam_mode
            patched.append(
                replace(
                    op,
                    rs=rp_mm,
                    beam_mode=mode,
                    apply_attenuation=True,
                    discrete_step_scaling=True,
                )
            )
        elif isinstance(op, LpsdConvOp):
            spill = lpsd_spill if lpsd_spill is not None else op.beam_spill_correct_intensity
            eq_len_eff = (
                1.0e6
                if (op.eq_sample_len_mm == 0.0 and not has_lpsd_eq_len_spec)
                else op.eq_sample_len_mm
            )
            patched.append(
                replace(
                    op,
                    rs=rs_mm,
                    eq_sample_len_mm=eq_len_eff,
                    beam_spill_correct_intensity=spill,
                )
            )
        elif isinstance(op, ModifyPeakOp):
            if ((lam_has_mod and not non_lam_has_mod) or any_mod_refs_lam) and not op.x_in_wavelength:
                patched.append(replace(op, x_in_wavelength=True))
            else:
                patched.append(op)
        elif isinstance(op, AxialConvOp):
            cnode = axial_nodes[axial_idx] if axial_idx < len(axial_nodes) else None
            axial_idx += 1
            if cnode is not None and (op.secondary_soller_angle is None or op.primary_soller_angle is None):
                psol = op.primary_soller_angle
                ssol = op.secondary_soller_angle
                if psol is None and isinstance(cnode.node_params.get("primary_soller_angle"), ParamDef):
                    psol = _eval_param(
                        cnode.node_params["primary_soller_angle"],
                        doc,
                        scope_node=cnode,
                        state=state,
                        th_rad=th_rad,
                        rs_mm=rs_mm,
                        rp_mm=rp_mm,
                        lam_a=lam_a,
                        peak_calc_step=peak_calc_step,
                    )
                if ssol is None and isinstance(cnode.node_params.get("secondary_soller_angle"), ParamDef):
                    ssol = _eval_param(
                        cnode.node_params["secondary_soller_angle"],
                        doc,
                        scope_node=cnode,
                        state=state,
                        th_rad=th_rad,
                        rs_mm=rs_mm,
                        rp_mm=rp_mm,
                        lam_a=lam_a,
                        peak_calc_step=peak_calc_step,
                    )
                patched.append(replace(op, primary_soller_angle=psol, secondary_soller_angle=ssol))
            else:
                patched.append(op)
        else:
            patched.append(op)

    ud_cnodes = [
        ch
        for node in reversed(chain)
        for ch in node.children
        if isinstance(ch, ConvNode) and ch.conv_kind == "user_defined_convolution"
    ]
    ft_cnodes = [
        ch
        for node in reversed(chain)
        for ch in node.children
        if isinstance(ch, ConvNode) and ch.conv_kind == "ft_conv"
    ]
    ud_ci = 0
    ft_ci = 0
    for idx_p, op in enumerate(patched):
        if isinstance(op, UserDefinedConvOp) and ud_ci < len(ud_cnodes):
            cnode = ud_cnodes[ud_ci]
            ud_ci += 1
            ud_p = cnode.node_params.get("user_defined_convolution")
            if ud_p is not None and ud_p.expr is not None:
                patched[idx_p] = replace(
                    op,
                    fn=_make_fast_ud_fn(
                        op.fn, ud_p.expr, doc, cnode, state, th_rad, rs_mm, rp_mm, lam_a, peak_calc_step, None, None
                    ),
                )
        elif isinstance(op, FtConvOp) and ft_ci < len(ft_cnodes):
            cnode = ft_cnodes[ft_ci]
            ft_ci += 1
            ft_p = cnode.node_params.get("ft_conv")
            if ft_p is not None and ft_p.expr is not None:
                patched[idx_p] = replace(
                    op,
                    re_fn=_make_fast_ft_fn(
                        op.re_fn, ft_p.expr, doc, cnode, state, th_rad, rs_mm, rp_mm, lam_a, peak_calc_step, None, None
                    ),
                )
    lam_mod_specs = _extract_lam_modify_peak_specs(chain)
    if lam_mod_specs:
        patched.extend(
            _eval_lam_modify_peak_ops(
                lam_mod_specs,
                doc,
                state=state,
                th_rad=th_rad,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
        )
    return patched


def _extract_lam_modify_peak_specs(
    scope_chain: Sequence[AstNode],
) -> list[tuple[AstNode, ParamDef, bool, ParamDef | None, ParamDef | None]]:
    lam_nodes: list[AstNode] = []
    seen_ids: set[int] = set()
    for n in scope_chain:
        for cand in list(getattr(n, "children", ())) + [n]:
            if isinstance(cand, LamNode) and id(cand) not in seen_ids:
                seen_ids.add(id(cand))
                lam_nodes.append(cand)
    specs: list[tuple[AstNode, ParamDef, bool, ParamDef | None, ParamDef | None]] = []
    for lnode in lam_nodes:
        for ch in getattr(lnode, "children", ()):
            if isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak":
                eqn_p = ch.node_params.get("modify_peak_eqn")
                if isinstance(eqn_p, ParamDef) and eqn_p.expr is not None:
                    before = bool(ch.attrs.get("modify_peak_apply_before_convolutions", False))
                    min_p = ch.node_params.get("current_peak_min_x")
                    max_p = ch.node_params.get("current_peak_max_x")
                    specs.append((
                        ch,
                        eqn_p,
                        before,
                        min_p if isinstance(min_p, ParamDef) else None,
                        max_p if isinstance(max_p, ParamDef) else None,
                    ))
        mp = lnode.node_params.get("modify_peak_eqn")
        if isinstance(mp, ParamDef) and mp.expr is not None:
            before = bool(lnode.attrs.get("modify_peak_apply_before_convolutions", False))
            min_p = lnode.node_params.get("current_peak_min_x")
            max_p = lnode.node_params.get("current_peak_max_x")
            specs.append((
                lnode,
                mp,
                before,
                min_p if isinstance(min_p, ParamDef) else None,
                max_p if isinstance(max_p, ParamDef) else None,
            ))
    return specs


def _eval_lam_modify_peak_ops(
    specs: Sequence[tuple[AstNode, ParamDef, bool, ParamDef | None, ParamDef | None]],
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    th_rad: float,
    rs_mm: float,
    rp_mm: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None = None,
    eval_cache: dict[int, float] | None = None,
) -> tuple[ModifyPeakOp, ...]:
    if not specs:
        return ()
    out: list[ModifyPeakOp] = []
    for owner_n, eqn_p, before, min_p, max_p in specs:
        if eqn_p.expr is None:
            continue
        min_x = (
            _eval_param(
                min_p, doc, scope_node=owner_n, state=state,
                th_rad=th_rad, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a,
                peak_calc_step=peak_calc_step, eval_cache=eval_cache,
                shared_eval_cache=eval_cache is not None,
            )
            if min_p is not None
            else None
        )
        max_x = (
            _eval_param(
                max_p, doc, scope_node=owner_n, state=state,
                th_rad=th_rad, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a,
                peak_calc_step=peak_calc_step, eval_cache=eval_cache,
                shared_eval_cache=eval_cache is not None,
            )
            if max_p is not None
            else None
        )

        def _fallback_fn(
            xv: float,
            yv: float,
            _expr: ExprNode = eqn_p.expr,
            _own: AstNode = owner_n,
        ) -> float:
            xo_d = 2.0 * math.degrees(float(th_rad))
            res_map: dict[str, Any] = {
                "Th": float(th_rad),
                "Xo": xo_d,
                "2Th": xo_d,
                "Rs": float(rs_mm),
                "Rp": float(rp_mm),
                "Lam": float(lam_a),
                "current_peak": float(yv),
                "current_peak_x": float(xv),
            }
            if peak_calc_step is not None:
                res_map["Peak_Calculation_Step"] = float(peak_calc_step)
            if d_spacing is not None:
                res_map["D_spacing"] = float(d_spacing)
            ctx = _make_sim_eval_context(
                doc,
                scope_node=_own,
                state=state,
                lam_a=lam_a,
                rs_mm=rs_mm,
                rp_mm=rp_mm,
                extra_reserved=res_map,
                eval_cache=eval_cache,
                shared_eval_cache=eval_cache is not None,
            )
            return float(_expr.eval_float(ctx))

        fast_fn = _make_fast_mod_fn(
            _fallback_fn,
            eqn_p.expr,
            doc,
            owner_n,
            state,
            th_rad,
            rs_mm,
            rp_mm,
            lam_a,
            peak_calc_step,
            d_spacing,
            eval_cache,
        )
        out.append(
            ModifyPeakOp(
                eqn_fn=fast_fn,
                min_x=min_x,
                max_x=max_x,
                before_convolutions=before,
                x_in_wavelength=True,
            )
        )
    return tuple(out)


def _patch_lpsd_default_ops(
    ops: tuple[ConvOp, ...],
    *,
    has_lpsd_eq_len_spec: bool,
) -> tuple[ConvOp, ...]:
    if has_lpsd_eq_len_spec:
        return ops
    changed = False
    out: list[ConvOp] = []
    for op in ops:
        if isinstance(op, LpsdConvOp) and op.eq_sample_len_mm == 0.0:
            out.append(replace(op, eq_sample_len_mm=1.0e6))
            changed = True
        else:
            out.append(op)
    return tuple(out) if changed else ops


class _LpsdPatchedBoundConv:
    """Apply TOPAS default LPSD length and LamNode modify_peak_eqn ops to bound pipelines."""

    def __init__(
        self,
        inner: Any,
        *,
        has_lpsd_eq_len_spec: bool,
        doc: InpDocument,
        lam_mod_specs: Sequence[tuple[AstNode, ParamDef, bool, ParamDef | None, ParamDef | None]] = (),
        base_state: Mapping[str, Any] | None = None,
        rs_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
        rp_mm: float = _DEFAULT_GONIOMETER_RADIUS_MM,
        lam_a: float = _DEFAULT_LAM_A,
        default_pk_step: float | None = None,
        eval_cache: dict[int, float] | None = None,
    ) -> None:
        self._inner = inner
        self._has_lpsd_eq_len_spec = has_lpsd_eq_len_spec
        self._doc = doc
        self._lam_mod_specs = tuple(lam_mod_specs)
        self._base_state = base_state
        self._rs_mm = float(rs_mm)
        self._rp_mm = float(rp_mm)
        self._lam_a = float(lam_a)
        self._default_pk_step = default_pk_step
        self._eval_cache = eval_cache
        _tmpl_slots = getattr(getattr(inner, "template", None), "slots", None)
        _slot_vals = getattr(inner, "slot_values", ())
        self._may_have_lpsd = (not has_lpsd_eq_len_spec) and (
            True
            if _tmpl_slots is None
            else (
                any(
                    (getattr(it, "kind", None) == "lpsd")
                    or (
                        getattr(it, "kind", None) == "conv_node_dynamic"
                        and getattr(getattr(it, "payload", (None,))[0], "conv_kind", None) == "lpsd"
                    )
                    for it in _tmpl_slots
                )
                or any(isinstance(sv, LpsdConvOp) for sv in _slot_vals)
            )
        )

    @property
    def static_ops(self) -> tuple[ConvOp, ...] | None:
        if self._lam_mod_specs:
            return None
        s = getattr(self._inner, "static_ops", None)
        if s is None:
            return None
        return _patch_lpsd_default_ops(s, has_lpsd_eq_len_spec=self._has_lpsd_eq_len_spec)

    def ops_at(
        self,
        th_rad: float,
        peak_calc_step: float | None = None,
        d_spacing: float | None = None,
        state: Mapping[str, Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[ConvOp, ...]:
        raw_ops = self._inner.ops_at(
            th_rad,
            peak_calc_step=peak_calc_step,
            d_spacing=d_spacing,
            state=state,
            *args,
            **kwargs,
        )
        base = (
            _patch_lpsd_default_ops(raw_ops, has_lpsd_eq_len_spec=self._has_lpsd_eq_len_spec)
            if self._may_have_lpsd
            else raw_ops
        )
        if not self._lam_mod_specs:
            return base
        eff_st = state if state is not None else self._base_state
        eff_pk = peak_calc_step if peak_calc_step is not None else self._default_pk_step
        lam_ops = _eval_lam_modify_peak_ops(
            self._lam_mod_specs,
            self._doc,
            state=eff_st,
            th_rad=float(th_rad),
            rs_mm=self._rs_mm,
            rp_mm=self._rp_mm,
            lam_a=self._lam_a,
            peak_calc_step=eff_pk,
            d_spacing=d_spacing,
            eval_cache=self._eval_cache,
        )
        return base + lam_ops

    def ops_batch(self, *args: Any, **kwargs: Any) -> list[tuple[ConvOp, ...]] | None:
        if self._lam_mod_specs:
            return None
        res = self._inner.ops_batch(*args, **kwargs)
        if res is None or not self._may_have_lpsd:
            return res
        _patch_cache: dict[int, tuple[ConvOp, ...]] = {}
        out_ops: list[tuple[ConvOp, ...]] = []
        has_eq = self._has_lpsd_eq_len_spec
        for ops in res:
            oid = id(ops)
            p_ops = _patch_cache.get(oid)
            if p_ops is None:
                p_ops = _patch_lpsd_default_ops(ops, has_lpsd_eq_len_spec=has_eq)
                _patch_cache[oid] = p_ops
            out_ops.append(p_ops)
        return out_ops

    def rebind(
        self,
        *,
        state: Mapping[str, Any] | None = None,
        bound_pt: BoundPeakType | None = None,
        eval_cache: dict[int, float] | None = None,
    ) -> _LpsdPatchedBoundConv:
        inner_rebound = (
            self._inner.rebind(state=state, bound_pt=bound_pt, eval_cache=eval_cache)
            if hasattr(self._inner, "rebind")
            else self._inner.template.bind_theta(
                self._doc,
                state=state,
                lam_a=self._lam_a,
                rs=self._rs_mm,
                rp=self._rp_mm,
                peak_calc_step=self._default_pk_step,
                eval_cache=eval_cache,
                bound_pt=bound_pt,
            )
        )
        return _LpsdPatchedBoundConv(
            inner_rebound,
            has_lpsd_eq_len_spec=self._has_lpsd_eq_len_spec,
            doc=self._doc,
            lam_mod_specs=self._lam_mod_specs,
            base_state=state,
            rs_mm=self._rs_mm,
            rp_mm=self._rp_mm,
            lam_a=self._lam_a,
            default_pk_step=self._default_pk_step,
            eval_cache=eval_cache,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _build_simulator_fpa_spec(
    doc: InpDocument,
    *,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
    state: dict[str, Any] | None,
    peak_calc_step: float | None,
    lam_a: float,
    rs_mm: float,
    rp_mm: float,
    cap_beam_mode: Literal["parallel", "divergent", "convergent"] | None,
    lpsd_spill: bool | None,
    pt_template: PeakTypeTemplate | None = None,
    conv_template: ConvPipelineTemplate | None = None,
    bound_pt: BoundPeakType | None = None,
    eval_cache: dict[int, float] | None = None,
    tol_p: ParamDef | None = None,
    based_on_p: ParamDef | None = None,
    arca_p: ParamDef | None = None,
    ymin_p: ParamDef | None = None,
    pt_spec_override: PeakTypeSpec | None = None,
    lpsd_mod_cache_owner: Any = None,
) -> FpaPipelineSpec:
    th_val = math.radians(20.0)
    pt_tmpl = pt_template or PeakTypeTemplate.compile(None, doc, phase_node=phase_node, xdd_node=xdd_node)
    conv_tmpl = conv_template or ConvPipelineTemplate.compile(
        doc,
        phase_node=phase_node,
        xdd_node=xdd_node,
        include_xdd_fit_objs=True,
        cap_beam_mode=cap_beam_mode,
        lpsd_spill=lpsd_spill,
        skip_absorption_edge=True,
        apply_capillary_attenuation=True,
        use_rp_for_capillary=True,
        capillary_discrete_step_scaling=True,
    )
    pt_state = dict(state) if state is not None else {}
    pt_state.setdefault("Lam", float(lam_a))
    pt_state.setdefault("Rs", float(rs_mm))
    pt_state.setdefault("Rp", float(rp_mm))
    if peak_calc_step is not None:
        pt_state.setdefault("Peak_Calculation_Step", float(peak_calc_step))
    shared_cache = eval_cache if eval_cache is not None else {}
    eff_bound_pt = bound_pt or pt_tmpl.bind_theta(
        doc,
        state=pt_state,
        lam_a=float(lam_a),
        eval_cache=shared_cache,
        default_th_rad=th_val,
    )
    pt_spec = pt_spec_override if pt_spec_override is not None else eff_bound_pt.eval_at(th_val, peak_calc_step=peak_calc_step)
    eff_pk_step = peak_calc_step
    if eff_pk_step is None:
        pt_step = pt_spec.effective_peak_calculation_step()
        if pt_step is not None and pt_step > 0.0:
            eff_pk_step = pt_step

    if tol_p is None and based_on_p is None and arca_p is None and ymin_p is None:
        scope_chain_fpa: list[AstNode] = []
        for cand in (phase_node, xdd_node, doc.root):
            if cand is not None and all(cand is not s for s in scope_chain_fpa):
                scope_chain_fpa.append(cand)

        def _find_p(key: str) -> ParamDef | None:
            for n in scope_chain_fpa:
                v = n.node_params.get(key)
                if isinstance(v, ParamDef):
                    return v
            return None

        tol_p = _find_p("peak_buffer_based_on_tol")
        based_on_p = _find_p("peak_buffer_based_on")
        arca_p = _find_p("aberration_range_change_allowed")
        ymin_p = _find_p("numerical_lor_ymin_on_ymax")

    def_scope = phase_node or xdd_node or doc.root
    tol_val = (
        _eval_param(
            tol_p, doc, scope_node=tol_p.owner_node or def_scope, state=pt_state,
            th_rad=th_val, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a, peak_calc_step=eff_pk_step,
            eval_cache=shared_cache, shared_eval_cache=True,
        )
        if tol_p is not None
        else None
    )
    based_on_fn: Callable[[float], float] | None = None
    if based_on_p is not None:
        def _based_on(th2_deg: float, _p: ParamDef = based_on_p) -> float:
            return _eval_param(
                _p, doc, scope_node=_p.owner_node or def_scope, state=pt_state,
                th_rad=math.radians(0.5 * th2_deg), rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a,
                peak_calc_step=eff_pk_step, eval_cache=shared_cache, shared_eval_cache=True,
            )
        based_on_fn = _based_on

    arca_val = (
        _eval_param(
            arca_p, doc, scope_node=arca_p.owner_node or def_scope, state=pt_state,
            th_rad=th_val, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a, peak_calc_step=eff_pk_step,
            eval_cache=shared_cache, shared_eval_cache=True,
        )
        if arca_p is not None
        else None
    )
    ymin_val = (
        _eval_param(
            ymin_p, doc, scope_node=ymin_p.owner_node or def_scope, state=pt_state,
            th_rad=th_val, rs_mm=rs_mm, rp_mm=rp_mm, lam_a=lam_a, peak_calc_step=eff_pk_step,
            eval_cache=shared_cache, shared_eval_cache=True,
        )
        if ymin_p is not None
        else None
    )

    raw_bound_conv = conv_tmpl.bind_theta(
        doc,
        state=pt_state,
        lam_a=float(lam_a),
        rs=rs_mm,
        rp=rp_mm,
        peak_calc_step=eff_pk_step,
        eval_cache=shared_cache,
        default_th_rad=th_val,
        bound_pt=eff_bound_pt,
    )
    bound_conv_wrap = _FastBoundConvWrapper(raw_bound_conv)
    _cached_lpsd_mod = (
        getattr(lpsd_mod_cache_owner, "_cached_lpsd_mod_meta", None)
        if lpsd_mod_cache_owner is not None
        else None
    )
    if _cached_lpsd_mod is not None:
        has_lpsd_eq_len_spec, lam_mod_specs = _cached_lpsd_mod
    else:
        lpsd_scope_chain = [n for n in (doc.root, xdd_node, phase_node) if n is not None]
        has_lpsd_eq_len_spec = any(
            "lpsd_equitorial_sample_length_mm" in n.node_params
            or "lpsd_equitorial_sample_length_mm" in n.attrs
            for n in lpsd_scope_chain
        )
        lam_mod_specs = _extract_lam_modify_peak_specs(lpsd_scope_chain)
        if lpsd_mod_cache_owner is not None:
            object.__setattr__(lpsd_mod_cache_owner, "_cached_lpsd_mod_meta", (has_lpsd_eq_len_spec, lam_mod_specs))
    _inner_raw = getattr(bound_conv_wrap, "_inner", bound_conv_wrap)
    _tmpl_slots_w = getattr(getattr(_inner_raw, "template", None), "slots", None)
    _slot_vals_w = getattr(_inner_raw, "slot_values", ())
    _may_have_lpsd_w = (not has_lpsd_eq_len_spec) and (
        True
        if _tmpl_slots_w is None
        else (
            any(
                (getattr(it, "kind", None) == "lpsd")
                or (
                    getattr(it, "kind", None) == "conv_node_dynamic"
                    and getattr(getattr(it, "payload", (None,))[0], "conv_kind", None) == "lpsd"
                )
                for it in _tmpl_slots_w
            )
            or any(isinstance(sv, LpsdConvOp) for sv in _slot_vals_w)
        )
    )
    if _may_have_lpsd_w or lam_mod_specs:
        bound_conv: Any = _LpsdPatchedBoundConv(
            bound_conv_wrap,
            has_lpsd_eq_len_spec=has_lpsd_eq_len_spec,
            doc=doc,
            lam_mod_specs=lam_mod_specs,
            base_state=pt_state,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            lam_a=lam_a,
            default_pk_step=eff_pk_step,
            eval_cache=shared_cache,
        )
    else:
        bound_conv = bound_conv_wrap
    init_d_val = float(pt_state.get("D_spacing", 2.0))
    init_st_conv = pt_state if abs(float(lam_a)) <= 1e-12 else None
    init_ops = bound_conv.ops_at(th_val, peak_calc_step=eff_pk_step, d_spacing=init_d_val, state=init_st_conv)
    if arca_val is None:
        op_arcas = [
            float(v)
            for v in (getattr(op, "aberration_range_change_allowed", None) for op in init_ops)
            if v is not None
        ]
        if op_arcas:
            arca_val = min(op_arcas)

    def _dyn_ops(
        cur_th_rad: float,
        cur_pk_step: float | None,
        cur_d_spacing: float | None = None,
    ) -> tuple[ConvOp, ...]:
        dyn_st = (
            {"D_spacing": float(cur_d_spacing)}
            if (abs(float(lam_a)) <= 1e-12 and cur_d_spacing is not None)
            else None
        )
        return bound_conv.ops_at(
            float(cur_th_rad),
            peak_calc_step=cur_pk_step if cur_pk_step is not None else eff_pk_step,
            d_spacing=cur_d_spacing,
            state=dyn_st,
        )

    return FpaPipelineSpec(
        ops=init_ops,
        rs=rs_mm,
        rp=rp_mm,
        peak_type=pt_spec,
        peak_calc_step=eff_pk_step,
        peak_buffer_step=pt_spec.peak_buffer_step,
        aberration_range_change_allowed=arca_val,
        peak_buffer_based_on=based_on_fn,
        peak_buffer_based_on_tol=tol_val,
        lor_ymin_on_ymax=ymin_val,
        lam_a=float(lam_a),
        _ast_extractor=_dyn_ops,
        _bound_conv=bound_conv,
        _bound_peak_type=eff_bound_pt,
    )


def _extract_explicit_peaks(
    phase_node: AstNode,
    phase_kind: str,
) -> tuple[dict[str, Any], ...]:
    """Extract reflection records from hkl_Is / d_Is / xo_Is and their non-phase children."""
    nodes_to_check = [phase_node] + [
        ch for ch in phase_node.children if not isinstance(ch, _PHASE_NODE_CLASSES)
    ]
    records: list[dict[str, Any]] = []

    if phase_kind == "hkl_Is":
        for n in nodes_to_check:
            rows = n.attrs.get("hkl_m_d_th2")
            if rows:
                for row in rows:
                    records.append(dict(row))
                break
        if not records:
            for n in nodes_to_check:
                for key in ("load_hkl_m_d_th2_I", "load_hkl_I"):
                    rows2 = n.attrs.get(key)
                    if rows2:
                        for row in rows2:
                            if len(row) >= 7:
                                records.append(
                                    {
                                        "h": int(round(_raw_val(row[0]))),
                                        "k": int(round(_raw_val(row[1]))),
                                        "l": int(round(_raw_val(row[2]))),
                                        "m": int(round(_raw_val(row[3]))),
                                        "d": _raw_val(row[4]),
                                        "th2": _raw_val(row[5]),
                                        "I": row[6],
                                    }
                                )
                            elif len(row) >= 4:
                                records.append(
                                    {
                                        "h": int(round(_raw_val(row[0]))),
                                        "k": int(round(_raw_val(row[1]))),
                                        "l": int(round(_raw_val(row[2]))),
                                        "m": 1,
                                        "I": row[3],
                                    }
                                )
                        break
    elif phase_kind == "d_Is":
        for n in nodes_to_check:
            d_peaks = n.attrs.get("d_peaks")
            if d_peaks:
                for d_p, i_p in d_peaks:
                    records.append({"d": d_p, "I": i_p})
                break
            load_d_i = n.attrs.get("load_d_I")
            if load_d_i:
                for row in load_d_i:
                    if len(row) >= 2:
                        records.append({"d": row[0], "I": row[1]})
                    elif len(row) == 1:
                        records.append({"d": row[0], "I": None})
                break
    elif phase_kind == "xo_Is":
        for n in nodes_to_check:
            xo_peaks = n.attrs.get("xo_peaks")
            if xo_peaks:
                for xo_p, i_p in xo_peaks:
                    records.append({"xo": xo_p, "I": i_p})
                break
            load_xo_i = n.attrs.get("load_xo_I")
            if load_xo_i:
                for row in load_xo_i:
                    if len(row) >= 2:
                        records.append({"xo": row[0], "I": row[1]})
                    elif len(row) == 1:
                        records.append({"xo": row[0], "I": None})
                break

    return tuple(records)


def _raw_val(item: Any) -> float:
    if isinstance(item, ParamDef):
        return float(item.initial_value)
    return float(item)


def _expr_references_symbols(expr: ExprNode | None, targets: set[str], doc: InpDocument, scope: AstNode | None, visited: set[int] | None = None) -> bool:
    if expr is None:
        return False
    seen = visited if visited is not None else set()
    if isinstance(expr, VarNode):
        if expr.name in targets:
            return True
        pdef = doc._lookup_param_in_scope(expr.name, scope)
        if pdef is not None and pdef.expr is not None and id(pdef) not in seen:
            seen.add(id(pdef))
            return _expr_references_symbols(pdef.expr, targets, doc, pdef.owner_node or scope, seen)
        return False
    if isinstance(expr, CallNode):
        if expr.func == "Get" and expr.args:
            arg0 = expr.args[0]
            if isinstance(arg0, VarNode):
                if arg0.name in targets:
                    return True
                found = doc._lookup_param_in_scope(arg0.name, scope)
                if found is None:
                    found = doc._find_attr_on_scope(arg0.name, scope)
                if isinstance(found, ParamDef) and found.expr is not None and id(found) not in seen:
                    seen.add(id(found))
                    if _expr_references_symbols(
                        found.expr, targets, doc, found.owner_node or found.scope_node or scope, seen
                    ):
                        return True
            elif isinstance(arg0, LiteralNode) and isinstance(arg0.value, str):
                key = arg0.value
                if key in targets:
                    return True
                found = doc._lookup_param_in_scope(key, scope)
                if found is None:
                    found = doc._find_attr_on_scope(key, scope)
                if isinstance(found, ParamDef) and found.expr is not None and id(found) not in seen:
                    seen.add(id(found))
                    if _expr_references_symbols(
                        found.expr, targets, doc, found.owner_node or found.scope_node or scope, seen
                    ):
                        return True
        if any(_expr_references_symbols(a, targets, doc, scope, seen) for a in expr.args):
            return True
        if expr.func in doc.functions:
            ufn = doc.functions[expr.func]
            ufn_id = id(ufn)
            if ufn_id not in seen:
                seen.add(ufn_id)
                return _expr_references_symbols(ufn.body, targets, doc, scope, seen)
        return False
    if isinstance(expr, BinaryOpNode):
        return _expr_references_symbols(expr.left, targets, doc, scope, seen) or _expr_references_symbols(expr.right, targets, doc, scope, seen)
    if isinstance(expr, UnaryOpNode):
        return _expr_references_symbols(expr.operand, targets, doc, scope, seen)
    if isinstance(expr, ConstantNode):
        return _expr_references_symbols(expr.inner, targets, doc, scope, seen)
    if isinstance(expr, ScopedExprNode):
        return _expr_references_symbols(expr.inner, targets, doc, expr.scope_node or scope, seen)
    if isinstance(expr, ReturnStmt):
        return _expr_references_symbols(expr.value, targets, doc, scope, seen)
    if isinstance(expr, AssignNode):
        return _expr_references_symbols(expr.value, targets, doc, scope, seen)
    if isinstance(expr, DefStmt):
        return any(_expr_references_symbols(e, targets, doc, scope, seen) for _n, e in expr.declarations)
    if isinstance(expr, BlockExprNode):
        return any(_expr_references_symbols(st, targets, doc, scope, seen) for st in expr.stmts)
    if isinstance(expr, LocalFnStmt):
        return _expr_references_symbols(expr.fn_def.body, targets, doc, scope, seen)
    if isinstance(expr, IfBlockStmt):
        return any(
            _expr_references_symbols(cond, targets, doc, scope, seen)
            or any(_expr_references_symbols(st, targets, doc, scope, seen) for st in stmts)
            for cond, stmts in expr.branches
        ) or any(_expr_references_symbols(st, targets, doc, scope, seen) for st in expr.else_stmts)
    for attr in ("cond", "true_expr", "false_expr", "expr", "inner", "value"):
        ch = getattr(expr, attr, None)
        if isinstance(ch, ExprNode) and _expr_references_symbols(ch, targets, doc, scope, seen):
            return True
    args = getattr(expr, "args", None)
    if isinstance(args, (list, tuple)):
        return any(_expr_references_symbols(a, targets, doc, scope, seen) for a in args if isinstance(a, ExprNode))
    return False


_NON_PT_IMPURE_CALLS: frozenset[str] = frozenset({
    "Yobs_dx_at",
    "Yobs_dx_at_2",
    "Yobs_at",
    "Yobs_Sigma_at",
    "Ycalc_at",
    "Bkg_at",
    "Value_at_X",
    "Rand",
    "Rand_Normal",
    "Get_Element_Weight",
    "Point_Current_Value",
    "Get_From_String",
    "Find_Child",
    "Load_Eval",
    "To_Prm",
})

_NON_PT_IMPURE_VARS: frozenset[str] = frozenset({
    "Yobs_dx_at",
    "Yobs",
    "SigmaYobs",
    "Ycalc",
    "Iter",
    "Cycle",
    "Cycle_Iter",
    "Run_Number",
    "T",
    "Change",
})

_NON_PT_STATIC_REFL_VARS: frozenset[str] = frozenset({
    "Th",
    "2Th",
    "Xo",
    "X",
    "D_spacing",
    "H",
    "K",
    "L",
    "M",
    "Lam",
    "Rs",
    "Rp",
    "Peak_Calculation_Step",
    "a",
    "b",
    "c",
    "al",
    "be",
    "ga",
    "Lpa",
    "Lpb",
    "Lpc",
    "cell_volume",
    "A_star",
    "B_star",
    "C_star",
    "X1",
    "X2",
    "__hkl_I_d2Th_dL_offset__",
    "offset",
    "hkl_I_d2Th_dL",
})


def _collect_non_pt_idl_deps(
    doc: InpDocument | None,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
) -> tuple[
    tuple[ParamDef, ...],
    tuple[str, ...],
    tuple[ParamDef, ...],
    tuple[str, ...],
    bool,
    bool,
]:
    n_doc_params = len(doc.params.all_params) if doc is not None else 0
    if phase_node is not None:
        cached = getattr(phase_node, "_non_pt_idl_dep_cache_v2", None)
        if cached is not None and cached[0] == (id(doc), id(xdd_node), n_doc_params):
            return cached[1]

    from crystra.inp.expr import (
        AssignNode,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        IfBlockStmt,
        LiteralNode,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
        _STATIC_RESERVED_VARS,
    )

    scopes_list: list[AstNode] = []
    seen_sc: set[int] = set()

    def _add_sc(nd: AstNode | None) -> None:
        if nd is not None and id(nd) not in seen_sc:
            seen_sc.add(id(nd))
            scopes_list.append(nd)

    for base_sc in (phase_node, xdd_node):
        if base_sc is not None:
            for ch in getattr(base_sc, "children", ()):
                if getattr(ch, "node_type", "") == "fit_obj":
                    _add_sc(ch)
            _add_sc(base_sc)
    if doc is not None:
        _add_sc(doc.root)
    scopes = tuple(scopes_list)

    idl_names: set[str] = set()
    for sc in scopes:
        for idl_nm in sc.attrs.get("hkl_I_d2Th_dL", ()) or ():
            idl_names.add(str(idl_nm))
    static_ignore = _NON_PT_STATIC_REFL_VARS | _STATIC_RESERVED_VARS | frozenset(idl_names)

    def _collect_bucket(
        attr_keys: tuple[str, ...],
        include_lam: bool,
    ) -> tuple[tuple[ParamDef, ...], tuple[str, ...], bool]:
        pdefs_out: list[ParamDef] = []
        seen_pdef_ids: set[int] = set()
        seen_walked_pdefs: set[int] = set()
        state_names: set[str] = set()
        seen_expr_keys: set[tuple[int, int, frozenset[str]]] = set()
        seen_fns: set[str] = set()
        has_impure = False
        attr_key_set = frozenset(attr_keys)

        def _record_pdef_name(pd: ParamDef) -> None:
            if pd.name and not pd.name.startswith("@_") and pd.name not in static_ignore:
                state_names.add(pd.name)

        def _walk_pdef(pd: ParamDef, cur_sc: AstNode | None, depth: int) -> None:
            pid = id(pd)
            if pd.expr is None:
                if pid not in seen_pdef_ids:
                    seen_pdef_ids.add(pid)
                    pdefs_out.append(pd)
                _record_pdef_name(pd)
                return
            _record_pdef_name(pd)
            if pid in seen_walked_pdefs or depth > 16:
                return
            seen_walked_pdefs.add(pid)
            _walk_expr(pd.expr, pd.owner_node or pd.scope_node or cur_sc, frozenset(), depth + 1)

        def _walk_expr(expr: Any, cur_sc: AstNode | None, bnd: frozenset[str], depth: int = 0) -> None:
            nonlocal has_impure
            if expr is None or depth > 16:
                return
            if isinstance(expr, LiteralNode):
                return
            ekey = (id(expr), id(cur_sc) if cur_sc is not None else 0, bnd)
            if ekey in seen_expr_keys:
                return
            seen_expr_keys.add(ekey)

            if isinstance(expr, VarNode):
                nm = str(expr.name)
                if nm in bnd:
                    return
                if nm in _NON_PT_IMPURE_VARS:
                    has_impure = True
                    return
                if nm in static_ignore:
                    return
                p_def: ParamDef | None = None
                if doc is not None:
                    p_def = doc._lookup_param_in_scope(nm, cur_sc)
                if p_def is None:
                    for sc_f in scopes:
                        cand_p = sc_f.node_params.get(nm)
                        if isinstance(cand_p, ParamDef):
                            p_def = cand_p
                            break
                if p_def is not None:
                    _walk_pdef(p_def, cur_sc, depth + 1)
                else:
                    state_names.add(nm)
                return

            if isinstance(expr, CallNode):
                fn = expr.func
                if fn in _NON_PT_IMPURE_CALLS:
                    has_impure = True
                    return
                if fn == "Get":
                    if len(expr.args) == 1:
                        a0 = expr.args[0]
                        key_s: str | None = None
                        if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                            key_s = a0.value
                        elif isinstance(a0, VarNode):
                            if a0.name in bnd:
                                has_impure = True
                                return
                            key_s = a0.name
                        else:
                            _walk_expr(a0, cur_sc, bnd, depth + 1)
                            return
                        if key_s in _NON_PT_IMPURE_VARS:
                            has_impure = True
                            return
                        if key_s in static_ignore:
                            return
                        if doc is not None:
                            found = doc._find_attr_on_scope(key_s, cur_sc)
                            if isinstance(found, ParamDef):
                                _walk_pdef(found, cur_sc, depth + 1)
                                return
                            found_p = doc._lookup_param_in_scope(key_s, cur_sc)
                            if found_p is not None:
                                _walk_pdef(found_p, cur_sc, depth + 1)
                                return
                        state_names.add(key_s)
                        return
                    for a in expr.args:
                        _walk_expr(a, cur_sc, bnd, depth + 1)
                    return
                for a in expr.args:
                    _walk_expr(a, cur_sc, bnd, depth + 1)
                if doc is not None and fn in doc.functions and fn not in seen_fns:
                    seen_fns.add(fn)
                    try:
                        _walk_expr(doc.functions[fn].body, cur_sc, frozenset(doc.functions[fn].params), depth + 1)
                    finally:
                        seen_fns.discard(fn)
                return

            if isinstance(expr, UnaryOpNode):
                _walk_expr(expr.operand, cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, BinaryOpNode):
                _walk_expr(expr.left, cur_sc, bnd, depth + 1)
                _walk_expr(expr.right, cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, ConstantNode):
                _walk_expr(expr.inner, cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, ScopedExprNode):
                _walk_expr(expr.inner, expr.scope_node or cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, (ReturnStmt, AssignNode)):
                _walk_expr(expr.value, cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, DefStmt):
                for _dn, de in expr.declarations:
                    if de is not None:
                        _walk_expr(de, cur_sc, bnd, depth + 1)
                return
            if isinstance(expr, LocalFnStmt):
                _walk_expr(expr.fn_def.body, cur_sc, bnd | frozenset(expr.fn_def.params), depth + 1)
                return
            if isinstance(expr, IfBlockStmt):
                for cond, stmts in expr.branches:
                    _walk_expr(cond, cur_sc, bnd, depth + 1)
                    cur_b = set(bnd)
                    for st in stmts:
                        _walk_expr(st, cur_sc, frozenset(cur_b), depth + 1)
                        if isinstance(st, DefStmt):
                            cur_b.update(n for n, _ in st.declarations)
                cur_b = set(bnd)
                for st in expr.else_stmts:
                    _walk_expr(st, cur_sc, frozenset(cur_b), depth + 1)
                    if isinstance(st, DefStmt):
                        cur_b.update(n for n, _ in st.declarations)
                return
            if isinstance(expr, BlockExprNode):
                cur_b = set(bnd)
                for st in expr.stmts:
                    _walk_expr(st, cur_sc, frozenset(cur_b), depth + 1)
                    if isinstance(st, DefStmt):
                        cur_b.update(n for n, _ in st.declarations)
                return
            for attr in ("cond", "true_expr", "false_expr", "expr", "inner", "value"):
                ch = getattr(expr, attr, None)
                if ch is not None:
                    _walk_expr(ch, cur_sc, bnd, depth + 1)
            args = getattr(expr, "args", None)
            if isinstance(args, (list, tuple)):
                for a in args:
                    _walk_expr(a, cur_sc, bnd, depth + 1)

        if doc is not None:
            all_p = doc.params.all_params
            idx_pairs: list[tuple[int, ParamDef]] = []
            for sc in scopes:
                for ip in doc.params.param_indices_by_owner_id(id(sc)):
                    pc = all_p[ip]
                    if pc.keyword in attr_key_set:
                        idx_pairs.append((ip, pc))
            if len(idx_pairs) > 1:
                idx_pairs.sort(key=lambda item: item[0])
            for _ip, pc in idx_pairs:
                _walk_pdef(pc, pc.owner_node or phase_node or xdd_node, 0)

        for sc in scopes:
            for ak in attr_keys:
                for raw in (sc.attrs.get(ak), sc.node_params.get(ak)):
                    if isinstance(raw, ParamDef):
                        _walk_pdef(raw, sc, 0)
                    elif isinstance(raw, (list, tuple)):
                        for item in raw:
                            if isinstance(item, ParamDef):
                                _walk_pdef(item, sc, 0)
                            elif isinstance(item, (list, tuple)):
                                for sub_it in item:
                                    if isinstance(sub_it, ParamDef):
                                        _walk_pdef(sub_it, sc, 0)
                            elif isinstance(item, str) and item not in static_ignore:
                                state_names.add(item)

        if include_lam:
            lam_nodes: list[AstNode] = []
            seen_lams: set[int] = set()
            for sc in scopes:
                for ch in getattr(sc, "children", ()):
                    if type(ch).__name__ == "LamNode" and id(ch) not in seen_lams:
                        seen_lams.add(id(ch))
                        lam_nodes.append(ch)
            for lnode in lam_nodes:
                for ln in getattr(lnode, "lines", ()):
                    if isinstance(ln, dict):
                        vals = ln.values()
                    else:
                        vals = getattr(ln, "attrs", {}).values()
                    for lv in vals:
                        if isinstance(lv, ParamDef):
                            _walk_pdef(lv, lnode, 0)
                for lv in lnode.node_params.values():
                    if isinstance(lv, ParamDef):
                        _walk_pdef(lv, lnode, 0)
                for lv in lnode.attrs.values():
                    if isinstance(lv, ParamDef):
                        _walk_pdef(lv, lnode, 0)
                for lch in getattr(lnode, "children", ()):
                    for lv in lch.node_params.values():
                        if isinstance(lv, ParamDef):
                            _walk_pdef(lv, lch, 0)
                    for lv in lch.attrs.values():
                        if isinstance(lv, ParamDef):
                            _walk_pdef(lv, lch, 0)

        return tuple(pdefs_out), tuple(sorted(state_names)), has_impure

    _geom_keys = (
        "peak_calc_step",
        "x_calculation_step",
        "convolution_step",
        "peak_buffer_step",
        "peak_buffer_based_on",
        "peak_buffer_based_on_tol",
        "aberration_range_change_allowed",
        "hkl_I_d2Th_dL",
        "del_approx",
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "Rs",
        "Rp",
        "Radius",
        "extra_X_left",
        "extra_X_right",
        "start_X",
        "finish_X",
        "exclude",
    )
    _plan_keys = ("th2_offset", "scale_pks", "scale")

    geom_pdefs, geom_snames, geom_impure = _collect_bucket(_geom_keys, include_lam=True)
    plan_pdefs, plan_snames, plan_impure = _collect_bucket(_plan_keys, include_lam=False)

    res = (geom_pdefs, geom_snames, plan_pdefs, plan_snames, geom_impure, plan_impure)
    if phase_node is not None:
        phase_node._non_pt_idl_dep_cache_v2 = ((id(doc), id(xdd_node), n_doc_params), res)  # type: ignore[attr-defined]
    return res


def _collect_non_pt_idl_dep_names(
    doc: InpDocument | None,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
) -> tuple[str, ...]:
    gp, gs, pp, ps, gi, pi = _collect_non_pt_idl_deps(doc, phase_node, xdd_node)
    nms: set[str] = set(gs) | set(ps)
    for pd in (*gp, *pp):
        if pd.name:
            nms.add(pd.name)
    if gi or pi:
        nms.add("Yobs_dx_at")
    return tuple(sorted(nms))


def _param_or_attrs_reference_symbols(
    p: ParamDef,
    targets: set[str],
    doc: InpDocument,
    scope: AstNode | None,
) -> bool:
    if _expr_references_symbols(p.expr, targets, doc, scope):
        return True
    for attr_val in p.attrs.values():
        if _expr_references_symbols(getattr(attr_val, "expr", None), targets, doc, scope):
            return True
    return False


def _peak_buffer_based_on_uses_idl(
    doc: InpDocument | None,
    phase_node: AstNode | None,
    xdd_node: AstNode | None,
    idl_names: Sequence[str],
) -> bool:
    if doc is None or not idl_names:
        return False
    scope_chain: list[AstNode] = []
    for cand in (phase_node, xdd_node, doc.root):
        if cand is not None and all(cand is not s for s in scope_chain):
            scope_chain.append(cand)
    based_on_p: ParamDef | None = None
    for n in scope_chain:
        v = n.node_params.get("peak_buffer_based_on")
        if isinstance(v, ParamDef):
            based_on_p = v
            break
    if based_on_p is None:
        return False
    targets = {str(nm) for nm in idl_names} | {"hkl_I_d2Th_dL"}
    def_scope = based_on_p.owner_node or phase_node or xdd_node or doc.root
    return _param_or_attrs_reference_symbols(based_on_p, targets, doc, def_scope)


_CELL_VAR_NAMES = frozenset(
    {"a", "b", "c", "al", "be", "ga", "Lpa", "Lpb", "Lpc", "cell_volume", "A_star", "B_star", "C_star"}
)


def _site_templates_depend_on_cell(
    site_tmpls: Sequence[_SiteTemplate],
    doc: InpDocument,
    phase_node: AstNode | None,
) -> bool:
    targets = set(_CELL_VAR_NAMES)
    for st in site_tmpls:
        sc = st.site_node or phase_node
        for p in (st.x_p, st.y_p, st.z_p, st.fallback_beq_p, *st.adp_ps, *st.site_params):
            if p is not None and _param_or_attrs_reference_symbols(p, targets, doc, sc):
                return True
        for _sp, occ_raw in st.occupancies:
            if isinstance(occ_raw, ParamDef) and _param_or_attrs_reference_symbols(occ_raw, targets, doc, sc):
                return True
    return False


def _scope_has_hkl_dependence(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
    texture_names: set[str],
    *,
    include_wppm: bool,
    include_idl: bool = True,
) -> bool:
    _cache_attr = "_scope_hkl_dep_cache"
    _hkl_cache: dict[tuple[Any, ...], bool] | None = getattr(doc, _cache_attr, None)
    if _hkl_cache is None:
        _hkl_cache = {}
        try:
            setattr(doc, _cache_attr, _hkl_cache)
        except Exception:
            _hkl_cache = None
    _ckey = (
        tuple(id(n) for n in scope_chain),
        frozenset(texture_names),
        bool(include_wppm),
        bool(include_idl),
    )
    if _hkl_cache is not None and _ckey in _hkl_cache:
        return _hkl_cache[_ckey]

    idl_names: set[str] = set()
    if include_idl:
        for sc_n in scope_chain:
            for idl_nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                idl_names.add(str(idl_nm))
    targets = set(_HKL_RESERVED_NAMES) | set(texture_names) | idl_names
    if include_idl and idl_names:
        targets.add("hkl_I_d2Th_dL")
    targets_fs = frozenset(targets)
    n_all_params = len(doc.params.all_params)
    node_cache: dict[tuple[Any, ...], bool] | None = getattr(doc, "_scope_node_hkl_cache", None)
    if node_cache is None:
        node_cache = {}
        try:
            setattr(doc, "_scope_node_hkl_cache", node_cache)
        except Exception:
            node_cache = None
    _kw_set = (
        "lor_fwhm",
        "gauss_fwhm",
        "hat",
        "circles_conv",
        "one_on_x_conv",
        "exp_conv_const",
        "exp_limit",
        "user_defined_convolution",
        "modify_peak_eqn",
    )

    def _node_has_hkl(n: AstNode) -> bool:
        nkey = (id(n), targets_fs, bool(include_wppm), n_all_params)
        if node_cache is not None and nkey in node_cache:
            return node_cache[nkey]
        hit = False
        for ch in n.children:
            if isinstance(ch, PeakTypeNode):
                for p in ch.node_params.values():
                    if _param_or_attrs_reference_symbols(p, targets, doc, ch):
                        hit = True
                        break
                if hit:
                    break
            elif isinstance(ch, ConvNode):
                if ch.conv_kind == "WPPM_ft_conv" and not include_wppm:
                    continue
                for p in ch.node_params.values():
                    if _param_or_attrs_reference_symbols(p, targets, doc, ch):
                        hit = True
                        break
                if hit:
                    break
                for p in doc.params.params_by_owner(ch):
                    if _param_or_attrs_reference_symbols(p, targets, doc, ch):
                        hit = True
                        break
                if hit:
                    break
        if not hit:
            for p in doc.params.params_by_owner_id(id(n)):
                if p.keyword in _kw_set and _param_or_attrs_reference_symbols(p, targets, doc, p.owner_node):
                    hit = True
                    break
        if node_cache is not None:
            node_cache[nkey] = hit
        return hit

    res = any(_node_has_hkl(n) for n in scope_chain)
    if _hkl_cache is not None:
        _hkl_cache[_ckey] = res
    return res


def _wppm_has_angle_dependence(scope_chain: Sequence[AstNode], doc: InpDocument) -> bool:
    angle_targets = {"Th", "Xo", "2Th", "Peak_Calculation_Step"}
    for n in scope_chain:
        for ch in n.children:
            if isinstance(ch, ConvNode) and ch.conv_kind == "WPPM_ft_conv":
                for p in ch.node_params.values():
                    if _param_or_attrs_reference_symbols(p, angle_targets, doc, ch):
                        return True
                for p in doc.params.params_by_owner(ch):
                    if _param_or_attrs_reference_symbols(p, angle_targets, doc, ch):
                        return True
    return False


def _collect_phase_nodes(target_xdd: AstNode) -> list[AstNode]:
    phases: list[AstNode] = []
    for ch in target_xdd.children:
        if isinstance(ch, _PHASE_NODE_CLASSES):
            phases.append(ch)
        elif ch.node_type == "fit_obj":
            for sub in ch.children:
                if isinstance(sub, _PHASE_NODE_CLASSES):
                    phases.append(sub)
    return phases


def _rebin_pattern_linear_avg(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    sigma_orig: np.ndarray | None,
    *,
    dx_new: float,
    start_x: float | None = None,
    finish_x: float | None = None,
    rebin_start_at: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Rebin ``(x_orig, y_orig[, sigma_orig])`` via exact piecewise-linear integral averaging."""
    x_o = np.asarray(x_orig, dtype=np.float64)
    y_o = np.asarray(y_orig, dtype=np.float64)
    dx = float(dx_new)
    if x_o.size < 2 or dx <= 0.0:
        return x_o, y_o, sigma_orig

    if x_o[-1] < x_o[0]:
        x_o = x_o[::-1]
        y_o = y_o[::-1]
        if sigma_orig is not None:
            sigma_orig = sigma_orig[::-1]

    x_anchor = float(rebin_start_at) if rebin_start_at is not None else float(x_o[0])
    k_min = int(math.ceil((x_o[0] - x_anchor) / dx - 1e-12))
    k_max = int(math.floor((x_o[-1] - x_anchor) / dx + 1e-12))
    xk_all = x_anchor + np.arange(k_min, k_max + 1, dtype=np.float64) * dx

    # Drop boundary bins extending outside interior support (matches TOPAS V6 rebin_with_dx_of)
    valid = (xk_all >= x_o[0] + dx - 1e-12) & (xk_all <= x_o[-1] - 1.5 * dx + 1e-12)
    if start_x is not None:
        valid &= xk_all >= float(start_x) - 1e-12
    if finish_x is not None:
        valid &= xk_all <= float(finish_x) + 1e-12
    xk = xk_all[valid]
    if xk.size == 0:
        return x_o, y_o, sigma_orig

    # Exact antiderivative F(x) of the piecewise-linear interpolant
    dx_orig = np.diff(x_o)
    slopes = np.diff(y_o) / dx_orig
    F = np.zeros_like(y_o, dtype=np.float64)
    F[1:] = np.cumsum(0.5 * (y_o[:-1] + y_o[1:]) * dx_orig)

    def _eval_F(xq: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(x_o, xq, side="right") - 1, 0, x_o.size - 2)
        t = xq - x_o[idx]
        return F[idx] + y_o[idx] * t + 0.5 * slopes[idx] * t * t

    a = xk - 0.5 * dx
    b = xk + 0.5 * dx
    yk = (_eval_F(b) - _eval_F(a)) / dx

    sig_k: np.ndarray | None = None
    if sigma_orig is not None:
        s_o = np.asarray(sigma_orig, dtype=np.float64)
        var_o = s_o * s_o
        # Approximate rebinned variance by interpolating local variance / bin density
        if dx_orig.size >= 2:
            d0 = float(dx_orig[0])
            if d0 > 0.0 and float(np.min(dx_orig)) >= d0 * (1.0 - 1e-7) and float(np.max(dx_orig)) <= d0 * (1.0 + 1e-7):
                dx_local = d0
            else:
                dx_local = float(np.median(dx_orig))
        else:
            dx_local = float(dx_orig[0]) if dx_orig.size == 1 else dx
        scale_var = min(1.0, dx_local / dx)
        var_interp = np.interp(xk, x_o, var_o) * scale_var
        sig_k = np.sqrt(np.maximum(var_interp, 0.0))

    return xk, yk, sig_k


def _synthesize_yobs_eqn_grid(
    yobs_p: ParamDef | None,
    doc: InpDocument,
    *,
    scope_node: AstNode,
    state: Mapping[str, Any] | None,
    x_calc_step: float | None,
    lam_a: float,
    rs_mm: float,
    rp_mm: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    if yobs_p is None:
        dx = float(x_calc_step) if (x_calc_step is not None and x_calc_step > 0.0) else 0.02
        return np.arange(10.0, 90.0 + 0.5 * dx, dx, dtype=np.float64), None

    def _attr_val(name: str, default: float | None) -> float | None:
        att = yobs_p.attrs.get(name)
        if att is None or att.expr is None:
            return default
        ctx = _make_sim_eval_context(
            doc, scope_node=scope_node, state=state, lam_a=lam_a, rs_mm=rs_mm, rp_mm=rp_mm
        )
        return float(att.expr.eval_float(ctx))

    x_min = _attr_val("min", 10.0)
    x_max = _attr_val("max", 90.0)
    x_del = _attr_val("del", x_calc_step if (x_calc_step is not None and x_calc_step > 0.0) else 0.02)
    assert x_min is not None and x_max is not None and x_del is not None
    if x_del <= 0.0:
        x_del = 0.02
    n_pts = max(2, int(round((x_max - x_min) / x_del)) + 1)
    x_grid = x_min + np.arange(n_pts, dtype=np.float64) * x_del
    if x_grid[-1] > x_max + 0.5 * x_del:
        x_grid = x_grid[x_grid <= x_max + 0.5 * x_del]

    y_vals: np.ndarray | None = None
    if yobs_p.expr is not None:
        ctx = _make_sim_eval_context(
            doc,
            scope_node=scope_node,
            state=state,
            lam_a=lam_a,
            rs_mm=rs_mm,
            rp_mm=rp_mm,
            extra_reserved={"X1": float(x_min), "X2": float(x_max)},
            shared_eval_cache=True,
        )
        _vec_scalar_res = {
            k_r: v_r
            for k_r, v_r in ctx.reserved.items()
            if k_r not in ("X", "Xo", "2Th", "Th")
        }
        vec_res = eval_expr_vectorized(
            yobs_p.expr,
            doc,
            scope_node=scope_node,
            state=state,
            array_vars={
                "X": x_grid,
                "Xo": x_grid,
                "2Th": x_grid,
                "Th": np.radians(0.5 * x_grid),
            },
            scalar_reserved=_vec_scalar_res,
            callbacks=ctx.callbacks,
            eval_cache=ctx.constants_cache,
        )
        if vec_res is not None:
            y_vals = np.ascontiguousarray(vec_res, dtype=np.float64)
        else:
            y_vals = np.empty_like(x_grid, dtype=np.float64)
            for idx, xv in enumerate(x_grid):
                xf = float(xv)
                ctx.reserved["X"] = xf
                ctx.reserved["Xo"] = xf
                ctx.reserved["2Th"] = xf
                ctx.reserved["Th"] = math.radians(0.5 * xf)
                y_vals[idx] = float(yobs_p.expr.eval_float(ctx))

    return x_grid, y_vals


def _count_refined_params_for_xdd(
    doc: InpDocument,
    target_xdd: AstNode,
    *,
    phases: Sequence[PhaseContext] = (),
) -> int:
    if target_xdd is doc.root or len(doc.xdds) <= 1:
        scoped = list(doc.params.refined_params())
    else:
        sub_ids = {id(n) for n in target_xdd.iter_subtree()}
        scoped = [
            p
            for p in doc.params.refined_params()
            if p.owner_node is not None and id(p.owner_node) in sub_ids
        ]
        top_refined = [
            p
            for p in doc.params.refined_params()
            if p.owner_node is doc.root and p.name
        ]
        if top_refined:
            sub_params = [
                p
                for p in doc.params.all_params
                if p.owner_node is not None and id(p.owner_node) in sub_ids
            ]
            top_names = {tp.name for tp in top_refined}
            found_top: set[str] = set()
            seen_nodes: set[tuple[int, int]] = set()

            def _collect_syms(expr: ExprNode | None, scope: AstNode | None) -> None:
                if expr is None or len(found_top) == len(top_names):
                    return
                if isinstance(expr, VarNode):
                    if expr.name in top_names:
                        found_top.add(expr.name)
                    pdef = doc._lookup_param_in_scope(expr.name, scope)
                    if pdef is not None and pdef.expr is not None:
                        p_sc = pdef.owner_node or scope
                        key = (id(pdef), id(p_sc) if p_sc is not None else 0)
                        if key not in seen_nodes:
                            seen_nodes.add(key)
                            _collect_syms(pdef.expr, p_sc)
                    return
                if isinstance(expr, CallNode):
                    if expr.func == "Get" and expr.args:
                        arg0 = expr.args[0]
                        key_s = (
                            arg0.name
                            if isinstance(arg0, VarNode)
                            else (arg0.value if isinstance(arg0, LiteralNode) and isinstance(arg0.value, str) else None)
                        )
                        if key_s is not None:
                            if key_s in top_names:
                                found_top.add(key_s)
                            found = doc._lookup_param_in_scope(key_s, scope)
                            if found is None:
                                found = doc._find_attr_on_scope(key_s, scope)
                            if isinstance(found, ParamDef) and found.expr is not None:
                                f_sc = found.owner_node or found.scope_node or scope
                                key = (id(found), id(f_sc) if f_sc is not None else 0)
                                if key not in seen_nodes:
                                    seen_nodes.add(key)
                                    _collect_syms(found.expr, f_sc)
                    for a in expr.args:
                        if isinstance(a, ExprNode):
                            _collect_syms(a, scope)
                    if expr.func in doc.functions:
                        ufn = doc.functions[expr.func]
                        ukey = (id(ufn), 0)
                        if ukey not in seen_nodes:
                            seen_nodes.add(ukey)
                            _collect_syms(ufn.body, scope)
                    return
                if isinstance(expr, BinaryOpNode):
                    _collect_syms(expr.left, scope)
                    _collect_syms(expr.right, scope)
                    return
                if isinstance(expr, UnaryOpNode):
                    _collect_syms(expr.operand, scope)
                    return
                if isinstance(expr, ConstantNode):
                    _collect_syms(expr.inner, scope)
                    return
                if isinstance(expr, ScopedExprNode):
                    _collect_syms(expr.inner, expr.scope_node or scope)
                    return
                if isinstance(expr, (ReturnStmt, AssignNode)):
                    _collect_syms(expr.value, scope)
                    return
                if isinstance(expr, DefStmt):
                    for _n, e in expr.declarations:
                        _collect_syms(e, scope)
                    return
                if isinstance(expr, BlockExprNode):
                    for st in expr.stmts:
                        _collect_syms(st, scope)
                    return
                if isinstance(expr, LocalFnStmt):
                    _collect_syms(expr.fn_def.body, scope)
                    return
                if isinstance(expr, IfBlockStmt):
                    for cond, stmts in expr.branches:
                        _collect_syms(cond, scope)
                        for st in stmts:
                            _collect_syms(st, scope)
                    for st in expr.else_stmts:
                        _collect_syms(st, scope)
                    return
                for attr in ("cond", "true_expr", "false_expr", "expr", "inner", "value"):
                    ch = getattr(expr, attr, None)
                    if isinstance(ch, ExprNode):
                        _collect_syms(ch, scope)
                args = getattr(expr, "args", None)
                if isinstance(args, (list, tuple)):
                    for a in args:
                        if isinstance(a, ExprNode):
                            _collect_syms(a, scope)

            for sp in sub_params:
                if len(found_top) == len(top_names):
                    break
                _collect_syms(sp.expr, sp.owner_node)
                for attr_val in sp.attrs.values():
                    _collect_syms(getattr(attr_val, "expr", None), sp.owner_node)
            for tp in top_refined:
                if tp.name in found_top:
                    scoped.append(tp)
    refined_names = {p.name for p in scoped if p.name}
    count = len(scoped)
    for ph in phases:
        if ph.spherical_harmonics is not None:
            for gp in ph.spherical_harmonics.generated_params:
                if gp.get("is_refined"):
                    pname = gp.get("param_name")
                    if not pname or pname not in refined_names:
                        count += 1
                        if pname:
                            refined_names.add(pname)
    return count


def _compute_fit_weights(
    y_obs: np.ndarray,
    y_calc: np.ndarray,
    sigma: np.ndarray | None,
    x_vals: np.ndarray,
    x_min: float,
    x_max: float,
    *,
    is_xye: bool,
    weighting_param: ParamDef | None,
    doc: InpDocument | None,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None,
    lam_a: float,
) -> np.ndarray:
    if weighting_param is not None:
        if weighting_param.expr is None or doc is None:
            return np.full_like(y_obs, float(weighting_param.initial_value), dtype=np.float64)
        sc_w = weighting_param.owner_node or scope_node
        x_arr = np.asarray(x_vals, dtype=np.float64)
        sig_arr = np.asarray(sigma, dtype=np.float64) if sigma is not None else np.ones_like(y_obs, dtype=np.float64)
        st_w = dict(state) if state is not None else {}
        id_w = {
            p.id: float(p.initial_value)
            for p in doc.params.all_params
            if p.expr is None
        }
        for p in doc.params.all_params:
            if p.expr is None and p.name and p.name in st_w and not p.is_local:
                try:
                    id_w[p.id] = float(st_w[p.name])
                except (TypeError, ValueError):
                    pass
        res_w: dict[str, float] = {"X1": float(x_min), "X2": float(x_max)}
        if lam_a > 0.0:
            res_w["Lam"] = float(lam_a)
        for k_s, v_s in st_w.items():
            if isinstance(v_s, (int, float)) and not isinstance(v_s, bool) and k_s not in ("X", "Xo", "2Th", "Th", "Yobs", "Ycalc", "SigmaYobs"):
                res_w[k_s] = float(v_s)
        vec_w = eval_expr_vectorized(
            weighting_param.expr,
            doc,
            scope_node=sc_w,
            state=id_w,
            array_vars={
                "X": x_arr,
                "Xo": x_arr,
                "2Th": x_arr,
                "Th": np.radians(0.5 * x_arr),
                "Yobs": np.asarray(y_obs, dtype=np.float64),
                "Ycalc": np.asarray(y_calc, dtype=np.float64),
                "SigmaYobs": sig_arr,
            },
            scalar_reserved=res_w,
        )
        if vec_w is not None:
            w_arr = np.asarray(vec_w, dtype=np.float64)
            if w_arr.shape == y_obs.shape and np.all(np.isfinite(w_arr)):
                return w_arr
        w = np.empty_like(y_obs, dtype=np.float64)
        ctx = _make_sim_eval_context(
            doc,
            scope_node=sc_w,
            state=state,
            lam_a=lam_a,
            extra_reserved={"X1": float(x_min), "X2": float(x_max)},
            shared_eval_cache=True,
        )
        for idx in range(y_obs.size):
            xf = float(x_vals[idx])
            ctx.reserved["X"] = xf
            ctx.reserved["Xo"] = xf
            ctx.reserved["2Th"] = xf
            ctx.reserved["Th"] = math.radians(0.5 * xf)
            ctx.reserved["Yobs"] = float(y_obs[idx])
            ctx.reserved["Ycalc"] = float(y_calc[idx])
            ctx.reserved["SigmaYobs"] = float(sigma[idx]) if sigma is not None else 1.0
            w[idx] = float(weighting_param.expr.eval_float(ctx))
        return w

    if is_xye and sigma is not None:
        safe_s = np.where(sigma > 0.0, sigma, 1.0)
        return np.where(sigma > 0.0, 1.0 / (safe_s * safe_s), 1.0)
    return np.where(y_obs > 0.0, 1.0 / np.maximum(y_obs, 1.0), 1.0)


def _compute_fit_statistics(
    y_obs: np.ndarray,
    y_calc: np.ndarray,
    weights: np.ndarray,
    n_refined: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    n_pts = int(y_obs.size)
    if n_pts == 0:
        return None, None, None, None
    denom_w = float(np.sum(weights * (y_obs * y_obs)))
    numer_w = float(np.sum(weights * ((y_obs - y_calc) ** 2)))
    sum_y_obs = float(np.sum(y_obs))
    sum_abs_diff = float(np.sum(np.abs(y_obs - y_calc)))

    r_wp = 100.0 * math.sqrt(numer_w / denom_w) if denom_w > 0.0 else None
    r_p = 100.0 * sum_abs_diff / sum_y_obs if abs(sum_y_obs) > 0.0 else None

    dof = n_pts - int(n_refined)
    if denom_w > 0.0 and dof > 0:
        r_exp = 100.0 * math.sqrt(float(dof) / denom_w)
    else:
        r_exp = None
    gof = (r_wp / r_exp) if (r_wp is not None and r_exp is not None and r_exp > 0.0) else None
    return r_wp, r_p, r_exp, gof


# ---------------------------------------------------------------------------
# PatternSimulator
# ---------------------------------------------------------------------------


def _project_emission_for_reflection(
    em: EmissionProfile,
    th2_0: float,
    d_val: float | None,
    phase_ctx: PhaseContext,
    lam_ref: float,
) -> EmissionComponent2Th:
    """Project emission lines cleanly even in non-Bragg TOF/EDXRD mode where Lam=0."""
    if (
        phase_ctx.phase_kind == "xo_Is"
        or phase_ctx.pk_xo_param is not None
        or lam_ref <= 0.0
        or d_val is None
        or d_val <= 0.0
    ):
        if not em.no_th_dependence and em.effective_wavelength() == 0.0:
            lo_arr = np.array([ln.lo for ln in em.lines], dtype=np.float64)
            la_arr = np.array([ln.la for ln in em.lines], dtype=np.float64)
            return EmissionComponent2Th(
                two_theta_deg=th2_0 + lo_arr,
                weights=la_arr,
                fwhm_lor_deg=np.zeros_like(lo_arr),
                fwhm_gauss_deg=np.zeros_like(lo_arr),
                wavelengths_a=lo_arr,
            )
        return em.project_two_theta(th2_0)
    return em.project_d_spacing(d_val)


class PatternSimulator:
    """Unified forward diffraction pattern simulator across M1, M2, and M3.1-M3.4."""

    def __init__(
        self,
        *,
        use_peak_buffer: bool | None = None,
        default_xdd_context: XddContext | None = None,
        data_reg: DataRegistry | None = None,
    ) -> None:
        self.use_peak_buffer = use_peak_buffer
        self.xdd_context = default_xdd_context
        self.data_reg = data_reg

    @classmethod
    def from_inp(
        cls,
        doc: InpDocument,
        xdd_node: AstNode | None = None,
        *,
        base_dir: Path | str | None = None,
        state: Mapping[str, Any] | None = None,
        data_reg: DataRegistry | None = None,
        use_peak_buffer: bool | None = None,
    ) -> PatternSimulator:
        """Construct a ``PatternSimulator`` pre-bound to an ``XddContext`` parsed from ``doc``."""
        reg = data_reg if data_reg is not None else get_default_registry()
        xdd_ctx = XddContext.from_ast(
            doc,
            xdd_node=xdd_node,
            base_dir=base_dir,
            state=state,
            data_reg=reg,
            use_peak_buffer=use_peak_buffer,
        )
        return cls(
            use_peak_buffer=use_peak_buffer,
            default_xdd_context=xdd_ctx,
            data_reg=reg,
        )

    def evaluate_phase(
        self,
        phase_ctx: PhaseContext,
        x_grid: np.ndarray | Sequence[float],
        hkls: HklTable | None = None,
        f2: np.ndarray | None = None,
        *,
        callbacks: Mapping[str, Callable[..., Any]] | None = None,
        hkl_th2_bounds: tuple[float, float] | None = None,
        idl_line_buffer_cache: dict[Any, Any] | None = None,
        idl_line_buffer_key: Any = None,
        collect_peaks: bool = True,
    ) -> PhaseProfile:
        """Evaluate a single phase across ``x_grid`` returning ``PhaseProfile``."""
        x_eval_in = np.asarray(x_grid, dtype=np.float64)
        if not x_eval_in.flags.writeable:
            _eg_hit = _EVAL_GRID_CACHE.get(id(x_eval_in))
            if _eg_hit is not None and _eg_hit[0] is x_eval_in:
                x_eval, x_sort_idx, x_min, x_max, grid_dx = _eg_hit[0], None, _eg_hit[1], _eg_hit[2], _eg_hit[3]
            else:
                if x_eval_in.ndim != 1 or x_eval_in.size == 0:
                    raise ValueError("x_grid must be a non-empty 1D array.")
                if not np.all(np.isfinite(x_eval_in)):
                    raise ValueError("x_grid must contain only finite values.")
                x_eval, x_sort_idx, x_min, x_max, grid_dx = _eval_grid_sort_and_dx(x_eval_in)
        else:
            if x_eval_in.ndim != 1 or x_eval_in.size == 0:
                raise ValueError("x_grid must be a non-empty 1D array.")
            if not np.all(np.isfinite(x_eval_in)):
                raise ValueError("x_grid must contain only finite values.")
            x_eval, x_sort_idx, x_min, x_max, grid_dx = _eval_grid_sort_and_dx(x_eval_in)

        doc = phase_ctx.doc
        phase_node = phase_ctx.phase_node
        xdd_node = phase_ctx.xdd_node
        base_state = dict(phase_ctx.state)

        # Resolve EmissionProfile and reference wavelength
        em = phase_ctx.emission
        if em is None:
            lam_seed = float(phase_ctx.wavelength) if phase_ctx.wavelength is not None else _DEFAULT_LAM_A
            em = EmissionProfile.from_lines([(1.0, lam_seed, 0.001)])
        lam_ref = float(phase_ctx.wavelength) if phase_ctx.wavelength is not None else em.effective_wavelength()

        # Effective 2-theta inclusion bounds (with extra_X_left/right and wing margin)
        if hkl_th2_bounds is not None:
            bound_lo, bound_hi = float(hkl_th2_bounds[0]), float(hkl_th2_bounds[1])
        else:
            bound_lo = x_min - float(phase_ctx.extra_x_left)
            bound_hi = x_max + float(phase_ctx.extra_x_right)
        is_explicit_phase = (
            phase_ctx.phase_kind in ("d_Is", "xo_Is")
            or (phase_ctx.phase_kind == "hkl_Is" and bool(phase_ctx.explicit_peaks))
        )
        if is_explicit_phase:
            eff_lo = -math.inf
            eff_hi = math.inf
        elif phase_ctx.pk_xo_param is not None:
            eff_lo = bound_lo
            eff_hi = bound_hi
        else:
            eff_lo = max(0.0, bound_lo - 1.0)
            eff_hi = min(179.999, bound_hi)

        if phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is":
            d_min_req, d_max_req = _resolve_pk_xo_d_bounds(
                phase_ctx, bound_lo, bound_hi, base_state, lam_ref, callbacks
            )
        else:
            d_max_req = None

            # Minimum d-spacing required for reflections inside bound_hi (and min emission wavelength)
            hi_for_d = min(179.999, bound_hi)
            min_lo_a = min(ln.lo for ln in em.lines) if em.lines else lam_ref
            if hi_for_d >= 179.9:
                d_min_req = 0.5 * min_lo_a * 0.999
            else:
                sin_hi = math.sin(math.radians(0.5 * hi_for_d))
                d_min_req = (0.5 * min_lo_a / max(sin_hi, 1e-6)) * 0.98

        # Prepare reflection list: (h, k, l, mult, d_spacing, th2_0_unshifted, base_intensity)
        used_hkls: HklTable | None = hkls
        used_f2: np.ndarray | None = f2
        refl_records: list[tuple[int | None, int | None, int | None, int, float | None, float, float, float]] = []
        _vec_recs_ok = False
        _rec_h_a: np.ndarray | None = None
        _rec_k_a: np.ndarray | None = None
        _rec_l_a: np.ndarray | None = None
        _rec_d_a: np.ndarray | None = None
        _rec_th2_a: np.ndarray | None = None
        _rec_base_i_a: np.ndarray | None = None
        _idl_arr_all: np.ndarray | None = None
        _off_arr_all: np.ndarray | None = None

        if phase_ctx.phase_kind == "str":
            if used_hkls is None:
                if phase_ctx.sg is None or phase_ctx.cell is None:
                    raise ValueError("str phase requires SpaceGroup and UnitCell.")
                if phase_ctx.mag_sg is not None:
                    from crystra.modules.magnetic import generate_magnetic_hkls

                    phase_mag_only = bool(
                        phase_ctx.phase_node is not None
                        and (
                            phase_ctx.phase_node.attrs.get("mag_only")
                            or "mag_only" in phase_ctx.phase_node.node_params
                        )
                    )
                    used_hkls = generate_magnetic_hkls(
                        phase_ctx.mag_sg,
                        phase_ctx.cell,
                        d_min=max(d_min_req, 1e-4),
                        d_max=d_max_req,
                        merge_friedel=phase_ctx.merge_friedel,
                        omit_hkls=phase_ctx.omit_hkls or None,
                        mag_only=phase_mag_only,
                    )
                else:
                    used_hkls = generate_hkls(
                        phase_ctx.sg,
                        phase_ctx.cell,
                        d_min=max(d_min_req, 1e-4),
                        d_max=d_max_req,
                        merge_friedel=phase_ctx.merge_friedel,
                        omit_hkls=phase_ctx.omit_hkls or None,
                    )
            if used_f2 is None:
                if phase_ctx.sg is None or phase_ctx.cell is None:
                    raise ValueError("str phase requires SpaceGroup and UnitCell to compute F2.")
                energies_ev = _compute_hkl_energies_ev(phase_ctx, used_hkls, base_state, lam_ref, callbacks)
                if phase_ctx.mag_sg is not None and phase_ctx.phase_node is not None:
                    from crystra.modules.magnetic import MagneticScatteringEngine

                    sf_res, _mag_spec, _f2_n, _f2_m = MagneticScatteringEngine(
                        self.data_reg
                    ).compute_phase_structure_factors(
                        used_hkls,
                        phase_ctx,
                        doc,
                        phase_ctx.phase_node,
                        extra_state=base_state,
                        energies_ev=energies_ev,
                    )
                else:
                    sf_res = compute_structure_factors(
                        used_hkls,
                        phase_ctx.sites,
                        phase_ctx.cell,
                        phase_ctx.sg,
                        radiation=phase_ctx.radiation,
                        wavelength=(lam_ref if lam_ref > 0.0 else None),
                        data_reg=self.data_reg,
                        flack=phase_ctx.flack,
                        scale_occ=phase_ctx.scale_occ,
                        no_f11=phase_ctx.no_f11,
                        nine_param=phase_ctx.nine_param,
                        use_tube_dispersion=phase_ctx.use_tube_dispersion,
                        energies_ev=energies_ev,
                        atom_overrides=phase_ctx.atom_overrides,
                        ignore_friedel_differences=phase_ctx.ignore_friedel_differences,
                        site_tol=phase_ctx.site_tol,
                    )
                used_f2 = sf_res.F2
            else:
                used_f2 = np.asarray(used_f2, dtype=np.float64)
                if used_f2.ndim != 1 or used_f2.shape[0] != len(used_hkls):
                    raise ValueError(
                        f"f2 must be a 1D array matching hkls length ({len(used_hkls)}), got shape {used_f2.shape}."
                    )

            # Fast path: reuse cached IDL reflection-grouping plan when only PeakType/Convolutions changed.
            _vec_plan_key_cur: tuple[Any, ...] | None = None
            _vec_geom_key_cur: tuple[Any, ...] | None = None
            _cb_ok_vp = (not callbacks) or (len(callbacks) == 1 and "Yobs_dx_at" in callbacks)
            _no_scale_x_vp = not (phase_ctx.corr_spec is not None and phase_ctx.corr_spec.scale_phase_x_params)
            if (
                idl_line_buffer_cache is not None
                and idl_line_buffer_key is not None
                and not collect_peaks
                and _cb_ok_vp
                and _no_scale_x_vp
                and x_sort_idx is None
                and phase_ctx.phase_kind == "str"
                and phase_ctx.march_dollase is None
                and phase_ctx.spherical_harmonics is None
                and phase_ctx.pk_xo_param is None
                and used_hkls is not None
                and used_f2 is not None
            ):
                _base_pt_vp = phase_ctx.peak_type
                _fpa_sp_vp = phase_ctx.fpa_spec
                _eff_pk_vp: float | None = phase_ctx.peak_calc_step
                if _eff_pk_vp is None and _base_pt_vp is not None and _base_pt_vp.x_calculation_step is not None:
                    _eff_pk_vp = _base_pt_vp.effective_peak_calculation_step(grid_dx)
                if _eff_pk_vp is None and doc is None and _fpa_sp_vp is not None:
                    _eff_pk_vp = _fpa_sp_vp.peak_calc_step
                if _eff_pk_vp is None or _eff_pk_vp <= 0.0:
                    _cs_vp = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
                    _eff_pk_vp = grid_dx / _cs_vp
                _cell_vp = phase_ctx.cell
                _cell_sig_vp = (
                    (_cell_vp.a, _cell_vp.b, _cell_vp.c, _cell_vp.al, _cell_vp.be, _cell_vp.ga)
                    if _cell_vp is not None
                    else None
                )
                _em_sig_vp = tuple((float(ln.la), float(ln.lo), float(ln.lh), float(ln.lg)) for ln in em.lines)
                (
                    _geom_pdefs_vp,
                    _geom_snames_vp,
                    _plan_pdefs_vp,
                    _plan_snames_vp,
                    _geom_imp_vp,
                    _plan_imp_vp,
                ) = _collect_non_pt_idl_deps(doc, phase_node, xdd_node)
                _extra_plan_pdefs_vp: tuple[ParamDef, ...] = ()
                if phase_ctx.corr_spec is not None and (
                    phase_ctx.corr_spec.th2_offset_params or phase_ctx.corr_spec.scale_pks_params
                ):
                    _seen_pp_ids_vp = {id(pd) for pd in _plan_pdefs_vp}
                    _extra_pp_l: list[ParamDef] = []
                    for _cpd in (
                        *phase_ctx.corr_spec.th2_offset_params,
                        *phase_ctx.corr_spec.scale_pks_params,
                    ):
                        if _cpd.expr is None and id(_cpd) not in _seen_pp_ids_vp:
                            _seen_pp_ids_vp.add(id(_cpd))
                            _extra_pp_l.append(_cpd)
                        elif _cpd.expr is not None and phase_node is None:
                            if doc is not None:
                                _vol_c, _imp_c = doc.collect_expr_volatile_deps(_cpd.expr, _cpd.owner_node or xdd_node)
                                if _imp_c or "Yobs_dx_at" in _vol_c:
                                    _plan_imp_vp = True
                    if _extra_pp_l:
                        _extra_plan_pdefs_vp = tuple(_extra_pp_l)

                _globals_map_vp = doc.params.globals_by_name if doc is not None else None
                _vec_geom_key_cur = None
                _vec_plan_key_cur = None
                if not _geom_imp_vp:
                    _geom_pdef_vals_vp = tuple(
                        base_state[pd.name]
                        if (
                            base_state
                            and pd.name
                            and pd.name in base_state
                            and (not pd.is_local or _globals_map_vp is None or pd.name not in _globals_map_vp)
                        )
                        else float(pd.initial_value)
                        for pd in _geom_pdefs_vp
                    )
                    _geom_state_vals_vp = tuple(base_state.get(nm) for nm in _geom_snames_vp)
                    _geom_dep_vals_vp = (_geom_pdef_vals_vp, _geom_state_vals_vp)
                    _f2_ends_vp = (float(used_f2[0]), float(used_f2[-1])) if used_f2.size > 0 else ()
                    _vec_geom_key_cur = (
                        id(doc),
                        id(used_hkls),
                        float(lam_ref),
                        _cell_sig_vp,
                        id(x_eval),
                        int(x_eval.size),
                        float(x_min),
                        float(x_max),
                        float(grid_dx),
                        float(eff_lo),
                        float(eff_hi),
                        float(_eff_pk_vp),
                        float(phase_ctx.rs_mm),
                        float(phase_ctx.rp_mm),
                        float(phase_ctx.extra_x_left),
                        float(phase_ctx.extra_x_right),
                        _em_sig_vp,
                        _fpa_sp_vp.peak_buffer_step if _fpa_sp_vp is not None else None,
                        _base_pt_vp.peak_buffer_step if _base_pt_vp is not None else None,
                        _fpa_sp_vp.aberration_range_change_allowed if _fpa_sp_vp is not None else None,
                        _fpa_sp_vp.peak_buffer_based_on if _fpa_sp_vp is not None else None,
                        _fpa_sp_vp.peak_buffer_based_on_tol if _fpa_sp_vp is not None else None,
                        _base_pt_vp.kind if _base_pt_vp is not None else None,
                        bool(_base_pt_vp.numerical_area) if _base_pt_vp is not None else False,
                        len(_fpa_sp_vp.ops) if _fpa_sp_vp is not None else 0,
                        bool(phase_ctx.has_hkl_dependent_profile),
                        bool(phase_ctx.wppm_ops),
                        bool(phase_ctx.has_hkl_dependent_wppm),
                        bool(getattr(phase_ctx, "_has_angle_dependent_wppm", False)),
                        bool(em.absorption_edge is not None),
                        _geom_dep_vals_vp,
                    )
                    if not _plan_imp_vp:
                        _all_plan_pdefs_vp = (
                            (*_plan_pdefs_vp, *_extra_plan_pdefs_vp)
                            if _extra_plan_pdefs_vp
                            else _plan_pdefs_vp
                        )
                        _plan_pdef_vals_vp = tuple(
                            base_state[pd.name]
                            if (
                                base_state
                                and pd.name
                                and pd.name in base_state
                                and (not pd.is_local or _globals_map_vp is None or pd.name not in _globals_map_vp)
                            )
                            else float(pd.initial_value)
                            for pd in _all_plan_pdefs_vp
                        )
                        _plan_state_vals_vp = tuple(base_state.get(nm) for nm in _plan_snames_vp)
                        _vec_plan_key_cur = (
                            id(doc),
                            id(used_hkls),
                            int(used_f2.size),
                            _f2_ends_vp,
                            float(phase_ctx.scale),
                            float(lam_ref),
                            _cell_sig_vp,
                            id(x_eval),
                            int(x_eval.size),
                            float(x_min),
                            float(x_max),
                            float(grid_dx),
                            float(eff_lo),
                            float(eff_hi),
                            float(_eff_pk_vp),
                            float(phase_ctx.rs_mm),
                            float(phase_ctx.rp_mm),
                            float(phase_ctx.extra_x_left),
                            float(phase_ctx.extra_x_right),
                            _em_sig_vp,
                            _fpa_sp_vp.peak_buffer_step if _fpa_sp_vp is not None else None,
                            _base_pt_vp.peak_buffer_step if _base_pt_vp is not None else None,
                            _fpa_sp_vp.aberration_range_change_allowed if _fpa_sp_vp is not None else None,
                            _fpa_sp_vp.peak_buffer_based_on if _fpa_sp_vp is not None else None,
                            _fpa_sp_vp.peak_buffer_based_on_tol if _fpa_sp_vp is not None else None,
                            _geom_dep_vals_vp,
                            _plan_pdef_vals_vp,
                            _plan_state_vals_vp,
                        )
                _plan_cache_vp = getattr(self, "_vec_idl_plan_cache", None)
                _plan_hit = (
                    _plan_cache_vp.get((id(idl_line_buffer_cache), id(doc)))
                    if (_plan_cache_vp is not None and _vec_plan_key_cur is not None)
                    else None
                )
                if (
                    _plan_hit is not None
                    and _plan_hit[0] == _vec_plan_key_cur
                    and not _has_dynamic_peak_calc_step(phase_ctx)
                    and (used_f2 is _plan_hit[8] or np.array_equal(used_f2, _plan_hit[8]))
                ):
                    from crystra.physics._native_bridge import get_native_physics as _get_native_physics_vp
                    _phys_vp = _get_native_physics_vp()
                    if _phys_vp is not None:
                        (
                            _pl_key,
                            _pl_bstep,
                            _pl_bnames,
                            _pl_hw,
                            _pl_geom,
                            _pl_uniq_qs,
                            _pl_queues,
                            _pl_pb_sample,
                            _pl_f2_arr,
                        ) = _plan_hit
                        _idl_buf_ckey_vp = ("idl", idl_line_buffer_key, round(_pl_bstep, 12), _pl_bnames)
                        _idl_bufs_vp = idl_line_buffer_cache.get(_idl_buf_ckey_vp)
                        _hw_ok_vp = False
                        if isinstance(_idl_bufs_vp, dict) and _idl_bufs_vp:
                            if hasattr(idl_line_buffer_cache, "move_to_end"):
                                idl_line_buffer_cache.move_to_end(_idl_buf_ckey_vp)
                            _hw_ok_vp = float(next(iter(_idl_bufs_vp.values()))[0].half_window_deg) == _pl_hw
                            if _hw_ok_vp:
                                _missing_qs_vp = [_q_vp for _q_vp in _pl_uniq_qs if _q_vp not in _idl_bufs_vp]
                                if _missing_qs_vp:
                                    _geom_vp = list(_pl_geom)
                                    for _q_vp in _missing_qs_vp:
                                        _idl_val_vp = _q_vp * _pl_bstep
                                        _idl_bufs_vp[_q_vp] = _build_line_peak_buffers(
                                            em=em,
                                            phase_ctx=phase_ctx,
                                            fpa_spec=_fpa_sp_vp,
                                            base_pt=_base_pt_vp,
                                            eff_pk_step=float(_eff_pk_vp),
                                            grid_dx=grid_dx,
                                            lam_ref=lam_ref,
                                            base_state=base_state,
                                            extra_state={_nm: _idl_val_vp for _nm in _pl_bnames},
                                            ignore_based_on=True,
                                            x_min_grid=x_min,
                                            x_max_grid=x_max,
                                            geom_cache=_geom_vp,
                                            template_buffers=_pl_pb_sample,
                                        )
                        else:
                            _bound_pt_vp = phase_ctx._bound_peak_type
                            _bound_conv_vp = phase_ctx._bound_conv
                            _hw_cur_vp = _compute_pb_half_window_deg(
                                em=em,
                                base_pt=_base_pt_vp,
                                bound_pt=_bound_pt_vp,
                                bound_conv=_bound_conv_vp,
                                fpa_spec=_fpa_sp_vp,
                                rs_mm=phase_ctx.rs_mm,
                                has_hkl_dependent_profile=phase_ctx.has_hkl_dependent_profile,
                                eff_pk_step=float(_eff_pk_vp),
                                lam_ref=lam_ref,
                                x_min_grid=x_min,
                                x_max_grid=x_max,
                                base_state=base_state,
                                doc=doc,
                                phase_node=phase_node,
                                xdd_node=xdd_node,
                            )
                            if float(_hw_cur_vp) == _pl_hw:
                                _hw_ok_vp = True
                                _idl_bufs_vp = {}
                                _geom_vp = list(_pl_geom)
                                for _q_vp in _pl_uniq_qs:
                                    _idl_val_vp = _q_vp * _pl_bstep
                                    _idl_bufs_vp[_q_vp] = _build_line_peak_buffers(
                                        em=em,
                                        phase_ctx=phase_ctx,
                                        fpa_spec=_fpa_sp_vp,
                                        base_pt=_base_pt_vp,
                                        eff_pk_step=float(_eff_pk_vp),
                                        grid_dx=grid_dx,
                                        lam_ref=lam_ref,
                                        base_state=base_state,
                                        extra_state={_nm: _idl_val_vp for _nm in _pl_bnames},
                                        ignore_based_on=True,
                                        x_min_grid=x_min,
                                        x_max_grid=x_max,
                                        geom_cache=_geom_vp,
                                        template_buffers=_pl_pb_sample,
                                    )
                                idl_line_buffer_cache[_idl_buf_ckey_vp] = _idl_bufs_vp
                                if hasattr(idl_line_buffer_cache, "popitem") and len(idl_line_buffer_cache) > 32:
                                    idl_line_buffer_cache.popitem(last=False)
                        if _hw_ok_vp and isinstance(_idl_bufs_vp, dict) and len(_pl_queues) >= 2:
                            _pairs_vp: list[tuple[PeakBuffer, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                            _meta_vp: dict[int, tuple[PeakBuffer, int, dict[str, float]]] = {}
                            for (_q_vp, _kl_vp), _atup_vp in _pl_queues.items():
                                _pb_vp = _idl_bufs_vp[_q_vp][_kl_vp]
                                _pairs_vp.append((_pb_vp, *_atup_vp))
                                _meta_vp[id(_pb_vp)] = (
                                    _pb_vp,
                                    _kl_vp,
                                    {_nm: _q_vp * _pl_bstep for _nm in _pl_bnames},
                                )
                            from crystra.physics._native_bridge import (
                                populate_and_synth_multi_pb_anchors_native as _pop_synth_multi_pb_vp,
                            )
                            _y_calc_vp = np.zeros_like(x_eval, dtype=np.float64)
                            _x_eval_c_vp = np.ascontiguousarray(x_eval, dtype=np.float64)
                            if _pop_synth_multi_pb_vp(
                                phys=_phys_vp,
                                pb_pairs=_pairs_vp,
                                native_pb_meta=_meta_vp,
                                em=em,
                                phase_ctx=phase_ctx,
                                fpa_spec=_fpa_sp_vp,
                                eff_pk_step=float(_eff_pk_vp),
                                lam_ref=lam_ref,
                                x_eval_c=_x_eval_c_vp,
                                y_calc=_y_calc_vp,
                            ):
                                return PhaseProfile(
                                    phase_name=phase_ctx.phase_name,
                                    phase_kind=phase_ctx.phase_kind,
                                    y_calc=_y_calc_vp,
                                    peaks=(),
                                    hkls=used_hkls,
                                    f2=used_f2,
                                    scale_x=None,
                                    used_peak_buffer=True,
                                )

                # Geometry-invariant fast path when only used_f2 / scale / PeakType / Convolutions changed.
                _geom_cache_vp = getattr(self, "_vec_geom_cache", None)
                _geom_hit = (
                    _geom_cache_vp.get((id(idl_line_buffer_cache), id(doc)))
                    if (_geom_cache_vp is not None and _vec_geom_key_cur is not None)
                    else None
                )
                if (
                    _geom_hit is not None
                    and _geom_hit[0] == _vec_geom_key_cur
                    and _geom_hit[1]() is doc
                    and _geom_hit[2]() is used_hkls
                    and phase_ctx.cell is not None
                    and len(used_f2) == len(used_hkls)
                    and doc is not None
                    and not _has_dynamic_peak_calc_step(phase_ctx)
                    and not (
                        _fpa_sp_vp is not None
                        and any(isinstance(op, (StackOp, ModifyPeakOp, UserDefinedConvOp, FtConvOp)) for op in _fpa_sp_vp.ops)
                    )
                ):
                    from crystra.physics._native_bridge import get_native_physics as _get_native_physics_g
                    _phys_g = _get_native_physics_g()
                    if _phys_g is not None:
                        (
                            _g_key,
                            _g_wdoc,
                            _g_whkls,
                            _g_bnames,
                            _g_tol_raw,
                            _g_in_idx_arr,
                            _g_th2_in,
                            _g_th_in,
                            _g_d_in,
                            _g_hkl_in,
                            _g_mult_in,
                            _g_em_th2,
                            _g_em_w,
                            _g_is_unif,
                            _g_x0_g,
                            _g_inv_dx,
                            _g_n_x,
                        ) = _geom_hit
                        from crystra.modules.stacking_faults import StackingFaultEngine as _SfeG
                        _i_no_sc_g = np.asarray(used_hkls.mult, dtype=np.float64) * np.asarray(used_f2, dtype=np.float64)
                        _idl_all_g, _off_all_g = _SfeG.compute_hkl_I_d2Th_dL(
                            used_hkls, phase_ctx.cell, lam_ref, _i_no_sc_g
                        )
                        _idl_arr_g = np.asarray(_idl_all_g, dtype=np.float64)
                        _off_arr_g = np.asarray(_off_all_g, dtype=np.float64)
                        _idl_max_g = float(np.max(_idl_arr_g)) if _idl_arr_g.size > 0 else 0.0
                        _raw_step_g = max(_g_tol_raw, _idl_max_g / 64.0)
                        if _raw_step_g <= _g_tol_raw * (1.0 + 1e-12):
                            _bstep_g = _g_tol_raw
                        else:
                            _bstep_g = _g_tol_raw * (2.0 ** math.ceil(math.log2(_raw_step_g / _g_tol_raw)))
                        _idl_arr_in_g = np.ascontiguousarray(_idl_arr_g[_g_in_idx_arr], dtype=np.float64)
                        _off_arr_in_g = np.ascontiguousarray(_off_arr_g[_g_in_idx_arr], dtype=np.float64)
                        _idl_extra_g = {_nm: _idl_arr_in_g for _nm in _g_bnames}
                        _idl_extra_g["__hkl_I_d2Th_dL_offset__"] = _off_arr_in_g
                        _phase_cache_g = phase_ctx._eval_cache if phase_ctx._eval_cache is not None else {}
                        if phase_ctx.corr_spec is not None:
                            _th2_off_g = evaluate_phase_th2_offset_batch(
                                phase_ctx.corr_spec,
                                doc,
                                phase_node=phase_node,
                                xdd_node=xdd_node,
                                th_rad_arr=_g_th_in,
                                hkl_arr=_g_hkl_in,
                                d_spacing_arr=_g_d_in,
                                cell=phase_ctx.cell,
                                lam_a=lam_ref,
                                state=base_state,
                                callbacks=callbacks,
                                eval_cache=_phase_cache_g,
                                peak_calc_step=float(_eff_pk_vp),
                                extra_array_vars=_idl_extra_g,
                            )
                            _spks_g = evaluate_phase_scale_pks_batch(
                                phase_ctx.corr_spec,
                                doc,
                                phase_node=phase_node,
                                xdd_node=xdd_node,
                                th_rad_arr=_g_th_in,
                                hkl_arr=_g_hkl_in,
                                d_spacing_arr=_g_d_in,
                                cell=phase_ctx.cell,
                                lam_a=lam_ref,
                                state=base_state,
                                texture_values_batch=None,
                                callbacks=callbacks,
                                eval_cache=_phase_cache_g,
                                peak_calc_step=float(_eff_pk_vp),
                                extra_array_vars=_idl_extra_g,
                            )
                        else:
                            _th2_off_g = np.zeros(_g_th_in.shape[0], dtype=np.float64)
                            _spks_g = np.ones(_g_th_in.shape[0], dtype=np.float64)
                        _f2_in_g = np.ascontiguousarray(used_f2[_g_in_idx_arr], dtype=np.float64)
                        _int_in_g = float(phase_ctx.scale) * _g_mult_in * _f2_in_g * _spks_g
                        _nz_m_g = _int_in_g != 0.0
                        if not np.any(_nz_m_g):
                            return PhaseProfile(
                                phase_name=phase_ctx.phase_name,
                                phase_kind=phase_ctx.phase_kind,
                                y_calc=np.zeros_like(x_eval, dtype=np.float64),
                                peaks=(),
                                hkls=used_hkls,
                                f2=used_f2,
                                scale_x=None,
                                used_peak_buffer=True,
                            )
                        _idl_buf_ckey_g = ("idl", idl_line_buffer_key, round(_bstep_g, 12), _g_bnames)
                        _idl_bufs_g = idl_line_buffer_cache.get(_idl_buf_ckey_g)
                        if not isinstance(_idl_bufs_g, dict):
                            _idl_bufs_g = {}
                            idl_line_buffer_cache[_idl_buf_ckey_g] = _idl_bufs_g
                            if hasattr(idl_line_buffer_cache, "popitem") and len(idl_line_buffer_cache) > 32:
                                idl_line_buffer_cache.popitem(last=False)
                        elif hasattr(idl_line_buffer_cache, "move_to_end"):
                            idl_line_buffer_cache.move_to_end(_idl_buf_ckey_g)
                        _th2_off_nz_g = _th2_off_g[_nz_m_g]
                        _int_nz_g = _int_in_g[_nz_m_g]
                        _em_th2_nz_g = _g_em_th2[_nz_m_g]
                        _q_idl_nz_g = np.rint(_idl_arr_in_g[_nz_m_g] / _bstep_g).astype(np.int64)
                        _n_nz_qg = int(_q_idl_nz_g.size)
                        if _n_nz_qg > 1:
                            _ord_qg = np.argsort(_q_idl_nz_g, kind="mergesort")
                            _q_sorted_g = _q_idl_nz_g[_ord_qg]
                            _th2_off_so_g = _th2_off_nz_g[_ord_qg]
                            _int_so_g = _int_nz_g[_ord_qg]
                            _em_so_g = _em_th2_nz_g[_ord_qg]
                            _split_pos_g = np.flatnonzero(_q_sorted_g[1:] != _q_sorted_g[:-1]) + 1
                            _grp_starts_g = [0, *_split_pos_g.tolist()]
                            _grp_ends_g = [*_split_pos_g.tolist(), _n_nz_qg]
                            _uniq_qs_g = [_q_sorted_g[s_g] for s_g in _grp_starts_g]
                        else:
                            _th2_off_so_g = _th2_off_nz_g
                            _int_so_g = _int_nz_g
                            _em_so_g = _em_th2_nz_g
                            _grp_starts_g = [0]
                            _grp_ends_g = [_n_nz_qg]
                            _uniq_qs_g = [_q_idl_nz_g[0]]
                        _geom_g: list[Any] = []
                        _queues_g: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                        _meta_g: dict[int, tuple[PeakBuffer, int, dict[str, float]]] = {}
                        _n_em_g = int(_g_em_w.size)
                        _prev_b_g = next(iter(_idl_bufs_g.values()), None)
                        for _gi_g, _q_np_g in enumerate(_uniq_qs_g):
                            _qi_g = int(_q_np_g)
                            _blist_g = _idl_bufs_g.get(_qi_g)
                            if _blist_g is None:
                                _idl_val_qg = _qi_g * _bstep_g
                                _blist_g = _build_line_peak_buffers(
                                    em=em,
                                    phase_ctx=phase_ctx,
                                    fpa_spec=_fpa_sp_vp,
                                    base_pt=_base_pt_vp,
                                    eff_pk_step=float(_eff_pk_vp),
                                    grid_dx=grid_dx,
                                    lam_ref=lam_ref,
                                    base_state=base_state,
                                    extra_state={_nm: _idl_val_qg for _nm in _g_bnames},
                                    ignore_based_on=True,
                                    x_min_grid=x_min,
                                    x_max_grid=x_max,
                                    geom_cache=_geom_g,
                                    template_buffers=_prev_b_g,
                                )
                                _idl_bufs_g[_qi_g] = _blist_g
                                if _prev_b_g is None:
                                    _prev_b_g = _blist_g
                            _glo_g = _grp_starts_g[_gi_g]
                            _ghi_g = _grp_ends_g[_gi_g]
                            _off_qg = _th2_off_so_g[_glo_g:_ghi_g]
                            _int_qg = _int_so_g[_glo_g:_ghi_g]
                            _em_qg = _em_so_g[_glo_g:_ghi_g]
                            for _kl_g in range(_n_em_g):
                                _pbk_g = _blist_g[_kl_g]
                                if _pbk_g.is_noop:
                                    continue
                                _wk_g = float(_g_em_w[_kl_g])
                                if _wk_g == 0.0:
                                    continue
                                _hw_g = float(_pbk_g.half_window_deg)
                                _th2_l0_g = _em_qg[:, _kl_g]
                                _tth_kg = _th2_l0_g + _off_qg
                                _val_mg = np.isfinite(_th2_l0_g) & (_tth_kg + _hw_g >= x_min) & (_tth_kg - _hw_g <= x_max)
                                if not np.any(_val_mg):
                                    continue
                                _th2_l0_sg = _th2_l0_g[_val_mg]
                                _off_sg = _off_qg[_val_mg]
                                _tth_sg = _tth_kg[_val_mg]
                                _wt_sg = _int_qg[_val_mg] * _wk_g
                                _tth_lo_sg = _tth_sg - _hw_g
                                _tth_hi_sg = _tth_sg + _hw_g
                                _cm_g = getattr(_pbk_g, "_cluster_members", None)
                                if _cm_g is not None and len(_cm_g) > 1:
                                    _em_sg = _em_qg[_val_mg]
                                    for _jm_g in _cm_g:
                                        _tj_g = _em_sg[:, _jm_g] + _off_sg
                                        _fj_g = np.isfinite(_tj_g)
                                        if np.any(_fj_g):
                                            _tth_lo_sg = np.where(_fj_g, np.minimum(_tth_lo_sg, _tj_g - _hw_g), _tth_lo_sg)
                                            _tth_hi_sg = np.where(_fj_g, np.maximum(_tth_hi_sg, _tj_g + _hw_g), _tth_hi_sg)
                                if _g_is_unif:
                                    _ilo_sg = np.ceil((_tth_lo_sg - _g_x0_g) * _g_inv_dx - 1e-12).astype(np.int64)
                                    _ilo_sg[_ilo_sg < 0] = 0
                                    _ilo_sg[_ilo_sg > _g_n_x] = _g_n_x
                                    _ihi_sg = np.floor((_tth_hi_sg - _g_x0_g) * _g_inv_dx + 1e-12).astype(np.int64) + 1
                                    _ihi_sg[_ihi_sg < 0] = 0
                                    _ihi_sg[_ihi_sg > _g_n_x] = _g_n_x
                                else:
                                    _ilo_sg = np.searchsorted(x_eval, _tth_lo_sg, side="left")
                                    _ihi_sg = np.searchsorted(x_eval, _tth_hi_sg, side="right")
                                _keep_sg = _ihi_sg > _ilo_sg
                                if np.any(_keep_sg):
                                    _jkg = (_qi_g, _kl_g)
                                    _new_tg = (
                                        np.ascontiguousarray(_th2_l0_sg[_keep_sg], dtype=np.float64),
                                        np.ascontiguousarray(_off_sg[_keep_sg], dtype=np.float64),
                                        np.ascontiguousarray(_wt_sg[_keep_sg], dtype=np.float64),
                                        np.ascontiguousarray(_ilo_sg[_keep_sg], dtype=np.int64),
                                        np.ascontiguousarray(_ihi_sg[_keep_sg], dtype=np.int64),
                                    )
                                    _prev_tg = _queues_g.get(_jkg)
                                    if _prev_tg is None:
                                        _queues_g[_jkg] = _new_tg
                                    else:
                                        _queues_g[_jkg] = tuple(
                                            np.concatenate((_pa, _na)) for _pa, _na in zip(_prev_tg, _new_tg)
                                        )  # type: ignore[assignment]
                                    _meta_g[id(_pbk_g)] = (
                                        _pbk_g,
                                        _kl_g,
                                        {_nm: _qi_g * _bstep_g for _nm in _g_bnames},
                                    )
                        if len(_queues_g) >= 2:
                            _pairs_g = [(_idl_bufs_g[_qg_k][_kl_k], *_at_g) for (_qg_k, _kl_k), _at_g in _queues_g.items()]
                            from crystra.physics._native_bridge import (
                                populate_and_synth_multi_pb_anchors_native as _pop_synth_multi_pb_g,
                            )
                            _y_calc_g = np.zeros_like(x_eval, dtype=np.float64)
                            _x_eval_c_g = np.ascontiguousarray(x_eval, dtype=np.float64)
                            if _pop_synth_multi_pb_g(
                                phys=_phys_g,
                                pb_pairs=_pairs_g,
                                native_pb_meta=_meta_g,
                                em=em,
                                phase_ctx=phase_ctx,
                                fpa_spec=_fpa_sp_vp,
                                eff_pk_step=float(_eff_pk_vp),
                                lam_ref=lam_ref,
                                x_eval_c=_x_eval_c_g,
                                y_calc=_y_calc_g,
                            ):
                                if (
                                    _vec_plan_key_cur is not None
                                    and _idl_bufs_g
                                    and _geom_g
                                    and len(_geom_g) == 6
                                ):
                                    _pc_map_g = getattr(self, "_vec_idl_plan_cache", None)
                                    if _pc_map_g is None:
                                        _pc_map_g = {}
                                        self._vec_idl_plan_cache = _pc_map_g  # type: ignore[attr-defined]
                                    elif len(_pc_map_g) > 16:
                                        _pc_map_g.clear()
                                    _pc_map_g[(id(idl_line_buffer_cache), id(doc))] = (
                                        _vec_plan_key_cur,
                                        float(_bstep_g),
                                        _g_bnames,
                                        float(_geom_g[4]),
                                        list(_geom_g),
                                        [int(_q_np) for _q_np in _uniq_qs_g],
                                        _queues_g,
                                        _prev_b_g,
                                        used_f2,
                                    )
                                return PhaseProfile(
                                    phase_name=phase_ctx.phase_name,
                                    phase_kind=phase_ctx.phase_kind,
                                    y_calc=_y_calc_g,
                                    peaks=(),
                                    hkls=used_hkls,
                                    f2=used_f2,
                                    scale_x=None,
                                    used_peak_buffer=True,
                                )

            if phase_ctx.pk_xo_param is not None:
                th2_arr = _eval_pk_xo_for_hkls(
                    phase_ctx, used_hkls, np.asarray(used_hkls.d_spacing, dtype=np.float64), base_state, lam_ref, callbacks
                )
            else:
                th2_arr = used_hkls.two_theta(lam_ref)
            _fin_t = np.isfinite(th2_arr)
            _f2_a_saved: np.ndarray | None = None
            _mult_a_saved: np.ndarray | None = None
            if bool(np.all(_fin_t)):
                _vec_recs_ok = True
                _rec_h_a = np.asarray(used_hkls.h, dtype=np.float64)
                _rec_k_a = np.asarray(used_hkls.k, dtype=np.float64)
                _rec_l_a = np.asarray(used_hkls.l, dtype=np.float64)
                _rec_d_a = np.asarray(used_hkls.d_spacing, dtype=np.float64)
                _rec_th2_a = np.asarray(th2_arr, dtype=np.float64)
                _f2_a = np.asarray(used_f2, dtype=np.float64)
                _mult_a = np.asarray(used_hkls.mult, dtype=np.float64)
                _f2_a_saved = _f2_a
                _mult_a_saved = _mult_a
                _rec_base_i_a = float(phase_ctx.scale) * _mult_a * _f2_a
                if collect_peaks or (phase_ctx.march_dollase is not None or phase_ctx.spherical_harmonics is not None):
                    refl_records = list(
                        zip(
                            used_hkls.h.tolist(),
                            used_hkls.k.tolist(),
                            used_hkls.l.tolist(),
                            used_hkls.mult.tolist(),
                            _rec_d_a.tolist(),
                            _rec_th2_a.tolist(),
                            _f2_a.tolist(),
                            _rec_base_i_a.tolist(),
                        )
                    )
            else:
                for idx in range(len(used_hkls)):
                    th2_0 = float(th2_arr[idx])
                    if not math.isfinite(th2_0):
                        continue
                    f2_val = float(used_f2[idx])
                    mult_i = int(used_hkls.mult[idx])
                    d_val = float(used_hkls.d_spacing[idx])
                    base_i = float(phase_ctx.scale) * float(mult_i) * f2_val
                    refl_records.append(
                        (
                            int(used_hkls.h[idx]),
                            int(used_hkls.k[idx]),
                            int(used_hkls.l[idx]),
                            mult_i,
                            d_val,
                            th2_0,
                            f2_val,
                            base_i,
                        )
                    )

        elif phase_ctx.phase_kind == "hkl_Is":
            if used_hkls is not None:
                if phase_ctx.pk_xo_param is not None:
                    th2_arr = _eval_pk_xo_for_hkls(
                        phase_ctx, used_hkls, np.asarray(used_hkls.d_spacing, dtype=np.float64), base_state, lam_ref, callbacks
                    )
                else:
                    th2_arr = used_hkls.two_theta(lam_ref)
                if used_f2 is None:
                    f2_vec = np.ones(len(used_hkls), dtype=np.float64)
                else:
                    f2_vec = np.asarray(used_f2, dtype=np.float64)
                    if f2_vec.ndim != 1 or f2_vec.shape[0] != len(used_hkls):
                        raise ValueError(
                            f"f2 must be a 1D array matching hkls length ({len(used_hkls)}), got shape {f2_vec.shape}."
                        )
                used_f2 = f2_vec
                for idx in range(len(used_hkls)):
                    th2_0 = float(th2_arr[idx])
                    if not math.isfinite(th2_0):
                        continue
                    i_val = float(f2_vec[idx])
                    refl_records.append(
                        (
                            int(used_hkls.h[idx]),
                            int(used_hkls.k[idx]),
                            int(used_hkls.l[idx]),
                            int(used_hkls.mult[idx]),
                            float(used_hkls.d_spacing[idx]),
                            th2_0,
                            i_val,
                            float(phase_ctx.scale) * i_val,
                        )
                    )
            elif phase_ctx.explicit_peaks:
                h_l: list[int] = []
                k_l: list[int] = []
                l_l: list[int] = []
                m_l: list[int] = []
                d_l: list[float] = []
                i_l: list[float] = []
                for row in phase_ctx.explicit_peaks:
                    hv = int(row["h"])
                    kv = int(row["k"])
                    lv = int(row["l"])
                    mv = int(row.get("m", 1))
                    if phase_ctx.cell is not None:
                        dv = float(phase_ctx.cell.d_spacing(hv, kv, lv))
                    elif "d" in row and row["d"] is not None:
                        dv = float(row["d"])
                    else:
                        th2_row = float(row.get("th2", 30.0))
                        dv = lam_ref / (2.0 * max(math.sin(math.radians(0.5 * th2_row)), 1e-8))
                    i_raw = row.get("I")
                    if isinstance(i_raw, ParamDef) and doc is not None:
                        iv = _eval_param(
                            i_raw,
                            doc,
                            scope_node=phase_node,
                            state=base_state,
                            cell=phase_ctx.cell,
                            hkl=(hv, kv, lv),
                            d_spacing=dv,
                            rs_mm=phase_ctx.rs_mm,
                            rp_mm=phase_ctx.rp_mm,
                            lam_a=lam_ref,
                        )
                    elif i_raw is not None:
                        iv = float(i_raw)
                    else:
                        iv = 1.0
                    h_l.append(hv)
                    k_l.append(kv)
                    l_l.append(lv)
                    m_l.append(mv)
                    d_l.append(dv)
                    i_l.append(iv)

                if h_l:
                    used_hkls = HklTable(
                        h=np.array(h_l, dtype=np.int64),
                        k=np.array(k_l, dtype=np.int64),
                        l=np.array(l_l, dtype=np.int64),
                        mult=np.array(m_l, dtype=np.int64),
                        d_spacing=np.array(d_l, dtype=np.float64),
                        is_centric=np.zeros(len(h_l), dtype=bool),
                        phase_angles=(None,) * len(h_l),
                        eq_hkls=tuple(np.array([[hv, kv, lv]], dtype=np.int64) for hv, kv, lv in zip(h_l, k_l, l_l)),
                        merge_friedel=phase_ctx.merge_friedel,
                    )
                    used_f2 = np.array(i_l, dtype=np.float64)
                    if phase_ctx.pk_xo_param is not None:
                        th2_arr = _eval_pk_xo_for_hkls(
                            phase_ctx, used_hkls, np.asarray(used_hkls.d_spacing, dtype=np.float64), base_state, lam_ref, callbacks
                        )
                    else:
                        th2_arr = used_hkls.two_theta(lam_ref)
                    for idx in range(len(used_hkls)):
                        th2_0 = float(th2_arr[idx])
                        if not math.isfinite(th2_0):
                            continue
                        iv = float(used_f2[idx])
                        refl_records.append(
                            (
                                int(used_hkls.h[idx]),
                                int(used_hkls.k[idx]),
                                int(used_hkls.l[idx]),
                                int(used_hkls.mult[idx]),
                                float(used_hkls.d_spacing[idx]),
                                th2_0,
                                iv,
                                float(phase_ctx.scale) * iv,
                            )
                        )
            elif phase_ctx.sg is not None and phase_ctx.cell is not None:
                if phase_ctx.mag_sg is not None:
                    from crystra.modules.magnetic import generate_magnetic_hkls

                    used_hkls = generate_magnetic_hkls(
                        phase_ctx.mag_sg,
                        phase_ctx.cell,
                        d_min=max(d_min_req, 1e-4),
                        d_max=d_max_req,
                        merge_friedel=phase_ctx.merge_friedel,
                        omit_hkls=phase_ctx.omit_hkls or None,
                    )
                else:
                    used_hkls = generate_hkls(
                        phase_ctx.sg,
                        phase_ctx.cell,
                        d_min=max(d_min_req, 1e-4),
                        d_max=d_max_req,
                        merge_friedel=phase_ctx.merge_friedel,
                        omit_hkls=phase_ctx.omit_hkls or None,
                    )
                used_f2 = np.ones(len(used_hkls), dtype=np.float64)
                if phase_ctx.pk_xo_param is not None:
                    th2_arr = _eval_pk_xo_for_hkls(
                        phase_ctx, used_hkls, np.asarray(used_hkls.d_spacing, dtype=np.float64), base_state, lam_ref, callbacks
                    )
                else:
                    th2_arr = used_hkls.two_theta(lam_ref)
                for idx in range(len(used_hkls)):
                    th2_0 = float(th2_arr[idx])
                    if not math.isfinite(th2_0):
                        continue
                    refl_records.append(
                        (
                            int(used_hkls.h[idx]),
                            int(used_hkls.k[idx]),
                            int(used_hkls.l[idx]),
                            int(used_hkls.mult[idx]),
                            float(used_hkls.d_spacing[idx]),
                            th2_0,
                            1.0,
                            float(phase_ctx.scale),
                        )
                    )

        elif phase_ctx.phase_kind == "d_Is":
            for row in phase_ctx.explicit_peaks:
                d_raw = row.get("d")
                if isinstance(d_raw, ParamDef) and doc is not None:
                    dv = _eval_param(
                        d_raw, doc, scope_node=phase_node, state=base_state, rs_mm=phase_ctx.rs_mm, rp_mm=phase_ctx.rp_mm, lam_a=lam_ref
                    )
                else:
                    dv = float(d_raw) if d_raw is not None else 0.0
                if dv <= 0.0:
                    continue
                if phase_ctx.pk_xo_param is not None:
                    th2_0 = float(
                        _eval_pk_xo_for_hkls(
                            phase_ctx, None, np.array([dv], dtype=np.float64), base_state, lam_ref, callbacks
                        )[0]
                    )
                    if not math.isfinite(th2_0):
                        continue
                else:
                    ratio = lam_ref / (2.0 * dv)
                    if abs(ratio) > 1.0:
                        continue
                    th2_0 = 2.0 * math.degrees(math.asin(ratio))
                i_raw = row.get("I")
                if isinstance(i_raw, ParamDef) and doc is not None:
                    iv = _eval_param(
                        i_raw,
                        doc,
                        scope_node=phase_node,
                        state=base_state,
                        d_spacing=dv,
                        th_rad=math.radians(0.5 * th2_0),
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        lam_a=lam_ref,
                    )
                else:
                    iv = float(i_raw) if i_raw is not None else 1.0
                refl_records.append((None, None, None, 1, dv, th2_0, iv, float(phase_ctx.scale) * iv))

        elif phase_ctx.phase_kind == "xo_Is":
            for row in phase_ctx.explicit_peaks:
                xo_raw = row.get("xo")
                if isinstance(xo_raw, ParamDef) and doc is not None:
                    th2_0 = _eval_param(
                        xo_raw, doc, scope_node=phase_node, state=base_state, rs_mm=phase_ctx.rs_mm, rp_mm=phase_ctx.rp_mm, lam_a=lam_ref
                    )
                else:
                    th2_0 = float(xo_raw) if xo_raw is not None else 0.0
                th_r = math.radians(0.5 * th2_0)
                s_th = math.sin(th_r)
                dv = (lam_ref / (2.0 * s_th)) if abs(s_th) > 1e-12 else None
                i_raw = row.get("I")
                if isinstance(i_raw, ParamDef) and doc is not None:
                    iv = _eval_param(
                        i_raw,
                        doc,
                        scope_node=phase_node,
                        state=base_state,
                        d_spacing=dv,
                        th_rad=th_r,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        lam_a=lam_ref,
                    )
                else:
                    iv = float(i_raw) if i_raw is not None else 1.0
                refl_records.append((None, None, None, 1, dv, th2_0, iv, float(phase_ctx.scale) * iv))

        # Collect hkl_I_d2Th_dL names & precompute per-reflection (idl, offset) if active
        idl_names: list[str] = []
        for sc_n in (phase_node, xdd_node, doc.root if doc is not None else None):
            if sc_n is not None:
                for nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                    if str(nm) not in idl_names:
                        idl_names.append(str(nm))

        idl_per_refl: list[tuple[float, float]] | None = None
        if idl_names and used_hkls is not None and phase_ctx.cell is not None and len(used_hkls) > 0:
            from crystra.modules.stacking_faults import StackingFaultEngine

            if used_f2 is not None and len(used_f2) == len(used_hkls):
                i_no_scale_full = np.asarray(used_hkls.mult, dtype=np.float64) * np.asarray(used_f2, dtype=np.float64)
            else:
                i_no_scale_full = np.asarray(used_hkls.mult, dtype=np.float64)
            idl_arr, off_arr = StackingFaultEngine.compute_hkl_I_d2Th_dL(
                used_hkls, phase_ctx.cell, lam_ref, i_no_scale_full
            )
            if _vec_recs_ok and used_hkls is not None:
                _idl_arr_all = np.asarray(idl_arr, dtype=np.float64)
                _off_arr_all = np.asarray(off_arr, dtype=np.float64)
                if refl_records:
                    idl_per_refl = list(zip(_idl_arr_all.tolist(), _off_arr_all.tolist()))
            elif len(refl_records) == len(used_hkls):
                _idl_arr_all = np.asarray(idl_arr, dtype=np.float64)
                _off_arr_all = np.asarray(off_arr, dtype=np.float64)
                idl_per_refl = list(zip(_idl_arr_all.tolist(), _off_arr_all.tolist()))
            else:
                idl_map = {
                    (int(used_hkls.h[i]), int(used_hkls.k[i]), int(used_hkls.l[i])): (
                        float(idl_arr[i]),
                        float(off_arr[i]),
                    )
                    for i in range(len(used_hkls))
                }
                idl_per_refl = [
                    idl_map.get((int(r[0]), int(r[1]), int(r[2])), (0.0, 0.0))
                    if (r[0] is not None and r[1] is not None and r[2] is not None)
                    else (0.0, 0.0)
                    for r in refl_records
                ]

        # Vector-evaluate March-Dollase & Spherical Harmonics across all HKLs in refl_records
        tex_per_refl: list[dict[str, float]] = [{} for _ in refl_records] if refl_records else []
        tex_batch_map: dict[str, np.ndarray] = {}
        if refl_records and (phase_ctx.march_dollase is not None or phase_ctx.spherical_harmonics is not None):
            if phase_ctx.cell is not None and all(r[0] is not None for r in refl_records):
                hkl_mat = np.array([[r[0], r[1], r[2]] for r in refl_records], dtype=np.float64)
                if phase_ctx.march_dollase is not None:
                    md_dict = evaluate_march_dollase_values(
                        phase_ctx.march_dollase,
                        hkl_mat,
                        phase_ctx.cell,
                        sg=phase_ctx.sg,
                    )
                    for name, arr in md_dict.items():
                        arr_f = np.asarray(arr, dtype=np.float64)
                        tex_batch_map[name] = arr_f
                        for idx, val in enumerate(arr_f):
                            tex_per_refl[idx][name] = float(val)
                if phase_ctx.spherical_harmonics is not None:
                    sh_dict = evaluate_spherical_harmonics_values(
                        phase_ctx.spherical_harmonics,
                        hkl_mat,
                        phase_ctx.cell,
                        sg=phase_ctx.sg,
                    )
                    for name, arr in sh_dict.items():
                        arr_f = np.asarray(arr, dtype=np.float64)
                        tex_batch_map[name] = arr_f
                        for idx, val in enumerate(arr_f):
                            tex_per_refl[idx][name] = float(val)

        # Determine PeakType, FPA ops, PeakBuffer eligibility, and step resolution
        base_pt = phase_ctx.peak_type
        fpa_spec = phase_ctx.fpa_spec
        corr_spec = phase_ctx.corr_spec
        bound_pt = phase_ctx._bound_peak_type
        bound_conv = phase_ctx._bound_conv
        phase_cache = phase_ctx._eval_cache if phase_ctx._eval_cache is not None else {}

        eff_pk_step: float | None = phase_ctx.peak_calc_step
        if eff_pk_step is None and base_pt is not None and base_pt.x_calculation_step is not None:
            eff_pk_step = base_pt.effective_peak_calculation_step(grid_dx)
        if eff_pk_step is None and doc is None and fpa_spec is not None:
            eff_pk_step = fpa_spec.peak_calc_step
        if eff_pk_step is None or eff_pk_step <= 0.0:
            conv_s = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
            eff_pk_step = grid_dx / conv_s

        # Apply phase-level del_approx raised-cosine reflection redistribution if active (> 0)
        if phase_node is not None and (refl_records or _vec_recs_ok):
            del_raw = phase_node.node_params.get("del_approx", phase_node.attrs.get("del_approx"))
            del_val = 0.0
            if del_raw is True:
                del_val = 1.0
            elif isinstance(del_raw, (int, float)) and not isinstance(del_raw, bool):
                del_val = float(del_raw)
            elif isinstance(del_raw, ParamDef) and doc is not None:
                del_val = _eval_param(
                    del_raw, doc, scope_node=phase_node, state=base_state, rs_mm=phase_ctx.rs_mm, rp_mm=phase_ctx.rp_mm, lam_a=lam_ref,
                    eval_cache=phase_cache, shared_eval_cache=True,
                )
            if del_val > 0.0:
                from crystra.modules.stacking_faults import StackingFaultEngine

                if not refl_records and _vec_recs_ok and used_hkls is not None and _f2_a_saved is not None and _mult_a_saved is not None:
                    assert _rec_d_a is not None and _rec_th2_a is not None and _rec_base_i_a is not None
                    _kept_da, _src_da, _dst1_da, _dst2_da, _w1_da = StackingFaultEngine.compute_del_approx_map_arrays(
                        np.asarray(used_hkls.h, dtype=np.int64),
                        np.asarray(used_hkls.k, dtype=np.int64),
                        _rec_th2_a,
                        del_val,
                        float(eff_pk_step),
                    )
                    if _src_da.size > 0:
                        _base_da = _rec_base_i_a.copy()
                        _sv_da = _base_da[_src_da]
                        np.add.at(_base_da, _dst1_da, _w1_da * _sv_da)
                        np.add.at(_base_da, _dst2_da, (1.0 - _w1_da) * _sv_da)
                        _base_da[_src_da] = 0.0
                        assert _rec_h_a is not None and _rec_k_a is not None and _rec_l_a is not None
                        _rec_h_a = _rec_h_a[_kept_da]
                        _rec_k_a = _rec_k_a[_kept_da]
                        _rec_l_a = _rec_l_a[_kept_da]
                        _rec_d_a = _rec_d_a[_kept_da]
                        _rec_th2_a = _rec_th2_a[_kept_da]
                        _f2_a_saved = _f2_a_saved[_kept_da]
                        _mult_a_saved = _mult_a_saved[_kept_da]
                        _rec_base_i_a = _base_da[_kept_da]
                        if _idl_arr_all is not None and _off_arr_all is not None:
                            _idl_arr_all = _idl_arr_all[_kept_da]
                            _off_arr_all = _off_arr_all[_kept_da]
                        if tex_batch_map:
                            tex_batch_map = {k: arr[_kept_da] for k, arr in tex_batch_map.items()}
                else:
                    paired_meta = [
                        (tex_per_refl[i], idl_per_refl[i] if idl_per_refl is not None else None)
                        for i in range(len(refl_records))
                    ]
                    refl_records, paired_out = StackingFaultEngine.apply_del_approx(
                        refl_records, del_val, float(eff_pk_step), extra_meta=paired_meta
                    )
                    _vec_recs_ok = False
                    _idl_arr_all = None
                    _off_arr_all = None
                    if paired_out is not None:
                        tex_per_refl = [m[0] for m in paired_out]
                        if tex_batch_map:
                            tex_batch_map = {
                                k: np.array([m.get(k, 1.0) for m in tex_per_refl], dtype=np.float64)
                                for k in tex_batch_map
                            }
                        if idl_per_refl is not None:
                            idl_per_refl = [m[1] for m in paired_out]

        use_buf = phase_ctx.use_peak_buffer if self.use_peak_buffer is None else bool(self.use_peak_buffer)
        has_non_buf_ops = False
        if fpa_spec is not None:
            has_non_buf_ops = any(
                isinstance(op, (StackOp, ModifyPeakOp, UserDefinedConvOp, FtConvOp))
                for op in fpa_spec.ops
            )
        has_dyn_pk_step = _has_dynamic_peak_calc_step(phase_ctx)
        can_use_peak_buffer = (
            use_buf
            and not phase_ctx.has_hkl_dependent_profile
            and not phase_ctx.wppm_ops
            and not phase_ctx.has_hkl_dependent_wppm
            and not phase_ctx._has_angle_dependent_wppm
            and em.absorption_edge is None
            and not has_non_buf_ops
            and phase_ctx.pk_xo_param is None
            and not has_dyn_pk_step
        )
        if can_use_peak_buffer and (
            fpa_spec is None
            or not fpa_spec.ops
            or all(isinstance(op, (LorConvOp, GaussConvOp)) for op in fpa_spec.ops)
        ):
            if base_pt is not None and not base_pt.numerical_area:
                _no_ops_pb = fpa_spec is None or not fpa_spec.ops
                if _no_ops_pb and base_pt.kind in ("spv", "pvii", "spvii"):
                    can_use_peak_buffer = False
                elif (_no_ops_pb and base_pt.kind == "pv") or (not _no_ops_pb and base_pt.kind in ("fp", "pv")):
                    _probe_dx = float(grid_dx)
                    if _probe_dx > 0.0:
                        _probe_ths = [0.5 * math.radians(max(1.0, min(175.0, float(x_min)))), 0.5 * math.radians(max(1.0, min(175.0, 0.5 * (float(x_min) + float(x_max))))), 0.5 * math.radians(max(1.0, min(175.0, float(x_max))))]
                        _probe_ref_lh = em.reference_line().lh if em.lines else 0.0
                        _probe_lh_0 = (float(em.lines[0].lh) / _probe_ref_lh) if (_probe_ref_lh > 0.0 and em.lines) else 1.0
                        for _pth in _probe_ths:
                            _pt_probe = bound_pt.eval_at(_pth, peak_calc_step=eff_pk_step) if bound_pt is not None else base_pt
                            if fpa_spec is not None and fpa_spec.ops:
                                _ops_probe = fpa_spec.ops_at(_pth, eff_pk_step)
                                _pt_probe = _absorb_lg_conv_ops(_pt_probe, _ops_probe)
                            _cl_p, _cg_p = em.component_widths_2th(_pth) if lam_ref != 0.0 else (np.zeros(max(1, len(em.lines))), np.zeros(max(1, len(em.lines))))
                            _fw_p = _approx_peak_fwhm(_pt_probe, float(_cl_p[0]) if len(_cl_p) else 0.0, float(_cg_p[0]) if len(_cg_p) else 0.0, _probe_lh_0)
                            if _fw_p < 2.0 * _probe_dx:
                                can_use_peak_buffer = False
                                break

        can_use_idl_bucket_buffer = False
        if (
            not can_use_peak_buffer
            and use_buf
            and phase_ctx.has_hkl_dependent_profile
            and (idl_per_refl is not None or (_idl_arr_all is not None and _off_arr_all is not None))
            and fpa_spec is not None
            and fpa_spec.peak_buffer_based_on is not None
            and not phase_ctx.spherical_harmonics
            and not phase_ctx.wppm_ops
            and not phase_ctx.has_hkl_dependent_wppm
            and not getattr(phase_ctx, "_has_angle_dependent_wppm", False)
            and em.absorption_edge is None
            and not has_non_buf_ops
            and phase_ctx.pk_xo_param is None
            and not has_dyn_pk_step
            and doc is not None
        ):
            _sc_idl: list[AstNode] = []
            _cur_sc: AstNode | None = phase_node
            while _cur_sc is not None:
                _sc_idl.append(_cur_sc)
                _cur_sc = _cur_sc.parent
            if xdd_node is not None and xdd_node not in _sc_idl:
                _sc_idl.append(xdd_node)
            if doc.root not in _sc_idl:
                _sc_idl.append(doc.root)
            if not _scope_has_hkl_dependence(
                _sc_idl,
                doc,
                set(tex_batch_map.keys()) if tex_batch_map else set(),
                include_wppm=False,
                include_idl=False,
            ):
                can_use_idl_bucket_buffer = True

        # Build per-emission-line PeakBuffers if enabled & eligible
        line_buffers: list[PeakBuffer] | None = None
        if can_use_peak_buffer:
            line_buffers = _build_line_peak_buffers(
                em=em,
                phase_ctx=phase_ctx,
                fpa_spec=fpa_spec,
                base_pt=base_pt,
                eff_pk_step=eff_pk_step,
                grid_dx=grid_dx,
                lam_ref=lam_ref,
                base_state=base_state,
                x_min_grid=(float(np.min(x_eval)) if x_eval.size > 0 else None),
                x_max_grid=(float(np.max(x_eval)) if x_eval.size > 0 else None),
            )

        idl_line_buffers: dict[int, list[PeakBuffer]] = {}
        idl_bucket_step = 0.005
        idl_bucket_names: list[str] = []
        if can_use_idl_bucket_buffer and (idl_per_refl is not None or _idl_arr_all is not None):
            _seen_idl_nm: set[str] = set()
            _cur_n: AstNode | None = phase_node
            while _cur_n is not None:
                for _nm in _cur_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                    if str(_nm) not in _seen_idl_nm:
                        _seen_idl_nm.add(str(_nm))
                        idl_bucket_names.append(str(_nm))
                _cur_n = _cur_n.parent
            if not idl_bucket_names:
                can_use_idl_bucket_buffer = False
            else:
                _idl_max = float(np.max(_idl_arr_all)) if (_idl_arr_all is not None and _idl_arr_all.size > 0) else max((float(v[0]) for v in idl_per_refl), default=0.0)
                _use_tol_for_idl = _peak_buffer_based_on_uses_idl(
                    doc, phase_node, xdd_node, idl_bucket_names
                )
                _tol_raw = (
                    float(fpa_spec.peak_buffer_based_on_tol)
                    if (
                        _use_tol_for_idl
                        and fpa_spec is not None
                        and fpa_spec.peak_buffer_based_on_tol is not None
                        and fpa_spec.peak_buffer_based_on_tol > 0.0
                    )
                    else 0.005
                )
                _raw_idl_step = max(_tol_raw, _idl_max / 64.0)
                if _raw_idl_step <= _tol_raw * (1.0 + 1e-12):
                    idl_bucket_step = _tol_raw
                else:
                    idl_bucket_step = _tol_raw * (2.0 ** math.ceil(math.log2(_raw_idl_step / _tol_raw)))
                if idl_line_buffer_cache is not None and idl_line_buffer_key is not None:
                    _idl_buf_ckey = ("idl", idl_line_buffer_key, round(idl_bucket_step, 12), tuple(idl_bucket_names))
                    _hit_idl = idl_line_buffer_cache.get(_idl_buf_ckey)
                    if isinstance(_hit_idl, dict):
                        idl_line_buffers = _hit_idl
                        if hasattr(idl_line_buffer_cache, "move_to_end"):
                            idl_line_buffer_cache.move_to_end(_idl_buf_ckey)
                    else:
                        idl_line_buffer_cache[_idl_buf_ckey] = idl_line_buffers
                        if hasattr(idl_line_buffer_cache, "popitem") and len(idl_line_buffer_cache) > 32:
                            idl_line_buffer_cache.popitem(last=False)

        y_calc = np.zeros_like(x_eval, dtype=np.float64)
        peak_records: list[PeakRecord] = []
        ref_lh_orig = em.reference_line().lh
        _hoisted_rl = phase_ctx.cell.reciprocal_lengths if phase_ctx.cell is not None else None
        _hoisted_vol = phase_ctx.cell.volume if phase_ctx.cell is not None else None

        def _make_refl_state(
            th_r_v: float,
            th2_0_v: float,
            d_val_v: float | None,
            hkl_v: tuple[float, float, float] | None,
            tex_v: Mapping[str, float],
            orig_idx: int,
            pk_step_v: float | None,
        ) -> dict[str, Any]:
            rs_dict = dict(base_state)
            rs_dict["Lam"] = lam_ref
            rs_dict["Th"] = th_r_v
            rs_dict["Xo"] = th2_0_v
            rs_dict["2Th"] = th2_0_v
            rs_dict["Rs"] = phase_ctx.rs_mm
            rs_dict["Rp"] = phase_ctx.rp_mm
            if pk_step_v is not None:
                rs_dict["Peak_Calculation_Step"] = pk_step_v
            else:
                rs_dict.pop("Peak_Calculation_Step", None)
            if d_val_v is not None:
                rs_dict["D_spacing"] = d_val_v
            if hkl_v is not None:
                rs_dict["H"] = hkl_v[0]
                rs_dict["K"] = hkl_v[1]
                rs_dict["L"] = hkl_v[2]
            if phase_ctx.cell is not None:
                rs_dict.setdefault("a", phase_ctx.cell.a)
                rs_dict.setdefault("b", phase_ctx.cell.b)
                rs_dict.setdefault("c", phase_ctx.cell.c)
                rs_dict.setdefault("al", phase_ctx.cell.al)
                rs_dict.setdefault("be", phase_ctx.cell.be)
                rs_dict.setdefault("ga", phase_ctx.cell.ga)
                rs_dict.setdefault("Lpa", phase_ctx.cell.a)
                rs_dict.setdefault("Lpb", phase_ctx.cell.b)
                rs_dict.setdefault("Lpc", phase_ctx.cell.c)
                rl_v = _hoisted_rl if _hoisted_rl is not None else phase_ctx.cell.reciprocal_lengths
                rs_dict.setdefault("A_star", rl_v[0])
                rs_dict.setdefault("B_star", rl_v[1])
                rs_dict.setdefault("C_star", rl_v[2])
                rs_dict.setdefault("cell_volume", _hoisted_vol if _hoisted_vol is not None else phase_ctx.cell.volume)
            for tk, tv in tex_v.items():
                rs_dict[tk] = tv
            if idl_per_refl is not None and orig_idx < len(idl_per_refl):
                idl_v, off_v = idl_per_refl[orig_idx]
                for idl_nm in idl_names:
                    rs_dict[idl_nm] = idl_v
                rs_dict["__hkl_I_d2Th_dL_offset__"] = off_v
            return rs_dict

        # Batch precompute th2_offset, scale_pks, and emission projections for in-bounds reflections
        if _vec_recs_ok and _rec_th2_a is not None:
            _in_mask_vec = (_rec_th2_a >= eff_lo) & (_rec_th2_a <= eff_hi)
            _in_idx_arr = np.flatnonzero(_in_mask_vec)
            _n_in_bounds = int(_in_idx_arr.size)
            in_bounds_idx: list[int] = []
            batch_pos_map: dict[int, int] = {}
        else:
            _in_idx_arr = None
            in_bounds_idx = [i for i, r in enumerate(refl_records) if eff_lo <= r[5] <= eff_hi]
            _n_in_bounds = len(in_bounds_idx)
            batch_pos_map = {orig_i: b_i for b_i, orig_i in enumerate(in_bounds_idx)}
        th2_off_batch: np.ndarray | None = None
        spks_batch: np.ndarray | None = None
        em_batch_th2: np.ndarray | None = None
        em_batch_w: np.ndarray | None = None
        em_batch_l: np.ndarray | None = None
        em_batch_g: np.ndarray | None = None
        pre_pk_steps: np.ndarray | None = None
        pre_loc_dxs: np.ndarray | None = None
        pre_refl_states: list[dict[str, Any] | None] | None = None

        _prof_extra: dict[str, np.ndarray] = {}
        _batch_pk_step_ev: float | np.ndarray = eff_pk_step
        if _n_in_bounds > 0:
            if _in_idx_arr is not None and _rec_th2_a is not None and _rec_d_a is not None:
                th2_in = np.ascontiguousarray(_rec_th2_a[_in_idx_arr], dtype=np.float64)
                th_in = np.radians(0.5 * th2_in)
                d_in = np.ascontiguousarray(_rec_d_a[_in_idx_arr], dtype=np.float64)
            else:
                th2_in = np.array([refl_records[i][5] for i in in_bounds_idx], dtype=np.float64)
                th_in = np.radians(0.5 * th2_in)
                d_in_all = all(refl_records[i][4] is not None for i in in_bounds_idx)
                d_in = np.array([refl_records[i][4] for i in in_bounds_idx], dtype=np.float64) if d_in_all else None

            need_pre_pk_step = bool(
                has_dyn_pk_step
                or (
                    (phase_ctx.pk_xo_param is not None or float(np.max(th2_in)) > 180.0)
                    and (phase_ctx.x_calculation_step is None or phase_ctx.x_calculation_step <= 0.0)
                )
            )
            if need_pre_pk_step:
                n_in = _n_in_bounds
                is_unif_pre, _x0_pre, _invdx_pre, nx_pre = _grid_uniform_params(x_eval)
                if is_unif_pre or x_eval.size < 2:
                    pre_loc_dxs = np.full(n_in, float(grid_dx), dtype=np.float64)
                else:
                    pos_pre = np.searchsorted(x_eval, th2_in)
                    dx_pre = np.empty(n_in, dtype=np.float64)
                    m_lo_p = pos_pre <= 0
                    m_hi_p = pos_pre >= nx_pre
                    m_mid_p = ~(m_lo_p | m_hi_p)
                    if np.any(m_lo_p):
                        dx_pre[m_lo_p] = float(x_eval[1] - x_eval[0])
                    if np.any(m_hi_p):
                        dx_pre[m_hi_p] = float(x_eval[-1] - x_eval[-2])
                    if np.any(m_mid_p):
                        pm_p = pos_pre[m_mid_p]
                        dx_pre[m_mid_p] = x_eval[pm_p] - x_eval[pm_p - 1]
                    pre_loc_dxs = np.where(dx_pre > 0.0, dx_pre, float(grid_dx))

                conv_s_static = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
                if has_dyn_pk_step:
                    cs_p_b = phase_ctx.conv_step_param
                    if cs_p_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.conv_raw, ParamDef):
                        cs_p_b = phase_ctx._peak_type_template.conv_raw
                    xc_p_b = phase_ctx.x_calc_step_param
                    if xc_p_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.x_calc_raw, ParamDef):
                        xc_p_b = phase_ctx._peak_type_template.x_calc_raw

                    fast_yobs_dx = (
                        doc is not None
                        and (cs_p_b is None or cs_p_b.expr is None)
                        and xc_p_b is not None
                        and isinstance(xc_p_b.expr, CallNode)
                        and xc_p_b.expr.func == "Yobs_dx_at"
                        and len(xc_p_b.expr.args) == 1
                        and isinstance(xc_p_b.expr.args[0], VarNode)
                        and xc_p_b.expr.args[0].name in ("Xo", "2Th")
                    )
                    if fast_yobs_dx:
                        pre_pk_steps = np.where(pre_loc_dxs > 0.0, pre_loc_dxs, eff_pk_step * conv_s_static) / conv_s_static
                        pre_refl_states = None
                    else:
                        if not in_bounds_idx and _in_idx_arr is not None:
                            in_bounds_idx = _in_idx_arr.tolist()
                        pre_pk_steps = np.empty(n_in, dtype=np.float64)
                        pre_refl_states = [None] * n_in
                        for b_i, orig_i in enumerate(in_bounds_idx):
                            hv_i, kv_i, lv_i, _m_i, d_v_i, th2_v_i, _f2_i, _base_i = refl_records[orig_i]
                            th_r_i = float(th_in[b_i])
                            hkl_i = (
                                (float(hv_i), float(kv_i), float(lv_i))
                                if (hv_i is not None and kv_i is not None and lv_i is not None)
                                else None
                            )
                            st_i = _make_refl_state(
                                th_r_i, th2_v_i, d_v_i, hkl_i, tex_per_refl[orig_i], orig_i, None
                            )
                            pk_s_i, loc_dx_i = _eval_reflection_pk_step(
                                phase_ctx,
                                x_eval,
                                th2_v_i,
                                th_r_i,
                                d_v_i,
                                st_i,
                                lam_ref,
                                eff_pk_step,
                                grid_dx,
                                callbacks,
                                hkl=hkl_i,
                            )
                            st_i["Peak_Calculation_Step"] = pk_s_i
                            pre_refl_states[b_i] = st_i
                            pre_pk_steps[b_i] = pk_s_i
                            pre_loc_dxs[b_i] = loc_dx_i
                else:
                    if phase_ctx.x_calculation_step is None or phase_ctx.x_calculation_step <= 0.0:
                        if phase_ctx.pk_xo_param is not None:
                            pre_pk_steps = pre_loc_dxs / conv_s_static
                        else:
                            pre_pk_steps = np.where(th2_in > 180.0, pre_loc_dxs / conv_s_static, eff_pk_step)
                    else:
                        pre_pk_steps = np.full(n_in, eff_pk_step, dtype=np.float64)

            _batch_pk_step_ev = pre_pk_steps if pre_pk_steps is not None else eff_pk_step
            if doc is not None:
                if _in_idx_arr is not None and _rec_h_a is not None and _rec_k_a is not None and _rec_l_a is not None:
                    hkl_in = np.column_stack((_rec_h_a[_in_idx_arr], _rec_k_a[_in_idx_arr], _rec_l_a[_in_idx_arr]))
                else:
                    hkl_in_all = all(
                        refl_records[i][0] is not None and refl_records[i][1] is not None and refl_records[i][2] is not None
                        for i in in_bounds_idx
                    )
                    hkl_in = (
                        np.array([[refl_records[i][0], refl_records[i][1], refl_records[i][2]] for i in in_bounds_idx], dtype=np.float64)
                        if hkl_in_all
                        else None
                    )
                tex_in = (
                    {k: arr[_in_idx_arr if _in_idx_arr is not None else in_bounds_idx] for k, arr in tex_batch_map.items()}
                    if tex_batch_map
                    else None
                )
                idl_extra: dict[str, np.ndarray] | None = None
                if (idl_per_refl is not None or (_idl_arr_all is not None and _off_arr_all is not None)) and idl_names:
                    if _in_idx_arr is not None and _idl_arr_all is not None and _off_arr_all is not None:
                        idl_arr_in = np.ascontiguousarray(_idl_arr_all[_in_idx_arr], dtype=np.float64)
                        off_arr_in = np.ascontiguousarray(_off_arr_all[_in_idx_arr], dtype=np.float64)
                    else:
                        idl_arr_in = np.array([idl_per_refl[i][0] for i in in_bounds_idx], dtype=np.float64)
                        off_arr_in = np.array([idl_per_refl[i][1] for i in in_bounds_idx], dtype=np.float64)
                    idl_extra = {nm: idl_arr_in for nm in idl_names}
                    idl_extra["__hkl_I_d2Th_dL_offset__"] = off_arr_in
                if tex_in:
                    _prof_extra.update(tex_in)
                if idl_extra:
                    _prof_extra.update(idl_extra)
                if hkl_in is not None:
                    _prof_extra["H"] = hkl_in[:, 0]
                    _prof_extra["K"] = hkl_in[:, 1]
                    _prof_extra["L"] = hkl_in[:, 2]

            if corr_spec is not None and doc is not None:
                batch_pk_step: float | np.ndarray = _batch_pk_step_ev
                th2_off_batch = evaluate_phase_th2_offset_batch(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad_arr=th_in,
                    hkl_arr=hkl_in,
                    d_spacing_arr=d_in,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=base_state,
                    callbacks=callbacks,
                    eval_cache=phase_cache,
                    peak_calc_step=batch_pk_step,
                    extra_array_vars=idl_extra,
                )
                spks_batch = evaluate_phase_scale_pks_batch(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad_arr=th_in,
                    hkl_arr=hkl_in,
                    d_spacing_arr=d_in,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=base_state,
                    texture_values_batch=tex_in,
                    callbacks=callbacks,
                    eval_cache=phase_cache,
                    peak_calc_step=batch_pk_step,
                    extra_array_vars=idl_extra,
                )

            if (
                phase_ctx.phase_kind != "xo_Is"
                and phase_ctx.pk_xo_param is None
                and lam_ref > 0.0
                and d_in is not None
                and np.all(d_in > 0.0)
            ):
                em_batch_th2, em_batch_w, em_batch_l, em_batch_g = em.project_d_spacings_batch(d_in)
            elif not (not em.no_th_dependence and em.effective_wavelength() == 0.0):
                em_batch_th2, em_batch_w, em_batch_l, em_batch_g = em.project_two_thetas_batch(th2_in)
            else:
                _lo_em = np.asarray(em._lo_arr, dtype=np.float64)
                em_batch_th2 = th2_in[:, None] + _lo_em[None, :]
                em_batch_w = np.asarray(em._la_arr, dtype=np.float64)
                em_batch_l = np.zeros_like(em_batch_th2)
                em_batch_g = np.zeros_like(em_batch_th2)

        n_em_lines = len(em.lines)
        lh_ratios = [
            (float(em.lines[k_l].lh) / ref_lh_orig) if ref_lh_orig > 0.0 else 1.0
            for k_l in range(n_em_lines)
        ]
        # Queued per-emission-line PeakBuffer synthesis jobs (when line_buffers is active)
        pb_line_queues: list[list[tuple[float, float, float, int, int]]] | None = (
            [[] for _ in range(n_em_lines)] if line_buffers is not None else None
        )
        idl_pb_queues: dict[tuple[int, int], list[tuple[float, float, float, int, int]]] | None = (
            {} if can_use_idl_bucket_buffer else None
        )
        idl_pb_arr_queues: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        # Precomputed line-0 base_pt fallback when bound_pt exists and not hkl-dependent
        can_fast_pt_ops = (
            not phase_ctx.has_hkl_dependent_profile
            and bound_pt is not None
            and bound_conv is not None
        )
        ops_batch_rows: list[tuple[ConvOp, ...]] | None = None
        if (
            _n_in_bounds > 0
            and doc is not None
            and line_buffers is None
            and not can_use_idl_bucket_buffer
            and bound_conv is not None
            and (abs(float(lam_ref)) > 1e-12 or d_in is not None)
        ):
            try:
                ops_batch_rows = bound_conv.ops_batch(
                    th_in,
                    peak_calc_step=_batch_pk_step_ev,
                    d_spacing_arr=d_in,
                    extra_array_vars=_prof_extra or None,
                )
            except Exception:
                ops_batch_rows = None
        _pt_fast_const = bound_pt is not None and bound_pt.const_spec is not None
        need_refl_state = bool(
            doc is not None
            and (
                (
                    not can_fast_pt_ops
                    and not can_use_idl_bucket_buffer
                    and line_buffers is None
                    and not (_pt_fast_const and ops_batch_rows is not None)
                )
                or phase_ctx.has_hkl_dependent_wppm
                or phase_ctx._has_angle_dependent_wppm
                or em.absorption_edge is not None
                or ((idl_per_refl is not None or _idl_arr_all is not None) and not can_use_idl_bucket_buffer)
                or (has_dyn_pk_step and pre_refl_states is not None)
            )
        )
        cached_wppm_ops: tuple[WppmConvOp, ...] = (
            _wrap_cached_wppm_ops(phase_ctx.wppm_ops)
            if phase_ctx.wppm_ops and not (phase_ctx.has_hkl_dependent_wppm or phase_ctx._has_angle_dependent_wppm)
            else ()
        )
        wppm_micro_spec: MicrostructureSpec | None = None
        wppm_scope_chain: Sequence[AstNode] | None = None
        wppm_resolved_lam: float | None = None
        if doc is not None and (phase_ctx.has_hkl_dependent_wppm or phase_ctx._has_angle_dependent_wppm):
            wppm_micro_spec = extract_microstructure_from_ast(
                doc,
                phase_node=phase_node,
                xdd_node=xdd_node,
                state=base_state,
                cell=phase_ctx.cell,
            )
            wppm_scope_chain = _build_micro_scope_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
            wppm_resolved_lam = _resolve_micro_lam_from_ast(
                wppm_scope_chain, doc, state=base_state, lam_a=lam_ref
            )

        is_unif, x0_g, inv_dx, n_x = _grid_uniform_params(x_eval)

        from crystra.physics._native_bridge import (
            PEAK_KIND_MAP as _PEAK_KIND_MAP,
            get_native_physics as _get_native_physics,
            pack_abs_edge_native as _pack_abs_edge_native,
            populate_peak_buffer_anchors_native as _populate_pb_anchors_native,
            synthesize_phase_unbuffered_native as _synth_unbuf_native,
        )

        _phys_sim = _get_native_physics()
        _ae_packed_sim = (
            _pack_abs_edge_native(em, doc, phase_node)
            if (_phys_sim is not None and getattr(em, "lo_th_evals", None) is None)
            else None
        )
        _native_unbuf_items: list[tuple[Any, ...]] = []
        _native_pb_meta: dict[int, tuple[PeakBuffer, int, dict[str, Any] | None]] = {}

        def _can_native_unbuf_refl(
            pt_cand: PeakTypeSpec,
            ops_cand: Sequence[ConvOp],
            wppm_cand: Sequence[WppmConvOp],
        ) -> bool:
            if _phys_sim is None or _ae_packed_sim is None:
                return False
            if pt_cand.kind not in _PEAK_KIND_MAP:
                return False
            if any(isinstance(op, (StackOp, ModifyPeakOp)) for op in ops_cand):
                return False
            if wppm_cand and any(getattr(wop, "_native_wppm_shape", None) is None for wop in wppm_cand):
                return False
            return True

        _vec_idl_pb_done = False
        if (
            not collect_peaks
            and line_buffers is None
            and not can_use_idl_bucket_buffer
            and _n_in_bounds > 0
            and _phys_sim is not None
            and _ae_packed_sim is not None
            and bound_pt is not None
            and not has_non_buf_ops
            and (
                not (phase_ctx.wppm_ops or phase_ctx.has_hkl_dependent_wppm or getattr(phase_ctx, "_has_angle_dependent_wppm", False))
                or (not phase_ctx.has_hkl_dependent_wppm and not getattr(phase_ctx, "_has_angle_dependent_wppm", False) and all(getattr(wop, "_native_wppm_shape", None) is not None for wop in phase_ctx.wppm_ops))
            )
            and th2_off_batch is not None
            and spks_batch is not None
            and em_batch_th2 is not None
            and em_batch_w is not None
            and (not has_dyn_pk_step or pre_refl_states is None)
        ):
            _pt_b_res = None
            try:
                _pt_b_res = bound_pt.eval_batch(
                    th_in,
                    peak_calc_step=_batch_pk_step_ev,
                    d_spacing_arr=d_in,
                    extra_array_vars=_prof_extra or None,
                )
            except Exception:
                _pt_b_res = None
            if _pt_b_res is not None:
                _pt_p_b, _pt_l_b, _pt_g_b, _pt_k_b, _pt_fl_b = _pt_b_res
                _pk_ki_b = _PEAK_KIND_MAP.get(_pt_k_b)
                _ops_b_list: list[tuple[ConvOp, ...]] | None = None
                _ops_empty_fast = False
                if bound_conv is None or getattr(bound_conv, "static_ops", None) == ():
                    _ops_empty_fast = True
                elif ops_batch_rows is not None:
                    _ops_b_list = ops_batch_rows
                if _pk_ki_b is not None and (_ops_empty_fast or _ops_b_list is not None):
                    if _in_idx_arr is not None and _rec_base_i_a is not None:
                        _base_i_u = _rec_base_i_a[_in_idx_arr]
                    else:
                        _base_i_u = np.array([refl_records[i][7] for i in in_bounds_idx], dtype=np.float64)
                    _wt_u_all = _base_i_u * spks_batch
                    _nz_u = _wt_u_all != 0.0
                    _n_nz = int(np.count_nonzero(_nz_u))
                    if _n_nz == 0:
                        _vec_idl_pb_done = True
                    else:
                        from crystra.physics._native_bridge import pack_conv_ops_batch as _pack_conv_ops_sim

                        _all_nz = (_n_nz == _n_in_bounds)
                        _packed_ops_u = None
                        if _ops_empty_fast:
                            _packed_ops_u = (
                                np.zeros(_n_nz + 1, dtype=np.int32),
                                np.empty(0, dtype=np.int32),
                                np.empty((0, 8), dtype=np.float64),
                                np.empty((0, 4), dtype=np.int32),
                                np.empty((0, 3), dtype=np.float64),
                                None,
                                None,
                                None,
                            )
                        else:
                            assert _ops_b_list is not None
                            _ops_nz = _ops_b_list if _all_nz else [_ops_b_list[bi] for bi in np.flatnonzero(_nz_u)]
                            if not any(isinstance(op, (StackOp, ModifyPeakOp)) for op in _ops_nz[0]):
                                _pk_steps_u_full = (
                                    pre_pk_steps
                                    if pre_pk_steps is not None
                                    else np.full(_n_in_bounds, float(eff_pk_step), dtype=np.float64)
                                )
                                _packed_ops_u = _pack_conv_ops_sim(
                                    _ops_nz,
                                    dx_per_item=_pk_steps_u_full if _all_nz else _pk_steps_u_full[_nz_u],
                                    rs_mm=phase_ctx.rs_mm,
                                    rp_mm=phase_ctx.rp_mm,
                                    phys_mod=_phys_sim,
                                    allow_precomputed_ft_ud=True,
                                )
                        if _packed_ops_u is not None:
                            if _all_nz:
                                _th2_nz = np.ascontiguousarray(th2_in, dtype=np.float64)
                                _off_nz = np.ascontiguousarray(th2_off_batch, dtype=np.float64)
                                _wt_nz = np.ascontiguousarray(_wt_u_all, dtype=np.float64)
                                _pk_steps_nz = (
                                    np.ascontiguousarray(pre_pk_steps, dtype=np.float64)
                                    if pre_pk_steps is not None
                                    else np.full(_n_nz, float(eff_pk_step), dtype=np.float64)
                                )
                                if pre_loc_dxs is not None:
                                    _loc_dxs_nz = np.ascontiguousarray(pre_loc_dxs, dtype=np.float64)
                                elif is_unif:
                                    _loc_dxs_nz = np.full(_n_nz, float(grid_dx), dtype=np.float64)
                                else:
                                    _loc_dxs_nz = np.array(
                                        [_local_grid_dx(x_eval, float(v), grid_dx) for v in _th2_nz],
                                        dtype=np.float64,
                                    )
                            else:
                                _th2_nz = np.ascontiguousarray(th2_in[_nz_u], dtype=np.float64)
                                _off_nz = np.ascontiguousarray(th2_off_batch[_nz_u], dtype=np.float64)
                                _wt_nz = np.ascontiguousarray(_wt_u_all[_nz_u], dtype=np.float64)
                                _pk_steps_nz = (
                                    np.ascontiguousarray(pre_pk_steps[_nz_u], dtype=np.float64)
                                    if pre_pk_steps is not None
                                    else np.full(_n_nz, float(eff_pk_step), dtype=np.float64)
                                )
                                if pre_loc_dxs is not None:
                                    _loc_dxs_nz = np.ascontiguousarray(pre_loc_dxs[_nz_u], dtype=np.float64)
                                elif is_unif:
                                    _loc_dxs_nz = np.full(_n_nz, float(grid_dx), dtype=np.float64)
                                else:
                                    _loc_dxs_nz = np.array(
                                        [_local_grid_dx(x_eval, float(v), grid_dx) for v in _th2_nz],
                                        dtype=np.float64,
                                    )
                            _unb_nz = np.full(
                                _n_nz,
                                1 if (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is") else 0,
                                dtype=np.int8,
                            )
                            if _all_nz:
                                _em_th2_nz = np.ascontiguousarray(em_batch_th2, dtype=np.float64)
                                _em_l_nz = np.ascontiguousarray(em_batch_l, dtype=np.float64)
                                _em_g_nz = np.ascontiguousarray(em_batch_g, dtype=np.float64)
                                _pt_p_nz = np.ascontiguousarray(_pt_p_b, dtype=np.float64)
                                _pt_l_nz = np.ascontiguousarray(_pt_l_b, dtype=np.float64)
                                _pt_g_nz = np.ascontiguousarray(_pt_g_b, dtype=np.float64)
                            else:
                                _em_th2_nz = np.ascontiguousarray(em_batch_th2[_nz_u], dtype=np.float64)
                                _em_l_nz = np.ascontiguousarray(em_batch_l[_nz_u], dtype=np.float64)
                                _em_g_nz = np.ascontiguousarray(em_batch_g[_nz_u], dtype=np.float64)
                                _pt_p_nz = np.ascontiguousarray(_pt_p_b[_nz_u], dtype=np.float64)
                                _pt_l_nz = np.ascontiguousarray(_pt_l_b[_nz_u], dtype=np.float64)
                                _pt_g_nz = np.ascontiguousarray(_pt_g_b[_nz_u], dtype=np.float64)
                            _ymin_u = (
                                float(em.ymin_on_ymax)
                                if (em.ymin_on_ymax is not None and phase_ctx.pk_xo_param is None)
                                else -1.0
                            )
                            _has_ae_u, _ae_p_u = _ae_packed_sim
                            _phys_sim.synthesize_phase_unbuffered(
                                np.ascontiguousarray(x_eval, dtype=np.float64),
                                _th2_nz,
                                _off_nz,
                                _wt_nz,
                                _pk_steps_nz,
                                _loc_dxs_nz,
                                _unb_nz,
                                float(phase_ctx.rs_mm),
                                float(phase_ctx.rp_mm),
                                float(lam_ref),
                                _ymin_u,
                                _em_th2_nz,
                                np.ascontiguousarray(em._la_arr, dtype=np.float64),
                                _em_l_nz,
                                _em_g_nz,
                                np.asarray(lh_ratios, dtype=np.float64),
                                np.ascontiguousarray(em._lo_arr, dtype=np.float64),
                                int(_pk_ki_b),
                                bool(_pt_fl_b[0]),
                                bool(_pt_fl_b[1]),
                                bool(_pt_fl_b[2]),
                                bool(_pt_fl_b[3]),
                                _pt_p_nz,
                                _pt_l_nz,
                                _pt_g_nz,
                                _packed_ops_u[0],
                                _packed_ops_u[1],
                                _packed_ops_u[2],
                                _packed_ops_u[3],
                                _packed_ops_u[4],
                                bool(_has_ae_u),
                                _ae_p_u,
                                np.zeros(_n_nz + 1, dtype=np.int32),
                                np.empty(0, dtype=np.int32),
                                np.empty((0, 12), dtype=np.float64),
                                np.empty(0, dtype=np.int8),
                                y_calc,
                                _packed_ops_u[5],
                                _packed_ops_u[6],
                                _packed_ops_u[7],
                            )
                            _vec_idl_pb_done = True

        if (
            not _vec_idl_pb_done
            and not collect_peaks
            and idl_pb_queues is not None
            and _n_in_bounds > 0
            and (
                base_pt is None
                or base_pt.kind == "fp"
                or (
                    phase_ctx.pk_xo_param is None
                    and x_max <= 180.0
                    and (fpa_spec is None or fpa_spec.aberration_range_change_allowed is None)
                    and not (base_pt is not None and not base_pt.numerical_area and base_pt.kind in ("pv", "spv", "pvii", "spvii") and (fpa_spec is None or not fpa_spec.ops) and bound_conv is None)
                )
            )
            and em.absorption_edge is None
            and not has_non_buf_ops
            and th2_off_batch is not None
            and spks_batch is not None
            and em_batch_th2 is not None
            and em_batch_w is not None
            and (idl_per_refl is not None or (_idl_arr_all is not None and _in_idx_arr is not None))
        ):
            _base_i_in = (
                np.ascontiguousarray(_rec_base_i_a[_in_idx_arr], dtype=np.float64)
                if (_in_idx_arr is not None and _rec_base_i_a is not None)
                else np.array([refl_records[i][7] for i in in_bounds_idx], dtype=np.float64)
            )
            _int_in = _base_i_in * spks_batch
            _nz_m = _int_in != 0.0
            if np.any(_nz_m):
                _th2_off_nz = th2_off_batch[_nz_m]
                _int_nz = _int_in[_nz_m]
                _em_th2_nz = em_batch_th2[_nz_m]
                _idl_nz = (
                    idl_arr_in[_nz_m]
                    if (idl_extra is not None and idl_names)
                    else (
                        np.ascontiguousarray(_idl_arr_all[_in_idx_arr][_nz_m], dtype=np.float64)
                        if (_in_idx_arr is not None and _idl_arr_all is not None)
                        else np.array([idl_per_refl[in_bounds_idx[bi]][0] for bi in np.flatnonzero(_nz_m)], dtype=np.float64)
                    )
                )
                _q_idl_nz = np.rint(_idl_nz / idl_bucket_step).astype(np.int64)
                _n_nz_q = int(_q_idl_nz.size)
                if _n_nz_q > 1:
                    _ord_q = np.argsort(_q_idl_nz, kind="mergesort")
                    _q_sorted = _q_idl_nz[_ord_q]
                    _th2_off_so = _th2_off_nz[_ord_q]
                    _int_so = _int_nz[_ord_q]
                    _em_so = _em_th2_nz[_ord_q]
                    _split_pos = np.flatnonzero(_q_sorted[1:] != _q_sorted[:-1]) + 1
                    _grp_starts = [0, *_split_pos.tolist()]
                    _grp_ends = [*_split_pos.tolist(), _n_nz_q]
                    _uniq_qs_list = [_q_sorted[s_g] for s_g in _grp_starts]
                else:
                    _th2_off_so = _th2_off_nz
                    _int_so = _int_nz
                    _em_so = _em_th2_nz
                    _grp_starts = [0]
                    _grp_ends = [_n_nz_q]
                    _uniq_qs_list = [_q_idl_nz[0]]

                _idl_geom_cache: list[Any] = []
                _prev_idl_blist = next(iter(idl_line_buffers.values()), None)
                for _g_idx, _q_np in enumerate(_uniq_qs_list):
                    _q_i = int(_q_np)
                    _b_list = idl_line_buffers.get(_q_i)
                    if _b_list is None:
                        _idl_val_q = _q_i * idl_bucket_step
                        _b_list = _build_line_peak_buffers(
                            em=em,
                            phase_ctx=phase_ctx,
                            fpa_spec=fpa_spec,
                            base_pt=base_pt,
                            eff_pk_step=eff_pk_step,
                            grid_dx=grid_dx,
                            lam_ref=lam_ref,
                            base_state=base_state,
                            extra_state={_nm: _idl_val_q for _nm in idl_bucket_names},
                            ignore_based_on=True,
                            x_min_grid=(float(np.min(x_eval)) if x_eval.size > 0 else None),
                            geom_cache=_idl_geom_cache,
                            template_buffers=_prev_idl_blist,
                        )
                        idl_line_buffers[_q_i] = _b_list
                        if _prev_idl_blist is None:
                            _prev_idl_blist = _b_list
                    _g_lo = _grp_starts[_g_idx]
                    _g_hi = _grp_ends[_g_idx]
                    _off_q = _th2_off_so[_g_lo:_g_hi]
                    _int_q = _int_so[_g_lo:_g_hi]
                    _em_q = _em_so[_g_lo:_g_hi]
                    for k_line in range(n_em_lines):
                        pb_k = _b_list[k_line]
                        if pb_k.is_noop:
                            continue
                        w_k = float(em_batch_w[k_line])
                        if w_k == 0.0:
                            continue
                        hw = float(pb_k.half_window_deg)
                        _th2_l0_v = _em_q[:, k_line]
                        _tth_k_v = _th2_l0_v + _off_q
                        _val_m = np.isfinite(_th2_l0_v) & (_tth_k_v + hw >= x_min) & (_tth_k_v - hw <= x_max)
                        if not np.any(_val_m):
                            continue
                        _th2_l0_s = _th2_l0_v[_val_m]
                        _off_s = _off_q[_val_m]
                        _tth_s = _tth_k_v[_val_m]
                        _wt_s = _int_q[_val_m] * w_k
                        _tth_lo_s = _tth_s - hw
                        _tth_hi_s = _tth_s + hw
                        c_members = getattr(pb_k, "_cluster_members", None)
                        if c_members is not None and len(c_members) > 1:
                            _em_s = _em_q[_val_m]
                            for j_m in c_members:
                                _tj = _em_s[:, j_m] + _off_s
                                _fin_j = np.isfinite(_tj)
                                if np.any(_fin_j):
                                    _tth_lo_s = np.where(_fin_j, np.minimum(_tth_lo_s, _tj - hw), _tth_lo_s)
                                    _tth_hi_s = np.where(_fin_j, np.maximum(_tth_hi_s, _tj + hw), _tth_hi_s)
                        if is_unif:
                            _ilo_s = np.ceil((_tth_lo_s - x0_g) * inv_dx - 1e-12).astype(np.int64)
                            _ilo_s[_ilo_s < 0] = 0
                            _ilo_s[_ilo_s > n_x] = n_x
                            _ihi_s = np.floor((_tth_hi_s - x0_g) * inv_dx + 1e-12).astype(np.int64) + 1
                            _ihi_s[_ihi_s < 0] = 0
                            _ihi_s[_ihi_s > n_x] = n_x
                        else:
                            _ilo_s = np.searchsorted(x_eval, _tth_lo_s, side="left")
                            _ihi_s = np.searchsorted(x_eval, _tth_hi_s, side="right")
                        _keep_s = _ihi_s > _ilo_s
                        if np.any(_keep_s):
                            _jk = (_q_i, k_line)
                            _prev_arr_q = idl_pb_arr_queues.get(_jk)
                            _new_tup = (
                                np.ascontiguousarray(_th2_l0_s[_keep_s], dtype=np.float64),
                                np.ascontiguousarray(_off_s[_keep_s], dtype=np.float64),
                                np.ascontiguousarray(_wt_s[_keep_s], dtype=np.float64),
                                np.ascontiguousarray(_ilo_s[_keep_s], dtype=np.int64),
                                np.ascontiguousarray(_ihi_s[_keep_s], dtype=np.int64),
                            )
                            if _prev_arr_q is None:
                                idl_pb_arr_queues[_jk] = _new_tup
                            else:
                                idl_pb_arr_queues[_jk] = tuple(
                                    np.concatenate((_pa, _na)) for _pa, _na in zip(_prev_arr_q, _new_tup)
                                )  # type: ignore[assignment]
                            _native_pb_meta[id(pb_k)] = (
                                pb_k,
                                k_line,
                                {_nm: _q_i * idl_bucket_step for _nm in idl_bucket_names},
                            )
            _vec_idl_pb_done = True

        if not _vec_idl_pb_done and _vec_recs_ok and not refl_records and used_hkls is not None and _f2_a_saved is not None:
            assert _rec_d_a is not None and _rec_th2_a is not None and _rec_base_i_a is not None
            refl_records = list(
                zip(
                    (_rec_h_a.astype(np.int64) if _rec_h_a is not None else used_hkls.h).tolist(),
                    (_rec_k_a.astype(np.int64) if _rec_k_a is not None else used_hkls.k).tolist(),
                    (_rec_l_a.astype(np.int64) if _rec_l_a is not None else used_hkls.l).tolist(),
                    (_mult_a_saved.astype(np.int64) if _mult_a_saved is not None else used_hkls.mult).tolist(),
                    _rec_d_a.tolist(),
                    _rec_th2_a.tolist(),
                    _f2_a_saved.tolist(),
                    _rec_base_i_a.tolist(),
                )
            )
            if not tex_per_refl:
                tex_per_refl = [{} for _ in refl_records]
            if _idl_arr_all is not None and _off_arr_all is not None and idl_per_refl is None:
                idl_per_refl = list(zip(_idl_arr_all.tolist(), _off_arr_all.tolist()))

        if not _vec_idl_pb_done and _in_idx_arr is not None and not batch_pos_map:
            if not in_bounds_idx:
                in_bounds_idx = _in_idx_arr.tolist()
            batch_pos_map = {orig_i: b_i for b_i, orig_i in enumerate(in_bounds_idx)}
        for idx, (hv, kv, lv, mult_i, d_val, th2_0, f2_val, base_i) in (() if _vec_idl_pb_done else enumerate(refl_records)):
            b_idx = batch_pos_map.get(idx)
            if b_idx is None:
                continue

            th_r = math.radians(0.5 * th2_0)
            tex_vals = tex_per_refl[idx]
            hkl_tup = (float(hv), float(kv), float(lv)) if (hv is not None and kv is not None and lv is not None) else None
            refl_pk_step = float(pre_pk_steps[b_idx]) if pre_pk_steps is not None else eff_pk_step
            refl_loc_dx = (
                float(pre_loc_dxs[b_idx])
                if pre_loc_dxs is not None
                else (grid_dx if is_unif else _local_grid_dx(x_eval, th2_0, grid_dx))
            )

            if th2_off_batch is not None and spks_batch is not None:
                th2_off = float(th2_off_batch[b_idx])
                spks = float(spks_batch[b_idx])
                refl_state: dict[str, Any] | None = (
                    pre_refl_states[b_idx] if pre_refl_states is not None else None
                )
            else:
                refl_state = (
                    pre_refl_states[b_idx]
                    if (pre_refl_states is not None and pre_refl_states[b_idx] is not None)
                    else _make_refl_state(th_r, th2_0, d_val, hkl_tup, tex_vals, idx, refl_pk_step)
                )

                if corr_spec is not None and doc is not None:
                    th2_off = evaluate_phase_th2_offset(
                        corr_spec,
                        doc,
                        phase_node=phase_node,
                        xdd_node=xdd_node,
                        th_rad=th_r,
                        hkl=hkl_tup,
                        d_spacing=d_val,
                        cell=phase_ctx.cell,
                        lam_a=lam_ref,
                        state=refl_state,
                        callbacks=callbacks,
                        peak_calc_step=refl_pk_step,
                    )
                    spks = evaluate_phase_scale_pks(
                        corr_spec,
                        doc,
                        phase_node=phase_node,
                        xdd_node=xdd_node,
                        th_rad=th_r,
                        hkl=hkl_tup,
                        d_spacing=d_val,
                        cell=phase_ctx.cell,
                        lam_a=lam_ref,
                        state=refl_state,
                        texture_values=tex_vals or None,
                        callbacks=callbacks,
                        peak_calc_step=refl_pk_step,
                    )
                else:
                    th2_off = 0.0
                    spks = 1.0
                    for tv in tex_vals.values():
                        spks *= tv

            intensity = base_i * spks
            th2_shifted = th2_0 + th2_off
            if collect_peaks:
                peak_records.append(
                    PeakRecord(
                        h=hv,
                        k=kv,
                        l=lv,
                        mult=mult_i,
                        d_spacing=d_val,
                        two_theta_unshifted=th2_0,
                        two_theta_deg=th2_shifted,
                        f2=f2_val,
                        scale_pks=spks,
                        intensity=intensity,
                    )
                )

            if intensity == 0.0:
                continue

            if need_refl_state and refl_state is None:
                refl_state = _make_refl_state(th_r, th2_0, d_val, hkl_tup, tex_vals, idx, refl_pk_step)

            if em_batch_th2 is not None:
                comp_th2_row = em_batch_th2[b_idx]
                comp_w_row = em_batch_w
                comp_l_row = em_batch_l[b_idx]
                comp_g_row = em_batch_g[b_idx]
                comp_obj: EmissionComponent2Th | None = None
            else:
                comp_obj = _project_emission_for_reflection(em, th2_0, d_val, phase_ctx, lam_ref)
                comp_th2_row = comp_obj.two_theta_deg
                comp_w_row = comp_obj.weights
                comp_l_row = comp_obj.fwhm_lor_deg
                comp_g_row = comp_obj.fwhm_gauss_deg

            if refl_state is not None and refl_pk_step is not None:
                refl_state["Peak_Calculation_Step"] = refl_pk_step

            # Evaluate PeakTypeSpec & FpaPipeline ops at unshifted th_r and reflection state
            _using_pb_fast = bool(
                (
                    idl_pb_queues is not None
                    or (pb_line_queues is not None and (base_pt is None or base_pt.kind == "fp"))
                )
                and em.absorption_edge is None
                and not has_non_buf_ops
            )
            if doc is not None:
                if _using_pb_fast:
                    pt_r = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
                    ops_r = fpa_spec.ops if fpa_spec is not None else ()
                elif can_fast_pt_ops:
                    assert bound_pt is not None and bound_conv is not None
                    fast_st = (
                        {"D_spacing": float(d_val)}
                        if (abs(float(lam_ref)) <= 1e-12 and d_val is not None)
                        else None
                    )
                    pt_r = bound_pt.eval_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val, state=fast_st)
                    ops_r: Sequence[ConvOp] = (
                        ops_batch_rows[b_idx]
                        if ops_batch_rows is not None
                        else bound_conv.ops_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val, state=fast_st)
                    )
                elif _pt_fast_const and ops_batch_rows is not None:
                    assert bound_pt is not None and bound_pt.const_spec is not None
                    pt_r = bound_pt.const_spec
                    ops_r = ops_batch_rows[b_idx]
                else:
                    assert refl_state is not None
                    if bound_pt is not None:
                        pt_r = bound_pt.eval_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val, state=refl_state)
                    else:
                        pt_r = PeakTypeSpec.from_ast(
                            None, doc, phase_node=phase_node, xdd_node=xdd_node, th_rad=th_r, state=refl_state
                        )
                    if phase_ctx.has_hkl_dependent_profile:
                        if ops_batch_rows is not None:
                            ops_r = ops_batch_rows[b_idx]
                        elif bound_conv is not None:
                            ops_r = bound_conv.ops_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val, state=refl_state)
                        else:
                            ops_r = _extract_conv_ops_with_defaults(
                                doc,
                                phase_node=phase_node,
                                xdd_node=xdd_node,
                                th_rad=th_r,
                                state=refl_state,
                                peak_calc_step=refl_pk_step,
                                lam_a=lam_ref,
                                rs_mm=phase_ctx.rs_mm,
                                rp_mm=phase_ctx.rp_mm,
                                cap_beam_mode=phase_ctx.capillary_beam_mode,
                                lpsd_spill=phase_ctx.lpsd_spill_correct,
                            )
                    elif bound_conv is not None:
                        ops_r = (
                            ops_batch_rows[b_idx]
                            if ops_batch_rows is not None
                            else bound_conv.ops_at(
                                th_r,
                                peak_calc_step=refl_pk_step,
                                d_spacing=d_val,
                                state=refl_state if abs(float(lam_ref)) <= 1e-12 else None,
                            )
                        )
                    elif fpa_spec is not None:
                        ops_r = fpa_spec.ops_at(th_r, refl_pk_step, d_spacing=d_val)
                    else:
                        ops_r = ()
            else:
                pt_r = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
                ops_r = fpa_spec.ops_at(th_r, refl_pk_step, d_spacing=d_val) if fpa_spec is not None else ()

            # Evaluate WPPM ops per reflection when present
            wppm_r: Sequence[WppmConvOp] = ()
            if phase_ctx.wppm_ops or phase_ctx.has_hkl_dependent_wppm or phase_ctx._has_angle_dependent_wppm:
                if doc is not None and (phase_ctx.has_hkl_dependent_wppm or phase_ctx._has_angle_dependent_wppm):
                    wppm_r = extract_wppm_ops_from_ast(
                        doc,
                        phase_node=phase_node,
                        xdd_node=xdd_node,
                        state=refl_state or base_state,
                        hkl=hkl_tup,
                        d_spacing=d_val,
                        th_rad=th_r,
                        lam_a=lam_ref,
                        cell=phase_ctx.cell,
                        spec=wppm_micro_spec,
                        scope_chain=wppm_scope_chain,
                        resolved_lam=wppm_resolved_lam,
                    )
                else:
                    wppm_r = cached_wppm_ops

            # Handle AbsorptionEdgeSpec (combined emission lines in 2theta before/with FPA)
            if em.absorption_edge is not None:
                if _can_native_unbuf_refl(pt_r, ops_r, wppm_r):
                    _native_unbuf_items.append(
                        (
                            idx,
                            th2_0,
                            th2_off,
                            intensity,
                            refl_pk_step,
                            refl_loc_dx,
                            bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                            comp_th2_row,
                            comp_l_row,
                            comp_g_row,
                            pt_r,
                            ops_r,
                            wppm_r,
                        )
                    )
                    continue
                if comp_obj is None:
                    comp_obj = EmissionComponent2Th(
                        two_theta_deg=comp_th2_row,
                        weights=comp_w_row,
                        fwhm_lor_deg=comp_l_row,
                        fwhm_gauss_deg=comp_g_row,
                        wavelengths_a=em._lo_arr,
                    )
                _accumulate_reflection_with_absorption_edge(
                    y_calc=y_calc,
                    x_eval=x_eval,
                    comp=comp_obj,
                    em=em,
                    pt_r=pt_r,
                    ops_r=ops_r,
                    wppm_r=wppm_r,
                    th_r=th_r,
                    th2_0=th2_0,
                    th2_off=th2_off,
                    intensity=intensity,
                    eff_pk_step=refl_pk_step,
                    rs_mm=phase_ctx.rs_mm,
                    rp_mm=phase_ctx.rp_mm,
                    lam_ref=lam_ref,
                    ref_lh_orig=ref_lh_orig,
                    doc=doc,
                    phase_node=phase_node,
                    refl_state=refl_state or base_state,
                )
                continue

            # Handle generic multi-line ModifyPeakOp on combined emission profile
            if any(isinstance(op, ModifyPeakOp) for op in ops_r):
                if comp_obj is None:
                    comp_obj = EmissionComponent2Th(
                        two_theta_deg=comp_th2_row,
                        weights=comp_w_row,
                        fwhm_lor_deg=comp_l_row,
                        fwhm_gauss_deg=comp_g_row,
                        wavelengths_a=em._lo_arr,
                    )
                _accumulate_reflection_with_modify_peak(
                    y_calc=y_calc,
                    x_eval=x_eval,
                    comp=comp_obj,
                    em=em,
                    pt_r=pt_r,
                    ops_r=ops_r,
                    wppm_r=wppm_r,
                    th_r=th_r,
                    th2_0=th2_0,
                    th2_off=th2_off,
                    intensity=intensity,
                    eff_pk_step=refl_pk_step,
                    rs_mm=phase_ctx.rs_mm,
                    rp_mm=phase_ctx.rp_mm,
                    lam_ref=lam_ref,
                    ref_lh_orig=ref_lh_orig,
                )
                continue

            # Fast batched C++ unbuffered synthesis when PeakBuffer is inactive for this reflection
            if (
                pb_line_queues is None
                and idl_pb_queues is None
                and _can_native_unbuf_refl(pt_r, ops_r, wppm_r)
            ):
                _native_unbuf_items.append(
                    (
                        idx,
                        th2_0,
                        th2_off,
                        intensity,
                        refl_pk_step,
                        refl_loc_dx,
                        bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                        comp_th2_row,
                        comp_l_row,
                        comp_g_row,
                        pt_r,
                        ops_r,
                        wppm_r,
                    )
                )
                continue

            # Standard per-emission-line accumulation on localized window
            for k_line in range(n_em_lines):
                th2_line_0 = float(comp_th2_row[k_line])
                if not math.isfinite(th2_line_0):
                    continue
                tth_k = th2_line_0 + th2_off
                w_k = float(comp_w_row[k_line])
                if w_k == 0.0:
                    continue

                comp_lor = float(comp_l_row[k_line])
                comp_gauss = float(comp_g_row[k_line])
                lh_ratio = lh_ratios[k_line]

                unbounded_x = bool(
                    (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is")
                    or tth_k > 180.0
                )
                if _using_pb_fast and idl_pb_queues is not None:
                    assert idl_per_refl is not None
                    _idl_v_cur = float(idl_per_refl[idx][0]) if idx < len(idl_per_refl) else 0.0
                    q_idl_cur = int(round(_idl_v_cur / idl_bucket_step))
                    _b_list = idl_line_buffers.get(q_idl_cur)
                    if _b_list is None:
                        _idl_val_q = q_idl_cur * idl_bucket_step
                        _b_list = _build_line_peak_buffers(
                            em=em,
                            phase_ctx=phase_ctx,
                            fpa_spec=fpa_spec,
                            base_pt=base_pt,
                            eff_pk_step=eff_pk_step,
                            grid_dx=grid_dx,
                            lam_ref=lam_ref,
                            base_state=base_state,
                            extra_state={_nm: _idl_val_q for _nm in idl_bucket_names},
                            ignore_based_on=True,
                            x_min_grid=(float(np.min(x_eval)) if x_eval.size > 0 else None),
                        )
                        idl_line_buffers[q_idl_cur] = _b_list
                    pb_k = _b_list[k_line]
                    if pb_k.is_noop:
                        continue
                    half_win = pb_k.half_window_deg
                elif _using_pb_fast and pb_line_queues is not None:
                    assert line_buffers is not None
                    pb_k = line_buffers[k_line]
                    if pb_k.is_noop:
                        continue
                    half_win = pb_k.half_window_deg
                else:
                    half_win = _estimate_local_half_window(
                        pt_r=pt_r,
                        ops_r=ops_r,
                        wppm_r=wppm_r,
                        comp_lor=comp_lor,
                        comp_gauss=comp_gauss,
                        lh_ratio=lh_ratio,
                        tth_k=tth_k,
                        rs_mm=phase_ctx.rs_mm,
                        ymin_on_ymax=em.ymin_on_ymax,
                        unbounded_x=unbounded_x,
                        min_step=refl_loc_dx,
                        pk_step_dx=refl_pk_step,
                    )
                if tth_k + half_win < x_min or tth_k - half_win > x_max:
                    continue

                i_lo, i_hi = _fast_bounds(x_eval, tth_k - half_win, tth_k + half_win, is_unif, x0_g, inv_dx, n_x)
                if i_hi <= i_lo:
                    continue

                if pb_line_queues is not None or idl_pb_queues is not None:
                    if pb_line_queues is not None:
                        assert line_buffers is not None
                        pb_k = line_buffers[k_line]
                        q_idl_cur = -1
                    if pb_k.is_noop:
                        continue
                    tth_lo_q = tth_k - half_win
                    tth_hi_q = tth_k + half_win
                    c_members = getattr(pb_k, "_cluster_members", None)
                    if c_members is not None and len(c_members) > 1:
                        for j_m in c_members:
                            tj = float(comp_th2_row[j_m]) + th2_off
                            if math.isfinite(tj):
                                tth_lo_q = min(tth_lo_q, tj - half_win)
                                tth_hi_q = max(tth_hi_q, tj + half_win)
                        i_lo_q, i_hi_q = _fast_bounds(x_eval, tth_lo_q, tth_hi_q, is_unif, x0_g, inv_dx, n_x)
                    else:
                        i_lo_q = i_lo
                        i_hi_q = i_hi
                    bypass_pb = (
                        pt_r.kind != "fp"
                        and half_win > pb_k.half_window_deg + 1e-6
                        and i_hi_q > i_lo_q
                        and (
                            float(x_eval[i_lo_q]) < tth_k - pb_k.half_window_deg
                            or float(x_eval[i_hi_q - 1]) > tth_k + pb_k.half_window_deg
                        )
                    )
                    if not bypass_pb:
                        if i_hi_q > i_lo_q:
                            if pb_line_queues is not None:
                                pb_line_queues[k_line].append((th2_line_0, th2_off, intensity * w_k, i_lo_q, i_hi_q))
                                _native_pb_meta[id(pb_k)] = (pb_k, k_line, None)
                            else:
                                assert idl_pb_queues is not None
                                _jk = (q_idl_cur, k_line)
                                _jq = idl_pb_queues.get(_jk)
                                if _jq is None:
                                    _jq = []
                                    idl_pb_queues[_jk] = _jq
                                _jq.append((th2_line_0, th2_off, intensity * w_k, i_lo_q, i_hi_q))
                                _native_pb_meta[id(pb_k)] = (
                                    pb_k,
                                    k_line,
                                    {_nm: q_idl_cur * idl_bucket_step for _nm in idl_bucket_names},
                                )
                        continue
                    bypass_lines = c_members if (c_members is not None and len(c_members) > 1) else (k_line,)
                    if _can_native_unbuf_refl(pt_r, ops_r, wppm_r):
                        _masked_th2 = np.full(len(comp_th2_row), math.nan, dtype=np.float64)
                        _any_valid_bypass = False
                        for _jm in bypass_lines:
                            _th2_jm = float(comp_th2_row[_jm])
                            if math.isfinite(_th2_jm) and float(comp_w_row[_jm]) != 0.0:
                                _masked_th2[_jm] = _th2_jm
                                _any_valid_bypass = True
                        if _any_valid_bypass:
                            _native_unbuf_items.append(
                                (
                                    idx,
                                    th2_0,
                                    th2_off,
                                    intensity,
                                    refl_pk_step,
                                    refl_loc_dx,
                                    bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                                    _masked_th2,
                                    comp_l_row,
                                    comp_g_row,
                                    pt_r,
                                    ops_r,
                                    wppm_r,
                                )
                            )
                        continue
                    ymin_eff = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
                    for j_m in bypass_lines:
                        th2_j0 = float(comp_th2_row[j_m])
                        if not math.isfinite(th2_j0):
                            continue
                        tth_j = th2_j0 + th2_off
                        w_j = float(comp_w_row[j_m])
                        if w_j == 0.0:
                            continue
                        c_lor_j = float(comp_l_row[j_m])
                        c_gauss_j = float(comp_g_row[j_m])
                        lh_j = lh_ratios[j_m]
                        hw_j = _estimate_local_half_window(
                            pt_r=pt_r,
                            ops_r=ops_r,
                            wppm_r=wppm_r,
                            comp_lor=c_lor_j,
                            comp_gauss=c_gauss_j,
                            lh_ratio=lh_j,
                            tth_k=tth_j,
                            rs_mm=phase_ctx.rs_mm,
                            ymin_on_ymax=em.ymin_on_ymax,
                            unbounded_x=bool(
                                (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is")
                                or tth_j > 180.0
                            ),
                            min_step=refl_loc_dx,
                            pk_step_dx=refl_pk_step,
                        )
                        if tth_j + hw_j < x_min or tth_j - hw_j > x_max:
                            continue
                        j_lo, j_hi = _fast_bounds(x_eval, tth_j - hw_j, tth_j + hw_j, is_unif, x0_g, inv_dx, n_x)
                        if j_hi <= j_lo:
                            continue
                        ymin_ref_j = (
                            (
                                _compute_single_line_ymin_ref_peak_max(
                                    em=em,
                                    x_local=x_eval[j_lo:j_hi] - th2_off,
                                    x0=th2_j0,
                                    th_r=th_r,
                                    ops_r=ops_r,
                                    eff_pk_step=refl_pk_step,
                                    rs_mm=phase_ctx.rs_mm,
                                    rp_mm=phase_ctx.rp_mm,
                                    pt_r=pt_r,
                                    comp_lor=c_lor_j,
                                    comp_gauss=c_gauss_j,
                                    lh_ratio=lh_j,
                                    lam_ref=lam_ref,
                                )
                                if len(em.lines) == 1
                                else _compute_cluster_ymin_ref_peak_max(
                                    em=em,
                                    k_line=j_m,
                                    pt_r=pt_r,
                                    th2_deg=th2_j0,
                                    comp_lors=comp_l_row,
                                    comp_gausss=comp_g_row,
                                    comp_weights=comp_w_row,
                                    lh_ratios=lh_ratios,
                                    lam_ref=lam_ref,
                                )
                            )
                            if ymin_eff is not None
                            else None
                        )
                        if _should_eval_unconvolved(pt_r, ops_r, wppm_r, c_lor_j, c_gauss_j, lh_j, x_eval[j_lo:j_hi], refl_loc_dx, refl_pk_step):
                            prof_loc = _eval_unconvolved_peak_profile(
                                x_eval[j_lo:j_hi] - th2_off,
                                x0=th2_j0,
                                pt_r=pt_r,
                                comp_lor=c_lor_j,
                                comp_gauss=c_gauss_j,
                                lh_ratio=lh_j,
                                loc_dx=refl_loc_dx,
                                pk_step=refl_pk_step,
                                ymin_on_ymax=ymin_eff,
                                ymin_ref_peak_max=ymin_ref_j,
                                ops_r=ops_r,
                            )
                        else:
                            prof_loc = _convolve_peak_pipeline_fast(
                                x_eval[j_lo:j_hi] - th2_off,
                                None,
                                ops_r,
                                x0=th2_j0,
                                th_rad=th_r,
                                peak_calc_step=refl_pk_step,
                                rs=phase_ctx.rs_mm,
                                rp=phase_ctx.rp_mm,
                                peak_type=pt_r,
                                comp_lor_fwhm=c_lor_j,
                                comp_gauss_fwhm=c_gauss_j,
                                lh_ratio=lh_j,
                                normalize_output=_should_normalize_peak_output(pt_r, ops_r, c_lor_j),
                                target_area=1.0,
                                reference_lam_a=lam_ref,
                                ymin_on_ymax=ymin_eff,
                                ymin_ref_peak_max=ymin_ref_j,
                            )
                        y_calc[j_lo:j_hi] += (intensity * w_j) * prof_loc
                elif wppm_r:
                    x_loc = x_eval[i_lo:i_hi]
                    ymin_eff = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
                    ymin_ref_k = (
                        (
                            _compute_single_line_ymin_ref_peak_max(
                                em=em,
                                x_local=x_loc - th2_off,
                                x0=th2_line_0,
                                th_r=th_r,
                                ops_r=ops_r,
                                eff_pk_step=refl_pk_step,
                                rs_mm=phase_ctx.rs_mm,
                                rp_mm=phase_ctx.rp_mm,
                                pt_r=pt_r,
                                comp_lor=comp_lor,
                                comp_gauss=comp_gauss,
                                lh_ratio=lh_ratio,
                                lam_ref=lam_ref,
                            )
                            if len(em.lines) == 1
                            else _compute_cluster_ymin_ref_peak_max(
                                em=em,
                                k_line=k_line,
                                pt_r=pt_r,
                                th2_deg=th2_line_0,
                                comp_lors=comp_l_row,
                                comp_gausss=comp_g_row,
                                comp_weights=comp_w_row,
                                lh_ratios=lh_ratios,
                                lam_ref=lam_ref,
                            )
                        )
                        if ymin_eff is not None
                        else None
                    )
                    prof_loc = _evaluate_line_with_wppm(
                        x_loc=x_loc - th2_off,
                        tth_k=th2_line_0,
                        th_r=th_r,
                        pt_r=pt_r,
                        ops_r=ops_r,
                        wppm_r=wppm_r,
                        comp_lor=comp_lor,
                        comp_gauss=comp_gauss,
                        lh_ratio=lh_ratio,
                        eff_pk_step=refl_pk_step,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        lam_ref=lam_ref,
                        half_win=half_win,
                        ymin_on_ymax=ymin_eff,
                        ymin_ref_peak_max=ymin_ref_k,
                    )
                    y_calc[i_lo:i_hi] += (intensity * w_k) * prof_loc
                else:
                    x_loc = x_eval[i_lo:i_hi]
                    ymin_eff = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
                    ymin_ref_k = (
                        (
                            _compute_single_line_ymin_ref_peak_max(
                                em=em,
                                x_local=x_loc - th2_off,
                                x0=th2_line_0,
                                th_r=th_r,
                                ops_r=ops_r,
                                eff_pk_step=refl_pk_step,
                                rs_mm=phase_ctx.rs_mm,
                                rp_mm=phase_ctx.rp_mm,
                                pt_r=pt_r,
                                comp_lor=comp_lor,
                                comp_gauss=comp_gauss,
                                lh_ratio=lh_ratio,
                                lam_ref=lam_ref,
                            )
                            if len(em.lines) == 1
                            else _compute_cluster_ymin_ref_peak_max(
                                em=em,
                                k_line=k_line,
                                pt_r=pt_r,
                                th2_deg=th2_line_0,
                                comp_lors=comp_l_row,
                                comp_gausss=comp_g_row,
                                comp_weights=comp_w_row,
                                lh_ratios=lh_ratios,
                                lam_ref=lam_ref,
                            )
                        )
                        if ymin_eff is not None
                        else None
                    )
                    if _should_eval_unconvolved(pt_r, ops_r, wppm_r, comp_lor, comp_gauss, lh_ratio, x_loc, refl_loc_dx, refl_pk_step):
                        prof_loc = _eval_unconvolved_peak_profile(
                            x_loc - th2_off,
                            x0=th2_line_0,
                            pt_r=pt_r,
                            comp_lor=comp_lor,
                            comp_gauss=comp_gauss,
                            lh_ratio=lh_ratio,
                            loc_dx=refl_loc_dx,
                            pk_step=refl_pk_step,
                            ymin_on_ymax=ymin_eff,
                            ymin_ref_peak_max=ymin_ref_k,
                            ops_r=ops_r,
                        )
                    else:
                        prof_loc = _convolve_peak_pipeline_fast(
                            x_loc - th2_off,
                            None,
                            ops_r,
                            x0=th2_line_0,
                            th_rad=th_r,
                            peak_calc_step=refl_pk_step,
                            rs=phase_ctx.rs_mm,
                            rp=phase_ctx.rp_mm,
                            peak_type=pt_r,
                            comp_lor_fwhm=comp_lor,
                            comp_gauss_fwhm=comp_gauss,
                            lh_ratio=lh_ratio,
                            normalize_output=_should_normalize_peak_output(pt_r, ops_r, comp_lor),
                            target_area=1.0,
                            reference_lam_a=lam_ref,
                            ymin_on_ymax=ymin_eff,
                            ymin_ref_peak_max=ymin_ref_k,
                        )
                    y_calc[i_lo:i_hi] += (intensity * w_k) * prof_loc

        if _native_unbuf_items:
            assert _phys_sim is not None and _ae_packed_sim is not None
            _has_ae_sim, _ae_params_sim = _ae_packed_sim
            _ok_unbuf = _synth_unbuf_native(
                phys=_phys_sim,
                x_eval=x_eval,
                y_calc=y_calc,
                items=_native_unbuf_items,
                em=em,
                phase_ctx=phase_ctx,
                lam_ref=lam_ref,
                lh_ratios=lh_ratios,
                has_abs_edge=_has_ae_sim,
                abs_edge_params=_ae_params_sim,
            )
            if not _ok_unbuf:
                # Fallback by peak_type group or per-reflection if mixed PeakType or unsupported op
                _ymin_eff_fb = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
                for (
                    _r_idx_fb,
                    _th2_0_fb,
                    _th2_off_fb,
                    _int_fb,
                    _pk_step_fb,
                    _loc_dx_fb,
                    _unb_fb,
                    _c_th2_fb,
                    _c_l_fb,
                    _c_g_fb,
                    _pt_fb,
                    _ops_fb,
                    _wppm_fb,
                ) in _native_unbuf_items:
                    _th_r_fb = math.radians(0.5 * float(_th2_0_fb))
                    if _has_ae_sim:
                        _comp_fb = EmissionComponent2Th(
                            two_theta_deg=_c_th2_fb,
                            weights=em._la_arr,
                            fwhm_lor_deg=_c_l_fb,
                            fwhm_gauss_deg=_c_g_fb,
                            wavelengths_a=em._lo_arr,
                        )
                        _accumulate_reflection_with_absorption_edge(
                            y_calc=y_calc,
                            x_eval=x_eval,
                            comp=_comp_fb,
                            em=em,
                            pt_r=_pt_fb,
                            ops_r=_ops_fb,
                            wppm_r=_wppm_fb,
                            th_r=_th_r_fb,
                            th2_0=_th2_0_fb,
                            th2_off=_th2_off_fb,
                            intensity=_int_fb,
                            eff_pk_step=_pk_step_fb,
                            rs_mm=phase_ctx.rs_mm,
                            rp_mm=phase_ctx.rp_mm,
                            lam_ref=lam_ref,
                            ref_lh_orig=ref_lh_orig,
                            doc=doc,
                            phase_node=phase_node,
                            refl_state=base_state,
                        )
                        continue
                    for _km in range(n_em_lines):
                        _th2_km = float(_c_th2_fb[_km])
                        if not math.isfinite(_th2_km):
                            continue
                        _w_km = float(em._la_arr[_km])
                        if _w_km == 0.0:
                            continue
                        _tth_km = _th2_km + _th2_off_fb
                        _cl_km = float(_c_l_fb[_km])
                        _cg_km = float(_c_g_fb[_km])
                        _lh_km = lh_ratios[_km]
                        _hw_km = _estimate_local_half_window(
                            pt_r=_pt_fb,
                            ops_r=_ops_fb,
                            wppm_r=_wppm_fb,
                            comp_lor=_cl_km,
                            comp_gauss=_cg_km,
                            lh_ratio=_lh_km,
                            tth_k=_tth_km,
                            rs_mm=phase_ctx.rs_mm,
                            ymin_on_ymax=em.ymin_on_ymax,
                            unbounded_x=bool(_unb_fb or _tth_km > 180.0),
                            min_step=_loc_dx_fb,
                            pk_step_dx=_pk_step_fb,
                        )
                        if _tth_km + _hw_km < x_min or _tth_km - _hw_km > x_max:
                            continue
                        _ilo_km, _ihi_km = _fast_bounds(x_eval, _tth_km - _hw_km, _tth_km + _hw_km, is_unif, x0_g, inv_dx, n_x)
                        if _ihi_km <= _ilo_km:
                            continue
                        _xloc_km = x_eval[_ilo_km:_ihi_km] - _th2_off_fb
                        _yref_km = (
                            (
                                _compute_single_line_ymin_ref_peak_max(
                                    em=em,
                                    x_local=_xloc_km,
                                    x0=_th2_km,
                                    th_r=_th_r_fb,
                                    ops_r=_ops_fb,
                                    eff_pk_step=_pk_step_fb,
                                    rs_mm=phase_ctx.rs_mm,
                                    rp_mm=phase_ctx.rp_mm,
                                    pt_r=_pt_fb,
                                    comp_lor=_cl_km,
                                    comp_gauss=_cg_km,
                                    lh_ratio=_lh_km,
                                    lam_ref=lam_ref,
                                )
                                if len(em.lines) == 1
                                else _compute_cluster_ymin_ref_peak_max(
                                    em=em,
                                    k_line=_km,
                                    pt_r=_pt_fb,
                                    th2_deg=_th2_km,
                                    comp_lors=_c_l_fb,
                                    comp_gausss=_c_g_fb,
                                    comp_weights=em._la_arr,
                                    lh_ratios=lh_ratios,
                                    lam_ref=lam_ref,
                                )
                            )
                            if _ymin_eff_fb is not None
                            else None
                        )
                        if _should_eval_unconvolved(_pt_fb, _ops_fb, _wppm_fb, _cl_km, _cg_km, _lh_km, _xloc_km, _loc_dx_fb, _pk_step_fb):
                            _prof_km = _eval_unconvolved_peak_profile(
                                _xloc_km,
                                x0=_th2_km,
                                pt_r=_pt_fb,
                                comp_lor=_cl_km,
                                comp_gauss=_cg_km,
                                lh_ratio=_lh_km,
                                loc_dx=_loc_dx_fb,
                                pk_step=_pk_step_fb,
                                ymin_on_ymax=_ymin_eff_fb,
                                ymin_ref_peak_max=_yref_km,
                                ops_r=_ops_fb,
                            )
                        else:
                            _prof_km = _convolve_peak_pipeline_fast(
                                _xloc_km,
                                None,
                                _ops_fb,
                                x0=_th2_km,
                                th_rad=_th_r_fb,
                                peak_calc_step=_pk_step_fb,
                                rs=phase_ctx.rs_mm,
                                rp=phase_ctx.rp_mm,
                                peak_type=_pt_fb,
                                comp_lor_fwhm=_cl_km,
                                comp_gauss_fwhm=_cg_km,
                                lh_ratio=_lh_km,
                                normalize_output=_should_normalize_peak_output(_pt_fb, _ops_fb, _cl_km),
                                target_area=1.0,
                                reference_lam_a=lam_ref,
                                ymin_on_ymax=_ymin_eff_fb,
                                ymin_ref_peak_max=_yref_km,
                            )
                        y_calc[_ilo_km:_ihi_km] += (_int_fb * _w_km) * _prof_km

        _pb_flush_pairs: list[tuple[PeakBuffer, list[tuple[float, float, float, int, int]]]] = []
        if pb_line_queues is not None and line_buffers is not None:
            for k_line, queue in enumerate(pb_line_queues):
                if queue:
                    _pb_flush_pairs.append((line_buffers[k_line], queue))
        elif idl_pb_queues is not None:
            for (_q_idl_k, k_line), queue in idl_pb_queues.items():
                if queue:
                    _pb_flush_pairs.append((idl_line_buffers[_q_idl_k][k_line], queue))

        _pb_arr_flush_pairs: list[tuple[PeakBuffer, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for (_q_idl_k, k_line), _arr_tup in idl_pb_arr_queues.items():
            _pb_arr_flush_pairs.append((idl_line_buffers[_q_idl_k][k_line], *_arr_tup))
        for pb, queue in _pb_flush_pairs:
            if not (_phys_sim is None and len(queue) == 1):
                _q_arr = np.asarray(queue, dtype=np.float64)
                _pb_arr_flush_pairs.append(
                    (
                        pb,
                        np.ascontiguousarray(_q_arr[:, 0], dtype=np.float64),
                        np.ascontiguousarray(_q_arr[:, 1], dtype=np.float64),
                        np.ascontiguousarray(_q_arr[:, 2], dtype=np.float64),
                        np.ascontiguousarray(_q_arr[:, 3], dtype=np.int64),
                        np.ascontiguousarray(_q_arr[:, 4], dtype=np.int64),
                    )
                )
            else:
                th2_s, off_s, wt_s, i_lo_s, i_hi_s = queue[0]
                pb.evaluate_into(th2_s, x_eval[i_lo_s:i_hi_s] - off_s, y_calc[i_lo_s:i_hi_s], weight=wt_s)

        _multi_pb_done = False
        if _pb_arr_flush_pairs and _phys_sim is not None and len(_pb_arr_flush_pairs) >= 2:
            from crystra.physics._native_bridge import (
                populate_and_synth_multi_pb_anchors_native as _pop_synth_multi_pb,
            )

            _x_eval_c_pb = np.ascontiguousarray(x_eval, dtype=np.float64)
            _multi_pb_done = _pop_synth_multi_pb(
                phys=_phys_sim,
                pb_pairs=_pb_arr_flush_pairs,
                native_pb_meta=_native_pb_meta,
                em=em,
                phase_ctx=phase_ctx,
                fpa_spec=fpa_spec,
                eff_pk_step=eff_pk_step,
                lam_ref=lam_ref,
                x_eval_c=_x_eval_c_pb,
                y_calc=y_calc,
            )
            if _multi_pb_done:
                if (
                    _vec_plan_key_cur is not None
                    and _vec_idl_pb_done
                    and idl_pb_arr_queues
                    and len(_pb_arr_flush_pairs) >= 2
                    and idl_line_buffers
                    and len(_idl_geom_cache) == 6
                    and (phase_node is None or del_val == 0.0)
                    and not has_dyn_pk_step
                ):
                    _pc_map = getattr(self, "_vec_idl_plan_cache", None)
                    if _pc_map is None:
                        _pc_map = {}
                        self._vec_idl_plan_cache = _pc_map  # type: ignore[attr-defined]
                    elif len(_pc_map) > 16:
                        _pc_map.clear()
                    _pc_map[(id(idl_line_buffer_cache), id(doc))] = (
                        _vec_plan_key_cur,
                        float(idl_bucket_step),
                        tuple(idl_bucket_names),
                        float(_idl_geom_cache[4]),
                        list(_idl_geom_cache),
                        [int(_q_np) for _q_np in _uniq_qs_list],
                        dict(idl_pb_arr_queues),
                        next(iter(idl_line_buffers.values())),
                        used_f2,
                    )
                if (
                    _vec_geom_key_cur is not None
                    and _vec_idl_pb_done
                    and _in_idx_arr is not None
                    and _mult_a_saved is not None
                    and doc is not None
                    and used_hkls is not None
                    and not need_pre_pk_step
                    and (phase_node is None or del_val == 0.0)
                    and not has_dyn_pk_step
                    and em_batch_th2 is not None
                    and em_batch_w is not None
                    and idl_bucket_names
                ):
                    _gc_map = getattr(self, "_vec_geom_cache", None)
                    if _gc_map is None:
                        _gc_map = {}
                        self._vec_geom_cache = _gc_map  # type: ignore[attr-defined]
                    elif len(_gc_map) > 4:
                        _gc_map.clear()
                    _gc_map[(id(idl_line_buffer_cache), id(doc))] = (
                        _vec_geom_key_cur,
                        weakref.ref(doc),
                        weakref.ref(used_hkls),
                        tuple(idl_bucket_names),
                        float(_tol_raw),
                        _in_idx_arr,
                        th2_in,
                        th_in,
                        d_in,
                        hkl_in,
                        np.ascontiguousarray(_mult_a_saved[_in_idx_arr], dtype=np.float64),
                        em_batch_th2,
                        em_batch_w,
                        is_unif,
                        x0_g,
                        inv_dx,
                        n_x,
                    )
                _pb_arr_flush_pairs = []

        if _pb_arr_flush_pairs:
            _pb_pt_anchor_cache: dict[tuple[Any, ...], Any] = {}
            if (
                _phys_sim is not None
                and len(_pb_arr_flush_pairs) > 1
                and bound_pt is not None
                and hasattr(bound_pt, "eval_batch")
            ):
                _step0_g = float(_pb_arr_flush_pairs[0][0].peak_buffer_step)
                if _step0_g > 0.0:
                    _th2_min_g = min(float(np.min(_t_a)) for _, _t_a, *_ in _pb_arr_flush_pairs if _t_a.size > 0)
                    _th2_max_g = max(float(np.max(_t_a)) for _, _t_a, *_ in _pb_arr_flush_pairs if _t_a.size > 0)
                    _k_lo_g = math.floor(_th2_min_g / _step0_g) - 1
                    _k_hi_g = math.ceil(_th2_max_g / _step0_g) + 1
                    if 0 < (_k_hi_g - _k_lo_g + 1) <= 8192:
                        _th2_grid_g = np.arange(_k_lo_g, _k_hi_g + 1, dtype=np.float64) * _step0_g
                        _th_rad_grid_g = np.radians(0.5 * _th2_grid_g)
                        _no_ex_pt = (
                            not idl_bucket_names
                            or not hasattr(bound_pt, "uses_extra_keys")
                            or not bound_pt.uses_extra_keys(idl_bucket_names)
                        )
                        if _no_ex_pt:
                            _pt_grid_res = bound_pt.eval_batch(_th_rad_grid_g, peak_calc_step=eff_pk_step)
                            if _pt_grid_res is not None:
                                _pb_pt_anchor_cache[("grid", id(bound_pt), _step0_g)] = (_k_lo_g, _k_hi_g, _pt_grid_res)
                        elif idl_bucket_names and hasattr(bound_pt, "eval_no_extra_pdefs_batch"):
                            _pdef_map_pg = bound_pt.eval_no_extra_pdefs_batch(
                                _th_rad_grid_g, idl_bucket_names, peak_calc_step=eff_pk_step
                            )
                            if _pdef_map_pg:
                                _pb_pt_anchor_cache[("pdef_grid", id(bound_pt), _step0_g)] = (_k_lo_g, _k_hi_g, _pdef_map_pg)
            _synth_groups: dict[tuple[float, float, float, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
            for pb, th2_src_a, off_a, wt_a, i_lo_a, i_hi_a in _pb_arr_flush_pairs:
                _fk_arr = getattr(pb, "_fast_ks", None)
                if _fk_arr is not None and getattr(pb, "_fast_k_to_row", None) is None:
                    pb._fast_k_to_row = {int(kv): ri for ri, kv in enumerate(_fk_arr)}
                if (
                    pb.peak_buffer_based_on is None
                    and pb._span_estimator is None
                    and pb.peak_buffer_step > 0.0
                    and len(pb._entries) == 0
                ):
                    setattr(pb, "_allow_fast_grid_only", True)
                if _phys_sim is not None:
                    _meta = _native_pb_meta.get(id(pb))
                    if _meta is not None:
                        _populate_pb_anchors_native(
                            phys=_phys_sim,
                            pb=pb,
                            th2_list=th2_src_a,
                            em=em,
                            k_line=_meta[1],
                            phase_ctx=phase_ctx,
                            fpa_spec=fpa_spec,
                            base_pt=base_pt,
                            eff_pk_step=eff_pk_step,
                            lam_ref=lam_ref,
                            base_state=base_state,
                            extra_state=_meta[2],
                            pt_anchor_cache=_pb_pt_anchor_cache,
                        )
                n_q = int(th2_src_a.size)
                _fast_k_to_row = getattr(pb, "_fast_k_to_row", None)
                if _fast_k_to_row is not None:
                    prof_mat = pb._prof_mat
                    id_to_row = None
                else:
                    prof_mat, id_to_row = pb.get_profile_matrix()
                _use_fast_lut = (
                    pb.peak_buffer_based_on is None
                    and pb._span_estimator is None
                    and pb.peak_buffer_step > 0.0
                    and (_fast_k_to_row is not None or len(pb._grid_entries) > 0)
                )
                lo_row_a = None
                hi_row_a = None
                t_a = None
                if _use_fast_lut:
                    _step_pb = float(pb.peak_buffer_step)
                    _k_fl = np.floor(th2_src_a / _step_pb).astype(np.int64)
                    _q_lo = _k_fl * _step_pb
                    _m_lo = np.abs(th2_src_a - _q_lo) <= 1e-12
                    _k_ce = _k_fl + 1
                    _q_hi = _k_ce * _step_pb
                    _m_hi = (~_m_lo) & (np.abs(_q_hi - th2_src_a) <= 1e-12)
                    _k_lo_i = np.where(_m_hi, _k_ce, _k_fl)
                    _k_hi_i = np.where(_m_lo, _k_fl, _k_ce)
                    _t_cand = np.where(_m_lo | _m_hi, 0.0, (th2_src_a - _q_lo) / _step_pb)
                    _min_k = int(min(int(np.min(_k_lo_i)), int(np.min(_k_hi_i))))
                    _max_k = int(max(int(np.max(_k_lo_i)), int(np.max(_k_hi_i))))
                    _span_k = _max_k - _min_k + 1
                    if _span_k <= 65536:
                        _lut = np.full(_span_k, -1, dtype=np.int64)
                        if _fast_k_to_row is not None:
                            for _gk, _r_i in _fast_k_to_row.items():
                                if _min_k <= _gk <= _max_k:
                                    _lut[_gk - _min_k] = _r_i
                        else:
                            assert id_to_row is not None
                            _ge = pb._grid_entries
                            for _gk, _gent in _ge.items():
                                if _min_k <= _gk <= _max_k:
                                    _lut[_gk - _min_k] = id_to_row[id(_gent)]
                        _lr = _lut[_k_lo_i - _min_k]
                        _hr = _lut[_k_hi_i - _min_k]
                        if bool(np.all(_lr >= 0)) and bool(np.all(_hr >= 0)):
                            lo_row_a = _lr
                            hi_row_a = _hr
                            t_a = _t_cand
                if lo_row_a is None or hi_row_a is None or t_a is None:
                    resolved_brackets = [pb.resolve_bracket(float(tv)) for tv in th2_src_a]
                    prof_mat, id_to_row = pb.get_profile_matrix()
                    lo_row_a = np.empty(n_q, dtype=np.int64)
                    hi_row_a = np.empty(n_q, dtype=np.int64)
                    t_a = np.empty(n_q, dtype=np.float64)
                    for q_i, (e_lo, e_hi, t_v) in enumerate(resolved_brackets):
                        lo_row_a[q_i] = id_to_row[id(e_lo)]
                        hi_row_a[q_i] = id_to_row[id(e_hi)]
                        t_a[q_i] = t_v
                if _phys_sim is not None:
                    _gkey = (float(pb._u0), float(pb._u_max), float(pb._inv_dx), int(prof_mat.shape[1]))
                    _synth_groups.setdefault(_gkey, []).append(
                        (th2_src_a, off_a, wt_a, i_lo_a, i_hi_a, lo_row_a, hi_row_a, t_a, np.ascontiguousarray(prof_mat, dtype=np.float64))
                    )
                else:
                    _batch_pb_synthesize_njit(
                        x_eval,
                        th2_src_a,
                        off_a,
                        wt_a,
                        i_lo_a,
                        i_hi_a,
                        lo_row_a,
                        hi_row_a,
                        t_a,
                        prof_mat,
                        pb._u0,
                        pb._u_max,
                        pb._inv_dx,
                        y_calc,
                    )
            if _phys_sim is not None and _synth_groups:
                _x_eval_c_pb = np.ascontiguousarray(x_eval, dtype=np.float64)
                for (_u0_g, _umax_g, _invdx_g, _ncols_g), _items_g in _synth_groups.items():
                    if len(_items_g) == 1:
                        _th2_g, _off_g, _wt_g, _ilo_g, _ihi_g, _lr_g, _hr_g, _t_g, _pm_g = _items_g[0]
                    else:
                        _lr_parts: list[np.ndarray] = []
                        _hr_parts: list[np.ndarray] = []
                        _pm_parts: list[np.ndarray] = []
                        _row_off_g = 0
                        for _it_g in _items_g:
                            _lr_parts.append(_it_g[5] + _row_off_g)
                            _hr_parts.append(_it_g[6] + _row_off_g)
                            _pm_parts.append(_it_g[8])
                            _row_off_g += int(_it_g[8].shape[0])
                        _th2_g = np.concatenate([_it_g[0] for _it_g in _items_g])
                        _off_g = np.concatenate([_it_g[1] for _it_g in _items_g])
                        _wt_g = np.concatenate([_it_g[2] for _it_g in _items_g])
                        _ilo_g = np.concatenate([_it_g[3] for _it_g in _items_g])
                        _ihi_g = np.concatenate([_it_g[4] for _it_g in _items_g])
                        _lr_g = np.concatenate(_lr_parts)
                        _hr_g = np.concatenate(_hr_parts)
                        _t_g = np.concatenate([_it_g[7] for _it_g in _items_g])
                        _pm_g = np.ascontiguousarray(np.vstack(_pm_parts), dtype=np.float64)
                    _phys_sim.batch_pb_synthesize(
                        _x_eval_c_pb,
                        _th2_g,
                        _off_g,
                        _wt_g,
                        _ilo_g,
                        _ihi_g,
                        _lr_g,
                        _hr_g,
                        _t_g,
                        _pm_g,
                        _u0_g,
                        _umax_g,
                        _invdx_g,
                        y_calc,
                    )

        # Apply scale_phase_X pointwise AFTER th2_offset placement
        scale_x_arr: np.ndarray | None = None
        if corr_spec is not None and doc is not None and corr_spec.scale_phase_x_params:
            scale_x_arr = evaluate_phase_scale_x(
                corr_spec,
                x_eval,
                doc,
                phase_node=phase_node,
                xdd_node=xdd_node,
                state=base_state,
                callbacks=callbacks,
                eval_cache=phase_cache,
            )
            y_calc *= scale_x_arr

        if x_sort_idx is not None:
            y_calc_out = np.empty_like(y_calc)
            y_calc_out[x_sort_idx] = y_calc
            if scale_x_arr is not None:
                sx_out = np.empty_like(scale_x_arr)
                sx_out[x_sort_idx] = scale_x_arr
            else:
                sx_out = None
        else:
            y_calc_out = y_calc
            sx_out = scale_x_arr

        return PhaseProfile(
            phase_name=phase_ctx.phase_name,
            phase_kind=phase_ctx.phase_kind,
            y_calc=y_calc_out,
            peaks=tuple(peak_records),
            hkls=used_hkls,
            f2=used_f2,
            scale_x=sx_out,
            used_peak_buffer=bool(_pb_flush_pairs or _pb_arr_flush_pairs),
        )

    def simulate_xdd(
        self,
        xdd_ctx_or_doc: XddContext | InpDocument | None = None,
        xdd_node: AstNode | None = None,
        *,
        base_dir: Path | str | None = None,
        x_obs: Sequence[float] | np.ndarray | None = None,
        y_obs: Sequence[float] | np.ndarray | None = None,
        sigma: Sequence[float] | np.ndarray | None = None,
        state: Mapping[str, Any] | None = None,
        use_peak_buffer: bool | None = None,
    ) -> PatternSimulationResult:
        """Simulate a full XDD pattern (background + all active phases + R-factors)."""
        if xdd_ctx_or_doc is None:
            if self.xdd_context is None:
                raise ValueError("simulate_xdd requires an XddContext or InpDocument.")
            ctx = self.xdd_context
        elif isinstance(xdd_ctx_or_doc, InpDocument):
            ctx = XddContext.from_ast(
                xdd_ctx_or_doc,
                xdd_node=xdd_node,
                base_dir=base_dir,
                x_obs=x_obs,
                y_obs=y_obs,
                sigma=sigma,
                state=state,
                data_reg=self.data_reg,
                use_peak_buffer=use_peak_buffer if use_peak_buffer is not None else self.use_peak_buffer,
            )
        else:
            ctx = xdd_ctx_or_doc

        x_out = np.asarray(ctx.x_grid, dtype=np.float64)
        if x_out.ndim != 1 or x_out.size == 0:
            raise ValueError("x_grid must be a non-empty 1D array.")
        if not np.all(np.isfinite(x_out)):
            raise ValueError("x_grid must contain only finite values.")
        y_obs_out = np.asarray(ctx.y_obs, dtype=np.float64) if ctx.y_obs is not None else None
        sigma_out = np.asarray(ctx.sigma, dtype=np.float64) if ctx.sigma is not None else None

        x_sort_idx: np.ndarray | None = None
        if x_out.size >= 2 and np.any(np.diff(x_out) < 0.0):
            x_sort_idx = np.argsort(x_out, kind="mergesort")
            x_work = x_out[x_sort_idx]
        else:
            x_work = x_out

        # Determine calculation grid (x_calculation_step interpolation if distinct from x_work)
        x_calc = x_work
        needs_interp = False
        if (
            ctx.x_calculation_step is not None
            and ctx.x_calculation_step > 0.0
            and x_work.size >= 2
            and float(x_work[-1]) > float(x_work[0])
        ):
            step_c = float(ctx.x_calculation_step)
            obs_diffs = np.diff(x_work)
            is_unif = bool(np.allclose(obs_diffs, obs_diffs[0], rtol=1e-5, atol=1e-10))
            if (not is_unif) or abs(float(obs_diffs[0]) - step_c) > 1e-8:
                n_calc = max(2, int(math.ceil((float(x_work[-1]) - float(x_work[0])) / step_c)) + 1)
                x_calc = float(x_work[0]) + np.arange(n_calc, dtype=np.float64) * step_c
                if x_calc[-1] < float(x_work[-1]) - 1e-12:
                    x_calc = np.append(x_calc, float(x_work[-1]))
                needs_interp = True

        # Background
        if ctx.bkg_ctx is not None:
            y_bkg_calc = evaluate_background(x_calc, ctx.bkg_ctx, ctx.user_y_ctx)
            bkg_cb = make_bkg_at_callback(ctx.bkg_ctx, ctx.user_y_ctx)
            callbacks = {"Bkg_at": bkg_cb}
        else:
            y_bkg_calc = np.zeros_like(x_calc, dtype=np.float64)
            callbacks = None

        hkl_bounds = ctx.window.hkl_th2_bounds if ctx.window is not None else None

        # Evaluate phases on x_calc, then linearly interpolate onto x_work (and unsort if needed)
        y_total_calc = y_bkg_calc.copy()
        phase_profiles: list[PhaseProfile] = []
        for p_ctx in ctx.phases:
            prof_calc = self.evaluate_phase(
                p_ctx,
                x_calc,
                callbacks=callbacks,
                hkl_th2_bounds=hkl_bounds,
            )
            y_total_calc += prof_calc.y_calc
            if needs_interp:
                y_phase_work = np.interp(x_work, x_calc, prof_calc.y_calc)
                sx_work = (
                    np.interp(x_work, x_calc, prof_calc.scale_x)
                    if prof_calc.scale_x is not None
                    else None
                )
            else:
                y_phase_work = prof_calc.y_calc
                sx_work = prof_calc.scale_x

            if x_sort_idx is not None:
                y_phase_out = np.empty_like(y_phase_work)
                y_phase_out[x_sort_idx] = y_phase_work
                if sx_work is not None:
                    sx_out = np.empty_like(sx_work)
                    sx_out[x_sort_idx] = sx_work
                else:
                    sx_out = None
                phase_profiles.append(replace(prof_calc, y_calc=y_phase_out, scale_x=sx_out))
            elif needs_interp:
                phase_profiles.append(replace(prof_calc, y_calc=y_phase_work, scale_x=sx_work))
            else:
                phase_profiles.append(prof_calc)

        if needs_interp:
            y_bkg_work = np.interp(x_work, x_calc, y_bkg_calc)
            y_calc_work = np.interp(x_work, x_calc, y_total_calc)
        else:
            y_bkg_work = y_bkg_calc
            y_calc_work = y_total_calc

        if x_sort_idx is not None:
            y_bkg_out = np.empty_like(y_bkg_work)
            y_bkg_out[x_sort_idx] = y_bkg_work
            y_calc_out = np.empty_like(y_calc_work)
            y_calc_out[x_sort_idx] = y_calc_work
        else:
            y_bkg_out = y_bkg_work
            y_calc_out = y_calc_work

        # Fit statistics on window.fit_mask
        r_wp: float | None = None
        r_p: float | None = None
        r_exp: float | None = None
        gof: float | None = None
        if y_obs_out is not None and y_obs_out.shape == x_out.shape:
            fit_mask = (
                ctx.window.fit_mask
                if ctx.window is not None
                else np.ones(x_out.shape, dtype=bool)
            )
            if np.any(fit_mask):
                x_m = x_out[fit_mask]
                yo_m = y_obs_out[fit_mask]
                yc_m = y_calc_out[fit_mask]
                sig_m = sigma_out[fit_mask] if sigma_out is not None else None
                bkg_x1 = (
                    float(ctx.bkg_ctx.x_min)
                    if (ctx.bkg_ctx is not None and ctx.bkg_ctx.x_min is not None)
                    else (
                        max(float(ctx.window.bkg_domain[0]), float(np.min(x_m)))
                        if ctx.window is not None
                        else float(np.min(x_m))
                    )
                )
                bkg_x2 = (
                    float(ctx.bkg_ctx.x_max)
                    if (ctx.bkg_ctx is not None and ctx.bkg_ctx.x_max is not None)
                    else (
                        min(float(ctx.window.bkg_domain[1]), float(np.max(x_m)))
                        if ctx.window is not None
                        else float(np.max(x_m))
                    )
                )
                w = _compute_fit_weights(
                    yo_m,
                    yc_m,
                    sig_m,
                    x_m,
                    bkg_x1,
                    bkg_x2,
                    is_xye=ctx.is_xye_weighting,
                    weighting_param=ctx.weighting_param,
                    doc=ctx.doc,
                    scope_node=ctx.xdd_node,
                    state=ctx.state,
                    lam_a=ctx.lam_a,
                )
                r_wp, r_p, r_exp, gof = _compute_fit_statistics(
                    yo_m, yc_m, w, ctx.num_refined_params
                )

        return PatternSimulationResult(
            x=x_out,
            y_calc=y_calc_out,
            y_bkg=y_bkg_out,
            y_obs=y_obs_out,
            sigma=sigma_out,
            phase_profiles=tuple(phase_profiles),
            window=ctx.window,
            r_wp=r_wp,
            r_p=r_p,
            r_exp=r_exp,
            gof=gof,
        )


def simulate_document(
    doc: InpDocument,
    *,
    base_dir: Path | str | None = None,
    state: Mapping[str, Any] | None = None,
    data_reg: DataRegistry | None = None,
    use_peak_buffer: bool | None = None,
) -> list[PatternSimulationResult]:
    """Simulate every XDD (or top-level pattern when ``doc.xdds == []``) in ``doc``."""
    sim = PatternSimulator(use_peak_buffer=use_peak_buffer, data_reg=data_reg)
    targets: list[AstNode] = list(doc.xdds) if doc.xdds else [doc.root]
    return [
        sim.simulate_xdd(
            doc,
            xdd_node=target,
            base_dir=base_dir,
            state=state,
            use_peak_buffer=use_peak_buffer,
        )
        for target in targets
    ]


# ---------------------------------------------------------------------------
# Profile Synthesis Helpers
# ---------------------------------------------------------------------------


def _approx_peak_fwhm(
    pt_r: PeakTypeSpec,
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
) -> float:
    l_tot = abs(float(comp_lor)) + abs(float(pt_r.lor_fwhm))
    g_tot = math.hypot(float(comp_gauss), float(pt_r.gauss_fwhm))
    if pt_r.kind == "pv":
        l_tot += abs(float(pt_r.params.get("pv_fwhm", 0.0))) * abs(lh_ratio)
    elif pt_r.kind == "spv":
        l_tot += 0.5 * (
            abs(float(pt_r.params.get("spv_h1", 0.0)))
            + abs(float(pt_r.params.get("spv_h2", 0.0)))
        ) * abs(lh_ratio)
    elif pt_r.kind in ("pvii", "spvii"):
        if "h" in pt_r.params:
            l_tot += abs(float(pt_r.params.get("h", 0.0))) * abs(lh_ratio)
        else:
            l_tot += 0.5 * (
                abs(float(pt_r.params.get("h1", 0.0)))
                + abs(float(pt_r.params.get("h2", 0.0)))
            ) * abs(lh_ratio)
    return 0.5346 * l_tot + math.sqrt(0.2166 * l_tot * l_tot + g_tot * g_tot)


_GL16_NODES_PY: tuple[float, ...] = (
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
    0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
    0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
)
_GL16_WEIGHTS_PY: tuple[float, ...] = (
    0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
    0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
    0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
)
_GL16_NODES_NP = np.array(_GL16_NODES_PY, dtype=np.float64)
_GL16_WEIGHTS_NP = np.array(_GL16_WEIGHTS_PY, dtype=np.float64)
_TWO_SQRT_LN2 = 2.0 * math.sqrt(math.log(2.0))


def _bin_edges_for_grid(x_arr: np.ndarray, loc_dx: float, pk_step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(x_arr.size)
    if n == 1:
        dx0 = float(loc_dx) if loc_dx > 0.0 else (float(pk_step) if pk_step > 0.0 else 0.01)
        return x_arr - 0.5 * dx0, x_arr + 0.5 * dx0, np.array([dx0], dtype=np.float64)
    diffs = np.diff(x_arr)
    e_lo = np.empty(n, dtype=np.float64)
    e_hi = np.empty(n, dtype=np.float64)
    e_lo[1:] = x_arr[1:] - 0.5 * diffs
    e_lo[0] = x_arr[0] - 0.5 * diffs[0]
    e_hi[:-1] = e_lo[1:]
    e_hi[-1] = x_arr[-1] + 0.5 * diffs[-1]
    bw = np.abs(e_hi - e_lo)
    return e_lo, e_hi, np.where(bw > 0.0, bw, 1e-12)


def _bin_avg_lorentzian(e_lo: np.ndarray, e_hi: np.ndarray, bw: np.ndarray, x0: float, fwhm: float) -> np.ndarray:
    if fwhm <= 0.0:
        out = np.zeros_like(e_lo, dtype=np.float64)
        mask = (e_lo <= x0) & (x0 < e_hi)
        if np.any(mask):
            out[mask] = 1.0 / bw[mask]
        return out
    gamma = 0.5 * fwhm
    return (np.arctan((e_hi - x0) / gamma) - np.arctan((e_lo - x0) / gamma)) / (math.pi * bw)


def _bin_avg_gaussian(e_lo: np.ndarray, e_hi: np.ndarray, bw: np.ndarray, x0: float, fwhm: float) -> np.ndarray:
    if fwhm <= 0.0:
        out = np.zeros_like(e_lo, dtype=np.float64)
        mask = (e_lo <= x0) & (x0 < e_hi)
        if np.any(mask):
            out[mask] = 1.0 / bw[mask]
        return out
    scale = _TWO_SQRT_LN2 / fwhm
    out = np.empty_like(e_lo, dtype=np.float64)
    for idx in range(int(e_lo.size)):
        a = (float(e_lo[idx]) - x0) * scale
        b = (float(e_hi[idx]) - x0) * scale
        if a <= -8.0 and b <= -8.0:
            out[idx] = 0.0
        elif a >= 8.0 and b >= 8.0:
            out[idx] = 0.0
        else:
            out[idx] = 0.5 * (math.erf(b) - math.erf(a)) / float(bw[idx])
    return out


def _absorb_lg_conv_ops(pt_r: PeakTypeSpec, ops_r: Sequence[ConvOp]) -> PeakTypeSpec:
    if not ops_r:
        return pt_r
    l_acc = abs(float(pt_r.lor_fwhm)) if pt_r.force_positive_fwhm else float(pt_r.lor_fwhm)
    g2_acc = float(pt_r.gauss_fwhm) ** 2
    for op in ops_r:
        if isinstance(op, LorConvOp):
            l_acc += abs(float(op.fwhm)) if op.force_positive_fwhm else float(op.fwhm)
        elif isinstance(op, GaussConvOp):
            g2_acc += float(op.fwhm) ** 2
    return PeakTypeSpec(
        kind=pt_r.kind,
        params=pt_r.params,
        lor_fwhm=l_acc,
        gauss_fwhm=math.sqrt(g2_acc) if g2_acc > 0.0 else 0.0,
        more_accurate_voigt=pt_r.more_accurate_voigt,
        numerical_lor_gauss_conv=pt_r.numerical_lor_gauss_conv,
        force_positive_fwhm=pt_r.force_positive_fwhm,
        numerical_area=pt_r.numerical_area,
        peak_buffer_step=pt_r.peak_buffer_step,
        x_calculation_step=pt_r.x_calculation_step,
        convolution_step=pt_r.convolution_step,
    )


def _ops_are_pure_lg(ops_r: Sequence[ConvOp]) -> bool:
    for op in ops_r:
        if isinstance(op, LorConvOp):
            if (not op.force_positive_fwhm and float(op.fwhm) < 0.0) or (op.ymin_on_ymax is not None and op.ymin_on_ymax > 0.0):
                return False
        elif isinstance(op, GaussConvOp):
            if not op.force_positive_fwhm and float(op.fwhm) < 0.0:
                return False
        else:
            return False
    return True


def _should_eval_unconvolved(
    pt_r: PeakTypeSpec,
    ops_r: Sequence[ConvOp],
    wppm_r: Sequence[WppmConvOp],
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
    x_grid: np.ndarray,
    loc_dx: float,
    pk_step: float,
) -> bool:
    if wppm_r or pt_r.numerical_area or x_grid.size == 0:
        return False
    dx_eff = abs(float(x_grid[1] - x_grid[0])) if x_grid.size >= 2 else (float(loc_dx) if loc_dx > 0.0 else float(pk_step))
    if ops_r:
        return False
    if pt_r.kind == "pv":
        return abs(comp_lor) <= 1e-6 and abs(comp_gauss) <= 1e-6
    if pt_r.kind == "fp":
        return _approx_peak_fwhm(pt_r, comp_lor, comp_gauss, lh_ratio) < 1.0 * dx_eff
    if pt_r.kind in ("spv", "pvii", "spvii"):
        return _approx_peak_fwhm(pt_r, comp_lor, comp_gauss, lh_ratio) >= 2.0 * dx_eff
    return False


def _eval_unconvolved_peak_profile(
    x_shifted: np.ndarray,
    *,
    x0: float,
    pt_r: PeakTypeSpec,
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
    loc_dx: float,
    pk_step: float,
    ymin_on_ymax: float | None,
    ymin_ref_peak_max: float | None,
    ops_r: Sequence[ConvOp] = (),
) -> np.ndarray:
    n = int(x_shifted.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    pt_eff = _absorb_lg_conv_ops(pt_r, ops_r) if ops_r else pt_r
    if pt_eff.kind == "fp":
        l_conv = abs(float(pt_eff.lor_fwhm)) if pt_eff.force_positive_fwhm else float(pt_eff.lor_fwhm)
        g_conv = abs(float(pt_eff.gauss_fwhm)) if pt_eff.force_positive_fwhm else float(pt_eff.gauss_fwhm)
        c_lor = abs(float(comp_lor)) if pt_eff.force_positive_fwhm else float(comp_lor)
        c_gauss = abs(float(comp_gauss)) if pt_eff.force_positive_fwhm else float(comp_gauss)
        l_tot = l_conv + c_lor
        g_tot = math.hypot(g_conv, c_gauss)
        e_lo, e_hi, bw = _bin_edges_for_grid(x_shifted, loc_dx, pk_step)
        if g_tot <= 0.0:
            prof_loc = _bin_avg_lorentzian(e_lo, e_hi, bw, x0, l_tot)
        elif l_tot <= 0.0:
            prof_loc = _bin_avg_gaussian(e_lo, e_hi, bw, x0, g_tot)
        else:
            half_bw = 0.5 * (e_hi - e_lo)
            mid = 0.5 * (e_lo + e_hi)
            x_gl = (mid[:, None] + half_bw[:, None] * _GL16_NODES_NP[None, :]).ravel()
            y_gl = pt_eff.evaluate(
                x_gl,
                x0=x0,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
            ).reshape(n, 16)
            prof_loc = (0.5 * (y_gl @ _GL16_WEIGHTS_NP)) * (np.abs(e_hi - e_lo) / bw)
    else:
        prof_loc = pt_eff.evaluate(
            x_shifted,
            x0=x0,
            comp_lor_fwhm=comp_lor,
            comp_gauss_fwhm=comp_gauss,
            lh_ratio=lh_ratio,
        )
    if ymin_on_ymax is not None and ymin_on_ymax > 0.0 and pt_eff.kind != "fp":
        if pt_eff.kind == "fp":
            ref_max = float(np.max(prof_loc)) if prof_loc.size > 0 else 0.0
        elif ymin_ref_peak_max is not None:
            ref_max = float(ymin_ref_peak_max)
        else:
            ref_max = float(
                pt_eff.evaluate(
                    np.array([float(x0)], dtype=np.float64),
                    x0=x0,
                    comp_lor_fwhm=comp_lor,
                    comp_gauss_fwhm=comp_gauss,
                    lh_ratio=lh_ratio,
                )[0]
            )
        if ref_max > 0.0:
            thresh = float(ymin_on_ymax) * ref_max
            prof_loc = np.where(prof_loc >= thresh, prof_loc, 0.0)
    return prof_loc


def _estimate_op_hw_with_dx(op: ConvOp, x0: float, rs_mm: float, dx: float = 0.0) -> float:
    if isinstance(op, ExpConvConstOp) and op.limit is None and dx > 0.0 and abs(float(op.const)) <= 0.5 * dx:
        return 0.0
    return _estimate_op_half_width(op, x0, rs_mm)


def _estimate_local_half_window(
    *,
    pt_r: PeakTypeSpec,
    ops_r: Sequence[ConvOp],
    wppm_r: Sequence[WppmConvOp],
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
    tth_k: float,
    rs_mm: float,
    ymin_on_ymax: float,
    unbounded_x: bool = False,
    min_step: float = 0.0,
    pk_step_dx: float = 0.0,
) -> float:
    lor_w = abs(float(comp_lor)) + abs(float(pt_r.lor_fwhm))
    gauss_w = math.hypot(float(comp_gauss), float(pt_r.gauss_fwhm))
    if pt_r.kind == "pv":
        lor_w += abs(float(pt_r.params.get("pv_fwhm", 0.0))) * abs(lh_ratio)
    elif pt_r.kind == "spv":
        lor_w += max(abs(float(pt_r.params.get("spv_h1", 0.0))), abs(float(pt_r.params.get("spv_h2", 0.0)))) * abs(lh_ratio)
    elif pt_r.kind in ("pvii", "spvii"):
        if "h" in pt_r.params:
            lor_w += abs(float(pt_r.params.get("h", 0.0))) * abs(lh_ratio)
        else:
            lor_w += max(abs(float(pt_r.params.get("h1", 0.0))), abs(float(pt_r.params.get("h2", 0.0)))) * abs(lh_ratio)

    lor_wing = 0.5 * lor_w * math.sqrt(max(1.0 / max(ymin_on_ymax, 1e-6) - 1.0, 1.0)) if lor_w > 0.0 else 0.0
    gauss_wing = 5.0 * gauss_w
    eff_dx = float(pk_step_dx) if pk_step_dx > 0.0 else float(min_step)
    fpa_pad = sum(_estimate_op_hw_with_dx(op, tth_k, rs_mm, eff_dx) for op in ops_r)
    wppm_pad = max((float(op.th2_range) for op in wppm_r), default=0.0)
    raw_span = max(lor_wing, gauss_wing) + fpa_pad + 0.5
    if unbounded_x or fpa_pad > 18.0:
        half_win = max(1.5, 2.0 * float(min_step), raw_span)
    else:
        non_fp_cap = (
            60.0
            if (
                lor_w > 1.0
                or (not ops_r and not wppm_r and not pt_r.numerical_area and pt_r.kind in ("pv", "spv", "pvii", "spvii"))
            )
            else 18.0
        )
        half_win = max(1.5, min(raw_span, non_fp_cap))
    if wppm_pad > 0.0:
        half_win = max(half_win, raw_span + wppm_pad)
    return half_win


def _compute_cluster_ymin_ref_peak_max(
    *,
    em: EmissionProfile,
    k_line: int,
    pt_r: PeakTypeSpec,
    th2_deg: float,
    comp_lors: Sequence[float] | np.ndarray,
    comp_gausss: Sequence[float] | np.ndarray,
    lam_ref: float,
    comp_weights: Sequence[float] | np.ndarray | None = None,
    lh_ratios: Sequence[float] | None = None,
) -> float | None:
    """Return unit-area-normalized reference peak height for ``k_line`` across overlapping emission lines.

    Lines with ``|lo_j - lo_k| / lam_ref <= 0.02`` share a diffraction multiplet envelope so weak
    overlapping satellites (e.g. Cu Ka satellites) are truncated against the multiplet's dominant peak,
    while well-separated lines (e.g. Ka vs Kb or distant wavelength lines) truncate against their own max.
    """
    if em.ymin_on_ymax is None or em.ymin_on_ymax <= 0.0 or len(em.lines) <= 1:
        return None
    n_lines = len(em.lines)
    lo_k = float(em.lines[k_line].lo)
    lam_scale = max(abs(float(lam_ref)), 1e-9)
    cluster = [
        j for j in range(n_lines)
        if abs(float(em.lines[j].lo) - lo_k) / lam_scale <= 0.02
    ]
    if len(cluster) <= 1:
        return None
    if comp_weights is not None:
        w_k = abs(float(comp_weights[k_line]))
    else:
        w_k = abs(float(em.lines[k_line].la))
    if w_k <= 1e-30:
        return None
    ref_lh = float(em.reference_line().lh)
    x_center = np.array([float(th2_deg)], dtype=np.float64)
    m_cluster = 0.0
    for j in cluster:
        w_j = abs(float(comp_weights[j])) if comp_weights is not None else abs(float(em.lines[j].la))
        if w_j <= 0.0:
            continue
        c_l = float(comp_lors[j])
        c_g = float(comp_gausss[j])
        lh_j = float(lh_ratios[j]) if lh_ratios is not None else ((float(em.lines[j].lh) / ref_lh) if ref_lh > 0.0 else 1.0)
        if (
            pt_r.kind == "fp"
            and c_l + abs(float(pt_r.lor_fwhm)) <= 1e-12
            and c_g + abs(float(pt_r.gauss_fwhm)) <= 1e-12
        ):
            continue
        h_j = float(
            pt_r.evaluate(
                x_center,
                th2_deg,
                comp_lor_fwhm=c_l,
                comp_gauss_fwhm=c_g,
                lh_ratio=lh_j,
            )[0]
        )
        m_cluster = max(m_cluster, w_j * h_j)
    if m_cluster <= 0.0:
        return None
    return m_cluster / w_k


_EVAL_GRID_CACHE: dict[int, tuple[np.ndarray, float, float, float]] = {}


def _eval_grid_sort_and_dx(x_eval_in: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float, float, float]:
    x_sort_idx: np.ndarray | None = None
    if x_eval_in.size >= 2 and np.any(np.diff(x_eval_in) < 0.0):
        x_sort_idx = np.argsort(x_eval_in, kind="mergesort")
        x_eval = x_eval_in[x_sort_idx]
    else:
        x_eval = x_eval_in

    x_min = float(x_eval[0])
    x_max = float(x_eval[-1])
    if x_eval.size >= 2:
        diffs_g = np.diff(x_eval)
        d0_g = float(diffs_g[0]) if diffs_g.size > 0 else 0.0
        if d0_g > 0.0 and float(np.min(diffs_g)) >= d0_g * (1.0 - 1e-7) and float(np.max(diffs_g)) <= d0_g * (1.0 + 1e-7):
            grid_dx = d0_g
        else:
            pos_diffs = diffs_g[diffs_g > 0.0]
            grid_dx = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.01
    else:
        grid_dx = 0.01
    if x_sort_idx is None and not x_eval_in.flags.writeable:
        if len(_EVAL_GRID_CACHE) > 64:
            _EVAL_GRID_CACHE.clear()
        _EVAL_GRID_CACHE[id(x_eval_in)] = (x_eval_in, x_min, x_max, grid_dx)
    return x_eval, x_sort_idx, x_min, x_max, grid_dx


_UNIF_GRID_CACHE: dict[int, tuple[np.ndarray, tuple[bool, float, float, int]]] = {}


def _grid_uniform_params(x_eval: np.ndarray) -> tuple[bool, float, float, int]:
    if not x_eval.flags.writeable:
        entry = _UNIF_GRID_CACHE.get(id(x_eval))
        if entry is not None and entry[0] is x_eval:
            return entry[1]
    n_x = int(x_eval.size)
    if n_x < 2:
        res = (False, 0.0, 0.0, n_x)
    else:
        dx0 = float(x_eval[1] - x_eval[0])
        if dx0 <= 0.0:
            res = (False, 0.0, 0.0, n_x)
        else:
            tol = 1e-7 * max(1.0, abs(dx0)) + 1e-10
            d_last = float(x_eval[-1] - x_eval[-2])
            d_mid = float(x_eval[n_x // 2] - x_eval[n_x // 2 - 1]) if n_x >= 4 else dx0
            if abs(d_last - dx0) > tol or abs(d_mid - dx0) > tol:
                res = (False, 0.0, 0.0, n_x)
            else:
                diffs = np.diff(x_eval)
                if np.allclose(diffs, dx0, rtol=1e-7, atol=1e-10):
                    res = (True, float(x_eval[0]), 1.0 / dx0, n_x)
                else:
                    res = (False, 0.0, 0.0, n_x)
    if not x_eval.flags.writeable:
        if len(_UNIF_GRID_CACHE) > 64:
            _UNIF_GRID_CACHE.clear()
        _UNIF_GRID_CACHE[id(x_eval)] = (x_eval, res)
    return res


def _fast_bounds(
    x_eval: np.ndarray,
    lo_val: float,
    hi_val: float,
    is_unif: bool,
    x0_g: float,
    inv_dx: float,
    n_x: int,
) -> tuple[int, int]:
    if not is_unif:
        return (
            int(np.searchsorted(x_eval, lo_val, side="left")),
            int(np.searchsorted(x_eval, hi_val, side="right")),
        )
    i_lo = int(math.ceil((lo_val - x0_g) * inv_dx))
    if i_lo < 0:
        i_lo = 0
    elif i_lo > n_x:
        i_lo = n_x
    while i_lo > 0 and x_eval[i_lo - 1] >= lo_val:
        i_lo -= 1
    while i_lo < n_x and x_eval[i_lo] < lo_val:
        i_lo += 1

    i_hi = int(math.floor((hi_val - x0_g) * inv_dx)) + 1
    if i_hi < 0:
        i_hi = 0
    elif i_hi > n_x:
        i_hi = n_x
    while i_hi > 0 and x_eval[i_hi - 1] > hi_val:
        i_hi -= 1
    while i_hi < n_x and x_eval[i_hi] <= hi_val:
        i_hi += 1
    return i_lo, i_hi


def _user_defined_kernel_fast(
    dx: float,
    fn: Callable[[Any], Any],
    x_min: float,
    x_max: float,
) -> ConvolutionKernel:
    """Vectorized NumPy implementation of ``user_defined_kernel`` using ``np.bincount``."""
    dx_f = float(dx)
    if not math.isfinite(dx_f) or dx_f <= 0.0:
        raise ValueError(f"dx must be positive, got {dx}")
    lo = float(x_min)
    hi = float(x_max)
    if hi < lo:
        raise ValueError(f"user_defined_convolution requires max >= min (got min={lo}, max={hi})")
    if hi == lo:
        return delta_kernel(dx_f, kind="user_defined_convolution")

    k_lo = int(math.floor(lo / dx_f + 1e-12)) + 1
    k_hi = int(math.ceil(hi / dx_f - 1e-12)) - 1
    interior = (
        np.arange(k_lo, k_hi + 1, dtype=np.float64) * dx_f
        if k_hi >= k_lo
        else np.empty(0, dtype=np.float64)
    )
    x_pts = np.unique(np.concatenate(([lo], interior, [hi])))
    try:
        f_pts = np.asarray(fn(x_pts), dtype=np.float64)
        if f_pts.shape != x_pts.shape:
            f_pts = np.array([float(fn(float(xv))) for xv in x_pts], dtype=np.float64)
    except Exception:
        f_pts = np.array([float(fn(float(xv))) for xv in x_pts], dtype=np.float64)

    j_min = min(0, int(math.floor(lo / dx_f + 1e-12)))
    j_max = max(0, int(math.ceil(hi / dx_f - 1e-12)))
    n_vals = j_max - j_min + 1
    x0_seg = x_pts[:-1]
    x1_seg = x_pts[1:]
    seg_len = x1_seg - x0_seg
    valid = seg_len > (1e-14 * dx_f)
    if not np.any(valid):
        return delta_kernel(dx_f, kind="user_defined_convolution")
    x0_v = x0_seg[valid]
    x1_v = x1_seg[valid]
    sl_v = seg_len[valid]
    f0_v = f_pts[:-1][valid]
    f1_v = f_pts[1:][valid]
    vals = _bin_ud_kernel_trapezoids(x0_v, x1_v, sl_v, f0_v, f1_v, dx_f, j_min, n_vals)

    v_sum = float(np.sum(vals))
    if abs(v_sum) <= 1e-30:
        return delta_kernel(dx_f, kind="user_defined_convolution")
    weights = vals / v_sum
    return ConvolutionKernel(
        samples=weights / dx_f,
        dx=dx_f,
        origin_idx=-j_min,
        area=1.0,
        kind="user_defined_convolution",
    )


_UNIT_AREA_LINEAR_OP_NAMES: frozenset[str] = frozenset(
    {
        "HatConvOp",
        "StackedHatsConvOp",
        "ExpConvConstOp",
        "OneOnXConvOp",
        "CirclesConvOp",
        "AxialConvOp",
        "GaussConvOp",
        "LorConvOp",
    }
)


def _should_normalize_peak_output(
    pt: PeakTypeSpec,
    ops: Sequence[ConvOp],
    comp_lor: float = 0.0,
    *,
    target_area: float = 1.0,
) -> bool:
    if pt.kind == "fp" and not pt.numerical_area:
        if not ops:
            return False
        if all(type(op).__name__ in _UNIT_AREA_LINEAR_OP_NAMES for op in ops):
            return False
    return True


def _convolve_peak_pipeline_fast(
    x_grid: np.ndarray,
    y_init: np.ndarray | None = None,
    ops: Sequence[ConvOp] = (),
    *,
    x0: float = 0.0,
    th_rad: float | None = None,
    peak_calc_step: float | None = None,
    rs: float = _DEFAULT_GONIOMETER_RADIUS_MM,
    rp: float | None = None,
    peak_type: PeakTypeSpec | None = None,
    comp_lor_fwhm: float = 0.0,
    comp_gauss_fwhm: float = 0.0,
    lh_ratio: float = 1.0,
    normalize_output: bool = True,
    target_area: float = 1.0,
    coord_x_for_modify: np.ndarray | None = None,
    reference_lam_a: float | None = None,
    normalize_rpn_kernels: bool = False,
    apply_modify_before_convolutions: bool = False,
    ymin_on_ymax: float | None = None,
    ymin_ref_peak_max: float | None = None,
    emission_lines: Sequence[tuple[float, float, float, float, float]] | None = None,
) -> np.ndarray:
    """Fast wrapper around ``convolve_peak_pipeline`` vectorizing ``UserDefinedConvOp`` and sub-grid ``CirclesConvOp``."""
    x_out_chk = np.asarray(x_grid, dtype=float)
    if peak_calc_step is not None and peak_calc_step > 0.0:
        dx_chk = float(peak_calc_step)
    elif x_out_chk.size >= 2:
        dx_chk = float(abs(x_out_chk[1] - x_out_chk[0]))
    else:
        dx_chk = 0.01
    has_stack = any(isinstance(op, StackOp) for op in ops)
    sub_circle_shift = 0.0
    ops_sub: list[ConvOp] | None = None
    if not has_stack and y_init is None:
        sub_c = [
            op for op in ops
            if type(op).__name__ == "CirclesConvOp" and 0.0 < abs(float(getattr(op, "value", 0.0))) <= 0.55 * dx_chk
        ]
        if sub_c:
            sub_circle_shift = sum(float(getattr(op, "value", 0.0)) / 3.0 for op in sub_c)
            sub_ids = {id(op) for op in sub_c}
            ops_sub = [op for op in ops if id(op) not in sub_ids]
    ops_work = ops_sub if ops_sub is not None else ops

    if not any(isinstance(op, UserDefinedConvOp) for op in ops_work) or has_stack:
        res_p = convolve_peak_pipeline(
            x_grid,
            y_init,
            ops_work,
            x0=x0,
            th_rad=th_rad,
            peak_calc_step=peak_calc_step,
            rs=rs,
            rp=rp,
            peak_type=peak_type,
            comp_lor_fwhm=comp_lor_fwhm,
            comp_gauss_fwhm=comp_gauss_fwhm,
            lh_ratio=lh_ratio,
            normalize_output=normalize_output,
            target_area=target_area,
            coord_x_for_modify=coord_x_for_modify,
            reference_lam_a=reference_lam_a,
            normalize_rpn_kernels=normalize_rpn_kernels,
            apply_modify_before_convolutions=apply_modify_before_convolutions,
            ymin_on_ymax=ymin_on_ymax,
            ymin_ref_peak_max=ymin_ref_peak_max,
            emission_lines=emission_lines,
        )
        if sub_circle_shift != 0.0 and x_out_chk.size >= 2:
            res_p = np.interp(x_out_chk - sub_circle_shift, x_out_chk, res_p, left=0.0, right=0.0)
        return res_p

    x_out = np.asarray(x_grid, dtype=float)
    th_val = float(th_rad) if th_rad is not None else math.radians(0.5 * float(x0))
    x0_val = float(x0) if x0 != 0.0 or th_rad is None else 2.0 * math.degrees(th_val)
    if peak_calc_step is not None and peak_calc_step > 0.0:
        dx = float(peak_calc_step)
    elif x_out.size >= 2:
        dx = float(abs(x_out[1] - x_out[0]))
    else:
        dx = 0.01

    if apply_modify_before_convolutions:
        pre_mods = [op for op in ops if isinstance(op, ModifyPeakOp) and op.before_convolutions]
        post_mods = [op for op in ops if isinstance(op, ModifyPeakOp) and not op.before_convolutions]
    else:
        pre_mods = []
        post_mods = [op for op in ops if isinstance(op, ModifyPeakOp)]
    main_ops = [op for op in ops if not isinstance(op, ModifyPeakOp)]
    non_ud_ops = [op for op in main_ops if not isinstance(op, UserDefinedConvOp)]
    ud_ops = [op for op in main_ops if isinstance(op, UserDefinedConvOp)]

    pad_deg = sum(_estimate_op_hw_with_dx(op, x0_val, rs, dx) for op in main_ops)
    if y_init is not None:
        y_in_arr = np.asarray(y_init, dtype=float)
        is_unif = x_out.size >= 2 and np.allclose(np.diff(x_out), x_out[1] - x_out[0], rtol=1e-5, atol=1e-10)
        if is_unif and abs(abs(x_out[1] - x_out[0]) - dx) <= 1e-9:
            n_pad = min(int(math.ceil(pad_deg / dx)) + 4, 4096) if pad_deg > 0.0 else 0
            ascending = bool(x_out[-1] >= x_out[0])
            x_sorted = x_out if ascending else x_out[::-1]
            y_sorted = y_in_arr if ascending else y_in_arr[::-1]
            if n_pad > 0:
                left_x = x_sorted[0] - np.arange(n_pad, 0, -1, dtype=float) * dx
                right_x = x_sorted[-1] + np.arange(1, n_pad + 1, dtype=float) * dx
                u_grid = np.concatenate([left_x, x_sorted, right_x])
                u_init = np.concatenate([np.zeros(n_pad), y_sorted, np.zeros(n_pad)])
            else:
                u_grid = x_sorted.copy()
                u_init = y_sorted.copy()
        else:
            u_min = float(np.min(x_out)) - pad_deg
            u_max = float(np.max(x_out)) + pad_deg
            u_grid = np.arange(u_min, u_max + 0.5 * dx, dx, dtype=float)
            order_x = np.argsort(x_out)
            u_init = np.interp(u_grid, x_out[order_x], y_in_arr[order_x], left=0.0, right=0.0)
    else:
        if peak_type is not None and peak_type.kind in ("fp", "pv"):
            if peak_type.kind == "fp":
                lor_w = abs(float(comp_lor_fwhm) + float(peak_type.lor_fwhm))
            else:
                lor_w = abs(float(peak_type.lor_fwhm)) + abs(float(peak_type.params.get("pv_fwhm", 0.0)))
            if lor_w > 0.0:
                if x0_val > 180.0 or lor_w > 5.0:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 5000.0 * dx))
                else:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 20.0))
        if emission_lines:
            x0_em_vals = [float(el[1]) for el in emission_lines]
            span_lo = min(float(np.min(x_out)), x0_val - 2.0, min(x0_em_vals) - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0, max(x0_em_vals) + 2.0) + pad_deg
        else:
            span_lo = min(float(np.min(x_out)), x0_val - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0) + pad_deg
        n_lo = int(math.ceil((x0_val - span_lo) / dx))
        n_hi = int(math.ceil((span_hi - x0_val) / dx))
        u_grid = x0_val + np.arange(-n_lo, n_hi + 1, dtype=float) * dx
        u_init = None

    mod_coord_u: np.ndarray | None = None
    if pre_mods or post_mods:
        uses_lam_coord = any(
            isinstance(op, ModifyPeakOp) and getattr(op, "x_in_wavelength", False)
            for op in (tuple(pre_mods) + tuple(post_mods))
        )
        if coord_x_for_modify is not None:
            if coord_x_for_modify.shape == u_grid.shape:
                mod_coord_u = coord_x_for_modify
            else:
                order_m = np.argsort(x_out)
                mod_coord_u = np.interp(u_grid, x_out[order_m], coord_x_for_modify[order_m])
        elif uses_lam_coord and reference_lam_a is not None and reference_lam_a > 0.0 and abs(math.sin(th_val)) > 1e-12:
            d_ref = float(reference_lam_a) / (2.0 * math.sin(th_val))
            mod_coord_u = 2.0 * d_ref * np.sin(np.radians(0.5 * u_grid))
        else:
            mod_coord_u = u_grid

    prof_u = convolve_peak_pipeline(
        u_grid,
        u_init,
        tuple(pre_mods) + tuple(non_ud_ops),
        x0=x0_val,
        th_rad=th_val,
        peak_calc_step=dx,
        rs=rs,
        rp=rp,
        peak_type=peak_type,
        comp_lor_fwhm=comp_lor_fwhm,
        comp_gauss_fwhm=comp_gauss_fwhm,
        lh_ratio=lh_ratio,
        normalize_output=normalize_output,
        target_area=target_area,
        coord_x_for_modify=mod_coord_u,
        reference_lam_a=reference_lam_a,
        normalize_rpn_kernels=normalize_rpn_kernels,
        apply_modify_before_convolutions=apply_modify_before_convolutions,
        ymin_on_ymax=ymin_on_ymax,
        ymin_ref_peak_max=ymin_ref_peak_max,
        emission_lines=emission_lines,
    )
    desired_area = float(np.sum(prof_u) * dx) if normalize_output else 0.0

    for ud_op in ud_ops:
        lo_u = -abs(float(ud_op.x_min))
        hi_u = max(0.0, float(ud_op.x_max))
        kern_ud = _user_defined_kernel_fast(dx, ud_op.fn, lo_u, hi_u)
        if float(kern_ud.raw_weight_sum) == 0.0:
            prof_u = np.zeros_like(prof_u, dtype=np.float64)
        else:
            prof_u = convolve_with_kernel(prof_u, kern_ud, apply_area=True)

    if post_mods:
        assert mod_coord_u is not None
        for mop in post_mods:
            prof_u = modify_peak(
                u_grid,
                prof_u,
                mop.eqn_fn,
                min_x=mop.min_x,
                max_x=mop.max_x,
                renormalize=True,
                coord_x=mod_coord_u,
            )

    if normalize_output and abs(desired_area) > 0.0:
        cur_area = float(np.sum(prof_u) * dx)
        if abs(cur_area) > 0.0:
            prof_u = prof_u * (desired_area / cur_area)

    if u_grid.shape == x_out.shape and np.allclose(u_grid, x_out, rtol=1e-10, atol=1e-12):
        return prof_u
    return np.interp(x_out, u_grid, prof_u, left=0.0, right=0.0)


def _compute_single_line_ymin_ref_peak_max(
    *,
    em: EmissionProfile,
    x_local: np.ndarray,
    x0: float,
    th_r: float,
    ops_r: Sequence[ConvOp],
    eff_pk_step: float,
    rs_mm: float,
    rp_mm: float,
    pt_r: PeakTypeSpec,
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
    lam_ref: float,
) -> float | None:
    """Return ``0.5 * max(raw) + 0.5 * max(conv)`` for single-line emissions under ``ymin_on_ymax``."""
    if (
        em.ymin_on_ymax is None
        or em.ymin_on_ymax <= 0.0
        or len(em.lines) != 1
        or not ops_r
        or x_local.size == 0
    ):
        return None
    has_special_mod = any(isinstance(op, (ModifyPeakOp, UserDefinedConvOp, StackOp)) for op in ops_r)
    if float(x_local[0]) <= x0 <= float(x_local[-1]) and has_special_mod:
        ref_grid = x_local
    else:
        step_r = max(float(eff_pk_step), 1e-4)
        hw_r = min(1.5, max(0.25, 0.5 * float(x_local[-1] - x_local[0]))) if not has_special_mod else max(1.0, 0.5 * float(x_local[-1] - x_local[0]))
        n_r = min(int(math.ceil(hw_r / step_r)), 200 if not has_special_mod else 2000)
        ref_grid = x0 + np.arange(-n_r, n_r + 1, dtype=np.float64) * step_r
    hat_ops = [op for op in ops_r if isinstance(op, HatConvOp)]
    if hat_ops:
        raw_prof = convolve_peak_pipeline(
            ref_grid,
            None,
            hat_ops,
            x0=x0,
            th_rad=th_r,
            peak_calc_step=eff_pk_step,
            rs=rs_mm,
            rp=rp_mm,
            peak_type=pt_r,
            comp_lor_fwhm=comp_lor,
            comp_gauss_fwhm=comp_gauss,
            lh_ratio=lh_ratio,
            normalize_output=False,
            reference_lam_a=lam_ref,
            ymin_on_ymax=None,
        )
    else:
        tot_w = (
            abs(comp_lor + pt_r.lor_fwhm)
            + abs(comp_gauss + pt_r.gauss_fwhm)
            + abs(float(pt_r.params.get("pv_fwhm", 0.0)))
        )
        if pt_r.kind in ("fp", "pv") and tot_w >= 0.9 * eff_pk_step:
            raw_prof = pt_r.evaluate(
                ref_grid,
                x0,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
            )
        else:
            raw_prof = convolve_peak_pipeline(
                ref_grid,
                None,
                (),
                x0=x0,
                th_rad=th_r,
                peak_calc_step=eff_pk_step,
                rs=rs_mm,
                rp=rp_mm,
                peak_type=pt_r,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
                normalize_output=False,
                reference_lam_a=lam_ref,
                ymin_on_ymax=None,
            )
    conv_prof = _convolve_peak_pipeline_fast(
        ref_grid,
        None,
        ops_r,
        x0=x0,
        th_rad=th_r,
        peak_calc_step=eff_pk_step,
        rs=rs_mm,
        rp=rp_mm,
        peak_type=pt_r,
        comp_lor_fwhm=comp_lor,
        comp_gauss_fwhm=comp_gauss,
        lh_ratio=lh_ratio,
        normalize_output=False,
        reference_lam_a=lam_ref,
        ymin_on_ymax=None,
    )
    ref_val = 0.5 * float(np.max(raw_prof)) + 0.5 * float(np.max(conv_prof))
    return ref_val if ref_val > 0.0 else None


def _pt_lor_width(pt: PeakTypeSpec | None) -> float:
    if pt is None:
        return 0.0
    w = abs(float(pt.lor_fwhm))
    if pt.kind == "pv":
        if float(pt.params.get("pv_lor", 0.0)) != 0.0:
            w += abs(float(pt.params.get("pv_fwhm", 0.0)))
    elif pt.kind == "spv":
        h1 = abs(float(pt.params.get("spv_h1", 0.0))) if float(pt.params.get("spv_l1", 0.0)) != 0.0 else 0.0
        h2 = abs(float(pt.params.get("spv_h2", 0.0))) if float(pt.params.get("spv_l2", 0.0)) != 0.0 else 0.0
        w += max(h1, h2)
    elif pt.kind in ("pvii", "spvii"):
        if "h" in pt.params:
            w += abs(float(pt.params.get("h", 0.0)))
        else:
            w += max(abs(float(pt.params.get("h1", 0.0))), abs(float(pt.params.get("h2", 0.0))))
    return w


def _pt_gauss_width(pt: PeakTypeSpec | None) -> float:
    if pt is None:
        return 0.0
    g_sq = float(pt.gauss_fwhm) ** 2
    if pt.kind == "pv":
        if float(pt.params.get("pv_lor", 0.0)) < 1.0:
            g_sq += float(pt.params.get("pv_fwhm", 0.0)) ** 2
    elif pt.kind == "spv":
        h1 = abs(float(pt.params.get("spv_h1", 0.0))) if float(pt.params.get("spv_l1", 0.0)) < 1.0 else 0.0
        h2 = abs(float(pt.params.get("spv_h2", 0.0))) if float(pt.params.get("spv_l2", 0.0)) < 1.0 else 0.0
        g_sq += max(h1, h2) ** 2
    return math.sqrt(g_sq)


def _compute_pb_half_window_deg(
    *,
    em: EmissionProfile,
    base_pt: PeakTypeSpec | None,
    bound_pt: Any | None,
    bound_conv: Any | None,
    fpa_spec: FpaPipelineSpec | None,
    rs_mm: float,
    has_hkl_dependent_profile: bool,
    eff_pk_step: float,
    lam_ref: float,
    x_min_grid: float | None,
    x_max_grid: float | None,
    base_state: Mapping[str, Any] | None = None,
    doc: Any | None = None,
    phase_node: Any | None = None,
    xdd_node: Any | None = None,
    pre_ops_probes: Sequence[Sequence[ConvOp]] | None = None,
) -> float:
    def _pt_from_batch_row(kind_s: str, row_p: Any, lor_v: float, gauss_v: float, flags_s: tuple[bool, bool, bool, bool]) -> PeakTypeSpec:
        if kind_s == "pv":
            p_dict = {"pv_fwhm": float(row_p[0]), "pv_lor": float(row_p[1])}
        elif kind_s == "spv":
            p_dict = {"spv_h1": float(row_p[0]), "spv_h2": float(row_p[1]), "spv_l1": float(row_p[2]), "spv_l2": float(row_p[3])}
        elif kind_s in ("pvii", "spvii"):
            p_dict = {"h1": float(row_p[0]), "h2": float(row_p[1]), "m1": float(row_p[2]), "m2": float(row_p[3])}
        else:
            p_dict = {}
        return PeakTypeSpec(
            kind=kind_s,
            params=p_dict,
            lor_fwhm=float(lor_v),
            gauss_fwhm=float(gauss_v),
            force_positive_fwhm=bool(flags_s[0]),
            more_accurate_voigt=bool(flags_s[1]),
            numerical_lor_gauss_conv=bool(flags_s[2]),
            numerical_area=bool(flags_s[3]),
            x_calculation_step=base_pt.x_calculation_step if base_pt is not None else None,
            peak_buffer_step=base_pt.peak_buffer_step if base_pt is not None else None,
        )

    _probe_hi_deg = min(160.0, max(20.0, float(x_max_grid))) if x_max_grid is not None else 160.0
    _pt_batch_probes: list[PeakTypeSpec] | None = None
    _pt_batch_hi: PeakTypeSpec | None = None
    if base_pt is not None and bound_pt is not None and base_pt.kind != "fp":
        _x_lo_pre = max(1.0, float(x_min_grid)) if x_min_grid is not None else 5.0
        _x_hi_pre = min(175.0, float(x_max_grid)) if x_max_grid is not None else 160.0
        if _x_hi_pre <= _x_lo_pre:
            _x_hi_pre = _x_lo_pre + 10.0
        _tth_all = np.empty(6, dtype=np.float64)
        _tth_all[:5] = np.linspace(_x_lo_pre, _x_hi_pre, 5, dtype=np.float64)
        _tth_all[5] = _probe_hi_deg
        _th_all = np.radians(0.5 * _tth_all)
        _eb_fn = getattr(bound_pt, "eval_batch", None)
        if _eb_fn is not None:
            try:
                _eb_res = _eb_fn(_th_all, peak_calc_step=eff_pk_step)
            except ValueError:
                _eb_res = None
            if _eb_res is not None:
                _pt_p_arr, _pt_l_arr, _pt_g_arr, _pt_k_s, _pt_fl_s = _eb_res
                _pt_batch_probes = [
                    _pt_from_batch_row(_pt_k_s, _pt_p_arr[_i], float(_pt_l_arr[_i]), float(_pt_g_arr[_i]), _pt_fl_s)
                    for _i in range(5)
                ]
                _pt_batch_hi = _pt_from_batch_row(
                    _pt_k_s, _pt_p_arr[5], float(_pt_l_arr[5]), float(_pt_g_arr[5]), _pt_fl_s
                )

    pt_lor_w = _pt_lor_width(base_pt)
    pt_gauss_w = _pt_gauss_width(base_pt)
    if base_pt is not None:
        _th_hi = math.radians(0.5 * _probe_hi_deg)
        pt_hi = _pt_batch_hi
        if pt_hi is None and bound_pt is not None:
            try:
                pt_hi = bound_pt.eval_at(_th_hi, peak_calc_step=eff_pk_step)
            except ValueError:
                pt_hi = None
        elif pt_hi is None and doc is not None and base_state is not None and (phase_node is not None or xdd_node is not None):
            try:
                _st_hi = dict(base_state)
                _st_hi.update(
                    {
                        "Th": _th_hi,
                        "Xo": _probe_hi_deg,
                        "2Th": _probe_hi_deg,
                        "Lam": lam_ref,
                        "Rs": rs_mm,
                        "Peak_Calculation_Step": eff_pk_step,
                    }
                )
                pt_hi = PeakTypeSpec.from_ast(
                    None,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad=_th_hi,
                    state=_st_hi,
                )
            except Exception:
                pt_hi = None
        if pt_hi is not None:
            pt_lor_w = max(pt_lor_w, _pt_lor_width(pt_hi))
            pt_gauss_w = max(pt_gauss_w, _pt_gauss_width(pt_hi))
    fpa_lor_w = 0.0
    fpa_gauss_sq = 0.0
    if fpa_spec is not None and fpa_spec.ops:
        for _op_w in fpa_spec.ops:
            if isinstance(_op_w, LorConvOp):
                fpa_lor_w += abs(float(_op_w.fwhm))
            elif isinstance(_op_w, GaussConvOp):
                fpa_gauss_sq += float(_op_w.fwhm) ** 2
    total_lor_w = pt_lor_w + fpa_lor_w
    total_gauss_w = math.hypot(pt_gauss_w, math.sqrt(fpa_gauss_sq) if fpa_gauss_sq > 0.0 else 0.0)
    if total_lor_w > 0.0:
        _ymin_eff = max(float(em.ymin_on_ymax), 1e-6)
        _lor_wing = 0.5 * total_lor_w * math.sqrt(max(1.0 / _ymin_eff - 1.0, 0.0))
    else:
        _lor_wing = 0.0
    em_lor_wing = 0.0
    if not em.no_th_dependence and lam_ref > 0.0:
        _probe_hw_deg = min(160.0, max(20.0, float(x_max_grid))) if x_max_grid is not None else 160.0
        _th_hw = math.radians(0.5 * _probe_hw_deg)
        _cl_arr, _ = em.component_widths_2th(_th_hw)
        _la_abs = [abs(float(ln.la)) for ln in em.lines]
        _la_max = max(_la_abs) if _la_abs else 0.0
        _ymin_hw = max(float(em.ymin_on_ymax), 1e-6)
        if _la_max > 0.0:
            _x0_ref_hw = 2.0 * math.degrees(math.asin(min(1.0, math.sin(_th_hw))))
            for _ln_hw, _cl_hw, _la_hw in zip(em.lines, _cl_arr, _la_abs):
                if _la_hw <= 0.0:
                    continue
                _shift_hw = 0.0
                if float(_ln_hw.lo) > 0.0:
                    _sr = math.sin(_th_hw) * (float(_ln_hw.lo) / lam_ref)
                    if abs(_sr) <= 1.0:
                        _shift_hw = abs(2.0 * math.degrees(math.asin(_sr)) - _x0_ref_hw)
                _wing_k = _shift_hw + 0.5 * abs(float(_cl_hw)) * math.sqrt(
                    max((_la_hw / _la_max) / _ymin_hw - 1.0, 0.0)
                )
                if _wing_k > em_lor_wing:
                    em_lor_wing = _wing_k
    cap_hw = (
        60.0
        if (
            (fpa_spec is None or not fpa_spec.ops)
            and bound_conv is None
            and not has_hkl_dependent_profile
            and base_pt is not None
            and not base_pt.numerical_area
            and base_pt.kind in ("pv", "spv", "pvii", "spvii")
        )
        else ((25.0 if total_lor_w > 1.0 else 20.0) if (base_pt is None or base_pt.kind == "fp") else 18.0)
    )
    _eff_wing = _lor_wing + (1.08 * em_lor_wing if em_lor_wing > 4.0 and total_lor_w > 0.0 else 0.0)
    half_win_deg = max(4.0, min(max(20.0 * total_lor_w, _eff_wing, 5.0 * total_gauss_w), cap_hw))

    if base_pt is not None and base_pt.kind != "fp":
        _ref_lh_p = float(em.reference_line().lh)
        _lh_max_p = max(
            (abs(float(ln.lh)) / _ref_lh_p if _ref_lh_p > 0.0 else 1.0 for ln in em.lines),
            default=1.0,
        )
        _base_ops_p = tuple(fpa_spec.ops) if fpa_spec is not None and fpa_spec.ops else ()
        _ops_batch_probes: Sequence[Sequence[ConvOp]] | None = pre_ops_probes
        if _ops_batch_probes is None and bound_conv is not None:
            _ob_fn = getattr(bound_conv, "ops_batch", None)
            if _ob_fn is not None:
                try:
                    _ops_batch_probes = _ob_fn(_th_all[:5], peak_calc_step=eff_pk_step)
                except Exception:
                    _ops_batch_probes = None
        for _idx_p in range(5):
            _tth_p = float(_tth_all[_idx_p])
            _th_p = float(_th_all[_idx_p])
            if _pt_batch_probes is not None:
                _pt_p = _pt_batch_probes[_idx_p]
            else:
                _pt_p = base_pt
                if bound_pt is not None:
                    try:
                        _pt_p = bound_pt.eval_at(_th_p, peak_calc_step=eff_pk_step)
                    except ValueError:
                        _pt_p = base_pt
            if _ops_batch_probes is not None:
                _ops_p = _ops_batch_probes[_idx_p]
            else:
                _ops_p = _base_ops_p
                if bound_conv is not None:
                    try:
                        _ops_p = bound_conv.ops_at(_th_p, peak_calc_step=eff_pk_step)
                    except Exception:
                        _ops_p = _base_ops_p
            _cl_p, _cg_p = em.component_widths_2th(_th_p)
            _c_lor_p = max((abs(float(c)) for c in _cl_p), default=0.0)
            _c_gauss_p = max((abs(float(c)) for c in _cg_p), default=0.0)
            _hw_loc = _estimate_local_half_window(
                pt_r=_pt_p,
                ops_r=_ops_p,
                wppm_r=(),
                comp_lor=_c_lor_p,
                comp_gauss=_c_gauss_p,
                lh_ratio=_lh_max_p,
                tth_k=_tth_p,
                rs_mm=rs_mm,
                ymin_on_ymax=float(em.ymin_on_ymax),
                unbounded_x=False,
                min_step=eff_pk_step,
                pk_step_dx=eff_pk_step,
            )
            if bound_conv is not None or has_hkl_dependent_profile:
                _hw_loc = min(_hw_loc, cap_hw)
            if _hw_loc > half_win_deg:
                half_win_deg = _hw_loc

    return float(half_win_deg)


def _build_line_peak_buffers(
    *,
    em: EmissionProfile,
    phase_ctx: PhaseContext,
    fpa_spec: FpaPipelineSpec | None,
    base_pt: PeakTypeSpec | None,
    eff_pk_step: float,
    grid_dx: float,
    lam_ref: float,
    base_state: Mapping[str, Any],
    extra_state: Mapping[str, Any] | None = None,
    ignore_based_on: bool = False,
    x_min_grid: float | None = None,
    x_max_grid: float | None = None,
    geom_cache: list[Any] | None = None,
    template_buffers: Sequence[PeakBuffer] | None = None,
) -> list[PeakBuffer]:
    doc = phase_ctx.doc
    phase_node = phase_ctx.phase_node
    xdd_node = phase_ctx.xdd_node
    ref_lh = em.reference_line().lh

    bound_pt = phase_ctx._bound_peak_type
    bound_conv = phase_ctx._bound_conv
    if geom_cache is not None and len(geom_cache) == 6:
        buf_step, eff_arca, based_on, based_on_tol, half_win_deg, cluster_of = geom_cache
    else:
        buf_step: float | None = None
        if fpa_spec is not None and fpa_spec.peak_buffer_step is not None:
            buf_step = fpa_spec.peak_buffer_step
        elif base_pt is not None and base_pt.peak_buffer_step is not None:
            buf_step = base_pt.peak_buffer_step
        has_explicit_buf_step = buf_step is not None and buf_step > 0.0
        if not has_explicit_buf_step:
            buf_step = min(500.0 * eff_pk_step, 2.0)
            if (
                x_min_grid is not None
                and x_min_grid < 20.0
                and fpa_spec is not None
                and any(isinstance(op, (CirclesConvOp, OneOnXConvOp)) for op in fpa_spec.ops)
            ):
                buf_step = min(buf_step, 0.25)

        eff_arca = fpa_spec.aberration_range_change_allowed if fpa_spec is not None else None
        based_on = None if ignore_based_on else (fpa_spec.peak_buffer_based_on if fpa_spec is not None else None)
        based_on_tol = None if ignore_based_on else (fpa_spec.peak_buffer_based_on_tol if fpa_spec is not None else None)
        if not has_explicit_buf_step and based_on is not None and based_on_tol is not None and based_on_tol > 0.0:
            _bo_lo = float(x_min_grid) if x_min_grid is not None else 5.0
            _bo_hi = float(x_max_grid) if x_max_grid is not None else 120.0
            if _bo_hi <= _bo_lo:
                _bo_hi = _bo_lo + 10.0
            _bo_probes = [
                _bo_lo + (_bo_hi - _bo_lo) * (i / 8.0)
                for i in range(9)
            ]
            _bo_min_step = max(eff_pk_step, 0.05)
            # Estimate local variation rate so step matches based_on_tol without PeakBuffer fallback
            _max_slope = 0.0
            _probe_dx = min(0.1, 0.1 * (_bo_hi - _bo_lo))
            if _probe_dx > 1e-6:
                try:
                    for _th_p in _bo_probes:
                        _dv = abs(float(based_on(_th_p + _probe_dx)) - float(based_on(_th_p)))
                        if math.isfinite(_dv):
                            _max_slope = max(_max_slope, _dv / _probe_dx)
                except Exception:
                    _max_slope = 0.0
            if _max_slope > 1e-12:
                buf_step = min(buf_step, max(_bo_min_step, 0.95 * float(based_on_tol) / _max_slope))
            for _ in range(8):
                if buf_step <= _bo_min_step:
                    break
                try:
                    _max_diff = max(
                        abs(float(based_on(_th_p + buf_step)) - float(based_on(_th_p)))
                        for _th_p in _bo_probes
                    )
                except Exception:
                    break
                if _max_diff <= 0.95 * float(based_on_tol):
                    break
                buf_step = max(_bo_min_step, 0.5 * buf_step)

        half_win_deg = _compute_pb_half_window_deg(
            em=em,
            base_pt=base_pt,
            bound_pt=bound_pt,
            bound_conv=bound_conv,
            fpa_spec=fpa_spec,
            rs_mm=phase_ctx.rs_mm,
            has_hkl_dependent_profile=phase_ctx.has_hkl_dependent_profile,
            eff_pk_step=eff_pk_step,
            lam_ref=lam_ref,
            x_min_grid=x_min_grid,
            x_max_grid=x_max_grid,
            base_state=base_state,
            doc=doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
        )

        # Group overlapping Bragg emission lines (|lo_j - lo_ref| / lam_ref <= 0.02) into
        # composite multiplet buffers anchored at each cluster's dominant line.
        n_em = len(em.lines)
        cluster_of: list[tuple[int, tuple[int, ...]]] = [(-1, (k,)) for k in range(n_em)]
        if not em.no_th_dependence and lam_ref > 0.0 and n_em > 1:
            order = sorted(range(n_em), key=lambda idx: abs(float(em.lines[idx].la)), reverse=True)
            assigned = [False] * n_em
            for c_ref in order:
                if assigned[c_ref]:
                    continue
                lo_c = float(em.lines[c_ref].lo)
                if lo_c <= 0.0 or abs(float(em.lines[c_ref].la)) <= 1e-30:
                    assigned[c_ref] = True
                    cluster_of[c_ref] = (c_ref, (c_ref,))
                    continue
                members = [c_ref]
                assigned[c_ref] = True
                for j in range(n_em):
                    if assigned[j]:
                        continue
                    lo_j = float(em.lines[j].lo)
                    if lo_j > 0.0 and abs(lo_j - lo_c) / lam_ref <= 0.02:
                        members.append(j)
                        assigned[j] = True
                members.sort()
                m_tup = tuple(members)
                for j in members:
                    cluster_of[j] = (c_ref, m_tup)
        else:
            cluster_of = [(k, (k,)) for k in range(n_em)]
        if geom_cache is not None:
            geom_cache[:] = [buf_step, eff_arca, based_on, based_on_tol, half_win_deg, cluster_of]

    buffers: list[PeakBuffer] = []
    for k_line, line in enumerate(em.lines):
        c_ref, c_members = cluster_of[k_line]
        if c_ref != k_line:
            buffers.append(
                PeakBuffer(
                    lambda _th2, x_loc: np.zeros_like(x_loc, dtype=np.float64),
                    peak_calc_step=eff_pk_step,
                    peak_buffer_step=buf_step,
                    aberration_range_change_allowed=eff_arca,
                    peak_buffer_based_on=based_on,
                    peak_buffer_based_on_tol=based_on_tol,
                    half_window_deg=half_win_deg,
                    is_noop=True,
                )
            )
            continue

        lh_ratio = (float(line.lh) / ref_lh) if ref_lh > 0.0 else 1.0
        lo_c_ref = float(line.lo)
        w_c_ref = float(line.la)
        w_c_sum = float(sum(float(em.lines[j].la) for j in c_members))
        is_composite = len(c_members) > 1 and abs(w_c_ref) > 1e-30

        def _make_eval(
            k_idx: int = k_line,
            lh_r: float = lh_ratio,
            members_t: tuple[int, ...] = c_members,
            composite: bool = is_composite,
            lo_anchor: float = lo_c_ref,
            w_anchor: float = w_c_ref,
            w_total_c: float = w_c_sum,
        ) -> Callable[[float, np.ndarray], np.ndarray]:
            def _eval_at(th2_deg: float, x_local: np.ndarray) -> np.ndarray:
                th_r = math.radians(0.5 * th2_deg)
                if doc is not None:
                    if bound_pt is not None and bound_conv is not None and extra_state is None:
                        pt_a = bound_pt.eval_at(th_r, peak_calc_step=eff_pk_step)
                        ops_a: Sequence[ConvOp] = bound_conv.ops_at(th_r, peak_calc_step=eff_pk_step)
                    elif bound_pt is not None and bound_conv is not None and extra_state is not None:
                        st = dict(base_state)
                        st.update(extra_state)
                        st["Lam"] = lam_ref
                        st["Th"] = th_r
                        st["Xo"] = th2_deg
                        st["2Th"] = th2_deg
                        st["Rs"] = phase_ctx.rs_mm
                        st["Rp"] = phase_ctx.rp_mm
                        st["Peak_Calculation_Step"] = eff_pk_step
                        pt_a = bound_pt.eval_at(th_r, peak_calc_step=eff_pk_step, state=st)
                        ops_a = bound_conv.ops_at(th_r, peak_calc_step=eff_pk_step, state=st)
                    else:
                        st = dict(base_state)
                        if extra_state is not None:
                            st.update(extra_state)
                        st["Lam"] = lam_ref
                        st["Th"] = th_r
                        st["Xo"] = th2_deg
                        st["2Th"] = th2_deg
                        st["Rs"] = phase_ctx.rs_mm
                        st["Rp"] = phase_ctx.rp_mm
                        st["Peak_Calculation_Step"] = eff_pk_step
                        if abs(math.sin(th_r)) > 1e-12:
                            st.setdefault("D_spacing", lam_ref / (2.0 * math.sin(th_r)))
                        if phase_ctx.cell is not None:
                            st.setdefault("a", phase_ctx.cell.a)
                            st.setdefault("b", phase_ctx.cell.b)
                            st.setdefault("c", phase_ctx.cell.c)
                            st.setdefault("al", phase_ctx.cell.al)
                            st.setdefault("be", phase_ctx.cell.be)
                            st.setdefault("ga", phase_ctx.cell.ga)
                            st.setdefault("cell_volume", phase_ctx.cell.volume)
                        pt_a = PeakTypeSpec.from_ast(
                            None, doc, phase_node=phase_node, xdd_node=xdd_node, th_rad=th_r, state=st
                        )
                        if fpa_spec is not None and fpa_spec._ast_extractor is not None:
                            ops_a = fpa_spec.ops_at(th_r, eff_pk_step)
                        else:
                            ops_a = ()
                else:
                    pt_a = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
                    ops_a = fpa_spec.ops_at(th_r, eff_pk_step) if fpa_spec is not None else ()

                if composite:
                    sin_c = math.sin(th_r)
                    if abs(sin_c) <= 1e-12:
                        return np.zeros_like(x_local, dtype=np.float64)
                    d_c = lo_anchor / (2.0 * sin_c)
                    comp_c = em.project_d_spacing(d_c)
                    em_lines_arg: list[tuple[float, float, float, float, float]] = []
                    for j_m in members_t:
                        tth_j = float(comp_c.two_theta_deg[j_m])
                        if not math.isfinite(tth_j):
                            continue
                        rel_w_j = float(em.lines[j_m].la) / w_anchor
                        lh_j = (float(em.lines[j_m].lh) / ref_lh) if ref_lh > 0.0 else 1.0
                        em_lines_arg.append(
                            (
                                rel_w_j,
                                tth_j,
                                float(comp_c.fwhm_lor_deg[j_m]),
                                float(comp_c.fwhm_gauss_deg[j_m]),
                                lh_j,
                            )
                        )
                    if not em_lines_arg:
                        return np.zeros_like(x_local, dtype=np.float64)
                    return _convolve_peak_pipeline_fast(
                        x_local,
                        None,
                        ops_a,
                        x0=th2_deg,
                        th_rad=th_r,
                        peak_calc_step=eff_pk_step,
                        rs=phase_ctx.rs_mm,
                        rp=phase_ctx.rp_mm,
                        peak_type=pt_a,
                        normalize_output=_should_normalize_peak_output(pt_a, ops_a, target_area=(w_total_c / w_anchor)),
                        target_area=w_total_c / w_anchor,
                        reference_lam_a=lam_ref,
                        ymin_on_ymax=em.ymin_on_ymax,
                        ymin_ref_peak_max=None,
                        emission_lines=tuple(em_lines_arg),
                    )

                if lam_ref != 0.0:
                    comp_lor_arr, comp_gauss_arr = em.component_widths_2th(th_r)
                    comp_lor = float(comp_lor_arr[k_idx])
                    comp_gauss = float(comp_gauss_arr[k_idx])
                else:
                    comp_lor_arr = np.zeros(len(em.lines), dtype=np.float64)
                    comp_gauss_arr = np.zeros(len(em.lines), dtype=np.float64)
                    comp_lor = 0.0
                    comp_gauss = 0.0

                ymin_ref_k = (
                    _compute_single_line_ymin_ref_peak_max(
                        em=em,
                        x_local=x_local,
                        x0=th2_deg,
                        th_r=th_r,
                        ops_r=ops_a,
                        eff_pk_step=eff_pk_step,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        pt_r=pt_a,
                        comp_lor=comp_lor,
                        comp_gauss=comp_gauss,
                        lh_ratio=lh_r,
                        lam_ref=lam_ref,
                    )
                    if len(em.lines) == 1
                    else _compute_cluster_ymin_ref_peak_max(
                        em=em,
                        k_line=k_idx,
                        pt_r=pt_a,
                        th2_deg=th2_deg,
                        comp_lors=comp_lor_arr,
                        comp_gausss=comp_gauss_arr,
                        lam_ref=lam_ref,
                    )
                )
                return _convolve_peak_pipeline_fast(
                    x_local,
                    None,
                    ops_a,
                    x0=th2_deg,
                    th_rad=th_r,
                    peak_calc_step=eff_pk_step,
                    rs=phase_ctx.rs_mm,
                    rp=phase_ctx.rp_mm,
                    peak_type=pt_a,
                    comp_lor_fwhm=comp_lor,
                    comp_gauss_fwhm=comp_gauss,
                    lh_ratio=lh_r,
                    normalize_output=_should_normalize_peak_output(pt_a, ops_a, comp_lor),
                    target_area=1.0,
                    reference_lam_a=lam_ref,
                    ymin_on_ymax=em.ymin_on_ymax,
                    ymin_ref_peak_max=ymin_ref_k,
                )

            return _eval_at

        span_est: Callable[[float], float] | None = None
        if eff_arca is not None and fpa_spec is not None:
            def _span_est(th2_deg: float) -> float:
                th_r = math.radians(0.5 * th2_deg)
                return float(sum(_estimate_op_half_width(op, th2_deg, phase_ctx.rs_mm) for op in fpa_spec.ops_at(th_r, eff_pk_step)))

            span_est = _span_est

        pb_t = (
            template_buffers[k_line]
            if (template_buffers is not None and k_line < len(template_buffers))
            else None
        )
        _pb_t_key = (round(float(eff_pk_step), 12), round(float(buf_step), 12), round(float(half_win_deg), 12))
        _pb_t_cached = _PB_REL_U_TEMPLATE_CACHE.get(_pb_t_key)
        if _pb_t_cached is not None:
            _PB_REL_U_TEMPLATE_CACHE.move_to_end(_pb_t_key)
        if (
            pb_t is not None
            and not pb_t.is_noop
            and pb_t.peak_calc_step == eff_pk_step
            and pb_t.peak_buffer_step == buf_step
            and pb_t.half_window_deg == half_win_deg
            and hasattr(pb_t, "_rel_u")
        ):
            pb_obj = object.__new__(PeakBuffer)
            pb_obj.__dict__.update(
                {
                    "_evaluator": _make_eval(),
                    "is_noop": False,
                    "peak_calc_step": pb_t.peak_calc_step,
                    "peak_buffer_step": pb_t.peak_buffer_step,
                    "aberration_range_change_allowed": eff_arca,
                    "peak_buffer_based_on": based_on,
                    "peak_buffer_based_on_tol": based_on_tol,
                    "half_window_deg": pb_t.half_window_deg,
                    "_span_estimator": span_est,
                    "_n_half": pb_t._n_half,
                    "_rel_u": pb_t._rel_u,
                    "_u0": pb_t._u0,
                    "_u_max": pb_t._u_max,
                    "_inv_dx": pb_t._inv_dx,
                    "_entries": [],
                    "_entry_angles": [],
                    "_grid_entries": {},
                    "_prof_mat": None,
                    "_entry_to_row": {},
                    "num_evaluations": 0,
                }
            )
        elif _pb_t_cached is not None:
            _c_nhalf, _c_relu, _c_u0, _c_umax, _c_invdx = _pb_t_cached
            pb_obj = object.__new__(PeakBuffer)
            pb_obj.__dict__.update(
                {
                    "_evaluator": _make_eval(),
                    "is_noop": False,
                    "peak_calc_step": eff_pk_step,
                    "peak_buffer_step": buf_step,
                    "aberration_range_change_allowed": eff_arca,
                    "peak_buffer_based_on": based_on,
                    "peak_buffer_based_on_tol": based_on_tol,
                    "half_window_deg": half_win_deg,
                    "_span_estimator": span_est,
                    "_n_half": _c_nhalf,
                    "_rel_u": _c_relu,
                    "_u0": _c_u0,
                    "_u_max": _c_umax,
                    "_inv_dx": _c_invdx,
                    "_entries": [],
                    "_entry_angles": [],
                    "_grid_entries": {},
                    "_prof_mat": None,
                    "_entry_to_row": {},
                    "num_evaluations": 0,
                }
            )
        else:
            pb_obj = PeakBuffer(
                _make_eval(),
                peak_calc_step=eff_pk_step,
                peak_buffer_step=buf_step,
                aberration_range_change_allowed=eff_arca,
                peak_buffer_based_on=based_on,
                peak_buffer_based_on_tol=based_on_tol,
                half_window_deg=half_win_deg,
                span_estimator=span_est,
            )
            if not pb_obj.is_noop and hasattr(pb_obj, "_rel_u"):
                _PB_REL_U_TEMPLATE_CACHE[_pb_t_key] = (
                    pb_obj._n_half,
                    pb_obj._rel_u,
                    pb_obj._u0,
                    pb_obj._u_max,
                    pb_obj._inv_dx,
                )
                if len(_PB_REL_U_TEMPLATE_CACHE) > 16:
                    _PB_REL_U_TEMPLATE_CACHE.popitem(last=False)
        pb_obj._cluster_members = c_members  # type: ignore[attr-defined]
        buffers.append(pb_obj)
    return buffers


def _wrap_cached_wppm_ops(ops: Sequence[WppmConvOp]) -> tuple[WppmConvOp, ...]:
    """Wrap reflection-invariant WPPM ops to cache evaluated Fourier kernel arrays across reflections."""
    wrapped: list[WppmConvOp] = []
    for op in ops:
        re_cache: dict[tuple[int, float, float, float], np.ndarray] = {}
        orig_re = op.re_fn

        def _cached_re(
            l_arr: np.ndarray,
            _fn: Callable[[np.ndarray], np.ndarray] = orig_re,
            _c: dict[tuple[int, float, float, float], np.ndarray] = re_cache,
        ) -> np.ndarray:
            la = np.asarray(l_arr, dtype=np.float64)
            n = int(la.size)
            if n == 0:
                return _fn(la)
            is_unif = n <= 3 or abs((float(la[-1]) - float(la[0])) - (n - 1) * (float(la[1]) - float(la[0]))) <= 1e-12 * max(1.0, abs(float(la[-1])))
            if not is_unif:
                return _fn(la)
            key = (n, float(la[0]), float(la[1]) if n > 1 else 0.0, float(la[-1]))
            hit = _c.get(key)
            if hit is not None:
                return hit
            val = np.asarray(_fn(la), dtype=np.float64)
            _c[key] = val
            return val

        im_fn_w = op.im_fn
        if im_fn_w is not None:
            im_cache: dict[tuple[int, float, float, float], np.ndarray] = {}
            orig_im = im_fn_w

            def _cached_im(
                l_arr: np.ndarray,
                _fn: Callable[[np.ndarray], np.ndarray] = orig_im,
                _c: dict[tuple[int, float, float, float], np.ndarray] = im_cache,
            ) -> np.ndarray:
                la = np.asarray(l_arr, dtype=np.float64)
                n = int(la.size)
                if n == 0:
                    return _fn(la)
                is_unif = n <= 3 or abs((float(la[-1]) - float(la[0])) - (n - 1) * (float(la[1]) - float(la[0]))) <= 1e-12 * max(1.0, abs(float(la[-1])))
                if not is_unif:
                    return _fn(la)
                key = (n, float(la[0]), float(la[1]) if n > 1 else 0.0, float(la[-1]))
                hit = _c.get(key)
                if hit is not None:
                    return hit
                val = np.asarray(_fn(la), dtype=np.float64)
                _c[key] = val
                return val

            im_fn_w = _cached_im

        wrapped.append(replace(op, re_fn=_cached_re, im_fn=im_fn_w))
    return tuple(wrapped)


def _evaluate_line_with_wppm(
    *,
    x_loc: np.ndarray,
    tth_k: float,
    th_r: float,
    pt_r: PeakTypeSpec,
    ops_r: Sequence[ConvOp],
    wppm_r: Sequence[WppmConvOp],
    comp_lor: float,
    comp_gauss: float,
    lh_ratio: float,
    eff_pk_step: float,
    rs_mm: float,
    rp_mm: float,
    lam_ref: float,
    half_win: float,
    ymin_on_ymax: float | None = None,
    ymin_ref_peak_max: float | None = None,
) -> np.ndarray:
    dx_u = min(float(eff_pk_step), 0.005)
    lo_u = max(0.01, tth_k - half_win)
    hi_u = min(179.99, tth_k + half_win)
    n_u = max(16, int(math.ceil((hi_u - lo_u) / dx_u)) + 1)
    u_grid = lo_u + np.arange(n_u, dtype=np.float64) * dx_u

    prof_u = _convolve_peak_pipeline_fast(
        u_grid,
        None,
        ops_r,
        x0=tth_k,
        th_rad=th_r,
        peak_calc_step=eff_pk_step,
        rs=rs_mm,
        rp=rp_mm,
        peak_type=pt_r,
        comp_lor_fwhm=comp_lor,
        comp_gauss_fwhm=comp_gauss,
        lh_ratio=lh_ratio,
        normalize_output=True,
        target_area=1.0,
        reference_lam_a=lam_ref,
        ymin_on_ymax=ymin_on_ymax,
        ymin_ref_peak_max=ymin_ref_peak_max,
    )
    for w_op in wppm_r:
        prof_u = wppm_ft_conv_re_im(
            u_grid,
            prof_u,
            w_op.re_fn,
            w_op.im_fn,
            x0=tth_k,
            lam_a=lam_ref,
            l_max=w_op.l_max,
            th2_range=w_op.th2_range,
            min_th2=w_op.min_th2,
            break_on_small=w_op.break_on_small,
            correct_is=w_op.correct_is,
            ft_min=w_op.ft_min,
            normalize=True,
        )
    return np.interp(x_loc, u_grid, prof_u, left=0.0, right=0.0)


def _wppm_fft_scale(w_op: WppmConvOp, x0_deg: float, dx: float, lam_a: float) -> float:
    lam_nm = 0.1 * float(lam_a)
    if lam_nm <= 0.0 or dx <= 0.0:
        return 1.0
    th0 = math.radians(0.5 * float(x0_deg))
    s0 = 2.0 * math.sin(th0) / lam_nm
    x_win_lo = max(0.01, float(x0_deg) - float(w_op.th2_range))
    if w_op.min_th2 is not None:
        x_win_lo = max(x_win_lo, float(w_op.min_th2))
    x_win_hi = min(179.99, float(x0_deg) + float(w_op.th2_range))
    if x_win_hi <= x_win_lo:
        return 1.0
    s_lo = 2.0 * math.sin(math.radians(0.5 * x_win_lo)) / lam_nm
    s_hi = 2.0 * math.sin(math.radians(0.5 * x_win_hi)) / lam_nm
    s_half = max(s0 - s_lo, s_hi - s0, 1e-4)
    ds_nom = float(dx) * (math.pi / 180.0) * max(abs(math.cos(th0)), 0.05) / lam_nm
    ds = min(ds_nom, 0.002)
    m_pts = max(64, int(math.ceil(2.0 * s_half / ds)) + 5)
    return float(1 << max(8, (m_pts - 1).bit_length()))


def _count_phase_modify_peak_ops(
    doc: InpDocument | None,
    phase_node: AstNode | None,
) -> int:
    if doc is None or phase_node is None:
        return 0
    cnt = 0
    for ch in phase_node.children:
        if isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak":
            eqn_p = ch.node_params.get("modify_peak_eqn")
            if eqn_p is not None and eqn_p.expr is not None:
                cnt += 1
    mp = phase_node.node_params.get("modify_peak_eqn")
    if isinstance(mp, ParamDef) and mp.expr is not None:
        cnt += 1
    return cnt


def _accumulate_reflection_with_absorption_edge(
    *,
    y_calc: np.ndarray,
    x_eval: np.ndarray,
    comp: Any,
    em: EmissionProfile,
    pt_r: PeakTypeSpec,
    ops_r: Sequence[ConvOp],
    wppm_r: Sequence[WppmConvOp],
    th_r: float,
    th2_0: float,
    th2_off: float,
    intensity: float,
    eff_pk_step: float,
    rs_mm: float,
    rp_mm: float,
    lam_ref: float,
    ref_lh_orig: float,
    doc: InpDocument | None,
    phase_node: AstNode | None = None,
    refl_state: dict[str, Any],
) -> None:
    edge_spec = em.absorption_edge
    assert edge_spec is not None
    x_min = float(x_eval[0])
    x_max = float(x_eval[-1])
    tth_center = th2_0 + th2_off
    sin_th_r = max(abs(math.sin(th_r)), 1e-12)
    d_ref = lam_ref / (2.0 * sin_th_r)

    # Deduplicate any lam/xdd-level ModifyPeakOp already captured by edge_spec.modify_peak_expr,
    # keeping only ModifyPeakOps explicitly attached to phase_node (if any).
    phase_mod_ops: list[ModifyPeakOp] = []
    if edge_spec.modify_peak_expr is not None:
        all_mods = [op for op in ops_r if isinstance(op, ModifyPeakOp)]
        n_phase_mods = _count_phase_modify_peak_ops(doc, phase_node)
        if n_phase_mods > 0 and all_mods:
            phase_mod_ops = all_mods[-n_phase_mods:]
        ops_no_mod = tuple(op for op in ops_r if not isinstance(op, ModifyPeakOp))
    else:
        ops_no_mod = tuple(ops_r)

    has_lor_op = any(isinstance(op, LorConvOp) for op in ops_no_mod)
    has_gauss_op = any(isinstance(op, GaussConvOp) for op in ops_no_mod)
    pt_comb = replace(
        pt_r,
        lor_fwhm=0.0 if has_lor_op else pt_r.lor_fwhm,
        gauss_fwhm=0.0 if has_gauss_op else pt_r.gauss_fwhm,
    )
    has_sample_w = (pt_comb.lor_fwhm != 0.0) or (pt_comb.gauss_fwhm != 0.0)

    if not ops_no_mod and not wppm_r and not has_sample_w:
        peak_heights: list[float] = []
        for k_line in range(len(em.lines)):
            w_k = float(comp.weights[k_line])
            l_k = max(float(comp.fwhm_lor_deg[k_line]), 1e-6)
            peak_heights.append(abs(w_k) / l_k)
        y_peak_max = max(peak_heights) if peak_heights else 1.0
        ymin_val = max(float(em.ymin_on_ymax), 1e-6)
        u_lo = 179.99
        u_hi = 0.01
        for k_line in range(len(em.lines)):
            th2_line_0 = float(comp.two_theta_deg[k_line])
            if not math.isfinite(th2_line_0) or float(comp.weights[k_line]) == 0.0:
                continue
            tth_k = th2_line_0 + th2_off
            l_k = float(comp.fwhm_lor_deg[k_line])
            g_k = float(comp.fwhm_gauss_deg[k_line])
            ratio = peak_heights[k_line] / max(ymin_val * y_peak_max, 1e-12)
            half_k = 0.5 * l_k * math.sqrt(max(ratio - 1.0, 1.0)) if l_k > 0.0 else 0.0
            half_k = max(half_k, 5.0 * g_k, 0.25)
            u_lo = min(u_lo, tth_k - half_k)
            u_hi = max(u_hi, tth_k + half_k)
        u_lo = max(0.01, min(u_lo, tth_center - 6.0))
        u_hi = min(179.99, max(u_hi, tth_center + 0.25))
    else:
        comp_lor_max = float(np.max(comp.fwhm_lor_deg)) if len(comp.fwhm_lor_deg) else 0.0
        comp_g_max = float(np.max(comp.fwhm_gauss_deg)) if len(comp.fwhm_gauss_deg) else 0.0
        half_win = _estimate_local_half_window(
            pt_r=pt_r,
            ops_r=ops_no_mod,
            wppm_r=wppm_r,
            comp_lor=comp_lor_max,
            comp_gauss=comp_g_max,
            lh_ratio=1.0,
            tth_k=tth_center,
            rs_mm=rs_mm,
            ymin_on_ymax=em.ymin_on_ymax,
            pk_step_dx=eff_pk_step,
        )
        half_win = max(half_win, 6.0)
        u_lo = max(0.01, tth_center - half_win)
        u_hi = min(179.99, tth_center + half_win)

    if edge_spec.max_lam is not None and d_ref > 0.0:
        s_hi = float(edge_spec.max_lam) / (2.0 * d_ref)
        if abs(s_hi) < 0.9999:
            u_hi = min(179.99, max(u_hi, 2.0 * math.degrees(math.asin(s_hi)) + th2_off))
    if edge_spec.min_lam is not None and d_ref > 0.0:
        s_lo = float(edge_spec.min_lam) / (2.0 * d_ref)
        if abs(s_lo) < 0.9999:
            u_lo = max(0.01, min(u_lo, 2.0 * math.degrees(math.asin(s_lo)) + th2_off))

    if u_hi < x_min or u_lo > x_max:
        return
    i_lo = int(np.searchsorted(x_eval, u_lo, side="left"))
    i_hi = int(np.searchsorted(x_eval, u_hi, side="right"))
    if i_hi <= i_lo:
        return
    x_loc = x_eval[i_lo:i_hi]
    dx_u = float(eff_pk_step) if eff_pk_step > 0.0 else 0.01
    n_lo = max(4, int(math.ceil((tth_center - u_lo) / dx_u)))
    n_hi = max(4, int(math.ceil((u_hi - tth_center) / dx_u)))
    u_grid = tth_center + np.arange(-n_lo, n_hi + 1, dtype=np.float64) * dx_u

    y_comb = np.zeros_like(u_grid, dtype=np.float64)
    used_subgrid_pt_eval = False
    for k_line in range(len(em.lines)):
        th2_line_0 = float(comp.two_theta_deg[k_line])
        if not math.isfinite(th2_line_0):
            continue
        tth_k = th2_line_0 + th2_off
        w_k = float(comp.weights[k_line])
        if w_k == 0.0:
            continue
        comp_lor = float(comp.fwhm_lor_deg[k_line])
        comp_gauss = float(comp.fwhm_gauss_deg[k_line])
        lh_ratio = (float(em.lines[k_line].lh) / ref_lh_orig) if ref_lh_orig > 0.0 else 1.0
        tot_w = (
            abs(comp_lor + pt_comb.lor_fwhm)
            + abs(comp_gauss + pt_comb.gauss_fwhm)
            + abs(float(pt_comb.params.get("pv_fwhm", 0.0)))
        )
        subgrid_pt = (not ops_no_mod) and (0.0 < tot_w < 0.9 * dx_u)
        if pt_comb.kind in ("fp", "pv") and (tot_w >= 0.9 * dx_u or subgrid_pt) and tot_w > 0.0:
            if subgrid_pt:
                used_subgrid_pt_eval = True
            y_comb += w_k * pt_comb.evaluate(
                u_grid,
                tth_k,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
            )
        else:
            y_comb += convolve_peak_pipeline(
                u_grid,
                None,
                (),
                x0=tth_k,
                th_rad=th_r,
                peak_calc_step=dx_u,
                rs=rs_mm,
                rp=rp_mm,
                peak_type=pt_comb,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
                normalize_output=True,
                target_area=w_k,
                reference_lam_a=lam_ref,
            )

    if ops_no_mod:
        y_comb = _convolve_peak_pipeline_fast(
            u_grid,
            y_comb,
            ops_no_mod,
            x0=tth_center,
            th_rad=th_r,
            peak_calc_step=dx_u,
            rs=rs_mm,
            rp=rp_mm,
            normalize_output=True,
            target_area=1.0,
            reference_lam_a=lam_ref,
        )
        scale_raw = 1.0
        for op in ops_no_mod:
            if isinstance(op, LpsdConvOp) and not op.beam_spill_correct_intensity:
                kern = _build_kernel_for_op(op, tth_center, dx_u, rs=rs_mm, rp=rp_mm)
                if kern is not None:
                    scale_raw *= float(kern.attenuation)
        y_comb = y_comb * scale_raw

    area_comb = float(np.sum(y_comb) * dx_u)
    for w_op in wppm_r:
        y_comb = wppm_ft_conv_re_im(
            u_grid,
            y_comb,
            w_op.re_fn,
            w_op.im_fn,
            x0=tth_center,
            lam_a=lam_ref,
            l_max=w_op.l_max,
            th2_range=w_op.th2_range,
            min_th2=w_op.min_th2,
            break_on_small=w_op.break_on_small,
            correct_is=w_op.correct_is,
            ft_min=w_op.ft_min,
            normalize=True,
        )
        y_comb = y_comb * _wppm_fft_scale(w_op, tth_center, dx_u, lam_ref)

    lam_u = 2.0 * d_ref * np.sin(np.radians(0.5 * (u_grid - th2_off)))
    raw_edge_scale = 1.0
    for op in ops_no_mod:
        if isinstance(op, (HatConvOp, OneOnXConvOp, ExpConvConstOp, AxialConvOp)):
            kern = _build_kernel_for_op(op, tth_center, dx_u, rs=rs_mm, rp=rp_mm)
            if kern is not None:
                raw_edge_scale *= float(kern.raw_weight_sum)
        elif isinstance(op, LpsdConvOp) and op.th2_range_deg > 0.0 and op.eq_div_deg > 0.0:
            raw_edge_scale *= (
                (8.0 / math.pi)
                * math.radians(float(op.eq_div_deg))
                * math.radians(float(op.th2_range_deg))
                / max(dx_u * abs(math.sin(th_r)), 1e-8)
            )
    y_edge_in = y_comb * raw_edge_scale if raw_edge_scale != 1.0 else y_comb
    edge_nomask = replace(edge_spec, min_lam=None, max_lam=None)
    y_edge = edge_nomask.apply(
        lam_u,
        y_edge_in,
        th_rad=th_r,
        renormalize=False,
        two_theta_deg=u_grid,
        reference_lam=lam_ref,
        doc=doc,
        state=refl_state,
    )
    area_target = float(np.sum(comp.weights)) if used_subgrid_pt_eval else area_comb
    area_edge = float(np.sum(y_edge) * dx_u)
    if area_target > 0.0 and area_edge > 0.0:
        y_edge = y_edge * (area_target / area_edge)
    elif area_edge > 0.0:
        y_edge = y_edge / area_edge

    if phase_mod_ops:
        y_edge = convolve_peak_pipeline(
            u_grid,
            y_edge,
            tuple(phase_mod_ops),
            x0=tth_center,
            th_rad=th_r,
            peak_calc_step=dx_u,
            rs=rs_mm,
            rp=rp_mm,
            normalize_output=True,
            target_area=area_target if area_target > 0.0 else 1.0,
            coord_x_for_modify=lam_u,
            reference_lam_a=lam_ref,
        )

    y_calc[i_lo:i_hi] += intensity * np.interp(x_loc, u_grid, y_edge, left=0.0, right=0.0)


def _accumulate_reflection_with_modify_peak(
    *,
    y_calc: np.ndarray,
    x_eval: np.ndarray,
    comp: Any,
    em: EmissionProfile,
    pt_r: PeakTypeSpec,
    ops_r: Sequence[ConvOp],
    wppm_r: Sequence[WppmConvOp] = (),
    th_r: float,
    th2_0: float,
    th2_off: float,
    intensity: float,
    eff_pk_step: float,
    rs_mm: float,
    rp_mm: float,
    lam_ref: float,
    ref_lh_orig: float,
) -> None:
    x_min = float(x_eval[0])
    x_max = float(x_eval[-1])
    tth_center = th2_0 + th2_off
    comp_lor_max = float(np.max(comp.fwhm_lor_deg)) if len(comp.fwhm_lor_deg) else 0.0
    comp_g_max = float(np.max(comp.fwhm_gauss_deg)) if len(comp.fwhm_gauss_deg) else 0.0
    half_win = _estimate_local_half_window(
        pt_r=pt_r,
        ops_r=ops_r,
        wppm_r=wppm_r,
        comp_lor=comp_lor_max,
        comp_gauss=comp_g_max,
        lh_ratio=1.0,
        tth_k=tth_center,
        rs_mm=rs_mm,
        ymin_on_ymax=em.ymin_on_ymax,
        pk_step_dx=eff_pk_step,
    )
    finite_tths = [float(t) + th2_off for t in comp.two_theta_deg if math.isfinite(float(t))]
    u_lo = max(0.01, (min(finite_tths) if finite_tths else tth_center) - half_win)
    u_hi = min(179.99, (max(finite_tths) if finite_tths else tth_center) + half_win)
    if u_hi < x_min or u_lo > x_max:
        return
    i_lo = int(np.searchsorted(x_eval, u_lo, side="left"))
    i_hi = int(np.searchsorted(x_eval, u_hi, side="right"))
    if i_hi <= i_lo:
        return
    x_loc = x_eval[i_lo:i_hi]

    dx_u = float(eff_pk_step) if eff_pk_step > 0.0 else 0.01
    n_lo = max(4, int(math.ceil((tth_center - u_lo) / dx_u)))
    n_hi = max(4, int(math.ceil((u_hi - tth_center) / dx_u)))
    u_grid = tth_center + np.arange(-n_lo, n_hi + 1, dtype=np.float64) * dx_u

    has_lor_op = any(isinstance(op, LorConvOp) for op in ops_r)
    has_gauss_op = any(isinstance(op, GaussConvOp) for op in ops_r)
    pt_comb = replace(
        pt_r,
        lor_fwhm=0.0 if has_lor_op else pt_r.lor_fwhm,
        gauss_fwhm=0.0 if has_gauss_op else pt_r.gauss_fwhm,
    )

    y_comb = np.zeros_like(u_grid, dtype=np.float64)
    for k_line in range(len(em.lines)):
        th2_line_0 = float(comp.two_theta_deg[k_line])
        if not math.isfinite(th2_line_0):
            continue
        tth_k = th2_line_0 + th2_off
        w_k = float(comp.weights[k_line])
        if w_k == 0.0:
            continue
        comp_lor = float(comp.fwhm_lor_deg[k_line])
        comp_gauss = float(comp.fwhm_gauss_deg[k_line])
        lh_ratio = (float(em.lines[k_line].lh) / ref_lh_orig) if ref_lh_orig > 0.0 else 1.0
        tot_w = (
            abs(comp_lor + pt_comb.lor_fwhm)
            + abs(comp_gauss + pt_comb.gauss_fwhm)
            + abs(float(pt_comb.params.get("pv_fwhm", 0.0)))
        )
        if pt_comb.kind in ("fp", "pv") and tot_w >= 0.9 * dx_u:
            y_comb += w_k * pt_comb.evaluate(
                u_grid,
                tth_k,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
            )
        else:
            y_comb += convolve_peak_pipeline(
                u_grid,
                None,
                (),
                x0=tth_k,
                th_rad=th_r,
                peak_calc_step=dx_u,
                rs=rs_mm,
                rp=rp_mm,
                peak_type=pt_comb,
                comp_lor_fwhm=comp_lor,
                comp_gauss_fwhm=comp_gauss,
                lh_ratio=lh_ratio,
                normalize_output=True,
                target_area=w_k,
                reference_lam_a=lam_ref,
            )

    uses_lam_coord = any(
        isinstance(op, ModifyPeakOp) and getattr(op, "x_in_wavelength", False)
        for op in ops_r
    )
    sin_th = math.sin(th_r)
    if uses_lam_coord and lam_ref > 0.0 and abs(sin_th) > 1e-12:
        d_ref = lam_ref / (2.0 * sin_th)
        coord_x = 2.0 * d_ref * np.sin(np.radians(0.5 * (u_grid - th2_off)))
    else:
        coord_x = u_grid - th2_off
    apply_before = any(op.before_convolutions for op in ops_r if isinstance(op, ModifyPeakOp))

    if not wppm_r:
        prof_u = _convolve_peak_pipeline_fast(
            u_grid,
            y_comb,
            ops_r,
            x0=tth_center,
            th_rad=th_r,
            peak_calc_step=dx_u,
            rs=rs_mm,
            rp=rp_mm,
            normalize_output=True,
            target_area=1.0,
            coord_x_for_modify=coord_x,
            reference_lam_a=lam_ref,
            apply_modify_before_convolutions=apply_before,
        )
    else:
        pre_mods = [op for op in ops_r if isinstance(op, ModifyPeakOp) and apply_before and op.before_convolutions]
        post_mods = [op for op in ops_r if isinstance(op, ModifyPeakOp) and op not in pre_mods]
        main_ops = [op for op in ops_r if not isinstance(op, ModifyPeakOp)]
        prof_u = y_comb
        if pre_mods:
            prof_u = convolve_peak_pipeline(
                u_grid,
                prof_u,
                pre_mods,
                x0=tth_center,
                th_rad=th_r,
                peak_calc_step=dx_u,
                rs=rs_mm,
                rp=rp_mm,
                normalize_output=True,
                target_area=1.0,
                coord_x_for_modify=coord_x,
                reference_lam_a=lam_ref,
            )
        if main_ops:
            prof_u = _convolve_peak_pipeline_fast(
                u_grid,
                prof_u,
                main_ops,
                x0=tth_center,
                th_rad=th_r,
                peak_calc_step=dx_u,
                rs=rs_mm,
                rp=rp_mm,
                normalize_output=True,
                target_area=1.0,
                reference_lam_a=lam_ref,
            )
        for w_op in wppm_r:
            prof_u = wppm_ft_conv_re_im(
                u_grid,
                prof_u,
                w_op.re_fn,
                w_op.im_fn,
                x0=tth_center,
                lam_a=lam_ref,
                l_max=w_op.l_max,
                th2_range=w_op.th2_range,
                min_th2=w_op.min_th2,
                break_on_small=w_op.break_on_small,
                correct_is=w_op.correct_is,
                ft_min=w_op.ft_min,
                normalize=True,
            )
            prof_u = prof_u * _wppm_fft_scale(w_op, tth_center, dx_u, lam_ref)
        if post_mods:
            prof_u = convolve_peak_pipeline(
                u_grid,
                prof_u,
                post_mods,
                x0=tth_center,
                th_rad=th_r,
                peak_calc_step=dx_u,
                rs=rs_mm,
                rp=rp_mm,
                normalize_output=True,
                target_area=1.0,
                coord_x_for_modify=coord_x,
                reference_lam_a=lam_ref,
            )
        area_p = float(np.sum(prof_u) * dx_u)
        if area_p > 0.0:
            prof_u = prof_u / area_p

    y_calc[i_lo:i_hi] += intensity * np.interp(x_loc, u_grid, prof_u, left=0.0, right=0.0)


__all__ = [
    "PatternSimulationResult",
    "PatternSimulator",
    "PeakRecord",
    "PhaseContext",
    "PhaseProfile",
    "PhaseTemplate",
    "XddContext",
    "simulate_document",
]
