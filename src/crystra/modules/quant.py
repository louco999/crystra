"""Quantitative Phase Analysis (QPA): MVW, spiked/amorphous, K-factor, Brindley, MAC/LAC, elemental, DOC."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, AbstractSet, Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    DIsNode,
    FitObjNode,
    HklIsNode,
    InpDocument,
    ParamDef,
    RestraintNode,
    RigidNode,
    SiteNode,
    StrNode,
    XddNode,
    XoIsNode,
)
from crystra.inp.expr import (
    AssignNode,
    BinaryOpNode,
    BlockExprNode,
    CallNode,
    ConstantNode,
    DefStmt,
    ExprEvalError,
    ExprNode,
    IfBlockStmt,
    LocalFnStmt,
    ReturnStmt,
    ScopedExprNode,
    UnaryOpNode,
    VarNode,
)
from crystra.solver.problem import ActiveParamSpec, ParamResult, SolverError, build_scoped_eval_context
from crystra.solver.runner import (
    RefinementResult,
    SessionContext,
    register_mode,
)

if TYPE_CHECKING:
    from crystra.solver.problem import SolveResult


def _is_layer_only_phase(pnode: AstNode | None) -> bool:
    """Return True if *pnode* is a StrNode whose sites are all stacking-fault ``layer`` sites."""
    if pnode is None or not isinstance(pnode, StrNode):
        return False
    site_nodes = [ch for ch in pnode.children if isinstance(ch, SiteNode)]
    return bool(site_nodes) and all(
        getattr(sn, "layer", None) is not None or "layer" in sn.attrs
        for sn in site_nodes
    )


def _is_mvw_readback_cell_mass(pnode: AstNode | None) -> bool:
    """Return True if ``cell_mass`` came from an ``MVW(m, v, w)`` macro expansion."""
    if pnode is None:
        return False
    cm_p = pnode.node_params.get("cell_mass")
    cv_p = pnode.node_params.get("cell_volume")
    wp_p = pnode.node_params.get("weight_percent")
    if not (isinstance(cm_p, ParamDef) and isinstance(cv_p, ParamDef) and isinstance(wp_p, ParamDef)):
        return False
    return (
        cm_p.source_line > 0
        and cm_p.source_line == cv_p.source_line
        and cm_p.source_line == wp_p.source_line
    )


class QuantError(SolverError):
    """Error raised for invalid Quantitative Phase Analysis configuration or inputs."""


AMU_TO_G_PER_CM3_FACTOR: float = 1.6605402
ANGSTROM_TO_KEV: float = 12.3984193

BRINDLEY_X_KNOTS: tuple[float, ...] = (
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.09, -0.08, -0.07, -0.06, -0.05,
    -0.04, -0.03, -0.02, -0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.20, 0.30, 0.40, 0.50,
)
BRINDLEY_TAU_KNOTS: tuple[float, ...] = (
    2.036, 1.807, 1.573, 1.353, 1.162, 1.143, 1.125, 1.108, 1.091, 1.073,
    1.058, 1.042, 1.027, 1.014, 1.000, 0.986, 0.973, 0.960, 0.946, 0.933,
    0.919, 0.906, 0.893, 0.879, 0.866, 0.753, 0.653, 0.569, 0.496,
)


@dataclass(frozen=True)
class PhaseQuantResult:
    """Per-phase quantitative phase analysis metrics."""

    phase_idx: int
    phase_name: str
    xdd_idx: int
    is_dummy: bool
    is_amorphous: bool
    cell_mass: float
    cell_volume: float
    cell_volume_esd: float | None = None
    scale: float = 0.0
    smv: float = 0.0
    brindley_r_cm: float = 0.0
    brindley_factor: float = 1.0
    density_g_cm3: float = 0.0
    density_esd: float | None = None
    phase_mac: float = 0.0
    phase_mac_esd: float | None = None
    phase_lac: float = 0.0
    phase_lac_esd: float | None = None
    weight_percent: float = 0.0
    weight_percent_esd: float | None = None
    corrected_weight_percent: float | None = None
    corrected_weight_percent_esd: float | None = None
    element_masses: dict[str, float] = field(default_factory=dict)
    removed: bool = False

    @property
    def Phase_Density_g_on_cm3(self) -> float:
        return self.density_g_cm3

    @property
    def Phase_Density_g_on_cm3_esd(self) -> float | None:
        return self.density_esd

    @property
    def phase_MAC(self) -> float:
        return self.phase_mac

    @property
    def phase_MAC_esd(self) -> float | None:
        return self.phase_mac_esd

    @property
    def Phase_LAC_1_on_cm(self) -> float:
        return self.phase_lac

    @property
    def Phase_LAC_1_on_cm_esd(self) -> float | None:
        return self.phase_lac_esd


@dataclass(frozen=True)
class ElementalCompEntry:
    """Elemental composition row (`Rietveld`, `Corrected`, `Original`, `Other`)."""

    element: str
    rietveld_wt: float
    rietveld_esd: float | None = None
    corrected_wt: float | None = None
    corrected_esd: float | None = None
    original_wt: float | None = None
    original_esd: float | None = None
    other_wt: float | None = None
    other_esd: float | None = None

    @property
    def weight_percent(self) -> float:
        return self.rietveld_wt

    @property
    def esd(self) -> float | None:
        return self.rietveld_esd


@dataclass
class QuantSummary:
    """Aggregated Quantitative Phase Analysis summary across XDDs and phases."""

    xdd_results: dict[int, dict[str, Any]] = field(default_factory=dict)
    phases: tuple[PhaseQuantResult, ...] = ()
    weight_percent_amorphous: float | None = None
    weight_percent_amorphous_esd: float | None = None
    mixture_mac: float | None = None
    mixture_mac_esd: float | None = None
    mixture_density_g_cm3: float | None = None
    mixture_density_esd: float | None = None
    mixture_lac_1_on_cm: float | None = None
    mixture_lac_esd: float | None = None
    degree_of_crystallinity: float | None = None
    crystalline_area: float | None = None
    amorphous_area: float | None = None
    spiked_phase_idx: int | None = None
    spiked_measured_wt: float | None = None
    spiked_known_wt: float | None = None
    spike_q: float | None = None
    elemental_composition: tuple[ElementalCompEntry, ...] = ()
    has_corrected: bool = False
    has_known_elements: bool = False
    k_factor_wps: dict[int, float] = field(default_factory=dict)
    k_factor_amorphous: float | None = None

    @property
    def mixture_MAC(self) -> float | None:
        return self.mixture_mac

    @property
    def mixture_MAC_esd(self) -> float | None:
        return self.mixture_mac_esd

    @property
    def Mixture_LAC_1_on_cm(self) -> float | None:
        return self.mixture_lac_1_on_cm

    @property
    def Mixture_LAC_1_on_cm_esd(self) -> float | None:
        return self.mixture_lac_esd

    @property
    def mixture_density_g_on_cm3_esd(self) -> float | None:
        return self.mixture_density_esd

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "xdd_results": dict(self.xdd_results),
            "phases": list(self.phases),
            "weight_percent_amorphous": self.weight_percent_amorphous,
            "weight_percent_amorphous_esd": self.weight_percent_amorphous_esd,
            "mixture_mac": self.mixture_mac,
            "mixture_mac_esd": self.mixture_mac_esd,
            "mixture_density_g_cm3": self.mixture_density_g_cm3,
            "mixture_density_esd": self.mixture_density_esd,
            "mixture_lac_1_on_cm": self.mixture_lac_1_on_cm,
            "mixture_lac_esd": self.mixture_lac_esd,
            "degree_of_crystallinity": self.degree_of_crystallinity,
            "crystalline_area": self.crystalline_area,
            "amorphous_area": self.amorphous_area,
            "spiked_phase_idx": self.spiked_phase_idx,
            "spiked_measured_wt": self.spiked_measured_wt,
            "spiked_known_wt": self.spiked_known_wt,
            "spike_q": self.spike_q,
            "elemental_composition": list(self.elemental_composition),
            "has_corrected": self.has_corrected,
            "has_known_elements": self.has_known_elements,
            "k_factor_wps": dict(self.k_factor_wps),
            "k_factor_amorphous": self.k_factor_amorphous,
        }


QuantResult = QuantSummary


# ---------------------------------------------------------------------------
# Pure Chemistry, Brindley & Elemental Helpers
# ---------------------------------------------------------------------------


def strip_element_symbol(species: str, data_reg: DataRegistry | None = None) -> str:
    """Resolve species string (e.g. 'Zr+4', 'O-2', 'D', 'Siv') to canonical uppercase symbol."""
    reg = data_reg if data_reg is not None else get_default_registry()
    try:
        return reg.get_isotope(species).symbol.upper()
    except KeyError:
        letters = "".join(ch for ch in str(species).strip() if ch.isalpha())
        return letters.upper() or str(species).strip().upper()


_ATOMIC_WT_CACHE: dict[tuple[int, str], float] = {}
_MAC_SPEC_CACHE: dict[tuple[int, str, float], float] = {}
_PHASE_CHEM_CACHE: dict[tuple[Any, ...], tuple[float, float, float, float, dict[str, float]]] = {}


def atomic_weight_for_species(species: str, data_reg: DataRegistry | None = None) -> float:
    """Return IUPAC atomic weight (g/mol) from `DataRegistry.get_isotope`."""
    reg = data_reg if data_reg is not None else get_default_registry()
    ckey = (id(reg), str(species))
    hit = _ATOMIC_WT_CACHE.get(ckey)
    if hit is not None:
        return hit
    try:
        val = float(reg.get_isotope(species).standard_atomic_weight)
    except KeyError:
        val = 0.0
    if len(_ATOMIC_WT_CACHE) >= 1024:
        _ATOMIC_WT_CACHE.clear()
    _ATOMIC_WT_CACHE[ckey] = val
    return val


def mac_for_species(species: str, lam_a: float, data_reg: DataRegistry | None = None) -> float:
    """Return NIST mass attenuation coefficient (cm^2/g) at `lam_a` via `DataRegistry.get_mac`."""
    if lam_a <= 0.0:
        return 0.0
    reg = data_reg if data_reg is not None else get_default_registry()
    lam_f = float(lam_a)
    ckey = (id(reg), str(species), lam_f)
    hit = _MAC_SPEC_CACHE.get(ckey)
    if hit is not None:
        return hit
    energy_kev = ANGSTROM_TO_KEV / lam_f
    try:
        val = float(reg.get_mac(species, energy_kev=energy_kev))
    except KeyError:
        val = 0.0
    if len(_MAC_SPEC_CACHE) >= 1024:
        _MAC_SPEC_CACHE.clear()
    _MAC_SPEC_CACHE[ckey] = val
    return val


def brindley_spherical_tau(x: float) -> float:
    """Evaluate exact 29-knot piecewise-linear Brindley spherical microabsorption factor tau(x)."""
    if not math.isfinite(x):
        return 1.0
    return float(np.interp(float(x), BRINDLEY_X_KNOTS, BRINDLEY_TAU_KNOTS))


def compute_phase_chemistry(
    atoms: Sequence[Mapping[str, Any]],
    cell_vol: float,
    lam_a: float,
    data_reg: DataRegistry | None = None,
    *,
    explicit_cell_mass: float | None = None,
) -> tuple[float, float, float, float, dict[str, float]]:
    """Compute `(cell_mass, density_g_cm3, phase_mac, phase_lac, elem_masses)` for a phase."""
    reg = data_reg if data_reg is not None else get_default_registry()
    vol_f = float(cell_vol)
    lam_f = float(lam_a)
    exp_m_f = float(explicit_cell_mass) if explicit_cell_mass is not None else None
    ckey = (
        id(reg),
        tuple((str(a.get("atom", "")), float(a.get("occ", 0.0)), float(a.get("num_posns", 1))) for a in atoms),
        vol_f,
        lam_f,
        exp_m_f,
    )
    hit = _PHASE_CHEM_CACHE.get(ckey)
    if hit is not None:
        cm_h, dn_h, pm_h, pl_h, em_h = hit
        return cm_h, dn_h, pm_h, pl_h, dict(em_h)
    elem_masses: dict[str, float] = {}
    cell_mass = 0.0
    for a in atoms:
        sp = str(a.get("atom", ""))
        occ = float(a.get("occ", 0.0))
        mult = float(a.get("num_posns", 1))
        if occ == 0.0 or mult <= 0.0 or not sp:
            continue
        aw = atomic_weight_for_species(sp, reg)
        if aw <= 0.0:
            continue
        sym = strip_element_symbol(sp, reg)
        mass_contrib = occ * mult * aw
        elem_masses[sym] = elem_masses.get(sym, 0.0) + mass_contrib
        cell_mass += mass_contrib

    if cell_mass <= 0.0 and exp_m_f is not None and exp_m_f > 0.0:
        cell_mass = exp_m_f

    density = (
        AMU_TO_G_PER_CM3_FACTOR * cell_mass / vol_f
        if (vol_f > 0.0 and cell_mass > 0.0)
        else 0.0
    )
    phase_mac = 0.0
    if cell_mass > 0.0 and elem_masses and lam_f > 0.0:
        for sym, m_val in elem_masses.items():
            phase_mac += (m_val / cell_mass) * mac_for_species(sym, lam_f, reg)
    phase_lac = phase_mac * density
    if len(_PHASE_CHEM_CACHE) >= 512:
        _PHASE_CHEM_CACHE.clear()
    _PHASE_CHEM_CACHE[ckey] = (cell_mass, density, phase_mac, phase_lac, dict(elem_masses))
    return cell_mass, density, phase_mac, phase_lac, elem_masses


def solve_brindley_weights(
    scales: Sequence[float],
    masses: Sequence[float],
    vols: Sequence[float],
    macs: Sequence[float],
    lacs: Sequence[float],
    rhos: Sequence[float],
    r_effs: Sequence[float],
) -> tuple[list[float], list[float], float, float, float]:
    """Solve coupled Brindley spherical microabsorption fixed-point system for one XDD.

    Returns `(weights_pct, taus, mix_mac, mix_rho, mix_lac)`.
    """
    n = len(scales)
    if n == 0:
        return [], [], 0.0, 0.0, 0.0
    for r in r_effs:
        if not math.isfinite(r) or r < 0.0:
            raise QuantError(f"brindley_spherical_r_cm must be finite and >= 0, got {r!r}")

    sc_pos = [max(0.0, float(s)) for s in scales]
    max_sc = max(sc_pos) if sc_pos else 0.0
    if max_sc <= 0.0:
        return [0.0] * n, [1.0] * n, 0.0, 0.0, 0.0

    smvs = [(sc_pos[i] / max_sc) * float(masses[i]) * float(vols[i]) for i in range(n)]
    tot_smv = sum(smvs)
    if tot_smv <= 0.0:
        return [0.0] * n, [1.0] * n, 0.0, 0.0, 0.0

    w = [s / tot_smv for s in smvs]
    taus = [1.0] * n

    has_brindley = n > 1 and any(r > 0.0 for r in r_effs)
    if has_brindley:
        for _it in range(150):
            mix_mac = sum(w[i] * macs[i] for i in range(n))
            vol_w = sum(w[i] * vols[i] for i in range(n))
            rho_v_avg = (sum(w[i] * vols[i] * rhos[i] for i in range(n)) / vol_w) if vol_w > 0.0 else 0.0
            mu_bar = mix_mac * rho_v_avg
            new_taus = [
                brindley_spherical_tau((lacs[i] - mu_bar) * r_effs[i]) if r_effs[i] > 0.0 else 1.0
                for i in range(n)
            ]
            q_vals = [smvs[i] / max(new_taus[i], 1e-30) for i in range(n)]
            q_sum = sum(q_vals)
            if q_sum <= 0.0:
                break
            w_new = [q / q_sum for q in q_vals]
            diff = max(abs(w_new[i] - w[i]) for i in range(n))
            w = w_new
            taus = new_taus
            if diff < 1e-13:
                break

    weights_pct = [100.0 * wi for wi in w]
    mix_mac = sum(w[i] * macs[i] for i in range(n))
    inv_rho = sum(w[i] / rhos[i] for i in range(n) if rhos[i] > 0.0)
    mix_rho = (1.0 / inv_rho) if inv_rho > 0.0 else 0.0
    mix_lac = mix_mac * mix_rho
    return weights_pct, taus, mix_mac, mix_rho, mix_lac


def compute_elemental_composition(
    phases: Sequence[PhaseQuantResult],
    *,
    spiked_local_idx: int | None = None,
    spiked_known_wt: float | None = None,
    weight_percent_amorphous: float | None = None,
    known_elements: Mapping[str, float] | None = None,
) -> tuple[ElementalCompEntry, ...]:
    """Compute elemental composition rows (`Rietveld`, `Corrected`, `Original`, `Other`)."""
    all_elems = sorted({e for p in phases for e in p.element_masses})
    if not all_elems:
        return ()

    has_corr = (
        spiked_local_idx is not None
        and spiked_known_wt is not None
        and weight_percent_amorphous is not None
    )
    known_map = dict(known_elements) if known_elements else {}
    has_known = bool(known_map)

    sp_phase = phases[spiked_local_idx] if (has_corr and spiked_local_idx is not None and 0 <= spiked_local_idx < len(phases)) else None
    denom_orig = (1.0 - float(spiked_known_wt) / 100.0) if (has_corr and spiked_known_wt is not None) else 1.0

    rows: list[ElementalCompEntry] = []
    sum_other_known_diff = 0.0

    for sym in all_elems:
        riet_val = 0.0
        corr_val = 0.0
        for p in phases:
            if p.removed or p.cell_mass <= 0.0:
                continue
            frac = p.element_masses.get(sym, 0.0) / p.cell_mass
            riet_val += p.weight_percent * frac
            if has_corr and p.corrected_weight_percent is not None:
                corr_val += p.corrected_weight_percent * frac

        orig_val: float | None = None
        other_val: float | None = None

        if has_corr:
            sp_contrib = 0.0
            if sp_phase is not None and sp_phase.cell_mass > 0.0 and spiked_known_wt is not None:
                sp_contrib = float(spiked_known_wt) * (
                    sp_phase.element_masses.get(sym, 0.0) / sp_phase.cell_mass
                )
            if abs(denom_orig) > 1e-12:
                orig_val = (corr_val - sp_contrib) / denom_orig
                if abs(orig_val) < 1e-12:
                    orig_val = 0.0
            else:
                orig_val = 0.0

        if has_known:
            if sym in known_map:
                base_v = orig_val if (has_corr and orig_val is not None) else riet_val
                other_val = float(known_map[sym]) - base_v
            else:
                other_val = 0.0
            sum_other_known_diff += other_val

        rows.append(
            ElementalCompEntry(
                element=sym,
                rietveld_wt=riet_val,
                corrected_wt=corr_val if has_corr else None,
                original_wt=orig_val,
                other_wt=other_val,
            )
        )

    if has_corr or has_known:
        amor_corr = float(weight_percent_amorphous) if weight_percent_amorphous is not None else 0.0
        amor_orig: float | None = None
        if has_corr:
            amor_orig = (amor_corr / denom_orig) if abs(denom_orig) > 1e-12 else 0.0
        amor_other: float | None = None
        if has_known:
            base_other = amor_orig if (has_corr and amor_orig is not None) else 0.0
            amor_other = base_other - sum_other_known_diff
        rows.append(
            ElementalCompEntry(
                element="Other",
                rietveld_wt=0.0,
                corrected_wt=amor_corr if has_corr else None,
                original_wt=amor_orig,
                other_wt=amor_other,
            )
        )

    return tuple(rows)


# ---------------------------------------------------------------------------
# AST Validation
# ---------------------------------------------------------------------------


def _expr_references_refined_or_runtime(expr: ExprNode, doc: InpDocument, scope_node: AstNode | None) -> bool:
    """Return True if `expr` references a refined parameter or runtime callback/Get."""
    if isinstance(expr, CallNode):
        if expr.func in (
            "Get", "Get_From_String", "Error", "Get_Prm_Error",
            "Bkg_at", "Yobs_at", "Ycalc_at", "Yobs_dx_at",
        ):
            return True
        return any(_expr_references_refined_or_runtime(a, doc, scope_node) for a in expr.args)
    if isinstance(expr, UnaryOpNode):
        return _expr_references_refined_or_runtime(expr.operand, doc, scope_node)
    if isinstance(expr, BinaryOpNode):
        return (
            _expr_references_refined_or_runtime(expr.left, doc, scope_node)
            or _expr_references_refined_or_runtime(expr.right, doc, scope_node)
        )
    if isinstance(expr, ConstantNode):
        return _expr_references_refined_or_runtime(expr.inner, doc, scope_node)
    if isinstance(expr, ScopedExprNode):
        return _expr_references_refined_or_runtime(expr.inner, doc, expr.scope_node or scope_node)
    if isinstance(expr, VarNode):
        pdef = doc._lookup_param_in_scope(expr.name, scope_node)
        if pdef is None:
            return True
        if pdef.is_refined:
            return True
        if pdef.keyword in (
            "weight_percent",
            "corrected_weight_percent",
            "weight_percent_amorphous",
            "cell_mass",
            "cell_volume",
            "phase_MAC",
            "Phase_Density_g_on_cm3",
            "Phase_LAC_1_on_cm",
            "mixture_MAC",
            "mixture_density_g_on_cm3",
            "Mixture_LAC_1_on_cm",
            "degree_of_crystallinity",
            "crystalline_area",
            "amorphous_area",
            "numerical_area",
            "r_wp",
            "r_p",
            "r_exp",
            "gof",
            "r_bragg",
        ):
            return True
        if pdef.expr is not None:
            return _expr_references_refined_or_runtime(pdef.expr, doc, pdef.owner_node or pdef.scope_node or scope_node)
        return False
    return False


def _try_eval_static_param(pdef: ParamDef, doc: InpDocument, scope_node: AstNode | None) -> float | None:
    if pdef.is_refined:
        return None
    if pdef.expr is None:
        return float(pdef.initial_value)
    sc = pdef.owner_node or pdef.scope_node or scope_node
    if _expr_references_refined_or_runtime(pdef.expr, doc, sc):
        return None
    try:
        ctx = doc.make_eval_context(scope_node=sc)
        return float(pdef.expr.eval_float(ctx))
    except ExprEvalError:
        return None


def validate_quant_inp(doc: InpDocument, data_reg: DataRegistry | None = None) -> None:
    """Validate QPA directives/parameters statically (catches invalid bounds/unknown elements early)."""
    reg = data_reg if data_reg is not None else get_default_registry()
    containers: list[AstNode] = list(doc.xdds) if doc.xdds else [doc.root]

    for container in containers:
        spiked_phases = 0
        for node in container.iter_subtree():
            for kw in ("element_weight_percent_known", "element_weight_percent"):
                entries = node.attrs.get(kw)
                if isinstance(entries, list):
                    for item in entries:
                        if isinstance(item, (tuple, list)) and item:
                            atom_sym = str(item[0])
                            try:
                                reg.get_isotope(atom_sym)
                            except KeyError as exc:
                                raise QuantError(
                                    f"Unknown element symbol {atom_sym!r} in {kw}"
                                ) from exc

            if isinstance(node, (StrNode, XoIsNode)) or node.node_type in ("str", "hkl_Is", "d_Is", "xo_Is"):
                sp_raw = node.node_params.get("spiked_phase_measured_weight_percent")
                if sp_raw is None:
                    sp_raw = node.attrs.get("spiked_phase_measured_weight_percent")
                if sp_raw is not None:
                    spiked_phases += 1
                    if spiked_phases > 1:
                        raise QuantError(
                            "At most one phase per XDD may define spiked_phase_measured_weight_percent"
                        )
                    if isinstance(sp_raw, ParamDef):
                        sval = _try_eval_static_param(sp_raw, doc, node)
                        if sval is not None and (not math.isfinite(sval) or sval <= 0.0 or sval > 100.0):
                            raise QuantError(
                                f"spiked_phase_measured_weight_percent must be in (0, 100], got {sval}"
                            )
                    elif isinstance(sp_raw, (int, float)) and not isinstance(sp_raw, bool):
                        sval = float(sp_raw)
                        if not math.isfinite(sval) or sval <= 0.0 or sval > 100.0:
                            raise QuantError(
                                f"spiked_phase_measured_weight_percent must be in (0, 100], got {sval}"
                            )

            br_raw = node.node_params.get("brindley_spherical_r_cm")
            if br_raw is None:
                br_raw = node.attrs.get("brindley_spherical_r_cm")
            if isinstance(br_raw, ParamDef):
                bval = _try_eval_static_param(br_raw, doc, node)
                if bval is not None and (not math.isfinite(bval) or bval < 0.0):
                    raise QuantError(
                        f"brindley_spherical_r_cm must be >= 0, got {bval}"
                    )
            elif isinstance(br_raw, (int, float)) and not isinstance(br_raw, bool):
                bval = float(br_raw)
                if not math.isfinite(bval) or bval < 0.0:
                    raise QuantError(
                        f"brindley_spherical_r_cm must be >= 0, got {bval}"
                    )

    for p in doc.params.all_params:
        if p.name == "k_factor_k_local_":
            kval = _try_eval_static_param(p, doc, p.owner_node or p.scope_node)
            if kval is not None and (not math.isfinite(kval) or kval <= 0.0):
                raise QuantError(f"K_Factor_MAC_K requires K > 0, got {kval}")
        elif p.name == "k_factor_mac_local_":
            mval = _try_eval_static_param(p, doc, p.owner_node or p.scope_node)
            if mval is not None and (not math.isfinite(mval) or mval < 0.0):
                raise QuantError(f"K_Factor_MAC_K requires MAC >= 0, got {mval}")


# ---------------------------------------------------------------------------
# Live Optimization-Time & Post-Fit QPA Computation
# ---------------------------------------------------------------------------


def _eval_pdef_with_id_map(
    pdef: ParamDef | None,
    doc: InpDocument,
    id_values: Mapping[int, float],
    extra_state: Mapping[str, float],
    scope_node: AstNode | None,
    *,
    reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    default: float = 0.0,
    scope_ctx_cache: dict[int, Any] | None = None,
    eval_cache: dict[int, float] | None = None,
) -> float:
    if pdef is None:
        return default
    if pdef.expr is None:
        if pdef.id in id_values:
            return float(id_values[pdef.id])
        return float(pdef.initial_value)
    target_sc = pdef.owner_node or pdef.scope_node or scope_node
    ctx = scope_ctx_cache.get(id(target_sc)) if scope_ctx_cache is not None else None
    if ctx is None:
        ctx = build_scoped_eval_context(
            doc,
            id_values,
            name_overrides=extra_state or None,
            scope_node=target_sc,
            reserved=reserved,
            callbacks=callbacks,
            eval_cache=eval_cache,
            _scope_ctx_cache=scope_ctx_cache,
        )
        if scope_ctx_cache is not None:
            scope_ctx_cache[id(target_sc)] = ctx
    else:
        if reserved is not None and ctx.reserved is not reserved:
            ctx.reserved = reserved
        if callbacks is not None and ctx.callbacks is not callbacks:
            ctx.callbacks = callbacks
    try:
        return float(pdef.expr.eval_float(ctx))
    except ExprEvalError:
        return float(id_values.get(pdef.id, pdef.initial_value))


_SG_CACHE: dict[str, SpaceGroup] = {}
_WYCKOFF_MULT_CACHE: dict[tuple[str, float, float, float], int] = {}


def _cached_space_group(sg_sym: str) -> SpaceGroup | None:
    if not sg_sym:
        return None
    sg = _SG_CACHE.get(sg_sym)
    if sg is None:
        try:
            sg = SpaceGroup.from_symbol(sg_sym)
        except Exception:
            return None
        if len(_SG_CACHE) < 512:
            _SG_CACHE[sg_sym] = sg
    return sg


def _cached_wyckoff_mult(sg: SpaceGroup, sg_sym: str, xyz: tuple[float, float, float]) -> int:
    key = (sg_sym, round(float(xyz[0]), 6), round(float(xyz[1]), 6), round(float(xyz[2]), 6))
    m = _WYCKOFF_MULT_CACHE.get(key)
    if m is not None:
        return m
    try:
        m = int(constrain_site(sg, xyz).multiplicity)
    except Exception:
        m = 1
    if len(_WYCKOFF_MULT_CACHE) < 8192:
        _WYCKOFF_MULT_CACHE[key] = m
    return m


def _extract_live_phase_chemistry(
    doc: InpDocument,
    pnode: AstNode,
    id_values: Mapping[int, float],
    extra_state: Mapping[str, float],
    lam_a: float,
    data_reg: DataRegistry,
    *,
    reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    last_sites_override: Sequence[Any] | None = None,
    last_cell_override: UnitCell | None = None,
    site_mult_cache: dict[int, int] | None = None,
) -> tuple[float, float, float, float, float, dict[str, float], float]:
    """Return `(cell_mass, cell_vol, density, phase_mac, phase_lac, elem_masses, brindley_r)`."""
    local_ctx_cache: dict[int, Any] = {}
    local_eval_cache: dict[int, float] | None = None if callbacks else {}
    if not isinstance(pnode, StrNode):
        cm_p_non = pnode.node_params.get("cell_mass")
        if not isinstance(cm_p_non, ParamDef) or cm_p_non.is_equation:
            return 0.0, 0.0, 0.0, 0.0, 0.0, {}, 0.0
        cm_non = _eval_pdef_with_id_map(
            cm_p_non, doc, id_values, extra_state, pnode, reserved=reserved, callbacks=callbacks,
            scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
        )
        if cm_non <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, {}, 0.0

    sg_sym = str(getattr(pnode, "space_group", None) or pnode.attrs.get("space_group") or "").strip()
    sg = _cached_space_group(sg_sym)

    cell: UnitCell | None = last_cell_override
    if cell is None:
        cell_vals: dict[str, float] = {}
        for ck in ("a", "b", "c", "al", "be", "ga"):
            cp = pnode.node_params.get(ck)
            if isinstance(cp, ParamDef):
                cell_vals[ck] = _eval_pdef_with_id_map(
                    cp, doc, id_values, extra_state, pnode, reserved=reserved, callbacks=callbacks,
                    scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                )
        if any(k in cell_vals for k in ("a", "b", "c")):
            try:
                if sg is not None:
                    cell = UnitCell.from_space_group(sg, cell_vals, use_system_angles=True)
                else:
                    a_v = cell_vals.get("a", 1.0)
                    cell = UnitCell(
                        a=a_v,
                        b=cell_vals.get("b", a_v),
                        c=cell_vals.get("c", a_v),
                        al=cell_vals.get("al", 90.0),
                        be=cell_vals.get("be", 90.0),
                        ga=cell_vals.get("ga", 90.0),
                    )
            except Exception:
                cell = None

    cell_vol = float(cell.volume) if cell is not None else 0.0
    if cell_vol <= 0.0:
        cv_p = pnode.node_params.get("cell_volume")
        if isinstance(cv_p, ParamDef) and not cv_p.is_equation:
            cv_val = _eval_pdef_with_id_map(
                cv_p, doc, id_values, extra_state, pnode, reserved=reserved, callbacks=callbacks,
                scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
            )
            if cv_val > 0.0:
                cell_vol = cv_val

    layer_only = _is_layer_only_phase(pnode)
    atoms_list: list[dict[str, Any]] = []
    if not layer_only:
        if last_sites_override:
            for sm in last_sites_override:
                mult = _cached_wyckoff_mult(sg, sg_sym, sm.xyz) if sg is not None else 1
                for sp, occ in sm.occupancies:
                    atoms_list.append({"atom": sp, "occ": float(occ), "num_posns": mult})
        else:
            site_nodes = [ch for ch in pnode.children if isinstance(ch, SiteNode)]
            for snode in site_nodes:
                if getattr(snode, "layer", None) is not None or "layer" in snode.attrs:
                    continue
                cached_m = site_mult_cache.get(id(snode)) if site_mult_cache is not None else None
                if cached_m is not None:
                    mult = cached_m
                else:
                    x_v = _eval_pdef_with_id_map(
                        snode.node_params.get("x"), doc, id_values, extra_state, snode, reserved=reserved, callbacks=callbacks,
                        scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                    )
                    y_v = _eval_pdef_with_id_map(
                        snode.node_params.get("y"), doc, id_values, extra_state, snode, reserved=reserved, callbacks=callbacks,
                        scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                    )
                    z_v = _eval_pdef_with_id_map(
                        snode.node_params.get("z"), doc, id_values, extra_state, snode, reserved=reserved, callbacks=callbacks,
                        scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                    )
                    if sg is not None:
                        mult = _cached_wyckoff_mult(sg, sg_sym, (x_v, y_v, z_v))
                    else:
                        np_p = snode.node_params.get("num_posns")
                        mult = int(round(_eval_pdef_with_id_map(
                            np_p, doc, id_values, extra_state, snode, default=1.0,
                            scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                        )))
                    if site_mult_cache is not None:
                        site_mult_cache[id(snode)] = mult
                for sp_name, occ_p in snode.occupancies:
                    occ_v = _eval_pdef_with_id_map(
                        occ_p, doc, id_values, extra_state, snode, reserved=reserved, callbacks=callbacks, default=1.0,
                        scope_ctx_cache=local_ctx_cache, eval_cache=local_eval_cache,
                    )
                    atoms_list.append({"atom": sp_name, "occ": occ_v, "num_posns": mult})

    exp_mass: float | None = None
    cm_p = pnode.node_params.get("cell_mass")
    if isinstance(cm_p, ParamDef) and not cm_p.is_equation and not (layer_only and _is_mvw_readback_cell_mass(pnode)):
        cm_val = _eval_pdef_with_id_map(
            cm_p, doc, id_values, extra_state, pnode, reserved=reserved, callbacks=callbacks
        )
        if cm_val > 0.0:
            exp_mass = cm_val

    cell_mass, density, phase_mac, phase_lac, elem_masses = compute_phase_chemistry(
        atoms_list, cell_vol, lam_a, data_reg, explicit_cell_mass=exp_mass
    )

    br_r = 0.0
    br_p = pnode.node_params.get("brindley_spherical_r_cm")
    if isinstance(br_p, ParamDef):
        br_r = _eval_pdef_with_id_map(
            br_p, doc, id_values, extra_state, pnode, reserved=reserved, callbacks=callbacks
        )
    elif isinstance(pnode.attrs.get("brindley_spherical_r_cm"), (int, float)):
        br_r = float(pnode.attrs["brindley_spherical_r_cm"])

    return cell_mass, cell_vol, density, phase_mac, phase_lac, elem_masses, br_r


_LIVE_QPA_GET_KEYS: frozenset[str] = frozenset({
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
})

_LIVE_QPA_PARAM_KEYWORDS: frozenset[str] = frozenset({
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
})


_INF_DEPTH = 10**9


def _expr_references_live_qpa(
    expr: ExprNode | None,
    doc: InpDocument,
    scope_node: AstNode | None,
    elem_targets: set[str],
    seen: set[int] | None = None,
    seen_fns: set[str] | None = None,
    memo: dict[tuple[str, Any, int], bool] | None = None,
) -> bool:
    if expr is None:
        return False
    shared_memo = memo if memo is not None else {}
    active_pds: dict[int, int] = {pid: 0 for pid in seen} if seen else {}
    active_fns: dict[str, int] = {fn: 0 for fn in seen_fns} if seen_fns else {}
    base_depth = len(active_pds) + len(active_fns)

    def _walk(node: ExprNode | None, sc: AstNode | None, depth: int) -> tuple[bool, int]:
        if node is None:
            return False, _INF_DEPTH
        sc_id = id(sc) if sc is not None else 0
        ex_key = ("ex", id(node), sc_id)
        cached = shared_memo.get(ex_key)
        if cached is not None:
            return cached, _INF_DEPTH

        res = False
        min_back = _INF_DEPTH

        if isinstance(node, CallNode):
            if node.func == "Get_Element_Weight":
                shared_memo[ex_key] = True
                return True, _INF_DEPTH
            if node.func == "Get" and node.args:
                a0 = node.args[0]
                if isinstance(a0, VarNode) and a0.name in _LIVE_QPA_GET_KEYS:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
            for a in node.args:
                r_a, bd_a = _walk(a, sc, depth + 1)
                if r_a:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
                if bd_a < min_back:
                    min_back = bd_a
            if node.func in doc.functions:
                fn_name = node.func
                if fn_name in active_fns:
                    return False, min(min_back, active_fns[fn_name])
                fn_key = ("fn", fn_name, sc_id)
                fn_cached = shared_memo.get(fn_key)
                if fn_cached is not None:
                    if fn_cached:
                        shared_memo[ex_key] = True
                        return True, _INF_DEPTH
                else:
                    fn_depth = depth + 1
                    active_fns[fn_name] = fn_depth
                    try:
                        r_fn, bd_fn = _walk(doc.functions[fn_name].body, sc, fn_depth)
                    finally:
                        active_fns.pop(fn_name, None)
                    if r_fn:
                        shared_memo[fn_key] = True
                        shared_memo[ex_key] = True
                        return True, _INF_DEPTH
                    if bd_fn >= fn_depth:
                        shared_memo[fn_key] = False
                    elif bd_fn < min_back:
                        min_back = bd_fn
        elif isinstance(node, UnaryOpNode):
            res, min_back = _walk(node.operand, sc, depth + 1)
        elif isinstance(node, BinaryOpNode):
            r_l, bd_l = _walk(node.left, sc, depth + 1)
            if r_l:
                res, min_back = True, _INF_DEPTH
            else:
                r_r, bd_r = _walk(node.right, sc, depth + 1)
                if r_r:
                    res, min_back = True, _INF_DEPTH
                else:
                    res, min_back = False, min(bd_l, bd_r)
        elif isinstance(node, ConstantNode):
            res, min_back = _walk(node.inner, sc, depth + 1)
        elif isinstance(node, ScopedExprNode):
            res, min_back = _walk(node.inner, node.scope_node or sc, depth + 1)
        elif isinstance(node, (ReturnStmt, AssignNode)):
            res, min_back = _walk(node.value, sc, depth + 1)
        elif isinstance(node, DefStmt):
            for _nm, init in node.declarations:
                if init is not None:
                    r_d, bd_d = _walk(init, sc, depth + 1)
                    if r_d:
                        res, min_back = True, _INF_DEPTH
                        break
                    if bd_d < min_back:
                        min_back = bd_d
        elif isinstance(node, LocalFnStmt):
            res, min_back = _walk(node.fn_def.body, sc, depth + 1)
        elif isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                r_c, bd_c = _walk(cond, sc, depth + 1)
                if r_c:
                    res = True
                    break
                if bd_c < min_back:
                    min_back = bd_c
                for s in stmts:
                    r_s, bd_s = _walk(s, sc, depth + 1)
                    if r_s:
                        res = True
                        break
                    if bd_s < min_back:
                        min_back = bd_s
                if res:
                    break
            if not res:
                for s in node.else_stmts:
                    r_s, bd_s = _walk(s, sc, depth + 1)
                    if r_s:
                        res = True
                        break
                    if bd_s < min_back:
                        min_back = bd_s
        elif isinstance(node, BlockExprNode):
            for s in node.stmts:
                r_s, bd_s = _walk(s, sc, depth + 1)
                if r_s:
                    res = True
                    break
                if bd_s < min_back:
                    min_back = bd_s
        elif isinstance(node, VarNode):
            if node.name in elem_targets or node.name in _LIVE_QPA_GET_KEYS:
                shared_memo[ex_key] = True
                return True, _INF_DEPTH
            pdef = doc._lookup_param_in_scope(node.name, sc)
            if pdef is not None:
                if pdef.keyword in _LIVE_QPA_PARAM_KEYWORDS:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
                if pdef.expr is not None:
                    if pdef.id in active_pds:
                        return False, active_pds[pdef.id]
                    pd_sc = pdef.owner_node or pdef.scope_node or sc
                    pd_key = ("pd", pdef.id, id(pd_sc) if pd_sc is not None else 0)
                    pd_cached = shared_memo.get(pd_key)
                    if pd_cached is not None:
                        if pd_cached:
                            shared_memo[ex_key] = True
                            return True, _INF_DEPTH
                    else:
                        pd_depth = depth + 1
                        active_pds[pdef.id] = pd_depth
                        try:
                            r_pd, bd_pd = _walk(pdef.expr, pd_sc, pd_depth)
                        finally:
                            active_pds.pop(pdef.id, None)
                        if r_pd:
                            shared_memo[pd_key] = True
                            shared_memo[ex_key] = True
                            return True, _INF_DEPTH
                        if bd_pd >= pd_depth:
                            shared_memo[pd_key] = False
                        else:
                            min_back = bd_pd

        if res:
            shared_memo[ex_key] = True
            return True, _INF_DEPTH
        if min_back >= depth:
            shared_memo[ex_key] = False
            return False, _INF_DEPTH
        return False, min_back

    ans, _ = _walk(expr, scope_node, base_depth + 1)
    return ans


def doc_uses_live_qpa(doc: InpDocument) -> bool:
    """Detect whether `doc` uses live optimization-time QPA expressions/restraints."""
    elem_targets: set[str] = set()
    for node in doc.root.iter_subtree():
        entries = node.attrs.get("element_weight_percent")
        if isinstance(entries, list):
            for it in entries:
                if isinstance(it, (tuple, list)) and len(it) >= 2 and it[1]:
                    elem_targets.add(str(it[1]))
    if elem_targets:
        return True
    memo: dict[tuple[str, Any, int], bool] = {}
    for pdef in doc.params.all_params:
        sc = pdef.owner_node or pdef.scope_node or doc.root
        for attr in pdef.attrs.values():
            if attr.expr is not None and _expr_references_live_qpa(
                attr.expr, doc, sc, elem_targets, memo=memo
            ):
                return True
        if pdef.expr is None:
            continue
        if pdef.keyword in ("prm", "local", "out_eqn", "existing_prm"):
            continue
        if _expr_references_live_qpa(pdef.expr, doc, sc, elem_targets, memo=memo):
            return True
    for node in doc.root.iter_subtree():
        if isinstance(node, (RestraintNode, FitObjNode)) and node.eqn is not None:
            if _expr_references_live_qpa(node.eqn, doc, node, elem_targets, memo=memo):
                return True
    return False


def make_scoped_get_element_weight_cb(
    elem_masses_by_phase: Mapping[int, Mapping[str, float]],
    data_reg: DataRegistry,
    *,
    fallback_phase_node: AstNode | None = None,
) -> Callable[[str, Any], float]:
    """Return a context-aware `Get_Element_Weight(sym, ctx)` callback returning phase cell element mass."""

    def _cb(sym: str, eval_ctx: Any = None) -> float:
        elem_key = strip_element_symbol(str(sym), data_reg)
        sc = (
            getattr(eval_ctx, "_solver_scope_node", None)
            or getattr(eval_ctx, "_scope_node", None)
            or fallback_phase_node
        )
        cur = sc
        target_pn: AstNode | None = None
        while cur is not None:
            if isinstance(cur, (StrNode, HklIsNode, DIsNode, XoIsNode)):
                target_pn = cur
                break
            cur = getattr(cur, "parent", None)
        if target_pn is None:
            target_pn = fallback_phase_node
        if target_pn is not None and id(target_pn) in elem_masses_by_phase:
            return float(elem_masses_by_phase[id(target_pn)].get(elem_key, 0.0))
        return float(atomic_weight_for_species(str(sym), data_reg))

    return _cb


def evaluate_live_xdd_qpa(
    doc: InpDocument,
    xdd_node: AstNode,
    phase_nodes: Sequence[AstNode],
    id_values: Mapping[int, float],
    extra_state: Mapping[str, float],
    data_reg: DataRegistry,
    lam_a: float,
    *,
    target_phase_node: AstNode | None = None,
    exclude_scale_phase_node: AstNode | None = None,
    reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    include_brindley: bool = True,
    out_id_values: dict[int, float] | None = None,
    out_callbacks: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute live `(qpa_attrs_for_target, named_qpa_and_element_targets)` for one XDD during optimization."""
    chem_list: list[tuple[AstNode, float, float, float, float, float, dict[str, float], float]] = []
    for pnode in phase_nodes:
        cm, cv, rho, mac, lac, em, br_r = _extract_live_phase_chemistry(
            doc, pnode, id_values, extra_state, lam_a, data_reg, reserved=reserved, callbacks=callbacks
        )
        chem_list.append((pnode, cm, cv, rho, mac, lac, em, br_r))

    elem_masses_by_phase = {id(pnode): em for pnode, _cm, _cv, _rho, _mac, _lac, em, _br in chem_list}
    gew_cb = make_scoped_get_element_weight_cb(
        elem_masses_by_phase, data_reg, fallback_phase_node=target_phase_node
    )
    live_cbs: dict[str, Any] = dict(callbacks) if callbacks else {}
    live_cbs["__get_element_weight_ctx__"] = gew_cb
    live_cbs.setdefault("Get_Element_Weight", lambda sym, _cb=gew_cb: _cb(sym, None))
    if out_callbacks is not None:
        out_callbacks["__get_element_weight_ctx__"] = gew_cb
        out_callbacks.setdefault("Get_Element_Weight", live_cbs["Get_Element_Weight"])

    id_vals_eff = dict(id_values)
    named_qpa: dict[str, float] = {}
    for pnode, cm, cv, rho, mac, lac, _em, _br in chem_list:
        if cm <= 0.0 and cv <= 0.0:
            continue
        for kw_c, val_c in (
            ("cell_mass", cm),
            ("cell_volume", cv),
            ("phase_MAC", mac),
            ("Phase_Density_g_on_cm3", rho),
            ("Phase_LAC_1_on_cm", lac),
        ):
            pd_c = pnode.node_params.get(kw_c)
            if isinstance(pd_c, ParamDef) and not pd_c.is_equation:
                id_vals_eff[pd_c.id] = float(val_c)
                if out_id_values is not None:
                    out_id_values[pd_c.id] = float(val_c)
                if not pd_c.is_anonymous and not pd_c.is_local and pd_c.name:
                    named_qpa[pd_c.name] = float(val_c)

    # Pass 1: evaluate non-QPA-coupled scales; defer QPA-coupled scales unless excluded to break recursion
    live_memo: dict[tuple[str, Any, int], bool] = {}
    scales: list[float] = [0.0] * len(chem_list)
    deferred_live: list[int] = []
    for i, (pnode, cm, cv, _rho, _mac, _lac, _em, _br) in enumerate(chem_list):
        if cm <= 0.0 or cv <= 0.0:
            continue
        sc_p = pnode.node_params.get("scale")
        if isinstance(sc_p, ParamDef):
            if sc_p.expr is not None and _expr_references_live_qpa(
                sc_p.expr, doc, pnode, set(), memo=live_memo
            ):
                if exclude_scale_phase_node is None or pnode is not exclude_scale_phase_node:
                    deferred_live.append(i)
                continue
            sc_res = dict(reserved) if reserved else {}
            sc_res["cell_mass"] = cm
            sc_res["cell_volume"] = cv
            scales[i] = max(
                0.0,
                _eval_pdef_with_id_map(
                    sc_p, doc, id_vals_eff, extra_state, pnode, reserved=sc_res, callbacks=live_cbs, default=1.0
                ),
            )
        else:
            scales[i] = 1.0

    # Pass 2: evaluate QPA-coupled scales (e.g. Known_Weight_Percent) using sum_smvs_minus_this
    if deferred_live:
        smvs_prelim = [scales[i] * chem_list[i][1] * chem_list[i][2] for i in range(len(chem_list))]
        for i in deferred_live:
            pnode, cm, cv, _rho, _mac, _lac, _em, _br = chem_list[i]
            sc_p = pnode.node_params.get("scale")
            if isinstance(sc_p, ParamDef):
                other_sum = sum(smvs_prelim[k] for k in range(len(chem_list)) if k != i)
                sc_res = dict(reserved) if reserved else {}
                sc_res["cell_mass"] = cm
                sc_res["cell_volume"] = cv
                sc_res["smv"] = smvs_prelim[i]
                sc_res["sum_smvs"] = sum(smvs_prelim)
                sc_res["sum_smvs_minus_this"] = other_sum
                scales[i] = max(
                    0.0,
                    _eval_pdef_with_id_map(
                        sc_p, doc, id_vals_eff, extra_state, pnode, reserved=sc_res, callbacks=live_cbs, default=1.0
                    ),
                )
                smvs_prelim[i] = scales[i] * cm * cv

    part_indices = [i for i, (_pn, cm, cv, *_r) in enumerate(chem_list) if cm > 0.0 and cv > 0.0]
    smvs = [scales[i] * chem_list[i][1] * chem_list[i][2] for i in range(len(chem_list))]
    sum_smvs = sum(smvs[i] for i in part_indices)

    if include_brindley and part_indices:
        try:
            wps_part, _taus, mix_mac, mix_rho, mix_lac = solve_brindley_weights(
                [scales[i] for i in part_indices],
                [chem_list[i][1] for i in part_indices],
                [chem_list[i][2] for i in part_indices],
                [chem_list[i][4] for i in part_indices],
                [chem_list[i][5] for i in part_indices],
                [chem_list[i][3] for i in part_indices],
                [max(0.0, chem_list[i][7]) for i in part_indices],
            )
        except QuantError:
            wps_part = [0.0] * len(part_indices)
            mix_mac = mix_rho = mix_lac = 0.0
    else:
        wps_part = [
            (100.0 * smvs[i] / sum_smvs) if sum_smvs > 0.0 else 0.0
            for i in part_indices
        ]
        mix_mac = sum((wps_part[k] / 100.0) * chem_list[i][4] for k, i in enumerate(part_indices))
        inv_rho = sum(
            (wps_part[k] / 100.0) / chem_list[i][3]
            for k, i in enumerate(part_indices)
            if chem_list[i][3] > 0.0
        )
        mix_rho = (1.0 / inv_rho) if inv_rho > 0.0 else 0.0
        mix_lac = mix_mac * mix_rho

    wp_by_idx = {i: wps_part[k] for k, i in enumerate(part_indices)}

    # Check if an internal standard spike is present for element_weight_percent correction
    corr_wp_by_idx = dict(wp_by_idx)
    spiked_idx: int | None = None
    spiked_known_wt: float | None = None
    for i in part_indices:
        pnode = chem_list[i][0]
        sp_raw = pnode.node_params.get("spiked_phase_measured_weight_percent") or pnode.attrs.get(
            "spiked_phase_measured_weight_percent"
        )
        if sp_raw is not None:
            spiked_idx = i
            if isinstance(sp_raw, ParamDef):
                spiked_known_wt = _eval_pdef_with_id_map(
                    sp_raw, doc, id_vals_eff, extra_state, pnode, reserved=reserved, callbacks=live_cbs
                )
            elif isinstance(sp_raw, (int, float)):
                spiked_known_wt = float(sp_raw)
            break
    wp_amorph_live: float | None = None
    if spiked_idx is not None and spiked_known_wt is not None and wp_by_idx.get(spiked_idx, 0.0) > 0.0:
        q = spiked_known_wt / wp_by_idx[spiked_idx]
        wp_amorph_live = 100.0 * (1.0 - q)
        for i in part_indices:
            corr_wp_by_idx[i] = q * wp_by_idx[i]

    for i in part_indices:
        pnode = chem_list[i][0]
        for kw_w, val_w in (
            ("weight_percent", wp_by_idx.get(i, 0.0)),
            ("corrected_weight_percent", corr_wp_by_idx.get(i, 0.0)),
        ):
            pd_w = pnode.node_params.get(kw_w)
            if isinstance(pd_w, ParamDef) and not pd_w.is_equation:
                if out_id_values is not None:
                    out_id_values[pd_w.id] = float(val_w)
                if not pd_w.is_anonymous and not pd_w.is_local and pd_w.name:
                    named_qpa[pd_w.name] = float(val_w)

    for scope_n in (xdd_node, doc.root):
        for mkey, mval in (
            ("mixture_MAC", mix_mac),
            ("mixture_density_g_on_cm3", mix_rho),
            ("Mixture_LAC_1_on_cm", mix_lac),
            ("weight_percent_amorphous", wp_amorph_live),
        ):
            if mval is None:
                continue
            mp = scope_n.node_params.get(mkey)
            if isinstance(mp, ParamDef) and not mp.is_equation:
                if out_id_values is not None:
                    out_id_values[mp.id] = float(mval)
                if not mp.is_anonymous and not mp.is_local and mp.name:
                    named_qpa[mp.name] = float(mval)

    elem_targets: dict[str, float] = {}
    ewp_entries = xdd_node.attrs.get("element_weight_percent")
    if isinstance(ewp_entries, list):
        for item in ewp_entries:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                atom_sym = str(item[0])
                target_name = str(item[1])
                elem_key = strip_element_symbol(atom_sym, data_reg)
                e_val = 0.0
                for i in part_indices:
                    cm = chem_list[i][1]
                    em = chem_list[i][6]
                    if cm > 0.0:
                        e_val += corr_wp_by_idx[i] * (em.get(elem_key, 0.0) / cm)
                elem_targets[target_name] = e_val
                if len(item) >= 3 and isinstance(item[2], ParamDef) and not item[2].is_equation:
                    if out_id_values is not None:
                        out_id_values[item[2].id] = e_val

    attrs_out: dict[str, float] = {
        "sum_smvs": sum_smvs,
        "mixture_MAC": mix_mac,
        "mixture_density_g_on_cm3": mix_rho,
        "Mixture_LAC_1_on_cm": mix_lac,
    }
    if wp_amorph_live is not None:
        attrs_out["weight_percent_amorphous"] = wp_amorph_live
    if target_phase_node is not None:
        for i, (pnode, cm, cv, rho, mac, lac, _em, _br) in enumerate(chem_list):
            if pnode is target_phase_node:
                other_smv = sum(smvs[k] for k in part_indices if k != i)
                attrs_out["cell_mass"] = cm
                attrs_out["cell_volume"] = cv
                attrs_out["smv"] = smvs[i]
                attrs_out["sum_smvs_minus_this"] = other_smv
                attrs_out["weight_percent"] = wp_by_idx.get(i, 0.0)
                attrs_out["corrected_weight_percent"] = corr_wp_by_idx.get(i, 0.0)
                attrs_out["phase_MAC"] = mac
                attrs_out["Phase_Density_g_on_cm3"] = rho
                attrs_out["Phase_LAC_1_on_cm"] = lac
                break

    merged_named = {**named_qpa, **elem_targets}
    return attrs_out, merged_named


class QuantCalculator:
    """Quantitative Phase Analysis calculator and post-fit ESD propagator."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg = data_reg if data_reg is not None else get_default_registry()

    def validate(self, doc: InpDocument) -> None:
        validate_quant_inp(doc, self.data_reg)

    @staticmethod
    def _xdd_lam_a(x_st: Any) -> float:
        lam_a = float(getattr(x_st.xdd_ctx, "lam_a", 1.540596))
        for p_st in x_st.phases:
            if p_st.base_ctx.emission is not None and p_st.base_ctx.emission.lines:
                best_line = max(p_st.base_ctx.emission.lines, key=lambda ln: float(ln.la))
                if best_line.lo > 0.0:
                    return float(best_line.lo)
        return lam_a

    def _compute_all_xdds_scalar(
        self,
        doc: InpDocument,
        model: Any,
        theta: np.ndarray,
        id_values: Mapping[int, float],
        extra_state: Mapping[str, float],
        *,
        use_converged_meta: bool,
        phase_meta_by_global: Mapping[int, tuple[float, float, Any, Any, list[dict[str, Any]]]] | None = None,
        removed_phase_indices: AbstractSet[int] | None = None,
        site_mult_cache: dict[int, int] | None = None,
        reusable_chem_by_xp: Mapping[tuple[int, int], tuple[float, float, float, float, float, dict[str, float], float]] | None = None,
        out_chem_by_xp: dict[tuple[int, int], tuple[float, float, float, float, float, dict[str, float], float]] | None = None,
        reusable_xdd_pack: Mapping[int, tuple[dict[str, Any], list[PhaseQuantResult], dict[int, float], dict[str, float], dict[int, float], float | None]] | None = None,
        out_xdd_pack: dict[int, tuple[dict[str, Any], list[PhaseQuantResult], dict[int, float], dict[str, float], dict[int, float], float | None]] | None = None,
    ) -> tuple[
        dict[int, dict[str, Any]],
        list[PhaseQuantResult],
        dict[int, float],
        dict[int, dict[str, float]],
        dict[int, float],
        dict[int, float],
    ]:
        """Evaluate all XDD QPA scalars for a parameter vector `theta` (fast, no pattern simulation).

        Returns `(xdd_data, phase_results, pdef_vals_by_id, elem_targets_by_xdd, k_wps, k_amor_by_xdd)`.
        """
        removed_set = removed_phase_indices or frozenset()
        xdd_data: dict[int, dict[str, Any]] = {}
        phase_results: list[PhaseQuantResult] = []
        pdef_vals: dict[int, float] = {}
        elem_targets_by_xdd: dict[int, dict[str, float]] = {}
        k_wps_by_phase: dict[int, float] = {}
        k_amor_by_xdd: dict[int, float] = {}

        from crystra.physics.simulator import _collect_phase_nodes

        g_idx_by_node_id = {id(pn): gi for gi, pn in enumerate(getattr(model, "all_phase_nodes", ()) or ())}

        for x_st in model.xdd_states:
            if reusable_xdd_pack is not None and x_st.xdd_idx in reusable_xdd_pack:
                xd_r, ph_r, pd_r, et_r, kwp_r, kam_r = reusable_xdd_pack[x_st.xdd_idx]
                xdd_data[x_st.xdd_idx] = xd_r
                phase_results.extend(ph_r)
                pdef_vals.update(pd_r)
                elem_targets_by_xdd[x_st.xdd_idx] = et_r
                k_wps_by_phase.update(kwp_r)
                if kam_r is not None:
                    k_amor_by_xdd[x_st.xdd_idx] = kam_r
                continue
            pdef_vals_x: dict[int, float] | None = {} if out_xdd_pack is not None else None
            k_wps_x: dict[int, float] | None = {} if out_xdd_pack is not None else None
            lam_a = self._xdd_lam_a(x_st)
            x_node = x_st.xdd_node
            x_res = {
                "X1": float(x_st.bkg_x_min),
                "X2": float(x_st.bkg_x_max),
                "Lam": lam_a,
                "Peak_Calculation_Step": 0.01,
            }
            p_st_by_node = {id(ps.phase_node): ps for ps in x_st.phases}
            local_p_nodes = (
                list(_collect_phase_nodes(x_node))
                if isinstance(x_node, XddNode)
                else [ps.phase_node for ps in x_st.phases]
            )

            raw_entries: list[dict[str, Any]] = []
            deferred_scale_indices: list[int] = []
            chem_cache: list[tuple[float, float, float, float, float, dict[str, float], float]] = []
            id_vals_x = dict(id_values)
            elem_masses_by_phase_x: dict[int, dict[str, float]] = {}

            for loc_i, pnode in enumerate(local_p_nodes):
                p_st = p_st_by_node.get(id(pnode))
                g_idx = g_idx_by_node_id.get(
                    id(pnode),
                    p_st.global_phase_idx if p_st is not None else loc_i,
                )
                xp_chem_key = (id(x_st), id(pnode))
                if reusable_chem_by_xp is not None and xp_chem_key in reusable_chem_by_xp:
                    cm, cv, rho, mac, lac, em, br_r = reusable_chem_by_xp[xp_chem_key]
                elif use_converged_meta and phase_meta_by_global is not None and g_idx in phase_meta_by_global:
                    cm, cv, rho, mac, lac, em, br_r = self._chem_from_meta(
                        doc, pnode, phase_meta_by_global[g_idx], id_values, extra_state, lam_a, x_res
                    )
                else:
                    cm, cv, rho, mac, lac, em, br_r = _extract_live_phase_chemistry(
                        doc, pnode, id_values, extra_state, lam_a, self.data_reg, reserved=x_res,
                        site_mult_cache=site_mult_cache,
                    )
                if out_chem_by_xp is not None:
                    out_chem_by_xp[xp_chem_key] = (cm, cv, rho, mac, lac, em, br_r)
                chem_cache.append((cm, cv, rho, mac, lac, em, br_r))
                elem_masses_by_phase_x[id(pnode)] = em
                if cm > 0.0 or cv > 0.0:
                    for kw_c, val_c in (
                        ("cell_mass", cm),
                        ("cell_volume", cv),
                        ("phase_MAC", mac),
                        ("Phase_Density_g_on_cm3", rho),
                        ("Phase_LAC_1_on_cm", lac),
                    ):
                        pd_c = pnode.node_params.get(kw_c)
                        if isinstance(pd_c, ParamDef) and not pd_c.is_equation:
                            id_vals_x[pd_c.id] = float(val_c)

            gew_cb_x = make_scoped_get_element_weight_cb(elem_masses_by_phase_x, self.data_reg)
            cbs_x: dict[str, Any] = {
                "__get_element_weight_ctx__": gew_cb_x,
                "Get_Element_Weight": lambda sym, _cb=gew_cb_x: _cb(sym, None),
            }

            for loc_i, pnode in enumerate(local_p_nodes):
                p_st = p_st_by_node.get(id(pnode))
                g_idx = g_idx_by_node_id.get(
                    id(pnode),
                    p_st.global_phase_idx if p_st is not None else loc_i,
                )
                pname = getattr(pnode, "phase_name", None) or ""
                is_dummy = isinstance(pnode, StrNode) and bool(pnode.is_dummy)
                is_amorph = bool(pnode.attrs.get("amorphous_phase"))
                cm, cv, rho, mac, lac, em, br_r = chem_cache[loc_i]

                if use_converged_meta and phase_meta_by_global is not None and g_idx in phase_meta_by_global:
                    sc = float(phase_meta_by_global[g_idx][0])
                else:
                    sc = 0.0
                    if cm > 0.0 and cv > 0.0:
                        sc_p = pnode.node_params.get("scale")
                        if isinstance(sc_p, ParamDef):
                            if sc_p.expr is None:
                                sc = float(id_vals_x.get(sc_p.id, sc_p.initial_value))
                            else:
                                # Defer QPA-coupled scale expressions until Pass 2 (after all non-coupled smvs)
                                sc_expr_uses_smv = _expr_references_live_qpa(
                                    sc_p.expr, doc, pnode, set()
                                )
                                if sc_expr_uses_smv:
                                    deferred_scale_indices.append(loc_i)
                                else:
                                    sc_res = dict(x_res)
                                    sc_res["cell_mass"] = cm
                                    sc_res["cell_volume"] = cv
                                    sc = _eval_pdef_with_id_map(
                                        sc_p,
                                        doc,
                                        id_vals_x,
                                        extra_state,
                                        pnode,
                                        reserved=sc_res,
                                        callbacks=cbs_x,
                                        default=1.0,
                                    )
                        else:
                            sc = 1.0
                    sc = max(0.0, sc)

                raw_entries.append(
                    {
                        "g_idx": g_idx,
                        "loc_idx": loc_i,
                        "p_st": p_st,
                        "pnode": pnode,
                        "pname": pname,
                        "is_dummy": is_dummy,
                        "is_amorph": is_amorph,
                        "cm": cm,
                        "cv": cv,
                        "rho": rho,
                        "mac": mac,
                        "lac": lac,
                        "em": em,
                        "br_r": br_r,
                        "scale": sc,
                        "smv": sc * cm * cv,
                    }
                )

            if deferred_scale_indices:
                for loc_i in deferred_scale_indices:
                    e_d = raw_entries[loc_i]
                    pnode = e_d["pnode"]
                    sc_p = pnode.node_params.get("scale")
                    if isinstance(sc_p, ParamDef):
                        live_attrs, _ = evaluate_live_xdd_qpa(
                            doc,
                            x_node,
                            local_p_nodes,
                            id_vals_x,
                            extra_state,
                            self.data_reg,
                            lam_a,
                            target_phase_node=pnode,
                            exclude_scale_phase_node=pnode,
                            reserved=x_res,
                            callbacks=cbs_x,
                            include_brindley=False,
                        )
                        sc_res = dict(x_res)
                        sc_res.update(live_attrs)
                        sc_v = max(
                            0.0,
                            _eval_pdef_with_id_map(
                                sc_p,
                                doc,
                                id_vals_x,
                                extra_state,
                                pnode,
                                reserved=sc_res,
                                callbacks=cbs_x,
                                default=1.0,
                            ),
                        )
                        e_d["scale"] = sc_v
                        e_d["smv"] = sc_v * e_d["cm"] * e_d["cv"]

            part_list = [
                e for e in raw_entries
                if e["cm"] > 0.0 and e["cv"] > 0.0 and e["g_idx"] not in removed_set
            ]
            if part_list:
                wps_p, taus_p, mix_mac, mix_rho, mix_lac = solve_brindley_weights(
                    [e["scale"] for e in part_list],
                    [e["cm"] for e in part_list],
                    [e["cv"] for e in part_list],
                    [e["mac"] for e in part_list],
                    [e["lac"] for e in part_list],
                    [e["rho"] for e in part_list],
                    [e["br_r"] for e in part_list],
                )
            else:
                wps_p, taus_p, mix_mac, mix_rho, mix_lac = [], [], 0.0, 0.0, 0.0

            part_by_g = {e["g_idx"]: k for k, e in enumerate(part_list)}
            sum_smvs = sum(e["smv"] for e in part_list)

            # Seed id_values copy with newly computed phase weight_percent / mass / volume
            id_values_q = dict(id_values)
            for k, e in enumerate(part_list):
                pn_k = e["pnode"]
                for kw_k, val_k in (
                    ("cell_mass", e["cm"]),
                    ("cell_volume", e["cv"]),
                    ("weight_percent", wps_p[k]),
                ):
                    pd_k = pn_k.node_params.get(kw_k)
                    if isinstance(pd_k, ParamDef) and not pd_k.is_equation:
                        id_values_q[pd_k.id] = float(val_k)

            # Check spike
            spiked_part_k: int | None = None
            spiked_known_wt: float | None = None
            spiked_meas_wt: float | None = None
            spike_q: float | None = None
            wp_amorph: float | None = None

            for k, e in enumerate(part_list):
                pnode = e["pnode"]
                sp_raw = pnode.node_params.get("spiked_phase_measured_weight_percent")
                if sp_raw is None:
                    sp_raw = pnode.attrs.get("spiked_phase_measured_weight_percent")
                if sp_raw is not None:
                    spiked_part_k = k
                    if isinstance(sp_raw, ParamDef):
                        sp_extra = dict(extra_state)
                        sp_extra.update({
                            "cell_mass": float(e["cm"]),
                            "cell_volume": float(e["cv"]),
                            "smv": float(e["smv"]),
                            "sum_smvs": float(sum_smvs),
                            "sum_smvs_minus_this": float(max(0.0, sum_smvs - e["smv"])),
                            "weight_percent": float(wps_p[k]),
                        })
                        spiked_known_wt = _eval_pdef_with_id_map(
                            sp_raw, doc, id_values_q, sp_extra, pnode, reserved=x_res
                        )
                    elif isinstance(sp_raw, (int, float)):
                        spiked_known_wt = float(sp_raw)
                    break

            spiked_was_removed = any(
                e["g_idx"] in removed_set
                and (
                    e["pnode"].node_params.get("spiked_phase_measured_weight_percent") is not None
                    or e["pnode"].attrs.get("spiked_phase_measured_weight_percent") is not None
                )
                for e in raw_entries
            )
            if spiked_part_k is not None and spiked_known_wt is not None:
                if not math.isfinite(spiked_known_wt) or spiked_known_wt <= 0.0 or spiked_known_wt > 100.0:
                    raise QuantError(
                        f"spiked_phase_measured_weight_percent must be in (0, 100], got {spiked_known_wt}"
                    )
                spiked_meas_wt = wps_p[spiked_part_k]
                if spiked_meas_wt > 0.0:
                    spike_q = spiked_known_wt / spiked_meas_wt
                    wp_amorph = 100.0 * (1.0 - spike_q)
                else:
                    spike_q = 0.0
                    wp_amorph = 100.0
            elif not spiked_was_removed and any(
                isinstance(n.node_params.get("weight_percent_amorphous"), ParamDef)
                for n in (x_node, doc.root)
            ):
                wp_amorph = 0.0

            has_corr = spike_q is not None

            # K-Factor computation (scoped to this XDD)
            k_mac_p = doc._lookup_param_in_scope("k_factor_mac_local_", x_node)
            k_k_p = doc._lookup_param_in_scope("k_factor_k_local_", x_node)
            k_sum_p = doc._lookup_param_in_scope("k_factor_sum_wps_", x_node)
            has_k_factor = k_mac_p is not None and k_k_p is not None
            k_mac_val = 0.0
            k_k_val = 0.0
            k_amor_val = 100.0
            if has_k_factor:
                k_mac_val = _eval_pdef_with_id_map(k_mac_p, doc, id_values, extra_state, x_node, reserved=x_res)
                k_k_val = _eval_pdef_with_id_map(k_k_p, doc, id_values, extra_state, x_node, reserved=x_res)
                if not math.isfinite(k_k_val) or k_k_val <= 0.0:
                    raise QuantError(f"K_Factor_MAC_K requires K > 0, got {k_k_val}")

            # Assemble per-phase results for this XDD
            xdd_phase_res: list[PhaseQuantResult] = []
            for e in raw_entries:
                g_idx = e["g_idx"]
                pnode = e["pnode"]
                is_removed = g_idx in removed_set
                k = part_by_g.get(g_idx)
                wp = wps_p[k] if k is not None else 0.0
                tau = taus_p[k] if k is not None else 1.0
                corr_wp = (
                    0.0
                    if (is_removed and spike_q is not None)
                    else ((spike_q * wp) if (k is not None and spike_q is not None) else None)
                )

                pqr = PhaseQuantResult(
                    phase_idx=g_idx,
                    phase_name=e["pname"],
                    xdd_idx=x_st.xdd_idx,
                    is_dummy=e["is_dummy"],
                    is_amorphous=e["is_amorph"],
                    cell_mass=e["cm"],
                    cell_volume=e["cv"],
                    scale=e["scale"],
                    smv=e["smv"],
                    brindley_r_cm=e["br_r"],
                    brindley_factor=tau,
                    density_g_cm3=e["rho"],
                    phase_mac=e["mac"],
                    phase_lac=e["lac"],
                    weight_percent=wp,
                    corrected_weight_percent=corr_wp,
                    element_masses=e["em"],
                    removed=is_removed,
                )
                xdd_phase_res.append(pqr)
                phase_results.append(pqr)

                if k is not None or (is_removed and e["cm"] > 0.0 and e["cv"] > 0.0) or (_is_layer_only_phase(pnode) and e["cv"] > 0.0):
                    for key, val in (
                        ("cell_mass", e["cm"]),
                        ("cell_volume", e["cv"]),
                        ("weight_percent", wp),
                        ("corrected_weight_percent", corr_wp),
                        ("phase_MAC", e["mac"]),
                        ("Phase_Density_g_on_cm3", e["rho"]),
                        ("Phase_LAC_1_on_cm", e["lac"]),
                    ):
                        if val is None:
                            continue
                        pd = pnode.node_params.get(key)
                        if isinstance(pd, ParamDef):
                            pdef_vals[pd.id] = float(val)
                            if pdef_vals_x is not None:
                                pdef_vals_x[pd.id] = float(val)

                    if has_k_factor:
                        kwp_p = doc._lookup_param_in_scope("k_factor_wp_", pnode)
                        if kwp_p is not None and (kwp_p.owner_node is pnode or kwp_p.scope_node is pnode):
                            if is_removed:
                                pdef_vals[kwp_p.id] = 0.0
                                if pdef_vals_x is not None:
                                    pdef_vals_x[kwp_p.id] = 0.0
                                k_wps_by_phase[g_idx] = 0.0
                                if k_wps_x is not None:
                                    k_wps_x[g_idx] = 0.0
                            else:
                                kwp_val = AMU_TO_G_PER_CM3_FACTOR * e["smv"] * k_mac_val / k_k_val
                                pdef_vals[kwp_p.id] = kwp_val
                                if pdef_vals_x is not None:
                                    pdef_vals_x[kwp_p.id] = kwp_val
                                k_wps_by_phase[g_idx] = kwp_val
                                if k_wps_x is not None:
                                    k_wps_x[g_idx] = kwp_val
                                k_amor_val -= kwp_val

            if has_k_factor and k_sum_p is not None:
                pdef_vals[k_sum_p.id] = k_amor_val
                if pdef_vals_x is not None:
                    pdef_vals_x[k_sum_p.id] = k_amor_val
                k_amor_by_xdd[x_st.xdd_idx] = k_amor_val

            # Known elements
            known_elems: dict[str, float] = {}
            ewk = x_node.attrs.get("element_weight_percent_known")
            if isinstance(ewk, list):
                for item in ewk:
                    if isinstance(item, (tuple, list)) and len(item) >= 2:
                        sym = strip_element_symbol(str(item[0]), self.data_reg)
                        val_p = item[1]
                        if isinstance(val_p, ParamDef):
                            known_elems[sym] = _eval_pdef_with_id_map(
                                val_p, doc, id_values, extra_state, x_node, reserved=x_res
                            )
                        elif isinstance(val_p, (int, float)):
                            known_elems[sym] = float(val_p)

            part_pqrs = [xdd_phase_res[e["loc_idx"]] for e in part_list]
            elem_comp = compute_elemental_composition(
                part_pqrs,
                spiked_local_idx=spiked_part_k,
                spiked_known_wt=spiked_known_wt,
                weight_percent_amorphous=wp_amorph,
                known_elements=known_elems,
            )

            # element_weight_percent target variables & ParamDefs
            elem_targs: dict[str, float] = {}
            ewp_list = x_node.attrs.get("element_weight_percent")
            if isinstance(ewp_list, list):
                comp_map = {c.element: c for c in elem_comp}
                for item in ewp_list:
                    if isinstance(item, (tuple, list)) and len(item) >= 3:
                        sym = strip_element_symbol(str(item[0]), self.data_reg)
                        tname = str(item[1])
                        val_p = item[2]
                        entry = comp_map.get(sym)
                        ev = (
                            (entry.corrected_wt if (has_corr and entry.corrected_wt is not None) else entry.rietveld_wt)
                            if entry is not None
                            else 0.0
                        )
                        elem_targs[tname] = ev
                        if isinstance(val_p, ParamDef):
                            pdef_vals[val_p.id] = ev
                            if pdef_vals_x is not None:
                                pdef_vals_x[val_p.id] = ev
            elem_targets_by_xdd[x_st.xdd_idx] = elem_targs

            # XDD mixture ParamDefs
            for mkey, mval in (
                ("weight_percent_amorphous", wp_amorph),
                ("mixture_MAC", mix_mac if part_list else None),
                ("mixture_density_g_on_cm3", mix_rho if part_list else None),
                ("Mixture_LAC_1_on_cm", mix_lac if part_list else None),
            ):
                if mval is None:
                    continue
                for scope_n in (x_node, doc.root):
                    mp = scope_n.node_params.get(mkey)
                    if isinstance(mp, ParamDef):
                        pdef_vals[mp.id] = float(mval)
                        if pdef_vals_x is not None:
                            pdef_vals_x[mp.id] = float(mval)

            xdd_data[x_st.xdd_idx] = {
                "lam_a": lam_a,
                "sum_smvs": sum_smvs,
                "mixture_mac": mix_mac if part_list else None,
                "mixture_density_g_cm3": mix_rho if part_list else None,
                "mixture_lac_1_on_cm": mix_lac if part_list else None,
                "weight_percent_amorphous": wp_amorph,
                "spiked_phase_idx": (
                    part_list[spiked_part_k]["g_idx"] if spiked_part_k is not None else None
                ),
                "spiked_measured_wt": spiked_meas_wt,
                "spiked_known_wt": spiked_known_wt,
                "spike_q": spike_q,
                "elemental_composition": elem_comp,
                "has_corrected": has_corr,
                "has_known_elements": bool(known_elems),
                "part_g_indices": [e["g_idx"] for e in part_list],
            }
            if out_xdd_pack is not None and pdef_vals_x is not None and k_wps_x is not None:
                out_xdd_pack[x_st.xdd_idx] = (
                    xdd_data[x_st.xdd_idx],
                    xdd_phase_res,
                    pdef_vals_x,
                    elem_targs,
                    k_wps_x,
                    k_amor_by_xdd.get(x_st.xdd_idx),
                )

        return xdd_data, phase_results, pdef_vals, elem_targets_by_xdd, k_wps_by_phase, k_amor_by_xdd

    def _chem_from_meta(
        self,
        doc: InpDocument,
        pnode: AstNode,
        meta: tuple[float, float, Any, Any, list[dict[str, Any]]],
        id_values: Mapping[int, float],
        extra_state: Mapping[str, float],
        lam_a: float,
        x_res: Mapping[str, float],
    ) -> tuple[float, float, float, float, float, dict[str, float], float]:
        _sc, _cv_unused, cell, _sg, atoms = meta
        cell_vol = float(cell.volume) if cell is not None else 0.0
        if cell_vol <= 0.0:
            cv_p = pnode.node_params.get("cell_volume")
            if isinstance(cv_p, ParamDef) and not cv_p.is_equation:
                cv_v = _eval_pdef_with_id_map(cv_p, doc, id_values, extra_state, pnode, reserved=x_res)
                if cv_v > 0.0:
                    cell_vol = cv_v
        layer_only = _is_layer_only_phase(pnode)
        atoms_eff = [] if layer_only else atoms
        exp_mass: float | None = None
        cm_p = pnode.node_params.get("cell_mass")
        if isinstance(cm_p, ParamDef) and not cm_p.is_equation and not (layer_only and _is_mvw_readback_cell_mass(pnode)):
            cm_v = _eval_pdef_with_id_map(cm_p, doc, id_values, extra_state, pnode, reserved=x_res)
            if cm_v > 0.0:
                exp_mass = cm_v
        cell_mass, density, phase_mac, phase_lac, elem_masses = compute_phase_chemistry(
            atoms_eff, cell_vol, lam_a, self.data_reg, explicit_cell_mass=exp_mass
        )
        br_r = 0.0
        br_p = pnode.node_params.get("brindley_spherical_r_cm")
        if isinstance(br_p, ParamDef):
            br_r = _eval_pdef_with_id_map(br_p, doc, id_values, extra_state, pnode, reserved=x_res)
        elif isinstance(pnode.attrs.get("brindley_spherical_r_cm"), (int, float)):
            br_r = float(pnode.attrs["brindley_spherical_r_cm"])
        return cell_mass, cell_vol, density, phase_mac, phase_lac, elem_masses, br_r

    @staticmethod
    def _collect_extra_qpa_equations(doc: InpDocument) -> list[ParamDef]:
        """Collect equation ParamDefs whose expressions reference QPA attributes or params."""
        _cached_eq = getattr(doc, "_cached_extra_qpa_equations", None)
        _n_ap = len(doc.params.all_params)
        _ver_ap = getattr(doc.params, "_version", 0)
        if _cached_eq is not None and _cached_eq[0] == _n_ap and _cached_eq[1] == _ver_ap:
            return list(_cached_eq[2])
        qpa_markers_exact = frozenset(
            {
                "smv",
                "sum_smvs",
                "sum_smvs_minus_this",
                "weight_percent",
                "corrected_weight_percent",
                "weight_percent_amorphous",
                "cell_mass",
                "cell_volume",
                "phase_MAC",
                "Phase_Density",
                "Phase_LAC",
                "mixture_MAC",
                "mixture_density",
                "Mixture_LAC",
                "spiked_phase_measured_weight_percent",
                "Get_Element_Weight",
            }
        )
        out: list[ParamDef] = []
        memo: dict[tuple[str, Any, int], bool] = {}
        marker_memo: dict[int, bool] = {}
        live_hit_memo: dict[int, bool] = {}

        def _has_qpa_marker_ast(nd: Any, *, include_live_get: bool = False) -> bool:
            if nd is None:
                return False
            nid = id(nd)
            _mm = live_hit_memo if include_live_get else marker_memo
            cached_m = _mm.get(nid)
            if cached_m is not None:
                return cached_m
            hit = False
            if isinstance(nd, VarNode):
                nm = nd.name
                hit = nm in qpa_markers_exact or nm.startswith("k_factor_")
            elif isinstance(nd, CallNode):
                fn = nd.func
                if (
                    fn in qpa_markers_exact
                    or fn.startswith("k_factor_")
                    or (
                        include_live_get
                        and fn == "Get"
                        and bool(nd.args)
                        and isinstance(nd.args[0], VarNode)
                        and nd.args[0].name in _LIVE_QPA_GET_KEYS
                    )
                    or any(_has_qpa_marker_ast(a, include_live_get=include_live_get) for a in nd.args)
                ):
                    hit = True
            elif isinstance(nd, UnaryOpNode):
                hit = _has_qpa_marker_ast(nd.operand, include_live_get=include_live_get)
            elif isinstance(nd, BinaryOpNode):
                hit = (
                    _has_qpa_marker_ast(nd.left, include_live_get=include_live_get)
                    or _has_qpa_marker_ast(nd.right, include_live_get=include_live_get)
                )
            elif isinstance(nd, (ConstantNode, ScopedExprNode)):
                hit = _has_qpa_marker_ast(nd.inner, include_live_get=include_live_get)
            elif isinstance(nd, (ReturnStmt, AssignNode)):
                hit = _has_qpa_marker_ast(nd.value, include_live_get=include_live_get)
            else:
                for attr in ("cond", "true_expr", "false_expr", "expr", "inner", "value", "body"):
                    ch = getattr(nd, attr, None)
                    if ch is not None and _has_qpa_marker_ast(ch, include_live_get=include_live_get):
                        hit = True
                        break
                if not hit:
                    for seq_attr in ("args", "stmts", "else_stmts"):
                        seq = getattr(nd, seq_attr, None)
                        if seq and any(_has_qpa_marker_ast(x, include_live_get=include_live_get) for x in seq):
                            hit = True
                            break
                if not hit:
                    branches = getattr(nd, "branches", None)
                    if branches:
                        for c_b, b_sts in branches:
                            if _has_qpa_marker_ast(c_b, include_live_get=include_live_get) or any(
                                _has_qpa_marker_ast(s_b, include_live_get=include_live_get) for s_b in b_sts
                            ):
                                hit = True
                                break
            _mm[nid] = hit
            return hit

        any_qpa_in_doc = any(
            (p.keyword in _LIVE_QPA_PARAM_KEYWORDS and p.expr is not None)
            or (p.keyword != "out_eqn" and p.expr is not None and _has_qpa_marker_ast(p.expr, include_live_get=True))
            for p in doc.params.all_params
        ) or any(
            _has_qpa_marker_ast(fn.body, include_live_get=True)
            for fn in doc.functions.values()
        )
        if any_qpa_in_doc:
            for p in doc.params.all_params:
                if not p.is_equation or p.expr is None or p.readback_span is None:
                    continue
                if p.keyword in ("out_eqn", "scale", "x", "y", "z", "beq", "occ"):
                    continue
                if p.name in ("k_factor_wp_", "k_factor_sum_wps_"):
                    continue
                sc = p.owner_node or p.scope_node or doc.root
                if _has_qpa_marker_ast(p.expr) or _expr_references_live_qpa(p.expr, doc, sc, set(), memo=memo):
                    out.append(p)
        try:
            setattr(doc, "_cached_extra_qpa_equations", (_n_ap, _ver_ap, tuple(out)))
        except Exception:
            pass
        return out

    def _eval_equation_with_qpa(
        self,
        pdef: ParamDef,
        doc: InpDocument,
        id_values: Mapping[int, float],
        extra_state: Mapping[str, float],
        xdd_data: Mapping[int, Mapping[str, Any]],
        phase_by_g: Mapping[int, PhaseQuantResult],
        pdef_vals: Mapping[int, float],
        xdd_idx_for_node: int,
        phase_g_for_node: int | None,
        lam_a: float,
        x_res: Mapping[str, float],
        *,
        eval_cache: dict[int, float],
        elem_masses_by_phase: Mapping[int, Mapping[str, float]] | None = None,
    ) -> float | None:
        if pdef.expr is None:
            return None
        scope = pdef.owner_node or pdef.scope_node or doc.root
        merged_id = dict(id_values)
        merged_id.update(pdef_vals)
        xd = xdd_data.get(xdd_idx_for_node, {})
        res = dict(x_res)
        res["Lam"] = lam_a
        for k in ("sum_smvs", "weight_percent_amorphous"):
            if xd.get(k) is not None:
                res[k] = float(xd[k])
        if xd.get("mixture_mac") is not None:
            res["mixture_MAC"] = float(xd["mixture_mac"])
        if xd.get("mixture_density_g_cm3") is not None:
            res["mixture_density_g_on_cm3"] = float(xd["mixture_density_g_cm3"])
        if xd.get("mixture_lac_1_on_cm") is not None:
            res["Mixture_LAC_1_on_cm"] = float(xd["mixture_lac_1_on_cm"])

        if phase_g_for_node is not None and phase_g_for_node in phase_by_g:
            pqr = phase_by_g[phase_g_for_node]
            res["cell_mass"] = pqr.cell_mass
            res["cell_volume"] = pqr.cell_volume
            res["smv"] = pqr.smv
            res["sum_smvs_minus_this"] = max(0.0, float(xd.get("sum_smvs", 0.0)) - pqr.smv)
            res["weight_percent"] = pqr.weight_percent
            if pqr.corrected_weight_percent is not None:
                res["corrected_weight_percent"] = pqr.corrected_weight_percent
            res["phase_MAC"] = pqr.phase_mac
            res["Phase_Density_g_on_cm3"] = pqr.density_g_cm3
            res["Phase_LAC_1_on_cm"] = pqr.phase_lac

        eq_cbs: dict[str, Any] | None = None
        if elem_masses_by_phase is not None:
            gew_cb = make_scoped_get_element_weight_cb(elem_masses_by_phase, self.data_reg)
            eq_cbs = {
                "__get_element_weight_ctx__": gew_cb,
                "Get_Element_Weight": lambda sym, _cb=gew_cb: _cb(sym, None),
            }

        ctx = build_scoped_eval_context(
            doc,
            merged_id,
            name_overrides=extra_state or None,
            scope_node=scope,
            reserved=res,
            callbacks=eq_cbs,
        )
        orig_get_attr = ctx.get_attr

        def _qpa_get_attr(*args: Any) -> Any:
            if len(args) == 1 and isinstance(args[0], str) and args[0] in res:
                return res[args[0]]
            return orig_get_attr(*args)

        ctx.get_attr = _qpa_get_attr
        try:
            val = float(pdef.expr.eval_float(ctx))
        except ExprEvalError:
            return None
        if math.isfinite(val):
            eval_cache[pdef.id] = val
            return val
        return None

    def compute_quant_summary(
        self,
        doc: InpDocument,
        model: Any,
        solve_res: Any,
        structures: Sequence[Any],
        patterns: Sequence[Any],
        *,
        phase_meta_by_global: Mapping[int, tuple[float, float, Any, Any, list[dict[str, Any]]]] | None = None,
    ) -> tuple[QuantSummary, dict[int, float], dict[int, float | None], dict[int, dict[str, float]]]:
        """Compute full post-fit QPA summary, correlated ESDs, DOC areas, and `remove_phase`."""
        theta0 = np.asarray(solve_res.theta, dtype=np.float64)
        id_vals0, extra_st0 = model._sync_doc_values(theta0)

        # Degree of Crystallinity areas across patterns
        cryst_area_total = 0.0
        amorph_area_total = 0.0
        has_any_area = False
        doc_pdef_vals: dict[int, float] = {}
        for x_st in model.xdd_states:
            pat = patterns[x_st.xdd_idx] if 0 <= x_st.xdd_idx < len(patterns) else None
            if pat is None or x_st.x_work.size < 2:
                continue
            has_any_area = True
            has_explicit_am = any(ps.phase_node.attrs.get("amorphous_phase") for ps in x_st.phases)
            has_cryst_str = any(
                isinstance(ps.phase_node, StrNode) and not ps.phase_node.is_dummy
                for ps in x_st.phases
            )
            for p_loc_idx, p_st in enumerate(x_st.phases):
                yw_p = pat.phase_curves.get(p_st.global_phase_idx)
                if yw_p is None and p_loc_idx < len(x_st.cached_phase_curves_work):
                    yw_p = x_st.cached_phase_curves_work[p_loc_idx]
                if yw_p is None:
                    continue
                p_area = float(np.trapezoid(yw_p[x_st.fit_mask], x_st.x_work[x_st.fit_mask]))
                is_am = bool(p_st.phase_node.attrs.get("amorphous_phase")) or (
                    (not has_explicit_am) and has_cryst_str and isinstance(p_st.phase_node, XoIsNode)
                )
                if is_am:
                    amorph_area_total += p_area
                else:
                    cryst_area_total += p_area
                na_p = p_st.phase_node.node_params.get("numerical_area")
                if isinstance(na_p, ParamDef):
                    doc_pdef_vals[na_p.id] = p_area

        tot_area = cryst_area_total + amorph_area_total
        deg_cryst = (100.0 * cryst_area_total / tot_area) if tot_area > 0.0 else (100.0 if cryst_area_total > 0.0 else 0.0)
        if has_any_area:
            for scope_n in [doc.root, *(xs.xdd_node for xs in model.xdd_states)]:
                for mkey, mval in (
                    ("crystalline_area", cryst_area_total),
                    ("amorphous_area", amorph_area_total),
                    ("degree_of_crystallinity", deg_cryst),
                ):
                    mp = scope_n.node_params.get(mkey)
                    if isinstance(mp, ParamDef):
                        doc_pdef_vals[mp.id] = float(mval)

        # Extra QPA equation ParamDefs (e.g. Mixture_LAC_1_on_cm, Phase_Density_g_on_cm3, q, etc.)
        extra_eq_pdefs = self._collect_extra_qpa_equations(doc)
        node_to_xdd: dict[int, int] = {}
        node_to_phase_g: dict[int, int] = {}
        phase_node_by_g: dict[int, AstNode] = {}
        for gi, pn in enumerate(getattr(model, "all_phase_nodes", ()) or ()):
            phase_node_by_g[gi] = pn
            for n in pn.iter_subtree():
                node_to_phase_g[id(n)] = gi
        for xs in model.xdd_states:
            for n in xs.xdd_node.iter_subtree():
                node_to_xdd[id(n)] = xs.xdd_idx
            for ps in xs.phases:
                phase_node_by_g[ps.global_phase_idx] = ps.phase_node
                for n in ps.phase_node.iter_subtree():
                    node_to_phase_g[id(n)] = ps.global_phase_idx

        def _pack_vector(
            xd_d: Mapping[int, Mapping[str, Any]],
            ph_list: Sequence[PhaseQuantResult],
            pd_v: Mapping[int, float],
            k_wp_m: Mapping[int, float],
            k_am_m: Mapping[int, float],
            base_id_vals: Mapping[int, float],
            base_extra_st: Mapping[str, float],
        ) -> dict[str, float]:
            vec: dict[str, float] = {}
            ph_map = {p.phase_idx: p for p in ph_list}
            elem_masses_by_phase_vec = {
                id(pn): ph_map[gi].element_masses
                for gi, pn in phase_node_by_g.items()
                if gi in ph_map
            }
            for p in ph_list:
                gi = p.phase_idx
                vec[f"ph:{gi}:cv"] = p.cell_volume
                vec[f"ph:{gi}:rho"] = p.density_g_cm3
                vec[f"ph:{gi}:mac"] = p.phase_mac
                vec[f"ph:{gi}:lac"] = p.phase_lac
                vec[f"ph:{gi}:wp"] = p.weight_percent
                if p.corrected_weight_percent is not None:
                    vec[f"ph:{gi}:cwp"] = p.corrected_weight_percent
                if gi in k_wp_m:
                    vec[f"ph:{gi}:kwp"] = k_wp_m[gi]
            for xi, xd in xd_d.items():
                if xd.get("mixture_mac") is not None:
                    vec[f"xdd:{xi}:mmac"] = float(xd["mixture_mac"])
                if xd.get("mixture_density_g_cm3") is not None:
                    vec[f"xdd:{xi}:mrho"] = float(xd["mixture_density_g_cm3"])
                if xd.get("mixture_lac_1_on_cm") is not None:
                    vec[f"xdd:{xi}:mlac"] = float(xd["mixture_lac_1_on_cm"])
                if xd.get("weight_percent_amorphous") is not None:
                    vec[f"xdd:{xi}:amor"] = float(xd["weight_percent_amorphous"])
                if xi in k_am_m:
                    vec[f"xdd:{xi}:kamor"] = float(k_am_m[xi])
                for row in xd.get("elemental_composition", ()):
                    vec[f"ec:{xi}:{row.element}:r"] = row.rietveld_wt
                    if row.corrected_wt is not None:
                        vec[f"ec:{xi}:{row.element}:c"] = row.corrected_wt
                    if row.original_wt is not None:
                        vec[f"ec:{xi}:{row.element}:o"] = row.original_wt
                    if row.other_wt is not None:
                        vec[f"ec:{xi}:{row.element}:x"] = row.other_wt

            # Evaluate extra equations in declaration order so dependent chains (q -> q*wt) resolve
            eq_cache: dict[int, float] = {}
            id_v_eff = dict(base_id_vals)
            for pdef in extra_eq_pdefs:
                sc = pdef.owner_node or pdef.scope_node or doc.root
                xi = node_to_xdd.get(id(sc), 0)
                gi = node_to_phase_g.get(id(sc))
                xs_obj = model.xdd_states[xi] if 0 <= xi < len(model.xdd_states) else (model.xdd_states[0] if model.xdd_states else None)
                lam_cur = float(xd_d.get(xi, {}).get("lam_a", 1.540596))
                x_r_cur = (
                    {"X1": float(xs_obj.bkg_x_min), "X2": float(xs_obj.bkg_x_max), "Lam": lam_cur, "Peak_Calculation_Step": 0.01}
                    if xs_obj is not None
                    else {"Lam": lam_cur, "Peak_Calculation_Step": 0.01}
                )
                merged_pd = dict(pd_v)
                merged_pd.update(eq_cache)
                val_eq = self._eval_equation_with_qpa(
                    pdef,
                    doc,
                    id_v_eff,
                    base_extra_st,
                    xd_d,
                    ph_map,
                    merged_pd,
                    xi,
                    gi,
                    lam_cur,
                    x_r_cur,
                    eval_cache=eq_cache,
                    elem_masses_by_phase=elem_masses_by_phase_vec,
                )
                if val_eq is not None:
                    vec[f"pdef:{pdef.id}"] = val_eq
            return vec

        cov = getattr(solve_res, "cov_matrix", None)
        has_cov = cov is not None and getattr(cov, "size", 0) > 0 and len(model.active_specs) == cov.shape[0]
        non_qpa_kws = frozenset(
            {
                "bkg", "x", "y", "z", "beq", "u11", "u22", "u33", "u12", "u13", "u23",
                "ZE", "Zero_Error", "SD", "Specimen_Displacement", "th2_offset",
                "I", "xo", "d", "sh_Cij_prm",
            }
        )
        profile_kws = frozenset(
            {
                "pv_lor", "pv_fwhm", "h1", "h2", "m1", "m2",
                "gauss_fwhm", "lor_fwhm", "spv_h1", "spv_h2", "spv_l1", "spv_l2",
            }
        )

        # Transitive dependency closure across ParamDef.expr & QPA inputs
        qpa_dep_ids: set[int] = set()
        qpa_dep_names: set[str] = set()
        has_dynamic_qpa_eq = bool(has_any_area and any(
            scope_n.node_params.get(mk) is not None
            for scope_n in [doc.root, *(xs.xdd_node for xs in model.xdd_states)]
            for mk in ("crystalline_area", "amorphous_area", "degree_of_crystallinity")
        )) or any(
            ps.phase_node.node_params.get("numerical_area") is not None
            for xs in model.xdd_states
            for ps in xs.phases
        )
        if has_cov:
            def _extract_expr_refs(expr_n: ExprNode) -> set[str]:
                nonlocal has_dynamic_qpa_eq
                refs_out = set(expr_n.referenced_params(doc.functions))

                def _walk_extra(node: ExprNode) -> None:
                    nonlocal has_dynamic_qpa_eq
                    if isinstance(node, CallNode):
                        if node.func in ("Get", "Error", "Get_Prm_Error", "Get_Element_Weight"):
                            has_dynamic_qpa_eq = True
                        if node.func in ("Get", "Error", "Get_Prm_Error") and node.args:
                            a0 = node.args[0]
                            if isinstance(a0, VarNode):
                                refs_out.add(a0.name)
                        for a in node.args:
                            _walk_extra(a)
                        if node.func in doc.functions and node.func not in _visited_fns:
                            _visited_fns.add(node.func)
                            _walk_extra(doc.functions[node.func].body)
                    elif isinstance(node, UnaryOpNode):
                        _walk_extra(node.operand)
                    elif isinstance(node, BinaryOpNode):
                        _walk_extra(node.left)
                        _walk_extra(node.right)
                    elif isinstance(node, (ConstantNode, ScopedExprNode)):
                        _walk_extra(node.inner)
                    elif isinstance(node, (ReturnStmt, AssignNode)):
                        _walk_extra(node.value)
                    elif isinstance(node, DefStmt):
                        for _n, e in node.declarations:
                            if e is not None:
                                _walk_extra(e)
                    elif isinstance(node, IfBlockStmt):
                        for c, stmts in node.branches:
                            _walk_extra(c)
                            for s in stmts:
                                _walk_extra(s)
                        for s in node.else_stmts:
                            _walk_extra(s)
                    elif isinstance(node, BlockExprNode):
                        for s in node.stmts:
                            _walk_extra(s)
                    elif isinstance(node, LocalFnStmt):
                        _walk_extra(node.fn_def.body)

                _visited_fns: set[str] = set()
                _walk_extra(expr_n)
                return refs_out

            dep_queue: list[tuple[ParamDef, AstNode | None]] = []
            dep_visited: set[int] = set()

            def _seed_pdef(pd: Any, scope_hint: AstNode | None = None) -> None:
                if isinstance(pd, ParamDef) and pd.id not in dep_visited:
                    dep_visited.add(pd.id)
                    dep_queue.append((pd, pd.owner_node or pd.scope_node or scope_hint or doc.root))

            for pdef in extra_eq_pdefs:
                _seed_pdef(pdef)
            for pnode in model.all_phase_nodes:
                for qkw in (
                    "scale", "a", "b", "c", "al", "be", "ga",
                    "cell_mass", "cell_volume", "phase_MAC",
                    "Phase_Density_g_on_cm3", "Phase_LAC_1_on_cm",
                    "brindley_spherical_r_cm", "spiked_phase_measured_weight_percent",
                ):
                    _seed_pdef(pnode.node_params.get(qkw), pnode)
                for ch in pnode.children:
                    if isinstance(ch, SiteNode):
                        _seed_pdef(ch.node_params.get("num_posns"), ch)
                        for _sp_n, occ_p in ch.occupancies:
                            _seed_pdef(occ_p, ch)
            for scope_n in [doc.root, *(xs.xdd_node for xs in model.xdd_states)]:
                for k_kw in (
                    "k_factor_mac_local_", "k_factor_k_local_",
                    "Mixture_LAC_1_on_cm", "Mixture_Density_g_cm3", "Mixture_MAC",
                    "weight_percent_amorphous", "crystalline_area",
                    "amorphous_area", "degree_of_crystallinity",
                ):
                    _seed_pdef(doc._lookup_param_in_scope(k_kw, scope_n), scope_n)
                ewk_entries = scope_n.attrs.get("element_weight_percent_known")
                if isinstance(ewk_entries, list):
                    for item in ewk_entries:
                        if isinstance(item, (tuple, list)) and len(item) >= 2:
                            _seed_pdef(item[1], scope_n)

            while dep_queue:
                cur_pd, cur_sc = dep_queue.pop()
                qpa_dep_ids.add(cur_pd.id)
                if cur_pd.name and not cur_pd.is_anonymous:
                    qpa_dep_names.add(cur_pd.name)
                if cur_pd.expr is not None:
                    for rname in _extract_expr_refs(cur_pd.expr):
                        qpa_dep_names.add(rname)
                        dep_pd = doc._lookup_param_in_scope(rname, cur_sc)
                        if dep_pd is None and cur_pd.owner_node is not None:
                            dep_pd = cur_pd.owner_node.node_params.get(rname)
                        if dep_pd is None:
                            dep_pd = doc.params.globals_by_name.get(rname)
                        if dep_pd is not None and dep_pd.id not in dep_visited:
                            dep_visited.add(dep_pd.id)
                            dep_queue.append((dep_pd, dep_pd.owner_node or dep_pd.scope_node or cur_sc))

        def _run_scalar_and_esds(
            removed_set: AbstractSet[int] | None,
        ) -> tuple[
            dict[int, dict[str, Any]],
            list[PhaseQuantResult],
            dict[int, float],
            dict[int, dict[str, float]],
            dict[int, float],
            dict[int, float],
            dict[str, float],
        ]:
            chem0_by_xp: dict[tuple[int, int], tuple[float, float, float, float, float, dict[str, float], float]] = {}
            xdd_pack0: dict[int, tuple[dict[str, Any], list[PhaseQuantResult], dict[int, float], dict[str, float], dict[int, float], float | None]] = {}
            xd_d, ph_res, pd_vals, et_by_xdd, k_wp_m, k_am_m = self._compute_all_xdds_scalar(
                doc,
                model,
                theta0,
                id_vals0,
                extra_st0,
                use_converged_meta=True,
                phase_meta_by_global=phase_meta_by_global,
                removed_phase_indices=removed_set,
                out_chem_by_xp=chem0_by_xp,
                out_xdd_pack=xdd_pack0,
            )
            for doc_pid, doc_val in doc_pdef_vals.items():
                pd_vals[doc_pid] = doc_val
            base_vec = _pack_vector(xd_d, ph_res, pd_vals, k_wp_m, k_am_m, id_vals0, extra_st0)
            for pdef in extra_eq_pdefs:
                if f"pdef:{pdef.id}" in base_vec:
                    pd_vals[pdef.id] = base_vec[f"pdef:{pdef.id}"]

            esd_out: dict[str, float] = {}
            if has_cov:
                p_dim = len(model.active_specs)
                grads: dict[str, np.ndarray] = {k: np.zeros(p_dim, dtype=np.float64) for k in base_vec}
                site_mult_cache_fd: dict[int, int] = {}

                # Precompute per-phase chemistry param dependencies so invariant phases skip _extract_live_phase_chemistry
                from crystra.physics.simulator import _collect_phase_nodes
                phase_chem_deps: dict[tuple[int, int], tuple[set[int], set[str], bool]] = {}
                xdd_full_deps: dict[int, tuple[set[int], set[str]]] = {}
                g_idx_map_q = {id(pn): gi for gi, pn in enumerate(getattr(model, "all_phase_nodes", ()) or ())}
                for x_st_q in model.xdd_states:
                    xd_pids_q: set[int] = set()
                    xd_names_q: set[str] = set()
                    xd_vis_q: set[int] = set()
                    xd_dq_q: list[tuple[ParamDef, AstNode]] = []

                    def _add_xd_pd_q(pd_x: Any, sc_x: AstNode) -> None:
                        if isinstance(pd_x, ParamDef):
                            xd_pids_q.add(pd_x.id)
                            if pd_x.name and not pd_x.is_anonymous:
                                xd_names_q.add(pd_x.name)
                            if pd_x.id not in xd_vis_q:
                                xd_vis_q.add(pd_x.id)
                                xd_dq_q.append((pd_x, pd_x.owner_node or pd_x.scope_node or sc_x))

                    for k_kw_x in ("k_factor_mac_local_", "k_factor_k_local_"):
                        _add_xd_pd_q(doc._lookup_param_in_scope(k_kw_x, x_st_q.xdd_node), x_st_q.xdd_node)
                    ewk_q = x_st_q.xdd_node.attrs.get("element_weight_percent_known")
                    if isinstance(ewk_q, list):
                        for item_q in ewk_q:
                            if isinstance(item_q, (tuple, list)) and len(item_q) >= 2:
                                _add_xd_pd_q(item_q[1], x_st_q.xdd_node)
                    p_st_map_q = {id(ps.phase_node): ps for ps in x_st_q.phases}
                    l_nodes_q = (
                        list(_collect_phase_nodes(x_st_q.xdd_node))
                        if isinstance(x_st_q.xdd_node, XddNode)
                        else [ps.phase_node for ps in x_st_q.phases]
                    )
                    for l_i_q, pn_q in enumerate(l_nodes_q):
                        ps_q = p_st_map_q.get(id(pn_q))
                        gi_q = g_idx_map_q.get(id(pn_q), ps_q.global_phase_idx if ps_q is not None else l_i_q)
                        # Check if converged sites are all comfortably away from special positions
                        may_change_mult = True
                        if phase_meta_by_global is not None and gi_q in phase_meta_by_global:
                            _sc_m, _cv_m, _cell_m, _sg_m, sites_m = phase_meta_by_global[gi_q]
                            if _sg_m is None or len(_sg_m.ops) <= 1:
                                may_change_mult = False
                            elif sites_m:
                                _nid_cache = globals().setdefault("_QUANT_NON_ID_OPS_CACHE", {})
                                _nid_hit = _nid_cache.get(id(_sg_m))
                                if _nid_hit is not None and _nid_hit[0] is _sg_m:
                                    non_id_ops = _nid_hit[1]
                                else:
                                    _eye3_q = np.eye(3)
                                    non_id_ops = tuple(
                                        op_m
                                        for op_m in _sg_m.ops
                                        if not (np.allclose(op_m.R, _eye3_q, atol=1e-9) and np.allclose(op_m.t % 1.0, 0.0, atol=1e-9))
                                    )
                                    if len(_nid_cache) > 128:
                                        _nid_cache.clear()
                                    _nid_cache[id(_sg_m)] = (_sg_m, non_id_ops)
                                if not non_id_ops:
                                    may_change_mult = False
                                else:
                                    may_change_mult = False
                                    for sd_m in sites_m:
                                        xyz_m = sd_m.get("xyz")
                                        if xyz_m is None and "x" in sd_m and "y" in sd_m and "z" in sd_m:
                                            xyz_m = (sd_m["x"], sd_m["y"], sd_m["z"])
                                        if xyz_m is None:
                                            may_change_mult = True
                                            break
                                        u_vec = np.asarray(xyz_m, dtype=np.float64)
                                        for op_m in non_id_ops:
                                            diff_m = ((op_m.R @ u_vec + op_m.t - u_vec + 0.5) % 1.0) - 0.5
                                            if float(np.max(np.abs(diff_m))) <= 5e-4:
                                                may_change_mult = True
                                                break
                                        if may_change_mult:
                                            break
                        dep_pids_q: set[int] = set()
                        dep_names_q: set[str] = set()
                        dq_q: list[tuple[ParamDef, AstNode]] = []
                        v_q: set[int] = set()

                        def _add_pd_q(pd_x: Any, sc_x: AstNode) -> None:
                            if isinstance(pd_x, ParamDef):
                                dep_pids_q.add(pd_x.id)
                                if pd_x.name and not pd_x.is_anonymous:
                                    dep_names_q.add(pd_x.name)
                                if pd_x.id not in v_q:
                                    v_q.add(pd_x.id)
                                    dq_q.append((pd_x, pd_x.owner_node or pd_x.scope_node or sc_x))

                        for kw_q in ("a", "b", "c", "al", "be", "ga", "cell_volume", "cell_mass", "brindley_spherical_r_cm"):
                            _add_pd_q(pn_q.node_params.get(kw_q), pn_q)
                        for ch_q in pn_q.children:
                            if isinstance(ch_q, SiteNode):
                                _add_pd_q(ch_q.node_params.get("num_posns"), ch_q)
                                for _sp_q, occ_q in ch_q.occupancies:
                                    _add_pd_q(occ_q, ch_q)
                                if may_change_mult:
                                    for xk_q in ("x", "y", "z"):
                                        _add_pd_q(ch_q.node_params.get(xk_q), ch_q)
                        if may_change_mult and ps_q is not None and ps_q.rigid_coord is not None:
                            for _ch_rg_q in pn_q.iter_subtree():
                                if isinstance(_ch_rg_q, RigidNode):
                                    for _sub_q in _ch_rg_q.iter_subtree():
                                        for _rpd_q in doc.params.params_by_owner(_sub_q):
                                            _add_pd_q(_rpd_q, _sub_q)
                        while dq_q:
                            cp_q, cs_q = dq_q.pop()
                            if cp_q.expr is not None:
                                for rn_q in cp_q.expr.referenced_params(doc.functions):
                                    dep_names_q.add(rn_q)
                                    sp_sub_q = doc._lookup_param_in_scope(rn_q, cs_q) or doc.params.globals_by_name.get(rn_q)
                                    if sp_sub_q is not None:
                                        _add_pd_q(sp_sub_q, cs_q)
                        phase_chem_deps[(id(x_st_q), id(pn_q))] = (dep_pids_q, dep_names_q, may_change_mult)
                        xd_pids_q.update(dep_pids_q)
                        xd_names_q.update(dep_names_q)
                        _add_xd_pd_q(pn_q.node_params.get("scale"), pn_q)
                        _add_xd_pd_q(
                            pn_q.node_params.get("spiked_phase_measured_weight_percent")
                            or pn_q.attrs.get("spiked_phase_measured_weight_percent"),
                            pn_q,
                        )
                    while xd_dq_q:
                        cp_q, cs_q = xd_dq_q.pop()
                        if cp_q.expr is not None:
                            for rn_q in cp_q.expr.referenced_params(doc.functions):
                                xd_names_q.add(rn_q)
                                sp_sub_q = doc._lookup_param_in_scope(rn_q, cs_q) or doc.params.globals_by_name.get(rn_q)
                                if sp_sub_q is not None:
                                    _add_xd_pd_q(sp_sub_q, cs_q)
                    xdd_full_deps[x_st_q.xdd_idx] = (xd_pids_q, xd_names_q)

                for j, spec in enumerate(model.active_specs):
                    in_closure = (
                        (spec.param_def is not None and spec.param_def.id in qpa_dep_ids)
                        or (spec.name in qpa_dep_names)
                    )
                    if not in_closure and (
                        (not has_dynamic_qpa_eq)
                        or (
                            spec.keyword in non_qpa_kws
                            or spec.keyword in profile_kws
                            or spec.keyword.startswith("bkg")
                            or spec.keyword in ("beq", "u11", "u22", "u33", "u12", "u13", "u23")
                        )
                    ):
                        continue
                    h = max(1e-7, 1e-6 * max(1.0, abs(float(theta0[j]))))
                    if math.isfinite(spec.max_val) and theta0[j] + h > spec.max_val:
                        h = min(h, max(1e-9, 0.5 * (spec.max_val - theta0[j])))
                    if math.isfinite(spec.min_val) and theta0[j] - h < spec.min_val:
                        h = min(h, max(1e-9, 0.5 * (theta0[j] - spec.min_val)))
                    if h <= 1e-12:
                        continue

                    th_p = theta0.copy()
                    th_m = theta0.copy()
                    th_p[j] += h
                    th_m[j] -= h

                    id_p, ex_p = model._sync_doc_values(th_p)
                    sm_cache_arg = None if spec.keyword in ("x", "y", "z") else site_mult_cache_fd
                    sp_pid_fd = spec.param_def.id if spec.param_def is not None else -1
                    sp_nm_fd = spec.name or ""
                    reuse_map_fd = {
                        xp_k: chem_v
                        for xp_k, chem_v in chem0_by_xp.items()
                        if xp_k in phase_chem_deps
                        and sp_pid_fd not in phase_chem_deps[xp_k][0]
                        and (not sp_nm_fd or sp_nm_fd not in phase_chem_deps[xp_k][1])
                    }
                    reuse_xdd_fd = (
                        {
                            xi_k: xpk_v
                            for xi_k, xpk_v in xdd_pack0.items()
                            if xi_k in xdd_full_deps
                            and sp_pid_fd not in xdd_full_deps[xi_k][0]
                            and (not sp_nm_fd or sp_nm_fd not in xdd_full_deps[xi_k][1])
                        }
                        if xdd_pack0
                        else None
                    )
                    xd_p, ph_p, pd_p, _et_p, kwp_p, kam_p = self._compute_all_xdds_scalar(
                        doc,
                        model,
                        th_p,
                        id_p,
                        ex_p,
                        use_converged_meta=False,
                        removed_phase_indices=removed_set,
                        site_mult_cache=sm_cache_arg,
                        reusable_chem_by_xp=reuse_map_fd or None,
                        reusable_xdd_pack=reuse_xdd_fd or None,
                    )
                    vec_p = _pack_vector(xd_p, ph_p, pd_p, kwp_p, kam_p, id_p, ex_p)

                    id_m, ex_m = model._sync_doc_values(th_m)
                    xd_m, ph_m, pd_m, _et_m, kwp_m, kam_m = self._compute_all_xdds_scalar(
                        doc,
                        model,
                        th_m,
                        id_m,
                        ex_m,
                        use_converged_meta=False,
                        removed_phase_indices=removed_set,
                        site_mult_cache=sm_cache_arg,
                        reusable_chem_by_xp=reuse_map_fd or None,
                        reusable_xdd_pack=reuse_xdd_fd or None,
                    )
                    vec_m = _pack_vector(xd_m, ph_m, pd_m, kwp_m, kam_m, id_m, ex_m)

                    denom_2h = 2.0 * h
                    for k, g in grads.items():
                        if k in vec_p and k in vec_m:
                            g[j] = (vec_p[k] - vec_m[k]) / denom_2h

                # Restore synced doc values to converged theta0
                model._sync_doc_values(theta0)

                for k, g in grads.items():
                    var_k = float(g @ (cov @ g))
                    esd_out[k] = math.sqrt(max(0.0, var_k))

            return xd_d, ph_res, pd_vals, et_by_xdd, k_wp_m, k_am_m, esd_out

        xdd_data, phase_results, pdef_vals, elem_targs_by_xdd, k_wps, k_amors, esd_vec = (
            _run_scalar_and_esds(None)
        )

        # Evaluate `remove_phase` AFTER pre-removal error calculation (Remove_Phase(& wt, & fr) or constant)
        removed_by_xdd: dict[int, set[int]] = {}
        pre_phase_by_g = {p.phase_idx: p for p in phase_results}
        for x_st in model.xdd_states:
            for p_st in x_st.phases:
                pnode = p_st.phase_node
                rp_def = pnode.node_params.get("remove_phase")
                if rp_def is None:
                    rp_def = pnode.attrs.get("remove_phase")
                if rp_def is None:
                    continue
                pqr = pre_phase_by_g.get(p_st.global_phase_idx)
                if pqr is None:
                    continue
                trig = 0.0
                if isinstance(rp_def, ParamDef):
                    if rp_def.expr is not None:
                        rm_res = {
                            "weight_percent": pqr.weight_percent,
                            "cell_mass": pqr.cell_mass,
                            "cell_volume": pqr.cell_volume,
                        }
                        rm_esds = {"weight_percent": float(esd_vec.get(f"ph:{pqr.phase_idx}:wp") or 0.0)}
                        ctx_rm = build_scoped_eval_context(
                            doc,
                            id_vals0,
                            name_overrides=extra_st0 or None,
                            scope_node=pnode,
                            reserved=rm_res,
                            param_esds=rm_esds,
                        )
                        orig_ga = ctx_rm.get_attr
                        ctx_rm.get_attr = lambda *a, _r=rm_res, _og=orig_ga: (
                            _r[a[0]] if len(a) == 1 and isinstance(a[0], str) and a[0] in _r else _og(*a)
                        )
                        orig_err = ctx_rm.resolve_error
                        ctx_rm.resolve_error = lambda nm, _e=rm_esds, _oe=orig_err: (
                            _e[nm] if nm in _e else (_oe(nm) if _oe is not None else 0.0)
                        )
                        try:
                            trig = float(rp_def.expr.eval_float(ctx_rm))
                        except ExprEvalError:
                            trig = 0.0
                    else:
                        trig = float(id_vals0.get(rp_def.id, rp_def.initial_value))
                elif isinstance(rp_def, bool):
                    trig = 1.0 if rp_def else 0.0
                elif isinstance(rp_def, (int, float)):
                    trig = float(rp_def)
                if abs(trig) > 0.5:
                    removed_by_xdd.setdefault(x_st.xdd_idx, set()).add(p_st.global_phase_idx)

        if removed_by_xdd:
            removed_set = {gi for s in removed_by_xdd.values() for gi in s}
            xdd_data, phase_results, pdef_vals, elem_targs_by_xdd, k_wps, k_amors, esd_vec = (
                _run_scalar_and_esds(removed_set)
            )

        # Attach ESDs onto PhaseQuantResult, ElementalCompEntry, XDD dicts, and ParamDef ESDs
        has_esds = bool(esd_vec)
        pdef_esds: dict[int, float | None] = {}
        final_phases: list[PhaseQuantResult] = []
        for p in phase_results:
            gi = p.phase_idx
            wp_esd = (0.0 if has_esds else None) if p.removed else esd_vec.get(f"ph:{gi}:wp")
            cwp_esd = (
                (0.0 if (p.corrected_weight_percent is not None and has_esds) else None)
                if p.removed
                else esd_vec.get(f"ph:{gi}:cwp")
            )
            updated_p = PhaseQuantResult(
                phase_idx=p.phase_idx,
                phase_name=p.phase_name,
                xdd_idx=p.xdd_idx,
                is_dummy=p.is_dummy,
                is_amorphous=p.is_amorphous,
                cell_mass=p.cell_mass,
                cell_volume=p.cell_volume,
                cell_volume_esd=esd_vec.get(f"ph:{gi}:cv"),
                scale=p.scale,
                smv=p.smv,
                brindley_r_cm=p.brindley_r_cm,
                brindley_factor=p.brindley_factor,
                density_g_cm3=p.density_g_cm3,
                density_esd=esd_vec.get(f"ph:{gi}:rho"),
                phase_mac=p.phase_mac,
                phase_mac_esd=esd_vec.get(f"ph:{gi}:mac"),
                phase_lac=p.phase_lac,
                phase_lac_esd=esd_vec.get(f"ph:{gi}:lac"),
                weight_percent=p.weight_percent,
                weight_percent_esd=wp_esd,
                corrected_weight_percent=p.corrected_weight_percent,
                corrected_weight_percent_esd=cwp_esd,
                element_masses=p.element_masses,
                removed=p.removed,
            )
            final_phases.append(updated_p)

        # Update XDD dicts and ElementalCompEntry ESDs
        final_p_by_g = {p.phase_idx: p for p in final_phases}
        for xi, xd in xdd_data.items():
            xd["mixture_mac_esd"] = esd_vec.get(f"xdd:{xi}:mmac")
            xd["mixture_density_esd"] = esd_vec.get(f"xdd:{xi}:mrho")
            xd["mixture_lac_esd"] = esd_vec.get(f"xdd:{xi}:mlac")
            xd["weight_percent_amorphous_esd"] = esd_vec.get(f"xdd:{xi}:amor")
            new_ec: list[ElementalCompEntry] = []
            for row in xd.get("elemental_composition", ()):
                sym = row.element
                new_ec.append(
                    ElementalCompEntry(
                        element=sym,
                        rietveld_wt=row.rietveld_wt,
                        rietveld_esd=esd_vec.get(f"ec:{xi}:{sym}:r"),
                        corrected_wt=row.corrected_wt,
                        corrected_esd=esd_vec.get(f"ec:{xi}:{sym}:c"),
                        original_wt=row.original_wt,
                        original_esd=esd_vec.get(f"ec:{xi}:{sym}:o"),
                        other_wt=row.other_wt,
                        other_esd=esd_vec.get(f"ec:{xi}:{sym}:x"),
                    )
                )
            xd["elemental_composition"] = tuple(new_ec)

        # Map ParamDef ESDs
        for x_st in model.xdd_states:
            xi = x_st.xdd_idx
            x_node = x_st.xdd_node
            for p_st in x_st.phases:
                gi = p_st.global_phase_idx
                pqr = final_p_by_g.get(gi)
                if pqr is None:
                    continue
                pnode = p_st.phase_node
                for kw, val, esd_v in (
                    ("cell_volume", pqr.cell_volume, pqr.cell_volume_esd),
                    ("weight_percent", pqr.weight_percent, pqr.weight_percent_esd),
                    ("corrected_weight_percent", pqr.corrected_weight_percent, pqr.corrected_weight_percent_esd),
                    ("phase_MAC", pqr.phase_mac, pqr.phase_mac_esd),
                    ("Phase_Density_g_on_cm3", pqr.density_g_cm3, pqr.density_esd),
                    ("Phase_LAC_1_on_cm", pqr.phase_lac, pqr.phase_lac_esd),
                ):
                    pd = pnode.node_params.get(kw)
                    if isinstance(pd, ParamDef) and val is not None:
                        pdef_vals[pd.id] = float(val)
                        if esd_v is not None:
                            pdef_esds[pd.id] = float(esd_v)
                kwp_p = doc._lookup_param_in_scope("k_factor_wp_", pnode)
                if kwp_p is not None and (kwp_p.owner_node is pnode or kwp_p.scope_node is pnode) and f"ph:{gi}:kwp" in esd_vec:
                    pdef_esds[kwp_p.id] = esd_vec[f"ph:{gi}:kwp"]

            xd_cur = xdd_data.get(xi, {})
            for mkey, ek in (
                ("weight_percent_amorphous", f"xdd:{xi}:amor"),
                ("mixture_MAC", f"xdd:{xi}:mmac"),
                ("mixture_density_g_on_cm3", f"xdd:{xi}:mrho"),
                ("Mixture_LAC_1_on_cm", f"xdd:{xi}:mlac"),
            ):
                m_esd = esd_vec.get(ek)
                for scope_n in (x_node, doc.root):
                    mp = scope_n.node_params.get(mkey)
                    if isinstance(mp, ParamDef) and m_esd is not None:
                        pdef_esds[mp.id] = float(m_esd)

            k_sum_p = doc._lookup_param_in_scope("k_factor_sum_wps_", x_node)
            if k_sum_p is not None and f"xdd:{xi}:kamor" in esd_vec:
                pdef_esds[k_sum_p.id] = esd_vec[f"xdd:{xi}:kamor"]

            ewp_list = x_node.attrs.get("element_weight_percent")
            if isinstance(ewp_list, list):
                ec_by_sym = {row.element: row for row in xd_cur.get("elemental_composition", ())}
                for item in ewp_list:
                    if isinstance(item, (tuple, list)) and len(item) >= 3:
                        sym = strip_element_symbol(str(item[0]), self.data_reg)
                        val_p = item[2]
                        if isinstance(val_p, ParamDef):
                            ec_key = f"ec:{xi}:{sym}:c" if xd_cur.get("has_corrected") else f"ec:{xi}:{sym}:r"
                            if ec_key in esd_vec:
                                pdef_esds[val_p.id] = esd_vec[ec_key]
                            else:
                                row_ec = ec_by_sym.get(sym)
                                if row_ec is not None:
                                    r_esd = row_ec.corrected_esd if xd_cur.get("has_corrected") else row_ec.rietveld_esd
                                    if r_esd is not None:
                                        pdef_esds[val_p.id] = float(r_esd)

        for pdef in extra_eq_pdefs:
            if f"pdef:{pdef.id}" in esd_vec:
                pdef_esds[pdef.id] = esd_vec[f"pdef:{pdef.id}"]

        first_xdd = xdd_data.get(0, next(iter(xdd_data.values()), {}))
        summary = QuantSummary(
            xdd_results=xdd_data,
            phases=tuple(final_phases),
            weight_percent_amorphous=first_xdd.get("weight_percent_amorphous"),
            weight_percent_amorphous_esd=first_xdd.get("weight_percent_amorphous_esd"),
            mixture_mac=first_xdd.get("mixture_mac"),
            mixture_mac_esd=first_xdd.get("mixture_mac_esd"),
            mixture_density_g_cm3=first_xdd.get("mixture_density_g_cm3"),
            mixture_density_esd=first_xdd.get("mixture_density_esd"),
            mixture_lac_1_on_cm=first_xdd.get("mixture_lac_1_on_cm"),
            mixture_lac_esd=first_xdd.get("mixture_lac_esd"),
            degree_of_crystallinity=deg_cryst if has_any_area else None,
            crystalline_area=cryst_area_total if has_any_area else None,
            amorphous_area=amorph_area_total if has_any_area else None,
            spiked_phase_idx=first_xdd.get("spiked_phase_idx"),
            spiked_measured_wt=first_xdd.get("spiked_measured_wt"),
            spiked_known_wt=first_xdd.get("spiked_known_wt"),
            spike_q=first_xdd.get("spike_q"),
            elemental_composition=first_xdd.get("elemental_composition", ()),
            has_corrected=bool(first_xdd.get("has_corrected")),
            has_known_elements=bool(first_xdd.get("has_known_elements")),
            k_factor_wps=k_wps,
            k_factor_amorphous=k_amors.get(0),
        )
        return summary, pdef_vals, pdef_esds, elem_targs_by_xdd


_POSTFIT_QPA_GET_KEYS: frozenset[str] = frozenset({
    "degree_of_crystallinity",
    "crystalline_area",
    "amorphous_area",
    "weight_percent",
    "corrected_weight_percent",
    "weight_percent_amorphous",
    "phase_MAC",
    "mixture_MAC",
    "Phase_Density_g_on_cm3",
    "Phase_LAC_1_on_cm",
    "mixture_density_g_on_cm3",
    "Mixture_LAC_1_on_cm",
    "smv",
    "sum_smvs",
    "sum_smvs_minus_this",
    "cell_mass",
    "cell_volume",
})


def _expr_uses_postfit_qpa(
    expr: ExprNode | None,
    doc: InpDocument,
    scope_node: AstNode | None,
    updated_ids: set[int],
    seen: set[int] | None = None,
    memo: dict[tuple[str, Any, int], bool] | None = None,
) -> bool:
    if expr is None:
        return False
    shared_memo = memo if memo is not None else {}
    active_pds: dict[int, int] = {pid: 0 for pid in seen} if seen else {}
    base_depth = len(active_pds)

    def _walk(node: ExprNode | None, sc: AstNode | None, depth: int) -> tuple[bool, int]:
        if node is None:
            return False, _INF_DEPTH
        sc_id = id(sc) if sc is not None else 0
        ex_key = ("ex", id(node), sc_id)
        cached = shared_memo.get(ex_key)
        if cached is not None:
            return cached, _INF_DEPTH

        res = False
        min_back = _INF_DEPTH
        if isinstance(node, CallNode):
            if node.func == "Get_Element_Weight":
                shared_memo[ex_key] = True
                return True, _INF_DEPTH
            if node.func == "Get" and node.args:
                a0 = node.args[0]
                if isinstance(a0, VarNode) and a0.name in _POSTFIT_QPA_GET_KEYS:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
            for a in node.args:
                r_a, bd_a = _walk(a, sc, depth + 1)
                if r_a:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
                if bd_a < min_back:
                    min_back = bd_a
        elif isinstance(node, UnaryOpNode):
            res, min_back = _walk(node.operand, sc, depth + 1)
        elif isinstance(node, BinaryOpNode):
            r_l, bd_l = _walk(node.left, sc, depth + 1)
            if r_l:
                res, min_back = True, _INF_DEPTH
            else:
                r_r, bd_r = _walk(node.right, sc, depth + 1)
                if r_r:
                    res, min_back = True, _INF_DEPTH
                else:
                    res, min_back = False, min(bd_l, bd_r)
        elif isinstance(node, ConstantNode):
            res, min_back = _walk(node.inner, sc, depth + 1)
        elif isinstance(node, ScopedExprNode):
            res, min_back = _walk(node.inner, node.scope_node or sc, depth + 1)
        elif isinstance(node, VarNode):
            pdef = doc._lookup_param_in_scope(node.name, sc)
            if pdef is not None:
                if pdef.id in updated_ids:
                    shared_memo[ex_key] = True
                    return True, _INF_DEPTH
                if pdef.expr is not None:
                    if pdef.id in active_pds:
                        return False, active_pds[pdef.id]
                    pd_sc = pdef.owner_node or pdef.scope_node or sc
                    pd_key = ("pd", pdef.id, id(pd_sc) if pd_sc is not None else 0)
                    pd_cached = shared_memo.get(pd_key)
                    if pd_cached is not None:
                        if pd_cached:
                            shared_memo[ex_key] = True
                            return True, _INF_DEPTH
                    else:
                        pd_depth = depth + 1
                        active_pds[pdef.id] = pd_depth
                        try:
                            r_pd, bd_pd = _walk(pdef.expr, pd_sc, pd_depth)
                        finally:
                            active_pds.pop(pdef.id, None)
                        if r_pd:
                            shared_memo[pd_key] = True
                            shared_memo[ex_key] = True
                            return True, _INF_DEPTH
                        if bd_pd >= pd_depth:
                            shared_memo[pd_key] = False
                        else:
                            min_back = bd_pd
            elif node.name in _POSTFIT_QPA_GET_KEYS:
                shared_memo[ex_key] = True
                return True, _INF_DEPTH

        if res:
            shared_memo[ex_key] = True
            return True, _INF_DEPTH
        if min_back >= depth:
            shared_memo[ex_key] = False
            return False, _INF_DEPTH
        return False, min_back

    ans, _ = _walk(expr, scope_node, base_depth + 1)
    return ans


def refresh_qpa_equation_params(
    doc: InpDocument,
    solve_res: SolveResult,
    ref_res: RefinementResult,
    quant_summary: QuantSummary,
    q_pdef_vals: Mapping[int, float],
    data_reg: DataRegistry,
) -> None:
    """Re-evaluate non-refined equations depending on post-fit QPA/DOC values and update params."""
    from crystra.inp.out_writer import _ResultView, _build_md_alias_map, _make_scoped_eval_context, _phase_nodes

    phases = _phase_nodes(doc)
    view = _ResultView.from_raw(ref_res)
    id_vals: dict[int, float] = {}
    for p in doc.params.all_params:
        pr = solve_res.params.get(p.id)
        if pr is not None:
            id_vals[p.id] = float(pr.value)
        elif p.expr is None:
            id_vals[p.id] = float(p.initial_value)
    for pid, val in q_pdef_vals.items():
        id_vals[pid] = float(val)

    extra_state: dict[str, Any] = dict(ref_res.extra_state)
    updated_ids = set(q_pdef_vals.keys())
    id_esds: dict[int, float] = {
        p.id: float(solve_res.params[p.id].esd)
        for p in doc.params.all_params
        if p.id in solve_res.params and solve_res.params[p.id].esd is not None
    }

    elem_masses_by_phase: dict[int, Mapping[str, float]] = {}
    pqr_by_g = {p.phase_idx: p for p in quant_summary.phases}
    for idx_ph, pnode_ph in enumerate(phases):
        pqr_ph = pqr_by_g.get(idx_ph)
        if pqr_ph is not None:
            elem_masses_by_phase[id(pnode_ph)] = pqr_ph.element_masses
    gew_cb = make_scoped_get_element_weight_cb(elem_masses_by_phase, data_reg)
    postfit_cbs = {
        "__get_element_weight_ctx__": gew_cb,
        "Get_Element_Weight": lambda sym, _cb=gew_cb: _cb(sym, None),
    }

    post_marker_memo: dict[int, bool] = {}

    def _has_postfit_marker_ast(nd: Any) -> bool:
        if nd is None:
            return False
        nid = id(nd)
        hit_m = post_marker_memo.get(nid)
        if hit_m is not None:
            return hit_m
        hit = False
        if isinstance(nd, CallNode):
            fn = nd.func
            if (
                fn == "Get_Element_Weight"
                or (
                    fn == "Get"
                    and bool(nd.args)
                    and isinstance(nd.args[0], VarNode)
                    and nd.args[0].name in _POSTFIT_QPA_GET_KEYS
                )
                or any(_has_postfit_marker_ast(a) for a in nd.args)
            ):
                hit = True
        elif isinstance(nd, UnaryOpNode):
            hit = _has_postfit_marker_ast(nd.operand)
        elif isinstance(nd, BinaryOpNode):
            hit = _has_postfit_marker_ast(nd.left) or _has_postfit_marker_ast(nd.right)
        elif isinstance(nd, (ConstantNode, ScopedExprNode)):
            hit = _has_postfit_marker_ast(nd.inner)
        elif isinstance(nd, (ReturnStmt, AssignNode)):
            hit = _has_postfit_marker_ast(nd.value)
        else:
            for attr in ("cond", "true_expr", "false_expr", "expr", "inner", "value", "body"):
                ch = getattr(nd, attr, None)
                if ch is not None and _has_postfit_marker_ast(ch):
                    hit = True
                    break
            if not hit:
                for seq_attr in ("args", "stmts", "else_stmts"):
                    seq = getattr(nd, seq_attr, None)
                    if seq and any(_has_postfit_marker_ast(x) for x in seq):
                        hit = True
                        break
            if not hit:
                branches = getattr(nd, "branches", None)
                if branches:
                    for b_c, b_s in branches:
                        if _has_postfit_marker_ast(b_c) or any(_has_postfit_marker_ast(s) for s in b_s):
                            hit = True
                            break
            if not hit:
                decls = getattr(nd, "declarations", None)
                if decls:
                    for _dn, _di in decls:
                        if _di is not None and _has_postfit_marker_ast(_di):
                            hit = True
                            break
            if not hit:
                fn_def = getattr(nd, "fn_def", None)
                if fn_def is not None and _has_postfit_marker_ast(getattr(fn_def, "body", None)):
                    hit = True
        post_marker_memo[nid] = hit
        return hit

    any_postfit_marker = (
        bool(updated_ids)
        or any(_has_postfit_marker_ast(fn.body) for fn in doc.functions.values())
        or any(_has_postfit_marker_ast(pdef.expr) for pdef in doc.params.all_params if pdef.expr is not None)
    )
    if not any_postfit_marker:
        return

    qpa_memo: dict[tuple[str, Any, int], bool] = {}
    for pdef in doc.params.all_params:
        if pdef.is_refined or pdef.expr is None or pdef.id in q_pdef_vals:
            continue
        if pdef.keyword == "out_eqn" or pdef.name in ("k_factor_sum_wps_", "k_factor_wp_"):
            continue
        scope = pdef.owner_node or pdef.scope_node or doc.root
        if not _expr_uses_postfit_qpa(pdef.expr, doc, scope, updated_ids, memo=qpa_memo):
            continue
        ctx = _make_scoped_eval_context(
            doc,
            scope,
            view,
            extra_state,
            id_vals,
            id_esds,
            phases,
            callbacks=postfit_cbs,
        )
        try:
            raw_v = pdef.expr.eval(ctx)
        except ExprEvalError:
            continue
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(float(raw_v)):
            fval = float(raw_v)
            id_vals[pdef.id] = fval
            updated_ids.add(pdef.id)
            qpa_memo.clear()
            existing = solve_res.params.get(pdef.id)
            new_pr = ParamResult(
                name=pdef.name,
                value=fval,
                esd=None,
                limit_tag=existing.limit_tag if existing is not None else None,
                limit_kind=existing.limit_kind if existing is not None else None,
                limit_val=existing.limit_val if existing is not None else None,
                refined=False,
                param_id=pdef.id,
            )
            solve_res.params[pdef.id] = new_pr
            ref_res.params[pdef.id] = new_pr
            if not pdef.is_anonymous and not pdef.is_local and pdef.name:
                solve_res.params[pdef.name] = new_pr
                ref_res.params[pdef.name] = new_pr


def handle_quant(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler registered under `'quant'` delegating to Rietveld QPA execution."""
    from crystra.solver.rietveld import solve_rietveld

    validate_quant_inp(session_ctx.doc, session_ctx.data_reg)
    _sres, rres = solve_rietveld(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        data_reg=session_ctx.data_reg,
        control_token=session_ctx.control_token,
    )
    rres.mode = "quant"
    return rres


register_mode("quant", handle_quant)

__all__ = [
    "AMU_TO_G_PER_CM3_FACTOR",
    "ANGSTROM_TO_KEV",
    "BRINDLEY_TAU_KNOTS",
    "BRINDLEY_X_KNOTS",
    "ElementalCompEntry",
    "PhaseQuantResult",
    "QuantCalculator",
    "QuantError",
    "QuantResult",
    "QuantSummary",
    "atomic_weight_for_species",
    "brindley_spherical_tau",
    "compute_elemental_composition",
    "compute_phase_chemistry",
    "doc_uses_live_qpa",
    "evaluate_live_xdd_qpa",
    "handle_quant",
    "mac_for_species",
    "refresh_qpa_equation_params",
    "solve_brindley_weights",
    "strip_element_symbol",
    "validate_quant_inp",
]
