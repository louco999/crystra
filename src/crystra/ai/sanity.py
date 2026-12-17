"""Physics-grounded deterministic crystallographic sanity & bond-valence engine.

Implements the JCE AI-Coach validation layer:
  1. Ambient inorganic Beq bounds (cations 0.3-1.5 A^2; light anions 0.5-2.5 A^2; FAIL if <= 0.05 or < 0)
  2. Site occupancy bounds (0 < occ <= 1.02) and simultaneous occ + Beq co-refinement guard
  3. Instrument shift (|Zero_Error| <= 0.05 deg, |displacement| <= 0.5 mm) & Chebyshev background order
  4. Symmetry-expanded interatomic bond distances, Shannon ionic radii checks, and Brown-Altermatt BVS
  5. Fit quality (Rwp / GoF) and unindexed positive residual spike detector (2theta & d-spacing in A)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence

import numpy as np

from crystra.inp.ast_nodes import BkgNode, InpDocument, SiteNode, StrNode
from crystra.solver.runner import PatternResult, RefinementResult


# ---------------------------------------------------------------------------
# Bundled Reference Tables: Brown-Altermatt (1985) BVS r0 (B = 0.37 A)
# and Shannon (1976) Effective Ionic Radii (CN=6 default)
# ---------------------------------------------------------------------------

BVS_B = 0.37

# (cation_symbol, valence, anion_symbol) -> r0 (Angstrom)
BVS_R0_TABLE: dict[tuple[str, int, str], float] = {
    ("Li", 1, "O"): 1.466, ("Na", 1, "O"): 1.803, ("K", 1, "O"): 2.132,
    ("Rb", 1, "O"): 2.263, ("Cs", 1, "O"): 2.417, ("Ag", 1, "O"): 1.805,
    ("Cu", 1, "O"): 1.593, ("Cu", 2, "O"): 1.679,
    ("Be", 2, "O"): 1.381, ("Mg", 2, "O"): 1.693, ("Ca", 2, "O"): 1.967,
    ("Sr", 2, "O"): 2.118, ("Ba", 2, "O"): 2.285, ("Zn", 2, "O"): 1.704,
    ("Cd", 2, "O"): 1.904, ("Pb", 2, "O"): 2.112, ("Pb", 4, "O"): 2.042,
    ("Sn", 2, "O"): 1.984, ("Sn", 4, "O"): 1.905,
    ("Mn", 2, "O"): 1.790, ("Mn", 3, "O"): 1.760, ("Mn", 4, "O"): 1.753,
    ("Fe", 2, "O"): 1.734, ("Fe", 3, "O"): 1.759, ("Fe", 4, "O"): 1.780,
    ("Co", 2, "O"): 1.692, ("Co", 3, "O"): 1.700,
    ("Ni", 2, "O"): 1.654, ("Ni", 3, "O"): 1.686,
    ("B", 3, "O"): 1.371, ("Al", 3, "O"): 1.651, ("Ga", 3, "O"): 1.730,
    ("In", 3, "O"): 1.902, ("Sc", 3, "O"): 1.849, ("Y", 3, "O"): 2.014,
    ("La", 3, "O"): 2.172, ("Ce", 3, "O"): 2.151, ("Ce", 4, "O"): 2.028,
    ("Nd", 3, "O"): 2.105, ("Gd", 3, "O"): 2.058, ("Yb", 3, "O"): 1.985,
    ("Bi", 3, "O"): 2.094, ("Cr", 3, "O"): 1.724, ("Cr", 6, "O"): 1.794,
    ("V", 3, "O"): 1.743, ("V", 4, "O"): 1.784, ("V", 5, "O"): 1.803,
    ("Si", 4, "O"): 1.624, ("Ge", 4, "O"): 1.748,
    ("Ti", 4, "O"): 1.815, ("Zr", 4, "O"): 1.928, ("Hf", 4, "O"): 1.923,
    ("Nb", 5, "O"): 1.911, ("Ta", 5, "O"): 1.920,
    ("P", 5, "O"): 1.617, ("S", 6, "O"): 1.624,
    ("Mo", 6, "O"): 1.907, ("W", 6, "O"): 1.921,
    # Common halides & sulfides
    ("Na", 1, "Cl"): 2.150, ("K", 1, "Cl"): 2.519, ("Ca", 2, "F"): 1.842,
    ("Mg", 2, "F"): 1.578, ("Al", 3, "F"): 1.545, ("Fe", 3, "F"): 1.650,
    ("Zn", 2, "S"): 2.090, ("Cu", 2, "S"): 2.054, ("Fe", 2, "S"): 2.160,
    ("Pb", 2, "S"): 2.541, ("Cd", 2, "S"): 2.290,
}

# Default common oxidation states when species string has no explicit charge
DEFAULT_VALENCE: dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "Ag": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Cd": 2, "Pb": 2, "Cu": 2, "Ni": 2, "Co": 2,
    "B": 3, "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3, "Nd": 3, "Gd": 3, "Yb": 3, "Bi": 3, "Cr": 3, "Fe": 3,
    "Si": 4, "Ge": 4, "Ti": 4, "Zr": 4, "Hf": 4, "Ce": 4, "Sn": 4, "Mn": 4,
    "V": 5, "Nb": 5, "Ta": 5, "P": 5,
    "S": 6, "Mo": 6, "W": 6,
    "O": -2, "S_anion": -2, "F": -1, "Cl": -1, "Br": -1, "I": -1, "N": -3,
}

# Shannon (1976) effective ionic radii (A) for typical octahedral/tetrahedral inorganic ions
SHANNON_RADII_A: dict[tuple[str, int], float] = {
    ("O", -2): 1.38, ("F", -1): 1.31, ("Cl", -1): 1.81, ("S", -2): 1.84, ("N", -3): 1.46,
    ("Li", 1): 0.76, ("Na", 1): 1.02, ("K", 1): 1.38,
    ("Mg", 2): 0.72, ("Ca", 2): 1.00, ("Sr", 2): 1.18, ("Ba", 2): 1.35,
    ("Zn", 2): 0.74, ("Cu", 2): 0.73, ("Pb", 2): 1.19,
    ("Al", 3): 0.535, ("Fe", 3): 0.645, ("Fe", 4): 0.585, ("Cr", 3): 0.615,
    ("Y", 3): 0.90, ("La", 3): 1.032, ("Ga", 3): 0.62,
    ("Si", 4): 0.26, ("Ti", 4): 0.605, ("Zr", 4): 0.72, ("Ce", 4): 0.87, ("Mn", 4): 0.53,
    ("V", 5): 0.54, ("Nb", 5): 0.64, ("P", 5): 0.17, ("S", 6): 0.12, ("W", 6): 0.60,
}

LIGHT_ANIONS: frozenset[str] = frozenset({"O", "N", "F", "C", "B", "H", "Cl", "S"})
ANION_SPECIES: frozenset[str] = frozenset({"O", "F", "Cl", "Br", "I", "S", "N"})


def parse_species(atom_label: str) -> tuple[str, int | None]:
    """Parse species strings like 'Al+3', 'O-2', 'Fe3+', 'Ca', 'Cu2+' -> (element, signed_charge)."""
    s = (atom_label or "").strip()
    m = re.match(r"^([A-Za-z]{1,2})\s*([+-])(\d+)$", s)
    if m:
        elem = m.group(1).capitalize()
        sign = 1 if m.group(2) == "+" else -1
        return elem, sign * int(m.group(3))
    m2 = re.match(r"^([A-Za-z]{1,2})\s*(\d+)([+-])$", s)
    if m2:
        elem = m2.group(1).capitalize()
        sign = 1 if m2.group(3) == "+" else -1
        return elem, sign * int(m2.group(2))
    m3 = re.match(r"^([A-Za-z]{1,2})\s*([+-])$", s)
    if m3:
        elem = m3.group(1).capitalize()
        return elem, (1 if m3.group(2) == "+" else -1)
    m4 = re.match(r"^([A-Za-z]{1,2})", s)
    if m4:
        elem = m4.group(1).capitalize()
        return elem, None
    return s, None


@dataclass
class SanityCheckItem:
    """Single deterministic physical-validity finding."""

    category: str          # "Thermal (Beq)" | "Occupancy" | "Instrument / Bkg" | "Bonds & BVS" | "Residual / Peaks"
    status: str            # "PASS" | "WARN" | "FAIL"
    metric: str
    value: str
    expected: str
    message: str
    suggested_action: str = ""


@dataclass
class BondValenceSummary:
    """Computed coordination & BVS summary for one cation site."""

    phase: str
    site: str
    species: str
    expected_valence: int
    bvs: float
    delta_bvs: float
    cn: int
    mean_dist_a: float
    min_dist_a: float
    shannon_expected_a: float | None
    status: str  # "PASS" | "WARN" | "FAIL"


@dataclass
class UnindexedPeak:
    """Positive residual peak spike not accounted for by current calculated profile."""

    x_pos: float          # 2theta (deg) or x unit
    d_spacing_a: float | None
    diff_height: float
    sigma_ratio: float
    rel_pct_of_max: float


@dataclass
class SanityReport:
    """Full physics-grounded sanity report for GUI monitor and AI Coach grounding."""

    overall_status: str = "PASS"  # "PASS" | "WARN" | "FAIL"
    items: list[SanityCheckItem] = field(default_factory=list)
    bvs_summaries: list[BondValenceSummary] = field(default_factory=list)
    unindexed_peaks: list[UnindexedPeak] = field(default_factory=list)
    r_wp: float | None = None
    r_p: float | None = None
    gof: float | None = None
    mode: str = ""

    @property
    def n_fail(self) -> int:
        return sum(1 for it in self.items if it.status == "FAIL")

    @property
    def n_warn(self) -> int:
        return sum(1 for it in self.items if it.status == "WARN")

    @property
    def n_pass(self) -> int:
        return sum(1 for it in self.items if it.status == "PASS")

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "counts": {"pass": self.n_pass, "warn": self.n_warn, "fail": self.n_fail},
            "fit": {
                "mode": self.mode,
                "r_wp": round(self.r_wp, 4) if self.r_wp is not None else None,
                "r_p": round(self.r_p, 4) if self.r_p is not None else None,
                "gof": round(self.gof, 4) if self.gof is not None else None,
            },
            "checks": [
                {
                    "category": it.category,
                    "status": it.status,
                    "metric": it.metric,
                    "value": it.value,
                    "expected": it.expected,
                    "message": it.message,
                    "suggested_action": it.suggested_action,
                }
                for it in self.items
            ],
            "bvs": [
                {
                    "phase": b.phase,
                    "site": b.site,
                    "species": b.species,
                    "expected_valence": b.expected_valence,
                    "bvs": round(b.bvs, 3),
                    "delta_bvs": round(b.delta_bvs, 3),
                    "cn": b.cn,
                    "mean_dist_A": round(b.mean_dist_a, 3),
                    "min_dist_A": round(b.min_dist_a, 3),
                    "shannon_expected_A": round(b.shannon_expected_a, 3) if b.shannon_expected_a else None,
                    "status": b.status,
                }
                for b in self.bvs_summaries
            ],
            "unindexed_peaks": [
                {
                    "x_2theta_deg": round(pk.x_pos, 3),
                    "d_spacing_A": round(pk.d_spacing_a, 4) if pk.d_spacing_a else None,
                    "sigma_ratio": round(pk.sigma_ratio, 1),
                    "rel_pct_of_max": round(pk.rel_pct_of_max, 1),
                }
                for pk in self.unindexed_peaks
            ],
        }

    def to_markdown(self) -> str:
        lines = [f"### Physical Sanity Monitor: **{self.overall_status}** ({self.n_fail} FAIL, {self.n_warn} WARN, {self.n_pass} PASS)"]
        if self.r_wp is not None:
            gof_str = f"{self.gof:.3f}" if self.gof is not None else "n/a"
            lines.append(f"- Fit metrics: `Rwp = {self.r_wp:.4f}%`, `GoF = {gof_str}` (mode: `{self.mode or 'unknown'}`)")
        for it in self.items:
            lines.append(f"- **[{it.status}] {it.category} — {it.metric}**: `{it.value}` (expected {it.expected}). {it.message}")
        if self.bvs_summaries:
            lines.append("- **Bond-Valence & Shannon Summary:**")
            for b in self.bvs_summaries:
                sh = f", Shannon ~{b.shannon_expected_a:.2f} A" if b.shannon_expected_a else ""
                lines.append(
                    f"  - `{b.phase}/{b.site}` ({b.species}): CN={b.cn}, mean d={b.mean_dist_a:.3f} A{sh}, "
                    f"BVS={b.bvs:.2f} v.u. vs +{b.expected_valence} ({b.status})"
                )
        if self.unindexed_peaks:
            pk_str = ", ".join(
                f"{pk.x_pos:.2f} deg" + (f" (d={pk.d_spacing_a:.3f} A)" if pk.d_spacing_a else "")
                for pk in self.unindexed_peaks[:6]
            )
            lines.append(f"- **Unindexed Residual Spikes:** {pk_str}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal Helpers: Symmetry Expansion, BVS, Residual Spike Scanner
# ---------------------------------------------------------------------------


def _expand_structure_atoms(st: Any) -> list[dict[str, Any]]:
    """Expand asymmetric unit atoms across space-group ops within [0, 1)^3."""
    atoms = getattr(st, "atoms", None) or []
    sg = getattr(st, "sg_obj", None)
    if not atoms or sg is None or not getattr(sg, "ops", None):
        return []

    ops = sg.ops
    expanded: list[dict[str, Any]] = []
    for a in atoms:
        frac0 = np.array([float(a.get("x", 0.0)), float(a.get("y", 0.0)), float(a.get("z", 0.0))], dtype=float)
        elem, chg = parse_species(str(a.get("atom", a.get("site", ""))))
        unique_pts: list[np.ndarray] = []
        for op in ops:
            # SymOp has R (3x3) and t (3,)
            rot = np.asarray(op.R, dtype=float)
            trans = np.asarray(op.t, dtype=float)
            pt = np.mod(rot @ frac0 + trans, 1.0)
            pt[np.isclose(pt, 1.0, atol=1e-4)] = 0.0
            dup = False
            for prev in unique_pts:
                diff = np.abs(pt - prev)
                diff = np.minimum(diff, 1.0 - diff)
                if float(np.linalg.norm(diff)) < 1e-3:
                    dup = True
                    break
            if not dup:
                unique_pts.append(pt)
        for pt in unique_pts:
            expanded.append(
                {
                    "site": str(a.get("site", elem)),
                    "atom": str(a.get("atom", elem)),
                    "elem": elem,
                    "charge": chg,
                    "frac": pt,
                    "occ": float(a.get("occ", 1.0)),
                }
            )
    return expanded


def _compute_bonds_and_bvs(
    structures: Sequence[Any],
    *,
    cutoff_a: float = 3.25,
) -> tuple[list[SanityCheckItem], list[BondValenceSummary]]:
    """Compute shortest interatomic contacts, Shannon comparisons, and BVS for inorganic structures."""
    items: list[SanityCheckItem] = []
    bvs_out: list[BondValenceSummary] = []

    shifts = np.array(
        [(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
        dtype=float,
    )

    short_contacts: list[str] = []
    for st in structures:
        if getattr(st, "is_dummy", False):
            continue
        cell = getattr(st, "cell_obj", None)
        atoms = getattr(st, "atoms", None) or []
        if cell is None or not atoms:
            continue
        try:
            raw_ortho = cell.orthogonalization_matrix
            ortho = np.asarray(raw_ortho() if callable(raw_ortho) else raw_ortho, dtype=float)
        except Exception:
            continue

        expanded = _expand_structure_atoms(st)
        if len(expanded) < 2 or len(expanded) > 400:
            continue

        phase_name = str(getattr(st, "phase_name", f"phase_{getattr(st, 'phase_idx', 0)}"))
        exp_frac = np.array([e["frac"] for e in expanded], dtype=float)
        # All periodic images: shape (N*27, 3)
        all_frac = (exp_frac[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
        all_cart = all_frac @ ortho.T
        all_elems = [e["elem"] for e in expanded for _ in range(27)]
        all_occs = [e["occ"] for e in expanded for _ in range(27)]

        for a in atoms:
            site_name = str(a.get("site", "?"))
            atom_str = str(a.get("atom", site_name))
            elem, chg = parse_species(atom_str)
            frac0 = np.array([float(a.get("x", 0.0)), float(a.get("y", 0.0)), float(a.get("z", 0.0))], dtype=float)
            frac0 = np.mod(frac0, 1.0)
            cart0 = frac0 @ ortho.T

            dists = np.linalg.norm(all_cart - cart0[None, :], axis=1)
            mask = (dists > 0.15) & (dists <= cutoff_a)
            idxs = np.where(mask)[0]
            if idxs.size == 0:
                continue

            # Check impossible short contacts (non-H)
            min_d = float(np.min(dists[idxs]))
            if elem != "H" and min_d < 1.10:
                near_idx = int(idxs[int(np.argmin(dists[idxs]))])
                near_el = all_elems[near_idx]
                if near_el != "H":
                    short_contacts.append(f"{phase_name}:{site_name}-{near_el}={min_d:.2f} A")

            # Compute BVS for cations coordinated by anions
            if elem in ANION_SPECIES and chg is not None and chg < 0:
                continue
            val = chg if (chg is not None and chg > 0) else DEFAULT_VALENCE.get(elem)
            if val is None or val <= 0:
                continue

            bvs_val = 0.0
            anion_dists: list[float] = []
            primary_anion: str | None = None
            for idx_n in idxs:
                n_el = all_elems[int(idx_n)]
                d = float(dists[int(idx_n)])
                r0 = BVS_R0_TABLE.get((elem, val, n_el))
                if r0 is not None and d <= max(cutoff_a, r0 + 1.4):
                    occ_n = max(0.0, min(1.0, float(all_occs[int(idx_n)])))
                    contrib = occ_n * math.exp((r0 - d) / BVS_B)
                    if contrib >= 0.05:  # first coordination sphere threshold
                        bvs_val += contrib
                        anion_dists.append(d)
                        if primary_anion is None:
                            primary_anion = n_el

            if anion_dists:
                mean_d = float(np.mean(anion_dists))
                min_an_d = float(np.min(anion_dists))
                delta = bvs_val - float(val)
                sh_exp: float | None = None
                if primary_anion is not None:
                    rc = SHANNON_RADII_A.get((elem, val))
                    ra = SHANNON_RADII_A.get((primary_anion, DEFAULT_VALENCE.get(primary_anion, -2)))
                    if rc is not None and ra is not None:
                        sh_exp = rc + ra

                if abs(delta) <= 0.25:
                    st_bvs = "PASS"
                elif abs(delta) <= 0.50:
                    st_bvs = "WARN"
                else:
                    st_bvs = "FAIL"

                bvs_out.append(
                    BondValenceSummary(
                        phase=phase_name,
                        site=site_name,
                        species=f"{elem}{val}+",
                        expected_valence=val,
                        bvs=bvs_val,
                        delta_bvs=delta,
                        cn=len(anion_dists),
                        mean_dist_a=mean_d,
                        min_dist_a=min_an_d,
                        shannon_expected_a=sh_exp,
                        status=st_bvs,
                    )
                )

    if short_contacts:
        items.append(
            SanityCheckItem(
                category="Bonds & BVS",
                status="FAIL",
                metric="Short Interatomic Contacts",
                value=", ".join(short_contacts[:4]),
                expected=">= 1.10 A (non-H)",
                message="Unphysically short interatomic contact(s) detected; check atomic coordinates or space group.",
                suggested_action="Inspect movable fractional coordinates and consider adding distance/anti-bump restraints.",
            )
        )
    elif bvs_out:
        bad_bvs = [b for b in bvs_out if b.status == "FAIL"]
        warn_bvs = [b for b in bvs_out if b.status == "WARN"]
        if bad_bvs:
            b0 = bad_bvs[0]
            items.append(
                SanityCheckItem(
                    category="Bonds & BVS",
                    status="FAIL",
                    metric=f"BVS ({b0.phase}/{b0.site})",
                    value=f"{b0.bvs:.2f} v.u. (d_mean={b0.mean_dist_a:.3f} A)",
                    expected=f"{b0.expected_valence:.2f} +/- 0.25 v.u.",
                    message=f"Bond-valence sum deviates by {b0.delta_bvs:+.2f} v.u. for {b0.species}; atomic positions or oxidation state may be inconsistent.",
                    suggested_action="Verify movable anion/cation coordinates against Shannon radii and check for site disorder.",
                )
            )
        elif warn_bvs:
            b0 = warn_bvs[0]
            items.append(
                SanityCheckItem(
                    category="Bonds & BVS",
                    status="WARN",
                    metric=f"BVS ({b0.phase}/{b0.site})",
                    value=f"{b0.bvs:.2f} v.u. (d_mean={b0.mean_dist_a:.3f} A)",
                    expected=f"{b0.expected_valence:.2f} +/- 0.25 v.u.",
                    message=f"Moderate BVS deviation ({b0.delta_bvs:+.2f} v.u.) on {b0.species}.",
                    suggested_action="Verify refined coordinates and expected oxidation state / coordination environment.",
                )
            )
        else:
            b0 = bvs_out[0]
            items.append(
                SanityCheckItem(
                    category="Bonds & BVS",
                    status="PASS",
                    metric=f"BVS ({len(bvs_out)} cation site(s))",
                    value=f"{b0.site}={b0.bvs:.2f} v.u. (d={b0.mean_dist_a:.3f} A)",
                    expected="|dBVS| <= 0.25 v.u.",
                    message="Interatomic distances and bond-valence sums are chemically consistent.",
                )
            )

    return items, bvs_out


def _detect_unindexed_peaks(
    patterns: Sequence[PatternResult],
    wavelength_a: float | None = None,
) -> list[UnindexedPeak]:
    """Scan positive difference trace (y_obs - y_calc) for sharp unmodeled impurity spikes."""
    found: list[UnindexedPeak] = []
    for pat in patterns:
        x = np.asarray(pat.x, dtype=float)
        y_obs = np.asarray(pat.y_obs, dtype=float)
        y_calc = np.asarray(pat.y_calc, dtype=float)
        if x.size < 30 or y_obs.size != x.size or y_calc.size != x.size:
            continue
        diff = y_obs - y_calc
        if pat.sigma is not None and len(pat.sigma) == x.size:
            sig = np.maximum(np.asarray(pat.sigma, dtype=float), 1.0)
        else:
            sig = np.sqrt(np.maximum(y_obs, 1.0))

        ymax = float(np.max(y_obs)) - float(np.min(y_obs))
        if ymax <= 0.0:
            continue

        # Local maxima in positive residual exceeding both 6 sigma and 4% of max signal
        thresh_rel = 0.04 * ymax
        candidates: list[tuple[float, int]] = []
        for i in range(2, x.size - 2):
            val = float(diff[i])
            if val <= thresh_rel:
                continue
            s_ratio = val / float(sig[i])
            if s_ratio < 6.0:
                continue
            if val >= diff[i - 1] and val >= diff[i + 1] and val >= diff[i - 2] and val >= diff[i + 2]:
                candidates.append((val, i))

        candidates.sort(key=lambda t: t[0], reverse=True)
        selected_x: list[float] = []
        for val, idx in candidates:
            xpos = float(x[idx])
            if any(abs(xpos - prev) < 0.25 for prev in selected_x):
                continue
            selected_x.append(xpos)
            d_val: float | None = None
            if wavelength_a is not None and 0.5 < xpos < 175.0:
                sin_th = math.sin(math.radians(xpos / 2.0))
                if sin_th > 1e-6:
                    d_val = wavelength_a / (2.0 * sin_th)
            found.append(
                UnindexedPeak(
                    x_pos=xpos,
                    d_spacing_a=d_val,
                    diff_height=val,
                    sigma_ratio=val / float(sig[idx]),
                    rel_pct_of_max=100.0 * val / ymax,
                )
            )
            if len(found) >= 6:
                break
        if found:
            break
    return found


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def evaluate_physical_sanity(
    doc: InpDocument | None,
    result: RefinementResult | None = None,
) -> SanityReport:
    """Evaluate all deterministic physical sanity rules on the current AST and/or RefinementResult."""
    report = SanityReport()
    if doc is None and result is None:
        return report

    if result is not None:
        report.r_wp = float(result.r_wp) if math.isfinite(result.r_wp) else None
        report.r_p = float(result.r_p) if math.isfinite(result.r_p) else None
        report.gof = float(result.gof) if math.isfinite(result.gof) else None
        report.mode = str(getattr(result, "mode", "") or "")

    # 1. Inspect AST site flags (for occ-Beq co-refinement & pre-run checks)
    occ_beq_corefined: list[str] = []
    ast_sites: list[tuple[str, str, float | None, float | None, bool, bool]] = []
    zero_vals: list[tuple[str, float]] = []
    disp_vals: list[tuple[str, float]] = []
    max_bkg_order = 0

    if doc is not None:
        for node in doc.root.iter_subtree():
            if isinstance(node, BkgNode):
                max_bkg_order = max(max_bkg_order, len(getattr(node, "coeffs", ()) or ()))
            elif isinstance(node, SiteNode):
                sname = str(getattr(node, "site_name", "site"))
                beq_p = node.node_params.get("beq")
                beq_ref = bool(beq_p is not None and getattr(beq_p, "is_refined", False))
                beq_v = (
                    float(beq_p.initial_value)
                    if (beq_p is not None and getattr(beq_p, "initial_value", None) is not None)
                    else None
                )
                occs = getattr(node, "occupancies", None) or []
                if occs:
                    for sp_raw, occ_p in occs:
                        atom_str = str(sp_raw or sname)
                        occ_ref = bool(occ_p is not None and getattr(occ_p, "is_refined", False))
                        occ_v = (
                            float(occ_p.initial_value)
                            if (occ_p is not None and getattr(occ_p, "initial_value", None) is not None)
                            else None
                        )
                        if occ_ref and beq_ref and sname not in occ_beq_corefined:
                            occ_beq_corefined.append(sname)
                        ast_sites.append((sname, atom_str, occ_v, beq_v, occ_ref, beq_ref))
                else:
                    atom_str = str(node.attrs.get("atom", sname))
                    occ_p = node.node_params.get("occ")
                    occ_ref = bool(occ_p is not None and getattr(occ_p, "is_refined", False))
                    occ_v = (
                        float(occ_p.initial_value)
                        if (occ_p is not None and getattr(occ_p, "initial_value", None) is not None)
                        else None
                    )
                    if occ_ref and beq_ref and sname not in occ_beq_corefined:
                        occ_beq_corefined.append(sname)
                    ast_sites.append((sname, atom_str, occ_v, beq_v, occ_ref, beq_ref))

        bkg_count = 0
        id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        eval_ctx_fn = None
        if any(p.expr is not None and (p.keyword or "").lower() in ("th2_offset", "zero_error", "specimen_displacement", "sd") for p in doc.params.all_params):
            try:
                from crystra.solver.problem import build_scoped_eval_context

                eval_ctx_fn = build_scoped_eval_context
            except Exception:
                eval_ctx_fn = None

        for pdef in doc.params.all_params:
            kw = (pdef.keyword or "").lower()
            nm = (pdef.name or "").lower()
            val: float | None = None
            if pdef.expr is not None and eval_ctx_fn is not None and (
                kw in ("th2_offset", "zero_error", "specimen_displacement", "sd")
                or nm in ("zero", "zero_error", "sd", "specimen_displacement")
            ):
                try:
                    ev_c = eval_ctx_fn(doc, id_values, scope_node=pdef.owner_node or pdef.scope_node or doc.root)
                    val = float(pdef.expr.eval_float(ev_c))
                except Exception:
                    val = float(pdef.initial_value) if getattr(pdef, "initial_value", None) is not None else None
            elif getattr(pdef, "initial_value", None) is not None:
                val = float(pdef.initial_value)
            if (kw in ("th2_offset", "zero_error") or nm in ("zero", "zero_error")) and val is not None:
                disp_nm = kw if (not pdef.name or pdef.name.startswith("__anon")) else pdef.name
                zero_vals.append((disp_nm, val))
            elif (kw in ("specimen_displacement", "sd") or nm in ("sd", "specimen_displacement")) and val is not None:
                disp_nm = kw if (not pdef.name or pdef.name.startswith("__anon")) else pdef.name
                disp_vals.append((disp_nm, val))
            elif kw.startswith("bkg"):
                bkg_count += 1
        max_bkg_order = max(max_bkg_order, bkg_count)

    # Override values with refined result structures when available
    site_records: list[tuple[str, str, str, float, float]] = []  # (phase, site, atom, occ, beq)
    wavelength_a: float | None = None
    if result is not None and getattr(result, "structures", None):
        for st in result.structures:
            if getattr(st, "is_dummy", False):
                continue
            if wavelength_a is None and getattr(st, "wavelength", None):
                wavelength_a = float(st.wavelength)
            pname = str(getattr(st, "phase_name", "phase"))
            for a in getattr(st, "atoms", None) or []:
                site_records.append(
                    (
                        pname,
                        str(a.get("site", "?")),
                        str(a.get("atom", a.get("site", "?"))),
                        float(a.get("occ", 1.0)),
                        float(a.get("beq", 0.5)),
                    )
                )
    else:
        for sname, atom_str, occ_v, beq_v, _, _ in ast_sites:
            site_records.append(("phase", sname, atom_str, occ_v if occ_v is not None else 1.0, beq_v if beq_v is not None else 0.5))

    # --- Check A: Thermal Factors (Beq) ---
    neg_beqs: list[str] = []
    warn_beqs: list[str] = []
    for pname, sname, atom_str, _occ, beq in site_records:
        elem, _ = parse_species(atom_str)
        is_anion = elem in LIGHT_ANIONS
        lo, hi = (0.5, 2.5) if is_anion else (0.3, 1.5)
        if not math.isfinite(beq) or beq <= 0.05:
            neg_beqs.append(f"{sname}={beq:.2f} A^2")
        elif beq > 5.0 or beq < lo * 0.5 or beq > hi * 2.0:
            warn_beqs.append(f"{sname}={beq:.2f} A^2")

    if neg_beqs:
        report.items.append(
            SanityCheckItem(
                category="Thermal (Beq)",
                status="FAIL",
                metric="Negative / Collapsed Beq",
                value=", ".join(neg_beqs[:5]),
                expected="0.3-1.5 A^2 (cations), 0.5-2.5 A^2 (anions)",
                message="Non-physical thermal displacement parameter(s) (Beq <= 0.05 A^2). Often caused by occ-Beq correlation, absorption, or missing phase intensity.",
                suggested_action="Fix Beq to an ambient starting value (e.g. 0.5-0.8 A^2), verify stoichiometry/absorption, and refine Beq only after profile & coordinates stabilize.",
            )
        )
    elif warn_beqs:
        report.items.append(
            SanityCheckItem(
                category="Thermal (Beq)",
                status="WARN",
                metric="Beq Outside Typical Ambient Range",
                value=", ".join(warn_beqs[:5]),
                expected="0.3-1.5 A^2 (cations), 0.5-2.5 A^2 (anions)",
                message="One or more isotropic thermal parameters sit outside typical ambient inorganic bounds.",
                suggested_action="Check specimen absorption correction, surface roughness, or site occupancy on flagged sites.",
            )
        )
    elif site_records:
        vals = [b for *_, b in site_records]
        report.items.append(
            SanityCheckItem(
                category="Thermal (Beq)",
                status="PASS",
                metric=f"All {len(site_records)} site(s)",
                value=f"{min(vals):.2f}-{max(vals):.2f} A^2",
                expected="> 0.05 A^2 (ambient bounds)",
                message="All isotropic thermal displacement parameters are positive and physically reasonable.",
            )
        )

    # --- Check B: Occupancy & occ-Beq Co-Refinement Guard ---
    bad_occ = [f"{s}={o:.3f}" for _p, s, _a, o, _b in site_records if (not math.isfinite(o) or o <= 0.0 or o > 1.02)]
    if bad_occ:
        report.items.append(
            SanityCheckItem(
                category="Occupancy",
                status="FAIL",
                metric="Unphysical Site Occupancy",
                value=", ".join(bad_occ[:5]),
                expected="0 < occ <= 1.0",
                message="Site occupancy exceeds unity or is non-positive.",
                suggested_action="Reset stoichiometric site occupancies to 1.0 (or chemically valid partial values) and avoid co-refining occ with Beq.",
            )
        )
    elif occ_beq_corefined:
        report.items.append(
            SanityCheckItem(
                category="Occupancy",
                status="WARN",
                metric="Simultaneous occ + Beq Refinement",
                value=", ".join(occ_beq_corefined[:5]),
                expected="Refine occ and Beq sequentially",
                message="Both site occupancy (occ) and thermal factor (Beq) are flagged for simultaneous refinement, which creates strong correlation drift.",
                suggested_action="Fix occ to nominal stoichiometry while refining Beq, or justify partial occupancy chemically before releasing occ.",
            )
        )
    elif site_records:
        report.items.append(
            SanityCheckItem(
                category="Occupancy",
                status="PASS",
                metric="Stoichiometry & Correlation",
                value="Valid (no occ-Beq trap)",
                expected="0 < occ <= 1.0",
                message="All site occupancies lie in valid physical bounds without simultaneous occ-Beq coupling.",
            )
        )

    # --- Check C: Instrument Zero Shift, Displacement & Background Order ---
    # Override zero_vals from refined params if present
    if result is not None and isinstance(result.params, dict):
        refined_zero = []
        for pname, pres in result.params.items():
            if isinstance(pname, str) and pname.lower() in ("zero", "zero_error", "th2_offset"):
                refined_zero.append((pname, float(pres.value)))
        if refined_zero:
            zero_vals = refined_zero

    bad_zero = [(k, v) for k, v in zero_vals if abs(v) > 0.05]
    bad_disp = [(k, v) for k, v in disp_vals if abs(v) > 0.5]
    if bad_zero:
        k, v = bad_zero[0]
        report.items.append(
            SanityCheckItem(
                category="Instrument / Bkg",
                status="WARN",
                metric=f"Zero Shift ({k})",
                value=f"{v:+.4f} deg",
                expected="|Z| <= 0.05 deg",
                message="Large instrument zero-point shift may be compensating for unit-cell error or specimen displacement.",
                suggested_action="Check goniometer alignment and refine specimen displacement (cos theta) separately from unit cell (tan theta).",
            )
        )
    elif bad_disp:
        k, v = bad_disp[0]
        report.items.append(
            SanityCheckItem(
                category="Instrument / Bkg",
                status="WARN",
                metric=f"Specimen Displacement ({k})",
                value=f"{v:+.3f} mm",
                expected="|sd| <= 0.50 mm",
                message="Large specimen height displacement detected.",
                suggested_action="Check sample mounting height and verify whether zero_error and specimen_displacement are co-refining.",
            )
        )
    elif max_bkg_order > 9:
        report.items.append(
            SanityCheckItem(
                category="Instrument / Bkg",
                status="WARN",
                metric="High-Order Background",
                value=f"{max_bkg_order} Chebyshev terms",
                expected="<= 9 smooth terms",
                message="High-order Chebyshev polynomial risks absorbing broad amorphous humps or weak Bragg peaks.",
                suggested_action="Reduce background order to 4-6 terms unless modeling an explicit broad amorphous halo.",
            )
        )
    else:
        z_txt = f"{zero_vals[0][1]:+.4f} deg" if zero_vals else "fixed 0"
        report.items.append(
            SanityCheckItem(
                category="Instrument / Bkg",
                status="PASS",
                metric="Zero Shift & Background",
                value=f"Z={z_txt}, bkg={max_bkg_order} terms",
                expected="|Z| <= 0.05 deg, bkg <= 9",
                message="Instrument shift and background parameterization are within standard physical guidelines.",
            )
        )

    # --- Check D: Bonds, Shannon Ionic Radii & Bond-Valence Sums ---
    if result is not None and getattr(result, "structures", None):
        bond_items, bvs_list = _compute_bonds_and_bvs(result.structures)
        report.items.extend(bond_items)
        report.bvs_summaries.extend(bvs_list)

    # --- Check E: Residual Quality & Unindexed Impurity Peaks ---
    if result is not None and getattr(result, "patterns", None):
        unindexed = _detect_unindexed_peaks(result.patterns, wavelength_a=wavelength_a)
        report.unindexed_peaks = unindexed
        if unindexed:
            pk_preview = ", ".join(f"{pk.x_pos:.2f} deg" for pk in unindexed[:4])
            report.items.append(
                SanityCheckItem(
                    category="Residual / Peaks",
                    status="FAIL" if len(unindexed) >= 2 else "WARN",
                    metric=f"{len(unindexed)} Unindexed Residual Spike(s)",
                    value=pk_preview,
                    expected="Flat difference curve (no >6 sigma unindexed peaks)",
                    message="Sharp positive spikes remain in (y_obs - y_calc), suggesting an unmodeled secondary/precursor phase or strong preferred orientation.",
                    suggested_action="Compare peak d-spacings against candidate precursor/impurity CIFs before increasing background or peak-shape parameters.",
                )
            )
        elif report.gof is not None and report.gof > 4.0 and report.mode in ("rietveld", "pawley", "lebail"):
            report.items.append(
                SanityCheckItem(
                    category="Residual / Peaks",
                    status="WARN",
                    metric="Elevated GoF",
                    value=f"GoF = {report.gof:.2f} (Rwp = {report.r_wp:.2f}%)",
                    expected="GoF ~ 1.0-2.5",
                    message="High goodness-of-fit indicates systematic model-data mismatch (profile optics, preferred orientation, or missing phase).",
                    suggested_action="Inspect the difference curve in Scan Window for asymmetric tails, intensity bias, or extra peaks.",
                )
            )
        elif report.gof is not None and report.gof < 0.70 and report.mode in ("rietveld", "pawley", "lebail"):
            report.items.append(
                SanityCheckItem(
                    category="Residual / Peaks",
                    status="WARN",
                    metric="GoF Below Unity",
                    value=f"GoF = {report.gof:.3f}",
                    expected="GoF >= 0.8 (Poisson counting weights)",
                    message="GoF < 0.7 typically indicates overestimated input uncertainties (sigma_i) or noise-free/normalized synthetic input data.",
                    suggested_action="Verify whether input scan counts are raw counts or rescaled/normalized intensities.",
                )
            )
        elif report.r_wp is not None:
            report.items.append(
                SanityCheckItem(
                    category="Residual / Peaks",
                    status="PASS",
                    metric="Profile Residual",
                    value=f"Rwp = {report.r_wp:.2f}%, GoF = {report.gof:.2f}" if report.gof is not None else f"Rwp = {report.r_wp:.2f}%",
                    expected="Flat residual, no unindexed spikes",
                    message="Calculated pattern matches observed reflections without major unindexed residual spikes.",
                )
            )

    if report.n_fail > 0:
        report.overall_status = "FAIL"
    elif report.n_warn > 0:
        report.overall_status = "WARN"
    else:
        report.overall_status = "PASS"
    return report
