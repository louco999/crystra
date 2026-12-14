"""Feature scope gate for Crystra v0.1.0 public release.

Complex / experimental modalities that are actively undergoing final validation
are intentionally deferred to Crystra v0.2.0 so v0.1.0 ships a lean, thoroughly
verified crystallographic core.
"""

from __future__ import annotations

from typing import Any

ROADMAP_URL = "https://louco999.github.io/crystra/manual/roadmap.html"

EXCLUDED_MODES: dict[str, str] = {
    "stacking_faults": "Stacking-Faults / Planar Disorder Modeling",
    "pdf": "Pair Distribution Function (PDF / G(r)) Total Scattering",
    "charge_flipping": "Charge Flipping Ab-Initio Structure Solution",
    "grs_md": "Global Restraint / Molecular Dynamics (GRS-MD)",
    "magnetic": "Magnetic Structure Refinement (Shubnikov / k-vector)",
    "tof": "Time-of-Flight (TOF) Neutron Diffraction",
    "laue": "Polychromatic Laue Diffraction",
    "edxrd": "Energy-Dispersive X-Ray Diffraction (EDXRD)",
    "simulated_annealing": "Simulated Annealing Global Optimization",
    "wppm": "Whole Powder Pattern Modelling (WPPM)",
}

_SA_KEYS: frozenset[str] = frozenset(
    {"continue_after_convergence", "temperature", "randomize_on_errors"}
)
_SF_KEYS: frozenset[str] = frozenset(
    {"generate_stack_sequences", "stacking_sequences", "transitions", "hkl_I_d2Th_dL"}
)
_PDF_KEYS: frozenset[str] = frozenset({"pdf_data", "pdf_generate"})
_GRS_KEYS: frozenset[str] = frozenset(
    {"molecular_dynamics", "md_time_step", "md_time", "md_scale", "grs_interaction_r_max", "siv_s1_s2"}
)
_MAG_KEYS: frozenset[str] = frozenset({"mag_space_group", "mlx", "mly", "mlz", "mg"})
_TOF_EDXRD_KEYS: frozenset[str] = frozenset(
    {"gui_tof_t0", "gui_tof_t1", "d_spacing_to_energy_in_eV_for_f1_f11"}
)

MAX_V01_PHASES = 50


class UnsupportedInV01Error(NotImplementedError):
    """Raised when an input script requests a modality scheduled for v0.2.0+."""


def _raise_gate(feature_key: str, detail: str = "") -> None:
    label = EXCLUDED_MODES.get(feature_key, feature_key)
    extra = f" ({detail})" if detail else ""
    raise UnsupportedInV01Error(
        f"[Crystra v0.1.0] {label}{extra} is not included in the v0.1.0 release "
        f"and is scheduled for v0.2.0. See the roadmap: {ROADMAP_URL}"
    )


def assert_v01_supported(doc: Any, mode: str | None = None) -> None:
    """Validate that `doc` only uses modalities shipped in Crystra v0.1.0."""
    if mode is not None:
        key = str(mode).strip().lower()
        if key in EXCLUDED_MODES:
            _raise_gate(key)

    if doc is None or getattr(doc, "root", None) is None:
        return

    phase_count = 0
    for node in doc.root.iter_subtree():
        ntype = str(getattr(node, "node_type", "") or "").lower()
        attrs = getattr(node, "attrs", {}) or {}
        nparams = getattr(node, "node_params", {}) or {}
        kw = str(getattr(node, "keyword", "") or "")

        if ntype == "charge_flipping":
            _raise_gate("charge_flipping")

        if kw in _PDF_KEYS or any(k in attrs for k in _PDF_KEYS):
            _raise_gate("pdf")

        if kw in _SF_KEYS or any(k in attrs or k in nparams for k in _SF_KEYS):
            _raise_gate("stacking_faults")

        if getattr(node, "mag_space_group", None) or any(
            k in attrs or k in nparams for k in _MAG_KEYS
        ):
            _raise_gate("magnetic")

        if (ntype == "restraint" and getattr(node, "kind", None) == "grs_interaction") or any(
            k in attrs or k in nparams for k in _GRS_KEYS
        ):
            _raise_gate("grs_md")

        data_fmt = str(getattr(node, "data_format", "") or "").lower()
        fp = str(getattr(node, "file_path", "") or "").strip().lower()
        if data_fmt in ("tof_xye", "tof_gsas") or any(
            k in attrs or k in nparams for k in _TOF_EDXRD_KEYS
        ):
            _raise_gate("tof")
        if data_fmt in ("hkl_lam", "laue") or fp.endswith(".hkl-lam"):
            _raise_gate("laue")

        if ntype == "conv" and str(getattr(node, "conv_kind", "") or "").startswith("WPPM"):
            _raise_gate("wppm")

        if kw in _SA_KEYS or any(k in attrs or k in nparams for k in _SA_KEYS):
            _raise_gate("simulated_annealing")

        if ntype in ("str", "hkl_is"):
            phase_count += 1

    src = str(getattr(doc, "source_text", "") or "")
    if "Auto_T(" in src or "auto_t(" in src.lower():
        _raise_gate("simulated_annealing", "Auto_T schedule")
    if "Laue_Lam" in src:
        _raise_gate("laue", "Laue_Lam")
    if "WPPM_" in src:
        _raise_gate("wppm")

    if phase_count > MAX_V01_PHASES:
        raise UnsupportedInV01Error(
            f"[Crystra v0.1.0] Large parametric multi-surface refinements with "
            f"{phase_count} phases (>{MAX_V01_PHASES}) are scheduled for v0.2.0. "
            f"See the roadmap: {ROADMAP_URL}"
        )


__all__ = [
    "EXCLUDED_MODES",
    "MAX_V01_PHASES",
    "ROADMAP_URL",
    "UnsupportedInV01Error",
    "assert_v01_supported",
]
