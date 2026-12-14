"""Self-contained crystallographic resource registry loaded via importlib.resources."""

from __future__ import annotations

import contextlib
import importlib.resources
import json
import math
import re
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_DATA_PKG = importlib.resources.files("crystra.data")

_ION_REORDER_RE = re.compile(r"^([A-Za-z]+)(\d+)([+-])$")
_UNIT_CHARGE_RE = re.compile(r"^([A-Za-z]+)([+-])$")
_TRAILING_CHARGE_RE = re.compile(r"([+-]\d*)$")

_DEFAULT_RGB: tuple[int, int, int] = (255, 20, 147)
_DEFAULT_RADIUS: float = 1.5

_TRIGONAL_RHOMB_NUMS = {146, 148, 155, 160, 161, 166, 167}
_TRIGONAL_RHOMB_PREFIXES = ("r3", "r-3", "r32", "r3m", "r3c", "r-3m", "r-3c")


@dataclass(frozen=True)
class XrayFormFactor:
    """Waasmaier-Kirfel (11-param) or International Tables (9-param) X-ray f0."""

    symbol: str
    a: tuple[float, ...]
    b: tuple[float, ...]
    c: float
    nine_param: bool

    def evaluate(self, s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate f0(s) where s = sin(theta) / lambda in 1/Angstrom."""
        s_arr = np.asarray(s, dtype=float)
        s2 = s_arr * s_arr
        val = np.full_like(s2, self.c, dtype=float)
        for ai, bi in zip(self.a, self.b):
            val = val + ai * np.exp(-bi * s2)
        if np.ndim(s) == 0:
            return float(val)
        return val


@dataclass(frozen=True)
class AnomDispData:
    """Anomalous dispersion (f', f'') at a given wavelength."""

    symbol: str
    wavelength_a: float
    fp: float
    fpp: float


@dataclass(frozen=True)
class NeutronScatteringData:
    """Coherent neutron scattering length (1e-12 cm = 10 fm)."""

    key: str
    b_coh: float
    b_coh_imag: float = 0.0
    element: str | None = None
    mass_number: int | None = None


@dataclass(frozen=True)
class IsotopeEntry:
    """Single isotope entry from IUPAC/NIST atomic weights table."""

    mass_number: int
    relative_atomic_mass: float | None
    composition_percent: float | None


@dataclass(frozen=True)
class IsotopeData:
    """Element atomic weight and isotopic composition record."""

    z: int
    symbol: str
    standard_atomic_weight: float | None
    is_mass_number_only: bool
    isotopes: tuple[IsotopeEntry, ...]


@dataclass(frozen=True)
class MacData:
    """Mass attenuation coefficient table (mu/rho in cm^2/g) for an element."""

    z: int
    symbol: str
    source: str
    energy_kev: tuple[float, ...]
    mu_rho: tuple[float, ...]
    mu_en_rho: tuple[float, ...]
    edges: tuple[tuple[str, int, float], ...]

    def interpolate_mu(self, energy_kev: float) -> float:
        """Piecewise log-log interpolation split at absorption edge discontinuities."""
        e = float(energy_kev)
        if not math.isfinite(e) or e <= 0.0:
            raise ValueError(f"Energy must be finite and positive, got {energy_kev}")
        energies = self.energy_kev
        mus = self.mu_rho
        n = len(energies)
        if n == 0:
            raise ValueError(f"Empty MAC table for {self.symbol}")
        if n == 1:
            return mus[0]

        # At an exact edge energy where E[i] == E[i+1], return post-edge value mus[i+1].
        for i in range(n - 1):
            if energies[i] == energies[i + 1] == e:
                return mus[i + 1]

        # Exact grid point match (non-edge)
        for i in range(n):
            if energies[i] == e:
                return mus[i]

        # Below minimum: log-log extrapolate on first non-degenerate segment
        if e < energies[0]:
            i = 0
            while i < n - 1 and energies[i] == energies[i + 1]:
                i += 1
            return self._loglog(e, energies[i], mus[i], energies[i + 1], mus[i + 1])

        # Above maximum: log-log extrapolate on last non-degenerate segment
        if e > energies[-1]:
            i = n - 2
            while i > 0 and energies[i] == energies[i + 1]:
                i -= 1
            return self._loglog(e, energies[i], mus[i], energies[i + 1], mus[i + 1])

        # Strictly interior bracket (skipping zero-width edge steps)
        for i in range(n - 1):
            if energies[i] == energies[i + 1]:
                continue
            if energies[i] < e < energies[i + 1]:
                return self._loglog(e, energies[i], mus[i], energies[i + 1], mus[i + 1])

        raise ValueError(f"Failed to bracket energy {energy_kev} keV for {self.symbol}")

    @staticmethod
    def _loglog(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
        t = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
        return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))


@dataclass(frozen=True)
class MagneticFormFactorData:
    """Magnetic <j0> and <j2> analytical coefficients and Lande g-factor."""

    ion_symbol: str
    z: int
    j0_coeffs: tuple[float, ...]  # (A, a, B, b, C, c, D)
    j2_coeffs: tuple[float, ...]  # (A, a, B, b, C, c, D)
    lande_g: float

    def eval_j0(self, s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate <j0>(s) where s = sin(theta) / lambda in 1/Angstrom."""
        a0, e0, a1, e1, a2, e2, d = self.j0_coeffs
        s_arr = np.asarray(s, dtype=float)
        s2 = s_arr * s_arr
        val = a0 * np.exp(-e0 * s2) + a1 * np.exp(-e1 * s2) + a2 * np.exp(-e2 * s2) + d
        if np.ndim(s) == 0:
            return float(val)
        return val

    def eval_j2(self, s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate <j2>(s) where s = sin(theta) / lambda in 1/Angstrom."""
        a0, e0, a1, e1, a2, e2, d = self.j2_coeffs
        s_arr = np.asarray(s, dtype=float)
        s2 = s_arr * s_arr
        val = (a0 * np.exp(-e0 * s2) + a1 * np.exp(-e1 * s2) + a2 * np.exp(-e2 * s2) + d) * s2
        if np.ndim(s) == 0:
            return float(val)
        return val


@dataclass(frozen=True)
class AtomVisualData:
    """CPK RGB color (0..255) and atomic/covalent radii (Angstrom)."""

    symbol: str
    rgb: tuple[int, int, int]
    atomic_radius: float | None
    covalent_radius: float | None


def _strip_outer_double_quotes(value: Any) -> str:
    """Strip surrounding whitespace and matched outer double quotes only (preserving ')."""
    s = str(value).strip()
    while len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s


def _normalize_species_candidates(symbol: str) -> list[str]:
    """Generate ordered normalized candidate keys for species/element lookup."""
    s = symbol.strip().strip('"').strip("'")
    if not s:
        return []
    candidates: list[str] = [s]

    # Fe2+ -> Fe+2, O2- -> O-2
    m_re = _ION_REORDER_RE.match(s)
    if m_re:
        reordered = f"{m_re.group(1)}{m_re.group(3)}{m_re.group(2)}"
        candidates.append(reordered)

    # Fe+ -> Fe+1, O- -> O-1
    m_unit = _UNIT_CHARGE_RE.match(s)
    if m_unit:
        candidates.append(f"{m_unit.group(1)}{m_unit.group(2)}1")

    # SIV / Siv <-> Siva
    s_lower = s.lower()
    if s_lower in ("siv", "siva"):
        candidates.extend(["Siva", "SIV", "Siv", "Si"])
    elif s_lower == "cval":
        candidates.extend(["Cval", "CVAL", "C"])

    # Deduplicate preserving order
    out: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        cl = c.lower()
        if cl not in seen:
            seen.add(cl)
            out.append(c)
    return out


def _strip_charge_and_aliases(symbol: str) -> list[str]:
    """Generate element-level candidates stripping ionic charge and valence aliases."""
    base_cands = _normalize_species_candidates(symbol)
    out: list[str] = list(base_cands)
    seen = {c.lower() for c in out}
    for c in list(base_cands):
        stripped = _TRAILING_CHARGE_RE.sub("", c)
        for cand in (stripped,):
            if cand.lower() == "cval":
                cand = "C"
            elif cand.lower() in ("siv", "siva"):
                cand = "Si"
            if cand and cand.lower() not in seen:
                seen.add(cand.lower())
                out.append(cand)
    return out


class DataRegistry:
    """Lazy-loading registry for all bundled independent crystallographic resources."""

    def __init__(self) -> None:
        self._json_cache: dict[str, dict[str, Any]] = {}
        self._ci_indexes: dict[str, dict[str, str]] = {}
        self._ssf_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sg_settings_by_id: dict[str, dict[str, Any]] | None = None
        self._shub_exact_index: dict[str, str] | None = None
        self._shub_exact_nounderscore_index: dict[str, str] | None = None
        self._lam_index: dict[str, str] | None = None
        self._rgd_index: dict[str, str] | None = None
        self._exit_stack = contextlib.ExitStack()
        self._inc_dir: Path | None = None
        self._finalizer = weakref.finalize(self, self._exit_stack.close)

    def _load_json(self, filename: str) -> dict[str, Any]:
        if filename not in self._json_cache:
            raw = (_DATA_PKG / "tables" / filename).read_text(encoding="utf-8")
            self._json_cache[filename] = json.loads(raw)
        return self._json_cache[filename]

    def _get_ci_map(self, cache_key: str, mapping: dict[str, Any]) -> dict[str, str]:
        if cache_key not in self._ci_indexes:
            self._ci_indexes[cache_key] = {k.lower(): k for k in mapping.keys()}
        return self._ci_indexes[cache_key]

    @staticmethod
    def _lookup_ci(candidates: list[str], ci_map: dict[str, str]) -> str | None:
        for cand in candidates:
            key = ci_map.get(cand.lower())
            if key is not None:
                return key
        return None

    # --- X-ray Form Factors ---

    def get_xray_f0(self, symbol: str, nine_param: bool = False) -> XrayFormFactor:
        """Return Waasmaier-Kirfel (11-param) or International Tables (9-param) f0."""
        data = self._load_json("atmscat.json")
        section_name = "nine_param" if nine_param else "eleven_param"
        section = data[section_name]
        ci_map = self._get_ci_map(f"atmscat:{section_name}", section)
        cands = _normalize_species_candidates(symbol)
        # Also allow fallback to bare element if ionic charge isn't tabulated
        if not cands:
            raise KeyError(f"Empty X-ray form factor symbol: {symbol!r}")
        matched = self._lookup_ci(cands, ci_map)
        if matched is None:
            # Map deuterium aliases (D -> H, D-1 -> H-1, etc.) when absent in requested table (e.g. nine_param=True)
            d_fallbacks: list[str] = []
            for cand in cands:
                if cand.lower() == "d":
                    d_fallbacks.append("H")
                else:
                    m_d = re.match(r"^[dD]([+-]\d*)$", cand)
                    if m_d:
                        d_fallbacks.append(f"H{m_d.group(1)}")
            if d_fallbacks:
                matched = self._lookup_ci(d_fallbacks, ci_map)
        if matched is None:
            # Try stripping charge if e.g. an unusual oxidation state was requested
            stripped = _strip_charge_and_aliases(symbol)
            for cand in list(stripped):
                if cand.lower() == "d" and "h" not in {x.lower() for x in stripped}:
                    stripped.append("H")
            matched = self._lookup_ci(stripped, ci_map)
        if matched is None:
            raise KeyError(f"Unknown X-ray form factor symbol: {symbol!r} (nine_param={nine_param})")
        entry = section[matched]
        return XrayFormFactor(
            symbol=matched,
            a=tuple(float(x) for x in entry["a"]),
            b=tuple(float(x) for x in entry["b"]),
            c=float(entry["c"]),
            nine_param=nine_param,
        )

    # --- Anomalous Dispersion & SSF (.nff) ---

    def _load_ssf(self, ssf_filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if ssf_filename not in self._ssf_cache:
            raw = (_DATA_PKG / "tables" / "ssf" / ssf_filename).read_text(encoding="latin-1")
            cleaned = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
            energies: list[float] = []
            f1_vals: list[float] = []
            f2_vals: list[float] = []
            for line in cleaned.splitlines():
                line = line.strip()
                if not line or line.startswith("E("):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                e = float(parts[0])
                f1 = float(parts[1])
                f2 = float(parts[2])
                if f1 == -9999.0:
                    f1 = float("nan")
                if f2 == -9999.0:
                    f2 = float("nan")
                energies.append(e)
                f1_vals.append(f1)
                f2_vals.append(f2)
            self._ssf_cache[ssf_filename] = (
                np.asarray(energies, dtype=float),
                np.asarray(f1_vals, dtype=float),
                np.asarray(f2_vals, dtype=float),
            )
        return self._ssf_cache[ssf_filename]

    def _resolve_element_z(self, elem_sym: str) -> int:
        if elem_sym.lower() == "qq":
            return 39  # qq.nff corresponds to Y (Z=39)
        mac_data = self._load_json("mac.json")["elements"]
        ci = self._get_ci_map("mac:elements", mac_data)
        k = self._lookup_ci([elem_sym], ci)
        if k is not None:
            return int(mac_data[k]["z"])
        iso_data = self._load_json("isotopes.json")["elements"]
        ci_iso = self._get_ci_map("isotopes:elements", iso_data)
        k2 = self._lookup_ci([elem_sym], ci_iso)
        if k2 is not None:
            return int(iso_data[k2]["z"])
        raise KeyError(f"Cannot determine atomic number Z for {elem_sym!r}")

    def get_anomdisp(
        self,
        symbol: str,
        radiation: str | float | None = None,
        energy_ev: float | None = None,
    ) -> tuple[float, float]:
        """Return (f', f'') from characteristic K-alpha1 table or ssf/*.nff at energy_ev."""
        if energy_ev is not None:
            e_val = float(energy_ev)
            if not math.isfinite(e_val):
                raise ValueError(f"Energy must be finite, got {energy_ev}")
            cands = _strip_charge_and_aliases(symbol)
            # Map D -> H for SSF; Q -> qq.nff (if explicitly requested on SSF)
            ssf_sym = None
            z_val = None
            for cand in cands:
                cl = cand.lower()
                if cl == "d":
                    cl = "h"
                elif cl == "q":
                    cl = "qq"
                nff_name = f"{cl}.nff"
                if (_DATA_PKG / "tables" / "ssf" / nff_name).is_file():
                    ssf_sym = nff_name
                    z_val = self._resolve_element_z(cl)
                    break
            if ssf_sym is None or z_val is None:
                raise KeyError(f"No .nff scattering factor file found for {symbol!r}")
            e_arr, f1_arr, f2_arr = self._load_ssf(ssf_sym)
            valid = ~np.isnan(f1_arr) & ~np.isnan(f2_arr)
            e_valid = e_arr[valid]
            f1_valid = f1_arr[valid]
            f2_valid = f2_arr[valid]
            if len(e_valid) == 0 or e_val < float(e_valid[0]) or e_val > float(e_valid[-1]):
                raise ValueError(
                    f"Energy {energy_ev} eV out of valid SSF range for {symbol!r} "
                    f"[{e_valid[0] if len(e_valid) else 'N/A'}, {e_valid[-1] if len(e_valid) else 'N/A'}]"
                )
            f1_interp = float(np.interp(e_val, e_valid, f1_valid))
            f2_interp = float(np.interp(e_val, e_valid, f2_valid))
            return (f1_interp - z_val, f2_interp)

        data = self._load_json("anomdisp.json")
        elements = data["elements"]
        ci_map = self._get_ci_map("anomdisp:elements", elements)
        cands = _strip_charge_and_aliases(symbol)
        matched = self._lookup_ci(cands, ci_map)
        if matched is None:
            raise KeyError(f"Unknown anomalous dispersion symbol: {symbol!r}")

        radiations = data["radiations"]
        rad_idx: int | None = None
        if radiation is None:
            radiation = "CuKa1"

        if isinstance(radiation, (int, float)):
            wl = float(radiation)
            best_i, best_diff = min(
                enumerate(abs(r["wavelength_a"] - wl) for r in radiations),
                key=lambda x: x[1],
            )
            if best_diff <= 1e-3:
                rad_idx = best_i
        else:
            rad_s = str(radiation).strip()
            # Try float string first
            try:
                wl = float(rad_s)
                best_i, best_diff = min(
                    enumerate(abs(r["wavelength_a"] - wl) for r in radiations),
                    key=lambda x: x[1],
                )
                if best_diff <= 1e-3:
                    rad_idx = best_i
            except ValueError:
                rad_l = rad_s.lower()
                for idx, r in enumerate(radiations):
                    rname = r["name"].lower()
                    if rname == rad_l or rname == f"{rad_l}ka1":
                        rad_idx = idx
                        break

        if rad_idx is None:
            raise ValueError(f"Unknown radiation {radiation!r} for anomdisp lookup")

        rec = elements[matched]
        return (float(rec["fp"][rad_idx]), float(rec["fpp"][rad_idx]))

    # --- Neutron Scattering Lengths ---

    def get_neutron_b(self, symbol_or_isotope: str) -> NeutronScatteringData:
        """Return coherent neutron scattering length entry (e.g. 'H', '2H', 'D', '10B')."""
        entries = self._load_json("neutscat.json")["entries"]
        ci_map = self._get_ci_map("neutscat:entries", entries)
        cands = _strip_charge_and_aliases(symbol_or_isotope)
        matched = self._lookup_ci(cands, ci_map)
        if matched is None:
            raise KeyError(f"Unknown neutron scattering entry: {symbol_or_isotope!r}")
        rec = entries[matched]
        return NeutronScatteringData(
            key=matched,
            b_coh=float(rec["b_coh"]),
            b_coh_imag=float(rec.get("b_coh_imag", 0.0)),
            element=rec.get("element"),
            mass_number=rec.get("mass_number"),
        )

    # --- Isotopes ---

    def get_isotope(self, symbol: str) -> IsotopeData:
        """Return IUPAC/NIST atomic weight and isotope abundances for an element."""
        elements = self._load_json("isotopes.json")["elements"]
        ci_map = self._get_ci_map("isotopes:elements", elements)
        cands = _strip_charge_and_aliases(symbol)
        # Map D -> H if D was passed
        if any(c.lower() == "d" for c in cands) and "h" not in {c.lower() for c in cands}:
            cands.append("H")
        matched = self._lookup_ci(cands, ci_map)
        if matched is None:
            raise KeyError(f"Unknown isotope element symbol: {symbol!r}")
        rec = elements[matched]
        isos = tuple(
            IsotopeEntry(
                mass_number=int(it["mass_number"]),
                relative_atomic_mass=it["relative_atomic_mass"],
                composition_percent=it["composition_percent"],
            )
            for it in rec["isotopes"]
        )
        return IsotopeData(
            z=int(rec["z"]),
            symbol=rec["symbol"],
            standard_atomic_weight=rec["standard_atomic_weight"],
            is_mass_number_only=bool(rec["is_mass_number_only"]),
            isotopes=isos,
        )

    # --- Mass Attenuation Coefficients (MAC) ---

    def get_mac(self, symbol_or_z: str | int, energy_kev: float | None = None) -> MacData | float:
        """Return full MacData table or interpolated mu/rho (cm^2/g) at energy_kev."""
        elements = self._load_json("mac.json")["elements"]
        matched: str | None = None
        if isinstance(symbol_or_z, int) or (isinstance(symbol_or_z, str) and symbol_or_z.strip().isdigit()):
            z_target = int(symbol_or_z)
            for k, v in elements.items():
                if int(v["z"]) == z_target:
                    matched = k
                    break
        else:
            ci_map = self._get_ci_map("mac:elements", elements)
            cands = _strip_charge_and_aliases(str(symbol_or_z))
            if any(c.lower() == "d" for c in cands) and "h" not in {c.lower() for c in cands}:
                cands.append("H")
            matched = self._lookup_ci(cands, ci_map)

        if matched is None:
            raise KeyError(f"Unknown MAC element: {symbol_or_z!r}")
        rec = elements[matched]
        mac = MacData(
            z=int(rec["z"]),
            symbol=matched,
            source=rec["source"],
            energy_kev=tuple(float(x) for x in rec["energy_kev"]),
            mu_rho=tuple(float(x) for x in rec["mu_rho"]),
            mu_en_rho=tuple(float(x) for x in rec["mu_en_rho"]),
            edges=tuple((e["shell"], int(e["index"]), float(e["energy_kev"])) for e in rec["edges"]),
        )
        if energy_kev is not None:
            return mac.interpolate_mu(energy_kev)
        return mac

    # --- Magnetic Form Factors ---

    def get_magdata(self, ion_symbol: str) -> MagneticFormFactorData:
        """Return magnetic <j0> and <j2> form factor coefficients for an ion."""
        ions = self._load_json("magdata.json")["ions"]
        ci_map = self._get_ci_map("magdata:ions", ions)
        cands = _normalize_species_candidates(ion_symbol)
        matched = self._lookup_ci(cands, ci_map)
        if matched is None:
            raise KeyError(f"Unknown magnetic ion: {ion_symbol!r}")
        rec = ions[matched]
        j0 = rec["j0"]
        j2 = rec["j2"]
        return MagneticFormFactorData(
            ion_symbol=matched,
            z=int(rec["z"]),
            j0_coeffs=(j0["A"], j0["a"], j0["B"], j0["b"], j0["C"], j0["c"], j0["D"]),
            j2_coeffs=(j2["A"], j2["a"], j2["B"], j2["b"], j2["C"], j2["c"], j2["D"]),
            lande_g=float(rec["lande_g"]),
        )

    # --- Space Groups & Shubnikov Groups ---

    def get_sg_data(self) -> dict[str, Any]:
        """Return full parsed crystallographic space-group bundle (230 SGs)."""
        return self._load_json("sg_gen.json")

    def resolve_space_group(self, symbol_or_num: str | int) -> dict[str, Any]:
        """Normalize and resolve a space-group number or symbol (including corpus variants)."""
        sg_data = self.get_sg_data()
        if self._sg_settings_by_id is None:
            self._sg_settings_by_id = {s["id"]: s for s in sg_data["settings"]}
        sym_index: dict[str, str] = sg_data["symbol_index"]

        raw = _strip_outer_double_quotes(symbol_or_num)
        norm = re.sub(r"[\s_]+", "", raw).lower()
        if not norm:
            raise ValueError(f"Empty space-group specification: {symbol_or_num!r}")

        cands = [norm]
        # Handle :H / H suffix for trigonal groups (e.g. R-3H -> r-3, R-3:H -> r-3)
        if norm.endswith(":h"):
            cands.append(norm[:-2])
        elif norm.endswith("h") and len(norm) > 2:
            base = norm[:-1]
            if base.startswith(_TRIGONAL_RHOMB_PREFIXES) or (base.isdigit() and int(base) in _TRIGONAL_RHOMB_NUMS):
                cands.append(base)
        # Handle :R suffix (e.g. R-3:R -> r-3r)
        if norm.endswith(":r"):
            cands.append(f"{norm[:-2]}r")

        # Handle :1 / :S / :Z origin-choice suffixes for the 24 origin-choice space groups
        if norm.endswith(":1"):
            base = norm[:-2]
            if f"{base}:2" in sym_index:
                cands.append(base)
        elif norm.endswith(":s"):
            base = norm[:-2]
            if f"{base}:2" in sym_index:
                cands.append(base)
                cands.append(f"{base}s")
        elif norm.endswith(":z"):
            base = norm[:-2]
            if f"{base}:2" in sym_index:
                cands.append(f"{base}:2")
                cands.append(f"{base}z")
        elif norm.endswith("s") and len(norm) > 2 and norm not in sym_index:
            base = norm[:-1]
            if f"{base}:2" in sym_index:
                cands.append(base)
        elif norm.endswith("z") and len(norm) > 2 and norm not in sym_index:
            base = norm[:-1]
            if f"{base}:2" in sym_index:
                cands.append(f"{base}:2")

        for c in cands:
            sid = sym_index.get(c)
            if sid is not None:
                return self._sg_settings_by_id[sid]

        raise ValueError(f"Unrecognized space group: {symbol_or_num!r}")

    def get_shubnikov_data(self) -> dict[str, Any]:
        """Return full parsed BNS 1,651 Shubnikov magnetic space-group bundle."""
        return self._load_json("shubnikov.json")

    def _get_shubnikov_exact_indexes(
        self, shub: dict[str, Any]
    ) -> tuple[dict[str, str], dict[str, str]]:
        if self._shub_exact_index is None or self._shub_exact_nounderscore_index is None:
            exact_idx: dict[str, str] = dict(shub.get("exact_symbol_index", {}))
            by_no_u: dict[str, list[str]] = {}
            exact_raw_syms: set[str] = set()
            for bns, g in shub["groups"].items():
                sym = re.sub(r"\s+", "", g["symbol"])
                exact_raw_syms.add(sym)
                exact_idx.setdefault(sym, bns)
                by_no_u.setdefault(sym.replace("_", ""), []).append(bns)
            no_u_idx: dict[str, str] = {}
            for no_u, bns_list in by_no_u.items():
                if len(bns_list) == 1 and no_u not in exact_raw_syms:
                    exact_idx.setdefault(no_u, bns_list[0])
                    no_u_idx[no_u] = bns_list[0]
            self._shub_exact_index = exact_idx
            self._shub_exact_nounderscore_index = no_u_idx
        return self._shub_exact_index, self._shub_exact_nounderscore_index

    def resolve_shubnikov_group(self, symbol_or_bns: str | int) -> dict[str, Any]:
        """Resolve a BNS number (e.g. '62.448') or magnetic space-group symbol (e.g. 'P2_1/c')."""
        shub = self.get_shubnikov_data()
        raw = _strip_outer_double_quotes(symbol_or_bns)
        if raw in shub["groups"]:
            return shub["groups"][raw]

        exact_norm = re.sub(r"\s+", "", raw)
        if exact_norm:
            exact_idx, no_u_idx = self._get_shubnikov_exact_indexes(shub)
            bns = exact_idx.get(exact_norm)
            if bns is None:
                bns = no_u_idx.get(exact_norm.replace("_", ""))
            if bns is None:
                norm = exact_norm.lower()
                bns = shub["symbol_index"].get(norm)
                if bns is None:
                    bns = shub["symbol_index"].get(norm.replace("_", ""))
            if bns is not None:
                return shub["groups"][bns]

        raise ValueError(f"Unrecognized Shubnikov magnetic space group: {symbol_or_bns!r}")

    # --- Emission Profiles (.lam) & Rigid Bodies (.rgd) ---

    def _get_lam_index(self) -> dict[str, str]:
        if self._lam_index is None:
            idx: dict[str, str] = {}
            for item in (_DATA_PKG / "inc" / "lam").iterdir():
                if item.name.lower().endswith(".lam"):
                    idx[item.name.lower()] = item.name
                    idx[item.name[:-4].lower()] = item.name
            self._lam_index = idx
        return self._lam_index

    def get_lam_profile(self, name: str) -> str:
        """Return text of a bundled .lam emission profile (case-insensitive, optional .lam)."""
        key = name.strip().strip('"').strip("'").lower()
        idx = self._get_lam_index()
        filename = idx.get(key)
        if filename is None and not key.endswith(".lam"):
            filename = idx.get(f"{key}.lam")
        if filename is None:
            raise FileNotFoundError(f"Bundled .lam profile not found: {name!r}")
        return (_DATA_PKG / "inc" / "lam" / filename).read_text(encoding="latin-1")

    def _get_rgd_index(self) -> dict[str, str]:
        if self._rgd_index is None:
            idx: dict[str, str] = {}
            for item in (_DATA_PKG / "inc" / "rigid").iterdir():
                if item.name.lower().endswith(".rgd"):
                    idx[item.name.lower()] = item.name
                    stem = item.name[:-4].lower()
                    idx[stem] = item.name
                    idx.setdefault(stem.strip(), item.name)
            self._rgd_index = idx
        return self._rgd_index

    def get_rgd(self, name: str) -> str:
        """Return text of a bundled .rgd rigid-body template (case-insensitive, optional .rgd)."""
        key = name.strip('"').strip("'").lower()
        idx = self._get_rgd_index()
        filename = idx.get(key)
        if filename is None:
            key_stripped = key.strip()
            filename = idx.get(key_stripped)
        if filename is None and key.strip().endswith(".rgd"):
            filename = idx.get(key.strip()[:-4])
        if filename is None:
            raise FileNotFoundError(f"Bundled .rgd template not found: {name!r}")
        return (_DATA_PKG / "inc" / "rigid" / filename).read_text(encoding="latin-1")

    # --- Visual Attributes (Colors & Radii) ---

    def get_atom_visual(self, symbol: str) -> AtomVisualData:
        """Return CPK RGB color and atomic/covalent radii with clean fallbacks."""
        colors = self._load_json("atom_colors.json")["entries"]
        radii = self._load_json("atom_radius.json")["entries"]
        ci_c = self._get_ci_map("atom_colors:entries", colors)
        ci_r = self._get_ci_map("atom_radius:entries", radii)

        cands = _strip_charge_and_aliases(symbol)
        matched_c = self._lookup_ci(cands, ci_c)
        matched_r = self._lookup_ci(cands, ci_r)

        rgb = tuple(int(v) for v in colors[matched_c]) if matched_c is not None else _DEFAULT_RGB
        if matched_r is not None:
            rad_rec = radii[matched_r]
            atomic_r = float(rad_rec["atomic"]) if rad_rec["atomic"] is not None else None
            covalent_r = float(rad_rec["covalent"]) if rad_rec["covalent"] is not None else None
        else:
            atomic_r = _DEFAULT_RADIUS
            covalent_r = _DEFAULT_RADIUS

        return AtomVisualData(
            symbol=matched_c or matched_r or (cands[-1] if cands else symbol),
            rgb=(rgb[0], rgb[1], rgb[2]),
            atomic_radius=atomic_r,
            covalent_radius=covalent_r,
        )

    # --- Standard Include Directory & crystra_std.inc ---

    def get_inc_dir(self) -> Path:
        """Return real filesystem Path to bundled data/inc/ directory (zip-safe)."""
        if self._inc_dir is None:
            self._inc_dir = self._exit_stack.enter_context(
                importlib.resources.as_file(_DATA_PKG / "inc")
            )
        return self._inc_dir

    def get_std_inc_path(self) -> Path:
        """Return real filesystem Path to bundled data/inc/crystra_std.inc."""
        return self.get_inc_dir() / "crystra_std.inc"


@lru_cache(maxsize=1)
def get_default_registry() -> DataRegistry:
    """Return the process-wide default DataRegistry singleton."""
    return DataRegistry()


def get_xray_f0(symbol: str, nine_param: bool = False) -> XrayFormFactor:
    return get_default_registry().get_xray_f0(symbol, nine_param=nine_param)


def get_anomdisp(
    symbol: str,
    radiation: str | float | None = None,
    energy_ev: float | None = None,
) -> tuple[float, float]:
    return get_default_registry().get_anomdisp(symbol, radiation=radiation, energy_ev=energy_ev)


def get_neutron_b(symbol_or_isotope: str) -> NeutronScatteringData:
    return get_default_registry().get_neutron_b(symbol_or_isotope)


def get_isotope(symbol: str) -> IsotopeData:
    return get_default_registry().get_isotope(symbol)


def get_mac(symbol_or_z: str | int, energy_kev: float | None = None) -> MacData | float:
    return get_default_registry().get_mac(symbol_or_z, energy_kev=energy_kev)


def get_magdata(ion_symbol: str) -> MagneticFormFactorData:
    return get_default_registry().get_magdata(ion_symbol)


def get_sg_data() -> dict[str, Any]:
    return get_default_registry().get_sg_data()


def resolve_space_group(symbol_or_num: str | int) -> dict[str, Any]:
    return get_default_registry().resolve_space_group(symbol_or_num)


def get_shubnikov_data() -> dict[str, Any]:
    return get_default_registry().get_shubnikov_data()


def resolve_shubnikov_group(symbol_or_bns: str | int) -> dict[str, Any]:
    return get_default_registry().resolve_shubnikov_group(symbol_or_bns)


def get_lam_profile(name: str) -> str:
    return get_default_registry().get_lam_profile(name)


def get_rgd(name: str) -> str:
    return get_default_registry().get_rgd(name)


def get_atom_visual(symbol: str) -> AtomVisualData:
    return get_default_registry().get_atom_visual(symbol)


def get_std_inc_path() -> Path:
    return get_default_registry().get_std_inc_path()


def get_inc_dir() -> Path:
    return get_default_registry().get_inc_dir()
