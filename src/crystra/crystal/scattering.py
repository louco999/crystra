"""X-ray form factors, anomalous dispersion (.nff & tube K-alpha1), and neutron scattering provider."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.data.registry import (
    DataRegistry,
    NeutronScatteringData,
    XrayFormFactor,
    get_default_registry,
)

# TOPAS V6 wavelength-to-energy conversion constant: E(eV) = 1e5 / (8.065541 * lambda(A))
_WAVELENGTH_TO_EV_FACTOR = 1.0e5 / 8.065541

_ISOTOPE_PREFIX_RE = re.compile(r"^(\d+)([A-Za-z]+(?:[+-]\d*|\d*[+-])?)$")
_EXPLICIT_CHARGE_RE = re.compile(r"[+-]")
_TRAILING_CHARGE_RE = re.compile(r"(?:\d*[+-]|[+-]\d*)$")
_TRITIUM_RE = re.compile(r"^[tT]((?:\d*[+-]|[+-]\d*)?)$")

_VALID_OUT_OF_RANGE_MODES = frozenset({"zero", "extrapolate", "clamp"})


@dataclass(frozen=True)
class AtomAnomOverride:
    """Per-species override matching TOPAS f0_f1_f11_atom (None keeps default)."""

    f0: float | Callable[[np.ndarray], np.ndarray] | None = None
    f1: float | Callable[[np.ndarray], np.ndarray] | None = None
    f11: float | Callable[[np.ndarray], np.ndarray] | None = None


def _strip_quotes(symbol: str) -> str:
    return str(symbol).strip().strip('"').strip("'")


def _normalize_for_xray_f0(symbol: str) -> list[str]:
    """Build ordered candidate symbols for X-ray f0 lookup, handling isotopes without stripping charges."""
    s = _strip_quotes(symbol)
    if not s:
        return []
    cands: list[str] = [s]
    m_trit = _TRITIUM_RE.match(s)
    if m_trit:
        cands.append("H" + m_trit.group(1))
    m_iso = _ISOTOPE_PREFIX_RE.match(s)
    if m_iso:
        mass_num, rest = m_iso.group(1), m_iso.group(2)
        if mass_num == "2" and rest.lower().startswith("h"):
            cands.append("D" + rest[1:])
        if mass_num in ("1", "2", "3") and rest.lower().startswith("h"):
            cands.append("H" + rest[1:])
        else:
            cands.append(rest)
    return cands


def _resolve_base_element_for_disp(symbol: str) -> str:
    """Normalize species/ion/isotope/alias into base element symbol for anomalous dispersion."""
    s = _strip_quotes(symbol)
    if not s:
        raise KeyError("Empty scattering symbol.")
    m_iso = _ISOTOPE_PREFIX_RE.match(s)
    if m_iso:
        s = m_iso.group(2)
    base = _TRAILING_CHARGE_RE.sub("", s)
    if not base:
        raise KeyError(f"Cannot determine base element from symbol {symbol!r}.")
    low = base.lower()
    if low == "q":
        return "C"
    if low in ("d", "t"):
        return "H"
    if low == "cval":
        return "C"
    if low in ("siv", "siva"):
        return "Si"
    return base


def _eval_ssf_component(
    energies: np.ndarray,
    e_valid: np.ndarray,
    vals_valid: np.ndarray,
    out_of_range_mode: str,
    z_offset: float = 0.0,
) -> np.ndarray:
    """Evaluate 1D SSF table (f1 - Z or f2) across an array of photon energies (eV)."""
    n = energies.shape[0]
    if e_valid.size == 0:
        return np.zeros(n, dtype=np.float64)

    e_min = float(e_valid[0])
    e_max = float(e_valid[-1])
    out = np.empty(n, dtype=np.float64)

    in_range = (energies >= e_min) & (energies <= e_max)
    if np.any(in_range):
        out[in_range] = np.interp(energies[in_range], e_valid, vals_valid) - z_offset

    out_of_range = ~in_range
    if np.any(out_of_range):
        if out_of_range_mode == "zero":
            out[out_of_range] = 0.0
        elif out_of_range_mode == "clamp":
            below = energies < e_min
            above = energies > e_max
            out[below] = float(vals_valid[0]) - z_offset
            out[above] = float(vals_valid[-1]) - z_offset
        elif out_of_range_mode == "extrapolate":
            below = energies < e_min
            above = energies > e_max
            if e_valid.size >= 2:
                if np.any(below):
                    de_lo = float(e_valid[1] - e_valid[0])
                    slope_lo = (float(vals_valid[1] - vals_valid[0]) / de_lo) if de_lo != 0.0 else 0.0
                    out[below] = (float(vals_valid[0]) + slope_lo * (energies[below] - e_min)) - z_offset
                if np.any(above):
                    de_hi = float(e_valid[-1] - e_valid[-2])
                    slope_hi = (float(vals_valid[-1] - vals_valid[-2]) / de_hi) if de_hi != 0.0 else 0.0
                    out[above] = (float(vals_valid[-1]) + slope_hi * (energies[above] - e_max)) - z_offset
            else:
                out[out_of_range] = float(vals_valid[0]) - z_offset

    return out


_GLOBAL_RESOLVE_ATOM_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()


class ScatteringFactorProvider:
    """Unified X-ray f0, anomalous dispersion (f', f''), and neutron b_coh provider."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()
        self._f0_cache: dict[tuple[str, bool], XrayFormFactor] = {}
        self._ssf_cache: dict[str, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._resolve_atom_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_xray_f0_entry(self, symbol: str, nine_param: bool = False) -> XrayFormFactor:
        s_clean = _strip_quotes(symbol)
        if not s_clean:
            raise KeyError(f"Empty X-ray form factor symbol: {symbol!r}")
        cache_key = (s_clean.lower(), bool(nine_param))
        if cache_key in self._f0_cache:
            return self._f0_cache[cache_key]

        has_explicit_charge = bool(_EXPLICIT_CHARGE_RE.search(s_clean))
        last_err: Exception | None = None
        for cand in _normalize_for_xray_f0(s_clean):
            try:
                ff = self.data_reg.get_xray_f0(cand, nine_param=nine_param)
            except KeyError as exc:
                last_err = exc
                continue
            if has_explicit_charge and not _EXPLICIT_CHARGE_RE.search(ff.symbol):
                raise KeyError(
                    f"Unknown ion valence in X-ray form factor symbol {symbol!r} "
                    f"(matched neutral {ff.symbol!r} only)."
                )
            self._f0_cache[cache_key] = ff
            return ff

        raise KeyError(f"Unknown X-ray form factor symbol: {symbol!r} (nine_param={nine_param})") from last_err

    def xray_f0(
        self,
        symbol: str,
        s: float | Sequence[float] | np.ndarray,
        nine_param: bool = False,
    ) -> float | np.ndarray:
        """
        Evaluate Waasmaier-Kirfel (11-param) or IT (9-param) X-ray form factor f0(s).

        Parameters
        ----------
        symbol : str
            Atom/ion/isotope symbol (e.g. 'Fe+3', 'Fe3+', 'O-2', 'D', '2H', '10B', 'Q').
        s : float or array-like
            s = sin(theta) / lambda = 1 / (2 * d) in Angstrom^-1.
        nine_param : bool
            If True, use 9-parameter International Tables f0 instead of 11-param WK.
        """
        ff = self._get_xray_f0_entry(symbol, nine_param=nine_param)
        if np.ndim(s) == 0:
            return float(ff.evaluate(float(s)))
        return np.asarray(ff.evaluate(np.asarray(s, dtype=np.float64)), dtype=np.float64)

    def _get_ssf_arrays(
        self,
        elem_symbol: str,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load and cache valid (e1, f1), (e2, f2) arrays and atomic number Z for elem_symbol."""
        key = elem_symbol.lower()
        if key in self._ssf_cache:
            return self._ssf_cache[key]

        nff_name = f"{key}.nff"
        e_arr, f1_arr, f2_arr = self.data_reg._load_ssf(nff_name)
        z_val = self.data_reg._resolve_element_z(elem_symbol)

        valid1 = ~np.isnan(f1_arr)
        valid2 = ~np.isnan(f2_arr)
        entry = (
            int(z_val),
            e_arr[valid1],
            f1_arr[valid1],
            e_arr[valid2],
            f2_arr[valid2],
        )
        self._ssf_cache[key] = entry
        return entry

    def _tube_anom_disp(
        self,
        elem_symbol: str,
        wavelength: float | None = None,
        radiation: str | float | None = None,
    ) -> tuple[float, float]:
        """Lookup (f', f'') from anomdisp.json choosing nearest K-alpha1 wavelength with no threshold."""
        if wavelength is None and radiation is not None:
            if isinstance(radiation, (int, float)) and not isinstance(radiation, bool):
                wavelength = float(radiation)
            elif isinstance(radiation, str):
                try:
                    wavelength = float(radiation)
                except ValueError:
                    return self.data_reg.get_anomdisp(elem_symbol, radiation=radiation)

        data = self.data_reg._load_json("anomdisp.json")
        elements = data["elements"]
        ci_map = self.data_reg._get_ci_map("anomdisp:elements", elements)
        matched = self.data_reg._lookup_ci([elem_symbol], ci_map)
        if matched is None:
            raise KeyError(f"Unknown anomalous dispersion symbol: {elem_symbol!r}")

        radiations = data["radiations"]
        if wavelength is None:
            rad_idx = next(i for i, r in enumerate(radiations) if r["name"].lower() == "cuka1")
        else:
            wl = float(wavelength)
            rad_idx = min(
                range(len(radiations)),
                key=lambda i: abs(float(radiations[i]["wavelength_a"]) - wl),
            )
        rec = elements[matched]
        return (float(rec["fp"][rad_idx]), float(rec["fpp"][rad_idx]))

    def _eval_nff_energies(
        self,
        elem_symbol: str,
        energies_ev: np.ndarray,
        out_of_range_mode: str = "zero",
    ) -> tuple[np.ndarray, np.ndarray]:
        z_val, e1, f1_v, e2, f2_v = self._get_ssf_arrays(elem_symbol)
        fp = _eval_ssf_component(energies_ev, e1, f1_v, out_of_range_mode, z_offset=float(z_val))
        fpp = _eval_ssf_component(energies_ev, e2, f2_v, out_of_range_mode, z_offset=0.0)
        return fp, fpp

    def anom_disp(
        self,
        symbol: str,
        wavelength: float | None = None,
        radiation: str | float | None = None,
        energy_ev: float | None = None,
        use_tube_dispersion: bool = False,
        no_f11: bool = False,
        out_of_range_mode: str = "zero",
    ) -> tuple[float, float]:
        """
        Compute X-ray anomalous dispersion (f', f'') for a species.

        Precedence (highest to lowest):
        1. ``energy_ev`` (when not ``None``): evaluates ``.nff`` at ``energy_ev``.
        2. ``wavelength`` (when not ``None``): takes precedence over ``radiation``;
           if ``use_tube_dispersion=True``, selects nearest characteristic K-alpha1
           tube line in ``anomdisp.json``; otherwise evaluates ``.nff`` at
           ``E(eV) = 1e5 / (8.065541 * wavelength)``.
        3. ``radiation`` (when ``energy_ev`` and ``wavelength`` are ``None``):
           numeric values (``int``/``float`` or numeric string) are treated as
           wavelength (nearest K-alpha1 tube line if ``use_tube_dispersion=True``,
           otherwise ``.nff``); named characteristic radiations (e.g. ``"CuKa1"``)
           look up ``anomdisp.json``.
        4. If all three are ``None`` and ``use_tube_dispersion=True``, defaults to ``"CuKa1"``.
        """
        if out_of_range_mode not in _VALID_OUT_OF_RANGE_MODES:
            raise ValueError(
                f"out_of_range_mode must be one of {sorted(_VALID_OUT_OF_RANGE_MODES)}, got {out_of_range_mode!r}"
            )
        if wavelength is not None:
            wl_val = float(wavelength)
            if not math.isfinite(wl_val) or wl_val <= 0.0:
                raise ValueError(f"wavelength must be finite and positive, got {wavelength!r}")
        else:
            wl_val = None

        if energy_ev is not None:
            e_val = float(energy_ev)
            if not math.isfinite(e_val) or e_val <= 0.0:
                raise ValueError(f"energy_ev must be finite and positive, got {energy_ev!r}")
        else:
            e_val = None

        elem = _resolve_base_element_for_disp(symbol)

        if e_val is not None:
            fp_arr, fpp_arr = self._eval_nff_energies(
                elem,
                np.array([e_val], dtype=np.float64),
                out_of_range_mode=out_of_range_mode,
            )
            fp, fpp = float(fp_arr[0]), float(fpp_arr[0])
        elif wl_val is not None:
            if use_tube_dispersion:
                fp, fpp = self._tube_anom_disp(elem, wavelength=wl_val)
            else:
                e_from_wl = _WAVELENGTH_TO_EV_FACTOR / wl_val
                fp_arr, fpp_arr = self._eval_nff_energies(
                    elem,
                    np.array([e_from_wl], dtype=np.float64),
                    out_of_range_mode=out_of_range_mode,
                )
                fp, fpp = float(fp_arr[0]), float(fpp_arr[0])
        elif radiation is not None:
            rad_wl: float | None = None
            rad_s: str | None = None
            if isinstance(radiation, (int, float)) and not isinstance(radiation, bool):
                rad_wl = float(radiation)
            else:
                rad_s = str(radiation).strip()
                try:
                    rad_wl = float(rad_s)
                except ValueError:
                    rad_wl = None

            if rad_wl is not None:
                if not math.isfinite(rad_wl) or rad_wl <= 0.0:
                    raise ValueError(f"wavelength must be finite and positive, got {radiation!r}")
                if use_tube_dispersion:
                    fp, fpp = self._tube_anom_disp(elem, wavelength=rad_wl)
                else:
                    e_from_wl = _WAVELENGTH_TO_EV_FACTOR / rad_wl
                    fp_arr, fpp_arr = self._eval_nff_energies(
                        elem,
                        np.array([e_from_wl], dtype=np.float64),
                        out_of_range_mode=out_of_range_mode,
                    )
                    fp, fpp = float(fp_arr[0]), float(fpp_arr[0])
            else:
                assert rad_s is not None
                fp, fpp = self.data_reg.get_anomdisp(elem, radiation=rad_s)
        elif use_tube_dispersion:
            fp, fpp = self._tube_anom_disp(elem, wavelength=None, radiation=None)
        else:
            raise ValueError("One of wavelength, energy_ev, or radiation must be provided.")

        if no_f11:
            fpp = 0.0
        return (fp, fpp)

    def neutron_b(self, symbol_or_isotope: str) -> NeutronScatteringData:
        """Return coherent neutron scattering length entry (1e-12 cm = 10 fm)."""
        s_clean = _strip_quotes(symbol_or_isotope)
        if not s_clean:
            raise KeyError(f"Empty neutron scattering symbol: {symbol_or_isotope!r}")
        base = _TRAILING_CHARGE_RE.sub("", s_clean)
        if not base or "+" in base or "-" in base or not re.search(r"[A-Za-z]", base):
            raise KeyError(f"Unknown neutron scattering entry: {symbol_or_isotope!r}")
        if base.lower() == "t":
            base = "3H"
        return self.data_reg.get_neutron_b(base)

    @staticmethod
    def _lookup_override(
        symbol: str,
        atom_overrides: Mapping[
            str, AtomAnomOverride | tuple[float | None, float | None, float | None]
        ] | None,
    ) -> AtomAnomOverride | None:
        if not atom_overrides:
            return None
        s_clean = _strip_quotes(symbol)
        raw = atom_overrides.get(symbol)
        if raw is None:
            raw = atom_overrides.get(s_clean)
        if raw is None:
            low = s_clean.lower()
            for k, v in atom_overrides.items():
                if _strip_quotes(k).lower() == low:
                    raw = v
                    break
        if raw is None:
            return None
        if isinstance(raw, AtomAnomOverride):
            return raw
        if len(raw) != 3:
            raise ValueError(f"atom_overrides entry for {symbol!r} must have 3 items (f0, f1, f11).")
        return AtomAnomOverride(
            f0=None if raw[0] is None else float(raw[0]),
            f1=None if raw[1] is None else float(raw[1]),
            f11=None if raw[2] is None else float(raw[2]),
        )

    def resolve_atom_scattering(
        self,
        symbol: str,
        s_values: Sequence[float] | np.ndarray,
        *,
        radiation: str | float = "xray",
        wavelength: float | Sequence[float] | np.ndarray | None = None,
        energies_ev: float | Sequence[float] | np.ndarray | None = None,
        nine_param: bool = False,
        use_tube_dispersion: bool = False,
        no_f11: bool = False,
        out_of_range_mode: str = "zero",
        atom_overrides: Mapping[
            str, AtomAnomOverride | tuple[float | None, float | None, float | None]
        ] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return vectorized (f_re, f_im) arrays of shape (N,) for a species across N reflections.

        For X-ray: f_re = f0(s) + f', f_im = f'' (or 0 when no_f11=True).
        For neutron: f_re = b_coh, f_im = b_coh_imag (or 0 when no_f11=True).

        Anomalous dispersion precedence in X-ray mode matches ``anom_disp``:
        1. ``energies_ev`` (when not ``None``) takes highest precedence.
        2. ``wavelength`` (when not ``None``) takes precedence over ``radiation``
           (using nearest K-alpha1 tube line if ``use_tube_dispersion=True``, else ``.nff``).
        3. ``radiation`` (when ``energies_ev`` and ``wavelength`` are ``None``):
           ``"xray"`` leaves ``f' = f'' = 0``; numeric values or named characteristic
           radiations (e.g. ``"CuKa1"``) delegate to ``anom_disp(..., use_tube_dispersion=...)``.
        """
        if out_of_range_mode not in _VALID_OUT_OF_RANGE_MODES:
            raise ValueError(
                f"out_of_range_mode must be one of {sorted(_VALID_OUT_OF_RANGE_MODES)}, got {out_of_range_mode!r}"
            )
        s_arr = np.asarray(s_values, dtype=np.float64)
        n = s_arr.shape[0]
        override = self._lookup_override(symbol, atom_overrides)

        rad_low = str(radiation).strip().lower()
        _rc_key: tuple[Any, ...] | None = None
        if (
            override is None
            and s_arr.ndim == 1
            and 0 < n <= 4096
            and (wavelength is None or np.ndim(wavelength) == 0)
            and (energies_ev is None or np.ndim(energies_ev) == 0)
        ):
            _wl_k = None if wavelength is None else float(wavelength)
            _en_k = None if energies_ev is None else float(energies_ev)
            _rc_key = (
                id(self.data_reg),
                symbol,
                rad_low,
                _wl_k,
                _en_k,
                bool(nine_param),
                bool(use_tube_dispersion),
                bool(no_f11),
                out_of_range_mode,
                n,
                float(s_arr[0]),
                float(s_arr[n // 2]),
                float(s_arr[-1]),
            )
            _rc_hit = _GLOBAL_RESOLVE_ATOM_CACHE.get(_rc_key)
            if _rc_hit is not None and np.array_equal(_rc_hit[0], s_arr):
                _GLOBAL_RESOLVE_ATOM_CACHE.move_to_end(_rc_key)
                return _rc_hit[1].copy(), _rc_hit[2].copy()
        def _eval_override_arr(ov_v: float | Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
            if callable(ov_v):
                if n == 0:
                    return np.empty(0, dtype=np.float64)
                return np.asarray(ov_v(s_arr), dtype=np.float64)
            return np.full(n, float(ov_v), dtype=np.float64)

        if rad_low == "neutron":
            b_data = self.neutron_b(symbol)
            if override is not None and override.f0 is not None:
                f_re = _eval_override_arr(override.f0)
            else:
                f_re = np.full(n, b_data.b_coh, dtype=np.float64)
            if override is not None and override.f1 is not None:
                f_re = f_re + _eval_override_arr(override.f1)
            if no_f11:
                f_im = np.zeros(n, dtype=np.float64)
            elif override is not None and override.f11 is not None:
                f_im = _eval_override_arr(override.f11)
            else:
                f_im = np.full(n, b_data.b_coh_imag, dtype=np.float64)
            return f_re, f_im

        # X-ray mode (either "xray" or a named characteristic radiation like "CuKa1")
        named_tube_rad: str | None = None
        if rad_low != "xray":
            named_tube_rad = str(radiation).strip()

        if override is not None and override.f0 is not None:
            f0_arr = _eval_override_arr(override.f0)
        else:
            # Validate symbol even when n == 0
            _ = self._get_xray_f0_entry(symbol, nine_param=nine_param)
            f0_arr = (
                np.empty(0, dtype=np.float64)
                if n == 0
                else np.asarray(self.xray_f0(symbol, s_arr, nine_param=nine_param), dtype=np.float64)
            )

        need_fp = override is None or override.f1 is None
        need_fpp = (not no_f11) and (override is None or override.f11 is None)

        fp_arr = np.zeros(n, dtype=np.float64)
        fpp_arr = np.zeros(n, dtype=np.float64)

        wl_arr: np.ndarray | None = None
        wl_scalar: float | None = None
        if wavelength is not None:
            wl_arr = np.asarray(wavelength, dtype=np.float64)
            if np.ndim(wl_arr) == 0:
                wl_scalar = float(wl_arr)
                if not math.isfinite(wl_scalar) or wl_scalar <= 0.0:
                    raise ValueError(f"wavelength must be finite and positive, got {wavelength!r}")
            else:
                if wl_arr.shape != (n,):
                    raise ValueError(f"wavelength shape {wl_arr.shape} does not match reflection count ({n},).")
                if np.any(~np.isfinite(wl_arr)) or np.any(wl_arr <= 0.0):
                    raise ValueError("All entries of wavelength must be finite and positive.")

        if energies_ev is not None:
            e_arr = np.asarray(energies_ev, dtype=np.float64)
            if np.ndim(e_arr) == 0:
                e_scalar = float(e_arr)
                if not math.isfinite(e_scalar) or e_scalar <= 0.0:
                    raise ValueError(f"energies_ev must be finite and positive, got {energies_ev!r}")
                if need_fp or need_fpp:
                    fp_s, fpp_s = self.anom_disp(
                        symbol,
                        energy_ev=e_scalar,
                        no_f11=no_f11,
                        out_of_range_mode=out_of_range_mode,
                    )
                    fp_arr.fill(fp_s)
                    fpp_arr.fill(fpp_s)
            else:
                if e_arr.shape != (n,):
                    raise ValueError(f"energies_ev shape {e_arr.shape} does not match reflection count ({n},).")
                if np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
                    raise ValueError("All entries of energies_ev must be finite and positive.")
                if n > 0 and (need_fp or need_fpp):
                    elem = _resolve_base_element_for_disp(symbol)
                    fp_arr, fpp_arr = self._eval_nff_energies(
                        elem,
                        e_arr,
                        out_of_range_mode=out_of_range_mode,
                    )
        elif wl_arr is not None:
            if wl_scalar is not None:
                if need_fp or need_fpp:
                    fp_s, fpp_s = self.anom_disp(
                        symbol,
                        wavelength=wl_scalar,
                        use_tube_dispersion=use_tube_dispersion,
                        no_f11=no_f11,
                        out_of_range_mode=out_of_range_mode,
                    )
                    fp_arr.fill(fp_s)
                    fpp_arr.fill(fpp_s)
            else:
                if n > 0 and (need_fp or need_fpp):
                    if use_tube_dispersion:
                        for i in range(n):
                            fp_i, fpp_i = self.anom_disp(
                                symbol,
                                wavelength=float(wl_arr[i]),
                                use_tube_dispersion=True,
                                no_f11=no_f11,
                                out_of_range_mode=out_of_range_mode,
                            )
                            fp_arr[i] = fp_i
                            fpp_arr[i] = fpp_i
                    else:
                        elem = _resolve_base_element_for_disp(symbol)
                        e_arr = _WAVELENGTH_TO_EV_FACTOR / wl_arr
                        fp_arr, fpp_arr = self._eval_nff_energies(
                            elem,
                            e_arr,
                            out_of_range_mode=out_of_range_mode,
                        )
        elif named_tube_rad is not None:
            if need_fp or need_fpp:
                fp_s, fpp_s = self.anom_disp(
                    symbol,
                    radiation=named_tube_rad,
                    use_tube_dispersion=use_tube_dispersion,
                    no_f11=no_f11,
                    out_of_range_mode=out_of_range_mode,
                )
                fp_arr.fill(fp_s)
                fpp_arr.fill(fpp_s)

        if override is not None:
            if override.f1 is not None:
                fp_arr = _eval_override_arr(override.f1)
            if override.f11 is not None:
                fpp_arr = _eval_override_arr(override.f11)

        if no_f11:
            fpp_arr.fill(0.0)

        f_re_out = f0_arr + fp_arr
        if _rc_key is not None:
            if len(_GLOBAL_RESOLVE_ATOM_CACHE) >= 512:
                _GLOBAL_RESOLVE_ATOM_CACHE.popitem(last=False)
            _GLOBAL_RESOLVE_ATOM_CACHE[_rc_key] = (s_arr.copy(), f_re_out.copy(), fpp_arr.copy())
        return f_re_out, fpp_arr
