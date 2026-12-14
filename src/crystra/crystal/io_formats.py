"""Multi-format powder/single-crystal diffraction readers and CIF/FCF/ticks writers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell
from crystra.crystal.structure_factor import SiteModel, StructureFactorResult
from crystra.crystal.symmetry import SpaceGroup, SymOp
from crystra.crystal.wyckoff import constrain_adp, constrain_site

__all__ = [
    "CifModel",
    "CifSite",
    "PatternData",
    "SingleCrystalData",
    "cif_to_str_ast",
    "parse_inline_xdd",
    "read_cif",
    "read_scr",
    "read_xdd",
    "write_cif_adps",
    "write_cif_bonds_angles",
    "write_cif_str",
    "write_fcf",
    "write_ticks",
]

_VALID_X_UNITS = frozenset({"2theta", "tof", "d", "energy", "q"})
_CIF_ESD_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\((\d+)\))?$"
)
_LEADING_ELEM_RE = re.compile(r"^([A-Za-z]{1,2})")
_GSAS_ESD_ABUT_SIGN_RE = re.compile(r"(?<![eEdD])(?=[+-])")
_GSAS_ESD_CUT_SCI_RE = re.compile(r"^\d+[eEdD][+-]?\d+$")


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternData:
    """1D powder diffraction pattern with axis metadata and optional uncertainties."""

    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | None = None
    x_unit: str = "2theta"
    header_meta: dict[str, Any] = field(default_factory=dict)
    wavelength: float | None = None
    ranges: tuple[dict[str, Any], ...] = ()
    format_name: str = ""
    selected_range: int = 1

    def __post_init__(self) -> None:
        x_arr = np.asarray(self.x, dtype=np.float64)
        y_arr = np.asarray(self.y, dtype=np.float64)
        if x_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError("PatternData x and y must be 1D arrays.")
        if x_arr.shape[0] < 1 or x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"PatternData x and y must have identical non-zero length, "
                f"got {x_arr.shape[0]} and {y_arr.shape[0]}."
            )
        if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
            raise ValueError("PatternData x and y must contain only finite values.")

        sig_arr: np.ndarray | None = None
        if self.sigma is not None:
            sig_arr = np.asarray(self.sigma, dtype=np.float64)
            if sig_arr.ndim != 1 or sig_arr.shape[0] != x_arr.shape[0]:
                raise ValueError(
                    f"PatternData sigma length {sig_arr.shape} does not match x ({x_arr.shape[0]},)."
                )
            if not np.all(np.isfinite(sig_arr)):
                raise ValueError("PatternData sigma must contain only finite values.")

        x_unit_s = str(self.x_unit).strip().lower()
        if x_unit_s not in _VALID_X_UNITS:
            raise ValueError(f"Unsupported x_unit {self.x_unit!r}; expected one of {sorted(_VALID_X_UNITS)}.")

        wl: float | None = None
        if self.wavelength is not None:
            wl = float(self.wavelength)
            if not math.isfinite(wl) or wl <= 0.0:
                raise ValueError(f"PatternData wavelength must be finite and positive, got {self.wavelength!r}.")

        sel_range = int(self.selected_range)
        if sel_range < 1:
            raise ValueError(f"PatternData selected_range must be >= 1, got {sel_range}.")

        object.__setattr__(self, "x", x_arr)
        object.__setattr__(self, "y", y_arr)
        object.__setattr__(self, "sigma", sig_arr)
        object.__setattr__(self, "x_unit", x_unit_s)
        object.__setattr__(self, "header_meta", dict(self.header_meta))
        object.__setattr__(self, "wavelength", wl)
        object.__setattr__(self, "ranges", tuple(dict(r) for r in self.ranges))
        object.__setattr__(self, "format_name", str(self.format_name))
        object.__setattr__(self, "selected_range", sel_range)

    def __len__(self) -> int:
        return int(self.x.shape[0])


@dataclass(frozen=True)
class SingleCrystalData:
    """Single-crystal or reflection-list dataset (HKL4, CIF _refln, .scr, Laue .hkl-lam)."""

    h: np.ndarray
    k: np.ndarray
    l: np.ndarray
    fo2: np.ndarray
    sigma: np.ndarray
    wavelength: np.ndarray | float | None = None
    mult: np.ndarray | None = None
    d_spacing: np.ndarray | None = None
    th2: np.ndarray | None = None
    status: tuple[str, ...] | None = None
    format_name: str = ""
    header_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        h_arr = np.asarray(self.h, dtype=np.int64)
        k_arr = np.asarray(self.k, dtype=np.int64)
        l_arr = np.asarray(self.l, dtype=np.int64)
        fo2_arr = np.asarray(self.fo2, dtype=np.float64)
        sig_arr = np.asarray(self.sigma, dtype=np.float64)
        n = h_arr.shape[0]
        if n < 1:
            raise ValueError("SingleCrystalData requires at least 1 reflection.")
        for name, arr in (("h", h_arr), ("k", k_arr), ("l", l_arr), ("fo2", fo2_arr), ("sigma", sig_arr)):
            if arr.ndim != 1 or arr.shape[0] != n:
                raise ValueError(f"SingleCrystalData field {name!r} has shape {arr.shape}, expected ({n},).")
        if not np.all(np.isfinite(fo2_arr)) or not np.all(np.isfinite(sig_arr)):
            raise ValueError("SingleCrystalData fo2 and sigma must be finite.")

        wl_val: np.ndarray | float | None = None
        if self.wavelength is not None:
            wl_arr = np.asarray(self.wavelength, dtype=np.float64)
            if wl_arr.ndim == 0:
                wl_f = float(wl_arr)
                if not math.isfinite(wl_f) or wl_f <= 0.0:
                    raise ValueError(f"Invalid scalar wavelength {self.wavelength!r}.")
                wl_val = wl_f
            else:
                if wl_arr.shape != (n,) or not np.all(np.isfinite(wl_arr)) or np.any(wl_arr <= 0.0):
                    raise ValueError("SingleCrystalData wavelength array must have length N with positive finite values.")
                wl_val = wl_arr

        mult_arr: np.ndarray | None = None
        if self.mult is not None:
            mult_arr = np.asarray(self.mult, dtype=np.int64)
            if mult_arr.shape != (n,):
                raise ValueError(f"SingleCrystalData mult shape {mult_arr.shape} != ({n},).")

        d_arr: np.ndarray | None = None
        if self.d_spacing is not None:
            d_arr = np.asarray(self.d_spacing, dtype=np.float64)
            if d_arr.shape != (n,) or not np.all(np.isfinite(d_arr)):
                raise ValueError(f"SingleCrystalData d_spacing invalid for length {n}.")

        th2_arr: np.ndarray | None = None
        if self.th2 is not None:
            th2_arr = np.asarray(self.th2, dtype=np.float64)
            if th2_arr.shape != (n,) or not np.all(np.isfinite(th2_arr)):
                raise ValueError(f"SingleCrystalData th2 invalid for length {n}.")

        status_tup: tuple[str, ...] | None = None
        if self.status is not None:
            status_tup = tuple(str(s) for s in self.status)
            if len(status_tup) != n:
                raise ValueError(f"SingleCrystalData status length {len(status_tup)} != {n}.")

        object.__setattr__(self, "h", h_arr)
        object.__setattr__(self, "k", k_arr)
        object.__setattr__(self, "l", l_arr)
        object.__setattr__(self, "fo2", fo2_arr)
        object.__setattr__(self, "sigma", sig_arr)
        object.__setattr__(self, "wavelength", wl_val)
        object.__setattr__(self, "mult", mult_arr)
        object.__setattr__(self, "d_spacing", d_arr)
        object.__setattr__(self, "th2", th2_arr)
        object.__setattr__(self, "status", status_tup)
        object.__setattr__(self, "format_name", str(self.format_name))
        object.__setattr__(self, "header_meta", dict(self.header_meta))

    def __len__(self) -> int:
        return int(self.h.shape[0])

    @property
    def hkl_array(self) -> np.ndarray:
        """Return (N, 3) int64 array of reflection Miller indices."""
        return np.column_stack((self.h, self.k, self.l))


@dataclass(frozen=True)
class CifSite:
    """Asymmetric-unit atomic site parsed from a CIF file."""

    label: str
    type_symbol: str
    x: float
    y: float
    z: float
    occ: float = 1.0
    beq: float | None = None
    u_iso: float | None = None
    u6: tuple[float, float, float, float, float, float] | None = None
    multiplicity: int | None = None
    wyckoff_symbol: str | None = None
    adp_type: str | None = None

    def to_site_model(self, default_beq: float = 0.0) -> SiteModel:
        """Convert to a structure-factor ``SiteModel``."""
        if self.beq is not None:
            beq_val = float(self.beq)
        elif self.u_iso is not None:
            beq_val = 8.0 * (math.pi ** 2) * float(self.u_iso)
        else:
            beq_val = float(default_beq)
        return SiteModel(
            xyz=(float(self.x), float(self.y), float(self.z)),
            species=self.type_symbol,
            occ=float(self.occ),
            beq=beq_val,
            u6=self.u6,
            label=self.label,
        )


@dataclass(frozen=True)
class CifModel:
    """Parsed crystallographic CIF model with resolved space group and Wyckoff sites."""

    data_name: str
    cell: UnitCell
    space_group: SpaceGroup
    space_group_hm: str | None = None
    space_group_hall: str | None = None
    sg_number: int | None = None
    symops: tuple[str, ...] = ()
    sites: tuple[CifSite, ...] = ()
    chemical_name: str | None = None
    chemical_formula: str | None = None
    cell_esds: dict[str, float] = field(default_factory=dict)
    raw_tags: dict[str, str] = field(default_factory=dict)

    def to_site_models(self, default_beq: float = 0.0) -> list[SiteModel]:
        """Convert all CIF sites to ``SiteModel`` instances."""
        return [s.to_site_model(default_beq=default_beq) for s in self.sites]


# ---------------------------------------------------------------------------
# Internal Text & Numeric Helpers
# ---------------------------------------------------------------------------


def _decode_bytes(raw: bytes) -> str:
    cleaned = raw.replace(b"\x00", b" ")
    try:
        return cleaned.decode("utf-8-sig")
    except UnicodeDecodeError:
        return cleaned.decode("latin-1")


def _read_text_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return _decode_bytes(path.read_bytes())


def _strip_block_and_line_comments(
    text: str,
    line_comment_chars: str = "'#;!",
) -> str:
    """Strip nested ``/* ... */`` block comments and end-of-line comments."""
    if "/*" not in text and (
        not line_comment_chars or not any(ch in text for ch in line_comment_chars)
    ):
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        ch = text[i]
        if depth > 0:
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                depth += 1
                i += 2
                continue
            if ch == "*" and i + 1 < n and text[i + 1] == "/":
                depth -= 1
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            continue
        if ch in line_comment_chars:
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_block_comments_only(text: str) -> str:
    """Strip nested ``/* ... */`` block comments while preserving line structure."""
    return _strip_block_and_line_comments(text, line_comment_chars="")


def _parse_float_token(tok: str, context: str = "number") -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"Non-numeric token {tok!r} while parsing {context}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value {tok!r} while parsing {context}.")
    return val


def _validate_x_grid(x: np.ndarray, context: str) -> None:
    if x.shape[0] < 4:
        raise ValueError(f"{context} must have at least 4 data points, got {x.shape[0]}.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{context} contains non-finite x values.")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError(f"{context} x-axis must be strictly ascending without duplicates.")


# ---------------------------------------------------------------------------
# Powder Diffraction Readers
# ---------------------------------------------------------------------------


def _fast_parse_numeric_table(clean: str, expected_cols: int) -> np.ndarray | None:
    if "/" in clean or "," in clean or "(" in clean:
        return None
    stripped = clean.strip()
    if not stripped:
        return None
    first_nl = stripped.find("\n")
    first_line = stripped if first_nl < 0 else stripped[:first_nl]
    if len(first_line.split()) != expected_cols:
        return None
    n_lines = stripped.count("\n") + 1
    if n_lines < 4:
        return None
    # Verify non-empty line count only when blank lines exist
    if "\n\n" in stripped or "\r\n\r\n" in stripped:
        non_empty = sum(1 for ln in stripped.splitlines() if ln.strip())
        if non_empty != n_lines:
            n_lines = non_empty
    arr = np.fromstring(stripped, dtype=np.float64, sep=" ")
    if arr.size != n_lines * expected_cols or not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(n_lines, expected_cols)


def _parse_xy_text(text: str, fmt: str | None, context: str) -> PatternData:
    clean = _strip_block_and_line_comments(text, line_comment_chars="'#;!")
    if fmt in (None, "xy", "xy_format"):
        fast_arr = _fast_parse_numeric_table(clean, 2)
        if fast_arr is not None:
            x = fast_arr[:, 0]
            y = fast_arr[:, 1]
            _validate_x_grid(x, context)
            return PatternData(
                x=x,
                y=y,
                sigma=None,
                x_unit="2theta",
                format_name="xy",
            )
    if fmt is None:
        fast_xye = _fast_parse_numeric_table(clean, 3)
        if fast_xye is not None:
            x = fast_xye[:, 0]
            y = fast_xye[:, 1]
            sigma = fast_xye[:, 2]
            _validate_x_grid(x, context)
            return PatternData(
                x=x,
                y=y,
                sigma=sigma,
                x_unit="2theta",
                format_name="xye",
            )
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty XY diffraction data in {context}.")

    row_tokens: list[list[str]] = [ln.split() for ln in lines]
    if fmt is None and all(len(row) == 3 for row in row_tokens):
        return _parse_xye_text(text, fmt="xye", context=context)

    if fmt in ("xy", "xy_format") and all(len(row) == 3 for row in row_tokens):
        raise ValueError(f"Expected 2-column XY format in {context}, got 3 columns.")

    flat: list[float] = []
    for row in row_tokens:
        for tok in row:
            flat.append(_parse_float_token(tok, context))

    if len(flat) % 2 != 0:
        raise ValueError(f"XY data in {context} has odd number of numeric tokens ({len(flat)}).")
    arr = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
    x = arr[:, 0]
    y = arr[:, 1]
    _validate_x_grid(x, context)
    return PatternData(
        x=x,
        y=y,
        sigma=None,
        x_unit="2theta",
        format_name="xy",
    )


def _parse_xye_text(text: str, fmt: str | None, context: str) -> PatternData:
    clean = _strip_block_and_line_comments(text, line_comment_chars="'#;!")
    fast_arr = _fast_parse_numeric_table(clean, 3)
    if fast_arr is not None:
        x = fast_arr[:, 0]
        y = fast_arr[:, 1]
        sigma = fast_arr[:, 2]
        _validate_x_grid(x, context)
        x_unit = "tof" if (fmt and fmt.lower() == "tof_xye") else "2theta"
        return PatternData(
            x=x,
            y=y,
            sigma=sigma,
            x_unit=x_unit,
            format_name="xye",
        )
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty XYE diffraction data in {context}.")

    row_tokens: list[list[str]] = [ln.split() for ln in lines]
    flat_tokens = [tok for row in row_tokens for tok in row]

    if len(flat_tokens) % 3 == 0:
        flat = [_parse_float_token(tok, context) for tok in flat_tokens]
        arr = np.asarray(flat, dtype=np.float64).reshape(-1, 3)
    elif all(len(row) >= 3 for row in row_tokens):
        # Line-structured file with extra trailing columns beyond 3: ignore extra columns
        triples: list[float] = []
        for row in row_tokens:
            triples.extend(_parse_float_token(tok, context) for tok in row[:3])
        arr = np.asarray(triples, dtype=np.float64).reshape(-1, 3)
    else:
        raise ValueError(
            f"XYE data in {context} has {len(flat_tokens)} tokens (not divisible by 3)."
        )

    x = arr[:, 0]
    y = arr[:, 1]
    sigma = arr[:, 2]
    _validate_x_grid(x, context)
    x_unit = "tof" if (fmt and fmt.lower() == "tof_xye") else "2theta"
    return PatternData(
        x=x,
        y=y,
        sigma=sigma,
        x_unit=x_unit,
        format_name="xye",
    )


def _parse_xdd_ascii_text(text: str, context: str) -> PatternData:
    clean = _strip_block_comments_only(text.replace("\x00", " "))
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty XDD file {context}.")

    meta: dict[str, Any] = {}
    first_toks = lines[0].split()
    first_is_numeric = True
    try:
        for tok in first_toks:
            _parse_float_token(tok, context)
    except ValueError:
        first_is_numeric = False

    if not first_is_numeric:
        meta["comment"] = lines[0]
        data_lines = lines[1:]
    else:
        data_lines = lines

    nums: list[float] = []
    for ln in data_lines:
        for tok in ln.split():
            nums.append(_parse_float_token(tok, context))

    if len(nums) < 10:
        raise ValueError(f"XDD file {context} requires 6 header numbers plus >= 4 counts.")

    start, step, finish, counting_time, unused1, unused2 = nums[:6]
    if step <= 0.0:
        raise ValueError(f"XDD file {context} has non-positive step {step}.")

    y = np.asarray(nums[6:], dtype=np.float64)
    if y.shape[0] < 4:
        raise ValueError(f"XDD file {context} has fewer than 4 counts ({y.shape[0]}).")

    expected_n = int(round((finish - start) / step)) + 1
    if expected_n >= 4 and y.shape[0] < expected_n:
        raise ValueError(
            f"Truncated XDD counts in {context}: expected {expected_n}, found {y.shape[0]}."
        )

    x = start + np.arange(y.shape[0], dtype=np.float64) * step
    _validate_x_grid(x, context)

    wavelength: float | None = None
    if 0.05 < unused2 < 10.0 and not (abs(unused1 - 1.0) < 1e-12 and abs(unused2 - 1.0) < 1e-12):
        wavelength = float(unused2)

    meta.update(
        {
            "start": start,
            "step": step,
            "finish": finish,
            "counting_time": counting_time,
            "unused1": unused1,
            "unused2": unused2,
        }
    )
    return PatternData(
        x=x,
        y=y,
        sigma=None,
        x_unit="2theta",
        header_meta=meta,
        wavelength=wavelength,
        format_name="xdd",
    )


def _parse_dat_text(text: str, fmt: str | None, context: str) -> PatternData:
    if fmt and fmt.lower() in ("xye", "xye_format", "tof_xye"):
        return _parse_xye_text(text, fmt=fmt, context=context)

    lines = text.replace("\x00", " ").splitlines()
    if len(lines) < 5:
        raise ValueError(f"DAT file {context} has fewer than 5 lines ({len(lines)}).")

    header_lines = [ln.strip() for ln in lines[:4]]
    hdr_joined = "\n".join(header_lines)
    is_philips = any(k in hdr_joined for k in ("SampleIdent", "DiffrType", "Anode"))

    wavelength: float | None = None
    if is_philips:
        m_wl = re.search(r"\bAlpha1\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+))", hdr_joined)
        if m_wl:
            wl_cand = float(m_wl.group(1))
            if 0.05 < wl_cand < 10.0:
                wavelength = wl_cand

    line5_toks = lines[4].split()
    if len(line5_toks) < 3:
        raise ValueError(f"DAT file {context} line 5 must begin with 'start step finish'.")

    start = _parse_float_token(line5_toks[0], context)
    step = _parse_float_token(line5_toks[1], context)
    finish = _parse_float_token(line5_toks[2], context)
    if step <= 0.0:
        raise ValueError(f"DAT file {context} has non-positive step {step}.")

    y_vals: list[float] = []
    for ln in lines[5:]:
        for tok in ln.split():
            y_vals.append(_parse_float_token(tok, context))

    if len(y_vals) < 4:
        raise ValueError(f"DAT file {context} has fewer than 4 counts ({len(y_vals)}).")

    y = np.asarray(y_vals, dtype=np.float64)
    x = start + np.arange(y.shape[0], dtype=np.float64) * step
    _validate_x_grid(x, context)

    meta: dict[str, Any] = {
        "comments": header_lines,
        "start": start,
        "step": step,
        "finish": finish,
        "line5_rest": " ".join(line5_toks[3:]),
        "philips": is_philips,
    }
    return PatternData(
        x=x,
        y=y,
        sigma=None,
        x_unit="2theta",
        header_meta=meta,
        wavelength=wavelength,
        format_name="dat",
    )


def _parse_fullprof_text(text: str, context: str) -> PatternData:
    lines = text.replace("\x00", " ").splitlines()
    idx = 0
    comments: list[str] = []
    while idx < len(lines):
        s = lines[idx].strip()
        if not s or s.startswith(("!", "#")):
            if s:
                comments.append(s)
            idx += 1
            continue
        up = s.upper()
        if up.startswith("TITLE") or up.startswith("INSTRM"):
            comments.append(s)
            idx += 1
            continue
        break

    if idx >= len(lines):
        raise ValueError(f"FullProf file {context} has no header/data lines.")

    hdr_line = lines[idx].split("!", 1)[0].split("#", 1)[0].strip()
    hdr_toks = hdr_line.split()
    if len(hdr_toks) < 3:
        raise ValueError(f"FullProf file {context} requires 'start step finish' on header line.")

    start = _parse_float_token(hdr_toks[0], context)
    step = _parse_float_token(hdr_toks[1], context)
    finish = _parse_float_token(hdr_toks[2], context)
    if step <= 0.0:
        raise ValueError(f"FullProf file {context} has non-positive step {step}.")

    y_vals: list[float] = []
    for ln in lines[idx + 1 :]:
        clean_ln = ln.split("!", 1)[0].split("#", 1)[0].strip()
        if not clean_ln:
            continue
        for tok in clean_ln.split():
            y_vals.append(_parse_float_token(tok, context))

    if len(y_vals) < 4:
        raise ValueError(f"FullProf file {context} has fewer than 4 counts ({len(y_vals)}).")

    y = np.asarray(y_vals, dtype=np.float64)
    x = start + np.arange(y.shape[0], dtype=np.float64) * step
    _validate_x_grid(x, context)
    return PatternData(
        x=x,
        y=y,
        sigma=None,
        x_unit="2theta",
        header_meta={"start": start, "step": step, "finish": finish, "comments": comments},
        format_name="fullprof",
    )


def _strip_uxd_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == ";" and not in_sq and not in_dq:
            return line[:i]
    return line


def _parse_uxd_text(text: str, range_idx: int | None, context: str) -> PatternData:
    lines = text.replace("\x00", " ").splitlines()
    cleaned_lines = [_strip_uxd_comment(ln).strip() for ln in lines]

    # Check for _x1_dx user_y format
    for i, ln in enumerate(cleaned_lines):
        if not ln:
            continue
        toks = ln.split()
        if toks[0].lower() == "_x1_dx":
            if len(toks) < 3:
                raise ValueError(f"UXD _x1_dx header in {context} requires '<x1> <dx>'.")
            x1 = _parse_float_token(toks[1], context)
            dx = _parse_float_token(toks[2], context)
            if dx <= 0.0:
                raise ValueError(f"UXD _x1_dx step must be positive, got {dx}.")
            y_vals: list[float] = []
            for data_ln in cleaned_lines[i + 1 :]:
                if not data_ln:
                    continue
                for t in data_ln.split():
                    y_vals.append(_parse_float_token(t, context))
            if len(y_vals) < 4:
                raise ValueError(f"UXD _x1_dx data in {context} has fewer than 4 points.")
            y = np.asarray(y_vals, dtype=np.float64)
            x = x1 + np.arange(y.shape[0], dtype=np.float64) * dx
            _validate_x_grid(x, context)
            return PatternData(
                x=x,
                y=y,
                sigma=None,
                x_unit="2theta",
                header_meta={"start": x1, "step": dx, "mode": "_x1_dx"},
                ranges=({"range": 1, "start": x1, "step": dx, "npts": len(y)},),
                format_name="uxd",
                selected_range=1,
            )
        break

    # Standard Bruker/Siemens UXD parser
    parsed_ranges: list[dict[str, Any]] = []
    cur_meta: dict[str, Any] = {}
    i = 0
    n = len(cleaned_lines)

    def _parse_kv(line_str: str) -> tuple[str, str]:
        if "=" in line_str:
            k, v = line_str.split("=", 1)
            return k.strip().upper(), v.strip().strip("'\"")
        parts = line_str.split(None, 1)
        return parts[0].upper(), (parts[1].strip().strip("'\"") if len(parts) > 1 else "")

    while i < n:
        ln = cleaned_lines[i]
        if not ln:
            i += 1
            continue
        if ln.startswith("_"):
            key, val = _parse_kv(ln)
            if key in ("_COUNTS", "_COUNT"):
                start = cur_meta.get("_START")
                step = cur_meta.get("_STEPSIZE", cur_meta.get("_STEP"))
                if start is None or step is None or step <= 0.0:
                    raise ValueError(f"UXD range missing valid _START/_STEPSIZE in {context}.")
                y_list: list[float] = []
                i += 1
                while i < n:
                    dln = cleaned_lines[i]
                    if dln.startswith("_"):
                        break
                    if dln:
                        for t in dln.split():
                            y_list.append(_parse_float_token(t, context))
                    i += 1
                if len(y_list) < 4:
                    raise ValueError(f"UXD _COUNTS block in {context} has < 4 points.")
                y_arr = np.asarray(y_list, dtype=np.float64)
                x_arr = float(start) + np.arange(y_arr.shape[0], dtype=np.float64) * float(step)
                _validate_x_grid(x_arr, context)
                parsed_ranges.append(
                    {
                        "x": x_arr,
                        "y": y_arr,
                        "sigma": None,
                        "meta": dict(cur_meta),
                        "wavelength": cur_meta.get("_WL1"),
                    }
                )
                continue

            if key in ("_2THETACOUNTS", "_2THETACOUNT", "_XY"):
                pairs: list[tuple[float, float]] = []
                i += 1
                while i < n:
                    dln = cleaned_lines[i]
                    if dln.startswith("_"):
                        break
                    if dln:
                        toks = dln.split()
                        if len(toks) < 2:
                            raise ValueError(f"UXD {key} row needs at least 2 columns in {context}.")
                        xv = _parse_float_token(toks[0], context)
                        yv = _parse_float_token(toks[1], context)
                        pairs.append((xv, yv))
                    i += 1
                if len(pairs) < 4:
                    raise ValueError(f"UXD {key} block in {context} has < 4 points.")
                arr = np.asarray(pairs, dtype=np.float64)
                x_arr = arr[:, 0]
                y_arr = arr[:, 1]
                _validate_x_grid(x_arr, context)
                parsed_ranges.append(
                    {
                        "x": x_arr,
                        "y": y_arr,
                        "sigma": None,
                        "meta": dict(cur_meta),
                        "wavelength": cur_meta.get("_WL1"),
                    }
                )
                continue

            if key == "_RANGE" and parsed_ranges:
                inherited = {
                    k: cur_meta[k]
                    for k in ("_WL1", "_WL2", "_ANODE")
                    if k in cur_meta
                }
                cur_meta = {**inherited, "_RANGE": val}
            else:
                if key in ("_START", "_STEPSIZE", "_STEP", "_WL1", "_WL2", "_STEPTIME"):
                    try:
                        cur_meta[key] = _parse_float_token(val, context)
                    except ValueError:
                        cur_meta[key] = val
                else:
                    cur_meta[key] = val
        i += 1

    if not parsed_ranges:
        raise ValueError(f"No UXD data blocks (_COUNTS / _2THETACOUNTS / _x1_dx) found in {context}.")

    sel = 1 if range_idx is None else int(range_idx)
    if sel < 1 or sel > len(parsed_ranges):
        raise ValueError(
            f"Requested UXD range {sel} out of bounds (1..{len(parsed_ranges)}) in {context}."
        )

    chosen = parsed_ranges[sel - 1]
    wl = chosen["wavelength"]
    wl_valid = float(wl) if (isinstance(wl, (int, float)) and 0.05 < float(wl) < 10.0) else None
    range_summaries = tuple(
        {
            "range": idx + 1,
            "npts": int(r["x"].shape[0]),
            "start": float(r["x"][0]),
            "finish": float(r["x"][-1]),
            "wavelength": r["wavelength"],
        }
        for idx, r in enumerate(parsed_ranges)
    )
    return PatternData(
        x=chosen["x"],
        y=chosen["y"],
        sigma=chosen["sigma"],
        x_unit="2theta",
        header_meta=chosen["meta"],
        wavelength=wl_valid,
        ranges=range_summaries,
        format_name="uxd",
        selected_range=sel,
    )


def _parse_gsas_std_line(line: str, remaining: int) -> list[tuple[float, float]] | None:
    """Try parsing fixed-width GSAS STD line ``10(I2, F6.0)``."""
    raw = line.rstrip("\r\n")
    if not raw.strip():
        return []
    trimmed = raw.rstrip(" ")
    if len(trimmed) > 80:
        return None
    for b in range(8, len(trimmed), 8):
        if trimmed[b - 1] != " " and trimmed[b] != " ":
            t_start = b - 1
            while t_start > 0 and trimmed[t_start - 1] != " ":
                t_start -= 1
            t_end = b + 1
            while t_end < len(trimmed) and trimmed[t_end] != " ":
                t_end += 1
            crossing_tok = trimmed[t_start:t_end]
            if (
                "." in crossing_tok
                or "e" in crossing_tok.lower()
                or "d" in crossing_tok.lower()
            ):
                return None
            if not (trimmed[b - 1].isascii() and trimmed[b - 1].isdigit()):
                return None
            if (
                b + 2 >= len(trimmed)
                or not (trimmed[b].isascii() and trimmed[b].isdigit())
                or not (trimmed[b + 1].isascii() and trimmed[b + 1].isdigit())
                or trimmed[b + 2] != " "
            ):
                return None
    n_slots = (len(trimmed) + 7) // 8
    if n_slots > 10:
        return None
    padded = trimmed.ljust(n_slots * 8)
    out: list[tuple[float, float]] = []
    for slot_idx in range(n_slots):
        slot = padded[slot_idx * 8 : (slot_idx + 1) * 8]
        if not slot.strip():
            return None
        if slot[0] != " " and slot[1] == " ":
            return None
        iww_s = slot[:2].strip()
        val_s = slot[2:].strip()
        if not val_s:
            if iww_s and re.fullmatch(r"0+", iww_s):
                out.append((0.0, 1.0))
                continue
            return None
        if slot_idx < n_slots - 1 and slot != slot.rstrip():
            return None
        slot_toks = slot.split()
        if (
            len(slot_toks) == 1
            and iww_s
            and ("." in val_s or "e" in val_s.lower() or "d" in val_s.lower())
        ):
            return None
        if len(val_s) > 1 and val_s.isdigit() and val_s.startswith("0"):
            if (iww_s and len(slot_toks) == 1) or val_s != "0" * len(val_s):
                return None
        if iww_s and not re.fullmatch(r"\d+", iww_s):
            return None
        if iww_s and len(slot_toks) == 1 and slot[0] != " ":
            return None
        try:
            y_val = float(val_s)
        except ValueError:
            return None
        if not math.isfinite(y_val):
            return None
        w = int(iww_s) if iww_s else 1
        sig_val = math.sqrt(max(y_val, 1.0) / max(w, 1))
        out.append((y_val, sig_val))
    return out[: max(remaining, 0)]


def _parse_gsas_alt_float(token: str, implied_decimals: int) -> float | None:
    s = token.strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    if implied_decimals > 0 and "." not in s and "e" not in s.lower():
        val *= 10.0 ** (-implied_decimals)
    return val


def _parse_gsas_alt_line(
    line: str,
    remaining: int,
    *,
    implied_dec_ye: int = 0,
) -> list[tuple[float, float, float]] | None:
    """Try parsing fixed-width GSAS ALT line ``4(F8.0, F7.4, F5.4)``."""
    raw = line.rstrip("\r\n")
    if not raw.strip():
        return []
    trimmed = raw.rstrip(" ")
    if len(trimmed) > 80:
        return None
    n_slots = (len(trimmed) + 19) // 20
    if n_slots > 4:
        return None
    tok_spans = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", trimmed)]
    toks = [t for t, _, _ in tok_spans]
    if (
        toks
        and len(toks) % 3 == 0
        and all(_parse_gsas_alt_float(tok, 0) is not None for tok in toks)
    ):
        boundaries = [
            b
            for start in range(0, len(trimmed), 20)
            for b in (start, start + 8, start + 15)
            if 0 < b < len(trimmed)
        ]
        crossing_toks = [
            tok
            for tok, t_start, t_end in tok_spans
            if any(t_start < b < t_end for b in boundaries)
        ]
        if crossing_toks:
            if any("." in t or "e" in t.lower() or "d" in t.lower() for t in crossing_toks):
                return None
            for slot_idx in range(n_slots):
                start = slot_idx * 20
                slot = trimmed[start : start + 20]
                if not slot.strip():
                    continue
                if len(slot) < 16:
                    return None
                f_x = slot[0:8]
                f_y = slot[8:15]
                f_e = slot[15:20]
                if f_x != f_x.rstrip(" ") or f_y != f_y.rstrip(" ") or f_e != f_e.rstrip(" "):
                    return None
                if slot_idx > 0 and any(t_start < start < t_end for _, t_start, t_end in tok_spans):
                    if len(f_x) < 8 or " " in f_x:
                        return None
                if any(t_start < start + 8 < t_end for _, t_start, t_end in tok_spans):
                    if len(f_y) < 7 or " " in f_y:
                        return None
                if any(t_start < start + 15 < t_end for _, t_start, t_end in tok_spans):
                    if len(f_e) < 5 or " " in f_e:
                        return None
    out: list[tuple[float, float, float]] = []
    for slot_idx in range(n_slots):
        start = slot_idx * 20
        if start >= len(raw):
            break
        slot = raw[start : start + 20]
        if not slot.strip():
            continue
        if len(slot) < 16:
            return None
        xv = _parse_gsas_alt_float(slot[0:8], 0)
        yv = _parse_gsas_alt_float(slot[8:15], implied_dec_ye)
        ev = _parse_gsas_alt_float(slot[15:20], implied_dec_ye)
        if xv is None or yv is None or ev is None:
            return None
        out.append((xv, yv, ev))
    return out[: max(remaining, 0)]


def _parse_gsas_esd_ws_line(raw: str, context: str) -> list[float]:
    """Parse a GSAS ESD line via whitespace splitting and non-exponent sign-splitting."""
    out: list[float] = []
    for tok in raw.split():
        try:
            out.append(_parse_float_token(tok, context))
        except ValueError as exc:
            parts = [p for p in _GSAS_ESD_ABUT_SIGN_RE.split(tok) if p]
            if len(parts) < 2:
                raise
            try:
                out.extend(_parse_float_token(p, context) for p in parts)
            except ValueError as sub_exc:
                raise exc from sub_exc
    return out


def _try_gsas_esd_fixed_chunks(raw: str, context: str) -> list[float] | None:
    """Parse a strict fixed-width GSAS ESD ``10F8.x`` line if all slots satisfy Fortran 10F8.x invariants."""
    trimmed = raw.rstrip(" ")
    if not trimmed or len(trimmed) > 80:
        return None
    n_slots = (len(trimmed) + 7) // 8
    padded = trimmed.ljust(n_slots * 8)
    out: list[float] = []
    for idx in range(n_slots):
        raw_slot = trimmed[idx * 8 : (idx + 1) * 8]
        slot = padded[idx * 8 : (idx + 1) * 8]
        stripped = slot.strip()
        if not stripped:
            return None
        if idx < n_slots - 1 and slot != slot.rstrip():
            return None
        if idx == n_slots - 1 and len(raw_slot) < 8 and not raw_slot.startswith((" ", "+", "-")):
            return None
        if (
            idx > 0
            and padded[idx * 8 - 1] != " "
            and not slot.startswith((" ", "+", "-"))
            and len(slot.rstrip()) != 8
        ):
            return None
        if _GSAS_ESD_CUT_SCI_RE.match(stripped):
            return None
        try:
            out.append(_parse_float_token(stripped, context))
        except ValueError:
            return None
    return out


def _parse_gsas_text(
    text: str,
    fmt: str | None,
    range_idx: int | None,
    context: str,
) -> PatternData:
    lines = text.replace("\x00", " ").splitlines()
    if len(lines) < 3:
        raise ValueError(f"GSAS file {context} is too short.")

    legend = lines[0].strip()
    bank_indices = [idx for idx, ln in enumerate(lines) if ln.lstrip().upper().startswith("BANK ")]
    if not bank_indices:
        raise ValueError(f"No BANK records found in GSAS file {context}.")

    sel = 1 if range_idx is None else int(range_idx)
    if sel < 1 or sel > len(bank_indices):
        raise ValueError(
            f"Requested GSAS BANK {sel} out of bounds (1..{len(bank_indices)}) in {context}."
        )

    is_tof_fmt = bool(fmt and "tof" in fmt.lower())
    bank_summaries: list[dict[str, Any]] = []
    chosen_payload: tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]] | None = None

    for b_pos, line_idx in enumerate(bank_indices):
        next_idx = bank_indices[b_pos + 1] if b_pos + 1 < len(bank_indices) else len(lines)
        bank_toks = lines[line_idx].split()
        if len(bank_toks) < 7:
            raise ValueError(f"Malformed GSAS BANK header at line {line_idx + 1} in {context}.")

        bank_num = int(bank_toks[1])
        npts = int(bank_toks[2])
        nrec = int(bank_toks[3])
        btype = bank_toks[4].upper()
        bcoef1 = _parse_float_token(bank_toks[5], context)
        bcoef2 = _parse_float_token(bank_toks[6], context)
        fmode = bank_toks[9].upper() if len(bank_toks) >= 10 else ""
        if not fmode:
            if btype == "CONST":
                fmode = "STD"
            elif btype in ("RALF", "ALT"):
                fmode = "ALT"

        bank_summaries.append(
            {
                "bank": bank_num,
                "npts": npts,
                "nrec": nrec,
                "btype": btype,
                "fmode": fmode,
            }
        )

        if b_pos + 1 != sel:
            continue

        data_lines = lines[line_idx + 1 : next_idx]
        if npts < 4:
            raise ValueError(f"GSAS BANK {bank_num} has < 4 points ({npts}) in {context}.")

        if fmode == "STD" and btype in ("CONST", "RALF", "ALT"):
            div = 32.0 if btype == "RALF" else (1.0 if is_tof_fmt else 100.0)
            xmin = bcoef1 / div
            step = bcoef2 / div
            if step <= 0.0:
                raise ValueError(f"GSAS {btype}/STD bank {bank_num} has non-positive step {step}.")
            ys_fixed: list[float] = []
            sigs_fixed: list[float] = []
            use_free = False
            for dln in data_lines:
                if len(ys_fixed) >= npts:
                    break
                if not dln.strip():
                    continue
                fixed = _parse_gsas_std_line(dln, npts - len(ys_fixed))
                if fixed is None:
                    use_free = True
                    break
                for yv, sv in fixed:
                    ys_fixed.append(yv)
                    sigs_fixed.append(sv)
            if not use_free:
                ys = ys_fixed
                sigs = sigs_fixed
            else:
                ys = []
                sigs = []
                for dln in data_lines:
                    if len(ys) >= npts:
                        break
                    if not dln.strip():
                        continue
                    for tok in dln.split():
                        if len(ys) >= npts:
                            break
                        yv = _parse_float_token(tok, context)
                        ys.append(yv)
                        sigs.append(math.sqrt(max(yv, 1.0)))
            if len(ys) < npts:
                raise ValueError(f"Truncated GSAS STD data: expected {npts}, got {len(ys)} in {context}.")
            y_arr = np.asarray(ys[:npts], dtype=np.float64)
            sig_arr = np.asarray(sigs[:npts], dtype=np.float64)
            x_arr = xmin + np.arange(npts, dtype=np.float64) * step
            x_unit = "tof" if (btype == "RALF" or is_tof_fmt) else "2theta"
            _validate_x_grid(x_arr, context)
            chosen_payload = (
                x_arr,
                y_arr,
                sig_arr,
                x_unit,
                {
                    "legend": legend,
                    "bank": bank_num,
                    "btype": btype,
                    "fmode": "STD",
                    "div": div,
                },
            )

        elif fmode == "ESD" and btype in ("CONST", "RALF", "ALT"):
            div = 32.0 if btype == "RALF" else (1.0 if is_tof_fmt else 100.0)
            xmin = bcoef1 / div
            step = bcoef2 / div
            if step <= 0.0:
                raise ValueError(f"GSAS ESD bank {bank_num} has non-positive step {step}.")
            raw_lines = [dln.rstrip("\r\n") for dln in data_lines if dln.strip()]
            ws_rows: list[list[float] | None] = []
            ws_errors: list[ValueError | None] = []
            for raw in raw_lines:
                try:
                    ws_rows.append(_parse_gsas_esd_ws_line(raw, context))
                    ws_errors.append(None)
                except ValueError as exc:
                    ws_rows.append(None)
                    ws_errors.append(exc)

            expected_vals = 2 * npts
            vals: list[float] = []
            for idx, raw in enumerate(raw_lines):
                if len(vals) >= expected_vals:
                    break
                w_row = ws_rows[idx]
                if w_row is None:
                    f_row = _try_gsas_esd_fixed_chunks(raw, context)
                    if f_row is not None:
                        vals.extend(f_row)
                    else:
                        err = ws_errors[idx]
                        assert err is not None
                        raise err
                    continue
                toks = raw.split()
                if any(len(t) > 8 for t in toks):
                    f_row = _try_gsas_esd_fixed_chunks(raw, context)
                    if f_row is not None and len(f_row) == 10 and len(f_row) > len(w_row):
                        vals.extend(f_row)
                        continue
                vals.extend(w_row)

            if len(vals) < expected_vals:
                raise ValueError(f"Truncated GSAS ESD data in {context}.")
            arr = np.asarray(vals[:expected_vals], dtype=np.float64).reshape(-1, 2)
            y_arr = arr[:, 0]
            sig_arr = arr[:, 1]
            x_arr = xmin + np.arange(npts, dtype=np.float64) * step
            x_unit = "tof" if (btype == "RALF" or is_tof_fmt) else "2theta"
            _validate_x_grid(x_arr, context)
            chosen_payload = (
                x_arr,
                y_arr,
                sig_arr,
                x_unit,
                {"legend": legend, "bank": bank_num, "btype": btype, "fmode": "ESD", "div": div},
            )

        elif fmode == "FXYE" and btype in ("CONST", "RALF", "ALT"):
            triples: list[float] = []
            for dln in data_lines:
                if not dln.strip():
                    continue
                for tok in dln.split():
                    triples.append(_parse_float_token(tok, context))
            if len(triples) < 3 * npts:
                raise ValueError(f"Truncated GSAS FXYE data in {context}.")
            arr = np.asarray(triples[: 3 * npts], dtype=np.float64).reshape(-1, 3)
            div = 32.0 if btype == "RALF" else (1.0 if is_tof_fmt else 100.0)
            if bcoef1 > 0.0 and abs(arr[0, 0] - bcoef1 / div) <= 0.05 * max(1.0, abs(bcoef1 / div)):
                x_arr = arr[:, 0]
            else:
                x_arr = arr[:, 0] / div
            y_arr = arr[:, 1]
            sig_arr = arr[:, 2]
            x_unit = "tof" if (btype == "RALF" or is_tof_fmt) else "2theta"
            _validate_x_grid(x_arr, context)
            chosen_payload = (
                x_arr,
                y_arr,
                sig_arr,
                x_unit,
                {"legend": legend, "bank": bank_num, "btype": btype, "fmode": "FXYE", "div": div},
            )

        elif fmode == "ALT" and btype in ("RALF", "ALT", "CONST"):
            bank_uses_implied = False
            if btype == "RALF":
                has_explicit_ye_dec = False
                scan_pts = 0
                for dln in data_lines:
                    if scan_pts >= npts:
                        break
                    if not dln.strip():
                        continue
                    fixed_probe = _parse_gsas_alt_line(
                        dln,
                        npts - scan_pts,
                        implied_dec_ye=4,
                    )
                    if fixed_probe is not None:
                        if fixed_probe:
                            raw_ln = dln.rstrip("\r\n")
                            checked_slots = 0
                            for slot_idx in range(min(4, (len(raw_ln) + 19) // 20)):
                                slot = raw_ln[slot_idx * 20 : (slot_idx + 1) * 20]
                                if not slot.strip():
                                    continue
                                slot_ye = slot[8:20]
                                if "." in slot_ye or "e" in slot_ye.lower():
                                    has_explicit_ye_dec = True
                                    break
                                checked_slots += 1
                                if checked_slots >= len(fixed_probe):
                                    break
                        scan_pts += len(fixed_probe)
                    else:
                        toks = dln.split()
                        for k in range(0, len(toks) - 2, 3):
                            if scan_pts >= npts:
                                break
                            if (
                                "." in toks[k + 1]
                                or "e" in toks[k + 1].lower()
                                or "." in toks[k + 2]
                                or "e" in toks[k + 2].lower()
                            ):
                                has_explicit_ye_dec = True
                                break
                            scan_pts += 1
                    if has_explicit_ye_dec:
                        break
                bank_uses_implied = not has_explicit_ye_dec
            implied_dec = 4 if (btype == "RALF" and bank_uses_implied) else 0
            raw_pts: list[tuple[float, float, float]] = []
            for dln in data_lines:
                if len(raw_pts) >= npts:
                    break
                if not dln.strip():
                    continue
                fixed_alt = _parse_gsas_alt_line(
                    dln,
                    npts - len(raw_pts),
                    implied_dec_ye=implied_dec,
                )
                if fixed_alt is not None:
                    raw_pts.extend(fixed_alt)
                else:
                    toks = dln.split()
                    if len(toks) % 3 != 0:
                        raise ValueError(f"Malformed GSAS ALT line in {context}: {dln!r}")
                    for k in range(0, len(toks), 3):
                        if len(raw_pts) >= npts:
                            break
                        xv = _parse_gsas_alt_float(toks[k], 0)
                        yv = _parse_gsas_alt_float(toks[k + 1], implied_dec)
                        ev = _parse_gsas_alt_float(toks[k + 2], implied_dec)
                        if xv is None:
                            raise ValueError(f"Non-numeric token {toks[k]!r} in {context}.")
                        if yv is None:
                            raise ValueError(f"Non-numeric token {toks[k + 1]!r} in {context}.")
                        if ev is None:
                            raise ValueError(f"Non-numeric token {toks[k + 2]!r} in {context}.")
                        raw_pts.append((xv, yv, ev))
            if len(raw_pts) < npts:
                raise ValueError(f"Truncated GSAS ALT data: expected {npts}, got {len(raw_pts)} in {context}.")
            arr = np.asarray(raw_pts[:npts], dtype=np.float64)
            if btype == "RALF":
                x_arr = arr[:, 0] / 32.0
                divs = np.empty(npts, dtype=np.float64)
                divs[:-1] = np.diff(x_arr)
                divs[-1] = divs[-2]
                if np.any(divs <= 0.0):
                    raise ValueError(f"Non-ascending GSAS RALF x-axis in {context}.")
                y_arr = 1000.0 * arr[:, 1] / divs
                sig_arr = 1000.0 * arr[:, 2] / divs
                x_unit = "tof"
            else:
                # BTYPE == "ALT" (CW centidegrees or TOF) or CONST+ALT
                div = 1.0 if is_tof_fmt else 100.0
                x_arr = arr[:, 0] / div
                y_arr = arr[:, 1]
                sig_arr = arr[:, 2]
                x_unit = "tof" if is_tof_fmt else "2theta"
            _validate_x_grid(x_arr, context)
            chosen_payload = (
                x_arr,
                y_arr,
                sig_arr,
                x_unit,
                {"legend": legend, "bank": bank_num, "btype": btype, "fmode": "ALT"},
            )
        else:
            raise ValueError(f"Unsupported GSAS BANK format {btype!r}/{fmode!r} in {context}.")

    assert chosen_payload is not None
    x_arr, y_arr, sig_arr, x_unit, meta = chosen_payload
    return PatternData(
        x=x_arr,
        y=y_arr,
        sigma=sig_arr,
        x_unit=x_unit,
        header_meta=meta,
        ranges=tuple(bank_summaries),
        format_name="gsas",
        selected_range=sel,
    )


def _read_raw_binary_all(buf: bytes, context: str) -> dict[int, PatternData]:
    """Parse all ranges of a Bruker .raw binary buffer in a single pass."""
    if len(buf) < 16:
        raise ValueError(f"Corrupt or truncated Bruker .raw file {context} ({len(buf)} bytes).")
    if buf[:4] == b"RAW ":
        return {1: _read_raw_binary(buf, range_idx=1, context=context)}
    if buf[:8] == b"RAW1.01\x00":
        if len(buf) < 712:
            raise ValueError(f"Truncated RAW1.01 global header in {context}.")
        file_status, n_ranges = struct.unpack_from("<II", buf, 0x08)
        if n_ranges < 1:
            raise ValueError(f"RAW1.01 {context} has 0 ranges.")
        cur = 712
        ranges_meta_v3: list[dict[str, Any]] = []
        items_v3: list[tuple[int, np.ndarray, np.ndarray, float | None, dict[str, Any]]] = []
        for r_i in range(1, n_ranges + 1):
            if cur + 304 > len(buf):
                raise ValueError(f"Truncated RAW1.01 range {r_i} header in {context}.")
            hdr_len, n_pts = struct.unpack_from("<II", buf, cur)
            theta_start, start_2th = struct.unpack_from("<dd", buf, cur + 0x08)
            (step_size,) = struct.unpack_from("<d", buf, cur + 0xB0)
            (step_time,) = struct.unpack_from("<f", buf, cur + 0xC0)
            (wl_raw,) = struct.unpack_from("<d", buf, cur + 0xF0)
            datum_bytes, supp_len = struct.unpack_from("<II", buf, cur + 0xFC)
            if datum_bytes not in (4, 8):
                raise ValueError(f"Unsupported RAW1.01 datum_bytes={datum_bytes} in {context}.")
            if n_pts < 4 or step_size <= 0.0:
                raise ValueError(f"Invalid RAW1.01 range {r_i} in {context}: n_pts={n_pts}, step={step_size}.")
            data_off = cur + hdr_len + supp_len
            need = data_off + n_pts * datum_bytes
            if len(buf) < need:
                raise ValueError(f"Truncated RAW1.01 range {r_i} data in {context}.")
            wl_valid = float(wl_raw) if (math.isfinite(wl_raw) and 0.05 < wl_raw < 10.0) else None
            ranges_meta_v3.append(
                {
                    "range": r_i,
                    "npts": n_pts,
                    "start": float(start_2th),
                    "step": float(step_size),
                    "wavelength": wl_valid,
                    "supp_len": supp_len,
                }
            )
            dtype_str = "<f4" if datum_bytes == 4 else "<f8"
            y = np.frombuffer(buf, dtype=dtype_str, count=n_pts, offset=data_off).astype(np.float64)
            x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
            _validate_x_grid(x, context)
            items_v3.append(
                (
                    r_i,
                    x,
                    y,
                    wl_valid,
                    {
                        "version": "RAW1.01",
                        "file_status": file_status,
                        "hdr_len": hdr_len,
                        "supp_len": supp_len,
                        "theta_start": float(theta_start),
                        "step_time": float(step_time),
                        "step": float(step_size),
                    },
                )
            )
            cur = need
        rmeta_v3_t = tuple(ranges_meta_v3)
        return {
            r_i: PatternData(
                x=x,
                y=y,
                sigma=None,
                x_unit="2theta",
                header_meta=meta,
                wavelength=wl_v,
                ranges=rmeta_v3_t,
                format_name="raw_v3",
                selected_range=r_i,
            )
            for r_i, x, y, wl_v, meta in items_v3
        }
    if buf[:8] == b"RAW4.00\x00":
        if len(buf) < 0x3D:
            raise ValueError(f"Truncated RAW4.00 global header in {context}.")
        (file_status,) = struct.unpack_from("<I", buf, 0x08)
        (n_ranges,) = struct.unpack_from("<I", buf, 0x28)
        (var_hdr_size,) = struct.unpack_from("<I", buf, 0x38)
        if n_ranges < 1:
            raise ValueError(f"RAW4.00 {context} has 0 ranges.")
        end_hdr = 0x3D + var_hdr_size
        if len(buf) < end_hdr:
            raise ValueError(f"Truncated RAW4.00 variable file header in {context}.")
        file_wl: float | None = None
        pos = 0x3D
        while pos + 8 <= end_hdr:
            rtype, rlen = struct.unpack_from("<II", buf, pos)
            if rlen < 8 or pos + rlen > end_hdr:
                break
            if rtype == 30 and rlen >= 0x60:
                lam_k, lam1, _lam2 = struct.unpack_from("<ddd", buf, pos + 0x48)
                for cand in (lam1, lam_k):
                    if math.isfinite(cand) and 0.05 < cand < 10.0:
                        file_wl = float(cand)
                        break
            pos += rlen
        cur = end_hdr
        ranges_meta: list[dict[str, Any]] = []
        items: list[tuple[int, np.ndarray, np.ndarray, float | None, dict[str, Any]]] = []
        for r_i in range(1, n_ranges + 1):
            if cur + 160 > len(buf):
                raise ValueError(f"Truncated RAW4.00 range {r_i} header in {context}.")
            (completed_steps,) = struct.unpack_from("<I", buf, cur + 0x04)
            (planned_steps,) = struct.unpack_from("<I", buf, cur + 0x40)
            start_2th, step_size = struct.unpack_from("<dd", buf, cur + 0x48)
            (actual_steps,) = struct.unpack_from("<I", buf, cur + 0x58)
            (step_time,) = struct.unpack_from("<f", buf, cur + 0x5C)
            (lam1_range,) = struct.unpack_from("<d", buf, cur + 0x70)
            datum_bytes, supp_len = struct.unpack_from("<II", buf, cur + 0x88)
            n_pts = actual_steps if actual_steps > 0 else planned_steps
            if datum_bytes not in (4, 8):
                raise ValueError(f"Unsupported RAW4.00 datum_bytes={datum_bytes} in {context}.")
            if n_pts < 4 or step_size <= 0.0:
                raise ValueError(f"Invalid RAW4.00 range {r_i} in {context}: n_pts={n_pts}, step={step_size}.")
            data_off = cur + 160 + supp_len
            need = data_off + n_pts * datum_bytes
            if len(buf) < need:
                raise ValueError(f"Truncated RAW4.00 range {r_i} data in {context}.")
            wl_valid = (
                float(lam1_range)
                if (math.isfinite(lam1_range) and 0.05 < lam1_range < 10.0)
                else file_wl
            )
            ranges_meta.append(
                {
                    "range": r_i,
                    "npts": n_pts,
                    "planned_steps": planned_steps,
                    "completed_steps": completed_steps,
                    "start": float(start_2th),
                    "step": float(step_size),
                    "wavelength": wl_valid,
                }
            )
            dtype_str = "<f4" if datum_bytes == 4 else "<f8"
            y = np.frombuffer(buf, dtype=dtype_str, count=n_pts, offset=data_off).astype(np.float64)
            x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
            _validate_x_grid(x, context)
            items.append(
                (
                    r_i,
                    x,
                    y,
                    wl_valid,
                    {
                        "version": "RAW4.00",
                        "file_status": file_status,
                        "planned_steps": planned_steps,
                        "actual_steps": actual_steps,
                        "supp_len": supp_len,
                        "step_time": float(step_time),
                        "step": float(step_size),
                    },
                )
            )
            cur = need
        rmeta_t = tuple(ranges_meta)
        return {
            r_i: PatternData(
                x=x,
                y=y,
                sigma=None,
                x_unit="2theta",
                header_meta=meta,
                wavelength=wl_v,
                ranges=rmeta_t,
                format_name="raw_v4",
                selected_range=r_i,
            )
            for r_i, x, y, wl_v, meta in items
        }
    # V2 / V3 fallback
    first = _read_raw_binary(buf, range_idx=1, context=context)
    out: dict[int, PatternData] = {1: first}
    for r_i in range(2, len(first.ranges) + 1):
        out[r_i] = _read_raw_binary(buf, range_idx=r_i, context=context)
    return out


def _read_raw_binary(buf: bytes, range_idx: int | None, context: str) -> PatternData:
    if len(buf) < 16:
        raise ValueError(f"Corrupt or truncated Bruker .raw file {context} ({len(buf)} bytes).")

    magic4 = buf[:4]
    magic8 = buf[:8]
    sel = 1 if range_idx is None else int(range_idx)

    # DIFFRAC AT V1: b"RAW "
    if magic4 == b"RAW ":
        if sel != 1:
            raise ValueError(f"RAW V1 {context} has only 1 range, requested range {sel}.")
        if len(buf) < 0x9C:
            raise ValueError(f"Truncated RAW V1 header in {context}.")
        (n_pts,) = struct.unpack_from("<I", buf, 0x04)
        (step_time, step_size) = struct.unpack_from("<ff", buf, 0x08)
        (start_2th,) = struct.unpack_from("<f", buf, 0x18)
        if n_pts < 4 or step_size <= 0.0:
            raise ValueError(f"Invalid RAW V1 range parameters in {context}: n_pts={n_pts}, step={step_size}.")
        data_off = 0x9C
        need = data_off + 4 * n_pts
        if len(buf) < need:
            raise ValueError(f"Truncated RAW V1 data in {context}: need {need}, got {len(buf)}.")
        y = np.frombuffer(buf, dtype="<f4", count=n_pts, offset=data_off).astype(np.float64)
        x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
        _validate_x_grid(x, context)
        return PatternData(
            x=x,
            y=y,
            sigma=None,
            x_unit="2theta",
            header_meta={"version": "RAW1", "step_time": float(step_time), "step": float(step_size)},
            ranges=({"range": 1, "npts": n_pts, "start": float(start_2th), "step": float(step_size)},),
            format_name="raw_v1",
            selected_range=1,
        )

    # DIFFRAC AT V2: b"RAW2"
    if magic4 == b"RAW2":
        if len(buf) < 0x100:
            raise ValueError(f"Truncated RAW V2 header in {context}.")
        (n_ranges,) = struct.unpack_from("<H", buf, 0x04)
        if n_ranges < 1:
            raise ValueError(f"RAW V2 {context} has 0 ranges.")
        if sel < 1 or sel > n_ranges:
            raise ValueError(f"RAW V2 range {sel} out of bounds (1..{n_ranges}) in {context}.")
        cur = 0x100
        ranges_meta: list[dict[str, Any]] = []
        chosen: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None
        for r_i in range(1, n_ranges + 1):
            if cur + 28 > len(buf):
                raise ValueError(f"Truncated RAW V2 range {r_i} header in {context}.")
            hdr_len, n_pts = struct.unpack_from("<HH", buf, cur)
            step_time, step_size, start_2th, start_th = struct.unpack_from("<4f", buf, cur + 0x08)
            if hdr_len < 24 or n_pts < 4 or step_size <= 0.0:
                raise ValueError(
                    f"Invalid RAW V2 range {r_i} in {context}: hdr_len={hdr_len}, n_pts={n_pts}, step={step_size}."
                )
            data_off = cur + hdr_len
            need = data_off + 4 * n_pts
            if len(buf) < need:
                raise ValueError(f"Truncated RAW V2 range {r_i} data in {context}.")
            ranges_meta.append(
                {
                    "range": r_i,
                    "npts": n_pts,
                    "start": float(start_2th),
                    "step": float(step_size),
                    "hdr_len": hdr_len,
                }
            )
            if r_i == sel:
                y = np.frombuffer(buf, dtype="<f4", count=n_pts, offset=data_off).astype(np.float64)
                x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
                _validate_x_grid(x, context)
                chosen = (
                    x,
                    y,
                    {
                        "version": "RAW2",
                        "hdr_len": hdr_len,
                        "step_time": float(step_time),
                        "step": float(step_size),
                        "start_theta": float(start_th),
                    },
                )
            cur = need
        assert chosen is not None
        return PatternData(
            x=chosen[0],
            y=chosen[1],
            sigma=None,
            x_unit="2theta",
            header_meta=chosen[2],
            ranges=tuple(ranges_meta),
            format_name="raw_v2",
            selected_range=sel,
        )

    # DIFFRACplus V3: b"RAW1.01\x00"
    if magic8 == b"RAW1.01\x00":
        if len(buf) < 712:
            raise ValueError(f"Truncated RAW1.01 global header in {context}.")
        file_status, n_ranges = struct.unpack_from("<II", buf, 0x08)
        if n_ranges < 1:
            raise ValueError(f"RAW1.01 {context} has 0 ranges.")
        if sel < 1 or sel > n_ranges:
            raise ValueError(f"RAW1.01 range {sel} out of bounds (1..{n_ranges}) in {context}.")
        cur = 712
        ranges_meta = []
        chosen_v3: tuple[np.ndarray, np.ndarray, float | None, dict[str, Any]] | None = None
        for r_i in range(1, n_ranges + 1):
            if cur + 304 > len(buf):
                raise ValueError(f"Truncated RAW1.01 range {r_i} header in {context}.")
            hdr_len, n_pts = struct.unpack_from("<II", buf, cur)
            theta_start, start_2th = struct.unpack_from("<dd", buf, cur + 0x08)
            (step_size,) = struct.unpack_from("<d", buf, cur + 0xB0)
            (step_time,) = struct.unpack_from("<f", buf, cur + 0xC0)
            (wl_raw,) = struct.unpack_from("<d", buf, cur + 0xF0)
            datum_bytes, supp_len = struct.unpack_from("<II", buf, cur + 0xFC)
            if datum_bytes not in (4, 8):
                raise ValueError(f"Unsupported RAW1.01 datum_bytes={datum_bytes} in {context}.")
            if n_pts < 4 or step_size <= 0.0:
                raise ValueError(f"Invalid RAW1.01 range {r_i} in {context}: n_pts={n_pts}, step={step_size}.")
            data_off = cur + hdr_len + supp_len
            need = data_off + n_pts * datum_bytes
            if len(buf) < need:
                raise ValueError(f"Truncated RAW1.01 range {r_i} data in {context}.")
            wl_valid = float(wl_raw) if (math.isfinite(wl_raw) and 0.05 < wl_raw < 10.0) else None
            ranges_meta.append(
                {
                    "range": r_i,
                    "npts": n_pts,
                    "start": float(start_2th),
                    "step": float(step_size),
                    "wavelength": wl_valid,
                    "supp_len": supp_len,
                }
            )
            if r_i == sel:
                dtype_str = "<f4" if datum_bytes == 4 else "<f8"
                y = np.frombuffer(buf, dtype=dtype_str, count=n_pts, offset=data_off).astype(np.float64)
                x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
                _validate_x_grid(x, context)
                chosen_v3 = (
                    x,
                    y,
                    wl_valid,
                    {
                        "version": "RAW1.01",
                        "file_status": file_status,
                        "hdr_len": hdr_len,
                        "supp_len": supp_len,
                        "theta_start": float(theta_start),
                        "step_time": float(step_time),
                        "step": float(step_size),
                    },
                )
            cur = need
        assert chosen_v3 is not None
        return PatternData(
            x=chosen_v3[0],
            y=chosen_v3[1],
            sigma=None,
            x_unit="2theta",
            header_meta=chosen_v3[3],
            wavelength=chosen_v3[2],
            ranges=tuple(ranges_meta),
            format_name="raw_v3",
            selected_range=sel,
        )

    # DIFFRAC.EVA / Commander V4: b"RAW4.00\x00"
    if magic8 == b"RAW4.00\x00":
        if len(buf) < 0x3D:
            raise ValueError(f"Truncated RAW4.00 global header in {context}.")
        (file_status,) = struct.unpack_from("<I", buf, 0x08)
        (n_ranges,) = struct.unpack_from("<I", buf, 0x28)
        (var_hdr_size,) = struct.unpack_from("<I", buf, 0x38)
        if n_ranges < 1:
            raise ValueError(f"RAW4.00 {context} has 0 ranges.")
        if sel < 1 or sel > n_ranges:
            raise ValueError(f"RAW4.00 range {sel} out of bounds (1..{n_ranges}) in {context}.")

        end_hdr = 0x3D + var_hdr_size
        if len(buf) < end_hdr:
            raise ValueError(f"Truncated RAW4.00 variable file header in {context}.")

        file_wl: float | None = None
        pos = 0x3D
        while pos + 8 <= end_hdr:
            rtype, rlen = struct.unpack_from("<II", buf, pos)
            if rlen < 8 or pos + rlen > end_hdr:
                break
            if rtype == 30 and rlen >= 0x60:
                lam_k, lam1, _lam2 = struct.unpack_from("<ddd", buf, pos + 0x48)
                for cand in (lam1, lam_k):
                    if math.isfinite(cand) and 0.05 < cand < 10.0:
                        file_wl = float(cand)
                        break
            pos += rlen

        cur = end_hdr
        ranges_meta = []
        chosen_v4: tuple[np.ndarray, np.ndarray, float | None, dict[str, Any]] | None = None
        for r_i in range(1, n_ranges + 1):
            if cur + 160 > len(buf):
                raise ValueError(f"Truncated RAW4.00 range {r_i} header in {context}.")
            (completed_steps,) = struct.unpack_from("<I", buf, cur + 0x04)
            (planned_steps,) = struct.unpack_from("<I", buf, cur + 0x40)
            start_2th, step_size = struct.unpack_from("<dd", buf, cur + 0x48)
            (actual_steps,) = struct.unpack_from("<I", buf, cur + 0x58)
            (step_time,) = struct.unpack_from("<f", buf, cur + 0x5C)
            (lam1_range,) = struct.unpack_from("<d", buf, cur + 0x70)
            datum_bytes, supp_len = struct.unpack_from("<II", buf, cur + 0x88)

            n_pts = actual_steps if actual_steps > 0 else planned_steps
            if datum_bytes not in (4, 8):
                raise ValueError(f"Unsupported RAW4.00 datum_bytes={datum_bytes} in {context}.")
            if n_pts < 4 or step_size <= 0.0:
                raise ValueError(f"Invalid RAW4.00 range {r_i} in {context}: n_pts={n_pts}, step={step_size}.")

            data_off = cur + 160 + supp_len
            need = data_off + n_pts * datum_bytes
            if len(buf) < need:
                raise ValueError(f"Truncated RAW4.00 range {r_i} data in {context}.")

            wl_valid = (
                float(lam1_range)
                if (math.isfinite(lam1_range) and 0.05 < lam1_range < 10.0)
                else file_wl
            )
            ranges_meta.append(
                {
                    "range": r_i,
                    "npts": n_pts,
                    "planned_steps": planned_steps,
                    "completed_steps": completed_steps,
                    "start": float(start_2th),
                    "step": float(step_size),
                    "wavelength": wl_valid,
                }
            )
            if r_i == sel:
                dtype_str = "<f4" if datum_bytes == 4 else "<f8"
                y = np.frombuffer(buf, dtype=dtype_str, count=n_pts, offset=data_off).astype(np.float64)
                x = float(start_2th) + np.arange(n_pts, dtype=np.float64) * float(step_size)
                _validate_x_grid(x, context)
                chosen_v4 = (
                    x,
                    y,
                    wl_valid,
                    {
                        "version": "RAW4.00",
                        "file_status": file_status,
                        "planned_steps": planned_steps,
                        "actual_steps": actual_steps,
                        "supp_len": supp_len,
                        "step_time": float(step_time),
                        "step": float(step_size),
                    },
                )
            cur = need
        assert chosen_v4 is not None
        return PatternData(
            x=chosen_v4[0],
            y=chosen_v4[1],
            sigma=None,
            x_unit="2theta",
            header_meta=chosen_v4[3],
            wavelength=chosen_v4[2],
            ranges=tuple(ranges_meta),
            format_name="raw_v4",
            selected_range=sel,
        )

    raise ValueError(f"Unrecognized Bruker .raw magic header {magic8!r} in {context}.")


def read_xdd(
    path: Path | str,
    fmt: str | None = None,
    range_idx: int | None = None,
) -> PatternData:
    """Read a powder diffraction file into ``PatternData``.

    Supports ``.xy``, ``.xye`` (``xye_format`` / ``tof_xye``), ``.xdd`` / ``.cal`` / ``.sst``,
    ``.dat`` (LHPM/RIET7/CSRIET and Philips ASCII, or XYE when ``fmt="xye"``),
    Bruker ``.raw`` (V1/V2/V3/V4 binary with 1-based ``range_idx``), ``.uxd``,
    GSAS (``gsas`` / ``gsas_format`` / ``tof_gsas`` / ``.gsa``), and FullProf (``fullprof``).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Diffraction data file not found: {p}")

    fmt_norm = fmt.strip().lower() if fmt is not None else None
    ext = p.suffix.lower()

    if fmt_norm in ("raw", "raw_v1", "raw_v2", "raw_v3", "raw_v4") or ext == ".raw":
        return _read_raw_binary(p.read_bytes(), range_idx=range_idx, context=str(p))

    text = _decode_bytes(p.read_bytes())

    if fmt_norm in ("xye", "xye_format", "tof_xye"):
        return _parse_xye_text(text, fmt=fmt_norm, context=str(p))
    if fmt_norm in ("xy", "xy_format"):
        return _parse_xy_text(text, fmt=fmt_norm, context=str(p))
    if fmt_norm in ("gsas", "gsas_format", "tof_gsas"):
        return _parse_gsas_text(text, fmt=fmt_norm, range_idx=range_idx, context=str(p))
    if fmt_norm in ("fullprof", "fullprof_format"):
        return _parse_fullprof_text(text, context=str(p))
    if fmt_norm in ("xdd", "cal", "sst"):
        return _parse_xdd_ascii_text(text, context=str(p))
    if fmt_norm == "dat":
        return _parse_dat_text(text, fmt=fmt_norm, context=str(p))
    if fmt_norm == "uxd":
        return _parse_uxd_text(text, range_idx=range_idx, context=str(p))
    if fmt_norm is not None:
        raise ValueError(f"Unsupported powder diffraction format {fmt!r} for {p}.")

    # Extension-based dispatch
    if ext == ".xye":
        return _parse_xye_text(text, fmt=None, context=str(p))
    if ext == ".xy":
        return _parse_xy_text(text, fmt=None, context=str(p))
    if ext in (".xdd", ".cal", ".sst"):
        return _parse_xdd_ascii_text(text, context=str(p))
    if ext == ".dat":
        return _parse_dat_text(text, fmt=None, context=str(p))
    if ext == ".uxd":
        return _parse_uxd_text(text, range_idx=range_idx, context=str(p))
    if ext in (".gsa", ".gsas", ".fxye"):
        return _parse_gsas_text(text, fmt=None, range_idx=range_idx, context=str(p))

    # Content heuristic fallback
    if any(ln.lstrip().upper().startswith("BANK ") for ln in text.splitlines()[:30]):
        return _parse_gsas_text(text, fmt=None, range_idx=range_idx, context=str(p))
    if any(ln.lstrip().startswith(("_START", "_x1_dx", "_COUNTS")) for ln in text.splitlines()[:20]):
        return _parse_uxd_text(text, range_idx=range_idx, context=str(p))
    return _parse_xy_text(text, fmt=None, context=str(p))


def parse_inline_xdd(
    text: str,
    fmt: str | None = None,
    range_idx: int | None = None,
) -> PatternData:
    """Parse an inline ``xdd { ... }`` body into ``PatternData``."""
    _ = range_idx
    body = text.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1].strip()
    clean = _strip_block_and_line_comments(body, line_comment_chars="'#;!")
    tokens = clean.split()
    if not tokens:
        raise ValueError("Inline xdd block is empty.")

    fmt_norm = fmt.strip().lower() if fmt is not None else None
    head = tokens[0].lower()

    if head == "_xy":
        vals = [_parse_float_token(t, "inline xdd _xy") for t in tokens[1:]]
        if len(vals) % 2 != 0:
            raise ValueError("Inline xdd _xy requires even number of (x, y) values.")
        arr = np.asarray(vals, dtype=np.float64).reshape(-1, 2)
        _validate_x_grid(arr[:, 0], "inline xdd _xy")
        return PatternData(
            x=arr[:, 0],
            y=arr[:, 1],
            sigma=None,
            x_unit="2theta",
            format_name="inline_xy",
        )

    if head == "_xye":
        vals = [_parse_float_token(t, "inline xdd _xye") for t in tokens[1:]]
        if len(vals) % 3 != 0:
            raise ValueError("Inline xdd _xye requires triplets of (x, y, sigma) values.")
        arr = np.asarray(vals, dtype=np.float64).reshape(-1, 3)
        _validate_x_grid(arr[:, 0], "inline xdd _xye")
        return PatternData(
            x=arr[:, 0],
            y=arr[:, 1],
            sigma=arr[:, 2],
            x_unit="2theta",
            format_name="inline_xye",
        )

    if fmt_norm in ("xye", "xye_format", "tof_xye"):
        vals = [_parse_float_token(t, "inline xdd xye") for t in tokens]
        if len(vals) % 3 != 0:
            raise ValueError("Inline xdd xye requires triplets of (x, y, sigma) values.")
        arr = np.asarray(vals, dtype=np.float64).reshape(-1, 3)
        _validate_x_grid(arr[:, 0], "inline xdd xye")
        return PatternData(
            x=arr[:, 0],
            y=arr[:, 1],
            sigma=arr[:, 2],
            x_unit="tof" if fmt_norm == "tof_xye" else "2theta",
            format_name="inline_xye",
        )

    if fmt_norm in ("xy", "xy_format"):
        vals = [_parse_float_token(t, "inline xdd xy") for t in tokens]
        if len(vals) % 2 != 0:
            raise ValueError("Inline xdd xy requires pairs of (x, y) values.")
        arr = np.asarray(vals, dtype=np.float64).reshape(-1, 2)
        _validate_x_grid(arr[:, 0], "inline xdd xy")
        return PatternData(
            x=arr[:, 0],
            y=arr[:, 1],
            sigma=None,
            x_unit="2theta",
            format_name="inline_xy",
        )

    # Default equidistant: start step finish counts...
    if len(tokens) < 7:
        raise ValueError("Inline equidistant xdd requires 'start step finish' plus >= 4 counts.")
    start = _parse_float_token(tokens[0], "inline xdd")
    step = _parse_float_token(tokens[1], "inline xdd")
    finish = _parse_float_token(tokens[2], "inline xdd")
    if step <= 0.0:
        raise ValueError(f"Inline xdd step must be positive, got {step}.")
    y = np.asarray([_parse_float_token(t, "inline xdd") for t in tokens[3:]], dtype=np.float64)
    x = start + np.arange(y.shape[0], dtype=np.float64) * step
    _validate_x_grid(x, "inline xdd")
    return PatternData(
        x=x,
        y=y,
        sigma=None,
        x_unit="2theta",
        header_meta={"start": start, "step": step, "finish": finish},
        format_name="inline_xdd",
    )


# ---------------------------------------------------------------------------
# Single-Crystal / Reflection List Readers
# ---------------------------------------------------------------------------


def _try_parse_int(s: str) -> int | None:
    st = s.strip()
    if not st:
        return None
    try:
        return int(st)
    except ValueError:
        return None


def _try_parse_float(s: str) -> float | None:
    st = s.strip()
    if not st:
        return None
    try:
        v = float(st)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _should_use_fixed_shelx(line: str) -> bool:
    """Return True when a line matches fixed-width Fortran 3I4,2F8.2 (incl. touching columns)."""
    raw = line.rstrip("\r\n")
    if len(raw) < 28:
        return False
    h = _try_parse_int(raw[0:4])
    k = _try_parse_int(raw[4:8])
    l = _try_parse_int(raw[8:12])
    f2 = _try_parse_float(raw[12:20])
    sig = _try_parse_float(raw[20:28])
    if h is None or k is None or l is None or f2 is None or sig is None:
        return False
    # Check touching boundaries or standard SHELX .2 decimal positions (17 and 25)
    touching_12 = raw[11].isdigit() and raw[12] != " "
    touching_20 = raw[19].isdigit() and raw[20] != " "
    touching_28 = len(raw) > 28 and raw[27].isdigit() and raw[28] != " "
    shelx_dots = len(raw) > 25 and raw[17] == "." and raw[25] == "." and raw[4:8] != "    "
    if touching_12 or touching_20 or touching_28 or shelx_dots:
        return True
    # Also accept clean 3I4 when whitespace split fails
    toks = raw.split()
    if len(toks) < 5:
        return True
    if _try_parse_int(toks[0]) is None or _try_parse_int(toks[1]) is None or _try_parse_int(toks[2]) is None:
        return True
    return False


def _parse_cif_refln_hkl(text: str, context: str) -> SingleCrystalData:
    blocks = _cif_parse_blocks(text)
    target_rows: list[dict[str, str]] | None = None
    for _dname, _tags, loops in blocks:
        for headers, rows in loops:
            hset = {h.lower() for h in headers}
            if "_refln_index_h" in hset and "_refln_index_k" in hset and "_refln_index_l" in hset:
                target_rows = rows
                break
        if target_rows is not None:
            break

    if not target_rows:
        raise ValueError(f"Empty or missing CIF _refln_* loop in {context}.")

    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    fo2s: list[float] = []
    sigs: list[float] = []
    statuses: list[str] = []

    for row in target_rows:
        h = _try_parse_int(row.get("_refln_index_h", ""))
        k = _try_parse_int(row.get("_refln_index_k", ""))
        l = _try_parse_int(row.get("_refln_index_l", ""))
        f2_raw = row.get("_refln_f_squared_meas")
        sig_raw = row.get("_refln_f_squared_sigma")
        if h is None or k is None or l is None or f2_raw is None:
            raise ValueError(f"Malformed CIF _refln row in {context}: {row!r}")
        f2_val, _ = _parse_cif_num_esd(f2_raw)
        if f2_val is None:
            raise ValueError(f"Invalid _refln_F_squared_meas in {context}: {f2_raw!r}")
        sig_val, _ = _parse_cif_num_esd(sig_raw) if sig_raw is not None else (0.0, None)
        hs.append(h)
        ks.append(k)
        ls.append(l)
        fo2s.append(f2_val)
        sigs.append(sig_val if sig_val is not None else 0.0)
        statuses.append(row.get("_refln_observed_status", "o"))

    return SingleCrystalData(
        h=np.asarray(hs, dtype=np.int64),
        k=np.asarray(ks, dtype=np.int64),
        l=np.asarray(ls, dtype=np.int64),
        fo2=np.asarray(fo2s, dtype=np.float64),
        sigma=np.asarray(sigs, dtype=np.float64),
        status=tuple(statuses),
        format_name="hkl_cif",
    )


def _parse_shelx_hkl4(text: str, context: str) -> SingleCrystalData:
    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    fo2s: list[float] = []
    sigs: list[float] = []
    statuses: list[str] = []
    has_status = False

    for line in text.splitlines():
        if not line.strip():
            continue
        raw = line.rstrip("\r\n")
        # Fast-path for standard fixed-width 3I4, 2F8.2 SHELX rows
        used_fixed = False
        if len(raw) >= 28 and (
            (raw[17] == "." and raw[25] == "." and raw[4:8] != "    ")
            or (raw[11].isdigit() and raw[12] != " ")
            or (raw[19].isdigit() and raw[20] != " ")
            or (len(raw) > 28 and raw[27].isdigit() and raw[28] != " ")
        ):
            try:
                h = int(raw[0:4])
                k = int(raw[4:8])
                l = int(raw[8:12])
                f2 = float(raw[12:20])
                sig = float(raw[20:28])
                if math.isfinite(f2) and math.isfinite(sig):
                    st = "o"
                    if len(raw) > 28:
                        rest = raw[28:].strip().split()
                        if rest and rest[-1] in ("o", "<", ">"):
                            st = rest[-1]
                            has_status = True
                    used_fixed = True
            except ValueError:
                used_fixed = False

        if not used_fixed:
            if _should_use_fixed_shelx(line):
                h = int(raw[0:4].strip())
                k = int(raw[4:8].strip())
                l = int(raw[8:12].strip())
                f2 = float(raw[12:20].strip())
                sig = float(raw[20:28].strip())
                st = "o"
                rest = raw[28:].strip().split()
                if rest and rest[-1] in ("o", "<", ">"):
                    st = rest[-1]
                    has_status = True
            else:
                toks = line.split()
                if len(toks) < 5:
                    raise ValueError(f"Malformed SHELX HKL4 row in {context}: {line!r}")
                h = _try_parse_int(toks[0])
                k = _try_parse_int(toks[1])
                l = _try_parse_int(toks[2])
                f2 = _try_parse_float(toks[3])
                sig = _try_parse_float(toks[4])
                if h is None or k is None or l is None or f2 is None or sig is None:
                    raise ValueError(f"Malformed SHELX HKL4 tokens in {context}: {line!r}")
                st = "o"
                if toks[-1] in ("o", "<", ">"):
                    st = toks[-1]
                    has_status = True

        if h == 0 and k == 0 and l == 0:
            break
        hs.append(h)
        ks.append(k)
        ls.append(l)
        fo2s.append(f2)
        sigs.append(sig)
        statuses.append(st)

    if not hs:
        raise ValueError(f"No reflections found in SHELX HKL4 file {context}.")

    return SingleCrystalData(
        h=np.asarray(hs, dtype=np.int64),
        k=np.asarray(ks, dtype=np.int64),
        l=np.asarray(ls, dtype=np.int64),
        fo2=np.asarray(fo2s, dtype=np.float64),
        sigma=np.asarray(sigs, dtype=np.float64),
        status=tuple(statuses) if has_status else None,
        format_name="hkl4",
    )


def _parse_scr_text(text: str, context: str) -> SingleCrystalData:
    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    mults: list[int] = []
    ds: list[float] = []
    th2s: list[float] = []
    fo2s: list[float] = []
    sigs: list[float] = []
    mode: int | None = None

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("'", "#")):
            continue
        toks = s.split()
        if len(toks) not in (5, 7, 8):
            raise ValueError(f"Malformed .scr row ({len(toks)} cols) in {context}: {line!r}")
        if mode is None:
            mode = 5 if len(toks) == 5 else 7
        h = _try_parse_int(toks[0])
        k = _try_parse_int(toks[1])
        l = _try_parse_int(toks[2])
        if h is None or k is None or l is None:
            raise ValueError(f"Non-integer Miller index in .scr {context}: {line!r}")
        if h == 0 and k == 0 and l == 0:
            break

        if len(toks) == 5:
            f2 = _parse_float_token(toks[3], context)
            sig = _parse_float_token(toks[4], context)
            hs.append(h)
            ks.append(k)
            ls.append(l)
            fo2s.append(f2)
            sigs.append(sig)
        else:
            m = _try_parse_int(toks[3])
            if m is None:
                raise ValueError(f"Non-integer multiplicity in .scr {context}: {line!r}")
            d_val = _parse_float_token(toks[4], context)
            tth_val = _parse_float_token(toks[5], context)
            f2 = _parse_float_token(toks[6], context)
            sig = _parse_float_token(toks[7], context) if len(toks) >= 8 else 0.0
            hs.append(h)
            ks.append(k)
            ls.append(l)
            mults.append(m)
            ds.append(d_val)
            th2s.append(tth_val)
            fo2s.append(f2)
            sigs.append(sig)

    if not hs:
        raise ValueError(f"No reflections found in .scr file {context}.")

    return SingleCrystalData(
        h=np.asarray(hs, dtype=np.int64),
        k=np.asarray(ks, dtype=np.int64),
        l=np.asarray(ls, dtype=np.int64),
        fo2=np.asarray(fo2s, dtype=np.float64),
        sigma=np.asarray(sigs, dtype=np.float64),
        mult=np.asarray(mults, dtype=np.int64) if mults else None,
        d_spacing=np.asarray(ds, dtype=np.float64) if ds else None,
        th2=np.asarray(th2s, dtype=np.float64) if th2s else None,
        format_name="scr",
    )


def _parse_hkl_lam_text(text: str, context: str) -> SingleCrystalData:
    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    fo2s: list[float] = []
    sigs: list[float] = []
    mults: list[int] = []
    lams: list[float] = []

    for line in text.splitlines():
        if not line.strip():
            continue
        raw = line.rstrip("\r\n")
        used_fixed = False
        if len(raw) >= 38 and _should_use_fixed_shelx(raw):
            h = _try_parse_int(raw[0:4])
            k = _try_parse_int(raw[4:8])
            l = _try_parse_int(raw[8:12])
            f2 = _try_parse_float(raw[12:20])
            sig = _try_parse_float(raw[20:28])
            batch = _try_parse_int(raw[28:32])
            lam = _try_parse_float(raw[32:40])
            if None not in (h, k, l, f2, sig, batch, lam):
                used_fixed = True
        if not used_fixed:
            toks = raw.split()
            if len(toks) < 7:
                raise ValueError(f"Laue .hkl-lam row requires 7 columns in {context}: {line!r}")
            h = _try_parse_int(toks[0])
            k = _try_parse_int(toks[1])
            l = _try_parse_int(toks[2])
            f2 = _try_parse_float(toks[3])
            sig = _try_parse_float(toks[4])
            batch = _try_parse_int(toks[5])
            lam = _try_parse_float(toks[6])
            if None in (h, k, l, f2, sig, batch, lam):
                raise ValueError(f"Malformed Laue .hkl-lam row in {context}: {line!r}")

        assert h is not None and k is not None and l is not None
        assert f2 is not None and sig is not None and batch is not None and lam is not None
        if h == 0 and k == 0 and l == 0:
            break
        if lam <= 0.0:
            raise ValueError(f"Non-positive Laue wavelength {lam} in {context}.")
        hs.append(h)
        ks.append(k)
        ls.append(l)
        fo2s.append(f2)
        sigs.append(sig)
        mults.append(batch)
        lams.append(lam)

    if not hs:
        raise ValueError(f"No reflections found in Laue .hkl-lam file {context}.")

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


def read_scr(path: Path | str, fmt: str | None = None) -> SingleCrystalData:
    """Read single-crystal/reflection data (CIF ``loop_ _refln_*``, SHELX HKL4, TOPAS ``.scr``, Laue ``.hkl-lam``)."""
    p = Path(path)
    text = _read_text_file(p)
    fmt_norm = fmt.strip().lower() if fmt is not None else None
    ext = p.suffix.lower()

    if fmt_norm in ("hkl_lam", "laue") or (fmt_norm is None and ext == ".hkl-lam"):
        return _parse_hkl_lam_text(text, str(p))
    if fmt_norm in ("hkl_cif", "cif") or (
        fmt_norm is None
        and (
            ext == ".fcf"
            or ("loop_" in text[:16384].lower() and "_refln_index_h" in text[:16384].lower())
        )
    ):
        return _parse_cif_refln_hkl(text, str(p))
    if fmt_norm == "scr" or (fmt_norm is None and ext == ".scr"):
        return _parse_scr_text(text, str(p))
    if fmt_norm in ("hkl", "hkl4", "shelx_hkl4", None):
        return _parse_shelx_hkl4(text, str(p))
    raise ValueError(f"Unsupported single-crystal format {fmt!r} for {p}.")


# ---------------------------------------------------------------------------
# CIF 1.0/1.1 Lexer, Parser & Wyckoff-Aware Model Builder
# ---------------------------------------------------------------------------


def _cif_tokenize(text: str) -> list[str]:
    """Tokenize CIF 1.0/1.1 text handling ``#`` comments, ``;...;`` blocks, and quotes."""
    tokens: list[str] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith(";"):
            block = [line[1:]]
            i += 1
            while i < n and not lines[i].startswith(";"):
                block.append(lines[i])
                i += 1
            tokens.append("\n".join(block).strip())
            i += 1
            continue

        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        j = 0
        ln = len(line)
        while j < ln:
            while j < ln and line[j].isspace():
                j += 1
            if j >= ln or line[j] == "#":
                break
            if line[j] in ("'", '"'):
                quote = line[j]
                j += 1
                start = j
                while j < ln and not (
                    line[j] == quote and (j + 1 == ln or line[j + 1].isspace())
                ):
                    j += 1
                tokens.append(line[start:j])
                j += 1
            else:
                start = j
                while j < ln and not line[j].isspace():
                    j += 1
                tokens.append(line[start:j])
        i += 1
    return tokens


def _cif_parse_blocks(
    text: str,
) -> list[tuple[str, dict[str, str], list[tuple[list[str], list[dict[str, str]]]]]]:
    """Parse CIF text into ``[(data_name, tags_lower, loops)]``."""
    tokens = _cif_tokenize(text)
    blocks: list[tuple[str, dict[str, str], list[tuple[list[str], list[dict[str, str]]]]]] = []
    cur_name: str | None = None
    cur_tags: dict[str, str] = {}
    cur_loops: list[tuple[list[str], list[dict[str, str]]]] = []

    def _flush_block() -> None:
        if cur_name is not None or cur_tags or cur_loops:
            blocks.append((cur_name or "", cur_tags, cur_loops))

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        low = tok.lower()
        if low.startswith("data_"):
            _flush_block()
            cur_name = tok[5:]
            cur_tags = {}
            cur_loops = []
            i += 1
            continue
        if low == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and tokens[i].startswith("_"):
                headers.append(tokens[i].lower())
                i += 1
            rows: list[dict[str, str]] = []
            ncols = len(headers)
            while (
                i < n
                and ncols > 0
                and tokens[i].lower() != "loop_"
                and not tokens[i].startswith("_")
                and not tokens[i].lower().startswith("data_")
            ):
                if i + ncols > n:
                    break
                row_vals = tokens[i : i + ncols]
                rows.append(dict(zip(headers, row_vals)))
                i += ncols
            cur_loops.append((headers, rows))
            continue
        if tok.startswith("_") and i + 1 < n:
            cur_tags[low] = tokens[i + 1]
            i += 2
            continue
        i += 1

    _flush_block()
    return blocks


def _parse_cif_num_esd(val_str: str | None) -> tuple[float | None, float | None]:
    """Parse CIF numeric string ``val(esd)`` -> ``(float_val, float_esd)``."""
    if val_str is None:
        return None, None
    s = val_str.strip().strip("'\"")
    if s in ("", ".", "?"):
        return None, None
    m = _CIF_ESD_RE.match(s)
    if not m:
        return None, None
    num_s, esd_digits = m.group(1), m.group(2)
    try:
        val = float(num_s)
    except ValueError:
        return None, None
    if not math.isfinite(val):
        return None, None
    if esd_digits is None:
        return val, None

    # Compute ESD scale from mantissa decimal places and optional exponent
    mant_part, *exp_parts = re.split(r"[eE]", num_s)
    exp_val = int(exp_parts[0]) if exp_parts else 0
    if "." in mant_part:
        ndec = len(mant_part.split(".", 1)[1])
    else:
        ndec = 0
    esd = int(esd_digits) * (10.0 ** (exp_val - ndec))
    return val, float(esd)


def _sanitize_cif_label(label: str) -> str:
    return label.strip().replace("'", "p")


def _clean_cif_type_symbol(type_sym: str, fallback_label: str) -> str:
    cleaned = re.sub(r"\s+", "", type_sym.strip().strip("'\""))
    if cleaned and cleaned not in (".", "?"):
        return cleaned
    m = _LEADING_ELEM_RE.match(fallback_label.strip())
    if m:
        return m.group(1)
    raise ValueError(f"Cannot infer atomic species for CIF site {fallback_label!r}.")


def _resolve_cif_space_group(
    hm: str | None,
    hall: str | None,
    sg_num: int | None,
    symops: Sequence[str],
) -> SpaceGroup:
    sg_hall: SpaceGroup | None = None
    if hall and hall not in (".", "?"):
        try:
            sg_hall = SpaceGroup.from_symbol(hall)
        except ValueError:
            sg_hall = None

    sg_hm: SpaceGroup | None = None
    if hm and hm not in (".", "?"):
        try:
            sg_hm = SpaceGroup.from_symbol(hm)
        except ValueError:
            sg_hm = None

    sg_it: SpaceGroup | None = None
    if sg_num is not None and 1 <= sg_num <= 230:
        try:
            sg_it = SpaceGroup.from_number(sg_num)
        except ValueError:
            sg_it = None

    # Do NOT prefer symops when len <= 1 (many writers emit only 'x, y, z' placeholder)
    if len(symops) > 1:
        try:
            sg_ops = SpaceGroup.from_sym_ops(symops, hm_symbol=hm or "custom")
            return sg_ops
        except ValueError:
            pass

    for cand in (sg_hall, sg_hm, sg_it):
        if cand is not None:
            return cand

    if len(symops) == 1:
        try:
            return SpaceGroup.from_sym_ops(symops, hm_symbol=hm or "P1")
        except ValueError:
            pass

    return SpaceGroup.from_symbol("P1")


def read_cif(path: Path | str) -> CifModel:
    """Read a CIF 1.0/1.1 structure file into a Wyckoff-aware ``CifModel``."""
    p = Path(path)
    text = _read_text_file(p)
    blocks = _cif_parse_blocks(text)
    if not blocks:
        raise ValueError(f"No data_ block found in CIF file {p}.")

    # Pick first block containing both cell length a and non-empty _atom_site loop
    selected_block: tuple[str, dict[str, str], list[tuple[list[str], list[dict[str, str]]]]] | None = None
    for blk in blocks:
        _bname, btags, bloops = blk
        has_a = "_cell_length_a" in btags
        has_sites = any(
            ("_atom_site_fract_x" in h or "_atom_site_label" in h) and len(rows) > 0
            for h, rows in bloops
        )
        if has_a and has_sites:
            selected_block = blk
            break

    if selected_block is None:
        # Check specific failure causes for clear diagnostics
        _, tags0, loops0 = blocks[0]
        if "_cell_length_a" not in tags0:
            raise ValueError(f"CIF file {p} is missing required _cell_length_a.")
        raise ValueError(f"CIF file {p} has missing or empty _atom_site_* loop.")

    data_name, tags, loops = selected_block

    cell_esds: dict[str, float] = {}
    a, a_esd = _parse_cif_num_esd(tags.get("_cell_length_a"))
    b, b_esd = _parse_cif_num_esd(tags.get("_cell_length_b"))
    c, c_esd = _parse_cif_num_esd(tags.get("_cell_length_c"))
    if a is None or b is None or c is None:
        raise ValueError(f"CIF file {p} is missing required _cell_length_a/b/c values.")
    al, al_esd = _parse_cif_num_esd(tags.get("_cell_angle_alpha"))
    be, be_esd = _parse_cif_num_esd(tags.get("_cell_angle_beta"))
    ga, ga_esd = _parse_cif_num_esd(tags.get("_cell_angle_gamma"))
    for key, esd_v in (("a", a_esd), ("b", b_esd), ("c", c_esd), ("al", al_esd), ("be", be_esd), ("ga", ga_esd)):
        if esd_v is not None:
            cell_esds[key] = esd_v

    hm = tags.get("_symmetry_space_group_name_h-m") or tags.get("_space_group_name_h-m_alt")
    hall = tags.get("_symmetry_space_group_name_hall") or tags.get("_space_group_name_hall")
    sg_num_raw = tags.get("_symmetry_int_tables_number") or tags.get("_space_group_it_number")
    sg_num_f, _ = _parse_cif_num_esd(sg_num_raw)
    sg_num = int(round(sg_num_f)) if sg_num_f is not None else None

    symops: list[str] = []
    raw_site_rows: list[dict[str, str]] = []
    aniso_by_label: dict[str, tuple[float, float, float, float, float, float]] = {}

    for headers, rows in loops:
        hset = set(headers)
        if "_symmetry_equiv_pos_as_xyz" in hset or "_space_group_symop_operation_xyz" in hset:
            key = (
                "_symmetry_equiv_pos_as_xyz"
                if "_symmetry_equiv_pos_as_xyz" in hset
                else "_space_group_symop_operation_xyz"
            )
            symops.extend(r[key].strip() for r in rows if r.get(key))
        elif "_atom_site_fract_x" in hset or "_atom_site_label" in hset:
            raw_site_rows.extend(rows)
        elif "_atom_site_aniso_label" in hset:
            for row in rows:
                lbl_raw = row.get("_atom_site_aniso_label", "").strip()
                u11, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_11"))
                u22, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_22"))
                u33, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_33"))
                u12, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_12"))
                u13, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_13"))
                u23, _ = _parse_cif_num_esd(row.get("_atom_site_aniso_u_23"))
                if lbl_raw and None not in (u11, u22, u33):
                    u6 = (
                        float(u11),  # type: ignore[arg-type]
                        float(u22),  # type: ignore[arg-type]
                        float(u33),  # type: ignore[arg-type]
                        float(u12 or 0.0),
                        float(u13 or 0.0),
                        float(u23 or 0.0),
                    )
                    aniso_by_label[lbl_raw] = u6
                    aniso_by_label[_sanitize_cif_label(lbl_raw)] = u6

    if not raw_site_rows:
        raise ValueError(f"CIF file {p} has empty _atom_site_* loop.")

    sg = _resolve_cif_space_group(hm, hall, sg_num, symops)
    cell = UnitCell(
        a=a,
        b=b,
        c=c,
        al=al if al is not None else 90.0,
        be=be if be is not None else 90.0,
        ga=ga if ga is not None else 90.0,
    )

    sites: list[CifSite] = []
    for row in raw_site_rows:
        raw_lbl = row.get("_atom_site_label", "").strip()
        lbl = _sanitize_cif_label(raw_lbl)
        if not lbl:
            raise ValueError(f"Empty _atom_site_label in CIF file {p}.")
        type_sym = _clean_cif_type_symbol(row.get("_atom_site_type_symbol", ""), lbl)
        fx, _ = _parse_cif_num_esd(row.get("_atom_site_fract_x"))
        fy, _ = _parse_cif_num_esd(row.get("_atom_site_fract_y"))
        fz, _ = _parse_cif_num_esd(row.get("_atom_site_fract_z"))
        if fx is None or fy is None or fz is None:
            raise ValueError(f"Missing fractional coordinates for CIF site {raw_lbl!r} in {p}.")
        occ_v, _ = _parse_cif_num_esd(row.get("_atom_site_occupancy"))
        beq_v, _ = _parse_cif_num_esd(row.get("_atom_site_b_iso_or_equiv"))
        uiso_v, _ = _parse_cif_num_esd(row.get("_atom_site_u_iso_or_equiv"))
        if beq_v is None and uiso_v is not None:
            beq_v = 8.0 * (math.pi ** 2) * uiso_v
        mult_v, _ = _parse_cif_num_esd(row.get("_atom_site_symmetry_multiplicity"))
        wyck = row.get("_atom_site_wyckoff_symbol")
        if wyck in (".", "?"):
            wyck = None
        adp_t = row.get("_atom_site_adp_type")
        if adp_t in (".", "?"):
            adp_t = None

        u6 = aniso_by_label.get(raw_lbl) or aniso_by_label.get(lbl)
        sites.append(
            CifSite(
                label=lbl,
                type_symbol=type_sym,
                x=float(fx),
                y=float(fy),
                z=float(fz),
                occ=float(occ_v) if occ_v is not None else 1.0,
                beq=float(beq_v) if beq_v is not None else None,
                u_iso=float(uiso_v) if uiso_v is not None else None,
                u6=u6,
                multiplicity=int(round(mult_v)) if mult_v is not None else None,
                wyckoff_symbol=wyck,
                adp_type=adp_t,
            )
        )

    chem_name = tags.get("_chemical_name_mineral") or tags.get("_chemical_name_systematic") or tags.get("_chemical_name_common")
    if chem_name in (".", "?"):
        chem_name = None
    chem_formula = tags.get("_chemical_formula_sum") or tags.get("_chemical_formula_moiety")
    if chem_formula in (".", "?"):
        chem_formula = None

    return CifModel(
        data_name=data_name,
        cell=cell,
        space_group=sg,
        space_group_hm=hm,
        space_group_hall=hall,
        sg_number=sg_num,
        symops=tuple(symops),
        sites=tuple(sites),
        chemical_name=chem_name,
        chemical_formula=chem_formula,
        cell_esds=cell_esds,
        raw_tags=tags,
    )


def _rewrite_constraint_vars_to_get(expr_str: str, var_names: Sequence[str]) -> str:
    pat = re.compile(r"\b(" + "|".join(re.escape(v) for v in var_names) + r")\b")
    return pat.sub(r"Get(\1)", expr_str)


def _format_ast_constraint(name: str, raw_expr: str, var_names: Sequence[str]) -> str:
    rewritten = _rewrite_constraint_vars_to_get(raw_expr.strip(), var_names)
    if "Get(" in rewritten or "/" in rewritten:
        return f"{name} = {rewritten};"
    try:
        val = float(rewritten)
        return f"{name} {val:.6f}"
    except ValueError:
        return f"{name} = {rewritten};"


def _sanitize_topas_quoted_str(
    raw: str,
    *,
    replace_apos: str = "p",
    fallback: str = "",
) -> str:
    """Sanitize a string for safe single-line TOPAS ``\"...\"`` literals."""
    s = re.sub(r"\s+", " ", raw).replace("'", replace_apos).replace('"', "")
    while "/*" in s or "*/" in s:
        s = s.replace("/*", "").replace("*/", "")
    s = s.strip()
    return s or fallback


def _sanitize_topas_site_label(raw: str, fallback: str = "site") -> str:
    """Sanitize an unquoted TOPAS ``site <label>`` identifier for M1 lexer/parser."""
    cleaned = _sanitize_topas_quoted_str(raw, replace_apos="p", fallback=fallback)
    ident = re.sub(r"[^A-Za-z0-9_-]", "_", cleaned)
    ident = ident.replace("_LIMIT_", "_LIM_")
    if not ident:
        ident = fallback
    if not (ident[0].isalpha() or ident[0] == "_"):
        ident = f"S_{ident}"
    return ident


def _sanitize_topas_species(raw: str, fallback: str = "X") -> str:
    """Sanitize an unquoted TOPAS ``occ <species>`` token while preserving ion valence ``+``/``-``."""
    cleaned = _sanitize_topas_quoted_str(raw, replace_apos="", fallback=fallback)
    sp = re.sub(r"[^A-Za-z0-9_+-]", "", cleaned)
    sp = sp.lstrip("+-")
    sp = sp.replace("_LIMIT_", "_LIM_")
    if sp and sp[0].isdigit() and "_" in sp:
        # Prevent lexer `_LIMIT_` suffix parsing on digit-prefixed identifiers (e.g. `1_LIMIT_MIN_a`).
        sp = sp.replace("_", "")
    if not sp or not any(ch.isalnum() for ch in sp):
        return fallback
    if not sp[0].isalnum():
        sp = f"X{sp}"
    return sp


def _sym_ops_match(
    ops_a: Sequence[SymOp],
    ops_b: Sequence[SymOp],
    tol: float = 1e-4,
) -> bool:
    """Return True if two operator sequences represent the exact same space-group coset."""
    if len(ops_a) != len(ops_b):
        return False
    by_r: dict[tuple[int, ...], list[np.ndarray]] = {}
    for op in ops_b:
        r_key = tuple(int(v) for v in op.R.ravel())
        by_r.setdefault(r_key, []).append(op.t)
    used: set[tuple[tuple[int, ...], int]] = set()
    for op in ops_a:
        r_key = tuple(int(v) for v in op.R.ravel())
        cands = by_r.get(r_key)
        if not cands:
            return False
        matched_idx: int | None = None
        for idx, t_b in enumerate(cands):
            if (r_key, idx) in used:
                continue
            diff = op.t - t_b
            diff -= np.round(diff)
            if np.all(np.abs(diff) < tol):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        used.add((r_key, matched_idx))
    return True


def _resolve_ast_space_group_symbol(cif_model: CifModel) -> str:
    """Determine a valid TOPAS ``space_group`` symbol without silent P1 downgrade."""
    sg = cif_model.space_group
    if sg.setting_id is not None and sg.canonical_symbol != "custom":
        return _sanitize_topas_quoted_str(sg.canonical_symbol, replace_apos="", fallback="P1")
    if len(sg.ops) <= 1:
        return "P1"

    candidates = (
        sg.hall_symbol,
        cif_model.space_group_hall,
        sg.canonical_symbol,
        cif_model.space_group_hm,
    )
    seen_cands: set[str] = set()
    for cand in candidates:
        if not cand or cand.strip() in ("", ".", "?"):
            continue
        sanitized = _sanitize_topas_quoted_str(cand, replace_apos="", fallback="")
        if not sanitized or sanitized in seen_cands:
            continue
        seen_cands.add(sanitized)
        norm = re.sub(r"[\s_]+", "", sanitized).lower()
        if norm in ("p1", "1", "custom"):
            continue
        try:
            resolved = SpaceGroup.from_symbol(sanitized)
        except ValueError:
            continue
        if _sym_ops_match(resolved.ops, sg.ops):
            return sanitized

    raise ValueError(
        f"Cannot convert CIF with custom SpaceGroup ({len(sg.ops)} symmetry operators, "
        f"canonical_symbol={sg.canonical_symbol!r}, space_group_hm={cif_model.space_group_hm!r}) "
        "to a TOPAS 'str' AST without a resolvable space-group symbol "
        "(explicit 'sym' operators are not supported by crystra.inp.parser)."
    )


def cif_to_str_ast(
    cif_model: CifModel,
    *,
    refine_cell: bool = False,
    refine_coords: bool = False,
    refine_adps: bool = False,
    default_beq: float = 0.5,
    include_phase_name: bool = True,
    adps_keep_pd: bool = False,
    site_tol: float = 1e-4,
) -> str:
    """Convert a ``CifModel`` into a valid Crystra ``str`` AST block with Wyckoff constraints."""
    sg = cif_model.space_group
    cell = cif_model.cell
    lc = sg.lattice_constraints()
    sg_str = _resolve_ast_space_group_symbol(cif_model)

    lines: list[str] = ["str"]
    if include_phase_name:
        raw_name = cif_model.chemical_name or cif_model.data_name or "phase"
        pname = _sanitize_topas_quoted_str(raw_name, replace_apos="p", fallback="phase")
        lines.append(f'   phase_name "{pname}"')

    lines.append(f'   space_group "{sg_str}"')

    cell_vals = {"a": cell.a, "b": cell.b, "c": cell.c, "al": cell.al, "be": cell.be, "ga": cell.ga}
    lat_parts: list[str] = []
    for pname in ("a", "b", "c", "al", "be", "ga"):
        if pname in lc.tied_lengths:
            lat_parts.append(f"{pname} = Get({lc.tied_lengths[pname]});")
        elif pname in lc.tied_angles:
            lat_parts.append(f"{pname} = Get({lc.tied_angles[pname]});")
        elif pname in lc.fixed_angles:
            lat_parts.append(f"{pname} {lc.fixed_angles[pname]:.4f}")
        else:
            at_mark = "@ " if refine_cell else ""
            lat_parts.append(f"{pname} {at_mark}{cell_vals[pname]:.6f}")
    lines.append("   " + " ".join(lat_parts))

    coord_names = ("x", "y", "z")
    adp_names = ("u11", "u22", "u33", "u12", "u13", "u23")
    seen_labels: set[str] = set()

    for site in cif_model.sites:
        base_lbl = _sanitize_topas_site_label(site.label, fallback="site")
        safe_lbl = base_lbl
        dup_idx = 2
        while safe_lbl in seen_labels:
            safe_lbl = f"{base_lbl}_{dup_idx}"
            dup_idx += 1
        seen_labels.add(safe_lbl)

        site_sym = constrain_site(sg, (site.x, site.y, site.z), tol=site_tol)
        xyz_p = site_sym.xyz_projected

        coord_parts: list[str] = []
        for idx, ax in enumerate(coord_names):
            if idx in site_sym.free_indices:
                at_mark = "@ " if refine_coords else ""
                coord_parts.append(f"{ax} {at_mark}{float(xyz_p[idx]):.6f}")
            else:
                coord_parts.append(_format_ast_constraint(ax, site_sym.constraints[ax], coord_names))

        safe_sp = _sanitize_topas_species(site.type_symbol, fallback="X")
        occ_str = f"occ {safe_sp} {site.occ:.6f}"

        if site.u6 is not None:
            adp_res = constrain_adp(sg, xyz_p, u6=site.u6, tol=site_tol)
            u6_p = adp_res.u6_projected if adp_res.u6_projected is not None else np.asarray(site.u6, dtype=np.float64)
            adp_parts: list[str] = []
            for idx, uname in enumerate(adp_names):
                if idx in adp_res.free_indices:
                    at_mark = "@ " if refine_adps else ""
                    adp_parts.append(f"{uname} {at_mark}{float(u6_p[idx]):.6f}")
                else:
                    adp_parts.append(_format_ast_constraint(uname, adp_res.constraints[uname], adp_names))
            adp_block = "ADPs { " + " ".join(adp_parts) + " }"
            lines.append(f"   site {safe_lbl} " + " ".join(coord_parts) + f" {occ_str} {adp_block}")
            if adps_keep_pd:
                lines.append("      ADPs_Keep_PD")
        else:
            if site.beq is not None:
                beq_val = float(site.beq)
            elif site.u_iso is not None:
                beq_val = 8.0 * (math.pi ** 2) * float(site.u_iso)
            else:
                beq_val = float(default_beq)
            lines.append(f"   site {safe_lbl} " + " ".join(coord_parts) + f" {occ_str} beq {beq_val:.6f}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Structure & Output Writers (CIF, FCF, Ticks)
# ---------------------------------------------------------------------------


def _unpack_cell_sg_sites(
    cell_or_model: UnitCell | CifModel,
    sg: SpaceGroup | None,
    sites: Sequence[SiteModel | CifSite],
) -> tuple[UnitCell, SpaceGroup, list[SiteModel | CifSite], str | None, dict[str, float]]:
    if isinstance(cell_or_model, CifModel):
        eff_sg = sg if sg is not None else cell_or_model.space_group
        eff_sites = list(sites) if sites else list(cell_or_model.sites)
        return (
            cell_or_model.cell,
            eff_sg,
            eff_sites,
            cell_or_model.chemical_name or cell_or_model.data_name,
            dict(cell_or_model.cell_esds),
        )
    if sg is None:
        raise ValueError("SpaceGroup 'sg' is required when passing a UnitCell.")
    return cell_or_model, sg, list(sites), None, {}


def _site_fields(site: SiteModel | CifSite) -> tuple[str, str, tuple[float, float, float], float, float, tuple[float, float, float, float, float, float] | None]:
    if isinstance(site, CifSite):
        if site.beq is not None:
            beq_val = float(site.beq)
        elif site.u_iso is not None:
            beq_val = 8.0 * (math.pi ** 2) * float(site.u_iso)
        else:
            beq_val = 0.0
        return (
            site.label or site.type_symbol,
            site.type_symbol,
            (float(site.x), float(site.y), float(site.z)),
            float(site.occ),
            beq_val,
            site.u6,
        )
    if site.occupancies:
        sp, occ_val = site.occupancies[0]
    else:
        sp, occ_val = (site.species or "X"), float(site.occ)
    lbl = site.label or sp
    return lbl, sp, site.xyz, float(occ_val), float(site.beq), site.u6


def write_cif_str(
    path: Path | str,
    cell_or_model: UnitCell | CifModel,
    sg: SpaceGroup | None = None,
    sites: Sequence[SiteModel | CifSite] = (),
    *,
    phase_name: str | None = None,
    data_name: str = "phase",
    cell_esds: Mapping[str, float] | None = None,
    site_esds: Mapping[str, Mapping[str, float]] | None = None,
    with_id: bool = False,
    append: bool = False,
) -> Path:
    """Write a CIF structure block matching TOPAS ``Out_CIF_STR`` layout."""
    from crystra.inp.out_writer import format_value_esd_v

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cell, eff_sg, eff_sites, model_name, model_esds = _unpack_cell_sg_sites(cell_or_model, sg, sites)
    pname = phase_name if phase_name is not None else (model_name or data_name or "phase")
    esds_cell = dict(model_esds)
    if cell_esds:
        esds_cell.update(cell_esds)

    vol = cell.volume
    vol_esd = esds_cell.get("volume")
    sg_label = eff_sg.canonical_symbol if eff_sg.canonical_symbol != "custom" else eff_sg.hm_symbol
    sg_tok = f"'{sg_label}'" if " " in sg_label else sg_label

    lines: list[str] = [
        f"data_{data_name}".rstrip(),
        f"_chemical_name_mineral ?{pname}?",
        f"_cell_length_a  {format_value_esd_v(cell.a, esds_cell.get('a'))}",
        f"_cell_length_b  {format_value_esd_v(cell.b, esds_cell.get('b'))}",
        f"_cell_length_c  {format_value_esd_v(cell.c, esds_cell.get('c'))}",
        f"_cell_angle_alpha {format_value_esd_v(cell.al, esds_cell.get('al'))}",
        f"_cell_angle_beta  {format_value_esd_v(cell.be, esds_cell.get('be'))}",
        f"_cell_angle_gamma {format_value_esd_v(cell.ga, esds_cell.get('ga'))}",
        f"_cell_volume {format_value_esd_v(vol, vol_esd)}",
        f"_symmetry_space_group_name_H-M {sg_tok}",
        "loop_",
    ]
    if with_id:
        lines.append("\t_symmetry_equiv_pos_site_id")
        lines.append("\t_symmetry_equiv_pos_as_xyz")
        for idx, op in enumerate(eff_sg.ops, start=1):
            lines.append(f"\t{idx:3d} '{op.xyz}'")
    else:
        lines.append("\t_symmetry_equiv_pos_as_xyz")
        for op in eff_sg.ops:
            lines.append(f"\t'{op.xyz}'")

    lines.extend(
        [
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_symmetry_multiplicity",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_occupancy",
            "_atom_site_B_iso_or_equiv",
        ]
    )

    for site in eff_sites:
        lbl, sp, xyz, occ_val, beq_val, _ = _site_fields(site)
        mult = constrain_site(eff_sg, xyz).multiplicity
        s_esd = site_esds.get(lbl, {}) if site_esds else {}
        lines.append(
            f"{lbl} {sp} {mult:3d} "
            f"{format_value_esd_v(xyz[0], s_esd.get('x'))} "
            f"{format_value_esd_v(xyz[1], s_esd.get('y'))} "
            f"{format_value_esd_v(xyz[2], s_esd.get('z'))} "
            f"{format_value_esd_v(occ_val, s_esd.get('occ'))} "
            f"{format_value_esd_v(beq_val, s_esd.get('beq'))}"
        )

    payload = "\n".join(lines) + "\n"
    mode = "a" if append and p.exists() else "w"
    with p.open(mode, encoding="utf-8") as fh:
        fh.write(payload)
    return p


def write_cif_adps(
    path: Path | str,
    sites: Sequence[SiteModel | CifSite],
    *,
    adp_esds: Mapping[str, Mapping[str, float]] | None = None,
    append: bool = True,
) -> Path:
    """Write CIF ``_atom_site_aniso_*`` loop for sites with anisotropic ADPs."""
    from crystra.inp.out_writer import format_value_esd_v

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "loop_",
        "_atom_site_aniso_label",
        "_atom_site_type_symbol",
        "_atom_site_aniso_U_11",
        "_atom_site_aniso_U_22",
        "_atom_site_aniso_U_33",
        "_atom_site_aniso_U_12",
        "_atom_site_aniso_U_13",
        "_atom_site_aniso_U_23",
    ]
    rows_written = 0
    for site in sites:
        lbl, sp, _xyz, _occ, _beq, u6 = _site_fields(site)
        if u6 is None:
            continue
        esds = adp_esds.get(lbl, {}) if adp_esds else {}
        u_names = ("u11", "u22", "u33", "u12", "u13", "u23")
        u_strs = [format_value_esd_v(float(u6[k]), esds.get(u_names[k])) for k in range(6)]
        lines.append(f"{lbl} {sp} " + " ".join(u_strs))
        rows_written += 1

    payload = ("\n".join(lines) + "\n") if rows_written > 0 else ""
    mode = "a" if append and p.exists() else "w"
    with p.open(mode, encoding="utf-8") as fh:
        fh.write(payload)
    return p


def write_cif_bonds_angles(
    path: Path | str,
    cell: UnitCell,
    sg: SpaceGroup,
    sites: Sequence[SiteModel | CifSite],
    *,
    max_bond_length: float = 3.5,
    min_bond_length: float = 0.4,
    append: bool = True,
) -> Path:
    """Compute exact metric bond lengths and angles with CIF symmetry codes and write loops."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    L = cell.orthogonalization_matrix
    L_inv = np.linalg.inv(L)
    rec_a, rec_b, rec_c = cell.reciprocal_lengths
    shift_bound = np.array(
        [
            max_bond_length * rec_a + 1e-6,
            max_bond_length * rec_b + 1e-6,
            max_bond_length * rec_c + 1e-6,
        ],
        dtype=np.float64,
    )

    site_records = [_site_fields(s) for s in sites]
    # Precompute raw images (R @ xyz + t without wrapping) for exact CIF k_txtytz codes
    raw_images: list[list[tuple[int, np.ndarray]]] = []
    for _lbl, _sp, xyz, _occ, _beq, _u6 in site_records:
        xyz_arr = np.asarray(xyz, dtype=np.float64)
        imgs: list[tuple[int, np.ndarray]] = []
        for op_idx, op in enumerate(sg.ops, start=1):
            imgs.append((op_idx, op.R @ xyz_arr + op.t))
        raw_images.append(imgs)

    # For each asymmetric-unit site i, collect unique neighbor positions within [min_bond, max_bond]
    neighbors_by_center: list[list[tuple[int, str, float, np.ndarray]]] = []
    for i, (_lbl_i, _sp_i, xyz_i, _occ_i, _beq_i, _u6_i) in enumerate(site_records):
        xi = np.asarray(xyz_i, dtype=np.float64)
        ri = L @ xi
        cands: list[tuple[int, int, tuple[int, int, int], float, np.ndarray]] = []
        for j, imgs_j in enumerate(raw_images):
            for op_idx, img_raw in imgs_j:
                lo = np.floor(xi - img_raw - shift_bound).astype(int)
                hi = np.ceil(xi - img_raw + shift_bound).astype(int)
                for tx in range(int(lo[0]), int(hi[0]) + 1):
                    for ty in range(int(lo[1]), int(hi[1]) + 1):
                        for tz in range(int(lo[2]), int(hi[2]) + 1):
                            pos_frac = img_raw + np.array([tx, ty, tz], dtype=np.float64)
                            vec_cart = (L @ pos_frac) - ri
                            dist = float(np.linalg.norm(vec_cart))
                            if min_bond_length <= dist <= max_bond_length:
                                cands.append((j, op_idx, (tx, ty, tz), dist, vec_cart))

        # Deduplicate equivalent symmetry images landing at the same Cartesian point
        cands.sort(key=lambda item: (item[0], item[1], abs(item[2][0]) + abs(item[2][1]) + abs(item[2][2]), item[2]))
        unique_neigh: list[tuple[int, str, float, np.ndarray]] = []
        seen_vecs: list[tuple[int, np.ndarray]] = []
        for j, op_idx, (tx, ty, tz), dist, vec_cart in cands:
            if any(sj == j and float(np.linalg.norm(sv - vec_cart)) < 1e-4 for sj, sv in seen_vecs):
                continue
            seen_vecs.append((j, vec_cart))
            sym_code = f"{op_idx}_{5 + tx}{5 + ty}{5 + tz}"
            unique_neigh.append((j, sym_code, dist, vec_cart))

        unique_neigh.sort(key=lambda item: (item[2], item[0], item[1]))
        neighbors_by_center.append(unique_neigh)

    bond_rows: list[str] = []
    for i, neighs in enumerate(neighbors_by_center):
        lbl_i = site_records[i][0]
        seen_self_vecs: list[np.ndarray] = []
        for j, sym_j, dist, vec_cart in neighs:
            lbl_j = site_records[j][0]
            if i < j:
                bond_rows.append(f"\t{lbl_i} {lbl_j} {dist:.4f} 1_555 {sym_j}")
            elif i == j:
                if any(float(np.linalg.norm(sv - vec_cart)) < 1e-4 for sv in seen_self_vecs):
                    continue
                op_idx = int(sym_j.split("_", 1)[0])
                op = sg.ops[op_idx - 1]
                rev_cart = -(L @ np.linalg.solve(op.R, L_inv @ vec_cart))
                seen_self_vecs.append(vec_cart)
                seen_self_vecs.append(rev_cart)
                bond_rows.append(f"\t{lbl_i} {lbl_j} {dist:.4f} 1_555 {sym_j}")

    angle_rows: list[str] = []
    for j, neighs in enumerate(neighbors_by_center):
        lbl_j = site_records[j][0]
        m = len(neighs)
        for a_idx in range(m):
            ja, syma, da, va = neighs[a_idx]
            lbl_a = site_records[ja][0]
            for b_idx in range(a_idx + 1, m):
                jb, symb, db, vb = neighs[b_idx]
                lbl_b = site_records[jb][0]
                cos_ang = float(np.dot(va, vb)) / (da * db)
                cos_ang = max(-1.0, min(1.0, cos_ang))
                ang_deg = math.degrees(math.acos(cos_ang))
                angle_rows.append(f"\t{lbl_a} {lbl_j} {lbl_b} {ang_deg:8.3f} {syma} 1_555 {symb}")

    lines: list[str] = []
    if bond_rows:
        lines.extend(
            [
                "loop_",
                "\t_geom_bond_atom_site_label_1",
                "\t_geom_bond_atom_site_label_2",
                "\t_geom_bond_distance",
                "\t_geom_bond_site_symmetry_1",
                "\t_geom_bond_site_symmetry_2",
            ]
        )
        lines.extend(bond_rows)
    if angle_rows:
        lines.extend(
            [
                "loop_",
                "\t_geom_angle_atom_site_label_1",
                "\t_geom_angle_atom_site_label_2",
                "\t_geom_angle_atom_site_label_3",
                "\t_geom_angle",
                "\t_geom_angle_site_symmetry_1",
                "\t_geom_angle_site_symmetry_2",
                "\t_geom_angle_site_symmetry_3",
            ]
        )
        lines.extend(angle_rows)

    payload = ("\n".join(lines) + "\n") if lines else ""
    mode = "a" if append and p.exists() else "w"
    with p.open(mode, encoding="utf-8") as fh:
        fh.write(payload)
    return p


def write_fcf(
    path: Path | str,
    cell: UnitCell,
    sg: SpaceGroup,
    hkls: HklTable | SingleCrystalData | Sequence[tuple[int, int, int]],
    f2_calc: StructureFactorResult | Sequence[float] | np.ndarray,
    f2_meas: Sequence[float] | np.ndarray | None = None,
    f2_sigma: Sequence[float] | np.ndarray | None = None,
    *,
    status: Sequence[str] | None = None,
    data_name: str = "refinement",
    shelx_multiplier: float = 1.0,
) -> Path:
    """Write a SHELXL/TOPAS ``.fcf`` reflection file matching ``Out_FCF``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(hkls, (HklTable, SingleCrystalData)):
        h_arr = np.asarray(hkls.h, dtype=np.int64)
        k_arr = np.asarray(hkls.k, dtype=np.int64)
        l_arr = np.asarray(hkls.l, dtype=np.int64)
    else:
        hkl_arr = np.asarray(list(hkls), dtype=np.int64)
        if hkl_arr.size == 0:
            h_arr = k_arr = l_arr = np.empty(0, dtype=np.int64)
        else:
            h_arr, k_arr, l_arr = hkl_arr[:, 0], hkl_arr[:, 1], hkl_arr[:, 2]

    n = int(h_arr.shape[0])
    if isinstance(f2_calc, StructureFactorResult):
        fc2_arr = np.asarray(f2_calc.F2, dtype=np.float64)
    else:
        fc2_arr = np.asarray(f2_calc, dtype=np.float64)
    if fc2_arr.shape != (n,):
        raise ValueError(f"f2_calc length {fc2_arr.shape} != number of reflections ({n},).")

    if f2_meas is not None:
        fo2_arr = np.asarray(f2_meas, dtype=np.float64)
    elif isinstance(hkls, SingleCrystalData):
        fo2_arr = np.asarray(hkls.fo2, dtype=np.float64)
    else:
        fo2_arr = np.zeros(n, dtype=np.float64)

    if f2_sigma is not None:
        sig_arr = np.asarray(f2_sigma, dtype=np.float64)
    elif isinstance(hkls, SingleCrystalData):
        sig_arr = np.asarray(hkls.sigma, dtype=np.float64)
    else:
        sig_arr = np.zeros(n, dtype=np.float64)

    if fo2_arr.shape != (n,) or sig_arr.shape != (n,):
        raise ValueError("f2_meas and f2_sigma lengths must match reflection count.")

    if status is not None:
        status_list = [str(s) for s in status]
    elif isinstance(hkls, SingleCrystalData) and hkls.status is not None:
        status_list = list(hkls.status)
    else:
        status_list = ["o"] * n
    if len(status_list) != n:
        raise ValueError("status length must match reflection count.")

    from crystra.inp.out_writer import format_value_esd_v

    lines: list[str] = [
        f"data_{data_name}".rstrip(),
        f"_cell_length_a {format_value_esd_v(cell.a)}",
        f"_cell_length_b {format_value_esd_v(cell.b)}",
        f"_cell_length_c {format_value_esd_v(cell.c)}",
        f"_cell_angle_alpha {format_value_esd_v(cell.al)}",
        f"_cell_angle_beta  {format_value_esd_v(cell.be)}",
        f"_cell_angle_gamma {format_value_esd_v(cell.ga)}",
        f"_shelx_F_squared_multiplier {float(shelx_multiplier):g}",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
    ]
    for op in sg.ops:
        lines.append(f" '{op.xyz}'")

    lines.extend(
        [
            "loop_",
            "_refln_index_h",
            "_refln_index_k",
            "_refln_index_l",
            "_refln_F_squared_calc",
            "_refln_F_squared_meas",
            "_refln_F_squared_sigma",
            "_refln_observed_status",
        ]
    )
    for idx in range(n):
        lines.append(
            f"{int(h_arr[idx]):4d} {int(k_arr[idx]):4d} {int(l_arr[idx]):4d} "
            f"{float(fc2_arr[idx]):12.2f} {float(fo2_arr[idx]):12.2f} "
            f"{float(sig_arr[idx]):10.2f} {status_list[idx]}"
        )

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_ticks(
    path: Path | str,
    hkls: HklTable,
    wavelength: float,
    intensities: Sequence[float] | np.ndarray | None = None,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> Path:
    """Write reflection tick table ``H K L M D_spacing 2Theta I_p`` sorted monotonically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    two_th = hkls.two_theta(wavelength)
    n = len(hkls)
    if intensities is not None:
        ip_arr = np.asarray(intensities, dtype=np.float64)
        if ip_arr.shape != (n,):
            raise ValueError(f"intensities length {ip_arr.shape} != HklTable length ({n},).")
    else:
        ip_arr = np.zeros(n, dtype=np.float64)

    rows: list[tuple[float, float, int, int, int, int, float]] = []
    for idx in range(n):
        tth = float(two_th[idx])
        if not math.isfinite(tth):
            continue
        if x_min is not None and tth < x_min:
            continue
        if x_max is not None and tth > x_max:
            continue
        rows.append(
            (
                tth,
                float(hkls.d_spacing[idx]),
                int(hkls.h[idx]),
                int(hkls.k[idx]),
                int(hkls.l[idx]),
                int(hkls.mult[idx]),
                float(ip_arr[idx]),
            )
        )

    rows.sort(key=lambda r: (r[0], -r[1], r[2], r[3], r[4]))
    lines = [
        f"{h:3d} {k:3d} {l:3d} {m:3d} {d:11.5f} {tth:11.5f} {ip:11.5f}\n"
        for tth, d, h, k, l, m, ip in rows
    ]
    p.write_text("".join(lines), encoding="utf-8")
    return p
