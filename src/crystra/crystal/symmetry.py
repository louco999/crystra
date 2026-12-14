"""Independent crystallographic space-group, Shubnikov magnetic group, and lattice-constraint engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.data.registry import DataRegistry, get_default_registry


_SNAP_TOL = 1e-12
_OP_TOL = 1e-5

_CENTROS_TO_LAUE: dict[str, str] = {
    "1": "-1",
    "-1": "-1",
    "2": "2/m",
    "m": "2/m",
    "2/m": "2/m",
    "222": "mmm",
    "mm2": "mmm",
    "2mm": "mmm",
    "m2m": "mmm",
    "mmm": "mmm",
    "4": "4/m",
    "-4": "4/m",
    "4/m": "4/m",
    "422": "4/mmm",
    "4mm": "4/mmm",
    "-42m": "4/mmm",
    "-4m2": "4/mmm",
    "4/mmm": "4/mmm",
    "3": "-3",
    "-3": "-3",
    "32": "-3m",
    "321": "-3m",
    "312": "-3m",
    "3m": "-3m",
    "3m1": "-3m",
    "31m": "-3m",
    "-3m": "-3m",
    "-3m1": "-3m",
    "-31m": "-3m",
    "6": "6/m",
    "-6": "6/m",
    "6/m": "6/m",
    "622": "6/mmm",
    "6mm": "6/mmm",
    "-6m2": "6/mmm",
    "-62m": "6/mmm",
    "6/mmm": "6/mmm",
    "23": "m-3",
    "m-3": "m-3",
    "432": "m-3m",
    "-43m": "m-3m",
    "m-3m": "m-3m",
}

_ORIGIN_24_NUMS = frozenset({
    48, 50, 59, 68, 70, 85, 86, 88,
    125, 126, 129, 130, 133, 134, 137, 138,
    141, 142, 201, 203, 222, 224, 227, 228,
})

_RHOMB_7_NUMS = frozenset({146, 148, 155, 160, 161, 166, 167})

# Hall notation lattice centering translations (in twelfths of cell edge)
_HALL_LATTICE_TWELFTHS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "P": ((0, 0, 0),),
    "A": ((0, 0, 0), (0, 6, 6)),
    "B": ((0, 0, 0), (6, 0, 6)),
    "C": ((0, 0, 0), (6, 6, 0)),
    "I": ((0, 0, 0), (6, 6, 6)),
    "F": ((0, 0, 0), (0, 6, 6), (6, 0, 6), (6, 6, 0)),
    "R": ((0, 0, 0), (8, 4, 4), (4, 8, 8)),
}

_HALL_SUBSCRIPTS: dict[str, tuple[int, int, int]] = {
    "a": (6, 0, 0),
    "b": (0, 6, 0),
    "c": (0, 0, 6),
    "n": (6, 6, 6),
    "u": (3, 0, 0),
    "v": (0, 3, 0),
    "w": (0, 0, 3),
    "d": (3, 3, 3),
}

_HALL_ROT_1 = np.eye(3, dtype=np.int64)
_HALL_ROT_2: dict[str, np.ndarray] = {
    "x": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.int64),
    "y": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.int64),
    "z": np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int64),
    "'": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=np.int64),
    '"': np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.int64),
}
_HALL_ROT_3: dict[str, np.ndarray] = {
    "z": np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int64),
    "*": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.int64),
}
_HALL_ROT_4: dict[str, np.ndarray] = {
    "x": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.int64),
    "y": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.int64),
    "z": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64),
}
_HALL_ROT_6: dict[str, np.ndarray] = {
    "z": np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64),
}


def _wrap_vec_mod1(vec: np.ndarray, snap_tol: float = _SNAP_TOL) -> np.ndarray:
    """Wrap a vector into [0, 1) cleanly, snapping values near 0 or 1 to 0.0."""
    w = np.mod(np.asarray(vec, dtype=np.float64), 1.0)
    w = np.where((np.abs(w) < snap_tol) | (np.abs(w - 1.0) < snap_tol), 0.0, w)
    return w


def _twelfths_from_float(t: np.ndarray) -> tuple[int, int, int] | None:
    """Return exact integer twelfths mod 12 if t is an exact twelfth, else None."""
    scaled = np.asarray(t, dtype=np.float64) * 12.0
    rounded = np.rint(scaled)
    if np.all(np.abs(scaled - rounded) < 1e-8):
        vals = tuple(int(v) % 12 for v in rounded)
        return (vals[0], vals[1], vals[2])
    return None


def _format_fraction_val(val: float, t12: int | None = None) -> str:
    """Format a translation value nicely as a reduced fraction or decimal."""
    if t12 is not None:
        v12 = t12 % 12
        if v12 == 0:
            return ""
        frac = Fraction(v12, 12)
        return f"{frac.numerator}/{frac.denominator}"
    v = float(val) % 1.0
    if abs(v) < 1e-9 or abs(v - 1.0) < 1e-9:
        return ""
    frac = Fraction(v).limit_denominator(24)
    if abs(float(frac) - v) < 1e-6:
        return f"{frac.numerator}/{frac.denominator}"
    return f"{v:.6g}"


def format_sym_op_xyz(
    R: np.ndarray,
    t: np.ndarray,
    t_twelfths: tuple[int, int, int] | None = None,
) -> str:
    """Format (R, t) into canonical crystallographic 'x,y,z' string."""
    axes = ("x", "y", "z")
    parts: list[str] = []
    for row_idx in range(3):
        terms: list[str] = []
        for col_idx in range(3):
            coeff = int(R[row_idx, col_idx])
            if coeff == 0:
                continue
            ax = axes[col_idx]
            if coeff == 1:
                terms.append(f"+{ax}" if terms else ax)
            elif coeff == -1:
                terms.append(f"-{ax}")
            elif coeff > 0:
                terms.append(f"+{coeff}{ax}" if terms else f"{coeff}{ax}")
            else:
                terms.append(f"{coeff}{ax}")
        t12_i = t_twelfths[row_idx] if t_twelfths is not None else None
        t_str = _format_fraction_val(float(t[row_idx]), t12_i)
        if t_str:
            terms.append(f"+{t_str}" if terms else t_str)
        parts.append("".join(terms) if terms else "0")
    return ",".join(parts)


@dataclass(frozen=True)
class SymOp:
    """A crystallographic space-group symmetry operation (R, t)."""

    R: np.ndarray
    t: np.ndarray
    t_twelfths: tuple[int, int, int] | None = None
    xyz: str = ""

    def __post_init__(self) -> None:
        R_arr = np.asarray(self.R, dtype=np.int64)
        if R_arr.shape != (3, 3):
            raise ValueError(f"SymOp R must have shape (3, 3), got {R_arr.shape}")
        det = int(round(float(np.linalg.det(R_arr))))
        if det not in (1, -1):
            raise ValueError(f"SymOp rotation matrix must have det in {{+1, -1}}, got {det}")
        t_arr = _wrap_vec_mod1(np.asarray(self.t, dtype=np.float64))
        if t_arr.shape != (3,):
            raise ValueError(f"SymOp t must have shape (3,), got {t_arr.shape}")
        t12 = self.t_twelfths
        if t12 is None:
            t12 = _twelfths_from_float(t_arr)
        else:
            t12 = (int(t12[0]) % 12, int(t12[1]) % 12, int(t12[2]) % 12)
        xyz_str = self.xyz if self.xyz else format_sym_op_xyz(R_arr, t_arr, t12)
        object.__setattr__(self, "R", R_arr)
        object.__setattr__(self, "t", t_arr)
        object.__setattr__(self, "t_twelfths", t12)
        object.__setattr__(self, "xyz", xyz_str)

    def apply(self, xyz: Sequence[float]) -> np.ndarray:
        """Apply symmetry operation (R @ xyz + t) mod 1."""
        x = np.asarray(xyz, dtype=np.float64)
        return _wrap_vec_mod1(self.R @ x + self.t)

    def compose(self, other: SymOp) -> SymOp:
        """Return group composition self * other: x -> R_self (R_other x + t_other) + t_self."""
        R_new = self.R @ other.R
        if self.t_twelfths is not None and other.t_twelfths is not None:
            t12_vec = self.R @ np.array(other.t_twelfths, dtype=np.int64) + np.array(
                self.t_twelfths, dtype=np.int64
            )
            t12_new = (int(t12_vec[0]) % 12, int(t12_vec[1]) % 12, int(t12_vec[2]) % 12)
            t_new = np.array(t12_new, dtype=np.float64) / 12.0
        else:
            t_new = _wrap_vec_mod1(self.R @ other.t + self.t)
            t12_new = _twelfths_from_float(t_new)
        return SymOp(R=R_new, t=t_new, t_twelfths=t12_new)


@dataclass(frozen=True)
class MagSymOp:
    """A Shubnikov magnetic space-group operation (R, t, time_reversal)."""

    R: np.ndarray
    t: np.ndarray
    time_reversal: int
    t_twelfths: tuple[int, int, int] | None = None
    xyz: str = ""

    def __post_init__(self) -> None:
        R_arr = np.asarray(self.R, dtype=np.int64)
        if R_arr.shape != (3, 3):
            raise ValueError(f"MagSymOp R must have shape (3, 3), got {R_arr.shape}")
        det = int(round(float(np.linalg.det(R_arr))))
        if det not in (1, -1):
            raise ValueError(f"MagSymOp R must have det in {{+1, -1}}, got {det}")
        tr = int(self.time_reversal)
        if tr not in (1, -1):
            raise ValueError(f"MagSymOp time_reversal must be +1 or -1, got {tr}")
        t_arr = _wrap_vec_mod1(np.asarray(self.t, dtype=np.float64))
        if t_arr.shape != (3,):
            raise ValueError(f"MagSymOp t must have shape (3,), got {t_arr.shape}")
        t12 = self.t_twelfths
        if t12 is None:
            t12 = _twelfths_from_float(t_arr)
        else:
            t12 = (int(t12[0]) % 12, int(t12[1]) % 12, int(t12[2]) % 12)
        xyz_str = self.xyz if self.xyz else f"{format_sym_op_xyz(R_arr, t_arr, t12)},{tr:+d}"
        object.__setattr__(self, "R", R_arr)
        object.__setattr__(self, "t", t_arr)
        object.__setattr__(self, "time_reversal", tr)
        object.__setattr__(self, "t_twelfths", t12)
        object.__setattr__(self, "xyz", xyz_str)

    def apply(self, xyz: Sequence[float]) -> np.ndarray:
        """Apply spatial part (R @ xyz + t) mod 1."""
        x = np.asarray(xyz, dtype=np.float64)
        return _wrap_vec_mod1(self.R @ x + self.t)

    def transform_moment(self, m: Sequence[float]) -> np.ndarray:
        """Transform axial magnetic moment m -> tr * det(R) * R @ m."""
        det = int(round(float(np.linalg.det(self.R))))
        return float(self.time_reversal * det) * (self.R @ np.asarray(m, dtype=np.float64))


@dataclass(frozen=True)
class LatticeConstraints:
    """Lattice parameter ties, fixed angles, and validation rules for a space group."""

    crystal_system: str
    unique_axis: str | None
    rhombohedral_hexagonal: str | None
    tied_lengths: dict[str, str]
    tied_angles: dict[str, str]
    fixed_angles: dict[str, float]
    free_params: tuple[str, ...]
    default_omitted_angles: dict[str, float] = field(
        default_factory=lambda: {"al": 90.0, "be": 90.0, "ga": 90.0}
    )

    def apply_defaults(
        self,
        cell_params: Mapping[str, float],
        use_system_angles: bool = True,
    ) -> dict[str, float]:
        """Populate omitted lengths (from ties) and omitted angles (system or 90 deg TOPAS Tlat_prms)."""
        if "a" not in cell_params or cell_params["a"] is None:
            raise ValueError("Lattice parameter 'a' is required.")
        out: dict[str, float] = {"a": float(cell_params["a"])}

        for k in ("b", "c"):
            val = cell_params.get(k)
            if val is not None:
                out[k] = float(val)
            elif k in self.tied_lengths:
                out[k] = out[self.tied_lengths[k]]
            else:
                raise ValueError(f"Lattice parameter {k!r} is required for {self.crystal_system}.")

        for ang in ("al", "be", "ga"):
            val = cell_params.get(ang)
            if val is not None:
                out[ang] = float(val)
            elif use_system_angles and ang in self.fixed_angles:
                out[ang] = float(self.fixed_angles[ang])
            elif use_system_angles and ang in self.tied_angles:
                base_ang = self.tied_angles[ang]
                out[ang] = out.get(base_ang, float(self.default_omitted_angles[ang]))
            else:
                out[ang] = float(self.default_omitted_angles[ang])

        self.validate_cell(out["a"], out["b"], out["c"], out["al"], out["be"], out["ga"])
        return out

    @staticmethod
    def validate_cell(
        a: float,
        b: float,
        c: float,
        al: float,
        be: float,
        ga: float,
    ) -> None:
        """Validate cell positivity and positive-definiteness of the metric tensor."""
        vals = (float(a), float(b), float(c), float(al), float(be), float(ga))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite unit-cell parameters: {vals}")
        if vals[0] <= 0.0 or vals[1] <= 0.0 or vals[2] <= 0.0:
            raise ValueError(f"Unit-cell edge lengths must be positive, got {(a, b, c)}")
        if not (0.0 < vals[3] < 180.0 and 0.0 < vals[4] < 180.0 and 0.0 < vals[5] < 180.0):
            raise ValueError(f"Unit-cell angles must be in (0, 180), got {(al, be, ga)}")
        ca = math.cos(math.radians(vals[3]))
        cb = math.cos(math.radians(vals[4]))
        cg = math.cos(math.radians(vals[5]))
        det_norm = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
        if det_norm <= 1e-12:
            raise ValueError(
                f"Invalid unit cell: metric determinant factor {det_norm:.6g} <= 0 for angles {(al, be, ga)}"
            )


def _parse_number_token(tok: str) -> float:
    """Parse rational ('1/3', '-0.5', '+1/4') into float."""
    if "/" in tok:
        num_s, den_s = tok.split("/", 1)
        den = float(den_s)
        if den == 0.0:
            raise ValueError(f"Division by zero in symmetry translation {tok!r}")
        return float(num_s) / den
    return float(tok)


def parse_sym_op(op_spec: str | tuple[Sequence[Sequence[int | float]], Sequence[float]]) -> SymOp:
    """Parse an 'x,y,z' symmetry expression or (R, t) pair into a SymOp."""
    if isinstance(op_spec, SymOp):
        return op_spec
    if not isinstance(op_spec, str):
        if isinstance(op_spec, (tuple, list)) and len(op_spec) == 2:
            R_arr = np.rint(np.asarray(op_spec[0], dtype=np.float64)).astype(np.int64)
            if not np.allclose(op_spec[0], R_arr, atol=1e-9):
                raise ValueError(f"Rotation matrix must be integer: {op_spec[0]!r}")
            t_arr = np.asarray(op_spec[1], dtype=np.float64)
            return SymOp(R=R_arr, t=t_arr)
        raise ValueError(f"Unsupported symmetry operator specification: {op_spec!r}")

    parts = [p.strip() for p in op_spec.split(",")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError(f"Symmetry operator string must have 3 comma-separated components: {op_spec!r}")

    R = np.zeros((3, 3), dtype=np.int64)
    t = np.zeros(3, dtype=np.float64)
    term_re = re.compile(r"([+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?\*?)?[xyz]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)")
    var_map = {"x": 0, "y": 1, "z": 2}

    for row_idx, comp in enumerate(parts):
        expr = re.sub(r"\s+", "", comp.lower())
        pos = 0
        if not expr:
            raise ValueError(f"Empty component in symmetry operator {op_spec!r}")
        while pos < len(expr):
            m = term_re.match(expr, pos)
            if m is None or not m.group(0):
                raise ValueError(f"Invalid syntax in symmetry operator {op_spec!r} near {expr[pos:]!r}")
            tok = m.group(0)
            pos = m.end()
            if tok[-1] in var_map:
                col = var_map[tok[-1]]
                coef_s = tok[:-1].rstrip("*")
                if coef_s in ("", "+"):
                    coef = 1
                elif coef_s == "-":
                    coef = -1
                else:
                    coef_f = _parse_number_token(coef_s)
                    coef = int(round(coef_f))
                    if abs(coef_f - coef) > 1e-8:
                        raise ValueError(f"Non-integer coordinate coefficient in {op_spec!r}")
                R[row_idx, col] += coef
            else:
                t[row_idx] += _parse_number_token(tok)

    return SymOp(R=R, t=t)


def _close_group_twelfths(generators: Sequence[tuple[np.ndarray, tuple[int, int, int]]]) -> list[SymOp]:
    """Run exact BFS group closure modulo 12 on integer rotation matrices & twelfth translations."""
    eye = np.eye(3, dtype=np.int64)
    seen: dict[tuple[tuple[int, ...], tuple[int, int, int]], tuple[np.ndarray, tuple[int, int, int]]] = {}
    queue: list[tuple[np.ndarray, tuple[int, int, int]]] = []

    def _add(R: np.ndarray, t12: tuple[int, int, int]) -> None:
        t_mod = (int(t12[0]) % 12, int(t12[1]) % 12, int(t12[2]) % 12)
        key = (tuple(int(v) for v in R.ravel()), t_mod)
        if key not in seen:
            item = (R, t_mod)
            seen[key] = item
            queue.append(item)

    _add(eye, (0, 0, 0))
    for R_g, t_g in generators:
        _add(np.asarray(R_g, dtype=np.int64), t_g)

    idx = 0
    while idx < len(queue):
        R1, t1 = queue[idx]
        idx += 1
        t1_arr = np.array(t1, dtype=np.int64)
        for R2, t2 in list(seen.values()):
            Rn = R1 @ R2
            tn = R1 @ np.array(t2, dtype=np.int64) + t1_arr
            _add(Rn, (int(tn[0]) % 12, int(tn[1]) % 12, int(tn[2]) % 12))
            if len(seen) > 384:
                raise ValueError("Group closure exceeded 384 operators; check generators.")

    return [
        SymOp(R=R, t=np.array(t12, dtype=np.float64) / 12.0, t_twelfths=t12)
        for R, t12 in seen.values()
    ]


def _close_group_float(ops: Sequence[SymOp], tol: float = _OP_TOL) -> list[SymOp]:
    """Run BFS group closure modulo 1 on general float SymOps."""
    eye = SymOp(R=np.eye(3, dtype=np.int64), t=np.zeros(3, dtype=np.float64))
    by_R: dict[tuple[int, ...], list[SymOp]] = {}
    ordered: list[SymOp] = []

    def _add(op: SymOp) -> bool:
        r_key = tuple(int(v) for v in op.R.ravel())
        bucket = by_R.setdefault(r_key, [])
        for existing in bucket:
            diff = op.t - existing.t
            diff -= np.round(diff)
            if np.all(np.abs(diff) < tol):
                return False
        bucket.append(op)
        ordered.append(op)
        return True

    _add(eye)
    for op in ops:
        _add(op)

    idx = 0
    while idx < len(ordered):
        op1 = ordered[idx]
        idx += 1
        for op2 in list(ordered):
            _add(op1.compose(op2))
            if len(ordered) > 384:
                raise ValueError("Group closure exceeded 384 operators; generators do not form finite space group.")
    return ordered


def parse_hall_symbol(hall_str: str) -> list[SymOp]:
    """Parse an IT Vol. B §1.4 Hall symbol into its closed list of SymOps."""
    raw = hall_str.strip()
    if not raw:
        raise ValueError("Empty Hall symbol.")

    origin = np.zeros(3, dtype=np.int64)
    m_orig = re.search(r"\(([^)]+)\)\s*$", raw)
    if m_orig:
        orig_parts = m_orig.group(1).strip().split()
        if len(orig_parts) != 3:
            raise ValueError(f"Invalid Hall origin shift in {hall_str!r}")
        try:
            origin = np.array([int(x) for x in orig_parts], dtype=np.int64)
        except ValueError as exc:
            raise ValueError(f"Invalid Hall origin shift in {hall_str!r}") from exc
        raw = raw[: m_orig.start()].strip()

    parts = raw.split()
    if len(parts) < 2:
        raise ValueError(f"Hall symbol must contain lattice and at least one generator: {hall_str!r}")

    lat_tok = parts[0]
    inv_orig = lat_tok.startswith("-")
    lat_char = lat_tok[1:] if inv_orig else lat_tok
    if lat_char not in _HALL_LATTICE_TWELFTHS:
        raise ValueError(f"Invalid Hall lattice symbol {lat_tok!r} in {hall_str!r}")

    gens: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    if inv_orig:
        gens.append((-_HALL_ROT_1, (0, 0, 0)))
    for lt in _HALL_LATTICE_TWELFTHS[lat_char]:
        gens.append((_HALL_ROT_1, lt))

    prev_n = 1
    for idx, tok in enumerate(parts[1:]):
        inv = tok.startswith("-")
        rest = tok[1:] if inv else tok
        if not rest or rest[0] not in ("1", "2", "3", "4", "6"):
            raise ValueError(f"Invalid Hall generator token {tok!r} in {hall_str!r}")
        n = int(rest[0])
        rest = rest[1:]

        axis: str
        if rest and rest[0] in ("x", "y", "z", "*", "'", '"'):
            axis = rest[0]
            rest = rest[1:]
        else:
            if idx == 0:
                axis = "z"
            elif idx == 1:
                if prev_n in (3, 6):
                    axis = "'"
                elif n == 2:
                    axis = "x"
                else:
                    axis = "z"
            else:
                axis = "*" if n == 3 else "z"

        t12 = np.zeros(3, dtype=np.int64)
        if n in (3, 4, 6) and rest and rest[0].isdigit():
            k = int(rest[0])
            if not (1 <= k < n):
                raise ValueError(f"Invalid Hall screw order {tok!r} in {hall_str!r}")
            rest = rest[1:]
            if axis not in ("x", "y", "z"):
                raise ValueError(f"Screw axis requires x/y/z in {tok!r} ({hall_str!r})")
            ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
            t12[ax_idx] += (k * 12) // n

        for ch in rest:
            if ch not in _HALL_SUBSCRIPTS:
                raise ValueError(f"Invalid Hall translation subscript {ch!r} in {tok!r} ({hall_str!r})")
            t12 += np.array(_HALL_SUBSCRIPTS[ch], dtype=np.int64)

        if n == 1:
            R = _HALL_ROT_1.copy()
        elif n == 2:
            if axis in _HALL_ROT_2:
                R = _HALL_ROT_2[axis].copy()
            else:
                raise ValueError(f"Invalid 2-fold axis {axis!r} in {tok!r}")
        elif n == 3:
            if axis not in _HALL_ROT_3:
                raise ValueError(f"Invalid 3-fold axis {axis!r} in {tok!r}")
            R = _HALL_ROT_3[axis].copy()
        elif n == 4:
            if axis not in _HALL_ROT_4:
                raise ValueError(f"Invalid 4-fold axis {axis!r} in {tok!r}")
            R = _HALL_ROT_4[axis].copy()
        else:  # n == 6
            if axis not in _HALL_ROT_6:
                raise ValueError(f"Invalid 6-fold axis {axis!r} in {tok!r}")
            R = _HALL_ROT_6[axis].copy()

        if inv:
            R = -R
        gens.append((R, (int(t12[0]) % 12, int(t12[1]) % 12, int(t12[2]) % 12)))
        prev_n = n

    closed = _close_group_twelfths(gens)
    if np.any(origin != 0):
        shifted: list[SymOp] = []
        for op in closed:
            t12_old = np.array(op.t_twelfths, dtype=np.int64)
            t12_new_arr = t12_old + (_HALL_ROT_1 - op.R) @ origin
            t12_new = (
                int(t12_new_arr[0]) % 12,
                int(t12_new_arr[1]) % 12,
                int(t12_new_arr[2]) % 12,
            )
            shifted.append(SymOp(R=op.R, t=np.array(t12_new, dtype=np.float64) / 12.0, t_twelfths=t12_new))
        return shifted
    return closed


def _infer_centering_from_ops(ops: Sequence[SymOp]) -> tuple[str, np.ndarray]:
    """Extract pure centering translation vectors (R == I) and centering letter."""
    eye = np.eye(3, dtype=np.int64)
    pure = [op.t for op in ops if np.array_equal(op.R, eye)]
    if not pure:
        pure_arr = np.zeros((1, 3), dtype=np.float64)
    else:
        # Sort so (0, 0, 0) comes first
        pure_sorted = sorted(pure, key=lambda v: (float(v[0]), float(v[1]), float(v[2])))
        pure_arr = np.vstack(pure_sorted)

    n_c = len(pure_arr)
    if n_c == 1:
        return "P", pure_arr

    def _has(target: tuple[float, float, float]) -> bool:
        tgt = np.array(target, dtype=np.float64)
        for v in pure_arr:
            d = v - tgt
            d -= np.round(d)
            if np.all(np.abs(d) < 1e-4):
                return True
        return False

    if n_c == 2:
        if _has((0.0, 0.5, 0.5)):
            return "A", pure_arr
        if _has((0.5, 0.0, 0.5)):
            return "B", pure_arr
        if _has((0.5, 0.5, 0.0)):
            return "C", pure_arr
        if _has((0.5, 0.5, 0.5)):
            return "I", pure_arr
    elif n_c == 3:
        if _has((2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)) or _has((1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0)):
            return "R", pure_arr
    elif n_c == 4:
        if _has((0.0, 0.5, 0.5)) and _has((0.5, 0.0, 0.5)) and _has((0.5, 0.5, 0.0)):
            return "F", pure_arr
    return "S", pure_arr


def _infer_point_group_and_system(
    ops: Sequence[SymOp],
    centering: str,
) -> tuple[str, str, str, str | None, str | None]:
    """Infer (crystal_system, point_group, laue_class, unique_axis, rhomb_hex) from rotation matrices."""
    rots_unique: list[np.ndarray] = []
    seen_r: set[tuple[int, ...]] = set()
    for op in ops:
        k = tuple(int(v) for v in op.R.ravel())
        if k not in seen_r:
            seen_r.add(k)
            rots_unique.append(op.R)

    has_inv = any(np.array_equal(R, -np.eye(3, dtype=np.int64)) for R in rots_unique)
    proper_rots = [R if round(float(np.linalg.det(R))) > 0 else -R for R in rots_unique]
    # Deduplicate proper_rots for Laue symmetry classification
    laue_rots: list[np.ndarray] = []
    seen_lr: set[tuple[int, ...]] = set()
    for R in proper_rots:
        k = tuple(int(v) for v in R.ravel())
        if k not in seen_lr:
            seen_lr.add(k)
            laue_rots.append(R)

    def _order(R: np.ndarray) -> int:
        cur = np.eye(3, dtype=np.int64)
        for p in range(1, 7):
            cur = cur @ R
            if np.array_equal(cur, np.eye(3, dtype=np.int64)):
                return p
        return 0

    orders_proper = [_order(R) for R in laue_rots]
    n_laue = len(laue_rots)
    n3_laue = sum(1 for o in orders_proper if o == 3)

    unique_axis: str | None = None
    rhomb_hex: str | None = None

    if n_laue >= 12 and n3_laue == 8:
        crystal_system = "cubic"
        if n_laue == 24:
            if has_inv:
                pg = "m-3m"
            elif any(round(float(np.linalg.det(R))) < 0 for R in rots_unique):
                pg = "-43m"
            else:
                pg = "432"
        else:
            pg = "m-3" if has_inv else "23"
    elif 6 in orders_proper:
        crystal_system = "hexagonal"
        if n_laue == 12:
            if has_inv:
                pg = "6/mmm"
            elif any(_order(R) == 6 and round(float(np.linalg.det(R))) > 0 for R in rots_unique):
                pg = "622"
            elif any(round(float(np.linalg.det(R))) < 0 and _order(R) == 6 for R in rots_unique):
                pg = "-6m2"
            else:
                pg = "6mm"
        else:
            if has_inv:
                pg = "6/m"
            elif any(_order(R) == 6 and round(float(np.linalg.det(R))) < 0 for R in rots_unique):
                pg = "-6"
            else:
                pg = "6"
    elif 3 in orders_proper:
        crystal_system = "trigonal"
        # Check rhombohedral axes (3-fold along [1,1,1]) vs hexagonal axes (3-fold along [0,0,1])
        three_folds = [R for R in laue_rots if _order(R) == 3]
        is_rhomb_axis = any(
            not np.array_equal(R @ np.array([0, 0, 1]), np.array([0, 0, 1])) for R in three_folds
        )
        if is_rhomb_axis:
            rhomb_hex = "r"
        elif centering == "R":
            rhomb_hex = "h"
        if n_laue == 6:
            if has_inv:
                pg = "-3m"
            elif any(round(float(np.linalg.det(R))) < 0 for R in rots_unique):
                pg = "3m"
            else:
                pg = "32"
        else:
            pg = "-3" if has_inv else "3"
    elif 4 in orders_proper:
        crystal_system = "tetragonal"
        if n_laue == 8:
            if has_inv:
                pg = "4/mmm"
            elif any(_order(R) == 4 and round(float(np.linalg.det(R))) > 0 for R in rots_unique):
                pg = "422"
            elif any(_order(R) == 4 and round(float(np.linalg.det(R))) < 0 for R in rots_unique):
                pg = "-42m"
            else:
                pg = "4mm"
        else:
            if has_inv:
                pg = "4/m"
            elif any(_order(R) == 4 and round(float(np.linalg.det(R))) < 0 for R in rots_unique):
                pg = "-4"
            else:
                pg = "4"
    elif n_laue == 4:
        crystal_system = "orthorhombic"
        if has_inv:
            pg = "mmm"
        elif any(round(float(np.linalg.det(R))) < 0 for R in rots_unique):
            pg = "mm2"
        else:
            pg = "222"
    elif n_laue == 2:
        crystal_system = "monoclinic"
        # Find the unique axis of the 2-fold / mirror normal
        two_fold = next(R for R in laue_rots if _order(R) == 2)
        diag = np.diag(two_fold)
        if diag[1] == 1:
            unique_axis = "y"
        elif diag[2] == 1:
            unique_axis = "z"
        elif diag[0] == 1:
            unique_axis = "x"
        else:
            unique_axis = "y"
        if has_inv:
            pg = "2/m"
        elif any(round(float(np.linalg.det(R))) < 0 for R in rots_unique):
            pg = "m"
        else:
            pg = "2"
    else:
        crystal_system = "triclinic"
        pg = "-1" if has_inv else "1"

    laue = _CENTROS_TO_LAUE[pg]
    return crystal_system, pg, laue, unique_axis, rhomb_hex


def _bravais_lattice(
    crystal_system: str,
    centering: str,
    rhomb_hex: str | None,
) -> str:
    """Compute Pearson Bravais lattice symbol from crystal system and centering."""
    cs = crystal_system.lower()
    c = centering.upper()
    if cs == "triclinic":
        return "aP"
    if cs == "monoclinic":
        return "mP" if c == "P" else "mS"
    if cs == "orthorhombic":
        if c == "P":
            return "oP"
        if c in ("A", "B", "C", "S"):
            return "oS"
        if c == "I":
            return "oI"
        if c == "F":
            return "oF"
    if cs == "tetragonal":
        return "tI" if c in ("I", "F") else "tP"
    if cs == "trigonal":
        if rhomb_hex in ("h", "r") or c == "R":
            return "hR"
        return "hP"
    if cs == "hexagonal":
        return "hP"
    if cs == "cubic":
        if c == "I":
            return "cI"
        if c == "F":
            return "cF"
        return "cP"
    return f"{cs[0]}{c}"


_PATCHED_SETTINGS_CACHE: dict[str, list[SymOp]] = {}


def _get_patched_ops_for_setting(
    setting: dict[str, Any],
    data_reg: DataRegistry,
) -> list[SymOp] | None:
    """Fix known corrupted settings in sg_gen.json at load time via exact group closure."""
    sid = setting["id"]
    if sid in _PATCHED_SETTINGS_CACHE:
        return _PATCHED_SETTINGS_CACHE[sid]

    if sid == "170:p65:abc":
        # P65 generator had t=(0,0,5/12) instead of (0,0,10/12)=(0,0,5/6)
        r_6c = np.array(data_reg.get_sg_data()["rotation_matrices"]["6C"], dtype=np.int64)
        ops = _close_group_twelfths([(r_6c, (0, 0, 10))])
        _PATCHED_SETTINGS_CACHE[sid] = ops
        return ops

    if sid == "179:p6522:abc":
        # P6522 generator had P6C005 instead of P6C00A (0,0,10/12)
        rot_mats = data_reg.get_sg_data()["rotation_matrices"]
        r_6c = np.array(rot_mats["6C"], dtype=np.int64)
        r_2f = np.array(rot_mats["2F"], dtype=np.int64)
        ops = _close_group_twelfths([(r_6c, (0, 0, 10)), (r_2f, (0, 0, 0))])
        _PATCHED_SETTINGS_CACHE[sid] = ops
        return ops

    if sid in ("88:f41/d:abc", "88:f41/d:2:abc"):
        # F41/d is I41/a transformed by sqrt(2) x sqrt(2) basis change P = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        ref_id = "88:i41/a:abc" if sid == "88:f41/d:abc" else "88:i41/a:2:abc"
        sg_data = data_reg.get_sg_data()
        ref_setting = next(s for s in sg_data["settings"] if s["id"] == ref_id)
        P = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=np.float64)
        Pinv = np.linalg.inv(P)
        seen: dict[tuple[tuple[int, ...], tuple[int, int, int]], SymOp] = {}
        extra_latt = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 0.0]),
        )
        for lt in extra_latt:
            for raw_op in ref_setting["ops"]:
                R_old = np.array(raw_op["R"], dtype=np.float64)
                t_old = np.array(raw_op["t_twelfths"], dtype=np.float64) / 12.0 + lt
                R_new = np.rint(Pinv @ R_old @ P).astype(np.int64)
                t_new = np.mod(Pinv @ t_old, 1.0)
                t12 = _twelfths_from_float(t_new)
                assert t12 is not None
                key = (tuple(int(v) for v in R_new.ravel()), t12)
                if key not in seen:
                    seen[key] = SymOp(
                        R=R_new,
                        t=np.array(t12, dtype=np.float64) / 12.0,
                        t_twelfths=t12,
                    )
        ops = list(seen.values())
        _PATCHED_SETTINGS_CACHE[sid] = ops
        return ops

    return None


@dataclass(frozen=True)
class SpaceGroup:
    """Crystallographic space group with operators, symmetry metadata, and lattice rules."""

    number: int | None
    hm_symbol: str
    canonical_symbol: str
    hall_symbol: str | None
    setting_id: str | None
    crystal_system: str
    laue_class: str
    point_group: str
    bravais_lattice: str
    centering: str
    centering_vectors: np.ndarray
    unique_axis: str | None
    rhombohedral_hexagonal: str | None
    axes: str | None
    ops: list[SymOp]
    is_centrosymmetric: bool
    inversion_center: np.ndarray | None
    equivalence_of_xyz: tuple[str, ...]

    @classmethod
    def _from_setting_dict(
        cls,
        setting: dict[str, Any],
        data_reg: DataRegistry,
        hall_symbol: str | None = None,
    ) -> SpaceGroup:
        patched_ops = _get_patched_ops_for_setting(setting, data_reg)
        if patched_ops is not None:
            ops = list(patched_ops)
        else:
            ops_xyz = setting.get("ops_xyz", [])
            ops = []
            for idx, raw_op in enumerate(setting["ops"]):
                t12 = tuple(int(v) % 12 for v in raw_op["t_twelfths"])
                xyz_str = ops_xyz[idx] if idx < len(ops_xyz) else ""
                ops.append(
                    SymOp(
                        R=np.array(raw_op["R"], dtype=np.int64),
                        t=np.array(t12, dtype=np.float64) / 12.0,
                        t_twelfths=(t12[0], t12[1], t12[2]),
                        xyz=xyz_str,
                    )
                )

        centering_from_ops, centering_vecs = _infer_centering_from_ops(ops)
        centering = str(setting.get("centering") or centering_from_ops)
        pg = str(setting["point_group"])
        laue = _CENTROS_TO_LAUE.get(pg)
        if laue is None:
            _, pg, laue, _, _ = _infer_point_group_and_system(ops, centering)

        cs = str(setting["crystal_system"]).lower()
        rh = setting.get("rhombohedral_hexagonal")
        bravais = _bravais_lattice(cs, centering, rh)

        inv_op = next(
            (op for op in ops if np.array_equal(op.R, -np.eye(3, dtype=np.int64))),
            None,
        )
        is_centro = bool(inv_op is not None)
        inv_center = (0.5 * inv_op.t) if inv_op is not None else None

        eq_xyz = tuple(str(x) for x in setting.get("equivalence_of_xyz", ("xyz",)))
        return cls(
            number=int(setting["sg_number"]),
            hm_symbol=str(setting["canonical_symbol"]),
            canonical_symbol=str(setting["canonical_symbol"]),
            hall_symbol=hall_symbol,
            setting_id=str(setting["id"]),
            crystal_system=cs,
            laue_class=laue,
            point_group=pg,
            bravais_lattice=bravais,
            centering=centering,
            centering_vectors=centering_vecs,
            unique_axis=setting.get("unique_axis"),
            rhombohedral_hexagonal=rh,
            axes=setting.get("axes"),
            ops=ops,
            is_centrosymmetric=is_centro,
            inversion_center=inv_center,
            equivalence_of_xyz=eq_xyz,
        )

    @classmethod
    def from_symbol(cls, sym: str, data_reg: DataRegistry | None = None) -> SpaceGroup:
        """Resolve a space group from H-M symbol, TOPAS variants, number string, or Hall symbol."""
        if not isinstance(sym, str):
            raise ValueError(f"Space-group symbol must be a string, got {type(sym).__name__}")
        reg = data_reg or get_default_registry()
        raw = sym.strip()
        if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
            raw = raw[1:-1].strip()
        if not raw:
            raise ValueError("Empty space-group symbol.")

        sg_cache: dict[str, SpaceGroup] | None = getattr(reg, "_sg_symbol_cache", None)
        if sg_cache is None:
            sg_cache = {}
            try:
                setattr(reg, "_sg_symbol_cache", sg_cache)
            except Exception:
                sg_cache = None
        if sg_cache is not None:
            cached_sg = sg_cache.get(raw)
            if cached_sg is not None:
                return cached_sg

        def _cache_sg(sg_obj: SpaceGroup) -> SpaceGroup:
            if sg_cache is not None:
                if len(sg_cache) >= 512:
                    sg_cache.clear()
                sg_cache[raw] = sg_obj
            return sg_obj

        # 0. Disambiguate spaced Hall symbols that collide with whitespace-stripped H-M screw symbols
        # (e.g. "P 4 2", "I 4 2", "P 3 2", "P 6 2" vs H-M "P42", "I42", "P32", "P62";
        # H-M never inserts a space between main axis order and its screw subscript).
        if "_" not in raw and (" " in raw or "\t" in raw):
            tokens = raw.split()
            if (
                len(tokens) == 3
                and tokens[0].lstrip("-") in ("P", "A", "B", "C", "I")
                and tokens[1] in ("3", "4", "6")
                and tokens[2] == "2"
            ):
                try:
                    ops = parse_hall_symbol(raw)
                    return _cache_sg(cls._from_ops_and_match(ops, hall_symbol=raw, hm_symbol=raw, data_reg=reg))
                except ValueError:
                    pass

        # 1. Try DataRegistry directly
        try:
            setting = reg.resolve_space_group(raw)
            return _cache_sg(cls._from_setting_dict(setting, reg))
        except ValueError:
            pass

        # 2. Try TOPAS _o_ / .sg stem normalization (p_21_o_n -> p21/n, p21on -> p21/n, fd-3mq2 -> fd-3m:2)
        compact = re.sub(r"[\s_]+", "", raw).lower()
        stem_candidates: list[str] = []
        # Replace _o_ explicitly first
        if "_o_" in raw.lower():
            stem_candidates.append(re.sub(r"_o_", "/", raw, flags=re.IGNORECASE))
        # Replace q setting suffix in .sg stem (e.g. fd-3mq2 -> fd-3m:2)
        q_norm = re.sub(r"q([12szhr])$", r":\1", compact)
        if q_norm != compact:
            stem_candidates.append(q_norm)
        if "o" in q_norm:
            stem_candidates.append(q_norm.replace("o", "/"))
        if "o" in compact:
            stem_candidates.append(compact.replace("o", "/"))

        for cand in stem_candidates:
            try:
                setting = reg.resolve_space_group(cand)
                return _cache_sg(cls._from_setting_dict(setting, reg))
            except ValueError:
                pass

        # 3. Try standalone IT Vol. B Hall symbol parser (only if whitespace-separated Hall tokens)
        if " " in raw or "\t" in raw:
            try:
                ops = parse_hall_symbol(raw)
                return _cache_sg(cls._from_ops_and_match(ops, hall_symbol=raw, hm_symbol=raw, data_reg=reg))
            except ValueError:
                pass

        raise ValueError(f"Unrecognized space group: {sym!r}")

    @classmethod
    def from_number(
        cls,
        number: int,
        setting: str | int | None = None,
        data_reg: DataRegistry | None = None,
    ) -> SpaceGroup:
        """Resolve a space group by IT number (1..230) and optional setting ('1','2','S','Z','H','R','cab', etc.)."""
        if isinstance(number, bool):
            raise ValueError(f"Space-group number cannot be bool: {number!r}")
        try:
            num = int(number)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid space-group number: {number!r}") from exc
        if not (1 <= num <= 230):
            raise ValueError(f"Space-group number must be in 1..230, got {num}")

        reg = data_reg or get_default_registry()
        if setting is None:
            return cls._from_setting_dict(reg.resolve_space_group(num), reg)

        sett_str = str(setting).strip()
        if not sett_str:
            return cls._from_setting_dict(reg.resolve_space_group(num), reg)

        # Direct suffix resolution (e.g. "227:2", "227:Z", "166:R", "166:H")
        try:
            rec = reg.resolve_space_group(f"{num}:{sett_str}")
            if int(rec["sg_number"]) == num:
                return cls._from_setting_dict(rec, reg)
        except ValueError:
            pass

        # If setting is "1" or "S" on a non-origin-choice group, or "H" on non-rhombohedral
        sett_lower = sett_str.lower()
        if sett_lower in ("1", "default") or (sett_lower == "s" and num not in _ORIGIN_24_NUMS):
            return cls._from_setting_dict(reg.resolve_space_group(num), reg)
        if sett_lower == "h" and num in _RHOMB_7_NUMS:
            return cls._from_setting_dict(reg.resolve_space_group(f"{num}:H"), reg)

        # Search matching setting by axes / symbol / id within sg_number == num
        sg_data = reg.get_sg_data()
        sett_norm = re.sub(r"[\s_]+", "", sett_lower)
        for rec in sg_data["settings"]:
            if int(rec["sg_number"]) != num:
                continue
            if str(rec.get("axes", "")).lower() == sett_norm:
                return cls._from_setting_dict(rec, reg)
            if str(rec.get("canonical_symbol", "")).lower() == sett_norm:
                return cls._from_setting_dict(rec, reg)
            if sett_norm in [re.sub(r"[\s_]+", "", a).lower() for a in rec.get("aliases", [])]:
                return cls._from_setting_dict(rec, reg)

        # Try resolving as symbol and verifying sg_number matches
        try:
            sg_obj = cls.from_symbol(sett_str, data_reg=reg)
            if sg_obj.number == num:
                return sg_obj
        except ValueError:
            pass

        raise ValueError(f"Setting {setting!r} is invalid for space group {num}")

    @classmethod
    def _from_ops_and_match(
        cls,
        ops: Sequence[SymOp],
        hall_symbol: str | None = None,
        hm_symbol: str = "custom",
        data_reg: DataRegistry | None = None,
    ) -> SpaceGroup:
        """Build a SpaceGroup from closed ops, matching against sg_gen.json if possible."""
        reg = data_reg or get_default_registry()
        ops_list = list(ops)

        # Try matching exact closed (R, t_twelfths) signature against sg_gen.json
        sig_ops: frozenset[tuple[tuple[int, ...], tuple[int, int, int]]] | None = None
        if all(op.t_twelfths is not None for op in ops_list):
            sig_ops = frozenset(
                (tuple(int(v) for v in op.R.ravel()), op.t_twelfths)  # type: ignore[arg-type]
                for op in ops_list
            )
        if sig_ops is not None:
            sig_len = len(sig_ops)
            sig_index: dict[int, dict[frozenset[Any], dict[str, Any]]] | None = getattr(reg, "_sg_sig_index", None)
            if sig_index is None:
                sig_index = {}
                try:
                    setattr(reg, "_sg_sig_index", sig_index)
                except Exception:
                    pass
            bucket = sig_index.get(sig_len)
            if bucket is None:
                len_buckets: dict[int, list[dict[str, Any]]] | None = getattr(reg, "_sg_len_buckets", None)
                if len_buckets is None:
                    sg_data = reg.get_sg_data()
                    len_buckets = {}
                    for rec in sg_data["settings"]:
                        rec_ops = _get_patched_ops_for_setting(rec, reg)
                        if rec_ops is None and hasattr(reg, "get_sg_patched_ops"):
                            sid = rec.get("id") or rec.get("setting_id") or ""
                            rec_ops = reg.get_sg_patched_ops(sid)
                        rec_len = len(rec_ops) if rec_ops is not None else len(rec["ops"])
                        len_buckets.setdefault(rec_len, []).append(rec)
                    try:
                        setattr(reg, "_sg_len_buckets", len_buckets)
                    except Exception:
                        pass
                bucket = {}
                for rec in len_buckets.get(sig_len, ()):
                    rec_ops = _get_patched_ops_for_setting(rec, reg)
                    target_len = len(rec_ops) if rec_ops is not None else len(rec["ops"])
                    if target_len != sig_len:
                        continue
                    if rec_ops is not None:
                        rec_sig = frozenset(
                            (tuple(int(v) for v in o.R.ravel()), o.t_twelfths)  # type: ignore[arg-type]
                            for o in rec_ops
                        )
                    else:
                        rec_sig = frozenset(
                            (
                                tuple(int(v) for row in o["R"] for v in row),
                                (
                                    int(o["t_twelfths"][0]) % 12,
                                    int(o["t_twelfths"][1]) % 12,
                                    int(o["t_twelfths"][2]) % 12,
                                ),
                            )
                            for o in rec["ops"]
                        )
                    bucket.setdefault(rec_sig, rec)
                sig_index[sig_len] = bucket
            matched_rec = bucket.get(sig_ops)
            if matched_rec is not None:
                return cls._from_setting_dict(matched_rec, reg, hall_symbol=hall_symbol)

        centering, centering_vecs = _infer_centering_from_ops(ops_list)
        cs, pg, laue, unique_axis, rhomb_hex = _infer_point_group_and_system(ops_list, centering)
        bravais = _bravais_lattice(cs, centering, rhomb_hex)

        inv_op = next(
            (op for op in ops_list if np.array_equal(op.R, -np.eye(3, dtype=np.int64))),
            None,
        )
        is_centro = bool(inv_op is not None)
        inv_center = (0.5 * inv_op.t) if inv_op is not None else None

        return cls(
            number=None,
            hm_symbol=hm_symbol,
            canonical_symbol=hm_symbol,
            hall_symbol=hall_symbol,
            setting_id=None,
            crystal_system=cs,
            laue_class=laue,
            point_group=pg,
            bravais_lattice=bravais,
            centering=centering,
            centering_vectors=centering_vecs,
            unique_axis=unique_axis,
            rhombohedral_hexagonal=rhomb_hex,
            axes=None,
            ops=ops_list,
            is_centrosymmetric=is_centro,
            inversion_center=inv_center,
            equivalence_of_xyz=("xyz",),
        )

    @classmethod
    def from_sym_ops(
        cls,
        ops: Sequence[str | tuple[Sequence[Sequence[int | float]], Sequence[float]] | SymOp],
        hm_symbol: str = "custom",
        data_reg: DataRegistry | None = None,
    ) -> SpaceGroup:
        """Construct a closed SpaceGroup from explicit 'x,y,z' strings or (R, t) pairs."""
        if not ops:
            raise ValueError("At least one symmetry operator is required.")
        parsed = [parse_sym_op(op) for op in ops]
        if all(op.t_twelfths is not None for op in parsed):
            closed = _close_group_twelfths(
                [(op.R, op.t_twelfths) for op in parsed]  # type: ignore[misc]
            )
        else:
            closed = _close_group_float(parsed)
        return cls._from_ops_and_match(closed, hall_symbol=None, hm_symbol=hm_symbol, data_reg=data_reg)

    def lattice_constraints(self) -> LatticeConstraints:
        """Return crystallographic lattice parameter ties, fixed angles, and free parameters."""
        cs = self.crystal_system.lower()
        tied_lengths: dict[str, str] = {}
        tied_angles: dict[str, str] = {}
        fixed_angles: dict[str, float] = {}
        free_params: tuple[str, ...]

        if cs == "triclinic":
            free_params = ("a", "b", "c", "al", "be", "ga")
        elif cs == "monoclinic":
            ua = self.unique_axis or "y"
            if ua == "y":
                fixed_angles = {"al": 90.0, "ga": 90.0}
                free_params = ("a", "b", "c", "be")
            elif ua == "z":
                fixed_angles = {"al": 90.0, "be": 90.0}
                free_params = ("a", "b", "c", "ga")
            else:  # ua == "x"
                fixed_angles = {"be": 90.0, "ga": 90.0}
                free_params = ("a", "b", "c", "al")
        elif cs == "orthorhombic":
            fixed_angles = {"al": 90.0, "be": 90.0, "ga": 90.0}
            free_params = ("a", "b", "c")
        elif cs == "tetragonal":
            tied_lengths = {"b": "a"}
            fixed_angles = {"al": 90.0, "be": 90.0, "ga": 90.0}
            free_params = ("a", "c")
        elif cs == "trigonal" and self.rhombohedral_hexagonal == "r":
            tied_lengths = {"b": "a", "c": "a"}
            tied_angles = {"be": "al", "ga": "al"}
            free_params = ("a", "al")
        elif cs in ("trigonal", "hexagonal"):
            tied_lengths = {"b": "a"}
            fixed_angles = {"al": 90.0, "be": 90.0, "ga": 120.0}
            free_params = ("a", "c")
        elif cs == "cubic":
            tied_lengths = {"b": "a", "c": "a"}
            fixed_angles = {"al": 90.0, "be": 90.0, "ga": 90.0}
            free_params = ("a",)
        else:
            free_params = ("a", "b", "c", "al", "be", "ga")

        return LatticeConstraints(
            crystal_system=cs,
            unique_axis=self.unique_axis,
            rhombohedral_hexagonal=self.rhombohedral_hexagonal,
            tied_lengths=tied_lengths,
            tied_angles=tied_angles,
            fixed_angles=fixed_angles,
            free_params=free_params,
        )

    def apply_lattice_defaults(
        self,
        cell_params: Mapping[str, float],
        use_system_angles: bool = True,
    ) -> dict[str, float]:
        """Apply lattice defaults and validate unit cell for this space group."""
        return self.lattice_constraints().apply_defaults(cell_params, use_system_angles=use_system_angles)


def _sg_number_to_crystal_system(sg_number: int) -> str:
    """Return crystal system from IT space group number 1..230."""
    if sg_number <= 2:
        return "triclinic"
    if sg_number <= 15:
        return "monoclinic"
    if sg_number <= 74:
        return "orthorhombic"
    if sg_number <= 142:
        return "tetragonal"
    if sg_number <= 167:
        return "trigonal"
    if sg_number <= 194:
        return "hexagonal"
    return "cubic"


def _compute_magnetic_type(ops: Sequence[MagSymOp]) -> str:
    """Determine exact Shubnikov type I, II, III, or IV from group operators."""
    eye = np.eye(3, dtype=np.int64)
    if all(op.time_reversal == 1 for op in ops):
        return "I"
    for op in ops:
        if op.time_reversal == -1 and np.array_equal(op.R, eye):
            if np.all(np.abs(op.t) < 1e-8):
                return "II"
    for op in ops:
        if op.time_reversal == -1 and np.array_equal(op.R, eye):
            if np.any(np.abs(op.t) >= 1e-8):
                return "IV"
    return "III"


@dataclass(frozen=True)
class ShubnikovGroup:
    """Shubnikov magnetic space group (BNS 1,651 groups) with magnetic operators."""

    bns_number: str
    sg_number: int
    bns_sub_index: int
    symbol: str
    magnetic_type: str
    centering_prefix: str
    crystal_system: str
    ops: list[MagSymOp]
    is_centrosymmetric: bool
    has_time_reversal_inv: bool

    @property
    def type(self) -> str:
        """Alias for magnetic_type ('I', 'II', 'III', or 'IV')."""
        return self.magnetic_type

    @classmethod
    def _from_shubnikov_dict(cls, rec: dict[str, Any]) -> ShubnikovGroup:
        ops_xyz = rec.get("ops_xyz", [])
        ops: list[MagSymOp] = []
        for idx, raw_op in enumerate(rec["ops"]):
            t12 = tuple(int(v) % 12 for v in raw_op["t_twelfths"])
            xyz_str = ops_xyz[idx] if idx < len(ops_xyz) else ""
            ops.append(
                MagSymOp(
                    R=np.array(raw_op["R"], dtype=np.int64),
                    t=np.array(t12, dtype=np.float64) / 12.0,
                    time_reversal=int(raw_op["tr"]),
                    t_twelfths=(t12[0], t12[1], t12[2]),
                    xyz=xyz_str,
                )
            )
        mtype = _compute_magnetic_type(ops)
        sg_num = int(rec["sg_number"])
        is_centro = any(
            np.array_equal(op.R, -np.eye(3, dtype=np.int64)) for op in ops
        )
        return cls(
            bns_number=str(rec["bns_number"]),
            sg_number=sg_num,
            bns_sub_index=int(rec["bns_sub_index"]),
            symbol=str(rec["symbol"]),
            magnetic_type=mtype,
            centering_prefix=str(rec.get("centering_prefix", "")),
            crystal_system=_sg_number_to_crystal_system(sg_num),
            ops=ops,
            is_centrosymmetric=is_centro,
            has_time_reversal_inv=(mtype == "II"),
        )

    @classmethod
    def from_symbol(cls, sym: str, data_reg: DataRegistry | None = None) -> ShubnikovGroup:
        """Resolve Shubnikov magnetic space group from BNS number or symbol."""
        if not isinstance(sym, str) and not isinstance(sym, (int, float)):
            raise ValueError(f"Invalid Shubnikov group specification: {sym!r}")
        raw = str(sym).strip()
        if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
            raw = raw[1:-1].strip()
        if not raw:
            raise ValueError("Empty Shubnikov magnetic space-group symbol.")

        reg = data_reg or get_default_registry()
        shub = reg.get_shubnikov_data()
        if raw in shub["groups"]:
            return cls._from_shubnikov_dict(shub["groups"][raw])

        # Case-sensitive match first (distinguishes e.g. P_ac vs P_Ac)
        compact = re.sub(r"\s+", "", raw)
        exact_idx, no_u_idx = reg._get_shubnikov_exact_indexes(shub)
        bns = exact_idx.get(compact)
        if bns is None:
            bns = no_u_idx.get(compact.replace("_", ""))
        if bns is not None:
            return cls._from_shubnikov_dict(shub["groups"][bns])

        # Case-insensitive fallback ONLY if unique
        ci_matches: list[str] = []
        low = compact.lower()
        low_no_u = low.replace("_", "")
        for g_bns, g_rec in shub["groups"].items():
            gsym = re.sub(r"\s+", "", str(g_rec["symbol"])).lower()
            if gsym == low or gsym.replace("_", "") == low_no_u:
                ci_matches.append(g_bns)
        if len(ci_matches) == 1:
            return cls._from_shubnikov_dict(shub["groups"][ci_matches[0]])

        # Fall back to DataRegistry resolver if unambiguous
        if not ci_matches:
            rec = reg.resolve_shubnikov_group(raw)
            return cls._from_shubnikov_dict(rec)

        raise ValueError(
            f"Ambiguous case-insensitive Shubnikov group symbol {sym!r}; matches {ci_matches}"
        )

    @classmethod
    def from_bns(cls, bns: str, data_reg: DataRegistry | None = None) -> ShubnikovGroup:
        """Resolve Shubnikov magnetic space group strictly by BNS number (e.g. '62.448')."""
        if not isinstance(bns, str):
            raise ValueError(f"BNS number must be a string like '62.448', got {bns!r}")
        raw = bns.strip().strip('"').strip()
        reg = data_reg or get_default_registry()
        shub = reg.get_shubnikov_data()
        if raw not in shub["groups"]:
            raise ValueError(f"Unknown BNS magnetic space group number: {bns!r}")
        return cls._from_shubnikov_dict(shub["groups"][raw])

    @staticmethod
    def transform_moment(m: Sequence[float], op: MagSymOp) -> np.ndarray:
        """Transform axial magnetic moment m -> op.time_reversal * det(op.R) * (op.R @ m)."""
        return op.transform_moment(m)


def crystal_axis_moment(
    m_frac: Sequence[float],
    a: float,
    b: float,
    c: float,
) -> np.ndarray:
    """Convert fractional magnetic moment (mlx, mly, mlz) to crystal-axis moments (mu_B)."""
    m = np.asarray(m_frac, dtype=np.float64)
    return np.array([m[0] * float(a), m[1] * float(b), m[2] * float(c)], dtype=np.float64)


def cartesian_moment(
    m_frac: Sequence[float],
    a: float,
    b: float,
    c: float,
    al: float = 90.0,
    be: float = 90.0,
    ga: float = 90.0,
) -> np.ndarray:
    """Convert fractional magnetic moment (mlx, mly, mlz) to Cartesian moments (mu_B) per TOPAS convention."""
    LatticeConstraints.validate_cell(a, b, c, al, be, ga)
    ca = math.cos(math.radians(al))
    cb = math.cos(math.radians(be))
    cg = math.cos(math.radians(ga))
    sg_sin = math.sin(math.radians(ga))
    ax = float(a)
    bx = float(b) * cg
    by = float(b) * sg_sin
    cx = float(c) * cb
    cy = float(c) * (ca - cb * cg) / sg_sin
    cz = math.sqrt(max(0.0, float(c) ** 2 - cx * cx - cy * cy))
    L = np.array([[ax, bx, cx], [0.0, by, cy], [0.0, 0.0, cz]], dtype=np.float64)
    return L @ np.asarray(m_frac, dtype=np.float64)
