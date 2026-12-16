"""Wyckoff site stabilizer, fractional coordinate constraints, ADP symmetry/PD, and magnetic moment constraints."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence
import weakref

import numpy as np

from crystra.crystal.symmetry import MagSymOp, ShubnikovGroup, SpaceGroup, SymOp

_SG_STAB_CACHE: dict[int, tuple[weakref.ref[SpaceGroup], dict[tuple[object, ...], tuple[list[SymOp], np.ndarray]]]] = {}
_SG_INDEX_CACHE: dict[int, tuple[weakref.ref[SpaceGroup], tuple[dict[tuple[tuple[int, ...], tuple[int, int, int]], int] | None, dict[tuple[int, ...], list[tuple[int, np.ndarray]]]]]] = {}
_SG_RT_CACHE: dict[
    int,
    tuple[
        weakref.ref[SpaceGroup],
        np.ndarray,
        np.ndarray,
        int,
        dict[tuple[int, ...], list[SymOp]],
        dict[tuple[Any, ...], Any],
        dict[tuple[Any, ...], Any],
    ],
] = {}


def clear_wyckoff_caches() -> None:
    """Clear module-level Wyckoff symmetry and ADP constraint caches at session boundaries."""
    _SG_STAB_CACHE.clear()
    _SG_INDEX_CACHE.clear()
    _SG_RT_CACHE.clear()
    _RREF_STAB_CACHE.clear()
    _FAST_PROJ_CACHE.clear()
    _CROSS_SG_SITE_CACHE.clear()
    _MULT_CACHE.clear()
    _ADP_CONSTRAINT_CACHE.clear()


def _sg_ops_sig(sg: SpaceGroup) -> tuple[Any, ...]:
    sig = getattr(sg, "_wyckoff_ops_sig", None)
    if sig is None:
        sig = tuple(
            (op.R.tobytes(), op.t_twelfths, tuple(round(float(x), 9) for x in op.t))
            for op in sg.ops
        )
        try:
            object.__setattr__(sg, "_wyckoff_ops_sig", sig)
        except Exception:
            pass
    return sig


def _get_sg_rt_entry(sg: SpaceGroup):
    sg_id = id(sg)
    entry = _SG_RT_CACHE.get(sg_id)
    if entry is None or entry[0]() is not sg:
        ops = sg.ops
        if ops:
            r_stack = np.stack([op.R.astype(np.float64) for op in ops], axis=0)
            t_stack = np.stack([op.t.astype(np.float64) for op in ops], axis=0)
        else:
            r_stack = np.empty((0, 3, 3), dtype=np.float64)
            t_stack = np.empty((0, 3), dtype=np.float64)
        eye_idx = -1
        for i, op in enumerate(ops):
            if np.array_equal(op.R, np.eye(3, dtype=np.int64)) and np.all(np.abs(op.t) < 1e-12):
                eye_idx = i
                break
        coset_cache: dict[tuple[int, ...], list[SymOp]] = {}
        site_cache: dict[tuple[Any, ...], Any] = {}
        subspace_cache: dict[tuple[Any, ...], Any] = {}
        sg_ref = weakref.ref(sg)
        try:
            weakref.finalize(sg, _SG_RT_CACHE.pop, sg_id, None)
        except TypeError:
            pass
        entry = (sg_ref, r_stack, t_stack, eye_idx, coset_cache, site_cache, subspace_cache)
        _SG_RT_CACHE[sg_id] = entry
    return entry


def _get_sg_rt_arrays(sg: SpaceGroup):
    entry = _get_sg_rt_entry(sg)
    return entry[1], entry[2], entry[3], entry[4]


def _get_sg_caches(sg: SpaceGroup):
    sg_id = id(sg)
    entry = _SG_INDEX_CACHE.get(sg_id)
    stab_entry = _SG_STAB_CACHE.get(sg_id)
    if entry is None or entry[0]() is not sg or stab_entry is None or stab_entry[0]() is not sg:
        idx_val = _build_symop_index(sg.ops)
        stab_dict: dict[tuple[object, ...], tuple[list[SymOp], np.ndarray]] = {}
        sg_ref = weakref.ref(sg)
        try:
            weakref.finalize(sg, _SG_INDEX_CACHE.pop, sg_id, None)
            weakref.finalize(sg, _SG_STAB_CACHE.pop, sg_id, None)
        except TypeError:
            pass
        _SG_INDEX_CACHE[sg_id] = (sg_ref, idx_val)
        _SG_STAB_CACHE[sg_id] = (sg_ref, stab_dict)
        return idx_val, stab_dict
    return entry[1], stab_entry[1]


def _compose_rt(
    op1: SymOp, op2: SymOp
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int] | None]:
    """Fast group product (R, t, t12) without constructing SymOp / formatting strings."""
    R_new = op1.R @ op2.R
    if op1.t_twelfths is not None and op2.t_twelfths is not None:
        t12_0 = int(R_new[0, 0]) * 0  # avoid unused; compute R1 @ t2 + t1
        r1 = op1.R
        t2 = op2.t_twelfths
        t1 = op1.t_twelfths
        t12_new = (
            (int(r1[0, 0]) * t2[0] + int(r1[0, 1]) * t2[1] + int(r1[0, 2]) * t2[2] + t1[0]) % 12,
            (int(r1[1, 0]) * t2[0] + int(r1[1, 1]) * t2[1] + int(r1[1, 2]) * t2[2] + t1[1]) % 12,
            (int(r1[2, 0]) * t2[0] + int(r1[2, 1]) * t2[1] + int(r1[2, 2]) * t2[2] + t1[2]) % 12,
        )
        return R_new, np.empty(0, dtype=np.float64), t12_new
    t_new = np.mod(op1.R @ op2.t + op1.t, 1.0)
    return R_new, t_new, None


_SNAP_TOL = 1e-12
_RREF_TOL = 1e-8
_COORD_NAMES = ("x", "y", "z")
_ADP_NAMES = ("u11", "u22", "u33", "u12", "u13", "u23")
_MOMENT_NAMES = ("mx", "my", "mz")


def wrap_frac(xyz: Sequence[float], snap_tol: float = _SNAP_TOL) -> np.ndarray:
    """Wrap fractional coordinates into [0, 1), snapping values near 0 or 1 to 0.0."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == 3:
        hi = 1.0 - snap_tol
        v0 = float(arr[0]) % 1.0
        v1 = float(arr[1]) % 1.0
        v2 = float(arr[2]) % 1.0
        return np.array(
            [
                0.0 if (v0 < snap_tol or v0 > hi) else v0,
                0.0 if (v1 < snap_tol or v1 > hi) else v1,
                0.0 if (v2 < snap_tol or v2 > hi) else v2,
            ],
            dtype=np.float64,
        )
    out = np.mod(arr, 1.0)
    mask = (out < snap_tol) | (out > (1.0 - snap_tol))
    if np.any(mask):
        out[mask] = 0.0
    return out


def periodic_diff(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Minimum-image difference (a - b) on the 3-torus [0, 1)^3."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return diff - np.round(diff)


def _format_scalar(val: float, snap: float = 1e-9) -> str:
    """Format a scalar coefficient/constant cleanly using exact fractions when close."""
    if abs(val) < snap:
        return "0.0"
    frac = Fraction(float(val)).limit_denominator(24)
    if abs(float(frac) - val) < 1e-7:
        if frac.denominator == 1:
            return f"{frac.numerator}.0"
        return f"{frac.numerator}/{frac.denominator}"
    return f"{val:.6g}"


def _format_linear_expr(
    coeffs: Sequence[float],
    free_indices: Sequence[int],
    var_names: Sequence[str],
    const: float = 0.0,
) -> str:
    """Format an affine linear expression const + sum(coeff_j * var_j)."""
    terms: list[str] = []
    if abs(const) >= 1e-9:
        c_str = _format_scalar(const)
        if c_str.endswith(".0"):
            c_int = int(round(const))
            c_str = str(c_int) if c_int == 0 else c_str
        terms.append(c_str)

    for free_pos, col_idx in enumerate(free_indices):
        c = float(coeffs[free_pos])
        if abs(c) < 1e-9:
            continue
        vname = var_names[col_idx]
        if abs(c - 1.0) < 1e-9:
            terms.append(f"+{vname}" if terms else vname)
        elif abs(c + 1.0) < 1e-9:
            terms.append(f"-{vname}")
        else:
            frac = Fraction(c).limit_denominator(24)
            if abs(float(frac) - c) < 1e-7:
                if frac.denominator == 1:
                    c_str = str(frac.numerator)
                else:
                    c_str = f"({frac.numerator}/{frac.denominator})" if frac.numerator < 0 else f"{frac.numerator}/{frac.denominator}"
            else:
                c_str = f"{c:.6g}"
            if c > 0 and terms:
                terms.append(f"+{c_str}*{vname}")
            else:
                terms.append(f"{c_str}*{vname}")

    return "".join(terms) if terms else "0.0"


def _rref_right_to_left(
    A: np.ndarray,
    b: np.ndarray | None = None,
    var_names: Sequence[str] = _COORD_NAMES,
    tol: float = _RREF_TOL,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, dict[str, str]]:
    """
    Solve A u = b via right-to-left RREF so earlier variables remain free when coupled.

    Returns (free_indices, basis_matrix (n, k), offset (n,), constraints_dict).
    """
    n_vars = A.shape[1]
    if A.shape[0] == 0:
        free_idx = tuple(range(n_vars))
        return free_idx, np.eye(n_vars, dtype=np.float64), np.zeros(n_vars, dtype=np.float64), {}

    b_vec = np.zeros(A.shape[0], dtype=np.float64) if b is None else np.asarray(b, dtype=np.float64)
    # Reverse columns so earlier variables (x, or u11..u33) are least-preferred as pivots -> preferred free
    A_rev = np.asarray(A[:, ::-1], dtype=np.float64)
    M = np.column_stack([A_rev, b_vec]).astype(np.float64)

    # Row-normalize by A-part norm for clean pivot tolerance
    for r in range(M.shape[0]):
        row_scale = float(np.max(np.abs(M[r, :n_vars])))
        if row_scale > tol:
            M[r, :] /= row_scale

    pivot_row = 0
    pivot_rev_cols: list[int] = []
    for col in range(n_vars):
        if pivot_row >= M.shape[0]:
            break
        rel_idx = int(np.argmax(np.abs(M[pivot_row:, col])))
        best_row = pivot_row + rel_idx
        if abs(M[best_row, col]) <= tol:
            continue
        if best_row != pivot_row:
            M[[pivot_row, best_row]] = M[[best_row, pivot_row]]
        M[pivot_row, :] /= M[pivot_row, col]
        for r in range(M.shape[0]):
            if r != pivot_row and abs(M[r, col]) > tol:
                M[r, :] -= M[r, col] * M[pivot_row, :]
        pivot_rev_cols.append(col)
        pivot_row += 1

    # Map back from reversed columns to original variable indices
    pivot_orig_to_row: dict[int, int] = {
        (n_vars - 1 - rev_col): r for r, rev_col in enumerate(pivot_rev_cols)
    }
    free_indices = tuple(j for j in range(n_vars) if j not in pivot_orig_to_row)
    free_dof = len(free_indices)

    offset = np.zeros(n_vars, dtype=np.float64)
    basis = np.zeros((n_vars, free_dof), dtype=np.float64)
    for k_idx, j_free in enumerate(free_indices):
        basis[j_free, k_idx] = 1.0

    constraints: dict[str, str] = {}
    for j_piv in sorted(pivot_orig_to_row.keys()):
        r = pivot_orig_to_row[j_piv]
        const_val = float(M[r, n_vars])
        if abs(const_val) < tol:
            const_val = 0.0
        offset[j_piv] = const_val
        row_free_coeffs = np.zeros(free_dof, dtype=np.float64)
        for k_idx, j_free in enumerate(free_indices):
            rev_free = n_vars - 1 - j_free
            c = -float(M[r, rev_free])
            if abs(c) < tol:
                c = 0.0
            basis[j_piv, k_idx] = c
            row_free_coeffs[k_idx] = c
        constraints[var_names[j_piv]] = _format_linear_expr(
            row_free_coeffs, free_indices, var_names, const=const_val
        )

    return free_indices, basis, offset, constraints


@dataclass(frozen=True)
class SiteSymmetryResult:
    """Result of Wyckoff site stabilizer and coordinate symmetry analysis."""

    stabilizer_ops: list[SymOp]
    orbit: np.ndarray
    multiplicity: int
    is_special: bool
    xyz_projected: np.ndarray
    free_dof: int
    free_indices: tuple[int, ...]
    free_names: tuple[str, ...]
    basis_matrix: np.ndarray
    offset: np.ndarray
    constraints: dict[str, str]

    def eval_xyz(self, free_params: Sequence[float]) -> np.ndarray:
        """Evaluate constrained fractional coordinates [x, y, z] in [0, 1) from free parameters."""
        if self.free_dof == 0:
            return wrap_frac(self.offset)
        p = np.asarray(free_params, dtype=np.float64)
        if p.shape != (self.free_dof,):
            raise ValueError(f"Expected {self.free_dof} free parameter(s), got shape {p.shape}")
        return wrap_frac(self.offset + self.basis_matrix @ p)


def _op_match_index(
    R: np.ndarray,
    t: np.ndarray,
    t12: tuple[int, int, int] | None,
    by_r_t12: dict[tuple[tuple[int, ...], tuple[int, int, int]], int] | None,
    by_r: dict[tuple[int, ...], list[tuple[int, np.ndarray]]],
) -> int | None:
    """Find the index of (R, t) in an indexed SymOp sequence."""
    r_key = tuple(int(v) for v in R.ravel())
    if by_r_t12 is not None and t12 is not None:
        return by_r_t12.get((r_key, t12))
    for idx, t_existing in by_r.get(r_key, ()):
        if np.all(np.abs(periodic_diff(t, t_existing)) < 1e-6):
            return idx
    return None


def _build_symop_index(
    ops: Sequence[SymOp],
) -> tuple[
    dict[tuple[tuple[int, ...], tuple[int, int, int]], int] | None,
    dict[tuple[int, ...], list[tuple[int, np.ndarray]]],
]:
    """Build lookup maps for SymOp sequences."""
    all_t12 = all(op.t_twelfths is not None for op in ops)
    by_r_t12: dict[tuple[tuple[int, ...], tuple[int, int, int]], int] | None = (
        {} if all_t12 else None
    )
    by_r: dict[tuple[int, ...], list[tuple[int, np.ndarray]]] = {}
    for idx, op in enumerate(ops):
        r_key = tuple(int(v) for v in op.R.ravel())
        by_r.setdefault(r_key, []).append((idx, op.t))
        if by_r_t12 is not None and op.t_twelfths is not None:
            by_r_t12[(r_key, op.t_twelfths)] = idx
    return by_r_t12, by_r


def _close_subgroup_in_sg(
    seeds: Sequence[SymOp],
    sg_ops: Sequence[SymOp],
    by_r_t12: dict[tuple[tuple[int, ...], tuple[int, int, int]], int] | None,
    by_r: dict[tuple[int, ...], list[tuple[int, np.ndarray]]],
) -> list[SymOp]:
    """Close a set of seed operators under group composition within sg_ops."""
    eye3 = np.eye(3, dtype=np.int64)
    zero_t = np.zeros(3, dtype=np.float64)
    closed: list[SymOp] = []
    seen_indices: set[int] = set()

    def _add_op(cand: SymOp) -> None:
        m_idx = _op_match_index(cand.R, cand.t, cand.t_twelfths, by_r_t12, by_r)
        if m_idx is not None and m_idx not in seen_indices:
            seen_indices.add(m_idx)
            closed.append(sg_ops[m_idx])

    id_idx = _op_match_index(eye3, zero_t, (0, 0, 0), by_r_t12, by_r)
    if id_idx is not None:
        seen_indices.add(id_idx)
        closed.append(sg_ops[id_idx])
    else:
        closed.append(SymOp(R=eye3, t=zero_t, t_twelfths=(0, 0, 0)))

    for s in seeds:
        _add_op(s)

    q_idx = 0
    while q_idx < len(closed):
        op1 = closed[q_idx]
        q_idx += 1
        for op2 in list(closed):
            R_n, t_n, t12_n = _compose_rt(op1, op2)
            m_idx = _op_match_index(R_n, t_n, t12_n, by_r_t12, by_r)
            if m_idx is not None and m_idx not in seen_indices:
                seen_indices.add(m_idx)
                closed.append(sg_ops[m_idx])
    return closed


def _op_preserves_unfixed_axes(op: SymOp, fixed_mask: Sequence[bool]) -> bool:
    """Return True iff op acts as identity on every unfixed coordinate axis."""
    eye3 = np.eye(3, dtype=np.int64)
    for i in range(3):
        if not fixed_mask[i]:
            if not np.array_equal(op.R[:, i], eye3[:, i]):
                return False
            if not np.array_equal(op.R[i, :], eye3[i, :]):
                return False
    return True


_RREF_STAB_CACHE: dict[tuple[Any, ...], Any] = {}


def _solve_stabilizer_linear_system(
    stabilizer: Sequence[SymOp],
    x_wrapped: np.ndarray,
    fixed_mask: Sequence[bool] | None = None,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, dict[str, str], np.ndarray, float]:
    """
    Build and solve (R - I) u = n - t (plus optional fixed_mask) on x_wrapped.

    Returns (free_indices, basis_matrix, offset, constraints, xyz_proj, max_residual).
    """
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    eye_f = np.eye(3, dtype=np.float64)
    rref_key_parts: list[tuple[Any, ...]] | None = [] if fixed_mask is None else None
    for op in stabilizer:
        R_f = op.R.astype(np.float64)
        n_shift = np.round(R_f @ x_wrapped + op.t - x_wrapped)
        if rref_key_parts is not None:
            rref_key_parts.append((op.R.tobytes(), float(op.t[0]), float(op.t[1]), float(op.t[2]), int(n_shift[0]), int(n_shift[1]), int(n_shift[2])))
        A_blk = R_f - eye_f
        b_blk = n_shift - op.t
        for r in range(3):
            if np.any(np.abs(A_blk[r]) > 1e-10) or abs(b_blk[r]) > 1e-10:
                rows_A.append(A_blk[r])
                rows_b.append(float(b_blk[r]))

    rref_res = None
    if rref_key_parts is not None:
        rref_key = tuple(rref_key_parts)
        rref_res = _RREF_STAB_CACHE.get(rref_key)
    else:
        rref_key = ()

    if rref_res is not None:
        free_indices, basis_matrix, offset, constraints, A_mat, b_vec = rref_res
    else:
        if fixed_mask is not None:
            for i in range(3):
                if fixed_mask[i]:
                    row = np.zeros(3, dtype=np.float64)
                    row[i] = 1.0
                    rows_A.append(row)
                    rows_b.append(float(x_wrapped[i]))

        if rows_A:
            A_mat = np.vstack(rows_A)
            b_vec = np.asarray(rows_b, dtype=np.float64)
        else:
            A_mat = np.zeros((0, 3), dtype=np.float64)
            b_vec = np.zeros(0, dtype=np.float64)

        free_indices, basis_matrix, offset, constraints = _rref_right_to_left(
            A_mat, b_vec, var_names=_COORD_NAMES
        )
        if rref_key_parts is not None:
            if len(_RREF_STAB_CACHE) > 2048:
                _RREF_STAB_CACHE.clear()
            _RREF_STAB_CACHE[rref_key] = (free_indices, basis_matrix, offset, constraints, A_mat, b_vec)

    if free_indices:
        free_vals = np.array([x_wrapped[i] for i in free_indices], dtype=np.float64)
        x_raw = offset + basis_matrix @ free_vals
    else:
        x_raw = offset.copy()
    xyz_proj = wrap_frac(x_raw)

    lin_res = float(np.max(np.abs(A_mat @ x_raw - b_vec))) if A_mat.shape[0] > 0 else 0.0
    torus_res = max(
        (float(np.max(np.abs(periodic_diff(op.R @ xyz_proj + op.t, xyz_proj)))) for op in stabilizer),
        default=0.0,
    )
    return free_indices, basis_matrix, offset, constraints, xyz_proj, max(lin_res, torus_res)


def _find_closed_site_stabilizer(
    sg: SpaceGroup,
    x_wrapped: np.ndarray,
    tol: float = 1e-4,
    break_on_unfixed: bool = False,
    fixed_mask: Sequence[bool] | None = None,
) -> tuple[list[SymOp], np.ndarray]:
    """
    Find a subgroup-closed stabilizer of x_wrapped within sg.ops with a consistent fixed-point system.

    Handles near-tol boundary points by closing generator products under composition,
    verifying consistency of (R - I) x = n - t, and pruning farthest candidates if an
    extreme pathological tol causes inconsistency.
    """
    x_key = tuple(round(float(v), 12) for v in x_wrapped)
    cache_key = (
        x_key,
        float(tol),
        bool(break_on_unfixed),
        tuple(bool(b) for b in fixed_mask) if fixed_mask is not None else None,
    )
    (by_r_t12, by_r), stab_cache = _get_sg_caches(sg)
    cached = stab_cache.get(cache_key)
    if cached is not None:
        return list(cached[0]), cached[1].copy()

    r_stack, t_stack, _eye_idx, _coset_cache = _get_sg_rt_arrays(sg)
    candidates: list[tuple[float, int, SymOp]] = []
    if r_stack.shape[0] > 0:
        diffs = (r_stack @ x_wrapped) + t_stack - x_wrapped
        diffs -= np.round(diffs)
        dists_arr = np.max(np.abs(diffs), axis=1)
        hits = np.flatnonzero(dists_arr < tol)
        if hits.size == 1 and _eye_idx >= 0 and int(hits[0]) == _eye_idx:
            return [sg.ops[_eye_idx]], x_wrapped.copy()
        for idx in hits:
            idx_i = int(idx)
            op = sg.ops[idx_i]
            if break_on_unfixed and fixed_mask is not None and not _op_preserves_unfixed_axes(op, fixed_mask):
                continue
            candidates.append((float(dists_arr[idx_i]), idx_i, op))

    candidates.sort(key=lambda item: (item[0], item[1]))

    while candidates:
        seeds = [item[2] for item in candidates]
        closed = _close_subgroup_in_sg(seeds, sg.ops, by_r_t12, by_r)
        if break_on_unfixed and fixed_mask is not None:
            if not all(_op_preserves_unfixed_axes(op, fixed_mask) for op in closed):
                candidates.pop()
                continue

        _, _, _, _, x_geom, max_res = _solve_stabilizer_linear_system(
            closed, x_wrapped, fixed_mask=None
        )
        prox_ok = True
        if tol < 0.25:
            prox_ok = float(np.max(np.abs(periodic_diff(x_geom, x_wrapped)))) <= max(4.0 * tol, 1e-6)
        if max_res < 1e-7 and prox_ok:
            if not (break_on_unfixed and fixed_mask is not None):
                exact_ops = [
                    op
                    for op in sg.ops
                    if float(np.max(np.abs(periodic_diff(op.R @ x_geom + op.t, x_geom)))) < 1e-9
                ]
                if len(exact_ops) > len(closed):
                    expanded = _close_subgroup_in_sg(exact_ops, sg.ops, by_r_t12, by_r)
                    _, _, _, _, x_geom2, res2 = _solve_stabilizer_linear_system(
                        expanded, x_geom, fixed_mask=None
                    )
                    if res2 < 1e-7 and float(np.max(np.abs(periodic_diff(x_geom2, x_geom)))) < 1e-8:
                        stab_cache[cache_key] = (list(expanded), x_geom2.copy())
                        return expanded, x_geom2
            stab_cache[cache_key] = (list(closed), x_geom.copy())
            return closed, x_geom

        if len(candidates) <= 1:
            break
        candidates.pop()

    eye3 = np.eye(3, dtype=np.int64)
    id_idx = _op_match_index(eye3, np.zeros(3, dtype=np.float64), (0, 0, 0), by_r_t12, by_r)
    id_op = sg.ops[id_idx] if id_idx is not None else SymOp(R=eye3, t=np.zeros(3), t_twelfths=(0, 0, 0))
    res_fallback = ([id_op], x_wrapped.copy())
    stab_cache[cache_key] = (list(res_fallback[0]), res_fallback[1].copy())
    return res_fallback


def _left_coset_representatives(
    sg_ops: Sequence[SymOp],
    stabilizer: Sequence[SymOp],
) -> list[SymOp]:
    """Return one representative SymOp per left coset op * stabilizer in sg_ops."""
    by_r_t12, by_r = _build_symop_index(sg_ops)
    covered: set[int] = set()
    reps: list[SymOp] = []
    for idx, op in enumerate(sg_ops):
        if idx in covered:
            continue
        reps.append(op)
        for s in stabilizer:
            R_n, t_n, t12_n = _compose_rt(op, s)
            p_idx = _op_match_index(R_n, t_n, t12_n, by_r_t12, by_r)
            if p_idx is not None:
                covered.add(p_idx)
    return reps


_FAST_PROJ_CACHE: dict[int, tuple[weakref.ref[SpaceGroup], dict[tuple[float, float, float, float], tuple[float, float, float]], tuple[tuple[float, ...], ...]]] = {}
_CROSS_SG_SITE_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_CROSS_SG_SITE_CACHE_MAX = 512


def project_site_xyz(
    sg: SpaceGroup,
    xyz: Sequence[float],
    tol: float = 1e-4,
) -> tuple[float, float, float]:
    """Fast projection of fractional coordinates onto Wyckoff special position if any."""
    if len(xyz) == 3:
        _hi_snap = 1.0 - _SNAP_TOL
        _v0 = float(xyz[0]) % 1.0
        _v1 = float(xyz[1]) % 1.0
        _v2 = float(xyz[2]) % 1.0
        _w0 = 0.0 if (_v0 < _SNAP_TOL or _v0 > _hi_snap) else _v0
        _w1 = 0.0 if (_v1 < _SNAP_TOL or _v1 > _hi_snap) else _v1
        _w2 = 0.0 if (_v2 < _SNAP_TOL or _v2 > _hi_snap) else _v2
        tol_f = float(tol)
        _, r_stack, t_stack, eye_idx, _, site_cache, _ = _get_sg_rt_entry(sg)
        n_ops = int(r_stack.shape[0])
        if n_ops == 1 and eye_idx == 0:
            return (_w0, _w1, _w2)
        s_key = (_w0, _w1, _w2, tol_f, None, False)
        cached_res = site_cache.get(s_key)
        if cached_res is not None:
            _p = cached_res.xyz_projected
            return (float(_p[0]), float(_p[1]), float(_p[2]))
        if n_ops > 0 and eye_idx >= 0 and tol_f < 0.25:
            sg_id = id(sg)
            f_entry = _FAST_PROJ_CACHE.get(sg_id)
            if f_entry is None or f_entry[0]() is not sg:
                if len(_FAST_PROJ_CACHE) > 64:
                    _FAST_PROJ_CACHE.clear()
                non_id_list: list[tuple[float, ...]] = []
                for oi in range(n_ops):
                    if oi == eye_idx:
                        continue
                    r_m = r_stack[oi]
                    t_v = t_stack[oi]
                    non_id_list.append(
                        (
                            float(r_m[0, 0]), float(r_m[0, 1]), float(r_m[0, 2]), float(t_v[0]),
                            float(r_m[1, 0]), float(r_m[1, 1]), float(r_m[1, 2]), float(t_v[1]),
                            float(r_m[2, 0]), float(r_m[2, 1]), float(r_m[2, 2]), float(t_v[2]),
                        )
                    )
                sg_ref_p = weakref.ref(sg)
                try:
                    weakref.finalize(sg, _FAST_PROJ_CACHE.pop, sg_id, None)
                except TypeError:
                    pass
                f_entry = (sg_ref_p, {}, tuple(non_id_list))
                _FAST_PROJ_CACHE[sg_id] = f_entry
            proj_cache = f_entry[1]
            p_key = (_w0, _w1, _w2, tol_f)
            p_hit = proj_cache.get(p_key)
            if p_hit is not None:
                return p_hit
            non_id_ops = f_entry[2]
            if len(non_id_ops) <= 23:
                hit_non_id = False
                for r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2 in non_id_ops:
                    dx = r00 * _w0 + r01 * _w1 + r02 * _w2 + t0 - _w0
                    if abs(dx - round(dx)) < tol_f:
                        dy = r10 * _w0 + r11 * _w1 + r12 * _w2 + t1 - _w1
                        if abs(dy - round(dy)) < tol_f:
                            dz = r20 * _w0 + r21 * _w1 + r22 * _w2 + t2 - _w2
                            if abs(dz - round(dz)) < tol_f:
                                hit_non_id = True
                                break
                if not hit_non_id:
                    res_t = (_w0, _w1, _w2)
                    if len(proj_cache) > 4096:
                        proj_cache.clear()
                    proj_cache[p_key] = res_t
                    return res_t
            else:
                x_wrapped = np.array((_w0, _w1, _w2), dtype=np.float64)
                sym_pos = (r_stack @ x_wrapped) + t_stack
                raw_diffs_g = sym_pos - x_wrapped
                dists_g = np.max(np.abs(raw_diffs_g - np.round(raw_diffs_g)), axis=1)
                hits_g = np.flatnonzero(dists_g < tol_f)
                if hits_g.size == 1 and int(hits_g[0]) == eye_idx:
                    res_t = (_w0, _w1, _w2)
                    if len(proj_cache) > 4096:
                        proj_cache.clear()
                    proj_cache[p_key] = res_t
                    return res_t
    s_res = constrain_site(sg, xyz, tol=tol)
    _p = s_res.xyz_projected
    res_s = (float(_p[0]), float(_p[1]), float(_p[2]))
    if len(xyz) == 3 and float(tol) < 0.25:
        f_entry2 = _FAST_PROJ_CACHE.get(id(sg))
        if f_entry2 is not None and f_entry2[0]() is sg:
            if len(f_entry2[1]) > 4096:
                f_entry2[1].clear()
            f_entry2[1][(_w0, _w1, _w2, float(tol))] = res_s
    return res_s


_MULT_CACHE: dict[int, tuple[weakref.ref[SpaceGroup], dict[tuple[float, float, float, float], int], tuple[tuple[float, ...], ...] | None]] = {}


def _get_sg_mult_entry(sg: SpaceGroup) -> tuple[dict[tuple[float, float, float, float], int], tuple[tuple[float, ...], ...] | None]:
    sg_id = id(sg)
    entry = _MULT_CACHE.get(sg_id)
    if entry is None or entry[0]() is not sg:
        if len(_MULT_CACHE) > 64:
            _MULT_CACHE.clear()
        m_dict: dict[tuple[float, float, float, float], int] = {}
        _, r_stack, t_stack, eye_idx, _, _, _ = _get_sg_rt_entry(sg)
        n_ops = int(r_stack.shape[0])
        rt_non_eye: tuple[tuple[float, ...], ...] | None = None
        if 1 < n_ops <= 24 and eye_idx >= 0:
            rows_rt: list[tuple[float, ...]] = []
            for i_op in range(n_ops):
                if i_op == eye_idx:
                    continue
                rm = r_stack[i_op]
                tv = t_stack[i_op]
                rows_rt.append((
                    float(rm[0, 0]), float(rm[0, 1]), float(rm[0, 2]), float(tv[0]),
                    float(rm[1, 0]), float(rm[1, 1]), float(rm[1, 2]), float(tv[1]),
                    float(rm[2, 0]), float(rm[2, 1]), float(rm[2, 2]), float(tv[2]),
                ))
            rt_non_eye = tuple(rows_rt)
        try:
            weakref.finalize(sg, _MULT_CACHE.pop, sg_id, None)
        except TypeError:
            pass
        _MULT_CACHE[sg_id] = (weakref.ref(sg), m_dict, rt_non_eye)
        return m_dict, rt_non_eye
    return entry[1], entry[2]


def _get_sg_mult_cache(sg: SpaceGroup) -> dict[tuple[float, float, float, float], int]:
    return _get_sg_mult_entry(sg)[0]


def site_multiplicity(
    sg: SpaceGroup,
    xyz: Sequence[float],
    tol: float = 1e-4,
) -> int:
    """Fast Wyckoff site multiplicity without constructing orbit/SiteSymmetryResult when cached or general/subspace-hit."""
    if len(xyz) == 3:
        _hi_snap = 1.0 - _SNAP_TOL
        _v0 = float(xyz[0]) % 1.0
        _v1 = float(xyz[1]) % 1.0
        _v2 = float(xyz[2]) % 1.0
        _w0 = 0.0 if (_v0 < _SNAP_TOL or _v0 > _hi_snap) else _v0
        _w1 = 0.0 if (_v1 < _SNAP_TOL or _v1 > _hi_snap) else _v1
        _w2 = 0.0 if (_v2 < _SNAP_TOL or _v2 > _hi_snap) else _v2
        _mk = (_w0, _w1, _w2, float(tol))
        _sg_mcache, _rt_non_eye = _get_sg_mult_entry(sg)
        _mh = _sg_mcache.get(_mk)
        if _mh is not None:
            return _mh
        _, r_stack, t_stack, eye_idx, _, site_cache, subspace_cache_ref = _get_sg_rt_entry(sg)
        n_ops = int(r_stack.shape[0])
        if n_ops == 1 and eye_idx == 0:
            return 1
        s_key = (_w0, _w1, _w2, float(tol), None, False)
        cached_res = site_cache.get(s_key)
        if cached_res is not None:
            _res_m = int(cached_res.multiplicity)
            if len(_sg_mcache) > 4096:
                _sg_mcache.clear()
            _sg_mcache[_mk] = _res_m
            return _res_m
        if _rt_non_eye is not None:
            _m_hi = max(4.0 * tol, 1e-6) if tol < 0.25 else tol
            _n_stab = 1
            _ambig = False
            for r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2 in _rt_non_eye:
                d0 = r00 * _w0 + r01 * _w1 + r02 * _w2 + t0 - _w0
                d0 -= round(d0)
                ad0 = abs(d0)
                if ad0 <= _m_hi:
                    d1 = r10 * _w0 + r11 * _w1 + r12 * _w2 + t1 - _w1
                    d1 -= round(d1)
                    ad1 = abs(d1)
                    if ad1 <= _m_hi:
                        d2 = r20 * _w0 + r21 * _w1 + r22 * _w2 + t2 - _w2
                        d2 -= round(d2)
                        ad2 = abs(d2)
                        if ad2 <= _m_hi:
                            if ad0 < tol and ad1 < tol and ad2 < tol:
                                _n_stab += 1
                            else:
                                _ambig = True
                                break
            if not _ambig and (n_ops % _n_stab) == 0:
                _res_m = n_ops // _n_stab
                if len(_sg_mcache) > 4096:
                    _sg_mcache.clear()
                _sg_mcache[_mk] = _res_m
                return _res_m
        if n_ops > 0 and eye_idx >= 0:
            x_wrapped = np.array((_w0, _w1, _w2), dtype=np.float64)
            sym_pos = (r_stack @ x_wrapped) + t_stack
            raw_diffs_g = sym_pos - x_wrapped
            n_shifts_g = np.round(raw_diffs_g)
            dists_g = np.max(np.abs(raw_diffs_g - n_shifts_g), axis=1)
            hits_g = np.flatnonzero(dists_g < tol)
            if hits_g.size == 1 and int(hits_g[0]) == eye_idx:
                if len(_sg_mcache) > 4096:
                    _sg_mcache.clear()
                _sg_mcache[_mk] = n_ops
                return n_ops
            if hits_g.size >= 1 and subspace_cache_ref is not None:
                sub_key = (hits_g.tobytes(), n_shifts_g[hits_g].tobytes(), float(tol))
                sub_entry = subspace_cache_ref.get(sub_key)
                if sub_entry is not None:
                    (
                        _,
                        c_stab_r,
                        c_stab_t,
                        _,
                        c_free_idx,
                        c_basis,
                        c_offset,
                        _,
                        _,
                        _,
                        _,
                        c_mult,
                    ) = sub_entry
                    if c_free_idx:
                        free_vals = np.array([x_wrapped[i] for i in c_free_idx], dtype=np.float64)
                        x_raw = c_offset + c_basis @ free_vals
                    else:
                        x_raw = c_offset
                    xyz_proj = wrap_frac(x_raw)
                    d_proj = xyz_proj - x_wrapped
                    d_proj -= np.round(d_proj)
                    prox_lim = max(4.0 * tol, 1e-6) if tol < 0.25 else 1.0
                    max_dproj = float(np.max(np.abs(d_proj)))
                    if max_dproj < tol and max_dproj <= prox_lim:
                        s_diff = (c_stab_r @ xyz_proj) + c_stab_t - xyz_proj
                        s_diff -= np.round(s_diff)
                        if float(np.max(np.abs(s_diff))) < 1e-9:
                            _res_m = int(c_mult)
                            if len(_sg_mcache) > 4096:
                                _sg_mcache.clear()
                            _sg_mcache[_mk] = _res_m
                            return _res_m
    _res_m = int(constrain_site(sg, xyz, tol=tol).multiplicity)
    if len(xyz) == 3:
        _sg_mcache2 = _get_sg_mult_cache(sg)
        if len(_sg_mcache2) > 4096:
            _sg_mcache2.clear()
        _sg_mcache2[(_w0, _w1, _w2, float(tol))] = _res_m
    return _res_m


def constrain_site(
    sg: SpaceGroup,
    xyz: Sequence[float],
    tol: float = 1e-4,
    fixed_mask: Sequence[bool] | None = None,
    break_on_unfixed: bool = False,
) -> SiteSymmetryResult:
    """
    Determine Wyckoff site stabilizer, orbit multiplicity, and linear coordinate constraints.

    Parameters
    ----------
    sg : SpaceGroup
        Space group containing expanded symmetry operators.
    xyz : Sequence[float]
        Trial fractional coordinates (length 3).
    tol : float
        Fractional coordinate matching tolerance on the 3-torus.
    fixed_mask : Sequence[bool] | None
        Optional length-3 mask marking user-fixed coordinates (True = fixed, False = refined).
    break_on_unfixed : bool
        If False (default), stabilizer is purely geometric so unfixed '@' coordinates on a
        special position still detect and constrain the Wyckoff site. If True, operators that
        couple/constrain unfixed coordinates are excluded from the stabilizer (TOPAS strict mode).
    """
    if fixed_mask is None and not break_on_unfixed and len(xyz) == 3:
        _hi_snap = 1.0 - _SNAP_TOL
        _v0 = float(xyz[0]) % 1.0
        _v1 = float(xyz[1]) % 1.0
        _v2 = float(xyz[2]) % 1.0
        _w0 = 0.0 if (_v0 < _SNAP_TOL or _v0 > _hi_snap) else _v0
        _w1 = 0.0 if (_v1 < _SNAP_TOL or _v1 > _hi_snap) else _v1
        _w2 = 0.0 if (_v2 < _SNAP_TOL or _v2 > _hi_snap) else _v2
        _, r_stack, t_stack, eye_idx, coset_cache, site_cache, subspace_cache_ref = _get_sg_rt_entry(sg)
        if r_stack.shape[0] == 1 and eye_idx == 0:
            x_wrapped = np.array((_w0, _w1, _w2), dtype=np.float64)
            return SiteSymmetryResult(
                stabilizer_ops=list(sg.ops),
                orbit=x_wrapped.reshape(1, 3),
                multiplicity=1,
                is_special=False,
                xyz_projected=x_wrapped,
                free_dof=3,
                free_indices=(0, 1, 2),
                free_names=_COORD_NAMES,
                basis_matrix=np.eye(3, dtype=np.float64),
                offset=np.zeros(3, dtype=np.float64),
                constraints={},
            )
        s_key = (_w0, _w1, _w2, float(tol), None, False)
        cached_res = site_cache.get(s_key)
        if cached_res is not None:
            return cached_res
        cross_key = (
            sg.hm_symbol,
            len(sg.ops),
            _sg_ops_sig(sg),
            _w0,
            _w1,
            _w2,
            float(tol),
            None,
            False,
        )
        cross_hit = _CROSS_SG_SITE_CACHE.get(cross_key)
        if cross_hit is not None:
            _CROSS_SG_SITE_CACHE.move_to_end(cross_key)
            if len(site_cache) >= 512:
                site_cache.clear()
            site_cache[s_key] = cross_hit
            return cross_hit
        x_wrapped = np.array((_w0, _w1, _w2), dtype=np.float64)
        fm_key = None
    else:
        x_in = np.asarray(xyz, dtype=np.float64)
        if x_in.shape != (3,):
            raise ValueError(f"xyz must have length 3, got shape {x_in.shape}")
        if fixed_mask is not None and len(fixed_mask) != 3:
            raise ValueError(f"fixed_mask must have length 3, got {len(fixed_mask)}")

        x_wrapped = wrap_frac(x_in)
        fm_key = tuple(bool(b) for b in fixed_mask) if fixed_mask is not None else None
        _, r_stack, t_stack, eye_idx, coset_cache, site_cache, subspace_cache_ref = _get_sg_rt_entry(sg)
        if fixed_mask is None and not break_on_unfixed and r_stack.shape[0] == 1 and eye_idx == 0:
            return SiteSymmetryResult(
                stabilizer_ops=list(sg.ops),
                orbit=x_wrapped.reshape(1, 3),
                multiplicity=1,
                is_special=False,
                xyz_projected=x_wrapped,
                free_dof=3,
                free_indices=(0, 1, 2),
                free_names=_COORD_NAMES,
                basis_matrix=np.eye(3, dtype=np.float64),
                offset=np.zeros(3, dtype=np.float64),
                constraints={},
            )
        s_key = (
            float(x_wrapped[0]),
            float(x_wrapped[1]),
            float(x_wrapped[2]),
            float(tol),
            fm_key,
            bool(break_on_unfixed),
        )
        cached_res = site_cache.get(s_key)
        if cached_res is not None:
            return cached_res
        cross_key = (
            sg.hm_symbol,
            len(sg.ops),
            _sg_ops_sig(sg),
            float(x_wrapped[0]),
            float(x_wrapped[1]),
            float(x_wrapped[2]),
            float(tol),
            fm_key,
            bool(break_on_unfixed),
        )
        cross_hit = _CROSS_SG_SITE_CACHE.get(cross_key)
        if cross_hit is not None:
            _CROSS_SG_SITE_CACHE.move_to_end(cross_key)
            if len(site_cache) >= 512:
                site_cache.clear()
            site_cache[s_key] = cross_hit
            return cross_hit

    # Fast path for general Wyckoff positions and affine stabilizer subspace cache when fixed_mask is None
    subspace_cache: dict[tuple[Any, ...], Any] | None = None
    sub_key: tuple[Any, ...] | None = None
    if fixed_mask is None and not break_on_unfixed and r_stack.shape[0] > 0 and eye_idx >= 0:
        sym_pos = (r_stack @ x_wrapped) + t_stack
        raw_diffs_g = sym_pos - x_wrapped
        n_shifts_g = np.round(raw_diffs_g)
        dists_g = np.max(np.abs(raw_diffs_g - n_shifts_g), axis=1)
        hits_g = np.flatnonzero(dists_g < tol)
        if hits_g.size == 1 and int(hits_g[0]) == eye_idx:
            orbit = wrap_frac(sym_pos)
            res_gen = SiteSymmetryResult(
                stabilizer_ops=[sg.ops[eye_idx]],
                orbit=orbit,
                multiplicity=int(orbit.shape[0]),
                is_special=False,
                xyz_projected=x_wrapped,
                free_dof=3,
                free_indices=(0, 1, 2),
                free_names=_COORD_NAMES,
                basis_matrix=np.eye(3, dtype=np.float64),
                offset=np.zeros(3, dtype=np.float64),
                constraints={},
            )
            if len(site_cache) >= 512:
                site_cache.clear()
            site_cache[s_key] = res_gen
            _CROSS_SG_SITE_CACHE[cross_key] = res_gen
            _CROSS_SG_SITE_CACHE.move_to_end(cross_key)
            if len(_CROSS_SG_SITE_CACHE) > _CROSS_SG_SITE_CACHE_MAX:
                _CROSS_SG_SITE_CACHE.popitem(last=False)
            return res_gen
        if hits_g.size >= 1:
            subspace_cache = subspace_cache_ref
            sub_key = (hits_g.tobytes(), n_shifts_g[hits_g].tobytes(), float(tol))
            if subspace_cache is not None:
                sub_entry = subspace_cache.get(sub_key)
                if sub_entry is not None:
                    (
                        c_stab,
                        c_stab_r,
                        c_stab_t,
                        c_is_spec,
                        c_free_idx,
                        c_basis,
                        c_offset,
                        c_offset_w,
                        c_clean_cons,
                        c_coset_r,
                        c_coset_t,
                        c_mult,
                    ) = sub_entry
                    if c_free_idx:
                        free_vals = np.array([x_wrapped[i] for i in c_free_idx], dtype=np.float64)
                        x_raw = c_offset + c_basis @ free_vals
                    else:
                        x_raw = c_offset
                    xyz_proj = wrap_frac(x_raw)
                    d_proj = xyz_proj - x_wrapped
                    d_proj -= np.round(d_proj)
                    prox_lim = max(4.0 * tol, 1e-6) if tol < 0.25 else 1.0
                    max_dproj = float(np.max(np.abs(d_proj)))
                    if max_dproj < tol and max_dproj <= prox_lim:
                        s_diff = (c_stab_r @ xyz_proj) + c_stab_t - xyz_proj
                        s_diff -= np.round(s_diff)
                        if float(np.max(np.abs(s_diff))) < 1e-9:
                            orbit = (
                                wrap_frac((c_coset_r @ xyz_proj) + c_coset_t)
                                if c_coset_r.shape[0] > 0
                                else xyz_proj.reshape(1, 3)
                            )
                            res_hit = SiteSymmetryResult(
                                stabilizer_ops=c_stab,
                                orbit=orbit,
                                multiplicity=c_mult,
                                is_special=c_is_spec,
                                xyz_projected=xyz_proj,
                                free_dof=len(c_free_idx),
                                free_indices=c_free_idx,
                                free_names=tuple(_COORD_NAMES[i] for i in c_free_idx),
                                basis_matrix=c_basis,
                                offset=c_offset_w,
                                constraints=c_clean_cons,
                            )
                            if site_cache is not None:
                                if len(site_cache) >= 512:
                                    site_cache.clear()
                                site_cache[s_key] = res_hit
                            _CROSS_SG_SITE_CACHE[cross_key] = res_hit
                            _CROSS_SG_SITE_CACHE.move_to_end(cross_key)
                            if len(_CROSS_SG_SITE_CACHE) > _CROSS_SG_SITE_CACHE_MAX:
                                _CROSS_SG_SITE_CACHE.popitem(last=False)
                            return res_hit

    # 1. Identify closed subgroup stabilizer and consistent geometric projection
    stabilizer, _ = _find_closed_site_stabilizer(
        sg,
        x_wrapped,
        tol=tol,
        break_on_unfixed=break_on_unfixed,
        fixed_mask=fixed_mask,
    )
    is_special = len(stabilizer) > 1

    # 2. Solve exact linear constraint equations (R - I) u = n - t (+ fixed_mask)
    free_indices, basis_matrix, offset, _, xyz_proj, _ = _solve_stabilizer_linear_system(
        stabilizer, x_wrapped, fixed_mask=fixed_mask
    )

    # 3. Build exact orbit via left cosets G / Stab so |orbit| * |Stab| == |G| always holds
    stab_key = tuple(id(s) for s in stabilizer)
    coset_reps = coset_cache.get(stab_key)
    if coset_reps is None:
        (by_r_t12, by_r), _ = _get_sg_caches(sg)
        covered: set[int] = set()
        coset_reps = []
        for idx, op in enumerate(sg.ops):
            if idx in covered:
                continue
            coset_reps.append(op)
            for s in stabilizer:
                R_n, t_n, t12_n = _compose_rt(op, s)
                p_idx = _op_match_index(R_n, t_n, t12_n, by_r_t12, by_r)
                if p_idx is not None:
                    covered.add(p_idx)
        coset_cache[stab_key] = coset_reps
    orbit_pts = [wrap_frac(op.R @ xyz_proj + op.t) for op in coset_reps]
    orbit = np.vstack(orbit_pts) if orbit_pts else xyz_proj.reshape(1, 3)
    multiplicity = int(orbit.shape[0])

    # Canonicalize offset mod 1 for clean human/AST expressions
    offset_wrapped = wrap_frac(offset)
    clean_constraints: dict[str, str] = {}
    for j_piv, cname in enumerate(_COORD_NAMES):
        if j_piv not in free_indices:
            clean_constraints[cname] = _format_linear_expr(
                basis_matrix[j_piv], free_indices, _COORD_NAMES, const=float(offset_wrapped[j_piv])
            )

    res_spec = SiteSymmetryResult(
        stabilizer_ops=stabilizer,
        orbit=orbit,
        multiplicity=multiplicity,
        is_special=is_special,
        xyz_projected=xyz_proj,
        free_dof=len(free_indices),
        free_indices=free_indices,
        free_names=tuple(_COORD_NAMES[i] for i in free_indices),
        basis_matrix=basis_matrix,
        offset=offset_wrapped,
        constraints=clean_constraints,
    )
    if subspace_cache is not None and sub_key is not None and fixed_mask is None and not break_on_unfixed:
        if len(subspace_cache) >= 512:
            subspace_cache.clear()
        c_stab_r = np.stack([op.R for op in stabilizer], axis=0).astype(np.float64)
        c_stab_t = np.stack([op.t for op in stabilizer], axis=0).astype(np.float64)
        if coset_reps:
            c_coset_r = np.stack([op.R for op in coset_reps], axis=0).astype(np.float64)
            c_coset_t = np.stack([op.t for op in coset_reps], axis=0).astype(np.float64)
        else:
            c_coset_r = np.zeros((0, 3, 3), dtype=np.float64)
            c_coset_t = np.zeros((0, 3), dtype=np.float64)
        subspace_cache[sub_key] = (
            stabilizer,
            c_stab_r,
            c_stab_t,
            is_special,
            free_indices,
            basis_matrix,
            offset,
            offset_wrapped,
            clean_constraints,
            c_coset_r,
            c_coset_t,
            multiplicity,
        )
    if site_cache is not None:
        if len(site_cache) >= 512:
            site_cache.clear()
        site_cache[s_key] = res_spec
    _CROSS_SG_SITE_CACHE[cross_key] = res_spec
    _CROSS_SG_SITE_CACHE.move_to_end(cross_key)
    if len(_CROSS_SG_SITE_CACHE) > _CROSS_SG_SITE_CACHE_MAX:
        _CROSS_SG_SITE_CACHE.popitem(last=False)
    return res_spec


def u6_to_mat(u6: Sequence[float]) -> np.ndarray:
    """Convert [u11, u22, u33, u12, u13, u23] to symmetric 3x3 matrix."""
    u11, u22, u33, u12, u13, u23 = (float(v) for v in u6)
    return np.array(
        [
            [u11, u12, u13],
            [u12, u22, u23],
            [u13, u23, u33],
        ],
        dtype=np.float64,
    )


def mat_to_u6(U: np.ndarray) -> np.ndarray:
    """Convert symmetric 3x3 matrix to [u11, u22, u33, u12, u13, u23]."""
    return np.array(
        [
            float(U[0, 0]),
            float(U[1, 1]),
            float(U[2, 2]),
            0.5 * float(U[0, 1] + U[1, 0]),
            0.5 * float(U[0, 2] + U[2, 0]),
            0.5 * float(U[1, 2] + U[2, 1]),
        ],
        dtype=np.float64,
    )


def _adp_kron_matrix(R: np.ndarray) -> np.ndarray:
    """Build 6x6 linear operator K_R mapping u6 -> mat_to_u6(R @ u6_to_mat(u6) @ R.T)."""
    K = np.zeros((6, 6), dtype=np.float64)
    Rf = np.asarray(R, dtype=np.float64)
    for j in range(6):
        e = np.zeros(6, dtype=np.float64)
        e[j] = 1.0
        U = u6_to_mat(e)
        K[:, j] = mat_to_u6(Rf @ U @ Rf.T)
    return K


@dataclass(frozen=True)
class AdpConstraintResult:
    """Result of ADP tensor symmetry analysis (R U R^T = U over site stabilizer)."""

    stabilizer_ops: list[SymOp]
    free_dof: int
    free_indices: tuple[int, ...]
    free_names: tuple[str, ...]
    basis_matrix: np.ndarray
    projection_matrix: np.ndarray
    constraints: dict[str, str]
    u6_projected: np.ndarray | None

    def project(self, u6: Sequence[float]) -> np.ndarray:
        """Project an arbitrary u6 vector onto the site-symmetry-invariant subspace."""
        u = np.asarray(u6, dtype=np.float64)
        if u.shape != (6,):
            raise ValueError(f"Expected 6 ADP components, got shape {u.shape}")
        return self.projection_matrix @ u

    def is_constrained_valid(self, u6: Sequence[float], tol: float = 1e-6) -> bool:
        """Return True iff u6 satisfies R U R^T = U for all stabilizer ops within tol."""
        u = np.asarray(u6, dtype=np.float64)
        if u.shape != (6,):
            return False
        U = u6_to_mat(u)
        for op in self.stabilizer_ops:
            Rf = op.R.astype(np.float64)
            if np.max(np.abs(Rf @ U @ Rf.T - U)) > tol:
                return False
        return True

    def eval_u6(self, free_params: Sequence[float]) -> np.ndarray:
        """Evaluate u6 = [u11, u22, u33, u12, u13, u23] from free ADP parameters."""
        p = np.asarray(free_params, dtype=np.float64)
        if p.shape != (self.free_dof,):
            raise ValueError(f"Expected {self.free_dof} free ADP parameter(s), got shape {p.shape}")
        return self.basis_matrix @ p


_ADP_CONSTRAINT_CACHE: OrderedDict[tuple[Any, ...], AdpConstraintResult] = OrderedDict()
_ADP_CONSTRAINT_CACHE_MAX = 4096
_EYE6 = np.eye(6, dtype=np.float64)
_EYE3_INT = np.eye(3, dtype=np.int64)
_NEG_EYE3_INT = -_EYE3_INT
_ADP_ALL_FREE_INDICES = (0, 1, 2, 3, 4, 5)


def constrain_adp(
    sg: SpaceGroup,
    xyz: Sequence[float],
    u6: Sequence[float] | None = None,
    tol: float = 1e-4,
) -> AdpConstraintResult:
    """
    Compute exact anisotropic displacement parameter (ADP) symmetry constraints R U R^T = U.

    Uses right-to-left RREF on [u11, u22, u33, u12, u13, u23] so diagonal terms take
    priority as free parameters, and computes the Reynolds symmetry projector.
    """
    if len(xyz) == 3 and float(tol) < 0.1:
        _hi_snap = 1.0 - _SNAP_TOL
        _v0 = float(xyz[0]) % 1.0
        _v1 = float(xyz[1]) % 1.0
        _v2 = float(xyz[2]) % 1.0
        _w0 = 0.0 if (_v0 < _SNAP_TOL or _v0 > _hi_snap) else _v0
        _w1 = 0.0 if (_v1 < _SNAP_TOL or _v1 > _hi_snap) else _v1
        _w2 = 0.0 if (_v2 < _SNAP_TOL or _v2 > _hi_snap) else _v2
        _, r_stack_a, t_stack_a, eye_idx_a, _, _, _ = _get_sg_rt_entry(sg)
        n_ops_a = int(r_stack_a.shape[0])
        tol_chk = 2.5 * float(tol)
        is_gen_adp = False
        id_op_fast: SymOp | None = None
        if n_ops_a == 1 and eye_idx_a == 0:
            is_gen_adp = True
            id_op_fast = sg.ops[0]
        elif 1 < n_ops_a <= 24 and eye_idx_a >= 0:
            sg_id_a = id(sg)
            f_entry_a = _FAST_PROJ_CACHE.get(sg_id_a)
            if f_entry_a is None or f_entry_a[0]() is not sg:
                if len(_FAST_PROJ_CACHE) > 64:
                    _FAST_PROJ_CACHE.clear()
                non_id_list_a: list[tuple[float, ...]] = []
                for oi in range(n_ops_a):
                    if oi == eye_idx_a:
                        continue
                    r_m = r_stack_a[oi]
                    t_v = t_stack_a[oi]
                    non_id_list_a.append(
                        (
                            float(r_m[0, 0]), float(r_m[0, 1]), float(r_m[0, 2]), float(t_v[0]),
                            float(r_m[1, 0]), float(r_m[1, 1]), float(r_m[1, 2]), float(t_v[1]),
                            float(r_m[2, 0]), float(r_m[2, 1]), float(r_m[2, 2]), float(t_v[2]),
                        )
                    )
                sg_ref_a = weakref.ref(sg)
                try:
                    weakref.finalize(sg, _FAST_PROJ_CACHE.pop, sg_id_a, None)
                except TypeError:
                    pass
                f_entry_a = (sg_ref_a, {}, tuple(non_id_list_a))
                _FAST_PROJ_CACHE[sg_id_a] = f_entry_a
            hit_non_id_a = False
            for r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2 in f_entry_a[2]:
                dx = r00 * _w0 + r01 * _w1 + r02 * _w2 + t0 - _w0
                if abs(dx - round(dx)) < tol_chk:
                    dy = r10 * _w0 + r11 * _w1 + r12 * _w2 + t1 - _w1
                    if abs(dy - round(dy)) < tol_chk:
                        dz = r20 * _w0 + r21 * _w1 + r22 * _w2 + t2 - _w2
                        if abs(dz - round(dz)) < tol_chk:
                            hit_non_id_a = True
                            break
            if not hit_non_id_a:
                is_gen_adp = True
                id_op_fast = sg.ops[eye_idx_a]
        if is_gen_adp and id_op_fast is not None:
            u6_proj_gen: np.ndarray | None = None
            if u6 is not None:
                u_arr_g = np.asarray(u6, dtype=np.float64)
                if u_arr_g.shape != (6,):
                    raise ValueError(f"u6 must have length 6, got shape {u_arr_g.shape}")
                u6_proj_gen = u_arr_g.copy()
            return AdpConstraintResult(
                stabilizer_ops=[id_op_fast],
                free_dof=6,
                free_indices=_ADP_ALL_FREE_INDICES,
                free_names=_ADP_NAMES,
                basis_matrix=_EYE6,
                projection_matrix=_EYE6,
                constraints={},
                u6_projected=u6_proj_gen,
            )

    x_in = np.asarray(xyz, dtype=np.float64)
    if x_in.shape != (3,):
        raise ValueError(f"xyz must have length 3, got shape {x_in.shape}")
    x_wrapped = wrap_frac(x_in)

    stabilizer, _ = _find_closed_site_stabilizer(sg, x_wrapped, tol=tol)
    if len(stabilizer) <= 2 and all(
        np.array_equal(op.R, _EYE3_INT) or np.array_equal(op.R, _NEG_EYE3_INT)
        for op in stabilizer
    ):
        u6_proj_fast: np.ndarray | None = None
        if u6 is not None:
            u_arr_f = np.asarray(u6, dtype=np.float64)
            if u_arr_f.shape != (6,):
                raise ValueError(f"u6 must have length 6, got shape {u_arr_f.shape}")
            u6_proj_fast = u_arr_f.copy()
        return AdpConstraintResult(
            stabilizer_ops=stabilizer,
            free_dof=6,
            free_indices=_ADP_ALL_FREE_INDICES,
            free_names=_ADP_NAMES,
            basis_matrix=_EYE6,
            projection_matrix=_EYE6,
            constraints={},
            u6_projected=u6_proj_fast,
        )

    cache_key = (
        _sg_ops_sig(sg),
        round(float(x_wrapped[0]), 12),
        round(float(x_wrapped[1]), 12),
        round(float(x_wrapped[2]), 12),
        float(tol),
    )
    base_res = _ADP_CONSTRAINT_CACHE.get(cache_key)
    if base_res is not None:
        _ADP_CONSTRAINT_CACHE.move_to_end(cache_key)
    else:
        eye6 = _EYE6
        proj = np.zeros((6, 6), dtype=np.float64)
        constraint_blocks: list[np.ndarray] = []
        seen_R: set[tuple[int, ...]] = set()

        for op in stabilizer:
            K = _adp_kron_matrix(op.R)
            proj += K
            r_key = tuple(int(v) for v in op.R.ravel())
            if r_key not in seen_R:
                seen_R.add(r_key)
                if not np.allclose(K, eye6, atol=1e-12):
                    constraint_blocks.append(K - eye6)

        proj /= float(len(stabilizer))

        if constraint_blocks:
            C_mat = np.vstack(constraint_blocks)
        else:
            C_mat = np.zeros((0, 6), dtype=np.float64)

        free_indices, basis_matrix, _, constraints = _rref_right_to_left(
            C_mat, b=None, var_names=_ADP_NAMES
        )

        base_res = AdpConstraintResult(
            stabilizer_ops=stabilizer,
            free_dof=len(free_indices),
            free_indices=free_indices,
            free_names=tuple(_ADP_NAMES[i] for i in free_indices),
            basis_matrix=basis_matrix,
            projection_matrix=proj,
            constraints=constraints,
            u6_projected=None,
        )
        _ADP_CONSTRAINT_CACHE[cache_key] = base_res
        if len(_ADP_CONSTRAINT_CACHE) > _ADP_CONSTRAINT_CACHE_MAX:
            _ADP_CONSTRAINT_CACHE.popitem(last=False)

    if u6 is None:
        return base_res

    u_arr = np.asarray(u6, dtype=np.float64)
    if u_arr.shape != (6,):
        raise ValueError(f"u6 must have length 6, got shape {u_arr.shape}")
    u6_proj = base_res.projection_matrix @ u_arr
    return AdpConstraintResult(
        stabilizer_ops=base_res.stabilizer_ops,
        free_dof=base_res.free_dof,
        free_indices=base_res.free_indices,
        free_names=base_res.free_names,
        basis_matrix=base_res.basis_matrix,
        projection_matrix=base_res.projection_matrix,
        constraints=base_res.constraints,
        u6_projected=u6_proj,
    )


def enforce_adp_pd(u6: Sequence[float], min_eig: float = 1e-5) -> np.ndarray:
    """
    Enforce 3x3 positive-definiteness on ADP tensor u6 = [u11, u22, u33, u12, u13, u23].

    If all eigenvalues of U are >= min_eig, returns a copy of u6 unchanged.
    Otherwise clamps eigenvalues to min_eig and reconstructs symmetric U.
    """
    u_arr = np.asarray(u6, dtype=np.float64)
    if u_arr.shape != (6,):
        raise ValueError(f"u6 must have length 6, got shape {u_arr.shape}")
    if not np.isfinite(min_eig) or min_eig <= 0.0:
        raise ValueError(f"min_eig must be positive, got {min_eig}")

    if u_arr[3] == 0.0 and u_arr[4] == 0.0 and u_arr[5] == 0.0:
        if u_arr[0] >= min_eig and u_arr[1] >= min_eig and u_arr[2] >= min_eig:
            return u_arr.copy()
        return np.array(
            [
                max(float(u_arr[0]), float(min_eig)),
                max(float(u_arr[1]), float(min_eig)),
                max(float(u_arr[2]), float(min_eig)),
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )

    U = u6_to_mat(u_arr)
    eigvals, eigvecs = np.linalg.eigh(U)
    if np.all(eigvals >= min_eig):
        return u_arr.copy()

    clamped = np.maximum(eigvals, float(min_eig))
    U_pd = (eigvecs * clamped) @ eigvecs.T
    U_pd = 0.5 * (U_pd + U_pd.T)
    return mat_to_u6(U_pd)


def constrain_adp_pd(
    sg: SpaceGroup,
    xyz: Sequence[float],
    u6: Sequence[float],
    min_eig: float = 1e-5,
    tol: float = 1e-4,
) -> np.ndarray:
    """Enforce both site-symmetry invariance (R U R^T = U) and positive-definiteness (eig >= min_eig)."""
    if not np.isfinite(min_eig) or min_eig <= 0.0:
        raise ValueError(f"min_eig must be positive, got {min_eig}")
    res = constrain_adp(sg, xyz, u6=u6, tol=tol)
    assert res.u6_projected is not None
    u_sym = res.u6_projected
    if u_sym[3] == 0.0 and u_sym[4] == 0.0 and u_sym[5] == 0.0:
        if u_sym[0] >= min_eig and u_sym[1] >= min_eig and u_sym[2] >= min_eig:
            return u_sym
    else:
        U_sym = u6_to_mat(u_sym)
        if float(np.min(np.linalg.eigvalsh(U_sym))) >= min_eig:
            return u_sym

    # Clamp eigenvalues, re-project onto G_s-invariant subspace via Reynolds average,
    # and if non-orthogonal lattice R caused min_eig drift, shift along G_s-invariant PD I_sym.
    u_pd = enforce_adp_pd(u_sym, min_eig=min_eig)
    u_proj = res.project(u_pd)
    lam_min = float(np.min(np.linalg.eigvalsh(u6_to_mat(u_proj))))
    if lam_min < min_eig:
        i_sym = res.project(np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64))
        lam_i = float(np.min(np.linalg.eigvalsh(u6_to_mat(i_sym))))
        if lam_i > 1e-12:
            alpha = (min_eig - lam_min) / lam_i + 1e-12
            u_proj = u_proj + alpha * i_sym
    return u_proj


@dataclass(frozen=True)
class MomentSymmetryResult:
    """Result of Shubnikov site-stabilizer axial magnetic moment constraints."""

    stabilizer_ops: list[MagSymOp]
    free_dof: int
    free_indices: tuple[int, ...]
    free_axes: tuple[str, ...]
    basis_matrix: np.ndarray
    projection_matrix: np.ndarray
    constraints: dict[str, str]
    m_projected: np.ndarray | None
    is_zero_forced: bool

    def project(self, m: Sequence[float]) -> np.ndarray:
        """Project axial moment vector onto symmetry-allowed subspace."""
        m_arr = np.asarray(m, dtype=np.float64)
        if m_arr.shape != (3,):
            raise ValueError(f"Expected 3 moment components, got shape {m_arr.shape}")
        return self.projection_matrix @ m_arr

    def is_constrained_valid(self, m: Sequence[float], tol: float = 1e-6) -> bool:
        """Return True iff m is invariant under tr * det(R) * R for all stabilizer ops."""
        m_arr = np.asarray(m, dtype=np.float64)
        if m_arr.shape != (3,):
            return False
        for op in self.stabilizer_ops:
            if np.max(np.abs(op.transform_moment(m_arr) - m_arr)) > tol:
                return False
        return True


def _find_closed_mag_stabilizer(
    mag_sg: ShubnikovGroup,
    x_wrapped: np.ndarray,
    tol: float = 1e-4,
) -> list[MagSymOp]:
    """Find subgroup-closed magnetic site stabilizer within mag_sg.ops."""
    stab_cache = getattr(mag_sg, "_mag_stab_cache", None)
    x_key = (
        round(float(x_wrapped[0]), 9),
        round(float(x_wrapped[1]), 9),
        round(float(x_wrapped[2]), 9),
        float(tol),
    )
    if stab_cache is not None:
        hit_s = stab_cache.get(x_key)
        if hit_s is not None:
            return list(hit_s)
    else:
        stab_cache = {}
        try:
            object.__setattr__(mag_sg, "_mag_stab_cache", stab_cache)
        except Exception:
            stab_cache = None

    maps = getattr(mag_sg, "_mag_stab_maps", None)
    if maps is None:
        all_t12 = all(op.t_twelfths is not None for op in mag_sg.ops)
        by_key: dict[tuple[tuple[int, ...], tuple[int, int, int], int], int] | None = (
            {} if all_t12 else None
        )
        by_r_tr: dict[tuple[tuple[int, ...], int], list[tuple[int, np.ndarray]]] = {}
        for idx, op in enumerate(mag_sg.ops):
            r_key = tuple(int(v) for v in op.R.ravel())
            by_r_tr.setdefault((r_key, op.time_reversal), []).append((idx, op.t))
            if by_key is not None and op.t_twelfths is not None:
                by_key[(r_key, op.t_twelfths, op.time_reversal)] = idx
        maps = (by_key, by_r_tr)
        try:
            object.__setattr__(mag_sg, "_mag_stab_maps", maps)
        except Exception:
            pass
    else:
        by_key, by_r_tr = maps

    def _cache_ret(res_list: list[MagSymOp]) -> list[MagSymOp]:
        if stab_cache is not None:
            if len(stab_cache) > 1024:
                stab_cache.clear()
            stab_cache[x_key] = list(res_list)
        return res_list

    def _match_mag(
        R: np.ndarray, t: np.ndarray, t12: tuple[int, int, int] | None, tr: int
    ) -> int | None:
        r_key = tuple(int(v) for v in R.ravel())
        if by_key is not None and t12 is not None:
            return by_key.get((r_key, t12, tr))
        for m_idx, t_ex in by_r_tr.get((r_key, tr), ()):
            if np.all(np.abs(periodic_diff(t, t_ex)) < 1e-6):
                return m_idx
        return None

    candidates: list[tuple[float, int, MagSymOp]] = []
    for idx, op in enumerate(mag_sg.ops):
        dist = float(np.max(np.abs(periodic_diff(op.R @ x_wrapped + op.t, x_wrapped))))
        if dist < tol:
            candidates.append((dist, idx, op))
    candidates.sort(key=lambda item: (item[0], item[1]))

    eye3 = np.eye(3, dtype=np.int64)
    zero_t = np.zeros(3, dtype=np.float64)
    while candidates:
        closed: list[MagSymOp] = []
        seen: set[int] = set()
        id_idx = _match_mag(eye3, zero_t, (0, 0, 0), 1)
        if id_idx is not None:
            seen.add(id_idx)
            closed.append(mag_sg.ops[id_idx])
        else:
            closed.append(MagSymOp(R=eye3, t=zero_t, time_reversal=1, t_twelfths=(0, 0, 0)))

        for _, _, op in candidates:
            m_idx = _match_mag(op.R, op.t, op.t_twelfths, op.time_reversal)
            if m_idx is not None and m_idx not in seen:
                seen.add(m_idx)
                closed.append(mag_sg.ops[m_idx])

        q_idx = 0
        while q_idx < len(closed):
            op1 = closed[q_idx]
            q_idx += 1
            for op2 in list(closed):
                R_new = op1.R @ op2.R
                tr_new = op1.time_reversal * op2.time_reversal
                if op1.t_twelfths is not None and op2.t_twelfths is not None:
                    t12_vec = op1.R @ np.array(op2.t_twelfths, dtype=np.int64) + np.array(
                        op1.t_twelfths, dtype=np.int64
                    )
                    t12_new: tuple[int, int, int] | None = (
                        int(t12_vec[0]) % 12,
                        int(t12_vec[1]) % 12,
                        int(t12_vec[2]) % 12,
                    )
                    t_new = np.array(t12_new, dtype=np.float64) / 12.0
                else:
                    t12_new = None
                    t_new = wrap_frac(op1.R @ op2.t + op1.t)
                m_idx = _match_mag(R_new, t_new, t12_new, tr_new)
                if m_idx is not None and m_idx not in seen:
                    seen.add(m_idx)
                    closed.append(mag_sg.ops[m_idx])

        spatial_ops = [SymOp(R=o.R, t=o.t, t_twelfths=o.t_twelfths) for o in closed]
        _, _, _, _, x_geom, max_res = _solve_stabilizer_linear_system(spatial_ops, x_wrapped)
        prox_ok = True
        if tol < 0.25:
            prox_ok = float(np.max(np.abs(periodic_diff(x_geom, x_wrapped)))) <= max(4.0 * tol, 1e-6)
        if max_res < 1e-7 and prox_ok:
            return _cache_ret(closed)
        if len(candidates) <= 1:
            break
        candidates.pop()

    id_idx = _match_mag(eye3, zero_t, (0, 0, 0), 1)
    if id_idx is not None:
        return _cache_ret([mag_sg.ops[id_idx]])
    return _cache_ret([MagSymOp(R=eye3, t=zero_t, time_reversal=1, t_twelfths=(0, 0, 0))])


def constrain_moment(
    mag_sg: ShubnikovGroup,
    xyz: Sequence[float],
    m: Sequence[float] | None = None,
    tol: float = 1e-4,
) -> MomentSymmetryResult:
    """
    Compute magnetic moment constraints under Shubnikov site stabilizer G_s.

    Each stabilizer operator (R, t, tr) imposes tr * det(R) * R @ m = m.
    """
    x_in = np.asarray(xyz, dtype=np.float64)
    if x_in.shape != (3,):
        raise ValueError(f"xyz must have length 3, got shape {x_in.shape}")
    x_wrapped = wrap_frac(x_in)

    stabilizer = _find_closed_mag_stabilizer(mag_sg, x_wrapped, tol=tol)

    eye3 = np.eye(3, dtype=np.float64)
    proj = np.zeros((3, 3), dtype=np.float64)
    blocks: list[np.ndarray] = []
    for op in stabilizer:
        det = int(round(float(np.linalg.det(op.R))))
        B = float(op.time_reversal * det) * op.R.astype(np.float64)
        proj += B
        if not np.allclose(B, eye3, atol=1e-12):
            blocks.append(B - eye3)
    proj /= float(len(stabilizer))

    C_mat = np.vstack(blocks) if blocks else np.zeros((0, 3), dtype=np.float64)
    free_indices, basis_matrix, _, constraints = _rref_right_to_left(
        C_mat, b=None, var_names=_MOMENT_NAMES
    )

    m_proj: np.ndarray | None = None
    if m is not None:
        m_arr = np.asarray(m, dtype=np.float64)
        if m_arr.shape != (3,):
            raise ValueError(f"m must have length 3, got shape {m_arr.shape}")
        m_proj = proj @ m_arr

    return MomentSymmetryResult(
        stabilizer_ops=stabilizer,
        free_dof=len(free_indices),
        free_indices=free_indices,
        free_axes=tuple(_MOMENT_NAMES[i] for i in free_indices),
        basis_matrix=basis_matrix,
        projection_matrix=proj,
        constraints=constraints,
        m_projected=m_proj,
        is_zero_forced=(len(free_indices) == 0),
    )
