"""Sparse/approximate normal-equation matrix assembly, CG, BFGS, and `.a` binary I/O."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import math
import os
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    from scipy import sparse as sp_sparse


def _get_native_solver() -> Any | None:
    from crystra._native import get_core

    core = get_core()
    return getattr(core, "solver", None) if core is not None else None


@dataclass
class SparseAMatrixConfig:
    """Configuration for sparse/approximate normal-equation assembly and `.a` export."""

    memory_limit_mb: float | None = None
    element_tol: float = 0.0
    percent_zeros_threshold: float = 50.0
    approximate_a: bool = False
    report_on: bool = False
    conserve_memory: bool = False
    out_a_matrix_path: str | None = None
    prm_filter: str | None = None


def build_normal_matrix(
    J: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    element_tol: float = 0.0,
    percent_zeros_threshold: float = 50.0,
    approximate_a: bool = False,
    memory_limit_mb: float | None = None,
    native_csc_factory: Any = None,
) -> tuple[np.ndarray | sp_sparse.csc_matrix | Any, dict[str, Any]]:
    """Assemble A = J^T W J with optional row-blocking, pruning, and sparse CSC conversion."""
    j_arr = np.asarray(J, dtype=np.float64)
    if j_arr.ndim != 2:
        raise ValueError(f"Expected 2D Jacobian, got shape {j_arr.shape}")
    m, p = j_arr.shape

    if p == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, {
            "shape": (0, 0),
            "nonzero_count": 0,
            "total_count": 0,
            "percent_zeros": 0.0,
            "percent_nonzero": 100.0,
            "is_sparse": False,
            "report_text": "Non-zero elements in A matrix 100.000%",
        }

    if memory_limit_mb is not None and memory_limit_mb > 0.0:
        mem_bytes = max(8 * p, int(memory_limit_mb * 1024.0 * 1024.0))
        block_rows = max(1, min(m, mem_bytes // (8 * max(p, 1))))
    else:
        block_rows = m if m > 0 else 1

    native_solver = _get_native_solver()
    if native_solver is not None and (
        m * p >= 6_000_000
        or element_tol > 0.0
        or (memory_limit_mb is not None and memory_limit_mb > 0.0)
    ):
        j_c = np.ascontiguousarray(j_arr, dtype=np.float64)
        w_c = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
        (
            a_dense,
            _g_unused,
            _diag_unused,
            is_sparse_out,
            csc_data,
            csc_idx,
            csc_ptr,
            n_nonzero,
            pct_zeros,
            pct_nonzero,
        ) = native_solver.assemble_normal_eqs(
            j_c,
            None,
            w_c,
            float(element_tol),
            float(percent_zeros_threshold),
            bool(approximate_a),
            float(memory_limit_mb) if memory_limit_mb is not None else -1.0,
            False,
        )
        if is_sparse_out:
            if native_csc_factory is not None:
                out_mat: Any = native_csc_factory(csc_data, csc_idx, csc_ptr, (p, p))
            else:
                from scipy import sparse as sp_sparse

                out_mat = sp_sparse.csc_matrix(
                    (csc_data, csc_idx, csc_ptr), shape=(p, p), copy=False
                )
        else:
            out_mat = a_dense
        report = {
            "shape": (p, p),
            "nonzero_count": int(n_nonzero),
            "total_count": int(p * p),
            "percent_zeros": float(pct_zeros),
            "percent_nonzero": float(pct_nonzero),
            "is_sparse": bool(is_sparse_out),
            "block_rows": int(block_rows),
            "report_text": f"Non-zero elements in A matrix {float(pct_nonzero):.3f}%",
        }
        return out_mat, report

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w_sqrt = np.sqrt(np.where(np.isfinite(w) & (w > 0.0), w, 0.0))
    else:
        w_sqrt = None

    if m > 0:
        _bnm_nat = None
        if not bool(int(os.environ.get("CRYSTRA_DISABLE_NATIVE") or os.environ.get("NEWTOPAS_DISABLE_NATIVE") or "0")):
            try:
                from crystra._native import _core as _nat_core  # type: ignore[attr-defined]
                _bnm_nat = getattr(_nat_core.solver, "build_normal_matrix_native", None)
            except Exception:
                _bnm_nat = None
        if _bnm_nat is not None and (m * p >= 8_000_000):
            j_c = np.ascontiguousarray(j_arr, dtype=np.float64)
            w_c = np.ascontiguousarray(w_sqrt, dtype=np.float64) if w_sqrt is not None else None
            a_mat = _bnm_nat(j_c, w_c)
        else:
            a_mat = np.zeros((p, p), dtype=np.float64)
            for start in range(0, m, block_rows):
                end = min(m, start + block_rows)
                blk = j_arr[start:end]
                if w_sqrt is not None:
                    blk = w_sqrt[start:end, None] * blk
                a_mat += blk.T @ blk
            a_mat = 0.5 * (a_mat + a_mat.T)
    else:
        a_mat = np.zeros((p, p), dtype=np.float64)

    # Scale-invariant off-diagonal pruning: |A_ij| < tol * sqrt(|A_ii * A_jj|)
    if element_tol > 0.0 and p > 1:
        diag = np.abs(np.diag(a_mat))
        denom = np.sqrt(np.outer(diag, diag))
        off_diag_mask = ~np.eye(p, dtype=bool)
        prune_mask = off_diag_mask & (
            (denom <= 0.0) | (np.abs(a_mat) < (float(element_tol) * denom))
        )
        a_mat[prune_mask] = 0.0
        a_mat = 0.5 * (a_mat + a_mat.T)

    n_total = p * p
    n_nonzero = int(np.count_nonzero(a_mat))
    pct_zeros = 100.0 * float(n_total - n_nonzero) / float(n_total)
    pct_nonzero = 100.0 - pct_zeros

    exceeds_mem = (
        memory_limit_mb is not None
        and memory_limit_mb > 0.0
        and ((n_total * 8.0) / (1024.0 * 1024.0)) > memory_limit_mb
    )
    use_sparse = bool(
        (pct_zeros >= percent_zeros_threshold and (approximate_a or element_tol > 0.0 or pct_zeros >= percent_zeros_threshold))
        or exceeds_mem
    )

    out_mat: np.ndarray | sp_sparse.csc_matrix
    is_sparse_out = False
    if use_sparse:
        if native_csc_factory is not None:
            nz_c, nz_r = np.nonzero(a_mat.T)
            data_csc = np.ascontiguousarray(a_mat.T[nz_c, nz_r], dtype=np.float64)
            idx_csc = np.ascontiguousarray(nz_r, dtype=np.int64)
            counts_csc = np.bincount(nz_c, minlength=p)
            indptr_csc = np.empty(p + 1, dtype=np.int64)
            indptr_csc[0] = 0
            np.cumsum(counts_csc, out=indptr_csc[1:])
            out_mat = native_csc_factory(data_csc, idx_csc, indptr_csc, (p, p))
        else:
            from scipy import sparse as sp_sparse

            out_mat = sp_sparse.csc_matrix(a_mat)
        is_sparse_out = True
    else:
        out_mat = a_mat

    report = {
        "shape": (p, p),
        "nonzero_count": n_nonzero,
        "total_count": n_total,
        "percent_zeros": pct_zeros,
        "percent_nonzero": pct_nonzero,
        "is_sparse": is_sparse_out,
        "block_rows": int(block_rows),
        "report_text": f"Non-zero elements in A matrix {pct_nonzero:.3f}%",
    }
    return out_mat, report


def bfgs_update_a(
    a_prev: np.ndarray,
    delta_theta: np.ndarray,
    delta_grad: np.ndarray,
) -> np.ndarray:
    """Apply damped BFGS secant rank-2 update to approximate normal matrix A."""
    s = np.asarray(delta_theta, dtype=np.float64)
    y = np.asarray(delta_grad, dtype=np.float64)
    a_cur = np.asarray(a_prev, dtype=np.float64)
    p = s.size
    if p == 0:
        return a_cur

    native_solver = _get_native_solver()
    if native_solver is not None:
        return native_solver.bfgs_update_a(
            np.ascontiguousarray(a_cur, dtype=np.float64),
            np.ascontiguousarray(s, dtype=np.float64),
            np.ascontiguousarray(y, dtype=np.float64),
        )

    s_norm = float(np.linalg.norm(s))
    y_norm = float(np.linalg.norm(y))
    if s_norm <= 1e-30 or y_norm <= 1e-30:
        return a_cur

    sy = float(np.dot(s, y))
    a_s = a_cur @ s
    s_a_s = float(np.dot(s, a_s))
    if s_a_s <= 1e-30:
        return a_cur

    # Powell damping ensures positive definiteness when curvature condition weakens
    if sy < 0.2 * s_a_s:
        theta_d = (0.8 * s_a_s) / max(s_a_s - sy, 1e-30)
        y_eff = theta_d * y + (1.0 - theta_d) * a_s
        sy_eff = float(np.dot(s, y_eff))
    else:
        y_eff = y
        sy_eff = sy

    if sy_eff <= 1e-24 * s_norm * max(y_norm, float(np.linalg.norm(a_s))):
        return a_cur

    a_new = a_cur - np.outer(a_s, a_s) / s_a_s + np.outer(y_eff, y_eff) / sy_eff
    a_new = 0.5 * (a_new + a_new.T)
    if not np.all(np.isfinite(a_new)):
        return a_cur
    return a_new


def _build_diag_scale(diag_vals: np.ndarray, diag_scale: np.ndarray | None) -> np.ndarray:
    if diag_scale is not None:
        d = np.asarray(diag_scale, dtype=np.float64)
        return np.where(np.isfinite(d) & (d > 1e-30), d, 1.0)
    d = np.abs(diag_vals)
    finite_d = d[np.isfinite(d)]
    d_max = float(np.max(finite_d)) if finite_d.size > 0 else 0.0
    if d_max <= 1e-30:
        return np.ones_like(d, dtype=np.float64)
    thresh = max(1e-30, min(1e-12, 1e-12 * d_max))
    repl = thresh
    return np.where(~np.isfinite(d) | (d <= 0.0), 1.0, np.where(d > thresh, d, repl))


def solve_sparse_a(
    A: np.ndarray | sp_sparse.spmatrix,
    g: np.ndarray,
    lam: float,
    diag_scale: np.ndarray | None = None,
    use_lu: bool = False,
) -> np.ndarray:
    """Solve damped normal equations (A + lam * D) x = -g cleanly.

    Here `g` is the gradient of 0.5 * chi2 (so descent direction solves (A + lam D) x = -g).
    """
    rhs = -np.asarray(g, dtype=np.float64)
    p = rhs.size
    if p == 0:
        return np.zeros(0, dtype=np.float64)

    is_sparse_in = False
    is_native_csc_view = False
    if not isinstance(A, np.ndarray):
        if hasattr(A, "data") and hasattr(A, "indices") and hasattr(A, "indptr") and hasattr(A, "tocsc"):
            is_native_csc_view = True
            is_sparse_in = True
        else:
            from scipy import sparse as sp_sparse

            is_sparse_in = bool(sp_sparse.issparse(A))

    native_solver = _get_native_solver()
    if native_solver is not None:
        g_c = np.ascontiguousarray(g, dtype=np.float64)
        d_c = np.ascontiguousarray(diag_scale, dtype=np.float64) if diag_scale is not None else None
        if is_sparse_in:
            a_csc = A if is_native_csc_view else A.tocsc()  # type: ignore[union-attr]
            return native_solver.solve_sparse_a(
                None,
                np.ascontiguousarray(a_csc.data, dtype=np.float64),
                np.ascontiguousarray(a_csc.indices, dtype=np.int64),
                np.ascontiguousarray(a_csc.indptr, dtype=np.int64),
                g_c,
                float(lam),
                d_c,
                bool(use_lu),
            )
        return native_solver.solve_sparse_a(
            np.ascontiguousarray(A, dtype=np.float64),
            None,
            None,
            None,
            g_c,
            float(lam),
            d_c,
            bool(use_lu),
        )

    if is_sparse_in:
        from scipy import sparse as sp_sparse
        from scipy.sparse import linalg as sp_splinalg

        a_csc = A.tocsc()  # type: ignore[union-attr]
        d_vec = _build_diag_scale(a_csc.diagonal(), diag_scale)
        d_mat = sp_sparse.diags(float(lam) * d_vec, format="csc")
        sys_mat = a_csc + d_mat
        try:
            sol = sp_splinalg.spsolve(sys_mat, rhs)
            sol_arr = np.asarray(sol, dtype=np.float64)
            if np.all(np.isfinite(sol_arr)):
                return sol_arr
        except Exception:
            pass
        # Sparse CG fallback
        m_diag = np.maximum(sys_mat.diagonal(), 1e-12)
        m_inv = sp_splinalg.LinearOperator((p, p), matvec=lambda v: v / m_diag, dtype=np.float64)
        sol_cg, info = sp_splinalg.cg(sys_mat, rhs, M=m_inv, rtol=1e-10, maxiter=max(200, 10 * p))
        if info == 0 and np.all(np.isfinite(sol_cg)):
            return np.asarray(sol_cg, dtype=np.float64)
        a_dense = a_csc.toarray()
    else:
        a_dense = np.asarray(A, dtype=np.float64)

    d_vec = _build_diag_scale(np.diag(a_dense), diag_scale)
    sys_dense = a_dense + np.diag(float(lam) * d_vec)

    diag_sys = np.abs(np.diag(sys_dense))
    max_diag = float(np.max(diag_sys)) if diag_sys.size > 0 else 0.0
    a_raw_diag = np.abs(np.diag(a_dense))
    max_a_diag = float(np.max(a_raw_diag)) if a_raw_diag.size > 0 else 0.0
    g_abs = np.abs(g)
    g_max = float(np.max(g_abs)) if g_abs.size > 0 else 0.0
    g_eq = g_abs / np.sqrt(np.maximum(diag_sys, 1e-300))
    g_eq_max = float(np.max(g_eq)) if g_eq.size > 0 else 0.0
    off_abs = np.abs(sys_dense)
    off_norm = (np.sum(off_abs, axis=1) + np.sum(off_abs, axis=0)) - 2.0 * diag_sys
    decoupled_tiny = (
        ((off_norm <= 1e-30) & (
            (diag_sys <= 1e-12 * max_diag)
            | ((diag_sys <= 1e-5) & (diag_sys <= 1e-9 * max_diag))
        ))
        | (
            (max_a_diag > 0.0)
            & (a_raw_diag <= 1e-20 * max_a_diag)
            & (off_norm <= 1e-12 * max_diag)
            & ((g_max <= 0.0) | (g_abs <= 1e-11 * g_max))
            & ((g_eq_max <= 0.0) | (g_eq <= 1e-8 * g_eq_max))
        )
    )

    scale_d = np.where(
        decoupled_tiny,
        0.0,
        np.where(diag_sys > 1e-30, 1.0 / np.sqrt(np.maximum(diag_sys, 1e-30)), 1.0),
    )
    sys_eq = (scale_d[:, None] * sys_dense) * scale_d[None, :]
    rhs_eq = scale_d * rhs

    if use_lu:
        try:
            from scipy import linalg as sp_linalg

            if np.any(decoupled_tiny):
                sys_eq_solve = sys_eq.copy()
                idx_dec = np.flatnonzero(decoupled_tiny)
                sys_eq_solve[idx_dec, idx_dec] = 1.0
            else:
                sys_eq_solve = sys_eq
            rhs_eq_n = float(np.linalg.norm(rhs_eq))
            if lam > 0.0 and p >= 100:
                try:
                    c_fac, c_low = sp_linalg.cho_factor(sys_eq_solve, lower=True, check_finite=False)
                    sol_eq_c = np.asarray(
                        sp_linalg.cho_solve((c_fac, c_low), rhs_eq, check_finite=False),
                        dtype=np.float64,
                    )
                    if np.all(np.isfinite(sol_eq_c)):
                        res_eq_nc = float(np.linalg.norm(sys_eq @ sol_eq_c - rhs_eq))
                        max_sol_eq_c = float(np.max(np.abs(sol_eq_c))) if sol_eq_c.size > 0 else 0.0
                        if (rhs_eq_n <= 1e-30 or res_eq_nc <= 1e-10 * rhs_eq_n) and max_sol_eq_c <= 1e8 * max(1.0, rhs_eq_n):
                            sol_cho = scale_d * sol_eq_c
                            if np.all(np.isfinite(sol_cho)):
                                return np.asarray(sol_cho, dtype=np.float64)
                except Exception:
                    pass
            lu, piv = sp_linalg.lu_factor(sys_eq_solve, check_finite=False)
            sol_eq = np.asarray(sp_linalg.lu_solve((lu, piv), rhs_eq, check_finite=False), dtype=np.float64)
            if np.all(np.isfinite(sol_eq)):
                res_eq_n = float(np.linalg.norm(sys_eq @ sol_eq - rhs_eq))
                max_sol_eq = float(np.max(np.abs(sol_eq))) if sol_eq.size > 0 else 0.0
                if (rhs_eq_n <= 1e-30 or res_eq_n <= 1e-4 * rhs_eq_n) and max_sol_eq <= 1e8 * max(1.0, rhs_eq_n):
                    sol_lu = scale_d * sol_eq
                    if np.all(np.isfinite(sol_lu)):
                        return np.asarray(sol_lu, dtype=np.float64)
        except Exception:
            pass

    sol_eq, *_ = np.linalg.lstsq(sys_eq, rhs_eq, rcond=1e-12)
    sol_ls = scale_d * sol_eq
    if not np.all(np.isfinite(sol_ls)):
        return np.zeros(p, dtype=np.float64)
    return np.asarray(sol_ls, dtype=np.float64)


def solve_cg_normal_equations(
    J: np.ndarray,
    r: np.ndarray,
    lam: float,
    diag_scale: np.ndarray | None = None,
    *,
    weights: np.ndarray | None = None,
    maxiter: int | None = None,
    rtol: float = 1e-10,
) -> np.ndarray:
    """Solve (J^T W J + lam * D) x = -J^T W r via matrix-free Jacobi-preconditioned CG."""
    j_arr = np.asarray(J, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    m, p = j_arr.shape
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 0:
        return np.zeros(p, dtype=np.float64)

    native_solver = _get_native_solver()
    if native_solver is not None:
        j_c = np.ascontiguousarray(j_arr, dtype=np.float64)
        r_c = np.ascontiguousarray(r_arr, dtype=np.float64)
        d_c = np.ascontiguousarray(diag_scale, dtype=np.float64) if diag_scale is not None else None
        w_c = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
        return native_solver.solve_cg_normal_equations(
            j_c,
            r_c,
            float(lam),
            d_c,
            w_c,
            int(maxiter) if maxiter is not None else -1,
            float(rtol),
        )

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w_safe = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_sqrt = np.sqrt(w_safe)
        # Keep scaling view without modifying caller array
        j_eff = w_sqrt[:, None] * j_arr
        r_eff = w_sqrt * r_arr
    else:
        j_eff = j_arr
        r_eff = r_arr

    rhs = -(j_eff.T @ r_eff)
    if float(np.linalg.norm(rhs)) <= 1e-30:
        return np.zeros(p, dtype=np.float64)

    j_col_sq = np.sum(j_eff * j_eff, axis=0)
    d_vec = _build_diag_scale(j_col_sq, diag_scale)
    lam_d = float(lam) * d_vec

    def _matvec(v: np.ndarray) -> np.ndarray:
        return j_eff.T @ (j_eff @ v) + lam_d * v

    from scipy.sparse import linalg as sp_splinalg

    lin_op = sp_splinalg.LinearOperator((p, p), matvec=_matvec, dtype=np.float64)
    precond_diag = j_col_sq + lam_d
    precond_inv = 1.0 / np.where(precond_diag > 1e-30, precond_diag, 1.0)
    m_op = sp_splinalg.LinearOperator((p, p), matvec=lambda v: precond_inv * v, dtype=np.float64)

    n_iter = maxiter if maxiter is not None else max(200, 10 * p)
    sol, _info = sp_splinalg.cg(lin_op, rhs, M=m_op, rtol=rtol, maxiter=n_iter)
    sol_arr = np.asarray(sol, dtype=np.float64)
    if not np.all(np.isfinite(sol_arr)):
        return np.zeros(p, dtype=np.float64)
    return sol_arr


def write_a_matrix_file(
    path: str | Path,
    A: np.ndarray | sp_sparse.spmatrix,
    param_names: Sequence[str],
    param_values: Sequence[float] | None = None,
    prm_filter: str | None = None,
    *,
    zero_tol: float = 0.0,
) -> Path:
    """Write lower-triangular sparse normal matrix binary `.a` file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(A, np.ndarray):
        from scipy import sparse as sp_sparse

        a_dense = A.toarray() if sp_sparse.issparse(A) else np.asarray(A, dtype=np.float64)
    else:
        a_dense = np.asarray(A, dtype=np.float64)
    p = len(param_names)
    if a_dense.shape != (p, p):
        raise ValueError(f"A shape {a_dense.shape} does not match {p} parameter names")

    vals = (
        [float(v) for v in param_values]
        if param_values is not None
        else [0.0] * p
    )

    if prm_filter:
        selected = [i for i, name in enumerate(param_names) if fnmatch.fnmatch(name, prm_filter)]
    else:
        selected = list(range(p))

    _row_dt = np.dtype([("col", "<i4"), ("val", "<f8")], align=False)
    sel_arr = np.asarray(selected, dtype=np.int64)
    buf = bytearray()
    for out_row, orig_i in enumerate(selected):
        name_bytes = str(param_names[orig_i]).encode("ascii", errors="replace")
        buf.extend(name_bytes + b"\x00")
        buf.extend(struct.pack("<d", vals[orig_i]))
        cols_orig = sel_arr[: out_row + 1]
        row_vals = np.asarray(a_dense[orig_i, cols_orig], dtype=np.float64)
        out_cols = np.arange(out_row + 1, dtype=np.int32)
        keep_mask = np.abs(row_vals) > zero_tol
        keep_mask[out_row] = True
        k_cols = out_cols[keep_mask]
        k_vals = row_vals[keep_mask]
        if k_cols.size > 0:
            packed = np.empty(k_cols.size, dtype=_row_dt)
            packed["col"] = k_cols
            packed["val"] = k_vals
            buf.extend(packed.tobytes())

    target.write_bytes(bytes(buf))
    return target


def read_a_matrix_file(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read lower-triangular sparse normal matrix binary `.a` file into (names, values, A)."""
    raw = Path(path).read_bytes()
    names: list[str] = []
    values: list[float] = []
    rows_entries: list[list[tuple[int, float]]] = []

    offset = 0
    n_bytes = len(raw)
    row_idx = 0
    while offset < n_bytes:
        nul_idx = raw.find(b"\x00", offset)
        if nul_idx < 0:
            raise ValueError(f"Corrupt .a file {path}: missing null terminator at offset {offset}")
        name = raw[offset:nul_idx].decode("ascii", errors="replace")
        offset = nul_idx + 1
        if offset + 8 > n_bytes:
            raise ValueError(f"Corrupt .a file {path}: truncated value for {name!r}")
        (val,) = struct.unpack_from("<d", raw, offset)
        offset += 8

        entries: list[tuple[int, float]] = []
        while True:
            if offset + 12 > n_bytes:
                raise ValueError(f"Corrupt .a file {path}: truncated matrix entry in row {row_idx}")
            col_idx, a_ij = struct.unpack_from("<id", raw, offset)
            offset += 12
            entries.append((int(col_idx), float(a_ij)))
            if col_idx == row_idx:
                break
            if col_idx > row_idx or col_idx < 0:
                raise ValueError(
                    f"Corrupt .a file {path}: invalid column index {col_idx} in row {row_idx}"
                )

        names.append(name)
        values.append(float(val))
        rows_entries.append(entries)
        row_idx += 1

    p = len(names)
    a_mat = np.zeros((p, p), dtype=np.float64)
    for i, entries in enumerate(rows_entries):
        for j, v in entries:
            a_mat[i, j] = v
            a_mat[j, i] = v

    return names, np.asarray(values, dtype=np.float64), a_mat


def summarize_system_a_matrix(
    A: np.ndarray | sp_sparse.spmatrix,
    param_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Produce compact diagnostic summary for A-matrix inspection."""
    if not isinstance(A, np.ndarray):
        from scipy import sparse as sp_sparse

        a_dense = A.toarray() if sp_sparse.issparse(A) else np.asarray(A, dtype=np.float64)
    else:
        a_dense = np.asarray(A, dtype=np.float64)
    p = a_dense.shape[0]
    n_total = p * p
    n_nz = int(np.count_nonzero(a_dense))
    diag = np.diag(a_dense) if p > 0 else np.zeros(0, dtype=np.float64)
    return {
        "n_params": p,
        "nonzero_count": n_nz,
        "total_count": n_total,
        "percent_nonzero": (100.0 * n_nz / n_total) if n_total > 0 else 100.0,
        "min_diag": float(np.min(diag)) if p > 0 else 0.0,
        "max_diag": float(np.max(diag)) if p > 0 else 0.0,
        "names": list(param_names) if param_names is not None else [],
    }


__all__ = [
    "SparseAMatrixConfig",
    "bfgs_update_a",
    "build_normal_matrix",
    "read_a_matrix_file",
    "solve_cg_normal_equations",
    "solve_sparse_a",
    "summarize_system_a_matrix",
    "write_a_matrix_file",
]
