"""Shared lazy native-bridge helpers for ``crystra.physics`` and ``crystra.solver``."""

from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np

PEAK_KIND_MAP: dict[str, int] = {
    "fp": 0,
    "pv": 1,
    "spv": 2,
    "pvii": 3,
    "spvii": 4,
}

_FT_VM_KERNEL_CACHE: OrderedDict[Any, tuple[Any, np.ndarray, float]] = OrderedDict()
_FT_VM_KERNEL_LOCK = threading.Lock()
_PB_ANCHOR_PROF_CACHE: OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], np.ndarray, int]] = OrderedDict()
_PB_ANCHOR_PROF_LOCK = threading.Lock()
_PB_ANCHOR_PROF_BYTES = 0
_PB_ANCHOR_PROF_MAX_BYTES = 256 * 1024 * 1024


def clear_native_bridge_caches() -> None:
    """Clear bounded module-global native bridge caches at session boundaries."""
    global _PB_ANCHOR_PROF_BYTES
    with _FT_VM_KERNEL_LOCK:
        _FT_VM_KERNEL_CACHE.clear()
    with _PB_ANCHOR_PROF_LOCK:
        _PB_ANCHOR_PROF_CACHE.clear()
        _PB_ANCHOR_PROF_BYTES = 0
    _RFFTFREQ_CACHE.clear()
    with _PREPACKED_FT_UD_LOCK:
        _PREPACKED_FT_UD_CACHE.clear()
        _PREPACKED_SLOT_CACHE.clear()
        _PREPACKED_ALL_SLOTS_CACHE.clear()


def get_native_physics() -> Any:
    """Return ``crystra._native.get_core().physics`` if enabled/available, else ``None``."""
    from crystra._native import get_core

    core = get_core()
    return core.physics if core is not None else None


def pack_peak_type_params(pt: Any) -> tuple[float, float, float, float]:
    """Pack ``PeakTypeSpec.params`` into fixed 4-float tuple ``(p0, p1, p2, p3)``."""
    kind = pt.kind
    params = pt.params
    if kind == "fp":
        return (0.0, 0.0, 0.0, 0.0)
    if kind == "pv":
        return (float(params.get("pv_fwhm", 0.0)), float(params.get("pv_lor", 0.0)), 0.0, 0.0)
    if kind == "spv":
        return (
            float(params.get("spv_h1", 0.0)),
            float(params.get("spv_h2", 0.0)),
            float(params.get("spv_l1", 0.0)),
            float(params.get("spv_l2", 0.0)),
        )
    if kind == "pvii":
        if "h" in params or "m" in params:
            h = float(params.get("h", 0.0))
            m = float(params.get("m", 0.0))
            return (h, h, m, m)
        return (
            float(params.get("h1", 0.0)),
            float(params.get("h2", 0.0)),
            float(params.get("m1", 0.0)),
            float(params.get("m2", 0.0)),
        )
    if kind == "spvii":
        return (
            float(params.get("h1", 0.0)),
            float(params.get("h2", 0.0)),
            float(params.get("m1", 0.0)),
            float(params.get("m2", 0.0)),
        )
    raise ValueError(f"Unsupported peak_type kind {kind!r}")


def _extract_stacked_hat_intervals(op: Any) -> tuple[list[tuple[float, float, float]], float]:
    intervals: list[tuple[float, float, float]] = []
    max_span = 0.0
    if op.hats is not None:
        for kind_str, span_val, h_val in op.hats:
            s_f = float(span_val)
            h_f = float(h_val)
            if h_f < 0.0:
                raise ValueError(f"hat_height must be >= 0 (got {h_val})")
            max_span = max(max_span, abs(s_f))
            if kind_str == "whole_hat":
                if s_f < 0.0:
                    raise ValueError(f"whole_hat width must be >= 0 (got {span_val})")
                if s_f > 0.0 and h_f > 0.0:
                    intervals.append((-0.5 * s_f, 0.5 * s_f, h_f))
            elif kind_str == "half_hat":
                if s_f > 0.0 and h_f > 0.0:
                    intervals.append((-s_f, 0.0, h_f))
                elif s_f < 0.0 and h_f > 0.0:
                    intervals.append((0.0, abs(s_f), h_f))
            else:
                raise ValueError(f"Unknown stacked hat component kind {kind_str!r}")
    else:
        for item in op.whole_hats:
            if isinstance(item, (tuple, list)):
                w_f, h_f = float(item[0]), float(item[1])
            else:
                w_f, h_f = float(item), 1.0
            if w_f < 0.0 or h_f < 0.0:
                raise ValueError("Invalid whole_hat parameter")
            max_span = max(max_span, 0.5 * abs(w_f))
            if w_f > 0.0 and h_f > 0.0:
                intervals.append((-0.5 * w_f, 0.5 * w_f, h_f))
        for item in op.half_hats:
            if isinstance(item, (tuple, list)):
                s_f, h_f = float(item[0]), float(item[1])
            else:
                s_f, h_f = float(item), 1.0
            if h_f < 0.0:
                raise ValueError("Invalid half_hat height")
            max_span = max(max_span, abs(s_f))
            if s_f > 0.0 and h_f > 0.0:
                intervals.append((-s_f, 0.0, h_f))
            elif s_f < 0.0 and h_f > 0.0:
                intervals.append((0.0, abs(s_f), h_f))
    return intervals, max_span


_RFFTFREQ_CACHE: dict[tuple[int, float], np.ndarray] = {}


def _get_cached_rfftfreq(n_fft: int, dx_ft: float) -> np.ndarray:
    key = (n_fft, dx_ft)
    arr = _RFFTFREQ_CACHE.get(key)
    if arr is None:
        if len(_RFFTFREQ_CACHE) > 256:
            _RFFTFREQ_CACHE.clear()
        arr = np.fft.rfftfreq(n_fft, d=dx_ft)
        _RFFTFREQ_CACHE[key] = arr
    return arr


_PREPACKED_FT_UD_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_PREPACKED_SLOT_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_PREPACKED_ALL_SLOTS_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_PREPACKED_FT_UD_LOCK = threading.RLock()
_PREPACKED_FT_UD_MAX = 1024
_PREPACKED_SLOT_MAX = 2048


def _build_prepacked_ft_ud_csr(
    p_list: Any,
    row_idxs: np.ndarray | None,
    dx_per_item: Sequence[float] | None,
    phys_mod: Any,
) -> tuple[Any, ...] | None:
    ft_ud_encs = getattr(p_list, "_ft_ud_encs", ())
    if not ft_ud_encs or phys_mod is None:
        return None
    # Check no adjacent FT slots (adjacent FT slots combine via spectral multiplication)
    ft_cols = [ci for ci, ce in ft_ud_encs if ce[0] == "ft"]
    for idx_f in range(len(ft_cols) - 1):
        if ft_cols[idx_f] + 1 == ft_cols[idx_f + 1]:
            return None
    if ft_cols and not hasattr(phys_mod, "ft_conv_kernels_batch_from_spec"):
        return None

    m = int(row_idxs.size) if row_idxs is not None else int(p_list._n_items)
    if m == 0:
        return None
    dx_arr = (
        np.ascontiguousarray(dx_per_item, dtype=np.float64)
        if dx_per_item is not None
        else np.full(m, 0.005, dtype=np.float64)
    )
    if dx_arr.shape[0] != m or np.any(dx_arr <= 0.0) or not np.all(np.isfinite(dx_arr)):
        return None

    dx_bytes = dx_arr.tobytes()
    if row_idxs is None:
        _pl_ft_cache = getattr(p_list, "_prepacked_ft_ud_cache", None)
        if _pl_ft_cache is not None:
            _pl_hit = _pl_ft_cache.get((id(phys_mod), dx_bytes))
            if _pl_hit is not None:
                return _pl_hit

    ridx_bytes = b"" if row_idxs is None else np.ascontiguousarray(row_idxs, dtype=np.int64).tobytes()
    _pl_sig_cache = getattr(p_list, "_ft_ud_sig_cache", None)
    if _pl_sig_cache is None:
        _pl_sig_cache = {}
        try:
            setattr(p_list, "_ft_ud_sig_cache", _pl_sig_cache)
        except Exception:
            _pl_sig_cache = {}
    ce_sig_parts: list[Any] = []
    for ci, ce in ft_ud_encs:
        ek = ce[0]
        if ek == "ud":
            _, _vm_u, prog_u, bp_u, rs_mat_u, mins_u, maxs_u, hx_u, _ = ce
            _skey_stat = ("ud", ci, ridx_bytes)
            _stat_hit = _pl_sig_cache.get(_skey_stat)
            if _stat_hit is None:
                rs_m_c = rs_mat_u if row_idxs is None else np.ascontiguousarray(rs_mat_u[row_idxs], dtype=np.float64)
                mins_m_c = mins_u if row_idxs is None else mins_u[row_idxs]
                maxs_m_c = maxs_u if row_idxs is None else maxs_u[row_idxs]
                _stat_hit = (
                    rs_m_c.tobytes(),
                    np.ascontiguousarray(mins_m_c, dtype=np.float64).tobytes(),
                    np.ascontiguousarray(maxs_m_c, dtype=np.float64).tobytes(),
                )
                if len(_pl_sig_cache) < 256:
                    _pl_sig_cache[_skey_stat] = _stat_hit
            ce_sig_parts.append((
                "ud",
                id(prog_u),
                np.ascontiguousarray(bp_u, dtype=np.float64).tobytes(),
                _stat_hit[0],
                _stat_hit[1],
                _stat_hit[2],
                bool(hx_u),
            ))
        elif ek == "ft":
            _, _vm_f, prog_f, bp_f, rs_mat_f, rngs_f, mins_f, hfk_f, _ = ce
            _skey_stat = ("ft", ci, ridx_bytes)
            _stat_hit = _pl_sig_cache.get(_skey_stat)
            if _stat_hit is None:
                rs_m_c = rs_mat_f if row_idxs is None else np.ascontiguousarray(rs_mat_f[row_idxs], dtype=np.float64)
                rngs_m_c = rngs_f if row_idxs is None else rngs_f[row_idxs]
                mins_m_c = mins_f if row_idxs is None else mins_f[row_idxs]
                _stat_hit = (
                    rs_m_c.tobytes(),
                    np.ascontiguousarray(rngs_m_c, dtype=np.float64).tobytes(),
                    np.ascontiguousarray(mins_m_c, dtype=np.float64).tobytes(),
                )
                if len(_pl_sig_cache) < 256:
                    _pl_sig_cache[_skey_stat] = _stat_hit
            ce_sig_parts.append((
                "ft",
                id(prog_f),
                np.ascontiguousarray(bp_f, dtype=np.float64).tobytes(),
                _stat_hit[0],
                _stat_hit[1],
                _stat_hit[2],
                bool(hfk_f),
            ))
        else:
            ce_sig_parts.append((ek,))
    all_slots_key = (
        id(phys_mod),
        int(p_list._k_ops),
        int(m),
        ridx_bytes,
        dx_bytes,
        tuple((ci, sig) for (ci, _), sig in zip(ft_ud_encs, ce_sig_parts)),
    )
    with _PREPACKED_FT_UD_LOCK:
        all_hit = _PREPACKED_ALL_SLOTS_CACHE.get(all_slots_key)
        if all_hit is not None:
            _PREPACKED_ALL_SLOTS_CACHE.move_to_end(all_slots_key)
    if all_hit is not None:
        op_offsets_h, pre_kern_offs_h, pre_kern_weights_h, pre_kern_meta_h, empty_shat_h, slot_stamps_h = all_hit
        if row_idxs is None:
            kinds_2d_h = p_list._op_kinds_2d
            f64_3d_h = p_list._op_f64_3d.copy()
            i32_3d_h = p_list._op_i32_3d.copy()
        else:
            kinds_2d_h = np.ascontiguousarray(p_list._op_kinds_2d[row_idxs], dtype=np.int32)
            f64_3d_h = np.ascontiguousarray(p_list._op_f64_3d[row_idxs], dtype=np.float64)
            i32_3d_h = np.ascontiguousarray(p_list._op_i32_3d[row_idxs], dtype=np.int32)
        for ci_h, sf64_h, si32_h in slot_stamps_h:
            f64_3d_h[:, ci_h, 0] = sf64_h
            i32_3d_h[:, ci_h, 0] = si32_h
        res_hit_fast = (
            op_offsets_h,
            kinds_2d_h.reshape(-1),
            f64_3d_h.reshape(-1, 8),
            i32_3d_h.reshape(-1, 4),
            empty_shat_h,
            pre_kern_offs_h,
            pre_kern_weights_h,
            pre_kern_meta_h,
        )
        if row_idxs is None:
            try:
                _pl_fc = getattr(p_list, "_prepacked_ft_ud_cache", None)
                if _pl_fc is None:
                    _pl_fc = {}
                    setattr(p_list, "_prepacked_ft_ud_cache", _pl_fc)
                if len(_pl_fc) < 16:
                    _pl_fc[(id(phys_mod), dx_bytes)] = res_hit_fast
            except Exception:
                pass
        return res_hit_fast

    if row_idxs is None:
        kinds_2d = p_list._op_kinds_2d.copy()
        f64_3d = p_list._op_f64_3d.copy()
        i32_3d = p_list._op_i32_3d.copy()
    else:
        kinds_2d = np.ascontiguousarray(p_list._op_kinds_2d[row_idxs], dtype=np.int32)
        f64_3d = np.ascontiguousarray(p_list._op_f64_3d[row_idxs], dtype=np.float64)
        i32_3d = np.ascontiguousarray(p_list._op_i32_3d[row_idxs], dtype=np.int32)

    pre_offs_chunks: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
    pre_weights_chunks: list[np.ndarray] = []
    pre_meta_chunks: list[np.ndarray] = []
    slot_stamps: list[tuple[int, np.ndarray, np.ndarray]] = []
    cur_w_off = 0
    cur_pk_base = 0
    dx_list: list[float] | None = None

    for (ci, ce), ce_sig_i in zip(ft_ud_encs, ce_sig_parts):
        ek = ce[0]
        slot_key = (id(phys_mod), int(m), dx_bytes, ce_sig_i)
        with _PREPACKED_FT_UD_LOCK:
            slot_hit = _PREPACKED_SLOT_CACHE.get(slot_key)
            if slot_hit is not None:
                _PREPACKED_SLOT_CACHE.move_to_end(slot_key)
        if slot_hit is not None:
            s_f64, s_i32, s_offs_rel, s_w, s_meta = slot_hit
            s_i32_abs = cur_pk_base + s_i32
            f64_3d[:, ci, 0] = s_f64
            i32_3d[:, ci, 0] = s_i32_abs
            slot_stamps.append((ci, s_f64, s_i32_abs))
            pre_offs_chunks.append(s_offs_rel + cur_w_off)
            pre_weights_chunks.append(s_w)
            pre_meta_chunks.append(s_meta)
            cur_w_off += int(s_w.size)
            cur_pk_base += m
            continue

        if ek == "ud":
            _, vm_u, prog_u, bp_u, rs_mat_u, mins_u, maxs_u, hx_u, _ = ce
            if not hasattr(vm_u, "eval_ud_kernels_batch_multi_rs"):
                return None
            rs_m = rs_mat_u if row_idxs is None else np.ascontiguousarray(rs_mat_u[row_idxs], dtype=np.float64)
            mins_m = mins_u if row_idxs is None else mins_u[row_idxs]
            maxs_m = maxs_u if row_idxs is None else maxs_u[row_idxs]
            lo_arr = np.ascontiguousarray(-np.abs(mins_m), dtype=np.float64)
            hi_arr = np.ascontiguousarray(np.maximum(0.0, maxs_m), dtype=np.float64)
            if np.any(hi_arr < lo_arr):
                return None
            ok_u, offs_u, w_u, meta_u = vm_u.eval_ud_kernels_batch_multi_rs(
                prog_u, bp_u, rs_m, dx_arr, lo_arr, hi_arr, bool(hx_u)
            )
            if not ok_u:
                return None
            s_f64 = np.maximum(np.abs(lo_arr), np.abs(hi_arr))
            s_i32 = np.arange(m, dtype=np.int32)
            s_offs_rel = np.asarray(offs_u[1:], dtype=np.int64)
            s_w = np.asarray(w_u, dtype=np.float64)
            s_meta = np.asarray(meta_u, dtype=np.float64).reshape(-1, 3)
        elif ek == "ft":
            _, vm_f, prog_f, bp_f, rs_mat_f, rngs_f, mins_f, hfk_f, _ = ce
            rs_m = rs_mat_f if row_idxs is None else np.ascontiguousarray(rs_mat_f[row_idxs], dtype=np.float64)
            rngs_m = np.ascontiguousarray(rngs_f if row_idxs is None else rngs_f[row_idxs], dtype=np.float64)
            mins_m = np.ascontiguousarray(mins_f if row_idxs is None else mins_f[row_idxs], dtype=np.float64)
            if np.any(rngs_m <= 0.0) or not np.all(np.isfinite(rngs_m)):
                return None
            if hasattr(vm_f, "eval_ft_conv_kernels_packed_multi"):
                ok_f, offs_f, w_f, meta_f = vm_f.eval_ft_conv_kernels_packed_multi(
                    prog_f, bp_f, rs_m, dx_arr, rngs_m, mins_m, bool(hfk_f), True
                )
                if not ok_f:
                    return None
                s_f64 = rngs_m
                s_i32 = np.arange(m, dtype=np.int32)
                s_offs_rel = np.asarray(offs_f[1:], dtype=np.int64)
                s_w = np.asarray(w_f, dtype=np.float64)
                s_meta = np.asarray(meta_f, dtype=np.float64).reshape(-1, 3)
            else:
                if not hasattr(vm_f, "eval_batch_multi_rs"):
                    return None
                if dx_list is None:
                    dx_list = dx_arr.tolist()
                ch_all = np.maximum(1, np.ceil(rngs_m / dx_arr).astype(np.int64)) + 4
                min_n_all = np.maximum(64, 4 * ch_all + 1)
                n_fft_all = np.where(min_n_all <= 1, 1, np.left_shift(1, np.ceil(np.log2(np.maximum(min_n_all, 1))).astype(np.int64)))
                n_fft_list = n_fft_all.tolist()
                mins_list = mins_m.tolist()
                has_multi_ft = hasattr(phys_mod, "ft_conv_kernels_packed_from_spec_multi")
                groups: dict[tuple[Any, ...], list[int]] = {}
                if has_multi_ft:
                    for ri in range(m):
                        groups.setdefault((dx_list[ri], n_fft_list[ri]), []).append(ri)
                else:
                    for ri in range(m):
                        groups.setdefault((dx_list[ri], n_fft_list[ri], mins_list[ri]), []).append(ri)
                ft_offs_chunks: list[np.ndarray] = []
                ft_w_chunks: list[np.ndarray] = []
                ft_meta_chunks: list[np.ndarray] = []
                ft_w_off = 0
                ft_pk_off = 0
                s_i32 = np.empty(m, dtype=np.int32)
                for gkey, idx_list in groups.items():
                    dx_v = float(gkey[0])
                    n_fft_v = int(gkey[1])
                    idx_a = np.asarray(idx_list, dtype=np.intp)
                    m_g = int(idx_a.size)
                    freqs = _get_cached_rfftfreq(n_fft_v, 0.5 * dx_v)
                    n_fi = int(freqs.size)
                    rs_sub = rs_m if m_g == m else np.ascontiguousarray(rs_m[idx_a], dtype=np.float64)
                    out_t = np.empty((m_g, n_fi), dtype=np.float64)
                    if not vm_f.eval_batch_multi_rs(prog_f, bp_f, rs_sub, [freqs] if hfk_f else [], n_fi, out_t, []):
                        return None
                    ch_sub = np.ascontiguousarray(ch_all[idx_a], dtype=np.int64)
                    if has_multi_ft:
                        min_sub = np.ascontiguousarray(mins_m[idx_a], dtype=np.float64)
                        offs_g_p, w_flat_p, meta_p = phys_mod.ft_conv_kernels_packed_from_spec_multi(
                            out_t, n_fft_v, ch_sub, dx_v, min_sub, True
                        )
                        ft_w_chunks.append(np.asarray(w_flat_p, dtype=np.float64))
                        offs_g_np = np.asarray(offs_g_p, dtype=np.int64)
                        ft_offs_chunks.append(offs_g_np[1:] + ft_w_off)
                        ft_w_off += int(offs_g_np[-1])
                        ft_meta_chunks.append(np.asarray(meta_p, dtype=np.float64).reshape(-1, 3))
                    elif hasattr(phys_mod, "ft_conv_kernels_packed_from_spec"):
                        min_v = float(gkey[2])
                        offs_g_p, w_flat_p, meta_p = phys_mod.ft_conv_kernels_packed_from_spec(
                            out_t, n_fft_v, ch_sub, dx_v, min_v, True
                        )
                        ft_w_chunks.append(np.asarray(w_flat_p, dtype=np.float64))
                        offs_g_np = np.asarray(offs_g_p, dtype=np.int64)
                        ft_offs_chunks.append(offs_g_np[1:] + ft_w_off)
                        ft_w_off += int(offs_g_np[-1])
                        ft_meta_chunks.append(np.asarray(meta_p, dtype=np.float64).reshape(-1, 3))
                    else:
                        min_v = float(gkey[2])
                        max_ch = int(np.max(ch_sub))
                        w_mat, origs, wlens = phys_mod.ft_conv_kernels_batch_from_spec(
                            out_t, n_fft_v, max_ch, dx_v, min_v, True, ch_sub
                        )
                        out_n = int(w_mat.shape[1])
                        all_full = bool(np.all(wlens == out_n))
                        if all_full:
                            ft_w_chunks.append(np.ascontiguousarray(w_mat.reshape(-1), dtype=np.float64))
                            offs_g = np.arange(1, m_g + 1, dtype=np.int64) * out_n + ft_w_off
                            ft_w_off += m_g * out_n
                        else:
                            wl_np = np.asarray(wlens, dtype=np.int64)
                            offs_g = np.cumsum(wl_np) + ft_w_off
                            ft_w_off += int(offs_g[-1] - ft_w_off)
                            for r_g in range(m_g):
                                ft_w_chunks.append(np.ascontiguousarray(w_mat[r_g, : int(wl_np[r_g])], dtype=np.float64))
                        ft_offs_chunks.append(offs_g)
                        meta_g = np.ones((m_g, 3), dtype=np.float64)
                        meta_g[:, 0] = np.asarray(origs, dtype=np.float64)
                        ft_meta_chunks.append(meta_g)
                    s_i32[idx_a] = ft_pk_off + np.arange(m_g, dtype=np.int32)
                    ft_pk_off += m_g
                s_f64 = np.ascontiguousarray(rngs_m, dtype=np.float64)
                s_offs_rel = ft_offs_chunks[0] if len(ft_offs_chunks) == 1 else np.ascontiguousarray(np.concatenate(ft_offs_chunks), dtype=np.int64)
                s_w = ft_w_chunks[0] if len(ft_w_chunks) == 1 else (np.ascontiguousarray(np.concatenate(ft_w_chunks), dtype=np.float64) if ft_w_chunks else np.empty(0, dtype=np.float64))
                s_meta = ft_meta_chunks[0] if len(ft_meta_chunks) == 1 else np.ascontiguousarray(np.vstack(ft_meta_chunks), dtype=np.float64)
        else:
            continue

        slot_val = (s_f64, s_i32, s_offs_rel, s_w, s_meta)
        with _PREPACKED_FT_UD_LOCK:
            _PREPACKED_SLOT_CACHE[slot_key] = slot_val
            while len(_PREPACKED_SLOT_CACHE) > _PREPACKED_SLOT_MAX:
                _PREPACKED_SLOT_CACHE.popitem(last=False)

        s_i32_abs = cur_pk_base + s_i32
        f64_3d[:, ci, 0] = s_f64
        i32_3d[:, ci, 0] = s_i32_abs
        slot_stamps.append((ci, s_f64, s_i32_abs))
        pre_offs_chunks.append(s_offs_rel + cur_w_off)
        pre_weights_chunks.append(s_w)
        pre_meta_chunks.append(s_meta)
        cur_w_off += int(s_w.size)
        cur_pk_base += m

    k = int(p_list._k_ops)
    op_offsets = np.arange(0, (m + 1) * k, k, dtype=np.int32)
    pre_kern_offs = (
        np.ascontiguousarray(np.concatenate(pre_offs_chunks), dtype=np.int64)
        if len(pre_offs_chunks) > 1
        else pre_offs_chunks[0]
    )
    if len(pre_weights_chunks) == 1:
        pre_kern_weights = np.ascontiguousarray(pre_weights_chunks[0], dtype=np.float64)
    elif pre_weights_chunks:
        pre_kern_weights = np.ascontiguousarray(np.concatenate(pre_weights_chunks), dtype=np.float64)
    else:
        pre_kern_weights = np.empty(0, dtype=np.float64)
    pre_kern_meta = (
        np.ascontiguousarray(pre_meta_chunks[0], dtype=np.float64)
        if len(pre_meta_chunks) == 1
        else np.ascontiguousarray(np.vstack(pre_meta_chunks), dtype=np.float64)
    )
    empty_shat = np.empty((0, 3), dtype=np.float64)
    res_csr = (
        op_offsets,
        kinds_2d.reshape(-1),
        f64_3d.reshape(-1, 8),
        i32_3d.reshape(-1, 4),
        empty_shat,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    )
    all_val = (op_offsets, pre_kern_offs, pre_kern_weights, pre_kern_meta, empty_shat, tuple(slot_stamps))
    with _PREPACKED_FT_UD_LOCK:
        _PREPACKED_ALL_SLOTS_CACHE[all_slots_key] = all_val
        while len(_PREPACKED_ALL_SLOTS_CACHE) > _PREPACKED_FT_UD_MAX:
            _PREPACKED_ALL_SLOTS_CACHE.popitem(last=False)
    if row_idxs is None:
        try:
            _pl_fc = getattr(p_list, "_prepacked_ft_ud_cache", None)
            if _pl_fc is None:
                _pl_fc = {}
                setattr(p_list, "_prepacked_ft_ud_cache", _pl_fc)
            if len(_pl_fc) < 16:
                _pl_fc[(id(phys_mod), dx_bytes)] = res_csr
        except Exception:
            pass
    return res_csr


def pack_conv_ops_batch(
    ops_per_item: Sequence[Sequence[Any]],
    *,
    dx_per_item: Sequence[float] | None = None,
    rs_mm: float = 173.0,
    rp_mm: float = 173.0,
    phys_mod: Any = None,
    allow_precomputed_ft_ud: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
] | None:
    """Pack per-item ``ConvOp`` sequences into flat CSR arrays for ``_core.physics``.

    Returns ``None`` if any operation cannot be represented natively (e.g., ``ModifyPeakOp``,
    or ``FtConvOp``/``UserDefinedConvOp`` when ``allow_precomputed_ft_ud=False``).
    """
    _direct_csr = getattr(ops_per_item, "_prepacked_csr", None)
    if (
        _direct_csr is not None
        and abs(float(rs_mm) - float(getattr(ops_per_item, "_rs_mm", rs_mm))) <= 1e-12
        and abs(float(rp_mm) - float(getattr(ops_per_item, "_rp_mm", rp_mm))) <= 1e-12
    ):
        return _direct_csr
    if (
        allow_precomputed_ft_ud
        and getattr(ops_per_item, "_ft_ud_encs", ())
        and abs(float(rs_mm) - float(getattr(ops_per_item, "_rs_mm", rs_mm))) <= 1e-12
        and abs(float(rp_mm) - float(getattr(ops_per_item, "_rp_mm", rp_mm))) <= 1e-12
    ):
        _fast_ft_ud = _build_prepacked_ft_ud_csr(ops_per_item, None, dx_per_item, phys_mod)
        if _fast_ft_ud is not None:
            return _fast_ft_ud

    n_items = len(ops_per_item)
    if n_items > 0:
        _p0 = getattr(ops_per_item[0], "_prepacked_parent", None)
        if (
            _p0 is not None
            and abs(float(rs_mm) - _p0._rs_mm) <= 1e-12
            and abs(float(rp_mm) - _p0._rp_mm) <= 1e-12
            and all(getattr(_it, "_prepacked_parent", None) is _p0 for _it in ops_per_item)
        ):
            _same_ord = (n_items == _p0._n_items and all(_it._row_idx == _i for _i, _it in enumerate(ops_per_item)))
            _ridxs_p = None if _same_ord else np.fromiter((_it._row_idx for _it in ops_per_item), dtype=np.intp, count=n_items)
            if _p0._prepacked_csr is not None:
                return _p0._prepacked_csr if _same_ord else _p0.slice_csr(_ridxs_p)
            if allow_precomputed_ft_ud and getattr(_p0, "_ft_ud_encs", ()):
                _fast_ft_ud_r = _build_prepacked_ft_ud_csr(_p0, _ridxs_p, dx_per_item, phys_mod)
                if _fast_ft_ud_r is not None:
                    return _fast_ft_ud_r

    from crystra.physics.fpa_conv import (
        AxialConvOp,
        CapillaryConvOp,
        CirclesConvOp,
        ExpConvConstOp,
        FtConvOp,
        GaussConvOp,
        HatConvOp,
        LorConvOp,
        LpsdConvOp,
        ModifyPeakOp,
        OneOnXConvOp,
        StackedHatsConvOp,
        StackOp,
        UserDefinedConvOp,
        _eval_ft_spectrum,
    )

    n_items = len(ops_per_item)
    op_offsets = np.empty(n_items + 1, dtype=np.int32)
    op_offsets[0] = 0

    kinds_list: list[int] = []
    f64_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    i32_rows: list[tuple[int, int, int, int]] = []
    shat_rows: list[tuple[float, float, float]] = []

    pre_offsets: list[int] = [0]
    pre_weights_chunks: list[np.ndarray] = []
    pre_meta_rows: list[tuple[float, float, float]] = []
    ft_cache: dict[tuple[Any, ...], int] = {}

    pre_ft_map: dict[tuple[int, int], tuple[int, float, int]] = {}
    _need_ft_scan = False
    if (
        allow_precomputed_ft_ud
        and phys_mod is not None
        and n_items >= 4
        and hasattr(phys_mod, "ft_conv_kernels_batch_from_spec")
    ):
        for _probe_ops in (ops_per_item[0], ops_per_item[-1]):
            if any(type(_op_p) is FtConvOp or isinstance(_op_p, FtConvOp) for _op_p in _probe_ops):
                _need_ft_scan = True
                break
    if _need_ft_scan:
        from crystra.inp._vm_bridge import get_native_vm

        _vm_mod_ft = get_native_vm()
        if _vm_mod_ft is not None and hasattr(_vm_mod_ft, "eval_batch_multi_rs"):
            _ft_groups: dict[tuple[Any, ...], list[tuple[int, int, int, float, list[Any]]]] = {}
            for _ii, _ops in enumerate(ops_per_item):
                _dx_i = float(dx_per_item[_ii]) if dx_per_item is not None else 0.005
                _n_o = len(_ops)
                _oi = 0
                while _oi < _n_o:
                    _op = _ops[_oi]
                    if isinstance(_op, FtConvOp):
                        _terms = [(_op.re_fn, _op.im_fn, float(_op.x_axis_range), float(_op.ft_min))]
                        _jj = _oi + 1
                        while _jj < _n_o and isinstance(_ops[_jj], FtConvOp):
                            _nx = _ops[_jj]
                            _terms.append((_nx.re_fn, _nx.im_fn, float(_nx.x_axis_range), float(_nx.ft_min)))
                            _jj += 1
                        if (
                            not any(_t[1] is not None for _t in _terms)
                            and all(_t[2] > 0.0 and math.isfinite(_t[2]) for _t in _terms)
                            and all(getattr(_t[0], "_ft_vm_meta", None) is not None for _t in _terms)
                        ):
                            _max_r = max(_t[2] for _t in _terms)
                            _sum_r = sum(_t[2] for _t in _terms)
                            _n_h = max(1, int(math.ceil(_max_r / _dx_i)))
                            _ch = _n_h + 4
                            _min_n = max(64, 4 * _ch + 1)
                            _n_fft = 1 << (_min_n - 1).bit_length()
                            _sig = (
                                _dx_i,
                                _n_fft,
                                tuple(
                                    (id(_t[0]._ft_vm_meta[1]), _t[0]._ft_vm_meta[2].tobytes(), bool(_t[0]._ft_vm_meta[4]), float(_t[3]))
                                    for _t in _terms
                                ),
                            )
                            _ft_groups.setdefault(_sig, []).append((_ii, _oi, _jj, _sum_r, _ch, _terms))
                        _oi = _jj
                    else:
                        _oi += 1

            for _sig, _entries in _ft_groups.items():
                if len(_entries) < 4:
                    continue
                _dx_i, _n_fft, _term_sig = _sig
                _ch_arr = np.asarray([_ent[4] for _ent in _entries], dtype=np.int64)
                _max_ch = int(np.max(_ch_arr))
                _freqs = _get_cached_rfftfreq(_n_fft, 0.5 * _dx_i)
                _n_fi = int(_freqs.size)
                _m_rows = len(_entries)
                _n_terms = len(_term_sig)
                _h_re_mat: np.ndarray | None = None
                _batch_ok = True
                for _ti in range(_n_terms):
                    _meta0 = _entries[0][5][_ti][0]._ft_vm_meta
                    _vm_t, _prog_t, _bp_t, _, _hfk_t, _cb_t = _meta0
                    if _cb_t:
                        _batch_ok = False
                        break
                    _rs_mat = np.ascontiguousarray(
                        np.vstack([_ent[5][_ti][0]._ft_vm_meta[3] for _ent in _entries]),
                        dtype=np.float64,
                    )
                    _out_t = np.empty((_m_rows, _n_fi), dtype=np.float64)
                    if not _vm_t.eval_batch_multi_rs(_prog_t, _bp_t, _rs_mat, [_freqs] if _hfk_t else [], _n_fi, _out_t, []):
                        _batch_ok = False
                        break
                    if _n_terms == 1:
                        _h_re_mat = _out_t
                    else:
                        _dc = _out_t[:, 0]
                        _nz = np.abs(_dc) > 1e-30
                        if np.any(_nz):
                            _out_t[_nz] /= _dc[_nz, None]
                        _tmin_t = _term_sig[_ti][3]
                        if _tmin_t > 0.0:
                            _out_t[_out_t < _tmin_t] = 0.0
                        if _h_re_mat is None:
                            _h_re_mat = _out_t
                        else:
                            _h_re_mat *= _out_t
                if not _batch_ok or _h_re_mat is None:
                    continue
                if _n_terms == 1:
                    _w_mat, _origs, _wlens = phys_mod.ft_conv_kernels_batch_from_spec(
                        _h_re_mat, _n_fft, _max_ch, _dx_i, float(_term_sig[0][3]), True, _ch_arr
                    )
                else:
                    _w_mat, _origs, _wlens = phys_mod.ft_conv_kernels_batch_from_spec(
                        _h_re_mat, _n_fft, _max_ch, _dx_i, 0.0, False, _ch_arr
                    )
                _out_n = _w_mat.shape[1]
                _all_full = bool(np.all(_wlens == _out_n))
                _base_pk = len(pre_meta_rows)
                if _all_full:
                    pre_weights_chunks.append(np.ascontiguousarray(_w_mat.reshape(-1), dtype=np.float64))
                    _cur_off = pre_offsets[-1]
                    pre_offsets.extend(range(_cur_off + _out_n, _cur_off + (_m_rows + 1) * _out_n, _out_n))
                    pre_meta_rows.extend((float(_origs[_ri]), 1.0, 1.0) for _ri in range(_m_rows))
                else:
                    for _ri in range(_m_rows):
                        _wl = int(_wlens[_ri])
                        _wrow = np.ascontiguousarray(_w_mat[_ri, :_wl], dtype=np.float64)
                        pre_weights_chunks.append(_wrow)
                        pre_offsets.append(pre_offsets[-1] + _wl)
                        pre_meta_rows.append((float(_origs[_ri]), 1.0, 1.0))
                for _ri, (_ii, _oi, _jj, _sum_r, _, _) in enumerate(_entries):
                    pre_ft_map[(_ii, _oi)] = (_jj, _sum_r, _base_pk + _ri)

    pre_ud_map: dict[tuple[int, int], tuple[float, int]] = {}
    _need_ud_scan = False
    if allow_precomputed_ft_ud and n_items >= 4:
        for _probe_ops in (ops_per_item[0], ops_per_item[-1]):
            if any(isinstance(_op_p, UserDefinedConvOp) for _op_p in _probe_ops):
                _need_ud_scan = True
                break
    if _need_ud_scan:
        from crystra.inp._vm_bridge import get_native_vm
        from crystra.physics.fpa_conv import ConvolutionKernel
        from crystra.physics.simulator import _bin_ud_kernel_trapezoids

        _vm_mod_ud = get_native_vm()
        if _vm_mod_ud is not None and hasattr(_vm_mod_ud, "eval_ud_kernels_batch_multi_rs"):
            _ud_groups_n: dict[tuple[Any, ...], list[tuple[int, int, float, float, float, Any]]] = {}
            for _ii, _ops in enumerate(ops_per_item):
                _dx_i = float(dx_per_item[_ii]) if dx_per_item is not None else 0.005
                if _dx_i <= 0.0 or not math.isfinite(_dx_i):
                    continue
                for _oi, _op in enumerate(_ops):
                    if isinstance(_op, UserDefinedConvOp) and getattr(_op.fn, "_ud_vm_meta", None) is not None:
                        _meta_u = _op.fn._ud_vm_meta
                        if _meta_u[5]:
                            continue
                        _lo_u = -abs(float(_op.x_min))
                        _hi_u = max(0.0, float(_op.x_max))
                        if _hi_u > _lo_u:
                            _sig_u = (id(_meta_u[1]), id(_meta_u[2]), bool(_meta_u[4]))
                            _ud_groups_n.setdefault(_sig_u, []).append((_ii, _oi, _dx_i, _lo_u, _hi_u, _meta_u))
            for _sig_u, _entries_u in _ud_groups_n.items():
                if not _entries_u:
                    continue
                _, _, _hx_u = _sig_u
                _meta0_u = _entries_u[0][5]
                _rs_mat_u = np.ascontiguousarray(np.vstack([_eu[5][3] for _eu in _entries_u]), dtype=np.float64)
                _dx_arr_u = np.array([_eu[2] for _eu in _entries_u], dtype=np.float64)
                _lo_arr_u = np.array([_eu[3] for _eu in _entries_u], dtype=np.float64)
                _hi_arr_u = np.array([_eu[4] for _eu in _entries_u], dtype=np.float64)
                _ok_ud, _offs_ud, _w_ud_all, _meta_ud_mat = _vm_mod_ud.eval_ud_kernels_batch_multi_rs(
                    _meta0_u[1],
                    _meta0_u[2],
                    _rs_mat_u,
                    _dx_arr_u,
                    _lo_arr_u,
                    _hi_arr_u,
                    bool(_hx_u),
                )
                if not _ok_ud:
                    continue
                _base_meta_idx = len(pre_meta_rows)
                _w_base_off = pre_offsets[-1]
                _n_ent_u = len(_entries_u)
                pre_weights_chunks.append(_w_ud_all)
                for _ri_u in range(_n_ent_u):
                    _ii, _oi, _, _lo_u, _hi_u, _ = _entries_u[_ri_u]
                    pre_offsets.append(_w_base_off + int(_offs_ud[_ri_u + 1]))
                    pre_meta_rows.append((
                        float(_meta_ud_mat[_ri_u, 0]),
                        float(_meta_ud_mat[_ri_u, 1]),
                        float(_meta_ud_mat[_ri_u, 2]),
                    ))
                    pre_ud_map[(_ii, _oi)] = (max(abs(_lo_u), abs(_hi_u)), _base_meta_idx + _ri_u)
        elif _vm_mod_ud is not None and hasattr(_vm_mod_ud, "eval_batch_multi_rs"):
            _ud_groups: dict[tuple[Any, ...], list[tuple[int, int, float, float, float, Any]]] = {}
            for _ii, _ops in enumerate(ops_per_item):
                _dx_i = float(dx_per_item[_ii]) if dx_per_item is not None else 0.005
                if _dx_i <= 0.0 or not math.isfinite(_dx_i):
                    continue
                for _oi, _op in enumerate(_ops):
                    if isinstance(_op, UserDefinedConvOp) and getattr(_op.fn, "_ud_vm_meta", None) is not None:
                        _meta_u = _op.fn._ud_vm_meta
                        if _meta_u[5]:
                            continue
                        _lo_u = -abs(float(_op.x_min))
                        _hi_u = max(0.0, float(_op.x_max))
                        if _hi_u > _lo_u:
                            _sig_u = (_dx_i, _lo_u, _hi_u, id(_meta_u[1]), _meta_u[2].tobytes(), bool(_meta_u[4]))
                            _ud_groups.setdefault(_sig_u, []).append((_ii, _oi, _dx_i, _lo_u, _hi_u, _meta_u))
            for _sig_u, _entries_u in _ud_groups.items():
                if len(_entries_u) < 4:
                    continue
                _dx_i, _lo_u, _hi_u, _, _, _hx_u = _sig_u
                _k_lo = int(math.floor(_lo_u / _dx_i + 1e-12)) + 1
                _k_hi = int(math.ceil(_hi_u / _dx_i - 1e-12)) - 1
                _interior = (
                    np.arange(_k_lo, _k_hi + 1, dtype=np.float64) * _dx_i
                    if _k_hi >= _k_lo
                    else np.empty(0, dtype=np.float64)
                )
                _x_pts = np.unique(np.concatenate(([_lo_u], _interior, [_hi_u])))
                _m_u = len(_entries_u)
                _n_pts = int(_x_pts.size)
                _meta0_u = _entries_u[0][5]
                _rs_mat_u = np.ascontiguousarray(np.vstack([_eu[5][3] for _eu in _entries_u]), dtype=np.float64)
                _f_mat_u = np.empty((_m_u, _n_pts), dtype=np.float64)
                if not _vm_mod_ud.eval_batch_multi_rs(_meta0_u[1], _meta0_u[2], _rs_mat_u, [_x_pts] if _hx_u else [], _n_pts, _f_mat_u, []):
                    continue
                _j_min = min(0, int(math.floor(_lo_u / _dx_i + 1e-12)))
                _j_max = max(0, int(math.ceil(_hi_u / _dx_i - 1e-12)))
                _n_vals = _j_max - _j_min + 1
                _x0_seg = _x_pts[:-1]
                _x1_seg = _x_pts[1:]
                _seg_len = _x1_seg - _x0_seg
                _valid_u = _seg_len > (1e-14 * _dx_i)
                _any_seg = bool(np.any(_valid_u))
                if _any_seg:
                    _x0_v = _x0_seg[_valid_u]
                    _x1_v = _x1_seg[_valid_u]
                    _sl_v = _seg_len[_valid_u]
                _span_u = max(abs(_lo_u), abs(_hi_u))
                for _ri_u, (_ii, _oi, _, _, _, _) in enumerate(_entries_u):
                    if not _any_seg:
                        _kern_u = ConvolutionKernel(samples=np.array([1.0 / _dx_i]), dx=_dx_i, origin_idx=0, area=1.0, kind="user_defined_convolution")
                    else:
                        _f_row = _f_mat_u[_ri_u]
                        _vals_u = _bin_ud_kernel_trapezoids(_x0_v, _x1_v, _sl_v, _f_row[:-1][_valid_u], _f_row[1:][_valid_u], _dx_i, _j_min, _n_vals)
                        _v_sum = float(np.sum(_vals_u))
                        if abs(_v_sum) <= 1e-30:
                            _kern_u = ConvolutionKernel(samples=np.array([1.0 / _dx_i]), dx=_dx_i, origin_idx=0, area=1.0, kind="user_defined_convolution")
                        else:
                            _kern_u = ConvolutionKernel(samples=(_vals_u / _v_sum) / _dx_i, dx=_dx_i, origin_idx=-_j_min, area=1.0, kind="user_defined_convolution")
                    _pk_idx_u = len(pre_meta_rows)
                    _w_ud = np.ascontiguousarray(_kern_u.weights, dtype=np.float64)
                    pre_weights_chunks.append(_w_ud)
                    pre_offsets.append(pre_offsets[-1] + int(_w_ud.size))
                    pre_meta_rows.append((float(_kern_u.origin_idx), float(_kern_u.area), float(_kern_u.raw_weight_sum)))
                    pre_ud_map[(_ii, _oi)] = (_span_u, _pk_idx_u)

    _simple_op_cache: dict[int, tuple[int, tuple[float, float, float, float, float, float, float, float], tuple[int, int, int, int]]] = {}
    _simple_seq_cache: dict[int, tuple[list[int], list[tuple[float, float, float, float, float, float, float, float]], list[tuple[int, int, int, int]]]] = {}
    _use_seq_cache = (not pre_ft_map) and (not pre_ud_map)
    _ft_ois = {k[1] for k in pre_ft_map} if pre_ft_map else ()
    _ud_ois = {k[1] for k in pre_ud_map} if pre_ud_map else ()
    _z4 = (0, 0, 0, 0)
    _z8 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    _k_app = kinds_list.append
    _f_app = f64_rows.append
    _i_app = i32_rows.append
    _op_get = _simple_op_cache.get

    for item_idx, ops in enumerate(ops_per_item):
        if _use_seq_cache:
            _seq_hit = _simple_seq_cache.get(id(ops))
            if _seq_hit is not None:
                _kc, _fc, _ic = _seq_hit
                kinds_list.extend(_kc)
                f64_rows.extend(_fc)
                i32_rows.extend(_ic)
                op_offsets[item_idx + 1] = len(kinds_list)
                continue
        dx_item = float(dx_per_item[item_idx]) if dx_per_item is not None else 0.005
        n_ops = len(ops)
        _start_k_idx = len(kinds_list)
        _seq_all_simple = _use_seq_cache
        oi = 0
        while oi < n_ops:
            if oi in _ft_ois:
                _pft = pre_ft_map.get((item_idx, oi))
                if _pft is not None:
                    _j_end, _sum_r, _pk_idx = _pft
                    _k_app(10)
                    _f_app((float(_sum_r), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    _i_app((_pk_idx, 0, 0, 0))
                    oi = _j_end
                    _seq_all_simple = False
                    continue
            if oi in _ud_ois:
                _pud = pre_ud_map.get((item_idx, oi))
                if _pud is not None:
                    _span_u, _pk_idx_u = _pud
                    _k_app(10)
                    _f_app((float(_span_u), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    _i_app((_pk_idx_u, 0, 0, 0))
                    oi += 1
                    _seq_all_simple = False
                    continue
            op = ops[oi]
            _op_id = id(op)
            _op_cached = _op_get(_op_id)
            if _op_cached is not None:
                _k_app(_op_cached[0])
                _f_app(_op_cached[1])
                _i_app(_op_cached[2])
                oi += 1
                continue

            _t_op = type(op)
            if _t_op is StackOp:
                sk = str(op.kind)
                if sk == "push":
                    _packed = (11, _z8, _z4)
                elif sk == "bring_2nd_to_top":
                    _packed = (12, _z8, _z4)
                elif sk == "add_pop_1st_2nd":
                    _packed = (13, _z8, _z4)
                elif sk == "scale_top":
                    _packed = (14, (float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _z4)
                elif sk == "set_top_area":
                    _packed = (15, (float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _z4)
                else:
                    return None
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(_packed[0])
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if _t_op is ExpConvConstOp:
                has_lim = 1 if op.limit is not None else 0
                lim_v = float(op.limit) if has_lim else 0.0
                _packed = (5, (float(op.const), lim_v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (has_lim, 0, 0, 0))
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(5)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if _t_op is HatConvOp:
                _packed = (2, (float(op.width), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (int(op.num_hats), 0, 0, 0))
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(2)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if _t_op is AxialConvOp:
                eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
                eff_rp = float(op.rp) if op.rp is not None else (float(rp_mm) if rp_mm is not None else eff_rs)
                has_p = 1 if op.primary_soller_angle is not None else 0
                has_s = 1 if op.secondary_soller_angle is not None else 0
                psol = float(op.primary_soller_angle) if has_p else -1.0
                ssol = float(op.secondary_soller_angle) if has_s else -1.0
                _packed = (
                    0,
                    (float(op.filament_length), float(op.sample_length), float(op.receiving_slit_length), psol, ssol, eff_rs, eff_rp, 0.0),
                    (int(op.axial_n_beta), has_p, has_s, 0),
                )
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(0)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if _t_op is CirclesConvOp:
                _packed = (1, (float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _z4)
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(1)
                f64_rows.append(_packed[1])
                i32_rows.append(_z4)
                oi += 1
                continue

            if _t_op is OneOnXConvOp:
                _packed = (4, (float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _z4)
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(4)
                f64_rows.append(_packed[1])
                i32_rows.append(_z4)
                oi += 1
                continue

            if _t_op is GaussConvOp:
                _packed = (8, (float(op.fwhm), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1 if op.force_positive_fwhm else 0, 0, 0, 0))
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(8)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if _t_op is LorConvOp:
                has_ym = 1 if op.ymin_on_ymax is not None else 0
                ym = float(op.ymin_on_ymax) if has_ym else -1.0
                _packed = (9, (float(op.fwhm), ym, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (has_ym, 1 if op.force_positive_fwhm else 0, 0, 0))
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(9)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if isinstance(op, ModifyPeakOp):
                return None

            if isinstance(op, AxialConvOp):
                eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
                eff_rp = float(op.rp) if op.rp is not None else (float(rp_mm) if rp_mm is not None else eff_rs)
                has_p = 1 if op.primary_soller_angle is not None else 0
                has_s = 1 if op.secondary_soller_angle is not None else 0
                psol = float(op.primary_soller_angle) if has_p else -1.0
                ssol = float(op.secondary_soller_angle) if has_s else -1.0
                kinds_list.append(0)
                f64_rows.append((
                    float(op.filament_length),
                    float(op.sample_length),
                    float(op.receiving_slit_length),
                    psol,
                    ssol,
                    eff_rs,
                    eff_rp,
                    0.0,
                ))
                i32_rows.append((int(op.axial_n_beta), has_p, has_s, 0))
                oi += 1
                continue

            if isinstance(op, CirclesConvOp):
                kinds_list.append(1)
                f64_rows.append((float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((0, 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, HatConvOp):
                kinds_list.append(2)
                f64_rows.append((float(op.width), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((int(op.num_hats), 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, StackedHatsConvOp):
                _seq_all_simple = False
                ivs, max_span = _extract_stacked_hat_intervals(op)
                sh_off = len(shat_rows)
                shat_rows.extend(ivs)
                kinds_list.append(3)
                f64_rows.append((float(max_span), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((sh_off, len(ivs), 0, 0))
                oi += 1
                continue

            if isinstance(op, OneOnXConvOp):
                kinds_list.append(4)
                f64_rows.append((float(op.value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((0, 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, ExpConvConstOp):
                has_lim = 1 if op.limit is not None else 0
                lim_v = float(op.limit) if has_lim else 0.0
                kinds_list.append(5)
                f64_rows.append((float(op.const), lim_v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((has_lim, 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, CapillaryConvOp):
                eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
                bcode = 0 if op.beam_mode == "parallel" else (1 if op.beam_mode == "divergent" else 2)
                _packed = (6, (float(op.diameter_mm), float(op.u_cm_inv), eff_rs, 0.0, 0.0, 0.0, 0.0, 0.0), (bcode, 1 if op.apply_attenuation else 0, 1 if op.discrete_step_scaling else 0, 0))
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(6)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if isinstance(op, LpsdConvOp):
                eff_rs = float(op.rs) if op.rs is not None else float(rs_mm)
                _packed = (
                    7,
                    (float(op.th2_range_deg), float(op.eq_div_deg), float(op.eq_sample_len_mm), eff_rs, 0.0, 0.0, 0.0, 0.0),
                    (1 if op.beam_spill_correct_intensity else 0, 0, 0, 0),
                )
                _simple_op_cache[_op_id] = _packed
                kinds_list.append(7)
                f64_rows.append(_packed[1])
                i32_rows.append(_packed[2])
                oi += 1
                continue

            if isinstance(op, GaussConvOp):
                kinds_list.append(8)
                f64_rows.append((float(op.fwhm), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((1 if op.force_positive_fwhm else 0, 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, LorConvOp):
                has_ym = 1 if op.ymin_on_ymax is not None else 0
                ym = float(op.ymin_on_ymax) if has_ym else -1.0
                kinds_list.append(9)
                f64_rows.append((float(op.fwhm), ym, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((has_ym, 1 if op.force_positive_fwhm else 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, FtConvOp):
                _seq_all_simple = False
                if not allow_precomputed_ft_ud or phys_mod is None:
                    return None
                terms = [(op.re_fn, op.im_fn, float(op.x_axis_range), float(op.ft_min))]
                j = oi + 1
                while j < n_ops and isinstance(ops[j], FtConvOp):
                    nxt = ops[j]
                    terms.append((nxt.re_fn, nxt.im_fn, float(nxt.x_axis_range), float(nxt.ft_min)))
                    j += 1
                if any(t[2] <= 0.0 or not math.isfinite(t[2]) for t in terms):
                    return None
                max_rng = max(t[2] for t in terms)
                sum_rng = sum(float(t[2]) for t in terms)
                dx_ft = 0.5 * dx_item
                n_half = max(1, int(math.ceil(max_rng / dx_item)))
                crop_half = n_half + 4
                n_half_ft = 2 * crop_half
                min_n = max(64, 2 * n_half_ft + 1)
                n_fft = 1 << (min_n - 1).bit_length()
                freqs = _get_cached_rfftfreq(n_fft, dx_ft)
                has_imag = any(t[1] is not None for t in terms)
                if not has_imag and all(
                    getattr(t[0], "_ft_vm_meta", None) is not None and not t[0]._ft_vm_meta[5]
                    for t in terms
                ):
                    _vm_key = (
                        tuple(
                            (
                                id(t_re._ft_vm_meta[1]),
                                t_re._ft_vm_meta[2].tobytes(),
                                t_re._ft_vm_meta[3].tobytes(),
                                bool(t_re._ft_vm_meta[4]),
                                float(_t_rng),
                                float(t_min),
                            )
                            for t_re, _t_im, _t_rng, t_min in terms
                        ),
                        float(dx_item),
                        int(n_fft),
                        int(crop_half),
                    )
                    _progs_now = tuple(t[0]._ft_vm_meta[1] for t in terms)
                    _cached_ftk = None
                    with _FT_VM_KERNEL_LOCK:
                        _hit_ftk = _FT_VM_KERNEL_CACHE.get(_vm_key)
                        if _hit_ftk is not None and _hit_ftk[0] == _progs_now:
                            _FT_VM_KERNEL_CACHE.move_to_end(_vm_key)
                            _cached_ftk = (_hit_ftk[1], _hit_ftk[2])
                    if _cached_ftk is not None:
                        weights_k, origin_k = _cached_ftk
                        pk_idx = len(pre_meta_rows)
                        pre_weights_chunks.append(weights_k)
                        pre_offsets.append(pre_offsets[-1] + int(weights_k.size))
                        pre_meta_rows.append((float(origin_k), 1.0, 1.0))
                        kinds_list.append(10)
                        f64_rows.append((float(sum_rng), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                        i32_rows.append((pk_idx, 0, 0, 0))
                        oi = j
                        continue
                    h_re = np.ones(freqs.shape, dtype=np.float64)
                    n_f_i = int(freqs.size)
                    tmp_ft = np.empty(n_f_i, dtype=np.float64)
                    for t_re, _t_im, _t_rng, t_min in terms:
                        _vm, _prog, _bp, _rs, _hfk, _cb = t_re._ft_vm_meta
                        if not _vm.eval_batch(_prog, _bp, _rs, [freqs] if _hfk else [], n_f_i, tmp_ft, _cb):
                            tmp_ft = np.asarray(t_re(freqs), dtype=np.float64)
                        dc_r = float(tmp_ft[0])
                        if abs(dc_r) > 1e-30:
                            tmp_ft /= dc_r
                        if t_min > 0.0:
                            tmp_ft[tmp_ft < t_min] = 0.0
                        h_re *= tmp_ft
                    h_re = np.ascontiguousarray(h_re, dtype=np.float64)
                    h_im = None
                    weights_k, origin_k = phys_mod.ft_conv_kernel_from_spec(h_re, h_im, n_fft, crop_half, dx_item)
                    weights_k_c = np.ascontiguousarray(weights_k, dtype=np.float64)
                    origin_k_f = float(origin_k)
                    with _FT_VM_KERNEL_LOCK:
                        if len(_FT_VM_KERNEL_CACHE) >= 65536:
                            _FT_VM_KERNEL_CACHE.popitem(last=False)
                        _FT_VM_KERNEL_CACHE[_vm_key] = (_progs_now, weights_k_c, origin_k_f)
                    pk_idx = len(pre_meta_rows)
                    pre_weights_chunks.append(weights_k_c)
                    pre_offsets.append(pre_offsets[-1] + int(weights_k_c.size))
                    pre_meta_rows.append((origin_k_f, 1.0, 1.0))
                    kinds_list.append(10)
                    f64_rows.append((float(sum_rng), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    i32_rows.append((pk_idx, 0, 0, 0))
                    oi = j
                    continue
                else:
                    total_spec = np.ones(freqs.shape, dtype=np.complex128)
                    for t_re, t_im, _t_rng, t_min in terms:
                        total_spec *= _eval_ft_spectrum(freqs, t_re, t_im, t_min)
                    h_re = np.ascontiguousarray(total_spec.real, dtype=np.float64)
                    h_im = np.ascontiguousarray(total_spec.imag, dtype=np.float64) if has_imag else None
                cache_key = (dx_item, n_fft, crop_half, h_re.tobytes(), h_im.tobytes() if h_im is not None else b"")
                pk_idx = ft_cache.get(cache_key)
                if pk_idx is None:
                    weights_k, origin_k = phys_mod.ft_conv_kernel_from_spec(h_re, h_im, n_fft, crop_half, dx_item)
                    pk_idx = len(pre_meta_rows)
                    pre_weights_chunks.append(np.ascontiguousarray(weights_k, dtype=np.float64))
                    pre_offsets.append(pre_offsets[-1] + int(weights_k.size))
                    pre_meta_rows.append((float(origin_k), 1.0, 1.0))
                    ft_cache[cache_key] = pk_idx
                kinds_list.append(10)
                f64_rows.append((float(sum_rng), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((pk_idx, 0, 0, 0))
                oi = j
                continue

            if isinstance(op, StackOp):
                sk = str(op.kind)
                if sk == "push":
                    kinds_list.append(11)
                    f64_rows.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif sk == "bring_2nd_to_top":
                    kinds_list.append(12)
                    f64_rows.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif sk == "add_pop_1st_2nd":
                    kinds_list.append(13)
                    f64_rows.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif sk == "scale_top":
                    kinds_list.append(14)
                    f64_rows.append((float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif sk == "set_top_area":
                    kinds_list.append(15)
                    f64_rows.append((float(op.value if op.value is not None else 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                else:
                    return None
                i32_rows.append((0, 0, 0, 0))
                oi += 1
                continue

            if isinstance(op, UserDefinedConvOp):
                _seq_all_simple = False
                if not allow_precomputed_ft_ud:
                    return None
                from crystra.physics.simulator import _user_defined_kernel_fast

                lo_u = -abs(float(op.x_min))
                hi_u = max(0.0, float(op.x_max))
                kern_ud = _user_defined_kernel_fast(dx_item, op.fn, lo_u, hi_u)
                pk_idx = len(pre_meta_rows)
                w_ud = np.ascontiguousarray(kern_ud.weights, dtype=np.float64)
                pre_weights_chunks.append(w_ud)
                pre_offsets.append(pre_offsets[-1] + int(w_ud.size))
                pre_meta_rows.append((float(kern_ud.origin_idx), float(kern_ud.area), float(kern_ud.raw_weight_sum)))
                kinds_list.append(10)
                f64_rows.append((float(max(abs(lo_u), abs(hi_u))), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                i32_rows.append((pk_idx, 0, 0, 0))
                oi += 1
                continue

            return None

        if _seq_all_simple:
            _simple_seq_cache[id(ops)] = (
                kinds_list[_start_k_idx:],
                f64_rows[_start_k_idx:],
                i32_rows[_start_k_idx:],
            )
        op_offsets[item_idx + 1] = len(kinds_list)

    op_kinds = np.asarray(kinds_list, dtype=np.int32)
    op_f64 = np.asarray(f64_rows, dtype=np.float64).reshape(-1, 8) if f64_rows else np.empty((0, 8), dtype=np.float64)
    op_i32 = np.asarray(i32_rows, dtype=np.int32).reshape(-1, 4) if i32_rows else np.empty((0, 4), dtype=np.int32)
    shat_intervals = (
        np.asarray(shat_rows, dtype=np.float64).reshape(-1, 3)
        if shat_rows
        else np.empty((0, 3), dtype=np.float64)
    )
    if pre_meta_rows:
        pre_kern_offs = np.asarray(pre_offsets, dtype=np.int64)
        pre_kern_weights = np.ascontiguousarray(np.concatenate(pre_weights_chunks), dtype=np.float64)
        pre_kern_meta = np.asarray(pre_meta_rows, dtype=np.float64).reshape(-1, 3)
    else:
        pre_kern_offs = None
        pre_kern_weights = None
        pre_kern_meta = None

    return (
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    )


def populate_peak_buffer_anchors_native(
    *,
    phys: Any,
    pb: Any,
    th2_list: Sequence[float],
    em: Any,
    k_line: int,
    phase_ctx: Any,
    fpa_spec: Any,
    base_pt: Any,
    eff_pk_step: float,
    lam_ref: float,
    base_state: dict[str, Any],
    extra_state: dict[str, Any] | None = None,
    pt_anchor_cache: dict[tuple[Any, ...], Any] | None = None,
) -> bool:
    """Batch-populate missing quantized grid anchors in ``pb`` using C++ OpenMP."""
    from crystra.physics.fpa_conv import _PeakBufferEntry
    from crystra.physics.peak_types import PeakTypeSpec

    if pb.is_noop or pb.peak_buffer_step <= 0.0:
        return False
    if isinstance(th2_list, np.ndarray):
        if th2_list.size == 0:
            return False
    elif not th2_list:
        return False

    step = float(pb.peak_buffer_step)
    missing_map: dict[int, float] = {}
    sorted_items: list[tuple[int, float]] | bool = False
    k_indices: list[int]
    th2_anchors: np.ndarray
    if isinstance(th2_list, np.ndarray):
        _k_fl = np.floor(th2_list / step).astype(np.int64)
        _m_lo = np.abs(th2_list - _k_fl * step) <= 1e-12
        _m_hi = (~_m_lo) & (np.abs((_k_fl + 1) * step - th2_list) <= 1e-12)
        _need_ks = np.unique(np.concatenate((_k_fl[~_m_hi], (_k_fl + 1)[~_m_lo])))
        _fast_kr = getattr(pb, "_fast_k_to_row", None)
        _ge = _fast_kr if _fast_kr is not None else pb._grid_entries
        if not _ge:
            if _need_ks.size == 0:
                return True
            k_indices = _need_ks.tolist()
            th2_anchors = _need_ks.astype(np.float64) * step
            n_a = int(_need_ks.size)
            sorted_items = True
        else:
            for _k_i in _need_ks.tolist():
                if _k_i not in _ge:
                    missing_map[_k_i] = _k_i * step
            if not missing_map:
                return True
            sorted_items = sorted(missing_map.items())
            k_indices = [it[0] for it in sorted_items]
            th2_anchors = np.array([it[1] for it in sorted_items], dtype=np.float64)
            n_a = len(sorted_items)
    else:
        for th2_raw in th2_list:
            th2 = float(th2_raw)
            k_floor = math.floor(th2 / step)
            q_lo = k_floor * step
            if abs(th2 - q_lo) <= 1e-12:
                if k_floor not in pb._grid_entries:
                    missing_map[k_floor] = q_lo
                continue
            k_ceil = k_floor + 1
            q_hi = k_ceil * step
            if abs(q_hi - th2) <= 1e-12:
                if k_ceil not in pb._grid_entries:
                    missing_map[k_ceil] = q_hi
                continue
            if k_floor not in pb._grid_entries:
                missing_map[k_floor] = q_lo
            if k_ceil not in pb._grid_entries:
                missing_map[k_ceil] = q_hi

        if not missing_map:
            return True

        sorted_items = sorted(missing_map.items())
        k_indices = [it[0] for it in sorted_items]
        th2_anchors = np.array([it[1] for it in sorted_items], dtype=np.float64)
        n_a = len(sorted_items)

    doc = phase_ctx.doc
    phase_node = phase_ctx.phase_node
    xdd_node = phase_ctx.xdd_node
    bound_pt = phase_ctx._bound_peak_type
    bound_conv = phase_ctx._bound_conv

    extra_arr_vars: dict[str, np.ndarray] | None = None
    pt_extra_arr_vars: dict[str, np.ndarray] | None = None
    if extra_state is not None:
        _pt_needs_extra = True
        if bound_pt is not None and hasattr(bound_pt, "uses_extra_keys"):
            _pt_needs_extra = bool(bound_pt.uses_extra_keys(extra_state.keys()))
        _conv_needs_extra = bound_conv is not None
        if _pt_needs_extra or _conv_needs_extra:
            extra_arr_vars = {
                str(k): np.full(n_a, float(v), dtype=np.float64)
                for k, v in extra_state.items()
            }
            if _pt_needs_extra:
                pt_extra_arr_vars = extra_arr_vars

    pt_batch_res = None
    ops_batch_res = None
    if bound_pt is not None and hasattr(bound_pt, "eval_batch"):
        _pre_pdef_arg: tuple[np.ndarray, Any] | None = None
        if pt_anchor_cache is not None and k_indices:
            if pt_extra_arr_vars is None:
                _g_hit = pt_anchor_cache.get(("grid", id(bound_pt), step))
                if _g_hit is not None:
                    _k_lo_g, _k_hi_g, _pt_all_g = _g_hit
                    if min(k_indices) >= _k_lo_g and max(k_indices) <= _k_hi_g:
                        _idx_g = np.asarray(k_indices, dtype=np.int64) - _k_lo_g
                        _gp, _gl, _gg, _gk, _gfl = _pt_all_g
                        pt_batch_res = (_gp[_idx_g], _gl[_idx_g], _gg[_idx_g], _gk, _gfl)
            else:
                _pg_hit = pt_anchor_cache.get(("pdef_grid", id(bound_pt), step))
                if _pg_hit is not None:
                    _k_lo_pg, _k_hi_pg, _pdef_map_pg = _pg_hit
                    if min(k_indices) >= _k_lo_pg and max(k_indices) <= _k_hi_pg:
                        _idx_pg = np.asarray(k_indices, dtype=np.int64) - _k_lo_pg
                        _pre_pdef_arg = (_idx_pg, _pdef_map_pg)
        th_r_anchors = np.radians(0.5 * th2_anchors)
        if pt_batch_res is None:
            _pt_ckey = (id(bound_pt), th2_anchors.tobytes()) if (pt_anchor_cache is not None and pt_extra_arr_vars is None) else None
            if _pt_ckey is not None:
                pt_batch_res = pt_anchor_cache.get(_pt_ckey)
            if pt_batch_res is None:
                pt_batch_res = bound_pt.eval_batch(
                    th_r_anchors,
                    peak_calc_step=eff_pk_step,
                    extra_array_vars=pt_extra_arr_vars,
                    pre_pdef_grid=_pre_pdef_arg,
                )
                if _pt_ckey is not None and pt_batch_res is not None:
                    pt_anchor_cache[_pt_ckey] = pt_batch_res
        if pt_batch_res is not None:
            if (fpa_spec is None or not fpa_spec.ops) and bound_conv is None:
                ops_batch_res = [() for _ in range(n_a)]
            elif bound_conv is not None and hasattr(bound_conv, "ops_batch"):
                ops_batch_res = bound_conv.ops_batch(
                    th_r_anchors,
                    peak_calc_step=eff_pk_step,
                    extra_array_vars=extra_arr_vars,
                )
                if ops_batch_res is None:
                    if extra_state is None:
                        pt_batch_res = None
                    else:
                        ops_batch_res = []
                        for th_r_a, th2_a in zip(th_r_anchors, th2_anchors):
                            st_c = dict(base_state)
                            st_c.update(extra_state)
                            st_c["Lam"] = lam_ref
                            st_c["Th"] = float(th_r_a)
                            st_c["Xo"] = float(th2_a)
                            st_c["2Th"] = float(th2_a)
                            st_c["Rs"] = phase_ctx.rs_mm
                            st_c["Rp"] = phase_ctx.rp_mm
                            st_c["Peak_Calculation_Step"] = eff_pk_step
                            ops_batch_res.append(bound_conv.ops_at(float(th_r_a), peak_calc_step=eff_pk_step, state=st_c))
            else:
                pt_batch_res = None

    if pt_batch_res is not None and ops_batch_res is not None:
        pt_params, pt_lor, pt_gauss, pt_kind_str, pt_flags = pt_batch_res
        peak_kind_i = PEAK_KIND_MAP.get(pt_kind_str)
        if peak_kind_i is None:
            return False
        pt_fpf, pt_mav, pt_nlgc, pt_na = pt_flags
        ops_list = ops_batch_res
    else:
        pt_list: list[PeakTypeSpec] = []
        ops_list = []
        for th2_deg in th2_anchors:
            th_r = math.radians(0.5 * float(th2_deg))
            if doc is not None:
                if bound_pt is not None and bound_conv is not None and extra_state is None:
                    pt_a = bound_pt.eval_at(th_r, peak_calc_step=eff_pk_step)
                    ops_a = bound_conv.ops_at(th_r, peak_calc_step=eff_pk_step)
                elif bound_pt is not None and bound_conv is not None and extra_state is not None:
                    st = dict(base_state)
                    st.update(extra_state)
                    st["Lam"] = lam_ref
                    st["Th"] = th_r
                    st["Xo"] = float(th2_deg)
                    st["2Th"] = float(th2_deg)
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
                    st["Xo"] = float(th2_deg)
                    st["2Th"] = float(th2_deg)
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
                    ops_a = fpa_spec.ops_at(th_r, eff_pk_step) if (fpa_spec is not None and fpa_spec._ast_extractor is not None) else ()
            else:
                pt_a = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
                ops_a = fpa_spec.ops_at(th_r, eff_pk_step) if fpa_spec is not None else ()
            pt_list.append(pt_a)
            ops_list.append(ops_a)

        # All anchors share same peak_kind and boolean flags
        pt0 = pt_list[0]
        peak_kind_i = PEAK_KIND_MAP.get(pt0.kind)
        if peak_kind_i is None:
            return False
        for pt_a in pt_list[1:]:
            if (
                pt_a.kind != pt0.kind
                or pt_a.force_positive_fwhm != pt0.force_positive_fwhm
                or pt_a.more_accurate_voigt != pt0.more_accurate_voigt
                or pt_a.numerical_lor_gauss_conv != pt0.numerical_lor_gauss_conv
                or pt_a.numerical_area != pt0.numerical_area
            ):
                return False
        pt_fpf = bool(pt0.force_positive_fwhm)
        pt_mav = bool(pt0.more_accurate_voigt)
        pt_nlgc = bool(pt0.numerical_lor_gauss_conv)
        pt_na = bool(pt0.numerical_area)
        pt_params = np.array([pack_peak_type_params(p) for p in pt_list], dtype=np.float64).reshape(n_a, 4)
        pt_lor = np.array([float(p.lor_fwhm) for p in pt_list], dtype=np.float64)
        pt_gauss = np.array([float(p.gauss_fwhm) for p in pt_list], dtype=np.float64)

    if (fpa_spec is None or not fpa_spec.ops) and (bound_conv is None or getattr(bound_conv, "static_ops", None) == ()):
        op_offsets = np.zeros(n_a + 1, dtype=np.int32)
        op_kinds = np.empty(0, dtype=np.int32)
        op_f64 = np.empty((0, 8), dtype=np.float64)
        op_i32 = np.empty((0, 4), dtype=np.int32)
        shat_intervals = np.empty((0, 3), dtype=np.float64)
    else:
        packed_ops = pack_conv_ops_batch(
            ops_list,
            rs_mm=phase_ctx.rs_mm,
            rp_mm=phase_ctx.rp_mm,
            allow_precomputed_ft_ud=False,
        )
        if packed_ops is None:
            return False
        op_offsets, op_kinds, op_f64, op_i32, shat_intervals, _, _, _ = packed_ops

    c_members = getattr(pb, "_cluster_members", (k_line,))
    cluster_idx = np.asarray(c_members, dtype=np.int32)
    ymin_val = float(em.ymin_on_ymax) if em.ymin_on_ymax is not None else -1.0

    def _cf64(a: np.ndarray) -> np.ndarray:
        return a if (a.dtype == np.float64 and a.flags.c_contiguous) else np.ascontiguousarray(a, dtype=np.float64)

    def _ci32(a: np.ndarray) -> np.ndarray:
        return a if (a.dtype == np.int32 and a.flags.c_contiguous) else np.ascontiguousarray(a, dtype=np.int32)

    _rel_u_c = _cf64(pb._rel_u)
    _pt_p_c = _cf64(pt_params)
    _pt_l_c = _cf64(pt_lor)
    _pt_g_c = _cf64(pt_gauss)
    _em_lo_c = _cf64(em._lo_arr)
    _em_la_c = _cf64(em._la_arr)
    _em_lh_c = _cf64(em._lh_arr)
    _em_lg_c = _cf64(em._lg_arr)
    _op_offs_c = _ci32(op_offsets)
    _op_kinds_c = _ci32(op_kinds)
    _op_f64_c = _cf64(op_f64)
    _op_i32_c = _ci32(op_i32)
    _shat_c = _cf64(shat_intervals)
    _th2_anc_c = _cf64(th2_anchors)
    _em_lo_anc_c = (
        np.ascontiguousarray(em._resolve_lo_for_th_batch(0.5 * np.radians(_th2_anc_c)), dtype=np.float64)
        if getattr(em, "lo_th_evals", None) is not None
        else None
    )

    _pb_arr_sig = (
        _th2_anc_c, _rel_u_c, _pt_p_c, _pt_l_c, _pt_g_c,
        _em_lo_c, _em_la_c, _em_lh_c, _em_lg_c, cluster_idx,
        _op_offs_c, _op_kinds_c, _op_f64_c, _op_i32_c, _shat_c,
    ) + ((_em_lo_anc_c,) if _em_lo_anc_c is not None else ())
    _h_pb = hashlib.blake2b(digest_size=16)
    for _a_pb in _pb_arr_sig:
        _h_pb.update(memoryview(_a_pb.reshape(-1)))
    _pb_ckey = (
        float(eff_pk_step), float(phase_ctx.rs_mm), float(phase_ctx.rp_mm),
        float(lam_ref), ymin_val, int(peak_kind_i),
        bool(pt_fpf), bool(pt_mav), bool(pt_nlgc), bool(pt_na),
        int(k_line), bool(em.no_th_dependence), _em_lo_anc_c is not None, _h_pb.digest(),
    )
    prof_mat: np.ndarray | None = None
    with _PB_ANCHOR_PROF_LOCK:
        _pb_hit = _PB_ANCHOR_PROF_CACHE.get(_pb_ckey)
        if _pb_hit is not None:
            _prev_sig, _prev_pm, _ = _pb_hit
            if len(_prev_sig) == len(_pb_arr_sig) and all(np.array_equal(a, b) for a, b in zip(_pb_arr_sig, _prev_sig)):
                _PB_ANCHOR_PROF_CACHE.move_to_end(_pb_ckey)
                prof_mat = _prev_pm
    if prof_mat is None:
        prof_mat = np.ascontiguousarray(
            phys.build_peak_buffer_entries(
                _th2_anc_c,
                _rel_u_c,
                float(eff_pk_step),
                float(phase_ctx.rs_mm),
                float(phase_ctx.rp_mm),
                float(lam_ref),
                ymin_val,
                int(peak_kind_i),
                pt_fpf,
                pt_mav,
                pt_nlgc,
                pt_na,
                _pt_p_c,
                _pt_l_c,
                _pt_g_c,
                _em_lo_c,
                _em_la_c,
                _em_lh_c,
                _em_lg_c,
                cluster_idx,
                int(k_line),
                bool(em.no_th_dependence),
                _op_offs_c,
                _op_kinds_c,
                _op_f64_c,
                _op_i32_c,
                _shat_c,
                _em_lo_anc_c,
            ),
            dtype=np.float64,
        )
        prof_mat.setflags(write=False)
        _entry_bytes = int(prof_mat.nbytes) + sum(
            int(a.nbytes) for a in _pb_arr_sig if isinstance(a, np.ndarray)
        )
        if _entry_bytes <= _PB_ANCHOR_PROF_MAX_BYTES:
            global _PB_ANCHOR_PROF_BYTES
            with _PB_ANCHOR_PROF_LOCK:
                _old_ent = _PB_ANCHOR_PROF_CACHE.pop(_pb_ckey, None)
                if _old_ent is not None:
                    _PB_ANCHOR_PROF_BYTES -= _old_ent[2]
                _PB_ANCHOR_PROF_CACHE[_pb_ckey] = (_pb_arr_sig, prof_mat, _entry_bytes)
                _PB_ANCHOR_PROF_BYTES += _entry_bytes
                while _PB_ANCHOR_PROF_CACHE and (
                    len(_PB_ANCHOR_PROF_CACHE) > 512 or _PB_ANCHOR_PROF_BYTES > _PB_ANCHOR_PROF_MAX_BYTES
                ):
                    _, _ev_ent = _PB_ANCHOR_PROF_CACHE.popitem(last=False)
                    _PB_ANCHOR_PROF_BYTES -= _ev_ent[2]

    _fast_kr_cur = getattr(pb, "_fast_k_to_row", None)
    was_empty = (len(pb._entries) == 0 and _fast_kr_cur is None)
    has_bo = pb.peak_buffer_based_on is not None
    has_se = pb._span_estimator is not None
    if not has_bo and not has_se and getattr(pb, "_allow_fast_grid_only", False) and (was_empty or _fast_kr_cur is not None):
        pm_c = np.ascontiguousarray(prof_mat, dtype=np.float64)
        if was_empty:
            pb._prof_mat = pm_c
            pb._fast_k_to_row = {int(k_idx): row_i for row_i, k_idx in enumerate(k_indices)}
        else:
            assert _fast_kr_cur is not None
            old_rows = int(pb._prof_mat.shape[0])
            pb._prof_mat = np.ascontiguousarray(np.vstack((pb._prof_mat, pm_c)), dtype=np.float64)
            for row_i, k_idx in enumerate(k_indices):
                _fast_kr_cur[int(k_idx)] = old_rows + row_i
        pb.num_evaluations += len(k_indices)
        return True
    if was_empty and sorted_items:
        new_angles: list[float] = []
        new_entries: list[_PeakBufferEntry] = []
        for row_i, (k_idx, th2_deg) in enumerate(zip(k_indices, th2_anchors)):
            th2_f = float(th2_deg)
            b_val = float(pb.peak_buffer_based_on(th2_f)) if has_bo else None
            span_val = float(pb._span_estimator(th2_f)) if has_se else None
            entry = _PeakBufferEntry(
                two_theta_deg=th2_f,
                rel_u=pb._rel_u,
                profile=prof_mat[row_i],
                based_on_val=b_val,
                aberration_span=span_val,
            )
            new_angles.append(th2_f)
            new_entries.append(entry)
            pb._grid_entries[k_idx] = entry
        pb._entry_angles.extend(new_angles)
        pb._entries.extend(new_entries)
        pb.num_evaluations += len(new_entries)
        pb._prof_mat = np.ascontiguousarray(prof_mat, dtype=np.float64)
        pb._entry_to_row = {id(e): i_r for i_r, e in enumerate(new_entries)}
        return True

    _bo_fn = pb.peak_buffer_based_on
    _se_fn = pb._span_estimator
    if len(k_indices) > 8:
        for row_i, (k_idx, th2_deg) in enumerate(zip(k_indices, th2_anchors)):
            th2_f = float(th2_deg)
            b_val = float(_bo_fn(th2_f)) if _bo_fn is not None else None
            span_val = float(_se_fn(th2_f)) if _se_fn is not None else None
            entry = _PeakBufferEntry(
                two_theta_deg=th2_f,
                rel_u=pb._rel_u,
                profile=prof_mat[row_i],
                based_on_val=b_val,
                aberration_span=span_val,
            )
            pb._entry_angles.append(th2_f)
            pb._entries.append(entry)
            pb._grid_entries[k_idx] = entry
        pb._entries.sort(key=lambda e: e.two_theta_deg)
        pb._entry_angles = [e.two_theta_deg for e in pb._entries]
        pb.num_evaluations += len(k_indices)
    else:
        for row_i, (k_idx, th2_deg) in enumerate(zip(k_indices, th2_anchors)):
            th2_f = float(th2_deg)
            b_val = float(_bo_fn(th2_f)) if _bo_fn is not None else None
            span_val = float(_se_fn(th2_f)) if _se_fn is not None else None
            entry = _PeakBufferEntry(
                two_theta_deg=th2_f,
                rel_u=pb._rel_u,
                profile=prof_mat[row_i],
                based_on_val=b_val,
                aberration_span=span_val,
            )
            ins = bisect.bisect_left(pb._entry_angles, th2_f)
            pb._entry_angles.insert(ins, th2_f)
            pb._entries.insert(ins, entry)
            pb._grid_entries[k_idx] = entry
            pb.num_evaluations += 1
    if sorted_items:
        pb._prof_mat = None
    return True


def populate_peak_buffer_exact_angles_native(
    *,
    phys: Any,
    pb: Any,
    th2_angles: Sequence[float] | np.ndarray,
    em: Any,
    k_line: int,
    phase_ctx: Any,
    fpa_spec: Any,
    base_pt: Any,
    eff_pk_step: float,
    lam_ref: float,
    base_state: Mapping[str, Any] | None = None,
    extra_state: Mapping[str, float] | None = None,
) -> bool:
    """Batch-populate exact off-grid ``PeakBuffer`` entries using C++ OpenMP."""
    from crystra.physics.fpa_conv import _PeakBufferEntry
    from crystra.physics.peak_types import PeakTypeSpec

    if phys is None or pb.is_noop:
        return False
    arr = np.asarray(th2_angles, dtype=np.float64)
    if arr.size == 0:
        return True
    arr = np.unique(arr)
    angles = pb._entry_angles
    missing: list[float] = []
    for v_raw in arr.tolist():
        th2_f = float(v_raw)
        if angles:
            pos = bisect.bisect_left(angles, th2_f)
            if pos < len(angles) and abs(angles[pos] - th2_f) <= 1e-12:
                continue
            if pos > 0 and abs(angles[pos - 1] - th2_f) <= 1e-12:
                continue
        missing.append(th2_f)
    if not missing:
        return True

    th2_anchors = np.asarray(missing, dtype=np.float64)
    n_a = int(th2_anchors.size)
    bound_pt = phase_ctx._bound_peak_type
    bound_conv = phase_ctx._bound_conv
    doc = phase_ctx.doc
    phase_node = phase_ctx.phase_node
    xdd_node = phase_ctx.xdd_node

    extra_arr_vars: dict[str, np.ndarray] | None = None
    pt_extra_arr_vars: dict[str, np.ndarray] | None = None
    if extra_state is not None:
        _pt_needs_extra = True
        if bound_pt is not None and hasattr(bound_pt, "uses_extra_keys"):
            _pt_needs_extra = bool(bound_pt.uses_extra_keys(extra_state.keys()))
        _conv_needs_extra = bound_conv is not None
        if _pt_needs_extra or _conv_needs_extra:
            extra_arr_vars = {
                str(k): np.full(n_a, float(v), dtype=np.float64)
                for k, v in extra_state.items()
            }
            if _pt_needs_extra:
                pt_extra_arr_vars = extra_arr_vars

    all_th_rad = np.radians(0.5 * th2_anchors)
    pt_batch_res = None
    ops_batch_res = None
    if bound_pt is not None and hasattr(bound_pt, "eval_batch"):
        pt_batch_res = bound_pt.eval_batch(all_th_rad, peak_calc_step=eff_pk_step, extra_array_vars=pt_extra_arr_vars)
    if bound_conv is not None and hasattr(bound_conv, "ops_batch"):
        ops_batch_res = bound_conv.ops_batch(all_th_rad, peak_calc_step=eff_pk_step, extra_array_vars=extra_arr_vars)

    if pt_batch_res is not None and ops_batch_res is not None:
        pt_params, pt_lor, pt_gauss, pt_kind_s, pt_flags = pt_batch_res
        peak_kind_i = PEAK_KIND_MAP.get(pt_kind_s)
        if peak_kind_i is None:
            return False
        pt_fpf, pt_mav, pt_nlgc, pt_na = pt_flags
        ops_list = ops_batch_res
    else:
        pt_list = []
        ops_list = []
        for th2_deg in th2_anchors.tolist():
            th_r = math.radians(0.5 * float(th2_deg))
            if bound_pt is not None:
                pt_a = bound_pt.eval_at(th_r, peak_calc_step=eff_pk_step, state=extra_state)
            elif base_pt is not None and base_pt.kind != "fp":
                pt_a = base_pt
            else:
                st = dict(base_state) if base_state is not None else {}
                if extra_state is not None:
                    st.update(extra_state)
                st["Lam"] = lam_ref
                st["Th"] = th_r
                st["Xo"] = float(th2_deg)
                st["2Th"] = float(th2_deg)
                st["Rs"] = phase_ctx.rs_mm
                st["Rp"] = phase_ctx.rp_mm
                st["Peak_Calculation_Step"] = eff_pk_step
                pt_a = PeakTypeSpec.from_ast(None, doc, phase_node=phase_node, xdd_node=xdd_node, th_rad=th_r, state=st)
            if bound_conv is not None:
                ops_a = bound_conv.ops_at(th_r, peak_calc_step=eff_pk_step, state=extra_state)
            elif fpa_spec is not None:
                ops_a = fpa_spec.ops_at(th_r, eff_pk_step)
            else:
                ops_a = ()
            pt_list.append(pt_a)
            ops_list.append(ops_a)
        pt0 = pt_list[0]
        peak_kind_i = PEAK_KIND_MAP.get(pt0.kind)
        if peak_kind_i is None:
            return False
        for pt_a in pt_list[1:]:
            if (
                pt_a.kind != pt0.kind
                or pt_a.force_positive_fwhm != pt0.force_positive_fwhm
                or pt_a.more_accurate_voigt != pt0.more_accurate_voigt
                or pt_a.numerical_lor_gauss_conv != pt0.numerical_lor_gauss_conv
                or pt_a.numerical_area != pt0.numerical_area
            ):
                return False
        pt_fpf = bool(pt0.force_positive_fwhm)
        pt_mav = bool(pt0.more_accurate_voigt)
        pt_nlgc = bool(pt0.numerical_lor_gauss_conv)
        pt_na = bool(pt0.numerical_area)
        pt_params = np.array([pack_peak_type_params(p) for p in pt_list], dtype=np.float64).reshape(n_a, 4)
        pt_lor = np.array([float(p.lor_fwhm) for p in pt_list], dtype=np.float64)
        pt_gauss = np.array([float(p.gauss_fwhm) for p in pt_list], dtype=np.float64)

    if (fpa_spec is None or not fpa_spec.ops) and (bound_conv is None or getattr(bound_conv, "static_ops", None) == ()):
        op_offsets = np.zeros(n_a + 1, dtype=np.int32)
        op_kinds = np.empty(0, dtype=np.int32)
        op_f64 = np.empty((0, 8), dtype=np.float64)
        op_i32 = np.empty((0, 4), dtype=np.int32)
        shat_intervals = np.empty((0, 3), dtype=np.float64)
    else:
        packed_ops = pack_conv_ops_batch(
            ops_list,
            rs_mm=phase_ctx.rs_mm,
            rp_mm=phase_ctx.rp_mm,
            allow_precomputed_ft_ud=False,
        )
        if packed_ops is None:
            return False
        op_offsets, op_kinds, op_f64, op_i32, shat_intervals, _, _, _ = packed_ops

    c_members = getattr(pb, "_cluster_members", (k_line,))
    cluster_idx = np.asarray(c_members, dtype=np.int32)
    ymin_val = float(em.ymin_on_ymax) if em.ymin_on_ymax is not None else -1.0
    _em_lo_anc_c = (
        np.ascontiguousarray(em._resolve_lo_for_th_batch(0.5 * np.radians(th2_anchors)), dtype=np.float64)
        if getattr(em, "lo_th_evals", None) is not None
        else None
    )
    prof_mat = np.ascontiguousarray(
        phys.build_peak_buffer_entries(
            np.ascontiguousarray(th2_anchors, dtype=np.float64),
            np.ascontiguousarray(pb._rel_u, dtype=np.float64),
            float(eff_pk_step),
            float(phase_ctx.rs_mm),
            float(phase_ctx.rp_mm),
            float(lam_ref),
            ymin_val,
            int(peak_kind_i),
            bool(pt_fpf),
            bool(pt_mav),
            bool(pt_nlgc),
            bool(pt_na),
            np.ascontiguousarray(pt_params, dtype=np.float64),
            np.ascontiguousarray(pt_lor, dtype=np.float64),
            np.ascontiguousarray(pt_gauss, dtype=np.float64),
            np.ascontiguousarray(em._lo_arr, dtype=np.float64),
            np.ascontiguousarray(em._la_arr, dtype=np.float64),
            np.ascontiguousarray(em._lh_arr, dtype=np.float64),
            np.ascontiguousarray(em._lg_arr, dtype=np.float64),
            cluster_idx,
            int(k_line),
            bool(em.no_th_dependence),
            np.ascontiguousarray(op_offsets, dtype=np.int32),
            np.ascontiguousarray(op_kinds, dtype=np.int32),
            np.ascontiguousarray(op_f64, dtype=np.float64),
            np.ascontiguousarray(op_i32, dtype=np.int32),
            np.ascontiguousarray(shat_intervals, dtype=np.float64),
            _em_lo_anc_c,
        ),
        dtype=np.float64,
    )
    step = float(pb.peak_buffer_step)
    for row_i, th2_f in enumerate(missing):
        b_val = float(pb.peak_buffer_based_on(th2_f)) if pb.peak_buffer_based_on is not None else None
        span_val = float(pb._span_estimator(th2_f)) if pb._span_estimator is not None else None
        entry = _PeakBufferEntry(
            two_theta_deg=th2_f,
            rel_u=pb._rel_u,
            profile=prof_mat[row_i],
            based_on_val=b_val,
            aberration_span=span_val,
        )
        ins = bisect.bisect_left(pb._entry_angles, th2_f)
        pb._entry_angles.insert(ins, th2_f)
        pb._entries.insert(ins, entry)
        if step > 0.0:
            k_near = round(th2_f / step)
            if abs(th2_f - k_near * step) <= 1e-12:
                pb._grid_entries[k_near] = entry
        pb.num_evaluations += 1
    pb._prof_mat = None
    return True


def populate_and_synth_multi_pb_anchors_native(
    *,
    phys: Any,
    pb_pairs: Sequence[tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    native_pb_meta: Mapping[int, tuple[Any, int, dict[str, Any] | None]],
    em: Any,
    phase_ctx: Any,
    fpa_spec: Any,
    eff_pk_step: float,
    lam_ref: float,
    x_eval_c: np.ndarray,
    y_calc: np.ndarray,
) -> bool:
    """Batch-populate and synthesize multiple uniform grid PeakBuffers in one C++ pass."""
    if len(pb_pairs) < 2 or phys is None:
        return False
    if getattr(em, "lo_th_evals", None) is not None or len(em.lines) != 1:
        return False
    bound_pt = getattr(phase_ctx, "_bound_peak_type", None)
    bound_conv = getattr(phase_ctx, "_bound_conv", None)
    if bound_pt is None or not hasattr(bound_pt, "eval_batch") or bound_conv is None:
        return False

    pb0 = pb_pairs[0][0]
    step0 = float(pb0.peak_buffer_step)
    if step0 <= 0.0:
        return False
    u0_0 = float(pb0._u0)
    umax_0 = float(pb0._u_max)
    invdx_0 = float(pb0._inv_dx)
    mcols_0 = int(pb0._rel_u.size)

    bucket_plans: list[
        tuple[
            Any,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            dict[str, Any] | None,
        ]
    ] = []
    any_missing = False
    all_missing = True
    extra_keys: list[str] | None = None

    for pb, th2_src_a, off_a, wt_a, i_lo_a, i_hi_a in pb_pairs:
        if (
            pb.is_noop
            or pb.peak_buffer_based_on is not None
            or pb._span_estimator is not None
            or len(pb._entries) > 0
            or getattr(pb, "_fast_k_to_row", None) is not None
            or float(pb.peak_buffer_step) != step0
            or float(pb._u0) != u0_0
            or float(pb._u_max) != umax_0
            or float(pb._inv_dx) != invdx_0
            or int(pb._rel_u.size) != mcols_0
            or getattr(pb, "_cluster_members", (0,)) != (0,)
        ):
            return False
        meta = native_pb_meta.get(id(pb))
        if meta is None or int(meta[1]) != 0:
            return False
        ex_st = meta[2]
        if extra_keys is None:
            extra_keys = sorted(ex_st.keys()) if ex_st else []
        elif (sorted(ex_st.keys()) if ex_st else []) != extra_keys:
            return False

        _k_fl = np.floor(th2_src_a / step0).astype(np.int64)
        _q_lo = _k_fl * step0
        _m_lo = np.abs(th2_src_a - _q_lo) <= 1e-12
        _k_ce = _k_fl + 1
        _q_hi = _k_ce * step0
        _m_hi = (~_m_lo) & (np.abs(_q_hi - th2_src_a) <= 1e-12)
        _k_lo_i = np.where(_m_hi, _k_ce, _k_fl)
        _k_hi_i = np.where(_m_lo, _k_fl, _k_ce)
        _t_cand = np.where(_m_lo | _m_hi, 0.0, (th2_src_a - _q_lo) / step0)

        _fast_ks = getattr(pb, "_fast_ks", None)
        _need_ks_cur: np.ndarray | None = None
        _lut_lr: np.ndarray | None = None
        _lut_hr: np.ndarray | None = None
        if _fast_ks is not None:
            all_missing = False
            if _k_lo_i.size > 0:
                _k_min_req = int(_k_lo_i.min())
                _k_max_req = int(_k_hi_i.max())
                _dense_rng = getattr(pb, "_fast_ks_dense", None)
                if _dense_rng is None:
                    if _fast_ks.size > 0 and int(_fast_ks[-1] - _fast_ks[0] + 1) == int(_fast_ks.size):
                        _dense_rng = (int(_fast_ks[0]), int(_fast_ks[-1]))
                    else:
                        _dense_rng = False
                    pb._fast_ks_dense = _dense_rng
                if _dense_rng is not False and _k_min_req >= _dense_rng[0] and _k_max_req <= _dense_rng[1]:
                    _need_ks_cur = None
                else:
                    _klut = getattr(pb, "_fast_k_lut_v2", None)
                    if _fast_ks.size > 0 and (_klut is None or _klut[2] != int(_fast_ks.size)):
                        _k0_b = int(_fast_ks[0])
                        _k1_b = int(_fast_ks[-1])
                        if _k1_b - _k0_b <= 16384:
                            _arr_b = np.full(_k1_b - _k0_b + 1, -1, dtype=np.int64)
                            _arr_b[_fast_ks - _k0_b] = np.arange(_fast_ks.size, dtype=np.int64)
                            _klut = (_k0_b, _arr_b, int(_fast_ks.size))
                        else:
                            _klut = (0, None, int(_fast_ks.size))
                        pb._fast_k_lut_v2 = _klut
                    if (
                        _klut is not None
                        and _klut[1] is not None
                        and _k_min_req >= _klut[0]
                        and _k_max_req < _klut[0] + _klut[1].size
                    ):
                        _lr_cand = _klut[1][_k_lo_i - _klut[0]]
                        _hr_cand = _klut[1][_k_hi_i - _klut[0]]
                        if bool(np.all(_lr_cand >= 0) and np.all(_hr_cand >= 0)):
                            _lut_lr = _lr_cand
                            _lut_hr = _hr_cand
                            _need_ks_cur = None
                        else:
                            _span_r = _k_max_req - _k_min_req + 1
                            if _span_r <= 16384:
                                _bmp = np.zeros(_span_r, dtype=bool)
                                _bmp[_k_lo_i - _k_min_req] = True
                                _bmp[_k_hi_i - _k_min_req] = True
                                _req_ks = np.flatnonzero(_bmp) + _k_min_req
                            else:
                                _req_ks = np.unique(np.concatenate((_k_lo_i, _k_hi_i)))
                            _miss_m = np.ones(_req_ks.size, dtype=bool)
                            _in_l = (_req_ks >= _klut[0]) & (_req_ks < _klut[0] + _klut[1].size)
                            if np.any(_in_l):
                                _miss_m[_in_l] = _klut[1][_req_ks[_in_l] - _klut[0]] < 0
                            _need_ks_cur = np.ascontiguousarray(_req_ks[_miss_m], dtype=np.int64)
                            any_missing = True
                    else:
                        _span_r = _k_max_req - _k_min_req + 1
                        if _span_r <= 16384:
                            _bmp = np.zeros(_span_r, dtype=bool)
                            _bmp[_k_lo_i - _k_min_req] = True
                            _bmp[_k_hi_i - _k_min_req] = True
                            _req_ks = np.flatnonzero(_bmp) + _k_min_req
                        else:
                            _req_ks = np.unique(np.concatenate((_k_lo_i, _k_hi_i)))
                        if _fast_ks.size > 0:
                            pos = np.searchsorted(_fast_ks, _req_ks)
                            pos_c = np.minimum(pos, _fast_ks.size - 1)
                            _hit_k = (pos < _fast_ks.size) & (_fast_ks[pos_c] == _req_ks)
                            if not bool(np.all(_hit_k)):
                                _need_ks_cur = np.ascontiguousarray(_req_ks[~_hit_k], dtype=np.int64)
                                any_missing = True
                        else:
                            _need_ks_cur = np.ascontiguousarray(_req_ks, dtype=np.int64)
                            any_missing = True
        else:
            any_missing = True
            _need_lo = _k_fl[~_m_hi]
            _need_hi = (_k_fl + 1)[~_m_lo]
            if _need_lo.size == 0 and _need_hi.size == 0:
                return False
            _kmin_n = int(min(_need_lo.min() if _need_lo.size else 10**9, _need_hi.min() if _need_hi.size else 10**9))
            _kmax_n = int(max(_need_lo.max() if _need_lo.size else -(10**9), _need_hi.max() if _need_hi.size else -(10**9)))
            if _kmax_n >= _kmin_n and (_kmax_n - _kmin_n + 1) <= 16384:
                _bmp_n = np.zeros(_kmax_n - _kmin_n + 1, dtype=bool)
                if _need_lo.size:
                    _bmp_n[_need_lo - _kmin_n] = True
                if _need_hi.size:
                    _bmp_n[_need_hi - _kmin_n] = True
                _need_ks_cur = (np.flatnonzero(_bmp_n) + _kmin_n).astype(np.int64, copy=False)
            else:
                _need_ks_cur = np.unique(np.concatenate((_need_lo, _need_hi)))
            if _need_ks_cur.size == 0:
                return False

        bucket_plans.append(
            (pb, th2_src_a, off_a, wt_a, i_lo_a, i_hi_a, _k_lo_i, _k_hi_i, _t_cand, _need_ks_cur, ex_st, _lut_lr, _lut_hr)
        )

    out_mat_all: np.ndarray | None = None
    if any_missing:
        th2_parts: list[np.ndarray] = []
        n_a_list: list[int] = []
        ex_parts: dict[str, list[np.ndarray]] = {k: [] for k in (extra_keys or ())}
        for plan in bucket_plans:
            _need_ks_cur = plan[9]
            if _need_ks_cur is None:
                continue
            n_a = int(_need_ks_cur.size)
            n_a_list.append(n_a)
            th2_parts.append(_need_ks_cur.astype(np.float64) * step0)
            ex_st = plan[10]
            if ex_st:
                for k in (extra_keys or ()):
                    ex_parts[k].append(np.full(n_a, float(ex_st[k]), dtype=np.float64))
        all_th2 = np.concatenate(th2_parts)
        all_th_rad = np.radians(0.5 * all_th2)
        n_tot = int(all_th2.size)
        extra_arrs = {k: np.concatenate(v) for k, v in ex_parts.items()} if ex_parts else None
        pt_pack = bound_pt.eval_batch(all_th_rad, peak_calc_step=eff_pk_step, extra_array_vars=extra_arrs)
        if pt_pack is None:
            return False
        pt_params, pt_lor, pt_gauss, pt_kind_s, pt_flags = pt_pack
        peak_kind_i = PEAK_KIND_MAP.get(pt_kind_s)
        if peak_kind_i is None:
            return False
        pt_fpf, pt_mav, pt_nlgc, pt_na = pt_flags

        if (fpa_spec is None or not fpa_spec.ops) and (
            getattr(bound_conv, "static_ops", None) == ()
        ):
            op_offsets = np.zeros(n_tot + 1, dtype=np.int32)
            op_kinds = np.empty(0, dtype=np.int32)
            op_f64 = np.empty((0, 8), dtype=np.float64)
            op_i32 = np.empty((0, 4), dtype=np.int32)
            shat_intervals = np.empty((0, 3), dtype=np.float64)
        else:
            if not hasattr(bound_conv, "ops_batch"):
                return False
            ops_list = bound_conv.ops_batch(all_th_rad, peak_calc_step=eff_pk_step, extra_array_vars=extra_arrs)
            if ops_list is None:
                return False
            packed_ops = pack_conv_ops_batch(
                ops_list,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                allow_precomputed_ft_ud=False,
            )
            if packed_ops is None:
                return False
            op_offsets, op_kinds, op_f64, op_i32, shat_intervals, _, _, _ = packed_ops

        em_lo = np.asarray(em._lo_arr, dtype=np.float64)
        em_la = np.asarray(em._la_arr, dtype=np.float64)
        em_lh = np.asarray(em._lh_arr, dtype=np.float64)
        em_lg = np.asarray(em._lg_arr, dtype=np.float64)
        cluster_idx = np.asarray((0,), dtype=np.int32)

        out_mat_all = np.ascontiguousarray(
            phys.build_peak_buffer_entries(
                all_th2,
                pb0._rel_u,
                float(eff_pk_step),
                float(phase_ctx.rs_mm),
                float(phase_ctx.rp_mm),
                float(lam_ref),
                -1.0 if em.ymin_on_ymax is None else float(em.ymin_on_ymax),
                int(peak_kind_i),
                bool(pt_fpf),
                bool(pt_mav),
                bool(pt_nlgc),
                bool(pt_na),
                np.ascontiguousarray(pt_params, dtype=np.float64),
                np.ascontiguousarray(pt_lor, dtype=np.float64),
                np.ascontiguousarray(pt_gauss, dtype=np.float64),
                em_lo,
                em_la,
                em_lh,
                em_lg,
                cluster_idx,
                0,
                bool(em.no_th_dependence),
                op_offsets,
                op_kinds,
                op_f64,
                op_i32,
                shat_intervals,
            ),
            dtype=np.float64,
        )
        off_row = 0
        for plan in bucket_plans:
            _need_ks_cur = plan[9]
            if _need_ks_cur is None:
                continue
            pb = plan[0]
            n_a = int(_need_ks_cur.size)
            _new_rows = out_mat_all[off_row : off_row + n_a]
            _prev_ks = getattr(pb, "_fast_ks", None)
            _prev_mat = getattr(pb, "_prof_mat", None)
            if _prev_ks is not None and _prev_mat is not None and _prev_ks.size > 0:
                _comb_ks = np.concatenate((_prev_ks, _need_ks_cur))
                _ord = np.argsort(_comb_ks, kind="mergesort")
                pb._fast_ks = np.ascontiguousarray(_comb_ks[_ord], dtype=np.int64)
                pb._prof_mat = np.ascontiguousarray(np.vstack((_prev_mat, _new_rows))[_ord], dtype=np.float64)
            else:
                pb._prof_mat = np.ascontiguousarray(_new_rows, dtype=np.float64)
                pb._fast_ks = _need_ks_cur
            pb._fast_ks_dense = None
            pb._fast_k_lut_v2 = None
            pb.num_evaluations += n_a
            off_row += n_a

    lr_parts: list[np.ndarray] = []
    hr_parts: list[np.ndarray] = []
    th2_parts_s: list[np.ndarray] = []
    off_parts_s: list[np.ndarray] = []
    wt_parts_s: list[np.ndarray] = []
    ilo_parts_s: list[np.ndarray] = []
    ihi_parts_s: list[np.ndarray] = []
    t_parts_s: list[np.ndarray] = []
    pm_parts: list[np.ndarray] = []
    row_off_g = 0
    use_single_mat = bool(all_missing and out_mat_all is not None)
    cached_multi = None if use_single_mat or any_missing else getattr(pb0, "_multi_pm_cache", None)
    pair_ids_cur = tuple(id(plan[0]) for plan in bucket_plans)
    reuse_root: np.ndarray | None = (
        cached_multi[1]
        if (
            cached_multi is not None
            and cached_multi[0] == pair_ids_cur
            and isinstance(cached_multi[1], np.ndarray)
        )
        else None
    )
    reuse_pm_refs: tuple[Any, ...] | None = (
        cached_multi[2]
        if (
            reuse_root is not None
            and len(cached_multi) >= 3
            and isinstance(cached_multi[2], tuple)
            and len(cached_multi[2]) == len(bucket_plans)
        )
        else None
    )
    all_same_pm_refs = reuse_pm_refs is not None
    for plan_idx, (pb, th2_src_a, off_a, wt_a, i_lo_a, i_hi_a, _k_lo_i, _k_hi_i, _t_cand, _need_ks_cur, _ex, _lut_lr, _lut_hr) in enumerate(bucket_plans):
        if _lut_lr is not None and _lut_hr is not None:
            _lr = _lut_lr
            _hr = _lut_hr
        else:
            _dense_rng2 = getattr(pb, "_fast_ks_dense", None)
            if _dense_rng2 is not None and _dense_rng2 is not False:
                _k0_d = _dense_rng2[0]
                _lr = (_k_lo_i - _k0_d).astype(np.int64, copy=False)
                _hr = (_k_hi_i - _k0_d).astype(np.int64, copy=False)
            else:
                _ks = pb._fast_ks
                _klut2 = getattr(pb, "_fast_k_lut_v2", None)
                if (
                    _klut2 is not None
                    and _klut2[1] is not None
                    and _klut2[2] == int(_ks.size)
                    and _k_lo_i.size > 0
                    and int(_k_lo_i.min()) >= _klut2[0]
                    and int(_k_hi_i.max()) < _klut2[0] + _klut2[1].size
                ):
                    _lr = _klut2[1][_k_lo_i - _klut2[0]]
                    _hr = _klut2[1][_k_hi_i - _klut2[0]]
                else:
                    _lr = np.searchsorted(_ks, _k_lo_i).astype(np.int64, copy=False)
                    _hr = np.searchsorted(_ks, _k_hi_i).astype(np.int64, copy=False)
        lr_parts.append(_lr + row_off_g)
        hr_parts.append(_hr + row_off_g)
        th2_parts_s.append(th2_src_a)
        off_parts_s.append(off_a)
        wt_parts_s.append(wt_a)
        ilo_parts_s.append(i_lo_a)
        ihi_parts_s.append(i_hi_a)
        t_parts_s.append(_t_cand)
        if reuse_root is not None:
            _pm_b = pb._prof_mat
            if all_same_pm_refs and _pm_b is not reuse_pm_refs[plan_idx]:
                all_same_pm_refs = False
            if not all_same_pm_refs and _pm_b.base is not reuse_root:
                reuse_root = None
                pm_parts = [p_b[0]._prof_mat for p_b in bucket_plans[: len(lr_parts) - 1]]
                pm_parts.append(_pm_b)
        elif not use_single_mat:
            pm_parts.append(pb._prof_mat)
        row_off_g += int(pb._prof_mat.shape[0])

    if use_single_mat:
        pm_g = out_mat_all
        pb0._multi_pm_cache = (pair_ids_cur, out_mat_all, tuple(p_b[0]._prof_mat for p_b in bucket_plans))
    elif reuse_root is not None and (all_same_pm_refs or row_off_g == int(reuse_root.shape[0])):
        pm_g = reuse_root
    else:
        pm_g = np.ascontiguousarray(np.vstack(pm_parts), dtype=np.float64)
        pb0._multi_pm_cache = (pair_ids_cur, pm_g, tuple(p_b[0]._prof_mat for p_b in bucket_plans))
    assert pm_g is not None
    phys.batch_pb_synthesize(
        x_eval_c,
        np.concatenate(th2_parts_s),
        np.concatenate(off_parts_s),
        np.concatenate(wt_parts_s),
        np.concatenate(ilo_parts_s),
        np.concatenate(ihi_parts_s),
        np.concatenate(lr_parts),
        np.concatenate(hr_parts),
        np.concatenate(t_parts_s),
        pm_g,
        u0_0,
        umax_0,
        invdx_0,
        y_calc,
    )
    return True


def pack_abs_edge_native(em: Any, doc: Any, phase_node: Any) -> tuple[bool, np.ndarray] | None:
    """Return ``(has_abs_edge, abs_edge_params)`` or ``None`` if dynamic expressions prevent native path."""
    edge = getattr(em, "absorption_edge", None)
    if edge is None:
        return False, np.empty(0, dtype=np.float64)
    if edge.modify_peak_expr is not None and not getattr(edge, "is_analytical", False):
        return None
    src_expr = getattr(edge, "source_expr", None)
    if doc is not None and phase_node is not None:
        for ch in phase_node.children:
            if getattr(ch, "conv_kind", None) == "modify_peak":
                eqn_p = ch.node_params.get("modify_peak_eqn")
                if eqn_p is not None and eqn_p.expr is not None and eqn_p.expr is not src_expr:
                    return None
        mp = phase_node.node_params.get("modify_peak_eqn")
        if mp is not None and getattr(mp, "expr", None) is not None and mp.expr is not src_expr:
            return None
    params = np.array(
        [
            float(edge.edge),
            float(edge.a_white),
            float(edge.b_white),
            float(edge.a_erf),
            float(edge.edge_extra),
            math.nan if edge.min_lam is None else float(edge.min_lam),
            math.nan if edge.max_lam is None else float(edge.max_lam),
        ],
        dtype=np.float64,
    )
    return True, params


def _pack_unbuffered_batch(
    items: Sequence[tuple[Any, ...]],
    *,
    em: Any,
    phase_ctx: Any,
    lam_ref: float,
    lh_ratios: Sequence[float],
    phys: Any,
    has_abs_edge: bool,
    abs_edge_params: np.ndarray,
) -> tuple[Any, ...] | None:
    n_r = len(items)
    if n_r == 0:
        return None

    pt0 = items[0][10]
    peak_kind_i = PEAK_KIND_MAP.get(pt0.kind)
    if peak_kind_i is None:
        return None
    fpf = bool(pt0.force_positive_fwhm)
    mav = bool(pt0.more_accurate_voigt)
    nlgc = bool(pt0.numerical_lor_gauss_conv)
    na = bool(pt0.numerical_area)

    k_em = len(em.lines)
    refl_idx_a = np.empty(n_r, dtype=np.int64)
    th2_0_a = np.empty(n_r, dtype=np.float64)
    th2_off_a = np.empty(n_r, dtype=np.float64)
    wt_a = np.empty(n_r, dtype=np.float64)
    pk_steps_a = np.empty(n_r, dtype=np.float64)
    loc_dxs_a = np.empty(n_r, dtype=np.float64)
    unb_a = np.empty(n_r, dtype=np.int8)
    em_th2_a = np.empty((n_r, k_em), dtype=np.float64)
    em_lor_a = np.empty((n_r, k_em), dtype=np.float64)
    em_gauss_a = np.empty((n_r, k_em), dtype=np.float64)
    pt_params_a = np.empty((n_r, 4), dtype=np.float64)
    pt_lor_a = np.empty(n_r, dtype=np.float64)
    pt_gauss_a = np.empty(n_r, dtype=np.float64)

    ops_list: list[Sequence[Any]] = []
    dx_list: list[float] = []
    wppm_offs = np.empty(n_r + 1, dtype=np.int32)
    wppm_offs[0] = 0
    wppm_kinds_list: list[int] = []
    wppm_params_list: list[tuple[float, ...]] = []
    wppm_cis_list: list[int] = []

    for b, it in enumerate(items):
        (
            r_idx,
            th2_0,
            th2_off,
            scalar_w,
            pk_step,
            loc_dx,
            unb,
            c_th2,
            c_l,
            c_g,
            pt_r,
            ops_r,
            wppm_r,
        ) = it
        if (
            pt_r.kind != pt0.kind
            or bool(pt_r.force_positive_fwhm) != fpf
            or bool(pt_r.more_accurate_voigt) != mav
            or bool(pt_r.numerical_lor_gauss_conv) != nlgc
            or bool(pt_r.numerical_area) != na
        ):
            return None
        refl_idx_a[b] = int(r_idx)
        th2_0_a[b] = float(th2_0)
        th2_off_a[b] = float(th2_off)
        wt_a[b] = float(scalar_w)
        pk_steps_a[b] = float(pk_step)
        loc_dxs_a[b] = float(loc_dx)
        unb_a[b] = 1 if unb else 0
        em_th2_a[b, :] = c_th2
        em_lor_a[b, :] = c_l
        em_gauss_a[b, :] = c_g
        pt_params_a[b, :] = pack_peak_type_params(pt_r)
        pt_lor_a[b] = float(pt_r.lor_fwhm)
        pt_gauss_a[b] = float(pt_r.gauss_fwhm)
        ops_list.append(ops_r)
        dx_list.append(float(pk_step))

        for wop in wppm_r:
            tag = getattr(wop, "_native_wppm_shape", None)
            if tag is None:
                return None
            skind, mu_v, sig_v, kc_v, h0_v, h1_v, h2_v, h3_v = tag
            wppm_kinds_list.append(int(skind))
            wppm_params_list.append(
                (
                    float(mu_v),
                    float(sig_v),
                    float(kc_v),
                    float(h0_v),
                    float(h1_v),
                    float(h2_v),
                    float(h3_v),
                    float(wop.l_max),
                    float(wop.th2_range),
                    math.nan if wop.min_th2 is None else float(wop.min_th2),
                    float(wop.break_on_small),
                    float(wop.ft_min),
                )
            )
            wppm_cis_list.append(1 if wop.correct_is else 0)
        wppm_offs[b + 1] = len(wppm_kinds_list)

    packed_ops = None
    _u_bc = getattr(phase_ctx, "_bound_conv", None)
    _u_ckey = None
    if (
        _u_bc is not None
        and getattr(_u_bc, "_ops_at_cache", None) is not None
        and getattr(phase_ctx, "pk_xo_param", None) is None
        and (len(ops_list) == 1 or not getattr(phase_ctx, "has_hkl_dependent_profile", False))
    ):
        _uc = getattr(_u_bc, "_packed_unbuf_cache", None)
        if _uc is None:
            _uc = {}
            object.__setattr__(_u_bc, "_packed_unbuf_cache", _uc)
        if len(ops_list) == 1:
            _u_ckey = (float(th2_0_a[0]), float(dx_list[0]), float(phase_ctx.rs_mm), float(phase_ctx.rp_mm), getattr(phase_ctx, "peak_calc_step", None), id(ops_list[0]))
        else:
            _u_ckey = ("multi", th2_0_a.tobytes(), pk_steps_a.tobytes(), float(phase_ctx.rs_mm), float(phase_ctx.rp_mm))
        packed_ops = _uc.get(_u_ckey)
    if packed_ops is None:
        packed_ops = pack_conv_ops_batch(
            ops_list,
            dx_per_item=dx_list,
            rs_mm=float(phase_ctx.rs_mm),
            rp_mm=float(phase_ctx.rp_mm),
            phys_mod=phys,
            allow_precomputed_ft_ud=True,
        )
        if packed_ops is None:
            return None
        if _u_ckey is not None:
            _uc = getattr(_u_bc, "_packed_unbuf_cache", None)
            if _uc is not None:
                if len(_uc) > 64:
                    _uc.clear()
                _uc[_u_ckey] = packed_ops
    (
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    ) = packed_ops

    wppm_kinds = np.asarray(wppm_kinds_list, dtype=np.int32)
    wppm_params = (
        np.asarray(wppm_params_list, dtype=np.float64).reshape(-1, 12)
        if wppm_params_list
        else np.empty((0, 12), dtype=np.float64)
    )
    wppm_cis = np.asarray(wppm_cis_list, dtype=np.int8)

    ymin_val = (
        float(em.ymin_on_ymax)
        if (em.ymin_on_ymax is not None and phase_ctx.pk_xo_param is None)
        else -1.0
    )

    return (
        refl_idx_a,
        th2_0_a,
        th2_off_a,
        wt_a,
        pk_steps_a,
        loc_dxs_a,
        unb_a,
        float(phase_ctx.rs_mm),
        float(phase_ctx.rp_mm),
        float(lam_ref),
        ymin_val,
        em_th2_a,
        np.ascontiguousarray(em._la_arr, dtype=np.float64),
        em_lor_a,
        em_gauss_a,
        np.asarray(lh_ratios, dtype=np.float64),
        np.ascontiguousarray(em._lo_arr, dtype=np.float64),
        int(peak_kind_i),
        fpf,
        mav,
        nlgc,
        na,
        pt_params_a,
        pt_lor_a,
        pt_gauss_a,
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        bool(has_abs_edge),
        abs_edge_params,
        wppm_offs,
        wppm_kinds,
        wppm_params,
        wppm_cis,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    )


def synthesize_phase_unbuffered_native(
    *,
    phys: Any,
    x_eval: np.ndarray,
    y_calc: np.ndarray,
    items: Sequence[tuple[Any, ...]],
    em: Any,
    phase_ctx: Any,
    lam_ref: float,
    lh_ratios: Sequence[float],
    has_abs_edge: bool,
    abs_edge_params: np.ndarray,
) -> bool:
    """Synthesize collected unbuffered reflections into ``y_calc`` via C++ OpenMP."""
    packed = _pack_unbuffered_batch(
        items,
        em=em,
        phase_ctx=phase_ctx,
        lam_ref=lam_ref,
        lh_ratios=lh_ratios,
        phys=phys,
        has_abs_edge=has_abs_edge,
        abs_edge_params=abs_edge_params,
    )
    if packed is None:
        return False
    (
        _refl_idx_a,
        th2_0_a,
        th2_off_a,
        wt_a,
        pk_steps_a,
        loc_dxs_a,
        unb_a,
        rs_mm,
        rp_mm,
        lam_f,
        ymin_val,
        em_th2_a,
        em_w_a,
        em_lor_a,
        em_gauss_a,
        lh_a,
        em_lo_a,
        peak_kind_i,
        fpf,
        mav,
        nlgc,
        na,
        pt_params_a,
        pt_lor_a,
        pt_gauss_a,
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        has_ae,
        ae_params,
        wppm_offs,
        wppm_kinds,
        wppm_params,
        wppm_cis,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    ) = packed
    phys.synthesize_phase_unbuffered(
        np.ascontiguousarray(x_eval, dtype=np.float64),
        th2_0_a,
        th2_off_a,
        wt_a,
        pk_steps_a,
        loc_dxs_a,
        unb_a,
        rs_mm,
        rp_mm,
        lam_f,
        ymin_val,
        em_th2_a,
        em_w_a,
        em_lor_a,
        em_gauss_a,
        lh_a,
        em_lo_a,
        peak_kind_i,
        fpf,
        mav,
        nlgc,
        na,
        pt_params_a,
        pt_lor_a,
        pt_gauss_a,
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        has_ae,
        ae_params,
        wppm_offs,
        wppm_kinds,
        wppm_params,
        wppm_cis,
        y_calc,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    )
    return True


def evaluate_reflection_basis_batch_native(
    *,
    phys: Any,
    x_eval: np.ndarray,
    items: Sequence[tuple[Any, ...]],
    em: Any,
    phase_ctx: Any,
    lam_ref: float,
    lh_ratios: Sequence[float],
    has_abs_edge: bool,
    abs_edge_params: np.ndarray,
) -> tuple[Any, ...] | None:
    """Evaluate collected unbuffered reflection basis slices via C++ OpenMP."""
    packed = _pack_unbuffered_batch(
        items,
        em=em,
        phase_ctx=phase_ctx,
        lam_ref=lam_ref,
        lh_ratios=lh_ratios,
        phys=phys,
        has_abs_edge=has_abs_edge,
        abs_edge_params=abs_edge_params,
    )
    if packed is None:
        return None
    (
        refl_idx_a,
        th2_0_a,
        th2_off_a,
        wt_a,
        pk_steps_a,
        loc_dxs_a,
        unb_a,
        rs_mm,
        rp_mm,
        lam_f,
        ymin_val,
        em_th2_a,
        em_w_a,
        em_lor_a,
        em_gauss_a,
        lh_a,
        em_lo_a,
        peak_kind_i,
        fpf,
        mav,
        nlgc,
        na,
        pt_params_a,
        pt_lor_a,
        pt_gauss_a,
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        has_ae,
        ae_params,
        wppm_offs,
        wppm_kinds,
        wppm_params,
        wppm_cis,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    ) = packed
    return phys.evaluate_reflection_basis_native(
        np.ascontiguousarray(x_eval, dtype=np.float64),
        refl_idx_a,
        th2_0_a,
        th2_off_a,
        wt_a,
        pk_steps_a,
        loc_dxs_a,
        unb_a,
        rs_mm,
        rp_mm,
        lam_f,
        ymin_val,
        em_th2_a,
        em_w_a,
        em_lor_a,
        em_gauss_a,
        lh_a,
        em_lo_a,
        peak_kind_i,
        fpf,
        mav,
        nlgc,
        na,
        pt_params_a,
        pt_lor_a,
        pt_gauss_a,
        op_offsets,
        op_kinds,
        op_f64,
        op_i32,
        shat_intervals,
        has_ae,
        ae_params,
        wppm_offs,
        wppm_kinds,
        wppm_params,
        wppm_cis,
        pre_kern_offs,
        pre_kern_weights,
        pre_kern_meta,
    )
