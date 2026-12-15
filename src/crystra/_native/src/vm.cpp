#include "vm.hpp"
#include "vm_internal.hpp"
#include "pocketfft_hdronly.h"

#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace newtopas_native {

namespace {

struct FreqGridKey {
    std::uint64_t dx_bits;
    std::size_t n_fft;
    bool operator==(const FreqGridKey& o) const noexcept {
        return dx_bits == o.dx_bits && n_fft == o.n_fft;
    }
};

struct FreqGridHash {
    std::size_t operator()(const FreqGridKey& k) const noexcept {
        return static_cast<std::size_t>(k.dx_bits * 0x9e3779b97f4a7c15ULL) ^ (k.n_fft * 0xbf58476d1ce4e5b9ULL);
    }
};

std::mutex fg_cache_mu;
std::unordered_map<FreqGridKey, std::shared_ptr<const std::vector<double>>, FreqGridHash> fg_global_cache;

void clear_vm_caches() {
    std::lock_guard<std::mutex> lk(fg_cache_mu);
    fg_global_cache.clear();
}

std::shared_ptr<VmProgram> make_vm_program(
    const NbArray1DConst<std::int32_t>& code_arr,
    const NbArray1DConst<double>& const_pool_arr,
    std::int32_t main_pc_start,
    std::int32_t main_pc_end,
    const std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t>>& preamble,
    const std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t>>& funcs,
    std::int32_t n_base_prms,
    std::int32_t n_total_prms,
    std::int32_t n_consts,
    std::int32_t n_locals,
    std::int32_t n_res_scalars,
    std::int32_t n_res_arrays,
    std::int32_t n_cbs,
    const NbArray1DConst<std::int32_t>& dep_active_arr
) {
    auto prog = std::make_shared<VmProgram>();
    const std::size_t n_code = code_arr.shape(0);
    if (n_code % 2 != 0) {
        throw std::invalid_argument("VmProgram code length must be even");
    }
    prog->code.assign(code_arr.data(), code_arr.data() + n_code);
    prog->const_pool.assign(const_pool_arr.data(), const_pool_arr.data() + const_pool_arr.shape(0));
    prog->main_pc_start = main_pc_start;
    prog->main_pc_end = main_pc_end;
    prog->preamble.reserve(preamble.size());
    for (const auto& t : preamble) {
        prog->preamble.push_back(PreambleOp{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
    }
    prog->funcs.reserve(funcs.size());
    for (const auto& t : funcs) {
        prog->funcs.push_back(FnMeta{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
    }
    if (n_base_prms < 0 || n_total_prms < n_base_prms || n_consts < 0 || n_locals < 0
        || n_res_scalars < 0 || n_res_arrays < 0 || n_cbs < 0) {
        throw std::invalid_argument("VmProgram negative size parameter");
    }
    prog->n_base_prms = n_base_prms;
    prog->n_total_prms = n_total_prms;
    prog->n_consts = n_consts;
    prog->n_locals = n_locals;
    prog->n_res_scalars = n_res_scalars;
    prog->n_res_arrays = n_res_arrays;
    prog->n_cbs = n_cbs;
    prog->has_callbacks = (n_cbs > 0);
    prog->dep_active_indices.assign(
        dep_active_arr.data(), dep_active_arr.data() + dep_active_arr.shape(0)
    );
    return prog;
}

nb::tuple eval_scalar(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    const std::vector<nb::object>& callbacks
) {
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars shorter than n_res_scalars");
    }
    if (static_cast<int>(callbacks.size()) < prog.n_cbs) {
        throw std::invalid_argument("callbacks shorter than n_cbs");
    }
    const double* base_ptr = base_prms_arr.data();
    const double* res_s_ptr = res_scalars_arr.data();
    const nb::object* cb_ptr = callbacks.empty() ? nullptr : callbacks.data();

    double out = 0.0;
    bool ok = false;
    {
        std::optional<nb::gil_scoped_release> rel;
        if (!prog.has_callbacks) {
            rel.emplace();
        }
        VmWorkspace<double> ws;
        ok = eval_program_single<double>(prog, base_ptr, -1, res_s_ptr, nullptr, 0, 0, cb_ptr, ws, out);
        ok = ok && std::isfinite(out);
    }
    return nb::make_tuple(ok, out);
}

bool eval_batch(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    const std::vector<NbArray1DConst<double>>& res_arrays,
    std::size_t n_pts,
    NbArray1DMut<double>& out_arr,
    const std::vector<nb::object>& callbacks
) {
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars shorter than n_res_scalars");
    }
    if (static_cast<int>(res_arrays.size()) < prog.n_res_arrays) {
        throw std::invalid_argument("res_arrays shorter than n_res_arrays");
    }
    if (out_arr.shape(0) < n_pts) {
        throw std::invalid_argument("out_arr shorter than n_pts");
    }
    if (static_cast<int>(callbacks.size()) < prog.n_cbs) {
        throw std::invalid_argument("callbacks shorter than n_cbs");
    }
    if (n_pts == 0) {
        return true;
    }

    thread_local std::vector<const double*> arr_ptrs;
    arr_ptrs.resize(res_arrays.size());
    for (std::size_t k = 0; k < res_arrays.size(); ++k) {
        if (res_arrays[k].shape(0) < n_pts) {
            throw std::invalid_argument("res_array length smaller than n_pts");
        }
        arr_ptrs[k] = res_arrays[k].data();
    }

    const double* base_ptr = base_prms_arr.data();
    const double* res_s_ptr = res_scalars_arr.data();
    const double* const* arr_ptr_data = arr_ptrs.empty() ? nullptr : arr_ptrs.data();
    double* dst = out_arr.data();
    const nb::object* cb_ptr = callbacks.empty() ? nullptr : callbacks.data();

    std::optional<nb::gil_scoped_release> rel;
    if (!prog.has_callbacks) {
        rel.emplace();
    }

    thread_local VmWorkspace<double> pre_ws;
    pre_ws.ad_singular = false;
    if (!eval_preamble<double>(prog, base_ptr, -1, res_s_ptr, cb_ptr, pre_ws)) {
        return false;
    }

    const std::vector<double>& pre_prms = pre_ws.prms;
    const std::vector<double>& pre_cnodes = pre_ws.cnodes;
    const std::size_t n_arrs = arr_ptrs.size();
    std::atomic<bool> all_ok{true};
#ifdef _OPENMP
    if (!prog.has_callbacks && n_pts >= 1024) {
        const int nthreads = clamp_threads();
#pragma omp parallel num_threads(nthreads)
        {
            VmWorkspace<double> ws;
            ws.prms = pre_prms;
            ws.cnodes = pre_cnodes;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_pts); ++i) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                double val = 0.0;
                const bool ok_i = exec_range<double>(
                    prog, prog.main_pc_start, prog.main_pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    res_s_ptr, arr_ptr_data, n_arrs, static_cast<std::size_t>(i),
                    cb_ptr, ws, val, prog.n_locals
                );
                if (!ok_i || !std::isfinite(val)) {
                    all_ok.store(false, std::memory_order_relaxed);
                } else {
                    dst[i] = val;
                }
            }
        }
        return all_ok.load(std::memory_order_relaxed);
    }
#endif
    for (std::size_t i = 0; i < n_pts; ++i) {
        double val = 0.0;
        const bool ok_i = exec_range<double>(
            prog, prog.main_pc_start, prog.main_pc_end,
            pre_ws.prms.data(), pre_ws.cnodes.data(),
            res_s_ptr, arr_ptr_data, arr_ptrs.size(), i,
            cb_ptr, pre_ws, val, prog.n_locals
        );
        if (!ok_i || !std::isfinite(val)) {
            return false;
        }
        dst[i] = val;
    }
    return true;
}

bool eval_batch_multi_rs(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray2DConst<double>& res_scalars_mat,
    const std::vector<NbArray1DConst<double>>& res_arrays,
    std::size_t n_pts,
    NbArray2DMut<double>& out_mat,
    const std::vector<nb::object>& callbacks
) {
    if (prog.has_callbacks || !callbacks.empty()) {
        return false;
    }
    const std::size_t n_rows = res_scalars_mat.shape(0);
    const std::size_t rs_stride = res_scalars_mat.shape(1);
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(rs_stride) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars_mat cols smaller than n_res_scalars");
    }
    if (static_cast<int>(res_arrays.size()) < prog.n_res_arrays) {
        throw std::invalid_argument("res_arrays shorter than n_res_arrays");
    }
    if (out_mat.shape(0) < n_rows || out_mat.shape(1) < n_pts) {
        throw std::invalid_argument("out_mat shape mismatch");
    }
    if (n_rows == 0 || n_pts == 0) {
        return true;
    }

    std::vector<const double*> arr_ptrs(res_arrays.size(), nullptr);
    for (std::size_t k = 0; k < res_arrays.size(); ++k) {
        if (res_arrays[k].shape(0) < n_pts) {
            throw std::invalid_argument("res_array length smaller than n_pts");
        }
        arr_ptrs[k] = res_arrays[k].data();
    }

    const double* base_ptr = base_prms_arr.data();
    const double* rs_mat_ptr = res_scalars_mat.data();
    const double* const* arr_ptr_data = arr_ptrs.empty() ? nullptr : arr_ptrs.data();
    double* dst_base = out_mat.data();
    const std::size_t out_stride = out_mat.shape(1);

    nb::gil_scoped_release release;
    const std::shared_ptr<const SlBatchPlan> sl_plan_ptr =
        (!prog.has_callbacks && n_pts >= 32)
        ? get_cached_sl_batch_plan(prog, arr_ptrs.size())
        : nullptr;
    const bool use_sl_plan = (sl_plan_ptr != nullptr);
    const SlBatchPlan* sl_plan = sl_plan_ptr.get();

    std::atomic<bool> all_ok{true};
    const int max_t = clamp_threads();
    if (n_rows < static_cast<std::size_t>(max_t) && n_pts >= 256 && max_t > 1) {
        for (std::size_t r = 0; r < n_rows; ++r) {
            if (!all_ok.load(std::memory_order_relaxed)) break;
            const double* row_rs = rs_mat_ptr + r * rs_stride;
            double* dst = dst_base + r * out_stride;
#ifdef _OPENMP
#pragma omp parallel num_threads(max_t)
#endif
            {
                VmWorkspace<double> ws;
                if (!eval_preamble<double>(prog, base_ptr, -1, row_rs, nullptr, ws)) {
                    all_ok.store(false, std::memory_order_relaxed);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (all_ok.load(std::memory_order_relaxed) && use_sl_plan) {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
                    const int nt = omp_get_num_threads();
#else
                    const int tid = 0;
                    const int nt = 1;
#endif
                    const std::size_t chunk_sz = ((n_pts + static_cast<std::size_t>(nt) - 1) / static_cast<std::size_t>(nt) + 15) & ~std::size_t(15);
                    const std::size_t beg = std::min(n_pts, static_cast<std::size_t>(tid) * chunk_sz);
                    const std::size_t end = std::min(n_pts, beg + chunk_sz);
                    if (end > beg) {
                        std::vector<const double*> sub_arrs(arr_ptrs.size(), nullptr);
                        for (std::size_t ak = 0; ak < arr_ptrs.size(); ++ak) sub_arrs[ak] = arr_ptrs[ak] + beg;
                        if (!exec_sl_batch_row(
                                prog, *sl_plan, ws.prms.data(), ws.cnodes.data(),
                                row_rs, sub_arrs.empty() ? nullptr : sub_arrs.data(),
                                end - beg, dst + beg)) {
                            all_ok.store(false, std::memory_order_relaxed);
                        }
                    }
                } else {
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
                    for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_pts); ++ii) {
                        if (!all_ok.load(std::memory_order_relaxed)) continue;
                        double val = 0.0;
                        const bool ok_i = exec_range<double>(
                            prog, prog.main_pc_start, prog.main_pc_end,
                            ws.prms.data(), ws.cnodes.data(),
                            row_rs, arr_ptr_data, arr_ptrs.size(), static_cast<std::size_t>(ii),
                            nullptr, ws, val, prog.n_locals
                        );
                        if (!ok_i || !std::isfinite(val)) {
                            all_ok.store(false, std::memory_order_relaxed);
                            continue;
                        }
                        dst[static_cast<std::size_t>(ii)] = val;
                    }
                }
            }
        }
        return all_ok.load(std::memory_order_relaxed);
    }

#ifdef _OPENMP
    const int nthreads = (n_rows >= 4) ? max_t : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
    {
        VmWorkspace<double> ws;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
            if (!all_ok.load(std::memory_order_relaxed)) continue;
            const double* row_rs = rs_mat_ptr + static_cast<std::size_t>(r) * rs_stride;
            if (!eval_preamble<double>(prog, base_ptr, -1, row_rs, nullptr, ws)) {
                all_ok.store(false, std::memory_order_relaxed);
                continue;
            }
            double* dst = dst_base + static_cast<std::size_t>(r) * out_stride;
            if (use_sl_plan) {
                if (!exec_sl_batch_row(
                        prog, *sl_plan, ws.prms.data(), ws.cnodes.data(),
                        row_rs, arr_ptr_data, n_pts, dst)) {
                    all_ok.store(false, std::memory_order_relaxed);
                }
                continue;
            }
            for (std::size_t i = 0; i < n_pts; ++i) {
                double val = 0.0;
                const bool ok_i = exec_range<double>(
                    prog, prog.main_pc_start, prog.main_pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    row_rs, arr_ptr_data, arr_ptrs.size(), i,
                    nullptr, ws, val, prog.n_locals
                );
                if (!ok_i || !std::isfinite(val)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    break;
                }
                dst[i] = val;
            }
        }
    }
    return all_ok.load(std::memory_order_relaxed);
}

nb::tuple eval_ud_kernels_batch_multi_rs(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray2DConst<double>& res_scalars_mat,
    const NbArray1DConst<double>& dx_arr,
    const NbArray1DConst<double>& lo_arr,
    const NbArray1DConst<double>& hi_arr,
    bool has_x_array
) {
    const std::size_t n_rows = res_scalars_mat.shape(0);
    const std::size_t rs_stride = res_scalars_mat.shape(1);
    if (prog.has_callbacks || prog.n_cbs > 0) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(rs_stride) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars_mat cols smaller than n_res_scalars");
    }
    const int req_arrs = has_x_array ? 1 : 0;
    if (prog.n_res_arrays > req_arrs) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    if (dx_arr.shape(0) != n_rows || lo_arr.shape(0) != n_rows || hi_arr.shape(0) != n_rows) {
        throw std::invalid_argument("eval_ud_kernels_batch_multi_rs array length mismatch");
    }
    if (n_rows == 0) {
        auto o0 = make_numpy_1d<std::int64_t>(1);
        o0.data()[0] = 0;
        return nb::make_tuple(true, o0, make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }

    const double* base_ptr = base_prms_arr.data();
    const double* rs_mat_ptr = res_scalars_mat.data();
    const double* dx_ptr = dx_arr.data();
    const double* lo_ptr = lo_arr.data();
    const double* hi_ptr = hi_arr.data();

    std::vector<std::vector<double>> row_weights(n_rows);
    std::vector<std::array<double, 3>> row_meta(n_rows);
    std::atomic<bool> all_ok{true};

    {
        nb::gil_scoped_release release;
#ifdef _OPENMP
        const int nthreads = (n_rows >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
        {
            VmWorkspace<double> ws;
            std::vector<double> x_pts;
            std::vector<double> f_pts;
            std::vector<double> vals;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                const std::size_t ur = static_cast<std::size_t>(r);
                const double dx_f = dx_ptr[ur];
                const double lo = lo_ptr[ur];
                const double hi = hi_ptr[ur];
                if (!std::isfinite(dx_f) || dx_f <= 0.0 || !std::isfinite(lo) || !std::isfinite(hi) || hi < lo) {
                    all_ok.store(false, std::memory_order_relaxed);
                    continue;
                }
                if (hi == lo) {
                    row_weights[ur].assign(1, 1.0);
                    row_meta[ur] = {0.0, 1.0, 1.0};
                    continue;
                }
                const double* row_rs = rs_mat_ptr + ur * rs_stride;
                if (!eval_preamble<double>(prog, base_ptr, -1, row_rs, nullptr, ws)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    continue;
                }

                const std::int64_t k_lo = static_cast<std::int64_t>(std::floor(lo / dx_f + 1e-12)) + 1;
                const std::int64_t k_hi = static_cast<std::int64_t>(std::ceil(hi / dx_f - 1e-12)) - 1;
                const std::int64_t n_int = (k_hi >= k_lo) ? (k_hi - k_lo + 1) : 0;
                if (n_int > 2000000) {
                    all_ok.store(false, std::memory_order_relaxed);
                    continue;
                }
                x_pts.clear();
                x_pts.reserve(static_cast<std::size_t>(n_int) + 2);
                x_pts.push_back(lo);
                for (std::int64_t kv = k_lo; kv <= k_hi; ++kv) {
                    x_pts.push_back(static_cast<double>(kv) * dx_f);
                }
                x_pts.push_back(hi);
                std::sort(x_pts.begin(), x_pts.end());
                x_pts.erase(std::unique(x_pts.begin(), x_pts.end()), x_pts.end());

                const std::size_t n_pts = x_pts.size();
                if (n_pts < 2) {
                    row_weights[ur].assign(1, 1.0);
                    row_meta[ur] = {0.0, 1.0, 1.0};
                    continue;
                }
                f_pts.resize(n_pts);
                const double* arr_p = has_x_array ? x_pts.data() : nullptr;
                const double* const* arr_ptr_data = has_x_array ? &arr_p : nullptr;
                const std::size_t n_arr_arg = has_x_array ? 1 : 0;
                bool pts_ok = true;
                for (std::size_t i = 0; i < n_pts; ++i) {
                    double val = 0.0;
                    const bool ok_i = exec_range<double>(
                        prog, prog.main_pc_start, prog.main_pc_end,
                        ws.prms.data(), ws.cnodes.data(),
                        row_rs, arr_ptr_data, n_arr_arg, i,
                        nullptr, ws, val, prog.n_locals
                    );
                    if (!ok_i || !std::isfinite(val)) {
                        pts_ok = false;
                        break;
                    }
                    f_pts[i] = val;
                }
                if (!pts_ok) {
                    all_ok.store(false, std::memory_order_relaxed);
                    continue;
                }

                const std::int64_t j_min = std::min<std::int64_t>(0, static_cast<std::int64_t>(std::floor(lo / dx_f + 1e-12)));
                const std::int64_t j_max = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::ceil(hi / dx_f - 1e-12)));
                const std::size_t n_vals = static_cast<std::size_t>(j_max - j_min + 1);
                vals.assign(n_vals, 0.0);
                const double inv_dx = 1.0 / dx_f;
                const double tol_seg = 1e-14 * dx_f;
                bool any_seg = false;
                for (std::size_t i = 0; i + 1 < n_pts; ++i) {
                    const double x0_i = x_pts[i];
                    const double x1_i = x_pts[i + 1];
                    const double sl_i = x1_i - x0_i;
                    if (!(sl_i > tol_seg)) continue;
                    any_seg = true;
                    const double f0_i = f_pts[i];
                    const double f1_i = f_pts[i + 1];
                    const std::int64_t m = static_cast<std::int64_t>(std::floor(0.5 * (x0_i + x1_i) * inv_dx));
                    const double s0 = (x0_i - static_cast<double>(m) * dx_f) * inv_dx;
                    const double s1 = (x1_i - static_cast<double>(m) * dx_f) * inv_dx;
                    const double ir = (sl_i * inv_dx) * ((f0_i * (2.0 * s0 + s1) + f1_i * (s0 + 2.0 * s1)) / 6.0);
                    const double il = (sl_i * inv_dx) * (0.5 * (f0_i + f1_i)) - ir;
                    const std::int64_t idx_l = m - j_min;
                    if (idx_l >= 0 && static_cast<std::size_t>(idx_l) < n_vals) {
                        vals[static_cast<std::size_t>(idx_l)] += il;
                    }
                    const std::int64_t idx_r = idx_l + 1;
                    if (idx_r >= 0 && static_cast<std::size_t>(idx_r) < n_vals) {
                        vals[static_cast<std::size_t>(idx_r)] += ir;
                    }
                }
                if (!any_seg) {
                    row_weights[ur].assign(1, 1.0);
                    row_meta[ur] = {0.0, 1.0, 1.0};
                    continue;
                }
                double v_sum = 0.0;
                for (std::size_t k = 0; k < n_vals; ++k) v_sum += vals[k];
                if (std::abs(v_sum) <= 1e-30) {
                    row_weights[ur].assign(1, 1.0);
                    row_meta[ur] = {0.0, 1.0, 1.0};
                    continue;
                }
                const double inv_vsum = 1.0 / v_sum;
                for (std::size_t k = 0; k < n_vals; ++k) vals[k] *= inv_vsum;
                row_weights[ur].swap(vals);
                row_meta[ur] = {static_cast<double>(-j_min), 1.0, 1.0};
            }
        }
    }

    if (!all_ok.load(std::memory_order_relaxed)) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    std::size_t tot_w = 0;
    for (std::size_t r = 0; r < n_rows; ++r) tot_w += row_weights[r].size();
    auto offs_out = make_numpy_1d<std::int64_t>(n_rows + 1);
    auto w_out = make_numpy_1d<double>(tot_w);
    auto meta_out = make_numpy_2d<double>(n_rows, 3);
    std::int64_t* op = offs_out.data();
    double* wp = w_out.data();
    double* mp = meta_out.data();
    std::size_t cur_off = 0;
    op[0] = 0;
    for (std::size_t r = 0; r < n_rows; ++r) {
        const auto& rw = row_weights[r];
        std::copy(rw.begin(), rw.end(), wp + cur_off);
        cur_off += rw.size();
        op[r + 1] = static_cast<std::int64_t>(cur_off);
        mp[r * 3 + 0] = row_meta[r][0];
        mp[r * 3 + 1] = row_meta[r][1];
        mp[r * 3 + 2] = row_meta[r][2];
    }
    return nb::make_tuple(true, offs_out, w_out, meta_out);
}

nb::tuple eval_ft_conv_kernels_packed_multi(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray2DConst<double>& res_scalars_mat,
    const NbArray1DConst<double>& dx_arr,
    const NbArray1DConst<double>& rng_arr,
    const NbArray1DConst<double>& min_arr,
    bool has_freq_array,
    bool normalize_dc
) {
    const std::size_t n_rows = res_scalars_mat.shape(0);
    const std::size_t rs_stride = res_scalars_mat.shape(1);
    if (prog.has_callbacks || prog.n_cbs > 0) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(rs_stride) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars_mat cols smaller than n_res_scalars");
    }
    const int req_arrs = has_freq_array ? 1 : 0;
    if (prog.n_res_arrays > req_arrs) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    if (dx_arr.shape(0) != n_rows || rng_arr.shape(0) != n_rows || min_arr.shape(0) != n_rows) {
        throw std::invalid_argument("eval_ft_conv_kernels_packed_multi array length mismatch");
    }
    if (n_rows == 0) {
        auto o0 = make_numpy_1d<std::int64_t>(1);
        o0.data()[0] = 0;
        return nb::make_tuple(true, o0, make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }

    const double* base_ptr = base_prms_arr.data();
    const double* rs_mat_ptr = res_scalars_mat.data();
    const double* dx_ptr = dx_arr.data();
    const double* rng_ptr = rng_arr.data();
    const double* min_ptr = min_arr.data();

    auto offs_out = make_numpy_1d<std::int64_t>(n_rows + 1);
    std::int64_t* offs_p = offs_out.data();
    offs_p[0] = 0;

    std::vector<std::int64_t> row_ch(n_rows, 0);
    std::vector<std::size_t> row_nfft(n_rows, 64);
    std::vector<std::size_t> row_freq_id(n_rows, 0);
    std::vector<std::shared_ptr<const std::vector<double>>> freq_grids;

    std::unordered_map<FreqGridKey, std::size_t, FreqGridHash> freq_map;
    freq_map.reserve(16);

    for (std::size_t r = 0; r < n_rows; ++r) {
        const double dx_r = dx_ptr[r];
        const double rng_r = rng_ptr[r];
        const double min_r = min_ptr[r];
        if (!std::isfinite(dx_r) || dx_r <= 0.0 || !std::isfinite(rng_r) || rng_r <= 0.0 || !std::isfinite(min_r)) {
            return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
        }
        const std::int64_t ch_r = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(rng_r / dx_r))) + 4;
        if (ch_r > 2000000) {
            return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
        }
        const std::int64_t min_n = std::max<std::int64_t>(64, 4 * ch_r + 1);
        std::size_t n_fft_r = 64;
        while (static_cast<std::int64_t>(n_fft_r) < min_n) {
            n_fft_r <<= 1;
        }
        row_ch[r] = ch_r;
        row_nfft[r] = n_fft_r;
        offs_p[r + 1] = offs_p[r] + (2 * ch_r + 1);

        if (has_freq_array) {
            std::uint64_t dx_bits = 0;
            std::memcpy(&dx_bits, &dx_r, sizeof(dx_bits));
            const FreqGridKey fk{dx_bits, n_fft_r};
            auto it = freq_map.find(fk);
            if (it == freq_map.end()) {
                std::shared_ptr<const std::vector<double>> fg_sp;
                {
                    std::lock_guard<std::mutex> lk(fg_cache_mu);
                    auto git = fg_global_cache.find(fk);
                    if (git != fg_global_cache.end()) {
                        fg_sp = git->second;
                    } else {
                        const std::size_t n_pts = n_fft_r / 2;
                        auto vec_ptr = std::make_shared<std::vector<double>>(n_pts);
                        const double df = 1.0 / (static_cast<double>(n_fft_r) * (0.5 * dx_r));
                        double* fg_d = vec_ptr->data();
                        for (std::size_t k = 0; k < n_pts; ++k) {
                            fg_d[k] = static_cast<double>(k) * df;
                        }
                        fg_sp = std::move(vec_ptr);
                        if (fg_global_cache.size() >= 64) {
                            fg_global_cache.clear();
                        }
                        fg_global_cache.emplace(fk, fg_sp);
                    }
                }
                const std::size_t fid = freq_grids.size();
                freq_map.emplace(fk, fid);
                freq_grids.push_back(std::move(fg_sp));
                row_freq_id[r] = fid;
            } else {
                row_freq_id[r] = it->second;
            }
        }
    }

    const std::size_t total_w = static_cast<std::size_t>(offs_p[n_rows]);
    auto weights_out = make_numpy_1d<double>(total_w);
    auto meta_out = make_numpy_2d<double>(n_rows, 3);
    double* w_dst_base = weights_out.data();
    double* meta_p = meta_out.data();

    std::atomic<bool> all_ok{true};
    {
        nb::gil_scoped_release release;
        const std::shared_ptr<const SlBatchPlan> sl_plan_ptr =
            get_cached_sl_batch_plan(prog, static_cast<std::size_t>(req_arrs));
        const bool use_sl_plan = (sl_plan_ptr != nullptr);
        const SlBatchPlan* sl_plan = sl_plan_ptr.get();

#ifdef _OPENMP
        const int nthreads = (n_rows >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
        {
            VmWorkspace<double> ws;
            std::vector<double> re_buf;
            std::vector<std::complex<double>> spec_half;
            std::vector<double> k_raw_half;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                const std::size_t ur = static_cast<std::size_t>(r);
                const double* row_rs = rs_mat_ptr + ur * rs_stride;
                if (!eval_preamble<double>(prog, base_ptr, -1, row_rs, nullptr, ws)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    continue;
                }

                const std::size_t n_fft = row_nfft[ur];
                const std::size_t n_pts = n_fft / 2;  // = n_half_fft
                const std::size_t n_quarter = n_fft / 4;
                re_buf.resize(n_pts);

                const double* freq_p = has_freq_array ? freq_grids[row_freq_id[ur]]->data() : nullptr;
                const double* const* arr_ptr_data = has_freq_array ? &freq_p : nullptr;
                if (use_sl_plan) {
                    if (!exec_sl_batch_row(
                            prog, *sl_plan, ws.prms.data(), ws.cnodes.data(),
                            row_rs, arr_ptr_data, n_pts, re_buf.data())) {
                        all_ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                } else {
                    bool row_ok = true;
                    for (std::size_t k = 0; k < n_pts; ++k) {
                        double val = 0.0;
                        const bool ok_k = exec_range<double>(
                            prog, prog.main_pc_start, prog.main_pc_end,
                            ws.prms.data(), ws.cnodes.data(),
                            row_rs, arr_ptr_data, static_cast<std::size_t>(req_arrs), k,
                            nullptr, ws, val, prog.n_locals
                        );
                        if (!ok_k || !std::isfinite(val)) {
                            row_ok = false;
                            break;
                        }
                        re_buf[k] = val;
                    }
                    if (!row_ok) {
                        all_ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                }

                const std::int64_t ch_r = row_ch[ur];
                const std::size_t out_n_r = static_cast<std::size_t>(2 * ch_r + 1);
                const double ft_min = min_ptr[ur];
                const double dc_r = re_buf[0];
                const double inv_dc = (normalize_dc && std::abs(dc_r) > 1e-30) ? (1.0 / dc_r) : 1.0;

                spec_half.resize(n_quarter + 1);
                k_raw_half.resize(n_pts);

                double v0 = re_buf[0] * inv_dc;
                if (ft_min > 0.0 && v0 < ft_min) v0 = 0.0;
                spec_half[0] = std::complex<double>(0.5 * v0, 0.0);
                for (std::size_t k = 1; k < n_quarter; ++k) {
                    double va = re_buf[k] * inv_dc;
                    if (ft_min > 0.0 && va < ft_min) va = 0.0;
                    double vb = re_buf[n_pts - k] * inv_dc;
                    if (ft_min > 0.0 && vb < ft_min) vb = 0.0;
                    spec_half[k] = std::complex<double>(0.5 * (va + vb), 0.0);
                }
                double vm = re_buf[n_quarter] * inv_dc;
                if (ft_min > 0.0 && vm < ft_min) vm = 0.0;
                spec_half[n_quarter] = std::complex<double>(vm, 0.0);

                pocketfft::irfft_1d(spec_half.data(), n_pts, k_raw_half.data());

                double* w_dst = w_dst_base + offs_p[ur];
                const std::size_t mask_half = n_pts - 1;
                double c_sum = 0.0;
                for (std::int64_t j = -ch_r; j <= ch_r; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(j) & mask_half;
                    const double val = k_raw_half[idx];
                    w_dst[static_cast<std::size_t>(j + ch_r)] = val;
                    c_sum += val;
                }
                if (std::abs(c_sum) > 1e-30) {
                    const double inv = 1.0 / c_sum;
                    for (std::size_t q = 0; q < out_n_r; ++q) w_dst[q] *= inv;
                    meta_p[ur * 3 + 0] = static_cast<double>(ch_r);
                } else {
                    w_dst[0] = 1.0;
                    for (std::size_t q = 1; q < out_n_r; ++q) w_dst[q] = 0.0;
                    meta_p[ur * 3 + 0] = 0.0;
                }
                meta_p[ur * 3 + 1] = 1.0;
                meta_p[ur * 3 + 2] = 1.0;
            }
        }
    }

    if (!all_ok.load(std::memory_order_relaxed)) {
        return nb::make_tuple(false, make_numpy_1d<std::int64_t>(0), make_numpy_1d<double>(0), make_numpy_2d<double>(0, 3));
    }
    return nb::make_tuple(true, offs_out, weights_out, meta_out);
}

bool eval_terms_batch(
    const std::vector<std::shared_ptr<VmProgram>>& progs,
    const NbArray1DConst<double>& base_prms_arr,
    const std::vector<NbArray1DConst<double>>& res_scalars_list,
    NbArray1DMut<double>& out_arr
) {
    const std::size_t n_terms = progs.size();
    if (res_scalars_list.size() != n_terms || out_arr.shape(0) < n_terms) {
        throw std::invalid_argument("eval_terms_batch argument size mismatch");
    }
    const double* base_ptr = base_prms_arr.data();
    double* dst = out_arr.data();
    std::vector<const double*> rs_ptrs(n_terms, nullptr);
    for (std::size_t t = 0; t < n_terms; ++t) {
        if (!progs[t] || progs[t]->has_callbacks) {
            return false;
        }
        if (static_cast<int>(base_prms_arr.shape(0)) < progs[t]->n_base_prms) {
            throw std::invalid_argument("base_prms shorter than term n_base_prms");
        }
        if (static_cast<int>(res_scalars_list[t].shape(0)) < progs[t]->n_res_scalars) {
            throw std::invalid_argument("term res_scalars shorter than n_res_scalars");
        }
        rs_ptrs[t] = res_scalars_list[t].data();
    }

    nb::gil_scoped_release release;
    const int nthreads = (n_terms >= 16) ? clamp_threads() : 1;
    if (nthreads <= 1) {
        VmWorkspace<double> ws;
        for (std::size_t t = 0; t < n_terms; ++t) {
            double val = 0.0;
            if (!eval_program_single<double>(
                    *progs[t], base_ptr, -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws, val)
                || !std::isfinite(val)) {
                return false;
            }
            dst[t] = val;
        }
        return true;
    }

    std::atomic<bool> ok_all{true};
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        VmWorkspace<double> ws;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (std::int64_t ti = 0; ti < static_cast<std::int64_t>(n_terms); ++ti) {
            if (!ok_all.load(std::memory_order_relaxed)) {
                continue;
            }
            const std::size_t t = static_cast<std::size_t>(ti);
            double val = 0.0;
            if (!eval_program_single<double>(
                    *progs[t], base_ptr, -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws, val)
                || !std::isfinite(val)) {
                ok_all.store(false, std::memory_order_relaxed);
                continue;
            }
            dst[t] = val;
        }
    }
    return ok_all.load(std::memory_order_relaxed);
}

bool eval_terms_shared(
    const VmProgram& prog,
    const NbArray1DConst<std::int32_t>& pc_starts_arr,
    const NbArray1DConst<std::int32_t>& pc_ends_arr,
    const NbArray1DConst<std::int32_t>& max_locs_arr,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    NbArray1DMut<double>& out_arr
) {
    const std::size_t n_terms = pc_starts_arr.shape(0);
    if (pc_ends_arr.shape(0) != n_terms || max_locs_arr.shape(0) != n_terms || out_arr.shape(0) < n_terms) {
        throw std::invalid_argument("eval_terms_shared shape mismatch");
    }
    if (prog.has_callbacks) return false;
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms
        || static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("eval_terms_shared input buffer too small");
    }
    if (n_terms == 0) return true;

    const std::int32_t* pc_s = pc_starts_arr.data();
    const std::int32_t* pc_e = pc_ends_arr.data();
    const std::int32_t* mloc = max_locs_arr.data();
    const double* base_ptr = base_prms_arr.data();
    const double* rs_ptr = res_scalars_arr.data();
    double* dst = out_arr.data();

    nb::gil_scoped_release release;
    VmWorkspace<double> ws;
    if (!eval_preamble<double>(prog, base_ptr, -1, rs_ptr, nullptr, ws)) {
        return false;
    }
    for (std::size_t t = 0; t < n_terms; ++t) {
        double val = 0.0;
        if (!exec_range<double>(
                prog, pc_s[t], pc_e[t],
                ws.prms.data(), ws.cnodes.data(),
                rs_ptr, nullptr, 0, 0, nullptr, ws, val, mloc[t])
            || !std::isfinite(val)) {
            return false;
        }
        dst[t] = val;
    }
    return true;
}

bool eval_dual_terms_shared(
    const VmProgram& prog,
    const NbArray1DConst<std::int32_t>& pc_starts_arr,
    const NbArray1DConst<std::int32_t>& pc_ends_arr,
    const NbArray1DConst<std::int32_t>& max_locs_arr,
    const NbArray1DConst<double>& base_prms_arr,
    int seed_base_slot,
    const NbArray1DConst<std::int32_t>& term_indices_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    NbArray1DMut<double>& out_dx_arr,
    NbArray1DMut<std::int8_t>& out_ok_arr
) {
    const std::size_t n_terms = pc_starts_arr.shape(0);
    const std::size_t n_sub = term_indices_arr.shape(0);
    if (pc_ends_arr.shape(0) != n_terms || max_locs_arr.shape(0) != n_terms
        || out_dx_arr.shape(0) < n_sub || out_ok_arr.shape(0) < n_sub) {
        throw std::invalid_argument("eval_dual_terms_shared shape mismatch");
    }
    if (prog.has_callbacks) return false;
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms
        || static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("eval_dual_terms_shared input buffer too small");
    }
    if (n_sub == 0) return true;

    const std::int32_t* pc_s = pc_starts_arr.data();
    const std::int32_t* pc_e = pc_ends_arr.data();
    const std::int32_t* mloc = max_locs_arr.data();
    const std::int32_t* tidx = term_indices_arr.data();
    const double* base_ptr = base_prms_arr.data();
    const double* rs_ptr = res_scalars_arr.data();
    double* dst_dx = out_dx_arr.data();
    std::int8_t* dst_ok = out_ok_arr.data();

    nb::gil_scoped_release release;
    VmWorkspace<Dual> ws;
    ws.ad_singular = false;
    if (!eval_preamble<Dual>(prog, base_ptr, seed_base_slot, rs_ptr, nullptr, ws)) {
        return false;
    }
    const bool pre_sing = ws.ad_singular;
    for (std::size_t k = 0; k < n_sub; ++k) {
        const std::size_t t = static_cast<std::size_t>(tidx[k]);
        if (t >= n_terms) {
            dst_dx[k] = 0.0;
            dst_ok[k] = 0;
            continue;
        }
        ws.ad_singular = pre_sing;
        Dual out{};
        const bool ok_t = exec_range<Dual>(
            prog, pc_s[t], pc_e[t],
            ws.prms.data(), ws.cnodes.data(),
            rs_ptr, nullptr, 0, 0, nullptr, ws, out, mloc[t]);
        if (ok_t && !ws.ad_singular && std::isfinite(out.val) && std::isfinite(out.dx)) {
            dst_dx[k] = out.dx;
            dst_ok[k] = 1;
        } else {
            dst_dx[k] = 0.0;
            dst_ok[k] = 0;
        }
    }
    return true;
}

bool eval_dual_terms_shared_multi(
    const VmProgram& prog,
    const NbArray1DConst<std::int32_t>& pc_starts_arr,
    const NbArray1DConst<std::int32_t>& pc_ends_arr,
    const NbArray1DConst<std::int32_t>& max_locs_arr,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<std::int32_t>& seed_slots_arr,
    const NbArray1DConst<std::int32_t>& term_offs_arr,
    const NbArray1DConst<std::int32_t>& flat_term_indices_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    NbArray1DMut<double>& out_dx_arr,
    NbArray1DMut<std::int8_t>& out_ok_arr,
    NbArray1DMut<std::int8_t>& seed_ok_arr
) {
    const std::size_t n_terms = pc_starts_arr.shape(0);
    const std::size_t n_seeds = seed_slots_arr.shape(0);
    const std::size_t n_flat = flat_term_indices_arr.shape(0);
    if (pc_ends_arr.shape(0) != n_terms || max_locs_arr.shape(0) != n_terms
        || term_offs_arr.shape(0) != n_seeds + 1
        || out_dx_arr.shape(0) < n_flat || out_ok_arr.shape(0) < n_flat
        || seed_ok_arr.shape(0) < n_seeds) {
        throw std::invalid_argument("eval_dual_terms_shared_multi shape mismatch");
    }
    if (prog.has_callbacks) return false;
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms
        || static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("eval_dual_terms_shared_multi input buffer too small");
    }
    if (n_seeds == 0) return true;

    const std::int32_t* pc_s = pc_starts_arr.data();
    const std::int32_t* pc_e = pc_ends_arr.data();
    const std::int32_t* mloc = max_locs_arr.data();
    const std::int32_t* seeds = seed_slots_arr.data();
    const std::int32_t* toffs = term_offs_arr.data();
    const std::int32_t* tidx = flat_term_indices_arr.data();
    const double* base_ptr = base_prms_arr.data();
    const double* rs_ptr = res_scalars_arr.data();
    double* dst_dx = out_dx_arr.data();
    std::int8_t* dst_ok = out_ok_arr.data();
    std::int8_t* dst_seed_ok = seed_ok_arr.data();

    nb::gil_scoped_release release;
    VmWorkspace<Dual> ws;
    for (std::size_t si = 0; si < n_seeds; ++si) {
        const std::int32_t lo = toffs[si];
        const std::int32_t hi = toffs[si + 1];
        ws.ad_singular = false;
        if (!eval_preamble<Dual>(prog, base_ptr, seeds[si], rs_ptr, nullptr, ws)) {
            dst_seed_ok[si] = 0;
            for (std::int32_t k = lo; k < hi; ++k) {
                dst_dx[k] = 0.0;
                dst_ok[k] = 0;
            }
            continue;
        }
        dst_seed_ok[si] = 1;
        const bool pre_sing = ws.ad_singular;
        for (std::int32_t k = lo; k < hi; ++k) {
            const std::size_t t = static_cast<std::size_t>(tidx[k]);
            if (t >= n_terms) {
                dst_dx[k] = 0.0;
                dst_ok[k] = 0;
                continue;
            }
            ws.ad_singular = pre_sing;
            Dual out{};
            const bool ok_t = exec_range<Dual>(
                prog, pc_s[t], pc_e[t],
                ws.prms.data(), ws.cnodes.data(),
                rs_ptr, nullptr, 0, 0, nullptr, ws, out, mloc[t]);
            if (ok_t && !ws.ad_singular && std::isfinite(out.val) && std::isfinite(out.dx)) {
                dst_dx[k] = out.dx;
                dst_ok[k] = 1;
            } else {
                dst_dx[k] = 0.0;
                dst_ok[k] = 0;
            }
        }
    }
    return true;
}

bool eval_terms_dual_batch(
    const std::vector<std::shared_ptr<VmProgram>>& progs,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<std::int32_t>& active_to_base_slot_arr,
    const std::vector<NbArray1DConst<double>>& res_scalars_list,
    const NbArray1DConst<std::int32_t>& term_kinds_arr,
    const NbArray1DConst<double>& theta_arr,
    const NbArray1DConst<double>& rest_h_arr,
    const NbArray1DConst<double>& rest_min_arr,
    const NbArray1DConst<double>& rest_max_arr,
    const NbArray1DConst<double>& pen_h_arr,
    bool compute_rest_jac,
    bool compute_pen_derivs,
    NbArray1DMut<double>& pen_vals_out,
    NbArray1DMut<double>& rest_vals_out,
    NbArray1DMut<double>& rest_jac_out,
    NbArray1DMut<double>& grad_p_out,
    NbArray1DMut<double>& hess_diag_out
) {
    const std::size_t n_terms = progs.size();
    const std::size_t p_cnt = theta_arr.shape(0);
    if (res_scalars_list.size() != n_terms || term_kinds_arr.shape(0) != n_terms) {
        throw std::invalid_argument("eval_terms_dual_batch term count mismatch");
    }
    if (active_to_base_slot_arr.shape(0) != p_cnt
        || rest_h_arr.shape(0) != p_cnt
        || rest_min_arr.shape(0) != p_cnt
        || rest_max_arr.shape(0) != p_cnt
        || pen_h_arr.shape(0) != p_cnt) {
        throw std::invalid_argument("eval_terms_dual_batch param count mismatch");
    }

    std::size_t n_pen = 0;
    std::size_t n_rest = 0;
    const std::int32_t* kinds = term_kinds_arr.data();
    std::vector<const double*> rs_ptrs(n_terms, nullptr);
    for (std::size_t t = 0; t < n_terms; ++t) {
        if (!progs[t] || progs[t]->has_callbacks) {
            return false;
        }
        if (static_cast<int>(base_prms_arr.shape(0)) < progs[t]->n_base_prms) {
            throw std::invalid_argument("base_prms shorter than term n_base_prms");
        }
        if (static_cast<int>(res_scalars_list[t].shape(0)) < progs[t]->n_res_scalars) {
            throw std::invalid_argument("term res_scalars shorter than n_res_scalars");
        }
        rs_ptrs[t] = res_scalars_list[t].data();
        if (kinds[t] == 0) ++n_pen;
        else ++n_rest;
    }

    if (pen_vals_out.shape(0) < n_pen || rest_vals_out.shape(0) < n_rest) {
        throw std::invalid_argument("output array too small");
    }
    if (compute_rest_jac && rest_jac_out.shape(0) < n_rest * p_cnt) {
        throw std::invalid_argument("rest_jac_out too small");
    }
    if (compute_pen_derivs && (grad_p_out.shape(0) < p_cnt || hess_diag_out.shape(0) < p_cnt)) {
        throw std::invalid_argument("grad_p_out/hess_diag_out too small");
    }

    const std::int32_t* act_to_slot = active_to_base_slot_arr.data();
    const double* theta = theta_arr.data();
    const double* rest_h = rest_h_arr.data();
    const double* rest_min = rest_min_arr.data();
    const double* rest_max = rest_max_arr.data();
    const double* pen_h = pen_h_arr.data();

    std::vector<double> work_base(
        base_prms_arr.data(), base_prms_arr.data() + base_prms_arr.shape(0)
    );
    double* pen_vals = pen_vals_out.data();
    double* rest_vals = rest_vals_out.data();
    double* rest_jac = rest_jac_out.data();
    double* grad_p = grad_p_out.data();
    double* hess_diag = hess_diag_out.data();

    nb::gil_scoped_release release;

    if (compute_rest_jac && n_rest > 0 && p_cnt > 0) {
        std::fill_n(rest_jac, n_rest * p_cnt, 0.0);
    }
    if (compute_pen_derivs && p_cnt > 0) {
        std::fill_n(grad_p, p_cnt, 0.0);
        std::fill_n(hess_diag, p_cnt, 0.0);
    }

    std::vector<double> term_val(n_terms, 0.0);
    std::vector<std::size_t> term_row(n_terms, 0);
    std::vector<std::vector<std::size_t>> pen_terms_by_j(compute_pen_derivs ? p_cnt : 0);

    const int nthreads = (n_terms >= 16) ? clamp_threads() : 1;
    if (nthreads <= 1) {
        VmWorkspace<double> ws_p;
        for (std::size_t t = 0; t < n_terms; ++t) {
            double v0 = 0.0;
            if (!eval_program_single<double>(
                    *progs[t], work_base.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p, v0)
                || !std::isfinite(v0)) {
                return false;
            }
            term_val[t] = v0;
        }
    } else {
        std::atomic<bool> ok_val{true};
        const double* base_ro = work_base.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            VmWorkspace<double> ws_p;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (std::int64_t ti = 0; ti < static_cast<std::int64_t>(n_terms); ++ti) {
                if (!ok_val.load(std::memory_order_relaxed)) {
                    continue;
                }
                const std::size_t t = static_cast<std::size_t>(ti);
                double v0 = 0.0;
                if (!eval_program_single<double>(
                        *progs[t], base_ro, -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p, v0)
                    || !std::isfinite(v0)) {
                    ok_val.store(false, std::memory_order_relaxed);
                    continue;
                }
                term_val[t] = v0;
            }
        }
        if (!ok_val.load(std::memory_order_relaxed)) {
            return false;
        }
    }

    std::size_t pen_idx = 0;
    std::size_t rest_idx = 0;
    for (std::size_t t = 0; t < n_terms; ++t) {
        const double v0 = term_val[t];
        if (kinds[t] == 0) {
            term_row[t] = pen_idx;
            pen_vals[pen_idx++] = v0;
            if (compute_pen_derivs) {
                for (std::int32_t j : progs[t]->dep_active_indices) {
                    if (j >= 0 && static_cast<std::size_t>(j) < p_cnt) {
                        pen_terms_by_j[static_cast<std::size_t>(j)].push_back(t);
                    }
                }
            }
        } else {
            term_row[t] = rest_idx;
            rest_vals[rest_idx++] = v0;
        }
    }

    auto fd_restraint_col_local = [&](
        std::vector<double>& wb_loc,
        VmWorkspace<double>& ws_loc,
        std::size_t t,
        std::int32_t j,
        std::int32_t bslot,
        double& deriv_out
    ) -> bool {
        const double th_j = theta[j];
        const double h = rest_h[j];
        const double emin = rest_min[j];
        const double emax = rest_max[j];
        const double avail_lo = std::isfinite(emin) ? (th_j - emin) : std::numeric_limits<double>::infinity();
        const double avail_hi = std::isfinite(emax) ? (emax - th_j) : std::numeric_limits<double>::infinity();
        const double orig_slot = wb_loc[static_cast<std::size_t>(bslot)];
        bool ok = false;
        if (h <= avail_lo && h <= avail_hi) {
            double vp = 0.0, vm = 0.0;
            wb_loc[static_cast<std::size_t>(bslot)] = th_j + h;
            const bool okp = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vp);
            wb_loc[static_cast<std::size_t>(bslot)] = th_j - h;
            const bool okm = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vm);
            if (okp && okm && std::isfinite(vp) && std::isfinite(vm)) {
                deriv_out = (vp - vm) / (2.0 * h);
                ok = true;
            }
        } else if (avail_lo >= 1e-12 && avail_hi >= 1e-12) {
            const double h_sym = std::min({h, 0.5 * avail_lo, 0.5 * avail_hi});
            double vp = 0.0, vm = 0.0;
            wb_loc[static_cast<std::size_t>(bslot)] = th_j + h_sym;
            const bool okp = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vp);
            wb_loc[static_cast<std::size_t>(bslot)] = th_j - h_sym;
            const bool okm = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vm);
            if (okp && okm && std::isfinite(vp) && std::isfinite(vm)) {
                deriv_out = (vp - vm) / (2.0 * h_sym);
                ok = true;
            }
        } else if (avail_hi >= 1e-12) {
            const double step = std::min(h, 0.5 * avail_hi);
            double vp = 0.0;
            wb_loc[static_cast<std::size_t>(bslot)] = th_j + step;
            const bool okp = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vp);
            if (okp && std::isfinite(vp)) {
                deriv_out = (vp - term_val[t]) / step;
                ok = true;
            }
        } else if (avail_lo >= 1e-12) {
            const double step = std::min(h, 0.5 * avail_lo);
            double vm = 0.0;
            wb_loc[static_cast<std::size_t>(bslot)] = th_j - step;
            const bool okm = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_loc, vm);
            if (okm && std::isfinite(vm)) {
                deriv_out = (term_val[t] - vm) / step;
                ok = true;
            }
        } else {
            deriv_out = 0.0;
            ok = true;
        }
        wb_loc[static_cast<std::size_t>(bslot)] = orig_slot;
        return ok;
    };

    // AD first derivatives for restraints & penalties
    if (compute_rest_jac || compute_pen_derivs) {
        std::atomic<bool> ok_ad{true};
        std::vector<std::vector<double>> grad_locals(
            compute_pen_derivs ? static_cast<std::size_t>(nthreads) : 0,
            std::vector<double>(compute_pen_derivs ? p_cnt : 0, 0.0)
        );
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::vector<double> wb_loc = work_base;
            VmWorkspace<double> ws_p_loc;
            VmWorkspace<Dual> ws_d_loc;
            RevWorkspace ws_rev_loc;
            double* grad_loc = compute_pen_derivs ? grad_locals[static_cast<std::size_t>(tid)].data() : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (std::int64_t ti = 0; ti < static_cast<std::int64_t>(n_terms); ++ti) {
                if (!ok_ad.load(std::memory_order_relaxed)) {
                    continue;
                }
                const std::size_t t = static_cast<std::size_t>(ti);
                const bool is_pen = (kinds[t] == 0);
                if ((is_pen && !compute_pen_derivs) || (!is_pen && !compute_rest_jac)) {
                    continue;
                }
                const std::size_t row = term_row[t];
                if (progs[t]->dep_active_indices.size() >= 4) {
                    double rev_val = 0.0;
                    if (eval_program_reverse_ad(*progs[t], wb_loc.data(), rs_ptrs[t], ws_rev_loc, rev_val)) {
                        for (std::int32_t j : progs[t]->dep_active_indices) {
                            if (j < 0 || static_cast<std::size_t>(j) >= p_cnt) continue;
                            const std::int32_t bslot = act_to_slot[j];
                            if (bslot < 0 || bslot >= progs[t]->n_base_prms) continue;
                            const double deriv = ws_rev_loc.adj[static_cast<std::size_t>(bslot)];
                            if (is_pen) {
                                grad_loc[j] += deriv;
                            } else {
                                rest_jac[row * p_cnt + static_cast<std::size_t>(j)] = deriv;
                            }
                        }
                        continue;
                    }
                }
                for (std::int32_t j : progs[t]->dep_active_indices) {
                    if (j < 0 || static_cast<std::size_t>(j) >= p_cnt) continue;
                    const std::int32_t bslot = act_to_slot[j];
                    if (bslot < 0 || bslot >= progs[t]->n_base_prms) continue;

                    Dual d_res{};
                    const bool ok_d = eval_program_single<Dual>(
                        *progs[t], wb_loc.data(), bslot, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_d_loc, d_res
                    );
                    double deriv = 0.0;
                    if (ok_d && std::isfinite(d_res.dx)) {
                        deriv = d_res.dx;
                    } else if (ws_d_loc.ad_singular) {
                        if (is_pen) {
                            const double h = pen_h[j];
                            const double orig_slot = wb_loc[static_cast<std::size_t>(bslot)];
                            double vp = 0.0, vm = 0.0;
                            wb_loc[static_cast<std::size_t>(bslot)] = theta[j] + h;
                            const bool okp = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p_loc, vp);
                            wb_loc[static_cast<std::size_t>(bslot)] = theta[j] - h;
                            const bool okm = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p_loc, vm);
                            wb_loc[static_cast<std::size_t>(bslot)] = orig_slot;
                            if (!okp || !okm || !std::isfinite(vp) || !std::isfinite(vm)) {
                                ok_ad.store(false, std::memory_order_relaxed);
                                break;
                            }
                            deriv = (vp - vm) / (2.0 * h);
                        } else {
                            if (!fd_restraint_col_local(wb_loc, ws_p_loc, t, j, bslot, deriv)) {
                                ok_ad.store(false, std::memory_order_relaxed);
                                break;
                            }
                        }
                    } else {
                        ok_ad.store(false, std::memory_order_relaxed);
                        break;
                    }
                    if (is_pen) {
                        grad_loc[j] += deriv;
                    } else {
                        rest_jac[row * p_cnt + static_cast<std::size_t>(j)] = deriv;
                    }
                }
            }
        }
        if (!ok_ad.load(std::memory_order_relaxed)) {
            return false;
        }
        if (compute_pen_derivs && p_cnt > 0) {
            for (int tid = 0; tid < nthreads; ++tid) {
                const double* gl = grad_locals[static_cast<std::size_t>(tid)].data();
                for (std::size_t j = 0; j < p_cnt; ++j) {
                    grad_p[j] += gl[j];
                }
            }
        }
    }

    // Central FD diagonal Hessian for penalties (only over dependent parameters)
    if (compute_pen_derivs && n_pen > 0 && p_cnt > 0) {
        const int hthreads = (p_cnt >= 8) ? clamp_threads() : 1;
        std::atomic<bool> ok_hess{true};
#ifdef _OPENMP
#pragma omp parallel num_threads(hthreads) if (hthreads > 1)
#endif
        {
            std::vector<double> wb_loc = work_base;
            VmWorkspace<double> ws_p_loc;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 2)
#endif
            for (std::int64_t ji = 0; ji < static_cast<std::int64_t>(p_cnt); ++ji) {
                if (!ok_hess.load(std::memory_order_relaxed)) {
                    continue;
                }
                const std::size_t j = static_cast<std::size_t>(ji);
                const auto& dep_terms = pen_terms_by_j[j];
                if (dep_terms.empty()) continue;
                const std::int32_t bslot = act_to_slot[j];
                if (bslot < 0) continue;
                const double h = pen_h[j];
                const double orig_slot = wb_loc[static_cast<std::size_t>(bslot)];
                double p0 = 0.0, pp = 0.0, pm = 0.0;
                for (std::size_t t : dep_terms) {
                    p0 += term_val[t];
                    double vp = 0.0, vm = 0.0;
                    wb_loc[static_cast<std::size_t>(bslot)] = theta[j] + h;
                    const bool okp = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p_loc, vp);
                    wb_loc[static_cast<std::size_t>(bslot)] = theta[j] - h;
                    const bool okm = eval_program_single<double>(*progs[t], wb_loc.data(), -1, rs_ptrs[t], nullptr, 0, 0, nullptr, ws_p_loc, vm);
                    if (!okp || !okm || !std::isfinite(vp) || !std::isfinite(vm)) {
                        ok_hess.store(false, std::memory_order_relaxed);
                        break;
                    }
                    pp += vp;
                    pm += vm;
                }
                wb_loc[static_cast<std::size_t>(bslot)] = orig_slot;
                if (ok_hess.load(std::memory_order_relaxed)) {
                    hess_diag[j] = std::max(0.0, (pp - 2.0 * p0 + pm) / (h * h));
                }
            }
        }
        if (!ok_hess.load(std::memory_order_relaxed)) {
            return false;
        }
    }

    return true;
}

nb::tuple eval_dual_scalar(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    int seed_base_slot,
    const NbArray1DConst<double>& res_scalars_arr
) {
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars shorter than n_res_scalars");
    }
    if (prog.has_callbacks) {
        return nb::make_tuple(false, 0.0, 0.0, true);
    }
    const double* base_ptr = base_prms_arr.data();
    const double* res_s_ptr = res_scalars_arr.data();

    Dual out{};
    bool ok = false;
    bool singular = false;
    {
        nb::gil_scoped_release rel;
        VmWorkspace<Dual> ws;
        ok = eval_program_single<Dual>(
            prog, base_ptr, seed_base_slot, res_s_ptr, nullptr, 0, 0, nullptr, ws, out
        );
        singular = ws.ad_singular;
        ok = ok && std::isfinite(out.val) && std::isfinite(out.dx);
    }
    return nb::make_tuple(ok, out.val, out.dx, singular);
}

bool eval_vm_reverse_ad_array(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    const std::vector<NbArray1DConst<double>>& res_arrays_list,
    std::size_t n_pts,
    const NbArray1DConst<std::int32_t>& active_to_base_slot_arr,
    NbArray1DMut<double>& vals_out,
    NbArray2DMut<double>& jac_out
) {
    if (prog.has_callbacks) return false;
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars shorter than n_res_scalars");
    }
    if (static_cast<int>(res_arrays_list.size()) < prog.n_res_arrays) {
        throw std::invalid_argument("res_arrays shorter than n_res_arrays");
    }
    const std::size_t p_cnt = active_to_base_slot_arr.shape(0);
    if (vals_out.shape(0) < n_pts || jac_out.shape(0) < n_pts || jac_out.shape(1) < p_cnt) {
        throw std::invalid_argument("output array too small");
    }
    std::vector<const double*> ra_ptrs(res_arrays_list.size(), nullptr);
    for (std::size_t a = 0; a < res_arrays_list.size(); ++a) {
        if (res_arrays_list[a].shape(0) < n_pts) {
            throw std::invalid_argument("res_array shorter than n_pts");
        }
        ra_ptrs[a] = res_arrays_list[a].data();
    }
    if (n_pts == 0) return true;

    const double* base_ptr = base_prms_arr.data();
    const double* rs_ptr = res_scalars_arr.data();
    const std::int32_t* act_to_slot = active_to_base_slot_arr.data();
    double* dst_v = vals_out.data();
    double* dst_j = jac_out.data();

    nb::gil_scoped_release rel;
    RevWorkspace pre_ws;
    if (!eval_preamble_reverse(prog, base_ptr, rs_ptr, pre_ws)) {
        return false;
    }
    const std::size_t pre_tape_sz = pre_ws.tape.size();

    std::atomic<bool> ok_all{true};
    const int nthreads = (n_pts >= 16) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
    {
        RevWorkspace ws = pre_ws;
        std::vector<std::size_t> dep_cols;
        dep_cols.reserve(p_cnt);
        for (std::size_t j = 0; j < p_cnt; ++j) {
            const std::int32_t bs = act_to_slot[j];
            if (bs >= 0 && bs < prog.n_base_prms) {
                dep_cols.push_back(j);
            }
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (std::ptrdiff_t pi = 0; pi < static_cast<std::ptrdiff_t>(n_pts); ++pi) {
            if (!ok_all.load(std::memory_order_relaxed)) continue;
            const std::size_t i = static_cast<std::size_t>(pi);
            ws.tape.resize(pre_tape_sz);
            RevVal out_rev{};
            if (!exec_range_reverse(
                    prog, prog.main_pc_start, prog.main_pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    rs_ptr, ra_ptrs.data(), ra_ptrs.size(), i,
                    ws, out_rev, prog.n_locals)
                || !std::isfinite(out_rev.val)) {
                ok_all.store(false, std::memory_order_relaxed);
                continue;
            }
            dst_v[i] = out_rev.val;
            backprop_reverse_ad(prog, out_rev, ws, pre_tape_sz);
            double* row_j = dst_j + i * p_cnt;
            std::fill_n(row_j, p_cnt, 0.0);
            for (std::size_t j : dep_cols) {
                const std::int32_t bs = act_to_slot[j];
                row_j[j] = ws.adj[static_cast<std::size_t>(bs)];
            }
        }
    }
    return ok_all.load(std::memory_order_relaxed);
}

nb::tuple eval_fit_obj_user_y_native(
    const NbArray1DConst<double>& x_fit_arr,
    int min_op,
    double min_val_const,
    const std::shared_ptr<VmProgram>& min_prog_ptr,
    const NbArray1DConst<double>& min_base_prms,
    const NbArray1DConst<double>& min_res_scalars,
    int max_op,
    double max_val_const,
    const std::shared_ptr<VmProgram>& max_prog_ptr,
    const NbArray1DConst<double>& max_base_prms,
    const NbArray1DConst<double>& max_res_scalars,
    bool has_xform,
    const std::shared_ptr<VmProgram>& xform_prog_ptr,
    const NbArray1DConst<double>& xform_base_prms,
    const NbArray1DConst<double>& xform_res_scalars,
    const NbArray1DConst<std::int32_t>& xform_ra_kinds,
    const NbArray1DConst<std::int32_t>& xform_col_to_slot,
    const std::vector<NbArray1DConst<double>>& curve_x_list,
    const std::vector<NbArray1DConst<double>>& curve_y_list,
    double outside_value,
    const VmProgram& eqn_prog,
    const NbArray1DConst<double>& eqn_base_prms,
    const NbArray1DConst<double>& eqn_res_scalars,
    const NbArray1DConst<std::int32_t>& eqn_ra_kinds,
    const NbArray1DConst<std::int32_t>& eqn_col_to_slot,
    bool need_jac,
    std::int64_t n_qcols
) {
    constexpr double kPi = 3.1415926535897932384626433832795;
    constexpr double kDeg2RadHalf = kPi / 360.0;
    constexpr double kBoundTol = 1e-12;

    const auto make_empty = [&](bool ok_flag) {
        auto idx_out = make_numpy_1d<std::int64_t>(0);
        auto v_out = make_numpy_1d<double>(0);
        auto j_out = make_numpy_2d<double>(need_jac ? static_cast<std::size_t>(std::max<std::int64_t>(0, n_qcols)) : 0, 0);
        return nb::make_tuple(ok_flag, idx_out, v_out, j_out);
    };

    if (eqn_prog.has_callbacks
        || (min_prog_ptr && min_prog_ptr->has_callbacks)
        || (max_prog_ptr && max_prog_ptr->has_callbacks)
        || (has_xform && (!xform_prog_ptr || xform_prog_ptr->has_callbacks))) {
        return make_empty(false);
    }
    if (curve_x_list.size() != curve_y_list.size()) {
        throw std::invalid_argument("eval_fit_obj_user_y_native: curve_x/curve_y count mismatch");
    }
    if (static_cast<int>(eqn_base_prms.shape(0)) < eqn_prog.n_base_prms
        || static_cast<int>(eqn_res_scalars.shape(0)) < eqn_prog.n_res_scalars
        || static_cast<int>(eqn_ra_kinds.shape(0)) < eqn_prog.n_res_arrays) {
        throw std::invalid_argument("eval_fit_obj_user_y_native: eqn shape mismatch");
    }
    if (has_xform) {
        if (static_cast<int>(xform_base_prms.shape(0)) < xform_prog_ptr->n_base_prms
            || static_cast<int>(xform_res_scalars.shape(0)) < xform_prog_ptr->n_res_scalars
            || static_cast<int>(xform_ra_kinds.shape(0)) < xform_prog_ptr->n_res_arrays) {
            throw std::invalid_argument("eval_fit_obj_user_y_native: xform shape mismatch");
        }
    }
    if (need_jac && n_qcols > 0) {
        if (static_cast<std::int64_t>(eqn_col_to_slot.shape(0)) < n_qcols
            || (has_xform && static_cast<std::int64_t>(xform_col_to_slot.shape(0)) < n_qcols)) {
            throw std::invalid_argument("eval_fit_obj_user_y_native: col_to_slot shape mismatch");
        }
    }

    const std::size_t n_x = x_fit_arr.shape(0);
    if (n_x == 0) {
        return make_empty(true);
    }

    const double* x_ptr = x_fit_arr.data();
    const double* min_bp = min_prog_ptr ? min_base_prms.data() : nullptr;
    const double* min_rs = min_prog_ptr ? min_res_scalars.data() : nullptr;
    const double* max_bp = max_prog_ptr ? max_base_prms.data() : nullptr;
    const double* max_rs = max_prog_ptr ? max_res_scalars.data() : nullptr;
    const double* xf_bp = has_xform ? xform_base_prms.data() : nullptr;
    const double* xf_rs = has_xform ? xform_res_scalars.data() : nullptr;
    const std::int32_t* xf_rk = has_xform ? xform_ra_kinds.data() : nullptr;
    const std::int32_t* xf_c2s = (need_jac && has_xform && n_qcols > 0) ? xform_col_to_slot.data() : nullptr;
    const double* eq_bp = eqn_base_prms.data();
    const double* eq_rs = eqn_res_scalars.data();
    const std::int32_t* eq_rk = eqn_ra_kinds.data();
    const std::int32_t* eq_c2s = (need_jac && n_qcols > 0) ? eqn_col_to_slot.data() : nullptr;

    const std::size_t n_curves = curve_x_list.size();
    std::vector<const double*> cx_ptrs(n_curves), cy_ptrs(n_curves);
    std::vector<std::size_t> c_lens(n_curves);
    for (std::size_t c = 0; c < n_curves; ++c) {
        if (curve_x_list[c].shape(0) != curve_y_list[c].shape(0)) {
            throw std::invalid_argument("eval_fit_obj_user_y_native: curve x/y length mismatch");
        }
        cx_ptrs[c] = curve_x_list[c].data();
        cy_ptrs[c] = curve_y_list[c].data();
        c_lens[c] = curve_x_list[c].shape(0);
    }

    std::vector<std::int64_t> act_idx_vec;
    std::vector<double> vals_vec;
    std::vector<double> jac_vec;
    bool ok_all = true;

    {
        nb::gil_scoped_release rel;

        double min_b = min_val_const;
        if (min_op != 0 && min_prog_ptr) {
            VmWorkspace<double> ws_b;
            if (!eval_program_single<double>(*min_prog_ptr, min_bp, -1, min_rs, nullptr, 0, 0, nullptr, ws_b, min_b)
                || !std::isfinite(min_b)) {
                ok_all = false;
            }
        }
        double max_b = max_val_const;
        if (ok_all && max_op != 0 && max_prog_ptr) {
            VmWorkspace<double> ws_b;
            if (!eval_program_single<double>(*max_prog_ptr, max_bp, -1, max_rs, nullptr, 0, 0, nullptr, ws_b, max_b)
                || !std::isfinite(max_b)) {
                ok_all = false;
            }
        }

        if (ok_all) {
            act_idx_vec.reserve(n_x);
            for (std::size_t i = 0; i < n_x; ++i) {
                const double xv = x_ptr[i];
                bool keep = true;
                if (min_op == 1) keep = (xv >= min_b - kBoundTol);
                else if (min_op == 2) keep = (xv > min_b);
                if (keep) {
                    if (max_op == 3) keep = (xv <= max_b + kBoundTol);
                    else if (max_op == 4) keep = (xv < max_b);
                }
                if (keep) act_idx_vec.push_back(static_cast<std::int64_t>(i));
            }
        }

        const std::size_t m_act = act_idx_vec.size();
        const std::size_t q_cnt = (need_jac && n_qcols > 0) ? static_cast<std::size_t>(n_qcols) : 0;

        if (ok_all && m_act > 0) {
            std::vector<double> x_act(m_act);
            std::vector<double> th_act(m_act);
            for (std::size_t a = 0; a < m_act; ++a) {
                const double xv = x_ptr[static_cast<std::size_t>(act_idx_vec[a])];
                x_act[a] = xv;
                th_act[a] = xv * kDeg2RadHalf;
            }

            std::vector<double> x_q(m_act);
            std::vector<double> dx_q((need_jac && has_xform) ? (q_cnt * m_act) : 0, 0.0);

            if (!has_xform) {
                x_q = std::move(x_act);
            } else {
                const int xf_n_ra = xform_prog_ptr->n_res_arrays;
                std::vector<const double*> xf_ra_ptrs(static_cast<std::size_t>(xf_n_ra), nullptr);
                for (int r = 0; r < xf_n_ra; ++r) {
                    const std::int32_t kd = xf_rk[r];
                    if (kd == 0) xf_ra_ptrs[r] = x_act.data();
                    else if (kd == 1) xf_ra_ptrs[r] = th_act.data();
                    else { ok_all = false; break; }
                }
                if (ok_all) {
                    if (need_jac && q_cnt > 0) {
                        RevWorkspace pre_ws;
                        if (!eval_preamble_reverse(*xform_prog_ptr, xf_bp, xf_rs, pre_ws)) {
                            ok_all = false;
                        } else {
                            const std::size_t pre_sz = pre_ws.tape.size();
                            RevWorkspace ws_rev = pre_ws;
                            for (std::size_t a = 0; a < m_act; ++a) {
                                ws_rev.tape.resize(pre_sz);
                                RevVal out_r{};
                                if (!exec_range_reverse(
                                        *xform_prog_ptr, xform_prog_ptr->main_pc_start, xform_prog_ptr->main_pc_end,
                                        ws_rev.prms.data(), ws_rev.cnodes.data(),
                                        xf_rs, xf_ra_ptrs.data(), xf_ra_ptrs.size(), a,
                                        ws_rev, out_r, xform_prog_ptr->n_locals)
                                    || !std::isfinite(out_r.val)) {
                                    ok_all = false;
                                    break;
                                }
                                x_q[a] = out_r.val;
                                backprop_reverse_ad(*xform_prog_ptr, out_r, ws_rev, pre_sz);
                                for (std::size_t c = 0; c < q_cnt; ++c) {
                                    const std::int32_t bs = xf_c2s[c];
                                    if (bs >= 0 && bs < xform_prog_ptr->n_base_prms) {
                                        dx_q[c * m_act + a] = ws_rev.adj[static_cast<std::size_t>(bs)];
                                    }
                                }
                            }
                        }
                    } else {
                        VmWorkspace<double> pre_ws;
                        if (!eval_preamble<double>(*xform_prog_ptr, xf_bp, -1, xf_rs, nullptr, pre_ws)) {
                            ok_all = false;
                        } else {
#ifdef _OPENMP
                            const int nthreads_xf = clamp_threads();
                            if (m_act >= 256 && nthreads_xf > 1) {
                                std::atomic<bool> ok_omp{true};
#pragma omp parallel num_threads(nthreads_xf)
                                {
                                    VmWorkspace<double> ws_s = pre_ws;
#pragma omp for schedule(static)
                                    for (std::ptrdiff_t ap = 0; ap < static_cast<std::ptrdiff_t>(m_act); ++ap) {
                                        if (!ok_omp.load(std::memory_order_relaxed)) continue;
                                        const std::size_t a = static_cast<std::size_t>(ap);
                                        ws_s.prms = pre_ws.prms;
                                        double vq = 0.0;
                                        if (!exec_range<double>(
                                                *xform_prog_ptr, xform_prog_ptr->main_pc_start, xform_prog_ptr->main_pc_end,
                                                ws_s.prms.data(), ws_s.cnodes.data(),
                                                xf_rs, xf_ra_ptrs.data(), xf_ra_ptrs.size(), a,
                                                nullptr, ws_s, vq, xform_prog_ptr->n_locals, -1)
                                            || !std::isfinite(vq)) {
                                            ok_omp.store(false, std::memory_order_relaxed);
                                        } else {
                                            x_q[a] = vq;
                                        }
                                    }
                                }
                                if (!ok_omp.load(std::memory_order_relaxed)) ok_all = false;
                            } else
#endif
                            {
                                VmWorkspace<double> ws_s = pre_ws;
                                for (std::size_t a = 0; a < m_act; ++a) {
                                    ws_s.prms = pre_ws.prms;
                                    double vq = 0.0;
                                    if (!exec_range<double>(
                                            *xform_prog_ptr, xform_prog_ptr->main_pc_start, xform_prog_ptr->main_pc_end,
                                            ws_s.prms.data(), ws_s.cnodes.data(),
                                            xf_rs, xf_ra_ptrs.data(), xf_ra_ptrs.size(), a,
                                            nullptr, ws_s, vq, xform_prog_ptr->n_locals, -1)
                                        || !std::isfinite(vq)) {
                                        ok_all = false;
                                        break;
                                    }
                                    x_q[a] = vq;
                                }
                            }
                        }
                    }
                }
            }

            if (ok_all) {
                std::vector<double> yc(n_curves * m_act, outside_value);
                std::vector<double> dyc_dxq((need_jac && has_xform) ? (n_curves * m_act) : 0, 0.0);
                for (std::size_t ci = 0; ci < n_curves; ++ci) {
                    const double* cx = cx_ptrs[ci];
                    const double* cy = cy_ptrs[ci];
                    const std::size_t nt = c_lens[ci];
                    double* ydst = yc.data() + ci * m_act;
                    double* dydst = (need_jac && has_xform) ? (dyc_dxq.data() + ci * m_act) : nullptr;
                    if (nt == 0) continue;
                    for (std::size_t a = 0; a < m_act; ++a) {
                        const double xq = x_q[a];
                        if (xq < cx[0] || xq > cx[nt - 1]) {
                            ydst[a] = outside_value;
                            if (dydst) dydst[a] = 0.0;
                        } else if (nt == 1) {
                            ydst[a] = cy[0];
                            if (dydst) dydst[a] = 0.0;
                        } else {
                            const double* it_hi = std::upper_bound(cx, cx + nt, xq);
                            std::size_t hi = static_cast<std::size_t>(it_hi - cx);
                            if (hi == 0) hi = 1;
                            if (hi >= nt) hi = nt - 1;
                            const double dx_s = cx[hi] - cx[hi - 1];
                            const double slope = (dx_s > 0.0) ? ((cy[hi] - cy[hi - 1]) / dx_s) : 0.0;
                            ydst[a] = cy[hi - 1] + slope * (xq - cx[hi - 1]);
                            if (dydst) {
                                const std::size_t k = hi - 1;
                                const double knot_tol = 1e-12 * std::max(1.0, std::abs(xq));
                                if (k >= 1 && k + 1 < nt && std::abs(xq - cx[k]) <= knot_tol) {
                                    const double dx_l = cx[k] - cx[k - 1];
                                    const double slope_l = (dx_l > 0.0) ? ((cy[k] - cy[k - 1]) / dx_l) : slope;
                                    dydst[a] = 0.5 * (slope_l + slope);
                                } else if (hi >= 1 && hi + 1 < nt && std::abs(xq - cx[hi]) <= knot_tol) {
                                    const double dx_r = cx[hi + 1] - cx[hi];
                                    const double slope_r = (dx_r > 0.0) ? ((cy[hi + 1] - cy[hi]) / dx_r) : slope;
                                    dydst[a] = 0.5 * (slope + slope_r);
                                } else {
                                    dydst[a] = slope;
                                }
                            }
                        }
                    }
                }

                std::vector<double> th_q(m_act);
                for (std::size_t a = 0; a < m_act; ++a) th_q[a] = x_q[a] * kDeg2RadHalf;

                const int eq_n_ra = eqn_prog.n_res_arrays;
                std::vector<const double*> eq_ra_ptrs(static_cast<std::size_t>(eq_n_ra), nullptr);
                for (int r = 0; r < eq_n_ra; ++r) {
                    const std::int32_t kd = eq_rk[r];
                    if (kd == 0) eq_ra_ptrs[r] = x_q.data();
                    else if (kd == 1) eq_ra_ptrs[r] = th_q.data();
                    else if (kd >= 10 && static_cast<std::size_t>(kd - 10) < n_curves) {
                        eq_ra_ptrs[r] = yc.data() + static_cast<std::size_t>(kd - 10) * m_act;
                    } else {
                        ok_all = false;
                        break;
                    }
                }

                if (ok_all) {
                    vals_vec.assign(m_act, 0.0);
                    if (!need_jac || q_cnt == 0) {
                        VmWorkspace<double> pre_ws;
                        if (!eval_preamble<double>(eqn_prog, eq_bp, -1, eq_rs, nullptr, pre_ws)) {
                            ok_all = false;
                        } else {
#ifdef _OPENMP
                            const int nthreads_eq = clamp_threads();
                            if (m_act >= 256 && nthreads_eq > 1) {
                                std::atomic<bool> ok_omp{true};
#pragma omp parallel num_threads(nthreads_eq)
                                {
                                    VmWorkspace<double> ws_s = pre_ws;
#pragma omp for schedule(static)
                                    for (std::ptrdiff_t ap = 0; ap < static_cast<std::ptrdiff_t>(m_act); ++ap) {
                                        if (!ok_omp.load(std::memory_order_relaxed)) continue;
                                        const std::size_t a = static_cast<std::size_t>(ap);
                                        ws_s.prms = pre_ws.prms;
                                        double vo = 0.0;
                                        if (!exec_range<double>(
                                                eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                                                ws_s.prms.data(), ws_s.cnodes.data(),
                                                eq_rs, eq_ra_ptrs.data(), eq_ra_ptrs.size(), a,
                                                nullptr, ws_s, vo, eqn_prog.n_locals, -1)
                                            || !std::isfinite(vo)) {
                                            ok_omp.store(false, std::memory_order_relaxed);
                                        } else {
                                            vals_vec[a] = vo;
                                        }
                                    }
                                }
                                if (!ok_omp.load(std::memory_order_relaxed)) ok_all = false;
                            } else
#endif
                            {
                                VmWorkspace<double> ws_s = pre_ws;
                                for (std::size_t a = 0; a < m_act; ++a) {
                                    ws_s.prms = pre_ws.prms;
                                    double vo = 0.0;
                                    if (!exec_range<double>(
                                            eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                                            ws_s.prms.data(), ws_s.cnodes.data(),
                                            eq_rs, eq_ra_ptrs.data(), eq_ra_ptrs.size(), a,
                                            nullptr, ws_s, vo, eqn_prog.n_locals, -1)
                                        || !std::isfinite(vo)) {
                                        ok_all = false;
                                        break;
                                    }
                                    vals_vec[a] = vo;
                                }
                            }
                        }
                    } else {
                        jac_vec.assign(q_cnt * m_act, 0.0);
                        bool wrote_vals = false;
                        for (std::size_t c = 0; c < q_cnt && ok_all; ++c) {
                            const std::int32_t bs = eq_c2s[c];
                            if (bs < 0 || bs >= eqn_prog.n_base_prms) continue;
                            VmWorkspace<Dual> pre_ws;
                            if (!eval_preamble<Dual>(eqn_prog, eq_bp, bs, eq_rs, nullptr, pre_ws) || pre_ws.ad_singular) {
                                ok_all = false;
                                break;
                            }
                            VmWorkspace<Dual> ws_d = pre_ws;
                            double* jdst = jac_vec.data() + c * m_act;
                            for (std::size_t a = 0; a < m_act; ++a) {
                                ws_d.prms = pre_ws.prms;
                                ws_d.ad_singular = false;
                                Dual dout{};
                                if (!exec_range<Dual>(
                                        eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                                        ws_d.prms.data(), ws_d.cnodes.data(),
                                        eq_rs, eq_ra_ptrs.data(), eq_ra_ptrs.size(), a,
                                        nullptr, ws_d, dout, eqn_prog.n_locals, -1)
                                    || ws_d.ad_singular || !std::isfinite(dout.val) || !std::isfinite(dout.dx)) {
                                    ok_all = false;
                                    break;
                                }
                                if (!wrote_vals) vals_vec[a] = dout.val;
                                jdst[a] += dout.dx;
                            }
                            wrote_vals = true;
                        }

                        if (ok_all && has_xform && eq_n_ra > 0) {
                            std::vector<double> deqn_dxq(m_act, 0.0);
                            VmWorkspace<Dual> pre_ws;
                            if (!eval_preamble<Dual>(eqn_prog, eq_bp, -1, eq_rs, nullptr, pre_ws) || pre_ws.ad_singular) {
                                ok_all = false;
                            } else {
                                VmWorkspace<Dual> ws_d = pre_ws;
                                for (int r = 0; r < eq_n_ra && ok_all; ++r) {
                                    const std::int32_t kd = eq_rk[r];
                                    const double* dy_ptr = (kd >= 10) ? (dyc_dxq.data() + static_cast<std::size_t>(kd - 10) * m_act) : nullptr;
                                    for (std::size_t a = 0; a < m_act; ++a) {
                                        ws_d.prms = pre_ws.prms;
                                        ws_d.ad_singular = false;
                                        Dual dout{};
                                        if (!exec_range<Dual>(
                                                eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                                                ws_d.prms.data(), ws_d.cnodes.data(),
                                                eq_rs, eq_ra_ptrs.data(), eq_ra_ptrs.size(), a,
                                                nullptr, ws_d, dout, eqn_prog.n_locals, r)
                                            || ws_d.ad_singular || !std::isfinite(dout.val) || !std::isfinite(dout.dx)) {
                                            ok_all = false;
                                            break;
                                        }
                                        if (!wrote_vals) vals_vec[a] = dout.val;
                                        const double dr_dxq = (kd == 0) ? 1.0 : ((kd == 1) ? kDeg2RadHalf : dy_ptr[a]);
                                        deqn_dxq[a] += dout.dx * dr_dxq;
                                    }
                                    wrote_vals = true;
                                }
                            }
                            if (ok_all) {
                                for (std::size_t c = 0; c < q_cnt; ++c) {
                                    double* jdst = jac_vec.data() + c * m_act;
                                    const double* dxq_c = dx_q.data() + c * m_act;
                                    for (std::size_t a = 0; a < m_act; ++a) {
                                        jdst[a] += deqn_dxq[a] * dxq_c[a];
                                    }
                                }
                            }
                        }

                        if (ok_all && !wrote_vals) {
                            VmWorkspace<double> pre_ws;
                            if (!eval_preamble<double>(eqn_prog, eq_bp, -1, eq_rs, nullptr, pre_ws)) {
                                ok_all = false;
                            } else {
                                VmWorkspace<double> ws_s = pre_ws;
                                for (std::size_t a = 0; a < m_act; ++a) {
                                    ws_s.prms = pre_ws.prms;
                                    double vo = 0.0;
                                    if (!exec_range<double>(
                                            eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                                            ws_s.prms.data(), ws_s.cnodes.data(),
                                            eq_rs, eq_ra_ptrs.data(), eq_ra_ptrs.size(), a,
                                            nullptr, ws_s, vo, eqn_prog.n_locals, -1)
                                        || !std::isfinite(vo)) {
                                        ok_all = false;
                                        break;
                                    }
                                    vals_vec[a] = vo;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!ok_all) {
        return make_empty(false);
    }
    const std::size_t m_act = act_idx_vec.size();
    const std::size_t q_cnt = (need_jac && n_qcols > 0) ? static_cast<std::size_t>(n_qcols) : 0;
    auto idx_out = make_numpy_1d<std::int64_t>(m_act);
    auto v_out = make_numpy_1d<double>(m_act);
    auto j_out = make_numpy_2d<double>(q_cnt, m_act);
    if (m_act > 0) {
        std::copy(act_idx_vec.begin(), act_idx_vec.end(), idx_out.data());
        std::copy(vals_vec.begin(), vals_vec.end(), v_out.data());
        if (q_cnt > 0) {
            std::copy(jac_vec.begin(), jac_vec.end(), j_out.data());
        }
    }
    return nb::make_tuple(true, idx_out, v_out, j_out);
}

struct FitObjScratch {
    std::vector<std::int64_t> act_idx;
    std::vector<double> x_act;
    std::vector<double> th_act;
    std::vector<double> x_q;
    std::vector<double> dx_q;
    std::vector<double> yc;
    std::vector<double> dyc_dxq;
    std::vector<double> th_q;
    std::vector<double> vals;
    std::vector<double> jac;
    std::vector<double> deqn_dxq;
    std::vector<const double*> xf_ra_ptrs;
    std::vector<const double*> eq_ra_ptrs;
    std::vector<double> min_bp;
    std::vector<double> max_bp;
    std::vector<double> xf_bp;
    std::vector<double> eq_bp;
    VmWorkspace<double> ws_d;
    VmWorkspace<Dual> ws_dual;
    RevWorkspace ws_rev;
};

struct FitObjCompiledItem {
    int min_op = 0;
    double min_val_const = 0.0;
    std::shared_ptr<VmProgram> min_prog;
    std::vector<double> min_bp_init;
    std::vector<std::pair<int, int>> min_act_slots;
    std::vector<double> min_rs;

    int max_op = 0;
    double max_val_const = 0.0;
    std::shared_ptr<VmProgram> max_prog;
    std::vector<double> max_bp_init;
    std::vector<std::pair<int, int>> max_act_slots;
    std::vector<double> max_rs;

    bool has_xform = false;
    std::shared_ptr<VmProgram> xf_prog;
    std::vector<double> xf_bp_init;
    std::vector<std::pair<int, int>> xf_act_slots;
    std::vector<double> xf_rs;
    std::vector<std::int32_t> xf_rk;
    std::vector<std::int32_t> xf_c2s;

    std::vector<std::vector<double>> curves_x;
    std::vector<std::vector<double>> curves_y;
    double outside_value = 0.0;

    std::shared_ptr<VmProgram> eq_prog;
    std::vector<double> eq_bp_init;
    std::vector<std::pair<int, int>> eq_act_slots;
    std::vector<double> eq_rs;
    std::vector<std::int32_t> eq_rk;
    std::vector<std::int32_t> eq_c2s;

    std::vector<std::int32_t> q_global_cols;
    bool is_phase = true;
};

static inline void fill_bp_from_theta(
    const std::vector<double>& bp_init,
    const std::vector<std::pair<int, int>>& act_slots,
    const double* th_ptr,
    std::size_t n_th,
    std::vector<double>& out_bp
) {
    out_bp.assign(bp_init.begin(), bp_init.end());
    for (const auto& sa : act_slots) {
        const std::size_t ai = static_cast<std::size_t>(sa.second);
        if (ai < n_th) {
            out_bp[static_cast<std::size_t>(sa.first)] = th_ptr[ai];
        }
    }
}

static bool eval_fit_obj_item_core(
    const double* x_ptr,
    std::size_t n_x,
    const FitObjCompiledItem& item,
    const double* th_ptr,
    std::size_t n_th,
    bool need_jac,
    FitObjScratch& scr
) {
    constexpr double kPi = 3.1415926535897932384626433832795;
    constexpr double kDeg2RadHalf = kPi / 360.0;
    constexpr double kBoundTol = 1e-12;

    if (!item.eq_prog || item.eq_prog->has_callbacks) return false;
    if (item.min_prog && item.min_prog->has_callbacks) return false;
    if (item.max_prog && item.max_prog->has_callbacks) return false;
    if (item.has_xform && (!item.xf_prog || item.xf_prog->has_callbacks)) return false;

    double min_b = item.min_val_const;
    if (item.min_op != 0 && item.min_prog) {
        fill_bp_from_theta(item.min_bp_init, item.min_act_slots, th_ptr, n_th, scr.min_bp);
        if (!eval_program_single<double>(
                *item.min_prog, scr.min_bp.data(), -1, item.min_rs.data(), nullptr, 0, 0, nullptr, scr.ws_d, min_b)
            || !std::isfinite(min_b)) {
            return false;
        }
    }
    double max_b = item.max_val_const;
    if (item.max_op != 0 && item.max_prog) {
        fill_bp_from_theta(item.max_bp_init, item.max_act_slots, th_ptr, n_th, scr.max_bp);
        if (!eval_program_single<double>(
                *item.max_prog, scr.max_bp.data(), -1, item.max_rs.data(), nullptr, 0, 0, nullptr, scr.ws_d, max_b)
            || !std::isfinite(max_b)) {
            return false;
        }
    }

    scr.act_idx.clear();
    if (scr.act_idx.capacity() < n_x) scr.act_idx.reserve(n_x);
    for (std::size_t i = 0; i < n_x; ++i) {
        const double xv = x_ptr[i];
        bool keep = true;
        if (item.min_op == 1) keep = (xv >= min_b - kBoundTol);
        else if (item.min_op == 2) keep = (xv > min_b);
        if (keep) {
            if (item.max_op == 3) keep = (xv <= max_b + kBoundTol);
            else if (item.max_op == 4) keep = (xv < max_b);
        }
        if (keep) scr.act_idx.push_back(static_cast<std::int64_t>(i));
    }
    const std::size_t m_act = scr.act_idx.size();
    if (m_act == 0) {
        return true;
    }

    const std::size_t q_cnt = need_jac ? item.q_global_cols.size() : 0;
    scr.x_act.resize(m_act);
    scr.th_act.resize(m_act);
    for (std::size_t a = 0; a < m_act; ++a) {
        const double xv = x_ptr[static_cast<std::size_t>(scr.act_idx[a])];
        scr.x_act[a] = xv;
        scr.th_act[a] = xv * kDeg2RadHalf;
    }
    scr.x_q.resize(m_act);
    if (need_jac && item.has_xform) scr.dx_q.assign(q_cnt * m_act, 0.0);

    if (!item.has_xform) {
        std::copy(scr.x_act.begin(), scr.x_act.end(), scr.x_q.begin());
    } else {
        fill_bp_from_theta(item.xf_bp_init, item.xf_act_slots, th_ptr, n_th, scr.xf_bp);
        const int xf_n_ra = item.xf_prog->n_res_arrays;
        scr.xf_ra_ptrs.assign(static_cast<std::size_t>(xf_n_ra), nullptr);
        for (int r = 0; r < xf_n_ra; ++r) {
            const std::int32_t kd = item.xf_rk[static_cast<std::size_t>(r)];
            if (kd == 0) scr.xf_ra_ptrs[r] = scr.x_act.data();
            else if (kd == 1) scr.xf_ra_ptrs[r] = scr.th_act.data();
            else return false;
        }
        const double* xf_bp = scr.xf_bp.data();
        const double* xf_rs = item.xf_rs.data();
        if (need_jac && q_cnt > 0) {
            RevWorkspace pre_ws;
            if (!eval_preamble_reverse(*item.xf_prog, xf_bp, xf_rs, pre_ws)) return false;
            const std::size_t pre_sz = pre_ws.tape.size();
            scr.ws_rev = std::move(pre_ws);
            for (std::size_t a = 0; a < m_act; ++a) {
                scr.ws_rev.tape.resize(pre_sz);
                RevVal out_r{};
                if (!exec_range_reverse(
                        *item.xf_prog, item.xf_prog->main_pc_start, item.xf_prog->main_pc_end,
                        scr.ws_rev.prms.data(), scr.ws_rev.cnodes.data(),
                        xf_rs, scr.xf_ra_ptrs.data(), scr.xf_ra_ptrs.size(), a,
                        scr.ws_rev, out_r, item.xf_prog->n_locals)
                    || !std::isfinite(out_r.val)) {
                    return false;
                }
                scr.x_q[a] = out_r.val;
                backprop_reverse_ad(*item.xf_prog, out_r, scr.ws_rev, pre_sz);
                for (std::size_t c = 0; c < q_cnt; ++c) {
                    const std::int32_t bs = item.xf_c2s[c];
                    if (bs >= 0 && bs < item.xf_prog->n_base_prms) {
                        scr.dx_q[c * m_act + a] = scr.ws_rev.adj[static_cast<std::size_t>(bs)];
                    }
                }
            }
        } else {
            VmWorkspace<double> pre_ws;
            if (!eval_preamble<double>(*item.xf_prog, xf_bp, -1, xf_rs, nullptr, pre_ws)) return false;
            scr.ws_d = pre_ws;
            for (std::size_t a = 0; a < m_act; ++a) {
                scr.ws_d.prms = pre_ws.prms;
                double vq = 0.0;
                if (!exec_range<double>(
                        *item.xf_prog, item.xf_prog->main_pc_start, item.xf_prog->main_pc_end,
                        scr.ws_d.prms.data(), scr.ws_d.cnodes.data(),
                        xf_rs, scr.xf_ra_ptrs.data(), scr.xf_ra_ptrs.size(), a,
                        nullptr, scr.ws_d, vq, item.xf_prog->n_locals, -1)
                    || !std::isfinite(vq)) {
                    return false;
                }
                scr.x_q[a] = vq;
            }
        }
    }

    const std::size_t n_curves = item.curves_x.size();
    if (n_curves > 0) {
        scr.yc.assign(n_curves * m_act, item.outside_value);
        if (need_jac && item.has_xform) scr.dyc_dxq.assign(n_curves * m_act, 0.0);
        for (std::size_t ci = 0; ci < n_curves; ++ci) {
            const std::size_t nt = item.curves_x[ci].size();
            if (nt == 0) continue;
            const double* cx = item.curves_x[ci].data();
            const double* cy = item.curves_y[ci].data();
            double* ydst = scr.yc.data() + ci * m_act;
            double* dydst = (need_jac && item.has_xform) ? (scr.dyc_dxq.data() + ci * m_act) : nullptr;
            for (std::size_t a = 0; a < m_act; ++a) {
                const double xq = scr.x_q[a];
                if (xq < cx[0] || xq > cx[nt - 1]) {
                    ydst[a] = item.outside_value;
                    if (dydst) dydst[a] = 0.0;
                } else if (nt == 1) {
                    ydst[a] = cy[0];
                    if (dydst) dydst[a] = 0.0;
                } else {
                    const double* it_hi = std::upper_bound(cx, cx + nt, xq);
                    std::size_t hi = static_cast<std::size_t>(it_hi - cx);
                    if (hi == 0) hi = 1;
                    if (hi >= nt) hi = nt - 1;
                    const double dx_s = cx[hi] - cx[hi - 1];
                    const double slope = (dx_s > 0.0) ? ((cy[hi] - cy[hi - 1]) / dx_s) : 0.0;
                    ydst[a] = cy[hi - 1] + slope * (xq - cx[hi - 1]);
                    if (dydst) {
                        const std::size_t k = hi - 1;
                        const double knot_tol = 1e-12 * std::max(1.0, std::abs(xq));
                        if (k >= 1 && k + 1 < nt && std::abs(xq - cx[k]) <= knot_tol) {
                            const double dx_l = cx[k] - cx[k - 1];
                            const double slope_l = (dx_l > 0.0) ? ((cy[k] - cy[k - 1]) / dx_l) : slope;
                            dydst[a] = 0.5 * (slope_l + slope);
                        } else if (hi >= 1 && hi + 1 < nt && std::abs(xq - cx[hi]) <= knot_tol) {
                            const double dx_r = cx[hi + 1] - cx[hi];
                            const double slope_r = (dx_r > 0.0) ? ((cy[hi + 1] - cy[hi]) / dx_r) : slope;
                            dydst[a] = 0.5 * (slope + slope_r);
                        } else {
                            dydst[a] = slope;
                        }
                    }
                }
            }
        }
    }

    scr.th_q.resize(m_act);
    for (std::size_t a = 0; a < m_act; ++a) scr.th_q[a] = scr.x_q[a] * kDeg2RadHalf;

    const int eq_n_ra = item.eq_prog->n_res_arrays;
    scr.eq_ra_ptrs.assign(static_cast<std::size_t>(eq_n_ra), nullptr);
    for (int r = 0; r < eq_n_ra; ++r) {
        const std::int32_t kd = item.eq_rk[static_cast<std::size_t>(r)];
        if (kd == 0) scr.eq_ra_ptrs[r] = scr.x_q.data();
        else if (kd == 1) scr.eq_ra_ptrs[r] = scr.th_q.data();
        else if (kd >= 10 && static_cast<std::size_t>(kd - 10) < n_curves) {
            scr.eq_ra_ptrs[r] = scr.yc.data() + static_cast<std::size_t>(kd - 10) * m_act;
        } else {
            return false;
        }
    }

    fill_bp_from_theta(item.eq_bp_init, item.eq_act_slots, th_ptr, n_th, scr.eq_bp);
    const double* eq_bp = scr.eq_bp.data();
    const double* eq_rs = item.eq_rs.data();
    const VmProgram& eqn_prog = *item.eq_prog;

    if (!need_jac) {
        scr.vals.resize(m_act);
        VmWorkspace<double> pre_ws;
        if (!eval_preamble<double>(eqn_prog, eq_bp, -1, eq_rs, nullptr, pre_ws)) return false;
        scr.ws_d = pre_ws;
        for (std::size_t a = 0; a < m_act; ++a) {
            scr.ws_d.prms = pre_ws.prms;
            double vo = 0.0;
            if (!exec_range<double>(
                    eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                    scr.ws_d.prms.data(), scr.ws_d.cnodes.data(),
                    eq_rs, scr.eq_ra_ptrs.data(), scr.eq_ra_ptrs.size(), a,
                    nullptr, scr.ws_d, vo, eqn_prog.n_locals, -1)
                || !std::isfinite(vo)) {
                return false;
            }
            scr.vals[a] = vo;
        }
        return true;
    }

    scr.jac.assign(q_cnt * m_act, 0.0);
    for (std::size_t c = 0; c < q_cnt; ++c) {
        const std::int32_t bs = item.eq_c2s[c];
        if (bs < 0 || bs >= eqn_prog.n_base_prms) continue;
        VmWorkspace<Dual> pre_ws;
        if (!eval_preamble<Dual>(eqn_prog, eq_bp, bs, eq_rs, nullptr, pre_ws) || pre_ws.ad_singular) return false;
        scr.ws_dual = pre_ws;
        double* jdst = scr.jac.data() + c * m_act;
        for (std::size_t a = 0; a < m_act; ++a) {
            scr.ws_dual.prms = pre_ws.prms;
            scr.ws_dual.ad_singular = false;
            Dual dout{};
            if (!exec_range<Dual>(
                    eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                    scr.ws_dual.prms.data(), scr.ws_dual.cnodes.data(),
                    eq_rs, scr.eq_ra_ptrs.data(), scr.eq_ra_ptrs.size(), a,
                    nullptr, scr.ws_dual, dout, eqn_prog.n_locals, -1)
                || scr.ws_dual.ad_singular || !std::isfinite(dout.val) || !std::isfinite(dout.dx)) {
                return false;
            }
            jdst[a] += dout.dx;
        }
    }

    if (item.has_xform && eq_n_ra > 0) {
        scr.deqn_dxq.assign(m_act, 0.0);
        VmWorkspace<Dual> pre_ws;
        if (!eval_preamble<Dual>(eqn_prog, eq_bp, -1, eq_rs, nullptr, pre_ws) || pre_ws.ad_singular) return false;
        scr.ws_dual = pre_ws;
        for (int r = 0; r < eq_n_ra; ++r) {
            const std::int32_t kd = item.eq_rk[static_cast<std::size_t>(r)];
            const double* dy_ptr = (kd >= 10) ? (scr.dyc_dxq.data() + static_cast<std::size_t>(kd - 10) * m_act) : nullptr;
            for (std::size_t a = 0; a < m_act; ++a) {
                scr.ws_dual.prms = pre_ws.prms;
                scr.ws_dual.ad_singular = false;
                Dual dout{};
                if (!exec_range<Dual>(
                        eqn_prog, eqn_prog.main_pc_start, eqn_prog.main_pc_end,
                        scr.ws_dual.prms.data(), scr.ws_dual.cnodes.data(),
                        eq_rs, scr.eq_ra_ptrs.data(), scr.eq_ra_ptrs.size(), a,
                        nullptr, scr.ws_dual, dout, eqn_prog.n_locals, r)
                    || scr.ws_dual.ad_singular || !std::isfinite(dout.val) || !std::isfinite(dout.dx)) {
                    return false;
                }
                const double dr_dxq = (kd == 0) ? 1.0 : ((kd == 1) ? kDeg2RadHalf : dy_ptr[a]);
                scr.deqn_dxq[a] += dout.dx * dr_dxq;
            }
        }
        for (std::size_t c = 0; c < q_cnt; ++c) {
            double* jdst = scr.jac.data() + c * m_act;
            const double* dxq_c = scr.dx_q.data() + c * m_act;
            for (std::size_t a = 0; a < m_act; ++a) {
                jdst[a] += scr.deqn_dxq[a] * dxq_c[a];
            }
        }
    }
    return true;
}

class FitObjGroupPlan {
public:
    std::vector<FitObjCompiledItem> items;
    FitObjScratch scratch;

    void add_item(
        int min_op,
        double min_val_const,
        const std::shared_ptr<VmProgram>& min_prog,
        const NbArray1DConst<double>& min_bp_init,
        const NbArray1DConst<std::int32_t>& min_act_arr,
        const NbArray1DConst<double>& min_rs,
        int max_op,
        double max_val_const,
        const std::shared_ptr<VmProgram>& max_prog,
        const NbArray1DConst<double>& max_bp_init,
        const NbArray1DConst<std::int32_t>& max_act_arr,
        const NbArray1DConst<double>& max_rs,
        bool has_xform,
        const std::shared_ptr<VmProgram>& xf_prog,
        const NbArray1DConst<double>& xf_bp_init,
        const NbArray1DConst<std::int32_t>& xf_act_arr,
        const NbArray1DConst<double>& xf_rs,
        const NbArray1DConst<std::int32_t>& xf_rk,
        const NbArray1DConst<std::int32_t>& xf_c2s,
        const std::vector<NbArray1DConst<double>>& curve_x_list,
        const std::vector<NbArray1DConst<double>>& curve_y_list,
        double outside_value,
        const std::shared_ptr<VmProgram>& eq_prog,
        const NbArray1DConst<double>& eq_bp_init,
        const NbArray1DConst<std::int32_t>& eq_act_arr,
        const NbArray1DConst<double>& eq_rs,
        const NbArray1DConst<std::int32_t>& eq_rk,
        const NbArray1DConst<std::int32_t>& eq_c2s,
        const NbArray1DConst<std::int32_t>& q_global_cols,
        bool is_phase
    ) {
        FitObjCompiledItem it;
        auto load_act = [](const NbArray1DConst<std::int32_t>& a, std::vector<std::pair<int, int>>& dst) {
            const std::size_t n = a.shape(0);
            const std::int32_t* p = a.data();
            for (std::size_t s = 0; s < n; ++s) {
                if (p[s] >= 0) dst.emplace_back(static_cast<int>(s), static_cast<int>(p[s]));
            }
        };
        it.min_op = min_op;
        it.min_val_const = min_val_const;
        it.min_prog = min_prog;
        it.min_bp_init.assign(min_bp_init.data(), min_bp_init.data() + min_bp_init.shape(0));
        load_act(min_act_arr, it.min_act_slots);
        it.min_rs.assign(min_rs.data(), min_rs.data() + min_rs.shape(0));

        it.max_op = max_op;
        it.max_val_const = max_val_const;
        it.max_prog = max_prog;
        it.max_bp_init.assign(max_bp_init.data(), max_bp_init.data() + max_bp_init.shape(0));
        load_act(max_act_arr, it.max_act_slots);
        it.max_rs.assign(max_rs.data(), max_rs.data() + max_rs.shape(0));

        it.has_xform = has_xform;
        it.xf_prog = xf_prog;
        it.xf_bp_init.assign(xf_bp_init.data(), xf_bp_init.data() + xf_bp_init.shape(0));
        load_act(xf_act_arr, it.xf_act_slots);
        it.xf_rs.assign(xf_rs.data(), xf_rs.data() + xf_rs.shape(0));
        it.xf_rk.assign(xf_rk.data(), xf_rk.data() + xf_rk.shape(0));
        it.xf_c2s.assign(xf_c2s.data(), xf_c2s.data() + xf_c2s.shape(0));

        it.curves_x.resize(curve_x_list.size());
        it.curves_y.resize(curve_y_list.size());
        for (std::size_t ci = 0; ci < curve_x_list.size(); ++ci) {
            it.curves_x[ci].assign(curve_x_list[ci].data(), curve_x_list[ci].data() + curve_x_list[ci].shape(0));
            it.curves_y[ci].assign(curve_y_list[ci].data(), curve_y_list[ci].data() + curve_y_list[ci].shape(0));
        }
        it.outside_value = outside_value;
        it.eq_prog = eq_prog;
        it.eq_bp_init.assign(eq_bp_init.data(), eq_bp_init.data() + eq_bp_init.shape(0));
        load_act(eq_act_arr, it.eq_act_slots);
        it.eq_rs.assign(eq_rs.data(), eq_rs.data() + eq_rs.shape(0));
        it.eq_rk.assign(eq_rk.data(), eq_rk.data() + eq_rk.shape(0));
        it.eq_c2s.assign(eq_c2s.data(), eq_c2s.data() + eq_c2s.shape(0));
        it.q_global_cols.assign(q_global_cols.data(), q_global_cols.data() + q_global_cols.shape(0));
        it.is_phase = is_phase;
        items.push_back(std::move(it));
    }

    bool eval_y_accum(
        const NbArray1DConst<double>& th_arr,
        const NbArray1DConst<double>& x_arr,
        NbArray1DMut<double>& y_bkg_out,
        NbArray1DMut<double>& y_tot_out
    ) {
        const std::size_t n_x = x_arr.shape(0);
        const std::size_t n_th = th_arr.shape(0);
        if (y_bkg_out.shape(0) != n_x || y_tot_out.shape(0) != n_x) {
            throw std::invalid_argument("eval_y_accum output size mismatch");
        }
        const double* th_ptr = th_arr.data();
        const double* x_ptr = x_arr.data();
        double* yb = y_bkg_out.data();
        double* yt = y_tot_out.data();
        nb::gil_scoped_release rel;
        for (const auto& item : items) {
            if (!eval_fit_obj_item_core(x_ptr, n_x, item, th_ptr, n_th, false, scratch)) {
                return false;
            }
            const std::size_t m_act = scratch.act_idx.size();
            for (std::size_t a = 0; a < m_act; ++a) {
                const std::size_t xi = static_cast<std::size_t>(scratch.act_idx[a]);
                const double v = scratch.vals[a];
                if (!item.is_phase) yb[xi] += v;
                yt[xi] += v;
            }
        }
        return true;
    }

    bool eval_jac_accum(
        const NbArray1DConst<double>& th_arr,
        const NbArray1DConst<double>& x_arr,
        NbArray2DMut<double>& jac_out,
        std::int64_t row_off,
        double jac_sign
    ) {
        const std::size_t n_x = x_arr.shape(0);
        const std::size_t n_th = th_arr.shape(0);
        const std::size_t jac_rows = jac_out.shape(0);
        const std::size_t jac_cols = jac_out.shape(1);
        if (row_off < 0 || static_cast<std::size_t>(row_off) + n_x > jac_rows) {
            throw std::invalid_argument("eval_jac_accum row_off out of bounds");
        }
        const double* th_ptr = th_arr.data();
        const double* x_ptr = x_arr.data();
        double* jptr = jac_out.data() + static_cast<std::size_t>(row_off) * jac_cols;
        nb::gil_scoped_release rel;
        for (const auto& item : items) {
            if (item.q_global_cols.empty()) continue;
            if (!eval_fit_obj_item_core(x_ptr, n_x, item, th_ptr, n_th, true, scratch)) {
                return false;
            }
            const std::size_t m_act = scratch.act_idx.size();
            const std::size_t q_cnt = item.q_global_cols.size();
            for (std::size_t c = 0; c < q_cnt; ++c) {
                const std::size_t gcol = static_cast<std::size_t>(item.q_global_cols[c]);
                if (gcol >= jac_cols) continue;
                const double* jsrc = scratch.jac.data() + c * m_act;
                for (std::size_t a = 0; a < m_act; ++a) {
                    const std::size_t xi = static_cast<std::size_t>(scratch.act_idx[a]);
                    jptr[xi * jac_cols + gcol] += jac_sign * jsrc[a];
                }
            }
        }
        return true;
    }
};

}  // namespace

void register_vm_kernels(nb::module_& m_vm) {
    nb::class_<VmProgram>(m_vm, "VmProgram")
        .def_ro("n_base_prms", &VmProgram::n_base_prms)
        .def_ro("n_total_prms", &VmProgram::n_total_prms)
        .def_ro("n_consts", &VmProgram::n_consts)
        .def_ro("n_locals", &VmProgram::n_locals)
        .def_ro("n_res_scalars", &VmProgram::n_res_scalars)
        .def_ro("n_res_arrays", &VmProgram::n_res_arrays)
        .def_ro("n_cbs", &VmProgram::n_cbs)
        .def_ro("has_callbacks", &VmProgram::has_callbacks)
        .def_ro("dep_active_indices", &VmProgram::dep_active_indices);

    m_vm.def(
        "make_program",
        &make_vm_program,
        nb::arg("code").noconvert(),
        nb::arg("const_pool").noconvert(),
        nb::arg("main_pc_start"),
        nb::arg("main_pc_end"),
        nb::arg("preamble"),
        nb::arg("funcs"),
        nb::arg("n_base_prms"),
        nb::arg("n_total_prms"),
        nb::arg("n_consts"),
        nb::arg("n_locals"),
        nb::arg("n_res_scalars"),
        nb::arg("n_res_arrays"),
        nb::arg("n_cbs"),
        nb::arg("dep_active_indices").noconvert(),
        "Construct a compiled C++ VmProgram bytecode object."
    );

    m_vm.def(
        "eval_scalar",
        &eval_scalar,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("callbacks") = std::vector<nb::object>{},
        "Evaluate a compiled VmProgram in scalar mode."
    );

    m_vm.def(
        "eval_dual_scalar",
        &eval_dual_scalar,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("seed_base_slot"),
        nb::arg("res_scalars").noconvert(),
        "Evaluate a compiled VmProgram in Dual<double> forward AD mode."
    );

    m_vm.def(
        "eval_batch",
        &eval_batch,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("res_arrays"),
        nb::arg("n_pts"),
        nb::arg("out").noconvert(),
        nb::arg("callbacks") = std::vector<nb::object>{},
        "Evaluate a compiled VmProgram across n_pts array points (OpenMP deterministic)."
    );

    m_vm.def(
        "eval_batch_multi_rs",
        &eval_batch_multi_rs,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars_mat").noconvert(),
        nb::arg("res_arrays"),
        nb::arg("n_pts"),
        nb::arg("out_mat").noconvert(),
        nb::arg("callbacks") = std::vector<nb::object>{},
        "Evaluate a compiled VmProgram across N_rows scalar contexts and n_pts array points."
    );

    m_vm.def(
        "eval_ud_kernels_batch_multi_rs",
        &eval_ud_kernels_batch_multi_rs,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars_mat").noconvert(),
        nb::arg("dx_arr").noconvert(),
        nb::arg("lo_arr").noconvert(),
        nb::arg("hi_arr").noconvert(),
        nb::arg("has_x_array"),
        "Build normalized trapezoid-binned user_defined_convolution kernels across N_rows contexts."
    );

    m_vm.def(
        "eval_ft_conv_kernels_packed_multi",
        &eval_ft_conv_kernels_packed_multi,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars_mat").noconvert(),
        nb::arg("dx_arr").noconvert(),
        nb::arg("rng_arr").noconvert(),
        nb::arg("min_arr").noconvert(),
        nb::arg("has_freq_array"),
        nb::arg("normalize_dc") = true,
        "Evaluate FT spectra via VM and synthesize packed ft_convolution kernels across N_rows contexts."
    );

    m_vm.def(
        "eval_terms_batch",
        &eval_terms_batch,
        nb::arg("progs"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars_list"),
        nb::arg("out").noconvert(),
        "Evaluate multiple scalar VmPrograms in a single C++ call."
    );

    m_vm.def(
        "eval_terms_dual_batch",
        &eval_terms_dual_batch,
        nb::arg("progs"),
        nb::arg("base_prms").noconvert(),
        nb::arg("active_to_base_slot").noconvert(),
        nb::arg("res_scalars_list"),
        nb::arg("term_kinds").noconvert(),
        nb::arg("theta").noconvert(),
        nb::arg("rest_h").noconvert(),
        nb::arg("rest_min").noconvert(),
        nb::arg("rest_max").noconvert(),
        nb::arg("pen_h").noconvert(),
        nb::arg("compute_rest_jac"),
        nb::arg("compute_pen_derivs"),
        nb::arg("pen_vals_out").noconvert(),
        nb::arg("rest_vals_out").noconvert(),
        nb::arg("rest_jac_out").noconvert(),
        nb::arg("grad_p_out").noconvert(),
        nb::arg("hess_diag_out").noconvert(),
        "Evaluate multiple restraint/penalty VmPrograms with Dual<double> AD and C++ FD Hessians."
    );

    m_vm.def(
        "eval_vm_reverse_ad_array",
        &eval_vm_reverse_ad_array,
        nb::arg("prog"),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("res_arrays"),
        nb::arg("n_pts"),
        nb::arg("active_to_base_slot").noconvert(),
        nb::arg("vals_out").noconvert(),
        nb::arg("jac_out").noconvert(),
        "Evaluate an array VmProgram and all active parameter derivatives in 1 reverse-mode AD pass per point."
    );

    m_vm.def(
        "eval_terms_shared",
        &eval_terms_shared,
        nb::arg("prog"),
        nb::arg("pc_starts").noconvert(),
        nb::arg("pc_ends").noconvert(),
        nb::arg("max_locs").noconvert(),
        nb::arg("base_prms").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("out").noconvert(),
        "Evaluate multiple scalar terms sharing one VmProgram preamble."
    );

    m_vm.def(
        "eval_dual_terms_shared",
        &eval_dual_terms_shared,
        nb::arg("prog"),
        nb::arg("pc_starts").noconvert(),
        nb::arg("pc_ends").noconvert(),
        nb::arg("max_locs").noconvert(),
        nb::arg("base_prms").noconvert(),
        nb::arg("seed_base_slot"),
        nb::arg("term_indices").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("out_dx").noconvert(),
        nb::arg("out_ok").noconvert(),
        "Evaluate Dual<double> derivatives for selected terms sharing one VmProgram preamble."
    );

    m_vm.def(
        "eval_dual_terms_shared_multi",
        &eval_dual_terms_shared_multi,
        nb::arg("prog"),
        nb::arg("pc_starts").noconvert(),
        nb::arg("pc_ends").noconvert(),
        nb::arg("max_locs").noconvert(),
        nb::arg("base_prms").noconvert(),
        nb::arg("seed_slots").noconvert(),
        nb::arg("term_offs").noconvert(),
        nb::arg("flat_term_indices").noconvert(),
        nb::arg("res_scalars").noconvert(),
        nb::arg("out_dx").noconvert(),
        nb::arg("out_ok").noconvert(),
        nb::arg("seed_ok").noconvert(),
        "Evaluate Dual<double> derivatives across multiple seed slots in one call."
    );

    m_vm.def(
        "eval_fit_obj_user_y_native",
        &eval_fit_obj_user_y_native,
        nb::arg("x_fit").noconvert(),
        nb::arg("min_op"),
        nb::arg("min_val_const"),
        nb::arg("min_prog").none(),
        nb::arg("min_base_prms").noconvert(),
        nb::arg("min_res_scalars").noconvert(),
        nb::arg("max_op"),
        nb::arg("max_val_const"),
        nb::arg("max_prog").none(),
        nb::arg("max_base_prms").noconvert(),
        nb::arg("max_res_scalars").noconvert(),
        nb::arg("has_xform"),
        nb::arg("xform_prog").none(),
        nb::arg("xform_base_prms").noconvert(),
        nb::arg("xform_res_scalars").noconvert(),
        nb::arg("xform_ra_kinds").noconvert(),
        nb::arg("xform_col_to_slot").noconvert(),
        nb::arg("curve_x_list"),
        nb::arg("curve_y_list"),
        nb::arg("outside_value"),
        nb::arg("eqn_prog"),
        nb::arg("eqn_base_prms").noconvert(),
        nb::arg("eqn_res_scalars").noconvert(),
        nb::arg("eqn_ra_kinds").noconvert(),
        nb::arg("eqn_col_to_slot").noconvert(),
        nb::arg("need_jac"),
        nb::arg("n_qcols"),
        "Evaluate FitObjSpec with bounds, fo_transform_X, user_y LUT, and exact Dual/Reverse AD Jacobian."
    );

    nb::class_<FitObjGroupPlan>(m_vm, "FitObjGroupPlan")
        .def(nb::init<>())
        .def("add_item", &FitObjGroupPlan::add_item,
            nb::arg("min_op"), nb::arg("min_val_const"), nb::arg("min_prog").none(),
            nb::arg("min_bp_init").noconvert(), nb::arg("min_act_arr").noconvert(), nb::arg("min_rs").noconvert(),
            nb::arg("max_op"), nb::arg("max_val_const"), nb::arg("max_prog").none(),
            nb::arg("max_bp_init").noconvert(), nb::arg("max_act_arr").noconvert(), nb::arg("max_rs").noconvert(),
            nb::arg("has_xform"), nb::arg("xf_prog").none(),
            nb::arg("xf_bp_init").noconvert(), nb::arg("xf_act_arr").noconvert(), nb::arg("xf_rs").noconvert(),
            nb::arg("xf_rk").noconvert(), nb::arg("xf_c2s").noconvert(),
            nb::arg("curve_x_list"), nb::arg("curve_y_list"), nb::arg("outside_value"),
            nb::arg("eq_prog"), nb::arg("eq_bp_init").noconvert(), nb::arg("eq_act_arr").noconvert(),
            nb::arg("eq_rs").noconvert(), nb::arg("eq_rk").noconvert(), nb::arg("eq_c2s").noconvert(),
            nb::arg("q_global_cols").noconvert(), nb::arg("is_phase"))
        .def("eval_y_accum", &FitObjGroupPlan::eval_y_accum,
            nb::arg("th_arr").noconvert(), nb::arg("x_arr").noconvert(),
            nb::arg("y_bkg_out").noconvert(), nb::arg("y_tot_out").noconvert())
        .def("eval_jac_accum", &FitObjGroupPlan::eval_jac_accum,
            nb::arg("th_arr").noconvert(), nb::arg("x_arr").noconvert(),
            nb::arg("jac_out").noconvert(), nb::arg("row_off"), nb::arg("jac_sign"));

    m_vm.def("clear_vm_caches", &clear_vm_caches, "Clear module-level VM caches.");
}

}  // namespace newtopas_native
