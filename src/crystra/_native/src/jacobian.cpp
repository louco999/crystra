#include "jacobian.hpp"

#include "common.hpp"
#include "physics_internal.hpp"
#include "vm_internal.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace newtopas_native {

namespace {

struct GridTransformView {
    const std::int64_t* sort_idx = nullptr;
    std::size_t n_sort = 0;
    const std::int64_t* interp_idx = nullptr;
    const double* interp_w = nullptr;
    std::size_t n_interp = 0;
    const std::int64_t* fit_mask_idx = nullptr;
    std::size_t n_fit = 0;
};

inline void scatter_to_work_grid_col(
    const double* y_calc,
    std::size_t n_calc,
    const GridTransformView& g,
    double* jac_data,
    std::size_t jac_stride,
    std::int64_t row_lo,
    std::int64_t row_hi,
    std::int64_t col,
    double sign,
    bool accumulate,
    std::vector<double>& tmp_sorted,
    std::vector<double>& tmp_interp
) {
    if (col < 0 || row_hi <= row_lo) return;
    const std::size_t n_work = static_cast<std::size_t>(row_hi - row_lo);

    const double* y_s = y_calc;
    std::size_t n_s = n_calc;
    if (g.sort_idx != nullptr) {
        tmp_sorted.resize(g.n_sort);
        for (std::size_t i = 0; i < g.n_sort; ++i) {
            tmp_sorted[i] = y_calc[g.sort_idx[i]];
        }
        y_s = tmp_sorted.data();
        n_s = g.n_sort;
    }

    const double* y_o = y_s;
    std::size_t n_o = n_s;
    if (g.interp_idx != nullptr && g.interp_w != nullptr) {
        tmp_interp.resize(g.n_interp);
        for (std::size_t i = 0; i < g.n_interp; ++i) {
            const std::int64_t idx = g.interp_idx[i];
            const double w = g.interp_w[i];
            if (w == 0.0 || static_cast<std::size_t>(idx + 1) >= n_s) {
                tmp_interp[i] = y_s[idx];
            } else if (w == 1.0) {
                tmp_interp[i] = y_s[idx + 1];
            } else {
                tmp_interp[i] = (1.0 - w) * y_s[idx] + w * y_s[idx + 1];
            }
        }
        y_o = tmp_interp.data();
        n_o = g.n_interp;
    }

    const std::size_t col_u = static_cast<std::size_t>(col);
    if (g.fit_mask_idx != nullptr) {
        const std::size_t n_out = std::min(n_work, g.n_fit);
        if (accumulate) {
            for (std::size_t r = 0; r < n_out; ++r) {
                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_stride + col_u] +=
                    sign * y_o[g.fit_mask_idx[r]];
            }
        } else {
            for (std::size_t r = 0; r < n_out; ++r) {
                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_stride + col_u] =
                    sign * y_o[g.fit_mask_idx[r]];
            }
        }
    } else {
        const std::size_t n_out = std::min(n_work, n_o);
        if (accumulate) {
            for (std::size_t r = 0; r < n_out; ++r) {
                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_stride + col_u] +=
                    sign * y_o[r];
            }
        } else {
            for (std::size_t r = 0; r < n_out; ++r) {
                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_stride + col_u] =
                    sign * y_o[r];
            }
        }
    }
}

inline GridTransformView make_grid_view(
    const std::optional<NbArray1DConst<std::int64_t>>& sort_opt,
    const std::optional<NbArray1DConst<std::int64_t>>& interp_idx_opt,
    const std::optional<NbArray1DConst<double>>& interp_w_opt,
    const std::optional<NbArray1DConst<std::int64_t>>& fit_mask_opt
) {
    GridTransformView g{};
    if (sort_opt && sort_opt->shape(0) > 0) {
        g.sort_idx = sort_opt->data();
        g.n_sort = sort_opt->shape(0);
    }
    if (interp_idx_opt && interp_w_opt && interp_idx_opt->shape(0) > 0) {
        if (interp_idx_opt->shape(0) != interp_w_opt->shape(0)) {
            throw std::invalid_argument("interp_idx and interp_w length mismatch");
        }
        g.interp_idx = interp_idx_opt->data();
        g.interp_w = interp_w_opt->data();
        g.n_interp = interp_idx_opt->shape(0);
    }
    if (fit_mask_opt) {
        g.fit_mask_idx = fit_mask_opt->data();
        g.n_fit = fit_mask_opt->shape(0);
    }
    return g;
}

// 1. Chebyshev + One_on_X background Jacobian columns
void eval_cheb_bkg_cols_native(
    const NbArray1DConst<double>& x_calc_arr,
    double lo,
    double hi,
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray1DConst<std::int32_t>& orders_arr,
    const NbArray1DConst<double>& coeff_derivs_arr,
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt
) {
    const std::size_t n_calc = x_calc_arr.shape(0);
    const std::size_t n_terms = col_indices_arr.shape(0);
    if (orders_arr.shape(0) != n_terms || coeff_derivs_arr.shape(0) != n_terms) {
        throw std::invalid_argument("eval_cheb_bkg_cols term array length mismatch");
    }
    if (n_calc == 0 || n_terms == 0 || row_hi <= row_lo) return;

    const std::size_t jac_rows = jac_out_arr.shape(0);
    const std::size_t jac_cols = jac_out_arr.shape(1);
    if (row_lo < 0 || static_cast<std::size_t>(row_hi) > jac_rows) {
        throw std::invalid_argument("eval_cheb_bkg_cols row slice out of range");
    }

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const double* x_calc = x_calc_arr.data();
    const std::int64_t* term_cols = col_indices_arr.data();
    const std::int32_t* orders = orders_arr.data();
    const double* cderivs = coeff_derivs_arr.data();
    double* jac_data = jac_out_arr.data();

    struct ColJob {
        std::int64_t col = -1;
        int max_deg = -1;
        double one_on_x_c = 0.0;
        std::vector<double> coeffs;
    };

    std::unordered_map<std::int64_t, std::size_t> col_to_job;
    std::vector<ColJob> jobs;
    for (std::size_t t = 0; t < n_terms; ++t) {
        const std::int64_t col = term_cols[t];
        const double cd = cderivs[t];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols || cd == 0.0) continue;
        const std::int32_t ord = orders[t];
        auto it = col_to_job.find(col);
        std::size_t ji = 0;
        if (it == col_to_job.end()) {
            ji = jobs.size();
            col_to_job.emplace(col, ji);
            jobs.push_back(ColJob{col, -1, 0.0, {}});
        } else {
            ji = it->second;
        }
        ColJob& job = jobs[ji];
        if (ord < 0) {
            job.one_on_x_c += cd;
        } else {
            if (ord > job.max_deg) {
                job.max_deg = ord;
                job.coeffs.resize(static_cast<std::size_t>(ord + 1), 0.0);
            }
            job.coeffs[static_cast<std::size_t>(ord)] += cd;
        }
    }
    if (jobs.empty()) return;

    bool has_one_on_x = false;
    for (const auto& job : jobs) {
        if (job.one_on_x_c != 0.0) {
            has_one_on_x = true;
            break;
        }
    }
    if (has_one_on_x) {
        for (std::size_t i = 0; i < n_calc; ++i) {
            if (x_calc[i] == 0.0) {
                throw std::runtime_error("One_on_X background cannot be evaluated at x == 0.");
            }
        }
    }

    nb::gil_scoped_release release;

    const bool degenerate_span = (hi == lo);
    const double mid = hi + lo;
    const double inv_span = degenerate_span ? 0.0 : (1.0 / (hi - lo));
    std::vector<double> u_vals(n_calc);
    if (degenerate_span) {
        std::fill(u_vals.begin(), u_vals.end(), 0.0);
    } else {
        for (std::size_t i = 0; i < n_calc; ++i) {
            u_vals[i] = (2.0 * x_calc[i] - mid) * inv_span;
        }
    }

    const std::size_t n_jobs = jobs.size();
    auto run_job = [&](std::size_t ji, std::vector<double>& y_buf,
                       std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp) {
        const ColJob& job = jobs[ji];
        y_buf.resize(n_calc);
        if (job.max_deg >= 0) {
            const int deg = job.max_deg;
            const double* ck = job.coeffs.data();
            if (deg == 0) {
                std::fill(y_buf.begin(), y_buf.end(), ck[0]);
            } else if (deg == 1) {
                const double c0 = ck[0], c1 = ck[1];
                for (std::size_t i = 0; i < n_calc; ++i) y_buf[i] = c0 + c1 * u_vals[i];
            } else {
                for (std::size_t i = 0; i < n_calc; ++i) {
                    const double u = u_vals[i];
                    const double two_u = 2.0 * u;
                    double b_kp1 = 0.0;
                    double b_kp2 = 0.0;
                    for (int k = deg; k >= 1; --k) {
                        const double b_k = ck[k] + two_u * b_kp1 - b_kp2;
                        b_kp2 = b_kp1;
                        b_kp1 = b_k;
                    }
                    y_buf[i] = ck[0] + u * b_kp1 - b_kp2;
                }
            }
        } else {
            std::fill(y_buf.begin(), y_buf.end(), 0.0);
        }
        if (job.one_on_x_c != 0.0) {
            const double c_inv = job.one_on_x_c;
            for (std::size_t i = 0; i < n_calc; ++i) {
                y_buf[i] += c_inv / x_calc[i];
            }
        }
        scatter_to_work_grid_col(
            y_buf.data(), n_calc, g, jac_data, jac_cols, row_lo, row_hi,
            job.col, sign, accumulate, tmp_sorted, tmp_interp);
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_jobs >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> y_buf, tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t ji = 0; ji < static_cast<std::ptrdiff_t>(n_jobs); ++ji) {
                run_job(static_cast<std::size_t>(ji), y_buf, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> y_buf, tmp_sorted, tmp_interp;
    for (std::size_t ji = 0; ji < n_jobs; ++ji) {
        run_job(ji, y_buf, tmp_sorted, tmp_interp);
    }
}

// 2. Basis derivative synthesis onto work grid
void synthesize_basis_derivs_native(
    std::size_t n_x_calc,
    const NbArray1DConst<std::int64_t>& slice_refl_idx_arr,
    const NbArray1DConst<std::int64_t>& slice_i_lo_arr,
    const NbArray1DConst<std::int64_t>& slice_i_hi_arr,
    const NbArray1DConst<std::int64_t>& slice_phi_off_arr,
    const NbArray1DConst<double>& slice_scale_x_arr,
    const NbArray1DConst<double>& phi_pool_arr,
    const NbArray2DConst<double>& dI_mat_arr,
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt
) {
    const std::size_t n_slices = slice_refl_idx_arr.shape(0);
    const std::size_t n_cols = dI_mat_arr.shape(0);
    const std::size_t n_refl = dI_mat_arr.shape(1);
    if (slice_i_lo_arr.shape(0) != n_slices || slice_i_hi_arr.shape(0) != n_slices ||
        slice_phi_off_arr.shape(0) != n_slices || slice_scale_x_arr.shape(0) != n_slices ||
        col_indices_arr.shape(0) != n_cols) {
        throw std::invalid_argument("synthesize_basis_derivs array shape mismatch");
    }
    if (n_x_calc == 0 || n_cols == 0 || row_hi <= row_lo) return;

    const std::size_t jac_rows = jac_out_arr.shape(0);
    const std::size_t jac_cols = jac_out_arr.shape(1);
    if (row_lo < 0 || static_cast<std::size_t>(row_hi) > jac_rows) {
        throw std::invalid_argument("synthesize_basis_derivs row slice out of range");
    }

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const std::int64_t* r_idx = slice_refl_idx_arr.data();
    const std::int64_t* i_lo = slice_i_lo_arr.data();
    const std::int64_t* i_hi = slice_i_hi_arr.data();
    const std::int64_t* phi_off = slice_phi_off_arr.data();
    const double* scale_x = slice_scale_x_arr.data();
    const double* phi_pool = phi_pool_arr.data();
    const double* dI_mat = dI_mat_arr.data();
    const std::int64_t* cols = col_indices_arr.data();
    double* jac_data = jac_out_arr.data();

    nb::gil_scoped_release release;

    if (
        g.sort_idx == nullptr
        && g.interp_idx != nullptr
        && g.interp_w != nullptr
        && n_cols >= 2
        && n_slices > 0
    ) {
        const std::size_t n_work = static_cast<std::size_t>(row_hi - row_lo);
        const std::size_t n_out = (g.fit_mask_idx != nullptr)
            ? std::min(n_work, g.n_fit)
            : std::min(n_work, g.n_interp);
        if (n_out > 0 && n_out * 2 < n_x_calc) {
            std::vector<std::int64_t> out_idx0(n_out);
            std::vector<double> out_w0(n_out), out_w1(n_out);
            bool valid_mono = true;
            std::int64_t prev_idx = -1;
            for (std::size_t r = 0; r < n_out; ++r) {
                const std::size_t src_i = (g.fit_mask_idx != nullptr) ? static_cast<std::size_t>(g.fit_mask_idx[r]) : r;
                const std::int64_t idx = g.interp_idx[src_i];
                if (idx < 0 || static_cast<std::size_t>(idx) >= n_x_calc || idx < prev_idx) {
                    valid_mono = false;
                    break;
                }
                prev_idx = idx;
                out_idx0[r] = idx;
                const double w = g.interp_w[src_i];
                if (w == 0.0 || static_cast<std::size_t>(idx + 1) >= n_x_calc) {
                    out_w0[r] = 1.0;
                    out_w1[r] = 0.0;
                } else if (w == 1.0) {
                    out_w0[r] = 0.0;
                    out_w1[r] = 1.0;
                } else {
                    out_w0[r] = 1.0 - w;
                    out_w1[r] = w;
                }
            }
            if (valid_mono) {
                constexpr std::size_t kMTile = 64;
                constexpr std::size_t kMonoColBlk = 16;
                const std::size_t n_phi_sz = phi_pool_arr.shape(0);
                const std::size_t n_mtiles = (n_out + kMTile - 1) / kMTile;

                struct SbdMonoCache {
                    bool valid = false;
                    std::size_t n_x = 0;
                    std::size_t n_slices = 0;
                    std::size_t n_out = 0;
                    std::size_t n_phi = 0;
                    std::vector<std::int64_t> prev_i_lo;
                    std::vector<std::int64_t> prev_i_hi;
                    std::vector<std::int64_t> prev_phi_off;
                    std::vector<double> prev_scale_x;
                    std::vector<std::int64_t> prev_out_idx0;
                    std::vector<double> prev_out_w0;
                    std::vector<double> prev_out_w1;
                    std::vector<double> prev_phi_pool;
                    std::vector<std::size_t> s_mlo;
                    std::vector<std::size_t> s_mhi;
                    std::vector<std::size_t> s_woff;
                    std::vector<double> work_phi_pool;
                    std::vector<std::size_t> mtile_offs;
                    std::vector<std::size_t> mtile_flat;
                    std::vector<std::int64_t> prev_r_idx;
                    std::size_t prev_n_refl = 0;
                    std::vector<std::size_t> refl_slice_offs;
                    std::vector<std::size_t> refl_slice_ids;
                };
                static thread_local SbdMonoCache mono_cache;

                auto phi_equal = [&]() -> bool {
                    if (mono_cache.prev_phi_pool.size() != n_phi_sz) return false;
                    if (n_phi_sz == 0) return true;
                    const double* a = mono_cache.prev_phi_pool.data();
                    const double* b = phi_pool;
#ifdef _OPENMP
                    const int nthreads_cmp = (n_phi_sz >= 65536) ? clamp_threads() : 1;
                    if (nthreads_cmp > 1) {
                        std::atomic<int> eq_ok{1};
#pragma omp parallel num_threads(nthreads_cmp)
                        {
                            const int tid = omp_get_thread_num();
                            const std::size_t chunk = (n_phi_sz + static_cast<std::size_t>(nthreads_cmp) - 1) / static_cast<std::size_t>(nthreads_cmp);
                            const std::size_t beg = static_cast<std::size_t>(tid) * chunk;
                            const std::size_t end = std::min(n_phi_sz, beg + chunk);
                            if (beg < end && std::memcmp(a + beg, b + beg, (end - beg) * sizeof(double)) != 0) {
                                eq_ok.store(0, std::memory_order_relaxed);
                            }
                        }
                        return eq_ok.load(std::memory_order_relaxed) != 0;
                    }
#endif
                    return std::memcmp(a, b, n_phi_sz * sizeof(double)) == 0;
                };

                const bool mono_hit = (
                    mono_cache.valid
                    && mono_cache.n_x == n_x_calc
                    && mono_cache.n_slices == n_slices
                    && mono_cache.n_out == n_out
                    && mono_cache.n_phi == n_phi_sz
                    && std::equal(i_lo, i_lo + n_slices, mono_cache.prev_i_lo.data())
                    && std::equal(i_hi, i_hi + n_slices, mono_cache.prev_i_hi.data())
                    && std::equal(phi_off, phi_off + n_slices, mono_cache.prev_phi_off.data())
                    && std::equal(scale_x, scale_x + n_slices, mono_cache.prev_scale_x.data())
                    && std::equal(out_idx0.begin(), out_idx0.end(), mono_cache.prev_out_idx0.data())
                    && std::equal(out_w0.begin(), out_w0.end(), mono_cache.prev_out_w0.data())
                    && std::equal(out_w1.begin(), out_w1.end(), mono_cache.prev_out_w1.data())
                    && phi_equal()
                );

                if (!mono_hit) {
                    mono_cache.valid = false;
                    mono_cache.n_x = n_x_calc;
                    mono_cache.n_slices = n_slices;
                    mono_cache.n_out = n_out;
                    mono_cache.n_phi = n_phi_sz;
                    mono_cache.prev_i_lo.assign(i_lo, i_lo + n_slices);
                    mono_cache.prev_i_hi.assign(i_hi, i_hi + n_slices);
                    mono_cache.prev_phi_off.assign(phi_off, phi_off + n_slices);
                    mono_cache.prev_scale_x.assign(scale_x, scale_x + n_slices);
                    mono_cache.prev_out_idx0 = out_idx0;
                    mono_cache.prev_out_w0 = out_w0;
                    mono_cache.prev_out_w1 = out_w1;
                    mono_cache.prev_phi_pool.assign(phi_pool, phi_pool + n_phi_sz);

                    mono_cache.s_mlo.assign(n_slices, 0);
                    mono_cache.s_mhi.assign(n_slices, 0);
                    mono_cache.s_woff.assign(n_slices, 0);
                    mono_cache.work_phi_pool.clear();
                    mono_cache.work_phi_pool.reserve(n_slices * 32);
                    std::vector<std::size_t> t_cnt(n_mtiles, 0);
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::int64_t lo = i_lo[s];
                        const std::int64_t hi = i_hi[s];
                        if (hi <= lo) continue;
                        const std::int64_t lo_q = (lo > 0) ? (lo - 1) : 0;
                        const auto it0 = std::lower_bound(out_idx0.begin(), out_idx0.end(), lo_q);
                        const auto it1 = std::upper_bound(it0, out_idx0.end(), hi - 1);
                        const std::size_t m0 = static_cast<std::size_t>(it0 - out_idx0.begin());
                        const std::size_t m1 = static_cast<std::size_t>(it1 - out_idx0.begin());
                        mono_cache.s_mlo[s] = m0;
                        mono_cache.s_mhi[s] = m1;
                        if (m1 > m0) {
                            const std::size_t t0 = m0 / kMTile;
                            const std::size_t t1 = (m1 - 1) / kMTile;
                            for (std::size_t t = t0; t <= t1; ++t) ++t_cnt[t];
                        }
                        mono_cache.s_woff[s] = mono_cache.work_phi_pool.size();
                        const double* phi = phi_pool + phi_off[s];
                        const double sc_s = scale_x[s];
                        for (std::size_t m = m0; m < m1; ++m) {
                            const std::int64_t i0 = out_idx0[m];
                            double v = 0.0;
                            if (i0 >= lo && i0 < hi) v += out_w0[m] * phi[i0 - lo];
                            const std::int64_t i1 = i0 + 1;
                            if (i1 >= lo && i1 < hi && out_w1[m] != 0.0) v += out_w1[m] * phi[i1 - lo];
                            mono_cache.work_phi_pool.push_back(v * sc_s);
                        }
                    }
                    mono_cache.mtile_offs.resize(n_mtiles + 1);
                    mono_cache.mtile_offs[0] = 0;
                    for (std::size_t t = 0; t < n_mtiles; ++t) {
                        mono_cache.mtile_offs[t + 1] = mono_cache.mtile_offs[t] + t_cnt[t];
                    }
                    mono_cache.mtile_flat.resize(mono_cache.mtile_offs[n_mtiles]);
                    std::vector<std::size_t> t_cur(mono_cache.mtile_offs.begin(), mono_cache.mtile_offs.begin() + static_cast<std::ptrdiff_t>(n_mtiles));
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::size_t m0 = mono_cache.s_mlo[s];
                        const std::size_t m1 = mono_cache.s_mhi[s];
                        if (m1 <= m0) continue;
                        const std::size_t t0 = m0 / kMTile;
                        const std::size_t t1 = (m1 - 1) / kMTile;
                        for (std::size_t t = t0; t <= t1; ++t) {
                            mono_cache.mtile_flat[t_cur[t]++] = s;
                        }
                    }
                    mono_cache.valid = true;
                }

                const std::size_t* __restrict__ s_mlo_p = mono_cache.s_mlo.data();
                const std::size_t* __restrict__ s_mhi_p = mono_cache.s_mhi.data();
                const std::size_t* __restrict__ s_woff_p = mono_cache.s_woff.data();
                const double* __restrict__ wphi_p = mono_cache.work_phi_pool.data();
                const std::size_t* __restrict__ m_offs_p = mono_cache.mtile_offs.data();
                const std::size_t* __restrict__ m_flat_p = mono_cache.mtile_flat.data();
                const int nthreads_sp = clamp_threads();

                std::vector<std::size_t> act_cols;
                std::vector<std::size_t> sparse_mono_cols;
                std::vector<std::size_t> single_refl_idx(n_cols, 0);
                std::vector<double> single_refl_w(n_cols, 0.0);
                std::vector<std::int64_t> z_cols;
                act_cols.reserve(n_cols);
                if (n_cols >= 4 && n_refl >= 64) {
                    std::vector<std::size_t> col_nnz(n_cols, 0);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads_sp) schedule(static) if (nthreads_sp > 1)
#endif
                    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                        const std::size_t cu = static_cast<std::size_t>(c);
                        const double* dI_row = dI_mat + cu * n_refl;
                        std::size_t cnt = 0;
                        std::size_t first_ri = 0;
                        double first_w = 0.0;
                        for (std::size_t ri = 0; ri < n_refl; ++ri) {
                            const double v = dI_row[ri];
                            if (v != 0.0) {
                                if (cnt == 0) {
                                    first_ri = ri;
                                    first_w = v;
                                }
                                ++cnt;
                            }
                        }
                        col_nnz[cu] = cnt;
                        if (cnt == 1) {
                            single_refl_idx[cu] = first_ri;
                            single_refl_w[cu] = first_w;
                        }
                    }
                    for (std::size_t c = 0; c < n_cols; ++c) {
                        const std::size_t nnz = col_nnz[c];
                        if (nnz == 0) z_cols.push_back(cols[c]);
                        else if (nnz * 8 <= n_refl) sparse_mono_cols.push_back(c);
                        else act_cols.push_back(c);
                    }
                } else {
                    for (std::size_t c = 0; c < n_cols; ++c) {
                        const double* dI_row = dI_mat + c * n_refl;
                        bool any_nz = false;
                        for (std::size_t ri = 0; ri < n_refl; ++ri) {
                            if (dI_row[ri] != 0.0) { any_nz = true; break; }
                        }
                        if (any_nz) act_cols.push_back(c);
                        else z_cols.push_back(cols[c]);
                    }
                }
                if (!accumulate && !z_cols.empty()) {
                    for (std::int64_t cz : z_cols) {
                        if (cz < 0 || static_cast<std::size_t>(cz) >= jac_cols) continue;
                        const std::size_t cu = static_cast<std::size_t>(cz);
                        for (std::size_t r = 0; r < n_out; ++r) {
                            jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                        }
                    }
                }
                if (!sparse_mono_cols.empty()) {
                    const bool rmap_ok = (
                        mono_cache.prev_n_refl == n_refl
                        && mono_cache.refl_slice_offs.size() == n_refl + 1
                        && mono_cache.prev_r_idx.size() == n_slices
                        && std::equal(r_idx, r_idx + n_slices, mono_cache.prev_r_idx.data())
                    );
                    if (!rmap_ok) {
                        mono_cache.prev_n_refl = n_refl;
                        mono_cache.prev_r_idx.assign(r_idx, r_idx + n_slices);
                        mono_cache.refl_slice_offs.assign(n_refl + 1, 0);
                        for (std::size_t s = 0; s < n_slices; ++s) {
                            const std::int64_t ri = r_idx[s];
                            if (ri >= 0 && static_cast<std::size_t>(ri) < n_refl && s_mhi_p[s] > s_mlo_p[s]) {
                                ++mono_cache.refl_slice_offs[static_cast<std::size_t>(ri) + 1];
                            }
                        }
                        for (std::size_t ri = 0; ri < n_refl; ++ri) {
                            mono_cache.refl_slice_offs[ri + 1] += mono_cache.refl_slice_offs[ri];
                        }
                        mono_cache.refl_slice_ids.resize(mono_cache.refl_slice_offs[n_refl]);
                        std::vector<std::size_t> r_cur(mono_cache.refl_slice_offs.begin(), mono_cache.refl_slice_offs.begin() + static_cast<std::ptrdiff_t>(n_refl));
                        for (std::size_t s = 0; s < n_slices; ++s) {
                            const std::int64_t ri = r_idx[s];
                            if (ri >= 0 && static_cast<std::size_t>(ri) < n_refl && s_mhi_p[s] > s_mlo_p[s]) {
                                mono_cache.refl_slice_ids[r_cur[static_cast<std::size_t>(ri)]++] = s;
                            }
                        }
                    }
                    const std::size_t* __restrict__ rs_offs = mono_cache.refl_slice_offs.data();
                    const std::size_t* __restrict__ rs_ids = mono_cache.refl_slice_ids.data();
                    auto run_mono_sparse_col = [&](std::size_t sp_i, std::vector<double>& y_sp) {
                        const std::size_t c_orig = sparse_mono_cols[sp_i];
                        const std::int64_t col = cols[c_orig];
                        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
                        const std::size_t cu = static_cast<std::size_t>(col);
                        const double sw_single = single_refl_w[c_orig];
                        std::size_t m_min = n_out;
                        std::size_t m_max = 0;
                        if (sw_single != 0.0) {
                            const std::size_t ri = single_refl_idx[c_orig];
                            const std::size_t sb = rs_offs[ri], se = rs_offs[ri + 1];
                            if (se == sb + 1) {
                                const std::size_t s = rs_ids[sb];
                                const std::size_t m0 = s_mlo_p[s];
                                const std::size_t m1 = s_mhi_p[s];
                                if (m1 > m0) {
                                    const double* __restrict__ wp = wphi_p + s_woff_p[s];
                                    const double scale_sw = sign * sw_single;
                                    if (accumulate) {
                                        for (std::size_t r = m0; r < m1; ++r) {
                                            jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] += scale_sw * wp[r - m0];
                                        }
                                    } else {
                                        for (std::size_t r = 0; r < m0; ++r) {
                                            jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                                        }
                                        for (std::size_t r = m0; r < m1; ++r) {
                                            jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = scale_sw * wp[r - m0];
                                        }
                                        for (std::size_t r = m1; r < n_out; ++r) {
                                            jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                                        }
                                    }
                                    return;
                                }
                            }
                            y_sp.assign(n_out, 0.0);
                            for (std::size_t si = sb; si < se; ++si) {
                                const std::size_t s = rs_ids[si];
                                const std::size_t m0 = s_mlo_p[s];
                                const std::size_t m1 = s_mhi_p[s];
                                if (m1 <= m0) continue;
                                if (m0 < m_min) m_min = m0;
                                if (m1 > m_max) m_max = m1;
                                const double* __restrict__ wp = wphi_p + s_woff_p[s];
                                double* __restrict__ dst = y_sp.data() + m0;
                                const std::size_t mlen = m1 - m0;
                                for (std::size_t q = 0; q < mlen; ++q) dst[q] += sw_single * wp[q];
                            }
                        } else {
                            const double* __restrict__ dI_row = dI_mat + c_orig * n_refl;
                            y_sp.assign(n_out, 0.0);
                            for (std::size_t ri = 0; ri < n_refl; ++ri) {
                                const double w = dI_row[ri];
                                if (w == 0.0) continue;
                                const std::size_t sb = rs_offs[ri], se = rs_offs[ri + 1];
                                for (std::size_t si = sb; si < se; ++si) {
                                    const std::size_t s = rs_ids[si];
                                    const std::size_t m0 = s_mlo_p[s];
                                    const std::size_t m1 = s_mhi_p[s];
                                    if (m1 <= m0) continue;
                                    if (m0 < m_min) m_min = m0;
                                    if (m1 > m_max) m_max = m1;
                                    const double* __restrict__ wp = wphi_p + s_woff_p[s];
                                    double* __restrict__ dst = y_sp.data() + m0;
                                    const std::size_t mlen = m1 - m0;
                                    for (std::size_t q = 0; q < mlen; ++q) dst[q] += w * wp[q];
                                }
                            }
                        }
                        if (accumulate) {
                            for (std::size_t r = m_min; r < m_max; ++r) {
                                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] += sign * y_sp[r];
                            }
                        } else {
                            for (std::size_t r = 0; r < m_min; ++r) {
                                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                            }
                            for (std::size_t r = m_min; r < m_max; ++r) {
                                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = sign * y_sp[r];
                            }
                            for (std::size_t r = m_max; r < n_out; ++r) {
                                jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                            }
                        }
                    };
#ifdef _OPENMP
                    if (sparse_mono_cols.size() >= 4 && nthreads_sp > 1) {
#pragma omp parallel num_threads(nthreads_sp)
                        {
                            std::vector<double> y_sp;
#pragma omp for schedule(dynamic, 4)
                            for (std::ptrdiff_t si = 0; si < static_cast<std::ptrdiff_t>(sparse_mono_cols.size()); ++si) {
                                run_mono_sparse_col(static_cast<std::size_t>(si), y_sp);
                            }
                        }
                    } else
#endif
                    {
                        std::vector<double> y_sp;
                        for (std::size_t si = 0; si < sparse_mono_cols.size(); ++si) {
                            run_mono_sparse_col(si, y_sp);
                        }
                    }
                }
                const std::size_t n_act = act_cols.size();
                if (n_act == 0) return;

                if (n_act == 1) {
                    const std::size_t c0 = act_cols[0];
                    const std::int64_t col = cols[c0];
                    if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
                    std::vector<double> out_buf(n_out, 0.0);
                    const double* dI_row = dI_mat + c0 * n_refl;
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::size_t m0 = s_mlo_p[s];
                        const std::size_t m1 = s_mhi_p[s];
                        if (m1 <= m0) continue;
                        const double w = dI_row[r_idx[s]];
                        if (w == 0.0) continue;
                        const double* wp = wphi_p + s_woff_p[s];
                        double* dst = out_buf.data() + m0;
                        const std::size_t mlen = m1 - m0;
                        for (std::size_t q = 0; q < mlen; ++q) dst[q] += w * wp[q];
                    }
                    const std::size_t cu = static_cast<std::size_t>(col);
                    if (accumulate) {
                        for (std::size_t r = 0; r < n_out; ++r) jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] += sign * out_buf[r];
                    } else {
                        for (std::size_t r = 0; r < n_out; ++r) jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = sign * out_buf[r];
                    }
                    return;
                }

                static thread_local std::vector<double> mono_dI_T;
                static thread_local std::vector<std::uint8_t> mono_dI_nz;
                if (mono_dI_T.size() < n_refl * kMonoColBlk) mono_dI_T.resize(n_refl * kMonoColBlk);
                if (mono_dI_nz.size() < n_refl) mono_dI_nz.resize(n_refl);
                double* const dI_T_m = mono_dI_T.data();
                std::uint8_t* const dI_nz_m = mono_dI_nz.data();

                for (std::size_t c0 = 0; c0 < n_act; c0 += kMonoColBlk) {
                    const std::size_t k_cnt = std::min(kMonoColBlk, n_act - c0);
                    bool cols_contig = (cols[act_cols[c0]] >= 0 && static_cast<std::size_t>(cols[act_cols[c0]]) + k_cnt <= jac_cols);
                    const std::size_t c_base = cols_contig ? static_cast<std::size_t>(cols[act_cols[c0]]) : 0;
                    if (cols_contig) {
                        for (std::size_t b = 1; b < k_cnt; ++b) {
                            if (cols[act_cols[c0 + b]] != static_cast<std::int64_t>(c_base + b)) {
                                cols_contig = false;
                                break;
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads_sp) schedule(static) if (n_refl >= 1024 && nthreads_sp > 1)
#endif
                    for (std::ptrdiff_t ri_p = 0; ri_p < static_cast<std::ptrdiff_t>(n_refl); ++ri_p) {
                        const std::size_t ri = static_cast<std::size_t>(ri_p);
                        double* __restrict__ dst = dI_T_m + ri * kMonoColBlk;
                        std::uint8_t nz = 0;
                        for (std::size_t b = 0; b < k_cnt; ++b) {
                            const double v = dI_mat[act_cols[c0 + b] * n_refl + ri];
                            dst[b] = v;
                            if (v != 0.0) nz = 1;
                        }
                        for (std::size_t b = k_cnt; b < kMonoColBlk; ++b) dst[b] = 0.0;
                        dI_nz_m[ri] = nz;
                    }

                    auto run_mtile = [&](std::size_t t, std::vector<double>& y_blk) {
                        const std::size_t m_t0 = t * kMTile;
                        const std::size_t m_t1 = std::min(n_out, m_t0 + kMTile);
                        const std::size_t mlen_t = m_t1 - m_t0;
                        y_blk.assign(mlen_t * kMonoColBlk, 0.0);
                        double* __restrict__ y_base = y_blk.data();
                        const std::size_t sb = m_offs_p[t];
                        const std::size_t se = m_offs_p[t + 1];
                        for (std::size_t si = sb; si < se; ++si) {
                            const std::size_t s = m_flat_p[si];
                            const std::int64_t ri = r_idx[s];
                            if (dI_nz_m[static_cast<std::size_t>(ri)] == 0) continue;
                            const std::size_t sm0 = s_mlo_p[s];
                            const std::size_t sm1 = s_mhi_p[s];
                            const std::size_t q_beg = std::max(sm0, m_t0);
                            const std::size_t q_end = std::min(sm1, m_t1);
                            if (q_end <= q_beg) continue;
                            const std::size_t qlen = q_end - q_beg;
                            const std::size_t toff = q_beg - m_t0;
                            const double* __restrict__ wp = wphi_p + s_woff_p[s] + (q_beg - sm0);
                            const double* __restrict__ w_row = dI_T_m + static_cast<std::size_t>(ri) * kMonoColBlk;
                            std::size_t q = 0;
                            for (; q + 4 <= qlen; q += 4) {
                                const double p0 = wp[q + 0], p1 = wp[q + 1], p2 = wp[q + 2], p3 = wp[q + 3];
                                double* __restrict__ d0 = y_base + (toff + q) * kMonoColBlk;
                                double* __restrict__ d1 = d0 + kMonoColBlk;
                                double* __restrict__ d2 = d0 + 2 * kMonoColBlk;
                                double* __restrict__ d3 = d0 + 3 * kMonoColBlk;
                                for (std::size_t b = 0; b < kMonoColBlk; ++b) {
                                    const double wb = w_row[b];
                                    d0[b] += p0 * wb;
                                    d1[b] += p1 * wb;
                                    d2[b] += p2 * wb;
                                    d3[b] += p3 * wb;
                                }
                            }
                            for (; q < qlen; ++q) {
                                const double pv = wp[q];
                                double* __restrict__ dst = y_base + (toff + q) * kMonoColBlk;
                                for (std::size_t b = 0; b < kMonoColBlk; ++b) dst[b] += pv * w_row[b];
                            }
                        }
                        if (cols_contig) {
                            for (std::size_t m = 0; m < mlen_t; ++m) {
                                const double* __restrict__ src = y_base + m * kMonoColBlk;
                                double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + m_t0 + m) * jac_cols + c_base;
                                if (accumulate) {
                                    for (std::size_t b = 0; b < k_cnt; ++b) dst_row[b] += sign * src[b];
                                } else {
                                    for (std::size_t b = 0; b < k_cnt; ++b) dst_row[b] = sign * src[b];
                                }
                            }
                        } else {
                            for (std::size_t m = 0; m < mlen_t; ++m) {
                                const double* __restrict__ src = y_base + m * kMonoColBlk;
                                double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + m_t0 + m) * jac_cols;
                                for (std::size_t b = 0; b < k_cnt; ++b) {
                                    const std::int64_t col = cols[act_cols[c0 + b]];
                                    if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                        if (accumulate) dst_row[static_cast<std::size_t>(col)] += sign * src[b];
                                        else dst_row[static_cast<std::size_t>(col)] = sign * src[b];
                                    }
                                }
                            }
                        }
                    };

#ifdef _OPENMP
                    if (n_mtiles >= 2 && nthreads_sp > 1) {
#pragma omp parallel num_threads(nthreads_sp)
                        {
                            std::vector<double> y_blk;
#pragma omp for schedule(dynamic, 1)
                            for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n_mtiles); ++t) {
                                run_mtile(static_cast<std::size_t>(t), y_blk);
                            }
                        }
                    } else
#endif
                    {
                        std::vector<double> y_blk;
                        for (std::size_t t = 0; t < n_mtiles; ++t) run_mtile(t, y_blk);
                    }
                }
                return;
            }
        }
    }

    const bool direct_ident_grid = (
        g.sort_idx == nullptr && g.interp_idx == nullptr && g.fit_mask_idx == nullptr
        && static_cast<std::size_t>(row_hi - row_lo) >= n_x_calc
    );
    const bool direct_fit_mask_grid = (
        !direct_ident_grid
        && g.sort_idx == nullptr && g.interp_idx == nullptr && g.fit_mask_idx != nullptr
    );
    const bool direct_interp_grid = (
        !direct_ident_grid && !direct_fit_mask_grid
        && g.sort_idx == nullptr && g.interp_idx != nullptr && g.interp_w != nullptr
    );
    const std::size_t kXTileEff = (n_cols > 32 && !direct_interp_grid) ? 32 : 64;
    const std::size_t n_xtiles = (n_x_calc + kXTileEff - 1) / kXTileEff;
    const std::size_t n_work = static_cast<std::size_t>(row_hi - row_lo);
    const std::size_t n_copy = direct_fit_mask_grid ? std::min(n_work, g.n_fit) : 0;
    const bool heavy_fit_mask = (direct_fit_mask_grid && n_copy * 4 < n_x_calc * 3);

    struct SbdTileCache {
        bool valid = false;
        std::size_t k_xtile = 0;
        std::size_t n_x = 0;
        std::size_t n_slices = 0;
        std::size_t n_copy = 0;
        bool fit_mask_mode = false;
        std::vector<std::int64_t> prev_i_lo;
        std::vector<std::int64_t> prev_i_hi;
        std::vector<std::int64_t> prev_fmask;
        std::vector<std::int64_t> x_to_out;
        std::vector<std::size_t> tile_offs;
        std::vector<std::size_t> tile_flat;
        std::vector<std::size_t> prev_r_idx;
        std::size_t prev_n_refl = 0;
        std::vector<std::size_t> refl_slice_offs;
        std::vector<std::size_t> refl_slice_ids;
    };
    static thread_local SbdTileCache tile_cache;
    const bool tile_cache_hit = (
        tile_cache.valid
        && tile_cache.k_xtile == kXTileEff
        && tile_cache.n_x == n_x_calc
        && tile_cache.n_slices == n_slices
        && tile_cache.fit_mask_mode == direct_fit_mask_grid
        && (!direct_fit_mask_grid || (
            tile_cache.n_copy == n_copy
            && std::equal(g.fit_mask_idx, g.fit_mask_idx + n_copy, tile_cache.prev_fmask.data())
        ))
        && std::equal(i_lo, i_lo + n_slices, tile_cache.prev_i_lo.data())
        && std::equal(i_hi, i_hi + n_slices, tile_cache.prev_i_hi.data())
    );
    if (!tile_cache_hit) {
        tile_cache.valid = false;
        tile_cache.k_xtile = kXTileEff;
        tile_cache.n_x = n_x_calc;
        tile_cache.n_slices = n_slices;
        tile_cache.n_copy = n_copy;
        tile_cache.fit_mask_mode = direct_fit_mask_grid;
        tile_cache.prev_i_lo.assign(i_lo, i_lo + n_slices);
        tile_cache.prev_i_hi.assign(i_hi, i_hi + n_slices);
        if (direct_fit_mask_grid) {
            tile_cache.prev_fmask.assign(g.fit_mask_idx, g.fit_mask_idx + n_copy);
            tile_cache.x_to_out.assign(n_x_calc, -1);
            for (std::size_t r = 0; r < n_copy; ++r) {
                const std::int64_t xi = g.fit_mask_idx[r];
                if (xi >= 0 && static_cast<std::size_t>(xi) < n_x_calc) {
                    tile_cache.x_to_out[static_cast<std::size_t>(xi)] = static_cast<std::int64_t>(r);
                }
            }
        } else {
            tile_cache.prev_fmask.clear();
            tile_cache.x_to_out.clear();
        }
        static thread_local std::vector<std::size_t> t_counts;
        static thread_local std::vector<std::size_t> t_cursor;
        t_counts.assign(n_xtiles, 0);
        if (n_xtiles > 0) {
            for (std::size_t s = 0; s < n_slices; ++s) {
                const std::int64_t lo = i_lo[s];
                const std::int64_t hi = i_hi[s];
                if (hi <= lo) continue;
                const std::size_t t0 = static_cast<std::size_t>(std::max<std::int64_t>(0, lo)) / kXTileEff;
                const std::size_t t1 = std::min(n_xtiles - 1, static_cast<std::size_t>(std::max<std::int64_t>(0, hi - 1)) / kXTileEff);
                for (std::size_t t = t0; t <= t1; ++t) {
                    ++t_counts[t];
                }
            }
        }
        tile_cache.tile_offs.resize(n_xtiles + 1);
        tile_cache.tile_offs[0] = 0;
        for (std::size_t t = 0; t < n_xtiles; ++t) {
            tile_cache.tile_offs[t + 1] = tile_cache.tile_offs[t] + t_counts[t];
        }
        tile_cache.tile_flat.resize(tile_cache.tile_offs[n_xtiles]);
        if (n_xtiles > 0) {
            t_cursor.assign(tile_cache.tile_offs.begin(), tile_cache.tile_offs.begin() + static_cast<std::ptrdiff_t>(n_xtiles));
            for (std::size_t s = 0; s < n_slices; ++s) {
                const std::int64_t lo = i_lo[s];
                const std::int64_t hi = i_hi[s];
                if (hi <= lo) continue;
                const std::size_t t0 = static_cast<std::size_t>(std::max<std::int64_t>(0, lo)) / kXTileEff;
                const std::size_t t1 = std::min(n_xtiles - 1, static_cast<std::size_t>(std::max<std::int64_t>(0, hi - 1)) / kXTileEff);
                for (std::size_t t = t0; t <= t1; ++t) {
                    tile_cache.tile_flat[t_cursor[t]++] = s;
                }
            }
        }
        tile_cache.valid = true;
    }
#ifdef _OPENMP
    const int nthreads = clamp_threads();
#endif
    const std::int64_t* const x_to_out_ptr = tile_cache.x_to_out.data();
    const std::size_t* const tile_offs_ptr = tile_cache.tile_offs.data();
    const std::size_t* const tile_flat_ptr = tile_cache.tile_flat.data();

    std::vector<std::size_t> active_dense_cols;
    std::vector<std::int64_t> dense_cols_buf;
    std::vector<std::size_t> sparse_cols_list;
    std::vector<std::int64_t> zero_cols_list;
    bool use_dense_remap = false;
    if (n_cols >= 4 && n_refl >= 64) {
        std::vector<std::size_t> col_nnz(n_cols, 0);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
            const double* row = dI_mat + static_cast<std::size_t>(c) * n_refl;
            std::size_t cnt = 0;
            for (std::size_t ri = 0; ri < n_refl; ++ri) {
                if (row[ri] != 0.0) ++cnt;
            }
            col_nnz[static_cast<std::size_t>(c)] = cnt;
        }
        active_dense_cols.reserve(n_cols);
        for (std::size_t c = 0; c < n_cols; ++c) {
            const std::size_t nnz = col_nnz[c];
            if (nnz == 0) {
                zero_cols_list.push_back(cols[c]);
            } else if (nnz * 5 <= n_refl) {
                sparse_cols_list.push_back(c);
            } else {
                active_dense_cols.push_back(c);
            }
        }
        if (!zero_cols_list.empty() || !sparse_cols_list.empty()) {
            use_dense_remap = true;
            dense_cols_buf.resize(active_dense_cols.size());
            for (std::size_t k = 0; k < active_dense_cols.size(); ++k) {
                dense_cols_buf[k] = cols[active_dense_cols[k]];
            }
            if (!accumulate && !zero_cols_list.empty()) {
                const std::size_t n_work_z = static_cast<std::size_t>(row_hi - row_lo);
                const std::size_t n_out_z = (g.interp_idx != nullptr)
                    ? ((g.fit_mask_idx != nullptr) ? std::min(n_work_z, g.n_fit) : std::min(n_work_z, g.n_interp))
                    : ((g.fit_mask_idx != nullptr) ? std::min(n_work_z, g.n_fit) : n_work_z);
                for (std::int64_t col_z : zero_cols_list) {
                    if (col_z < 0 || static_cast<std::size_t>(col_z) >= jac_cols) continue;
                    const std::size_t cu = static_cast<std::size_t>(col_z);
                    for (std::size_t r = 0; r < n_out_z; ++r) {
                        jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = 0.0;
                    }
                }
            }
            if (!sparse_cols_list.empty()) {
                const bool rmap_ok = (
                    tile_cache.prev_n_refl == n_refl
                    && tile_cache.refl_slice_offs.size() == n_refl + 1
                    && tile_cache.prev_r_idx.size() == n_slices
                    && std::equal(r_idx, r_idx + n_slices, tile_cache.prev_r_idx.data())
                );
                if (!rmap_ok) {
                    tile_cache.prev_n_refl = n_refl;
                    tile_cache.prev_r_idx.assign(r_idx, r_idx + n_slices);
                    tile_cache.refl_slice_offs.assign(n_refl + 1, 0);
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::int64_t ri = r_idx[s];
                        if (ri >= 0 && static_cast<std::size_t>(ri) < n_refl && i_hi[s] > i_lo[s]) {
                            ++tile_cache.refl_slice_offs[static_cast<std::size_t>(ri) + 1];
                        }
                    }
                    for (std::size_t ri = 0; ri < n_refl; ++ri) {
                        tile_cache.refl_slice_offs[ri + 1] += tile_cache.refl_slice_offs[ri];
                    }
                    tile_cache.refl_slice_ids.resize(tile_cache.refl_slice_offs[n_refl]);
                    std::vector<std::size_t> r_cur(tile_cache.refl_slice_offs.begin(), tile_cache.refl_slice_offs.begin() + static_cast<std::ptrdiff_t>(n_refl));
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::int64_t ri = r_idx[s];
                        if (ri >= 0 && static_cast<std::size_t>(ri) < n_refl && i_hi[s] > i_lo[s]) {
                            tile_cache.refl_slice_ids[r_cur[static_cast<std::size_t>(ri)]++] = s;
                        }
                    }
                }
                const std::size_t* __restrict__ rs_offs = tile_cache.refl_slice_offs.data();
                const std::size_t* __restrict__ rs_ids = tile_cache.refl_slice_ids.data();
                bool use_mono_sparse = false;
                bool use_mono_ident = false;
                std::size_t n_out_sp = 0;
                std::vector<std::int64_t> out_idx0_sp;
                std::vector<double> out_w0_sp, out_w1_sp;
                if (direct_ident_grid) {
                    n_out_sp = n_x_calc;
                    if (n_out_sp > 0) {
                        use_mono_sparse = true;
                        use_mono_ident = true;
                    }
                } else if (direct_interp_grid) {
                    const std::size_t n_work_sp = static_cast<std::size_t>(row_hi - row_lo);
                    n_out_sp = (g.fit_mask_idx != nullptr) ? std::min(n_work_sp, g.n_fit) : std::min(n_work_sp, g.n_interp);
                    if (n_out_sp > 0) {
                        out_idx0_sp.resize(n_out_sp);
                        out_w0_sp.resize(n_out_sp);
                        out_w1_sp.resize(n_out_sp);
                        use_mono_sparse = true;
                        std::int64_t prev_i0 = -1;
                        for (std::size_t r = 0; r < n_out_sp; ++r) {
                            const std::size_t src_i = (g.fit_mask_idx != nullptr) ? static_cast<std::size_t>(g.fit_mask_idx[r]) : r;
                            const std::int64_t idx = g.interp_idx[src_i];
                            if (idx < 0 || static_cast<std::size_t>(idx) >= n_x_calc || idx < prev_i0) {
                                use_mono_sparse = false;
                                break;
                            }
                            prev_i0 = idx;
                            out_idx0_sp[r] = idx;
                            const double w = g.interp_w[src_i];
                            if (w == 0.0 || static_cast<std::size_t>(idx + 1) >= n_x_calc) {
                                out_w0_sp[r] = 1.0;
                                out_w1_sp[r] = 0.0;
                            } else if (w == 1.0) {
                                out_w0_sp[r] = 0.0;
                                out_w1_sp[r] = 1.0;
                            } else {
                                out_w0_sp[r] = 1.0 - w;
                                out_w1_sp[r] = w;
                            }
                        }
                    }
                }
                if (use_mono_sparse) {
                    if (!accumulate) {
                        std::vector<std::size_t> sp_cu;
                        sp_cu.reserve(sparse_cols_list.size());
                        for (std::size_t sp_i = 0; sp_i < sparse_cols_list.size(); ++sp_i) {
                            const std::int64_t col = cols[sparse_cols_list[sp_i]];
                            if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                sp_cu.push_back(static_cast<std::size_t>(col));
                            }
                        }
                        std::sort(sp_cu.begin(), sp_cu.end());
                        const std::size_t n_sp_cu = sp_cu.size();
                        const std::size_t* __restrict__ sp_cu_p = sp_cu.data();
                        const bool cu_contig = (n_sp_cu > 0 && sp_cu.back() - sp_cu.front() + 1 == n_sp_cu);
                        const std::size_t cu0 = cu_contig ? sp_cu.front() : 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_out_sp >= 1024 && nthreads > 1)
#endif
                        for (std::ptrdiff_t rp = 0; rp < static_cast<std::ptrdiff_t>(n_out_sp); ++rp) {
                            double* __restrict__ drow = jac_data + (static_cast<std::size_t>(row_lo) + static_cast<std::size_t>(rp)) * jac_cols;
                            if (cu_contig) {
                                std::memset(drow + cu0, 0, n_sp_cu * sizeof(double));
                            } else {
                                for (std::size_t k = 0; k < n_sp_cu; ++k) drow[sp_cu_p[k]] = 0.0;
                            }
                        }
                    }
                    auto run_mono_sp = [&](std::size_t sp_i, std::vector<double>& y_loc) {
                        const std::size_t c_orig = sparse_cols_list[sp_i];
                        const std::int64_t col = cols[c_orig];
                        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
                        const std::size_t cu = static_cast<std::size_t>(col);
                        const double* __restrict__ dI_row = dI_mat + c_orig * n_refl;
                        std::size_t x_min = n_x_calc;
                        std::size_t x_max = 0;
                        for (std::size_t ri = 0; ri < n_refl; ++ri) {
                            if (dI_row[ri] == 0.0) continue;
                            const std::size_t sb = rs_offs[ri], se = rs_offs[ri + 1];
                            for (std::size_t si = sb; si < se; ++si) {
                                const std::size_t s = rs_ids[si];
                                const std::size_t q_beg = static_cast<std::size_t>(std::max<std::int64_t>(0, i_lo[s]));
                                const std::size_t q_end = static_cast<std::size_t>(std::min<std::int64_t>(static_cast<std::int64_t>(n_x_calc), i_hi[s]));
                                if (q_end > q_beg) {
                                    if (q_beg < x_min) x_min = q_beg;
                                    if (q_end > x_max) x_max = q_end;
                                }
                            }
                        }
                        if (x_max <= x_min) return;
                        const std::size_t x_span = x_max - x_min;
                        y_loc.assign(x_span, 0.0);
                        double* __restrict__ yl = y_loc.data();
                        for (std::size_t ri = 0; ri < n_refl; ++ri) {
                            const double w = dI_row[ri];
                            if (w == 0.0) continue;
                            const std::size_t sb = rs_offs[ri], se = rs_offs[ri + 1];
                            for (std::size_t si = sb; si < se; ++si) {
                                const std::size_t s = rs_ids[si];
                                const std::int64_t lo = i_lo[s];
                                const std::int64_t hi = i_hi[s];
                                const std::size_t q_beg = static_cast<std::size_t>(std::max<std::int64_t>(0, lo));
                                const std::size_t q_end = static_cast<std::size_t>(std::min<std::int64_t>(static_cast<std::int64_t>(n_x_calc), hi));
                                if (q_end <= q_beg) continue;
                                const double ws = w * scale_x[s];
                                const double* __restrict__ phi_s = phi_pool + phi_off[s] + (q_beg - static_cast<std::size_t>(lo));
                                double* __restrict__ yd = yl + (q_beg - x_min);
                                const std::size_t qlen = q_end - q_beg;
                                for (std::size_t q = 0; q < qlen; ++q) {
                                    yd[q] += ws * phi_s[q];
                                }
                            }
                        }
                        if (use_mono_ident) {
                            for (std::size_t x = x_min; x < x_max; ++x) {
                                const double v = yl[x - x_min];
                                if (accumulate) {
                                    jac_data[(static_cast<std::size_t>(row_lo) + x) * jac_cols + cu] += sign * v;
                                } else if (v != 0.0) {
                                    jac_data[(static_cast<std::size_t>(row_lo) + x) * jac_cols + cu] = sign * v;
                                }
                            }
                        } else {
                            const std::int64_t x_lo_q = (x_min > 0) ? static_cast<std::int64_t>(x_min - 1) : 0;
                            const std::int64_t x_hi_q = static_cast<std::int64_t>(x_max);
                            const auto it_b = std::lower_bound(out_idx0_sp.begin(), out_idx0_sp.end(), x_lo_q);
                            const auto it_e = std::lower_bound(it_b, out_idx0_sp.end(), x_hi_q);
                            const std::size_t m_beg = static_cast<std::size_t>(it_b - out_idx0_sp.begin());
                            const std::size_t m_end = static_cast<std::size_t>(it_e - out_idx0_sp.begin());
                            const std::int64_t* __restrict__ idx0_p = out_idx0_sp.data();
                            const double* __restrict__ w0_p = out_w0_sp.data();
                            const double* __restrict__ w1_p = out_w1_sp.data();
                            for (std::size_t r = m_beg; r < m_end; ++r) {
                                const std::int64_t i0 = idx0_p[r];
                                double v = 0.0;
                                if (i0 >= static_cast<std::int64_t>(x_min) && i0 < x_hi_q) {
                                    v += w0_p[r] * yl[static_cast<std::size_t>(i0) - x_min];
                                }
                                const std::int64_t i1 = i0 + 1;
                                if (i1 >= static_cast<std::int64_t>(x_min) && i1 < x_hi_q && w1_p[r] != 0.0) {
                                    v += w1_p[r] * yl[static_cast<std::size_t>(i1) - x_min];
                                }
                                if (accumulate) {
                                    jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] += sign * v;
                                } else if (v != 0.0) {
                                    jac_data[(static_cast<std::size_t>(row_lo) + r) * jac_cols + cu] = sign * v;
                                }
                            }
                        }
                    };
#ifdef _OPENMP
                    if (sparse_cols_list.size() >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
                        {
                            std::vector<double> y_loc;
#pragma omp for schedule(dynamic, 4)
                            for (std::ptrdiff_t si = 0; si < static_cast<std::ptrdiff_t>(sparse_cols_list.size()); ++si) {
                                run_mono_sp(static_cast<std::size_t>(si), y_loc);
                            }
                        }
                    } else
#endif
                    {
                        std::vector<double> y_loc;
                        for (std::size_t si = 0; si < sparse_cols_list.size(); ++si) {
                            run_mono_sp(si, y_loc);
                        }
                    }
                } else {
                auto run_sparse_col = [&](std::size_t sp_i, std::vector<double>& y_sp, std::vector<double>& ts, std::vector<double>& ti) {
                    const std::size_t c_orig = sparse_cols_list[sp_i];
                    const std::int64_t col = cols[c_orig];
                    if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
                    y_sp.assign(n_x_calc, 0.0);
                    const double* __restrict__ dI_row = dI_mat + c_orig * n_refl;
                    for (std::size_t ri = 0; ri < n_refl; ++ri) {
                        const double w = dI_row[ri];
                        if (w == 0.0) continue;
                        const std::size_t sb = rs_offs[ri], se = rs_offs[ri + 1];
                        for (std::size_t si = sb; si < se; ++si) {
                            const std::size_t s = rs_ids[si];
                            const std::int64_t lo = i_lo[s];
                            const std::int64_t hi = i_hi[s];
                            const std::size_t q_beg = static_cast<std::size_t>(std::max<std::int64_t>(0, lo));
                            const std::size_t q_end = static_cast<std::size_t>(std::min<std::int64_t>(static_cast<std::int64_t>(n_x_calc), hi));
                            if (q_end <= q_beg) continue;
                            const double ws = w * scale_x[s];
                            const double* __restrict__ phi_s = phi_pool + phi_off[s] + (q_beg - static_cast<std::size_t>(lo));
                            double* __restrict__ yd = y_sp.data() + q_beg;
                            const std::size_t qlen = q_end - q_beg;
                            for (std::size_t q = 0; q < qlen; ++q) {
                                yd[q] += ws * phi_s[q];
                            }
                        }
                    }
                    scatter_to_work_grid_col(y_sp.data(), n_x_calc, g, jac_data, jac_cols, row_lo, row_hi, col, sign, accumulate, ts, ti);
                };
#ifdef _OPENMP
                if (sparse_cols_list.size() >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
                    {
                        std::vector<double> y_sp, ts, ti;
#pragma omp for schedule(dynamic, 1)
                        for (std::ptrdiff_t si = 0; si < static_cast<std::ptrdiff_t>(sparse_cols_list.size()); ++si) {
                            run_sparse_col(static_cast<std::size_t>(si), y_sp, ts, ti);
                        }
                    }
                } else
#endif
                {
                    std::vector<double> y_sp, ts, ti;
                    for (std::size_t si = 0; si < sparse_cols_list.size(); ++si) {
                        run_sparse_col(si, y_sp, ts, ti);
                    }
                }
                }
            }
        }
    }
    const std::size_t n_eff_cols = use_dense_remap ? active_dense_cols.size() : n_cols;
    if (n_eff_cols == 0) return;
    const std::int64_t* eff_cols_ptr = use_dense_remap ? dense_cols_buf.data() : cols;

    std::vector<double> y_all;
    if (!direct_ident_grid && !direct_fit_mask_grid && !direct_interp_grid) {
        y_all.assign(n_eff_cols * n_x_calc, 0.0);
    }
    const std::size_t n_interp_out = direct_interp_grid
        ? ((g.fit_mask_idx != nullptr) ? std::min(n_work, g.n_fit) : std::min(n_work, g.n_interp))
        : 0;
    static thread_local std::vector<double> y_calc_T;

    static thread_local std::vector<double> dI_T;
    static thread_local std::vector<std::uint8_t> dI_nz;

    auto run_with_kblk = [&]<std::size_t kColBlk, std::size_t kXTile>() {
        if (direct_interp_grid && y_calc_T.size() < n_x_calc * kColBlk) {
            y_calc_T.resize(n_x_calc * kColBlk);
        }
        double* const y_calc_T_ptr = direct_interp_grid ? y_calc_T.data() : nullptr;
        auto run_xtile = [&](std::size_t t, std::size_t c0, std::size_t k_cnt, bool cols_contig, std::size_t c_base, const double* __restrict__ dI_T_loc, const std::uint8_t* __restrict__ dI_nz_loc, std::vector<double>& y_blk) {
            const std::size_t x0 = t * kXTile;
            const std::size_t x1 = std::min(n_x_calc, x0 + kXTile);
            const std::size_t xlen = x1 - x0;
            const std::size_t s_beg = tile_offs_ptr[t];
            const std::size_t s_end = tile_offs_ptr[t + 1];
            y_blk.resize(xlen * kColBlk);
            std::fill_n(y_blk.data(), xlen * kColBlk, 0.0);
            double* __restrict__ y_base = y_blk.data();
            for (std::size_t si = s_beg; si < s_end; ++si) {
                const std::size_t s = tile_flat_ptr[si];
                const std::int64_t ri = r_idx[s];
                if (dI_nz_loc[static_cast<std::size_t>(ri)] == 0) continue;
                const std::int64_t lo = i_lo[s];
                const std::int64_t hi = i_hi[s];
                const std::size_t q_beg = static_cast<std::size_t>(std::max<std::int64_t>(lo, static_cast<std::int64_t>(x0)));
                const std::size_t q_end = static_cast<std::size_t>(std::min<std::int64_t>(hi, static_cast<std::int64_t>(x1)));
                if (q_end <= q_beg) continue;
                const std::size_t qlen = q_end - q_beg;
                const std::size_t tile_off = q_beg - x0;
                const double* __restrict__ phi_sub = phi_pool + phi_off[s] + (q_beg - static_cast<std::size_t>(lo));
                const double sx = scale_x[s];
                const double* __restrict__ w_row = dI_T_loc + static_cast<std::size_t>(ri) * kColBlk;
                alignas(32) double ws[kColBlk];
                for (std::size_t b = 0; b < kColBlk; ++b) {
                    ws[b] = sx * w_row[b];
                }
                if (heavy_fit_mask) {
                    for (std::size_t q = 0; q < qlen; ++q) {
                        if (x_to_out_ptr[q_beg + q] < 0) continue;
                        const double pv = phi_sub[q];
                        double* __restrict__ dst = y_base + (tile_off + q) * kColBlk;
                        for (std::size_t b = 0; b < kColBlk; ++b) {
                            dst[b] += pv * ws[b];
                        }
                    }
                } else {
                    std::size_t q = 0;
                    for (; q + 4 <= qlen; q += 4) {
                        const double p0 = phi_sub[q];
                        const double p1 = phi_sub[q + 1];
                        const double p2 = phi_sub[q + 2];
                        const double p3 = phi_sub[q + 3];
                        double* __restrict__ d0 = y_base + (tile_off + q) * kColBlk;
                        double* __restrict__ d1 = d0 + kColBlk;
                        double* __restrict__ d2 = d0 + 2 * kColBlk;
                        double* __restrict__ d3 = d0 + 3 * kColBlk;
                        for (std::size_t b = 0; b < kColBlk; ++b) {
                            const double wb = ws[b];
                            d0[b] += p0 * wb;
                            d1[b] += p1 * wb;
                            d2[b] += p2 * wb;
                            d3[b] += p3 * wb;
                        }
                    }
                    for (; q < qlen; ++q) {
                        const double pv = phi_sub[q];
                        double* __restrict__ dst = y_base + (tile_off + q) * kColBlk;
                        for (std::size_t b = 0; b < kColBlk; ++b) {
                            dst[b] += pv * ws[b];
                        }
                    }
                }
            }
            if (direct_ident_grid) {
                if (cols_contig) {
                    for (std::size_t x = 0; x < xlen; ++x) {
                        const double* __restrict__ src = y_base + x * kColBlk;
                        double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + x0 + x) * jac_cols + c_base;
                        if (accumulate) {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                dst_row[b] += sign * src[b];
                            }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                dst_row[b] = sign * src[b];
                            }
                        }
                    }
                } else {
                    for (std::size_t x = 0; x < xlen; ++x) {
                        const double* __restrict__ src = y_base + x * kColBlk;
                        double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + x0 + x) * jac_cols;
                        if (accumulate) {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    dst_row[static_cast<std::size_t>(col)] += sign * src[b];
                                }
                            }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    dst_row[static_cast<std::size_t>(col)] = sign * src[b];
                                }
                            }
                        }
                    }
                }
            } else if (direct_fit_mask_grid) {
                if (cols_contig) {
                    for (std::size_t x = 0; x < xlen; ++x) {
                        const std::int64_t out_r = x_to_out_ptr[x0 + x];
                        if (out_r < 0) continue;
                        const double* __restrict__ src = y_base + x * kColBlk;
                        double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + static_cast<std::size_t>(out_r)) * jac_cols + c_base;
                        if (accumulate) {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                dst_row[b] += sign * src[b];
                            }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                dst_row[b] = sign * src[b];
                            }
                        }
                    }
                } else {
                    for (std::size_t x = 0; x < xlen; ++x) {
                        const std::int64_t out_r = x_to_out_ptr[x0 + x];
                        if (out_r < 0) continue;
                        const double* __restrict__ src = y_base + x * kColBlk;
                        double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + static_cast<std::size_t>(out_r)) * jac_cols;
                        if (accumulate) {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    dst_row[static_cast<std::size_t>(col)] += sign * src[b];
                                }
                            }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    dst_row[static_cast<std::size_t>(col)] = sign * src[b];
                                }
                            }
                        }
                    }
                }
            } else if (direct_interp_grid) {
                std::memcpy(
                    y_calc_T_ptr + x0 * kColBlk,
                    y_base,
                    xlen * kColBlk * sizeof(double)
                );
            } else {
                for (std::size_t b = 0; b < k_cnt; ++b) {
                    double* dst_row = y_all.data() + (c0 + b) * n_x_calc + x0;
                    for (std::size_t x = 0; x < xlen; ++x) {
                        dst_row[x] = y_base[x * kColBlk + b];
                    }
                }
            }
        };

        const std::size_t need_dI = n_refl * kColBlk;
        if (dI_T.size() < need_dI) dI_T.resize(need_dI);
        if (dI_nz.size() < n_refl) dI_nz.resize(n_refl);
        double* const dI_T_mut = dI_T.data();
        std::uint8_t* const dI_nz_mut = dI_nz.data();
        for (std::size_t c0 = 0; c0 < n_eff_cols; c0 += kColBlk) {
            const std::size_t c1 = std::min(n_eff_cols, c0 + kColBlk);
            const std::size_t k_cnt = c1 - c0;
            bool cols_contig = (k_cnt > 0 && eff_cols_ptr[c0] >= 0 && static_cast<std::size_t>(eff_cols_ptr[c0]) + k_cnt <= jac_cols);
            const std::size_t c_base = cols_contig ? static_cast<std::size_t>(eff_cols_ptr[c0]) : 0;
            if (cols_contig) {
                for (std::size_t b = 1; b < k_cnt; ++b) {
                    if (eff_cols_ptr[c0 + b] != static_cast<std::int64_t>(c_base + b)) {
                        cols_contig = false;
                        break;
                    }
                }
            }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_refl >= 1024 && nthreads > 1)
#endif
            for (std::ptrdiff_t ri_p = 0; ri_p < static_cast<std::ptrdiff_t>(n_refl); ++ri_p) {
                const std::size_t ri = static_cast<std::size_t>(ri_p);
                double* __restrict__ dst = dI_T_mut + ri * kColBlk;
                std::uint8_t nz = 0;
                for (std::size_t b = 0; b < k_cnt; ++b) {
                    const std::size_t src_c = use_dense_remap ? active_dense_cols[c0 + b] : (c0 + b);
                    const double v = dI_mat[src_c * n_refl + ri];
                    dst[b] = v;
                    if (v != 0.0) nz = 1;
                }
                for (std::size_t b = k_cnt; b < kColBlk; ++b) {
                    dst[b] = 0.0;
                }
                dI_nz_mut[ri] = nz;
            }
#ifdef _OPENMP
            if (n_xtiles >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
                {
                    std::vector<double> y_blk;
#pragma omp for schedule(dynamic, 1)
                    for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n_xtiles); ++t) {
                        run_xtile(static_cast<std::size_t>(t), c0, k_cnt, cols_contig, c_base, dI_T_mut, dI_nz_mut, y_blk);
                    }
                }
            } else
#endif
            {
                std::vector<double> y_blk;
                for (std::size_t t = 0; t < n_xtiles; ++t) {
                    run_xtile(t, c0, k_cnt, cols_contig, c_base, dI_T_mut, dI_nz_mut, y_blk);
                }
            }
            if (direct_interp_grid && n_interp_out > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_interp_out >= 1024 && nthreads > 1)
#endif
                for (std::ptrdiff_t rp = 0; rp < static_cast<std::ptrdiff_t>(n_interp_out); ++rp) {
                    const std::size_t r = static_cast<std::size_t>(rp);
                    const std::size_t src_i = (g.fit_mask_idx != nullptr) ? static_cast<std::size_t>(g.fit_mask_idx[r]) : r;
                    const std::int64_t idx = g.interp_idx[src_i];
                    const double w = g.interp_w[src_i];
                    const double* __restrict__ y0 = y_calc_T_ptr + static_cast<std::size_t>(idx) * kColBlk;
                    double* __restrict__ dst_row = jac_data + (static_cast<std::size_t>(row_lo) + r) * jac_cols;
                    if (w == 0.0 || static_cast<std::size_t>(idx + 1) >= n_x_calc) {
                        if (cols_contig) {
                            double* __restrict__ d = dst_row + c_base;
                            if (accumulate) { for (std::size_t b = 0; b < k_cnt; ++b) d[b] += sign * y0[b]; }
                            else { for (std::size_t b = 0; b < k_cnt; ++b) d[b] = sign * y0[b]; }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    if (accumulate) dst_row[static_cast<std::size_t>(col)] += sign * y0[b];
                                    else dst_row[static_cast<std::size_t>(col)] = sign * y0[b];
                                }
                            }
                        }
                    } else if (w == 1.0) {
                        const double* __restrict__ y1 = y0 + kColBlk;
                        if (cols_contig) {
                            double* __restrict__ d = dst_row + c_base;
                            if (accumulate) { for (std::size_t b = 0; b < k_cnt; ++b) d[b] += sign * y1[b]; }
                            else { for (std::size_t b = 0; b < k_cnt; ++b) d[b] = sign * y1[b]; }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    if (accumulate) dst_row[static_cast<std::size_t>(col)] += sign * y1[b];
                                    else dst_row[static_cast<std::size_t>(col)] = sign * y1[b];
                                }
                            }
                        }
                    } else {
                        const double w0 = 1.0 - w;
                        const double* __restrict__ y1 = y0 + kColBlk;
                        if (cols_contig) {
                            double* __restrict__ d = dst_row + c_base;
                            if (accumulate) { for (std::size_t b = 0; b < k_cnt; ++b) d[b] += sign * (w0 * y0[b] + w * y1[b]); }
                            else { for (std::size_t b = 0; b < k_cnt; ++b) d[b] = sign * (w0 * y0[b] + w * y1[b]); }
                        } else {
                            for (std::size_t b = 0; b < k_cnt; ++b) {
                                const std::int64_t col = eff_cols_ptr[c0 + b];
                                if (col >= 0 && static_cast<std::size_t>(col) < jac_cols) {
                                    const double val = sign * (w0 * y0[b] + w * y1[b]);
                                    if (accumulate) dst_row[static_cast<std::size_t>(col)] += val;
                                    else dst_row[static_cast<std::size_t>(col)] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (kXTileEff == 32) {
        if (n_eff_cols <= 8) {
            run_with_kblk.template operator()<8, 32>();
        } else {
            run_with_kblk.template operator()<16, 32>();
        }
    } else {
        if (n_eff_cols <= 8) {
            run_with_kblk.template operator()<8, 64>();
        } else if (n_eff_cols <= 16) {
            run_with_kblk.template operator()<16, 64>();
        } else {
            run_with_kblk.template operator()<32, 64>();
        }
    }

    if (direct_ident_grid || direct_fit_mask_grid || direct_interp_grid) return;

#ifdef _OPENMP
    if (n_eff_cols >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_eff_cols); ++c) {
                const std::size_t cu = static_cast<std::size_t>(c);
                const std::int64_t col = eff_cols_ptr[cu];
                if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) continue;
                scatter_to_work_grid_col(
                    y_all.data() + cu * n_x_calc, n_x_calc, g, jac_data, jac_cols, row_lo, row_hi,
                    col, sign, accumulate, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> tmp_sorted, tmp_interp;
    for (std::size_t c = 0; c < n_eff_cols; ++c) {
        const std::int64_t col = eff_cols_ptr[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) continue;
        scatter_to_work_grid_col(
            y_all.data() + c * n_x_calc, n_x_calc, g, jac_data, jac_cols, row_lo, row_hi,
            col, sign, accumulate, tmp_sorted, tmp_interp);
    }
}

// 3. Site dF2 / dI column assembly from SF grad outputs (incl. exact dF2_docc)
void compute_site_dF2_cols_native(
    std::size_t n_cols,
    std::size_t n_refl,
    const NbArray3DConst<double>& dF2_dxyz_arr,
    const NbArray2DConst<double>& dF2_dbeq_arr,
    const NbArray3DConst<double>& dF2_du6_arr,
    const NbArray1DConst<double>& dF2_dflack_arr,
    const NbArray2DConst<double>& A_sites_arr,
    const NbArray2DConst<double>& B_sites_arr,
    const NbArray1DConst<double>& A01_arr,
    const NbArray1DConst<double>& A11_arr,
    const NbArray1DConst<double>& B01_arr,
    const NbArray1DConst<double>& B11_arr,
    double flack,
    bool has_flack,
    bool ignore_friedel,
    const NbArray2DConst<double>& f_re_sp_arr,
    const NbArray2DConst<double>& f_im_sp_arr,
    const NbArray1DConst<std::int32_t>& tgt_col_arr,
    const NbArray1DConst<std::int32_t>& tgt_kind_arr,   // 0=xyz, 1=beq, 2=u6, 3=flack, 4=occ
    const NbArray1DConst<std::int32_t>& tgt_site_arr,
    const NbArray1DConst<std::int32_t>& tgt_comp_arr,   // xyz:0..2, u6:0..5, occ:row in f_re_sp
    const NbArray1DConst<double>& tgt_coeff_arr,
    const NbArray1DConst<double>& refl_scale_arr,       // (N_refl,) multiplier onto dF2 (or empty -> 1.0)
    NbArray2DMut<double>& d_out_arr,
    std::optional<NbArray3DConst<double>> dF2_dstack_opt = std::nullopt
) {
    const std::size_t n_tgt = tgt_col_arr.shape(0);
    if (tgt_kind_arr.shape(0) != n_tgt || tgt_site_arr.shape(0) != n_tgt ||
        tgt_comp_arr.shape(0) != n_tgt || tgt_coeff_arr.shape(0) != n_tgt ||
        d_out_arr.shape(0) != n_cols || d_out_arr.shape(1) != n_refl) {
        throw std::invalid_argument("compute_site_dF2_cols shape mismatch");
    }
    if (n_cols == 0 || n_refl == 0) return;

    const bool has_refl_scale = (refl_scale_arr.shape(0) == n_refl);
    const double* d_xyz = dF2_dxyz_arr.data();
    const double* d_beq = dF2_dbeq_arr.data();
    const double* d_u6 = dF2_du6_arr.data();
    const double* d_flk = dF2_dflack_arr.data();
    const double* d_stk = dF2_dstack_opt ? dF2_dstack_opt->data() : nullptr;
    const double* A_sites = A_sites_arr.data();
    const double* B_sites = B_sites_arr.data();
    const double* A01 = A01_arr.data();
    const double* A11 = A11_arr.data();
    const double* B01 = B01_arr.data();
    const double* B11 = B11_arr.data();
    const double* f_re_sp = f_re_sp_arr.data();
    const double* f_im_sp = f_im_sp_arr.data();
    const std::int32_t* t_col = tgt_col_arr.data();
    const std::int32_t* t_kind = tgt_kind_arr.data();
    const std::int32_t* t_site = tgt_site_arr.data();
    const std::int32_t* t_comp = tgt_comp_arr.data();
    const double* t_coeff = tgt_coeff_arr.data();
    const double* r_scale = has_refl_scale ? refl_scale_arr.data() : nullptr;
    double* d_out = d_out_arr.data();

    // Group targets by local col_idx in [0, n_cols) for race-free column OpenMP
    std::vector<std::vector<std::size_t>> col_tgts(n_cols);
    for (std::size_t t = 0; t < n_tgt; ++t) {
        const std::int32_t c = t_col[t];
        if (c >= 0 && static_cast<std::size_t>(c) < n_cols && t_coeff[t] != 0.0) {
            col_tgts[static_cast<std::size_t>(c)].push_back(t);
        }
    }

    nb::gil_scoped_release release;

    auto run_col = [&](std::size_t c) {
        double* dst = d_out + c * n_refl;
        std::fill(dst, dst + n_refl, 0.0);
        for (const std::size_t t : col_tgts[c]) {
            const int kind = t_kind[t];
            const std::size_t s = static_cast<std::size_t>(t_site[t]);
            const std::size_t comp = static_cast<std::size_t>(t_comp[t]);
            const double w = t_coeff[t];
            if (kind == 0) {
                const double* src = d_xyz + (s * 3 + comp) * n_refl;
                for (std::size_t n = 0; n < n_refl; ++n) dst[n] += w * src[n];
            } else if (kind == 1) {
                const double* src = d_beq + s * n_refl;
                for (std::size_t n = 0; n < n_refl; ++n) dst[n] += w * src[n];
            } else if (kind == 2) {
                const double* src = d_u6 + (s * 6 + comp) * n_refl;
                for (std::size_t n = 0; n < n_refl; ++n) dst[n] += w * src[n];
            } else if (kind == 3) {
                for (std::size_t n = 0; n < n_refl; ++n) dst[n] += w * d_flk[n];
            } else if (kind == 4) {
                const double* As = A_sites + s * n_refl;
                const double* Bs = B_sites + s * n_refl;
                const double* fr_row = f_re_sp + comp * n_refl;
                const double* fi_row = f_im_sp + comp * n_refl;
                for (std::size_t n = 0; n < n_refl; ++n) {
                    const double df = chain_dF2_scalar(
                        A01[n], A11[n], B01[n], B11[n],
                        flack, has_flack, ignore_friedel,
                        fr_row[n], fi_row[n], As[n], Bs[n]);
                    dst[n] += w * df;
                }
            } else if (kind == 5 && d_stk != nullptr) {
                const double* src = d_stk + (s * 3 + comp) * n_refl;
                for (std::size_t n = 0; n < n_refl; ++n) dst[n] += w * src[n];
            }
        }
        if (has_refl_scale) {
            for (std::size_t n = 0; n < n_refl; ++n) {
                dst[n] *= r_scale[n];
            }
        }
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_cols >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
            run_col(static_cast<std::size_t>(c));
        }
        return;
    }
#endif
    for (std::size_t c = 0; c < n_cols; ++c) {
        run_col(c);
    }
}

// 4. Single-crystal Jacobian assembly (uses compute_site_dF2_cols logic + scale / scale_pks Dual chain rule)
void scr_assemble_jacobian_native(
    std::size_t n_refl,
    const NbArray1DConst<double>& m_obs_arr,
    const NbArray1DConst<double>& F2_arr,
    const NbArray1DConst<double>& spks_arr,
    double phase_scale,
    const NbArray1DConst<std::int64_t>& col_indices_arr,    // (N_cols,) global jac col
    const NbArray1DConst<std::int32_t>& col_kinds_arr,      // 0=dF2 (via dF2_cols), 1=scale, 2=scale_pks
    const NbArray1DConst<std::int32_t>& col_subidx_arr,     // index into dF2_cols or d_spks_cols (or 0 for scale)
    const NbArray1DConst<double>& col_scalar_arr,           // d_scale for scale cols (typically 1.0)
    const NbArray2DConst<double>& dF2_cols_arr,             // (N_site_cols, N_refl)
    const NbArray2DConst<double>& d_spks_cols_arr,          // (N_spks_cols, N_refl)
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr
) {
    const std::size_t n_cols = col_indices_arr.shape(0);
    if (col_kinds_arr.shape(0) != n_cols || col_subidx_arr.shape(0) != n_cols ||
        col_scalar_arr.shape(0) != n_cols || m_obs_arr.shape(0) != n_refl ||
        F2_arr.shape(0) != n_refl || spks_arr.shape(0) != n_refl) {
        throw std::invalid_argument("scr_assemble_jacobian shape mismatch");
    }
    if (n_cols == 0 || n_refl == 0 || row_hi <= row_lo) return;
    const std::size_t n_write = std::min(n_refl, static_cast<std::size_t>(row_hi - row_lo));
    const std::size_t jac_rows = jac_out_arr.shape(0);
    const std::size_t jac_cols = jac_out_arr.shape(1);
    if (row_lo < 0 || static_cast<std::size_t>(row_hi) > jac_rows) {
        throw std::invalid_argument("scr_assemble_jacobian row slice out of bounds");
    }

    const double* m_obs = m_obs_arr.data();
    const double* F2 = F2_arr.data();
    const double* spks = spks_arr.data();
    const std::int64_t* g_cols = col_indices_arr.data();
    const std::int32_t* kinds = col_kinds_arr.data();
    const std::int32_t* subidx = col_subidx_arr.data();
    const double* scalars = col_scalar_arr.data();
    const double* dF2 = dF2_cols_arr.data();
    const double* d_spks = d_spks_cols_arr.data();
    double* jac_data = jac_out_arr.data();

    nb::gil_scoped_release release;

    auto run_col = [&](std::size_t c) {
        const std::int64_t col = g_cols[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
        const std::size_t col_u = static_cast<std::size_t>(col);
        const int k = kinds[c];
        const std::size_t si = static_cast<std::size_t>(subidx[c]);
        const double sc_val = scalars[c];
        if (k == 0) {
            const double* df_row = dF2 + si * n_refl;
            for (std::size_t n = 0; n < n_write; ++n) {
                jac_data[(static_cast<std::size_t>(row_lo) + n) * jac_cols + col_u] =
                    -(phase_scale * m_obs[n] * spks[n] * df_row[n]);
            }
        } else if (k == 1) {
            for (std::size_t n = 0; n < n_write; ++n) {
                jac_data[(static_cast<std::size_t>(row_lo) + n) * jac_cols + col_u] =
                    -(sc_val * m_obs[n] * F2[n] * spks[n]);
            }
        } else if (k == 2) {
            const double* dsp_row = d_spks + si * n_refl;
            for (std::size_t n = 0; n < n_write; ++n) {
                jac_data[(static_cast<std::size_t>(row_lo) + n) * jac_cols + col_u] =
                    -(phase_scale * m_obs[n] * F2[n] * dsp_row[n]);
            }
        }
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_cols >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
            run_col(static_cast<std::size_t>(c));
        }
        return;
    }
#endif
    for (std::size_t c = 0; c < n_cols; ++c) {
        run_col(c);
    }
}

// 5. Batch VM Dual scalar queries (for scale, bkg, site, etc. expressions)
nb::tuple eval_vm_dual_multi_native(
    const std::vector<std::shared_ptr<VmProgram>>& programs,
    const NbArray1DConst<double>& base_prms_arr,
    const std::optional<NbArray2DConst<double>>& res_scalars_mat_opt,
    const nb::list& callbacks_per_prog,
    const NbArray1DConst<std::int32_t>& query_prog_idx_arr,
    const NbArray1DConst<std::int32_t>& query_seed_slot_arr
) {
    const std::size_t n_progs = programs.size();
    const std::size_t n_q = query_prog_idx_arr.shape(0);
    if (query_seed_slot_arr.shape(0) != n_q) {
        throw std::invalid_argument("query_prog_idx and query_seed_slot mismatch");
    }

    auto vals_arr = make_numpy_1d<double>(n_q);
    auto dxs_arr = make_numpy_1d<double>(n_q);
    auto ok_arr = make_numpy_1d<std::int8_t>(n_q);
    if (n_q == 0) {
        return nb::make_tuple(vals_arr, dxs_arr, ok_arr);
    }

    bool any_cbs = false;
    std::vector<std::vector<nb::object>> prog_cbs(n_progs);
    for (std::size_t p = 0; p < n_progs; ++p) {
        if (!programs[p]) throw std::invalid_argument("Null VmProgram in eval_vm_dual_multi");
        if (programs[p]->n_cbs > 0) {
            any_cbs = true;
            if (p < callbacks_per_prog.size()) {
                nb::sequence seq = nb::cast<nb::sequence>(callbacks_per_prog[p]);
                for (nb::handle item : seq) {
                    prog_cbs[p].push_back(nb::borrow<nb::object>(item));
                }
            }
        }
    }

    const double* base_prms = base_prms_arr.data();
    const double* rs_mat = (res_scalars_mat_opt && res_scalars_mat_opt->shape(0) == n_progs)
        ? res_scalars_mat_opt->data()
        : nullptr;
    const std::size_t rs_cols = rs_mat ? res_scalars_mat_opt->shape(1) : 0;
    const std::int32_t* q_prog = query_prog_idx_arr.data();
    const std::int32_t* q_seed = query_seed_slot_arr.data();
    double* out_v = vals_arr.data();
    double* out_dx = dxs_arr.data();
    std::int8_t* out_ok = ok_arr.data();

    auto run_q = [&](std::size_t q, VmWorkspace<Dual>& ws) {
        const std::int32_t pi = q_prog[q];
        const std::int32_t slot = q_seed[q];
        if (pi < 0 || static_cast<std::size_t>(pi) >= n_progs) {
            out_v[q] = 0.0;
            out_dx[q] = 0.0;
            out_ok[q] = 0;
            return;
        }
        const VmProgram& prog = *programs[static_cast<std::size_t>(pi)];
        const double* rs_row = rs_mat ? (rs_mat + static_cast<std::size_t>(pi) * rs_cols) : nullptr;
        const nb::object* cbs_ptr = prog_cbs[static_cast<std::size_t>(pi)].empty()
            ? nullptr
            : prog_cbs[static_cast<std::size_t>(pi)].data();
        Dual res{};
        const bool ok = eval_program_single<Dual>(
            prog, base_prms, slot, rs_row, nullptr, 0, 0, cbs_ptr, ws, res);
        if (ok && std::isfinite(res.val) && std::isfinite(res.dx)) {
            out_v[q] = res.val;
            out_dx[q] = res.dx;
            out_ok[q] = 1;
        } else {
            out_v[q] = 0.0;
            out_dx[q] = 0.0;
            out_ok[q] = 0;
        }
    };

    if (!any_cbs) {
        {
            nb::gil_scoped_release release;
#ifdef _OPENMP
            const int nthreads = clamp_threads();
            if (n_q >= 8 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
                {
                    VmWorkspace<Dual> ws;
#pragma omp for schedule(static)
                    for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(n_q); ++q) {
                        run_q(static_cast<std::size_t>(q), ws);
                    }
                }
            } else
#endif
            {
                VmWorkspace<Dual> ws;
                for (std::size_t q = 0; q < n_q; ++q) {
                    run_q(q, ws);
                }
            }
        }
        return nb::make_tuple(vals_arr, dxs_arr, ok_arr);
    }
    VmWorkspace<Dual> ws;
    for (std::size_t q = 0; q < n_q; ++q) {
        run_q(q, ws);
    }
    return nb::make_tuple(vals_arr, dxs_arr, ok_arr);
}

// 6. Batch VM Dual array queries (e.g., scale_pks(theta) across reflections)
nb::tuple eval_vm_dual_array_multi_native(
    const VmProgram& prog,
    const NbArray1DConst<double>& base_prms_arr,
    const NbArray1DConst<double>& res_scalars_arr,
    const std::vector<NbArray1DConst<double>>& res_arrays,
    const NbArray1DConst<std::int32_t>& query_seed_slots_arr,
    std::size_t n_pts
) {
    if (prog.has_callbacks || prog.n_cbs > 0) {
        throw std::invalid_argument("Callbacks not supported in eval_vm_dual_array_multi");
    }
    if (static_cast<int>(base_prms_arr.shape(0)) < prog.n_base_prms) {
        throw std::invalid_argument("base_prms shorter than n_base_prms");
    }
    if (static_cast<int>(res_scalars_arr.shape(0)) < prog.n_res_scalars) {
        throw std::invalid_argument("res_scalars shorter than n_res_scalars");
    }
    if (static_cast<int>(res_arrays.size()) < prog.n_res_arrays) {
        throw std::invalid_argument("res_arrays shorter than n_res_arrays");
    }
    const std::size_t n_q = query_seed_slots_arr.shape(0);
    auto vals_arr = make_numpy_2d<double>(n_q, n_pts);
    auto dxs_arr = make_numpy_2d<double>(n_q, n_pts);
    auto ok_arr = make_numpy_1d<std::int8_t>(n_q);
    if (n_q == 0 || n_pts == 0) {
        std::fill(ok_arr.data(), ok_arr.data() + n_q, std::int8_t(1));
        return nb::make_tuple(vals_arr, dxs_arr, ok_arr);
    }

    const std::size_t n_ra = res_arrays.size();
    std::vector<const double*> ra_ptrs(n_ra, nullptr);
    for (std::size_t i = 0; i < n_ra; ++i) {
        if (res_arrays[i].shape(0) < n_pts) {
            throw std::invalid_argument("res_array length mismatch");
        }
        ra_ptrs[i] = res_arrays[i].data();
    }

    const double* base_prms = base_prms_arr.data();
    const double* rs_ptr = res_scalars_arr.shape(0) > 0 ? res_scalars_arr.data() : nullptr;
    const std::int32_t* seeds = query_seed_slots_arr.data();
    double* out_v = vals_arr.data();
    double* out_dx = dxs_arr.data();
    std::int8_t* out_ok = ok_arr.data();

    {
        nb::gil_scoped_release release;

        auto run_q = [&](std::size_t q) {
            bool ad_sing = false;
            const bool ok = eval_program_dual_batch_impl(
                prog, base_prms, seeds[q], rs_ptr,
                ra_ptrs.empty() ? nullptr : ra_ptrs.data(), n_ra, n_pts,
                -1, out_v + q * n_pts, out_dx + q * n_pts, ad_sing);
            out_ok[q] = (ok && !ad_sing) ? std::int8_t(1) : std::int8_t(0);
        };

#ifdef _OPENMP
        const int nthreads = clamp_threads();
        if (n_q >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
            for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(n_q); ++q) {
                run_q(static_cast<std::size_t>(q));
            }
        } else
#endif
        {
            for (std::size_t q = 0; q < n_q; ++q) {
                run_q(q);
            }
        }
    }
    return nb::make_tuple(vals_arr, dxs_arr, ok_arr);
}

// 7. Tier-2 Smooth Unbuffered Analytical Peak/Cell/Zero/Disp Dual AD Jacobian Columns
nb::ndarray<nb::numpy, std::int8_t, nb::ndim<1>, nb::c_contig> eval_phase_unbuf_ad_cols_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& th2_0_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& intensities_arr,
    const NbArray1DConst<double>& pk_steps_arr,
    const NbArray1DConst<double>& loc_dxs_arr,
    const NbArray1DConst<std::int8_t>& unbounded_x_arr,
    double rs_mm,
    const NbArray2DConst<double>& em_th2_0_arr,
    const NbArray1DConst<double>& em_w_arr,
    const NbArray2DConst<double>& em_lor_arr,
    const NbArray2DConst<double>& em_gauss_arr,
    const NbArray1DConst<double>& lh_ratios_arr,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray2DConst<double>& pt_params_arr,
    const NbArray1DConst<double>& pt_lor_arr,
    const NbArray1DConst<double>& pt_gauss_arr,
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray2DConst<double>& d_th2_0_arr,        // (N_cols, N_r)
    const NbArray2DConst<double>& d_th2_off_arr,      // (N_cols, N_r)
    const NbArray2DConst<double>& d_intensities_arr,  // (N_cols, N_r)
    const NbArray3DConst<double>& d_em_th2_0_arr,     // (N_cols, N_r, K_em)
    const NbArray3DConst<double>& d_em_lor_arr,       // (N_cols, N_r, K_em)
    const NbArray3DConst<double>& d_em_gauss_arr,     // (N_cols, N_r, K_em)
    const NbArray3DConst<double>& d_pt_params_arr,    // (N_cols, N_r, 4)
    const NbArray2DConst<double>& d_pt_lor_arr,       // (N_cols, N_r)
    const NbArray2DConst<double>& d_pt_gauss_arr,     // (N_cols, N_r)
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt,
    double ymin_on_ymax = 0.0,
    double lam_ref = 1.540596,
    std::optional<NbArray1DConst<double>> em_lo_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_r = th2_0_arr.shape(0);
    const std::size_t k_em = em_w_arr.shape(0);
    const std::size_t n_cols = col_indices_arr.shape(0);
    auto ok_arr = make_numpy_1d<std::int8_t>(n_cols);
    if (n_cols == 0) return ok_arr;
    if (n_x == 0 || n_r == 0 || k_em == 0 || row_hi <= row_lo) {
        std::fill(ok_arr.data(), ok_arr.data() + n_cols, std::int8_t(1));
        return ok_arr;
    }

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const double* x_eval = x_eval_arr.data();
    const double* th2_0 = th2_0_arr.data();
    const double* th2_off = th2_off_arr.data();
    const double* intensities = intensities_arr.data();
    const double* pk_steps = pk_steps_arr.data();
    const double* loc_dxs = loc_dxs_arr.data();
    const std::int8_t* unbounded = unbounded_x_arr.data();
    const double* em_th2_0 = em_th2_0_arr.data();
    const double* em_w = em_w_arr.data();
    const double* em_lor = em_lor_arr.data();
    const double* em_gauss = em_gauss_arr.data();
    const double* lh_ratios = lh_ratios_arr.data();
    const double* pt_params = pt_params_arr.data();
    const double* pt_lor = pt_lor_arr.data();
    const double* pt_gauss = pt_gauss_arr.data();
    const double* em_lo_ptr = (em_lo_opt && em_lo_opt->shape(0) == k_em) ? em_lo_opt->data() : nullptr;

    const std::int64_t* cols = col_indices_arr.data();
    const double* d_th2_0 = d_th2_0_arr.data();
    const double* d_th2_off = d_th2_off_arr.data();
    const double* d_int = d_intensities_arr.data();
    const double* d_em_th2 = d_em_th2_0_arr.data();
    const double* d_em_lor = d_em_lor_arr.data();
    const double* d_em_gauss = d_em_gauss_arr.data();
    const double* d_pt_p = d_pt_params_arr.data();
    const double* d_pt_l = d_pt_lor_arr.data();
    const double* d_pt_g = d_pt_gauss_arr.data();

    double* jac_data = jac_out_arr.data();
    const std::size_t jac_cols = jac_out_arr.shape(1);
    std::int8_t* ok_ptr = ok_arr.data();

    bool is_unif = (n_x >= 2);
    double x0_g = 0.0, inv_dx = 0.0;
    if (is_unif) {
        const double d0 = x_eval[1] - x_eval[0];
        if (d0 <= 0.0) {
            is_unif = false;
        } else {
            const double tol = 1e-10 + 1e-5 * std::abs(d0);
            for (std::size_t i = 1; i + 1 < n_x; ++i) {
                if (std::abs((x_eval[i + 1] - x_eval[i]) - d0) > tol) {
                    is_unif = false;
                    break;
                }
            }
            if (is_unif) {
                x0_g = x_eval[0];
                inv_dx = 1.0 / d0;
            }
        }
    }

    {
        nb::gil_scoped_release release;

        auto run_col = [&](std::size_t c, std::vector<double>& y_buf,
                           std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp,
                           std::vector<Dual>& em_th_d, std::vector<Dual>& em_l_d, std::vector<Dual>& em_g_d) {
            const std::int64_t col = cols[c];
            if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) {
                ok_ptr[c] = 1;
                return;
            }
            y_buf.assign(n_x, 0.0);
            em_th_d.resize(k_em);
            em_l_d.resize(k_em);
            em_g_d.resize(k_em);

            bool all_ok = true;
            for (std::size_t b = 0; b < n_r; ++b) {
                const Dual th0{th2_0[b], d_th2_0[c * n_r + b]};
                const Dual thoff{th2_off[b], d_th2_off[c * n_r + b]};
                const Dual inten{intensities[b], d_int[c * n_r + b]};
                for (std::size_t k = 0; k < k_em; ++k) {
                    const std::size_t rk = b * k_em + k;
                    const std::size_t crk = c * (n_r * k_em) + rk;
                    em_th_d[k] = Dual{em_th2_0[rk], d_em_th2[crk]};
                    em_l_d[k] = Dual{em_lor[rk], d_em_lor[crk]};
                    em_g_d[k] = Dual{em_gauss[rk], d_em_gauss[crk]};
                }
                PeakTypeDualData pt{};
                pt.kind = static_cast<PeakKind>(peak_kind_i);
                for (int p = 0; p < 4; ++p) {
                    pt.p[p] = Dual{pt_params[b * 4 + p], d_pt_p[(c * n_r + b) * 4 + p]};
                }
                pt.lor_fwhm = Dual{pt_lor[b], d_pt_l[c * n_r + b]};
                pt.gauss_fwhm = Dual{pt_gauss[b], d_pt_g[c * n_r + b]};
                pt.force_positive_fwhm = force_positive_fwhm;
                pt.more_accurate_voigt = more_accurate_voigt;
                pt.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
                pt.numerical_area = numerical_area;

                if (!eval_unbuf_smooth_refl_dual_impl(
                        x_eval, n_x, is_unif, x0_g, inv_dx,
                        th0, thoff, inten, pk_steps[b], loc_dxs[b], unbounded[b] != 0, rs_mm,
                        k_em, em_th_d.data(), em_w, em_l_d.data(), em_g_d.data(), lh_ratios,
                        pt, y_buf.data(), ymin_on_ymax, lam_ref, em_lo_ptr)) {
                    all_ok = false;
                    break;
                }
            }
            if (!all_ok) {
                ok_ptr[c] = 0;
                return;
            }
            scatter_to_work_grid_col(
                y_buf.data(), n_x, g, jac_data, jac_cols, row_lo, row_hi,
                col, sign, accumulate, tmp_sorted, tmp_interp);
            ok_ptr[c] = 1;
        };

#ifdef _OPENMP
        const int nthreads = clamp_threads();
        if (n_cols >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
            {
                std::vector<double> y_buf, tmp_sorted, tmp_interp;
                std::vector<Dual> em_th_d, em_l_d, em_g_d;
#pragma omp for schedule(static)
                for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                    run_col(static_cast<std::size_t>(c), y_buf, tmp_sorted, tmp_interp, em_th_d, em_l_d, em_g_d);
                }
            }
        } else
#endif
        {
            std::vector<double> y_buf, tmp_sorted, tmp_interp;
            std::vector<Dual> em_th_d, em_l_d, em_g_d;
            for (std::size_t c = 0; c < n_cols; ++c) {
                run_col(c, y_buf, tmp_sorted, tmp_interp, em_th_d, em_l_d, em_g_d);
            }
        }
    }
    return ok_arr;
}

// 8. Tier-3 Parallel C++ FD for Unbuffered Phase (FPA / WPPM / abs_edge / ymin / non-smooth columns)
void eval_unbuf_fd_cols_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& base_y_calc_arr,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    const NbArray1DConst<double>& em_w_arr,
    const NbArray1DConst<double>& lh_ratios_arr,
    const NbArray1DConst<double>& em_lo_arr,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray1DConst<std::int32_t>& op_offs_arr,
    const NbArray1DConst<std::int32_t>& op_kinds_arr,
    const NbArray2DConst<double>& op_f64_arr,
    const NbArray2DConst<std::int32_t>& op_i32_arr,
    const NbArray2DConst<double>& shat_intervals_arr,
    bool has_abs_edge,
    const NbArray1DConst<double>& abs_edge_params_arr,
    const NbArray1DConst<std::int32_t>& wppm_offs_arr,
    const NbArray1DConst<std::int32_t>& wppm_kinds_arr,
    const NbArray2DConst<double>& wppm_params_arr,
    const NbArray1DConst<std::int8_t>& wppm_correct_is_arr,
    // Batched N_evals perturbed reflection arrays
    const NbArray2DConst<double>& ev_th2_0_arr,        // (N_evals, N_r)
    const NbArray2DConst<double>& ev_th2_off_arr,      // (N_evals, N_r)
    const NbArray2DConst<double>& ev_intensities_arr,  // (N_evals, N_r)
    const NbArray2DConst<double>& ev_pk_steps_arr,     // (N_evals, N_r)
    const NbArray2DConst<double>& ev_loc_dxs_arr,      // (N_evals, N_r)
    const NbArray2DConst<std::int8_t>& ev_unbounded_arr, // (N_evals, N_r)
    const NbArray3DConst<double>& ev_em_th2_0_arr,     // (N_evals, N_r, K_em)
    const NbArray3DConst<double>& ev_em_lor_arr,       // (N_evals, N_r, K_em)
    const NbArray3DConst<double>& ev_em_gauss_arr,     // (N_evals, N_r, K_em)
    const NbArray3DConst<double>& ev_pt_params_arr,    // (N_evals, N_r, 4)
    const NbArray2DConst<double>& ev_pt_lor_arr,       // (N_evals, N_r)
    const NbArray2DConst<double>& ev_pt_gauss_arr,     // (N_evals, N_r)
    // Column FD specs
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray1DConst<std::int32_t>& col_ev_plus_arr,
    const NbArray1DConst<std::int32_t>& col_ev_minus_arr, // -1 for forward FD
    const NbArray1DConst<double>& col_denom_arr,          // step for forward, 2*h for central
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> pre_kern_offs_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> pre_kern_weights_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> pre_kern_meta_opt = std::nullopt,
    std::optional<NbArray3DConst<double>> ev_op_f64_opt = std::nullopt,
    std::optional<NbArray3DConst<double>> ev_wppm_params_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int8_t>> cell_eval_mask_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> base_th2_plus_off_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> base_pk_steps_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> base_loc_dxs_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int8_t>> base_unb_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> base_spks_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> base_sl_ridx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> base_sl_ilo_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> base_sl_ihi_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> base_sl_vals_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> base_sl_offs_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> ev_pre_offs_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> ev_pre_weights_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> ev_pre_meta_opt = std::nullopt,
    std::optional<NbArray2DConst<std::int64_t>> ev_pre_spans_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_evals = ev_th2_0_arr.shape(0);
    const std::size_t n_r = ev_th2_0_arr.shape(1);
    const std::size_t k_em = em_w_arr.shape(0);
    const std::size_t n_cols = col_indices_arr.shape(0);
    if (n_x == 0 || n_evals == 0 || n_r == 0 || n_cols == 0 || row_hi <= row_lo) return;

    const double* ev_op_f64_ptr = nullptr;
    std::size_t ev_op_f64_stride = 0;
    if (ev_op_f64_opt && ev_op_f64_opt->shape(0) == n_evals && ev_op_f64_opt->shape(2) == 8) {
        ev_op_f64_ptr = ev_op_f64_opt->data();
        ev_op_f64_stride = ev_op_f64_opt->shape(1) * 8;
    }
    const double* ev_wppm_params_ptr = nullptr;
    std::size_t ev_wppm_stride = 0;
    if (ev_wppm_params_opt && ev_wppm_params_opt->shape(0) == n_evals && ev_wppm_params_opt->shape(2) == 12) {
        ev_wppm_params_ptr = ev_wppm_params_opt->data();
        ev_wppm_stride = ev_wppm_params_opt->shape(1) * 12;
    }
    const std::int64_t* ev_pre_offs_ptr = ev_pre_offs_opt ? ev_pre_offs_opt->data() : nullptr;
    const double* ev_pre_weights_ptr = ev_pre_weights_opt ? ev_pre_weights_opt->data() : nullptr;
    const double* ev_pre_meta_ptr = ev_pre_meta_opt ? ev_pre_meta_opt->data() : nullptr;
    const std::int64_t* ev_pre_spans_ptr = (
        ev_pre_spans_opt && ev_pre_spans_opt->shape(0) == n_evals && ev_pre_spans_opt->shape(1) == 4
        && ev_pre_offs_ptr != nullptr && ev_pre_weights_ptr != nullptr && ev_pre_meta_ptr != nullptr
    ) ? ev_pre_spans_opt->data() : nullptr;

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);

    UnbufferedInputs base_in{};
    base_in.x_eval = x_eval_arr.data();
    base_in.n_x = n_x;
    base_in.n_r = n_r;
    base_in.rs_mm = rs_mm;
    base_in.rp_mm = rp_mm;
    base_in.lam_ref = lam_ref;
    base_in.ymin_on_ymax = ymin_on_ymax;
    base_in.em_w = em_w_arr.data();
    base_in.lh_ratios = lh_ratios_arr.data();
    base_in.em_lo = em_lo_arr.data();
    base_in.k_em = k_em;
    base_in.peak_kind = static_cast<PeakKind>(peak_kind_i);
    base_in.force_positive_fwhm = force_positive_fwhm;
    base_in.more_accurate_voigt = more_accurate_voigt;
    base_in.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
    base_in.numerical_area = numerical_area;
    base_in.op_offs = op_offs_arr.data();
    base_in.op_kinds = op_kinds_arr.data();
    base_in.op_f64 = op_f64_arr.data();
    base_in.op_i32 = op_i32_arr.data();
    base_in.shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;
    if (pre_kern_offs_opt && pre_kern_weights_opt && pre_kern_meta_opt && pre_kern_meta_opt->shape(0) > 0) {
        base_in.pre_kerns.offsets = pre_kern_offs_opt->data();
        base_in.pre_kerns.weights = pre_kern_weights_opt->data();
        base_in.pre_kerns.meta = pre_kern_meta_opt->data();
        base_in.pre_kerns.n_pre = pre_kern_meta_opt->shape(0);
        base_in.pre_kerns.uid = next_prekern_uid();
    }
    base_in.has_abs_edge = has_abs_edge;
    base_in.abs_edge_params = has_abs_edge ? abs_edge_params_arr.data() : nullptr;
    base_in.has_wppm = (wppm_offs_arr.shape(0) == n_r + 1 && wppm_kinds_arr.shape(0) > 0);
    base_in.wppm_offs = base_in.has_wppm ? wppm_offs_arr.data() : nullptr;
    base_in.wppm_kinds = base_in.has_wppm ? wppm_kinds_arr.data() : nullptr;
    base_in.wppm_params = base_in.has_wppm ? wppm_params_arr.data() : nullptr;
    base_in.wppm_correct_is = base_in.has_wppm ? wppm_correct_is_arr.data() : nullptr;

    const double* ev_th2_0 = ev_th2_0_arr.data();
    const double* ev_th2_off = ev_th2_off_arr.data();
    const double* ev_int = ev_intensities_arr.data();
    const double* ev_pk = ev_pk_steps_arr.data();
    const double* ev_ldx = ev_loc_dxs_arr.data();
    const std::int8_t* ev_unb = ev_unbounded_arr.data();
    const double* ev_em_th = ev_em_th2_0_arr.data();
    const double* ev_em_l = ev_em_lor_arr.data();
    const double* ev_em_g = ev_em_gauss_arr.data();
    const double* ev_pt_p = ev_pt_params_arr.data();
    const double* ev_pt_l = ev_pt_lor_arr.data();
    const double* ev_pt_g = ev_pt_gauss_arr.data();

    const double* base_y = base_y_calc_arr.data();
    const std::int64_t* cols = col_indices_arr.data();
    const std::int32_t* ev_plus = col_ev_plus_arr.data();
    const std::int32_t* ev_minus = col_ev_minus_arr.data();
    const double* denoms = col_denom_arr.data();
    double* jac_data = jac_out_arr.data();
    const std::size_t jac_cols = jac_out_arr.shape(1);

    nb::gil_scoped_release release;

    bool use_core_tail_approx = false;
    if (
        n_x >= 900
        && (n_r >= 100 || (n_x >= 2000 && n_r >= 8))
        && (base_in.peak_kind == PeakKind::FP || base_in.peak_kind == PeakKind::PV)
    ) {
        const std::size_t n_ops_tot = (n_r > 0) ? static_cast<std::size_t>(op_offs_arr.data()[n_r]) : 0;
        bool has_stack_op = false, has_exp_op = false, has_other_instr = false, has_pre_kern = false;
        for (std::size_t oi = 0; oi < n_ops_tot; ++oi) {
            const auto k = static_cast<ConvOpKind>(base_in.op_kinds[oi]);
            if (k == ConvOpKind::EXP_CONV_CONST) has_exp_op = true;
            else if (k == ConvOpKind::STACK_PUSH || k == ConvOpKind::STACK_BRING_2ND
                     || k == ConvOpKind::STACK_ADD_POP || k == ConvOpKind::STACK_SCALE_TOP
                     || k == ConvOpKind::STACK_SET_AREA) has_stack_op = true;
            else if (k == ConvOpKind::PRECOMPUTED_KERNEL) {
                has_pre_kern = true;
                has_other_instr = true;
            }
            else if (k != ConvOpKind::GAUSS && k != ConvOpKind::LOR && k != ConvOpKind::HAT) has_other_instr = true;
        }
        if (has_stack_op && has_exp_op && !has_other_instr) {
            use_core_tail_approx = true;
        } else {
            bool all_have_em = true;
            for (std::size_t c = 0; c < n_cols; ++c) {
                if (ev_minus[c] < 0) {
                    all_have_em = false;
                    break;
                }
            }
            if (all_have_em && !has_pre_kern) {
                for (std::size_t oi = 0; oi < n_ops_tot; ++oi) {
                    if (
                        base_in.op_kinds[oi] == static_cast<std::int32_t>(ConvOpKind::CIRCLES_CONV)
                        || base_in.op_kinds[oi] == static_cast<std::int32_t>(ConvOpKind::AXIAL_CONV)
                    ) {
                        use_core_tail_approx = true;
                        break;
                    }
                }
            }
        }
    }
    base_in.allow_core_tail = use_core_tail_approx;

    std::vector<double> eval_bufs(n_evals * n_x, 0.0);

    const std::uint64_t ev_pre_uid_base = (ev_pre_spans_ptr != nullptr && n_evals > 0)
        ? next_prekern_uid(static_cast<std::uint64_t>(n_evals))
        : 0;
    auto fill_in_e = [&](std::size_t e) -> UnbufferedInputs {
        UnbufferedInputs in_e = base_in;
        in_e.th2_0 = ev_th2_0 + e * n_r;
        in_e.th2_off = ev_th2_off + e * n_r;
        in_e.intensities = ev_int + e * n_r;
        in_e.pk_steps = ev_pk + e * n_r;
        in_e.loc_dxs = ev_ldx + e * n_r;
        in_e.unbounded_x = ev_unb + e * n_r;
        in_e.em_th2_0 = ev_em_th + e * n_r * k_em;
        in_e.em_lor = ev_em_l + e * n_r * k_em;
        in_e.em_gauss = ev_em_g + e * n_r * k_em;
        in_e.pt_params = ev_pt_p + e * n_r * 4;
        in_e.pt_lor = ev_pt_l + e * n_r;
        in_e.pt_gauss = ev_pt_g + e * n_r;
        if (ev_op_f64_ptr != nullptr) {
            in_e.op_f64 = ev_op_f64_ptr + e * ev_op_f64_stride;
        }
        if (ev_wppm_params_ptr != nullptr && in_e.has_wppm) {
            in_e.wppm_params = ev_wppm_params_ptr + e * ev_wppm_stride;
        }
        if (ev_pre_spans_ptr != nullptr) {
            const std::int64_t n_pe = ev_pre_spans_ptr[e * 4 + 3];
            if (n_pe >= 0) {
                in_e.pre_kerns.offsets = ev_pre_offs_ptr + ev_pre_spans_ptr[e * 4 + 0];
                in_e.pre_kerns.weights = ev_pre_weights_ptr + ev_pre_spans_ptr[e * 4 + 1];
                in_e.pre_kerns.meta = ev_pre_meta_ptr + ev_pre_spans_ptr[e * 4 + 2] * 3;
                in_e.pre_kerns.n_pre = static_cast<std::size_t>(n_pe);
                in_e.pre_kerns.uid = ev_pre_uid_base + static_cast<std::uint64_t>(e);
            }
        }
        return in_e;
    };

    auto run_eval = [&](std::size_t e, bool allow_omp_e) {
        UnbufferedInputs in_e = fill_in_e(e);
        synthesize_phase_unbuffered_impl(in_e, eval_bufs.data() + e * n_x, allow_omp_e);
    };

    auto run_col = [&](std::size_t c, std::vector<double>& dy_buf,
                       std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp) {
        const std::int64_t col = cols[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
        const std::int32_t ep = ev_plus[c];
        const std::int32_t em = ev_minus[c];
        const double inv_den = 1.0 / denoms[c];
        const double* yp = eval_bufs.data() + static_cast<std::size_t>(ep) * n_x;
        const double* ym = (em >= 0) ? (eval_bufs.data() + static_cast<std::size_t>(em) * n_x) : base_y;
        dy_buf.resize(n_x);
        for (std::size_t i = 0; i < n_x; ++i) {
            dy_buf[i] = (yp[i] - ym[i]) * inv_den;
        }
        scatter_to_work_grid_col(
            dy_buf.data(), n_x, g, jac_data, jac_cols, row_lo, row_hi,
            col, sign, accumulate, tmp_sorted, tmp_interp);
    };

    if (n_evals == 1) {
        run_eval(0, true);
    } else {
        auto hash_bytes = [](std::uint64_t h, const void* ptr, std::size_t nbytes) -> std::uint64_t {
            const auto* p = static_cast<const std::uint8_t*>(ptr);
            std::size_t i = 0;
            for (; i + 8 <= nbytes; i += 8) {
                std::uint64_t v = 0;
                std::memcpy(&v, p + i, 8);
                h ^= v;
                h *= 1099511628211ULL;
            }
            for (; i < nbytes; ++i) {
                h ^= static_cast<std::uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
            return h;
        };
        auto same_geom = [&](std::size_t a, std::size_t b) -> bool {
            if (std::memcmp(ev_th2_0 + a * n_r, ev_th2_0 + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_th2_off + a * n_r, ev_th2_off + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_pk + a * n_r, ev_pk + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_ldx + a * n_r, ev_ldx + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_unb + a * n_r, ev_unb + b * n_r, n_r * sizeof(std::int8_t)) != 0) return false;
            if (std::memcmp(ev_em_th + a * n_r * k_em, ev_em_th + b * n_r * k_em, n_r * k_em * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_em_l + a * n_r * k_em, ev_em_l + b * n_r * k_em, n_r * k_em * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_em_g + a * n_r * k_em, ev_em_g + b * n_r * k_em, n_r * k_em * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_pt_p + a * n_r * 4, ev_pt_p + b * n_r * 4, n_r * 4 * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_pt_l + a * n_r, ev_pt_l + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (std::memcmp(ev_pt_g + a * n_r, ev_pt_g + b * n_r, n_r * sizeof(double)) != 0) return false;
            if (ev_op_f64_ptr != nullptr && ev_op_f64_stride > 0) {
                if (std::memcmp(ev_op_f64_ptr + a * ev_op_f64_stride, ev_op_f64_ptr + b * ev_op_f64_stride, ev_op_f64_stride * sizeof(double)) != 0) return false;
            }
            if (ev_wppm_params_ptr != nullptr && base_in.has_wppm && ev_wppm_stride > 0) {
                if (std::memcmp(ev_wppm_params_ptr + a * ev_wppm_stride, ev_wppm_params_ptr + b * ev_wppm_stride, ev_wppm_stride * sizeof(double)) != 0) return false;
            }
            if (ev_pre_spans_ptr != nullptr) {
                const std::int64_t* sa_p = ev_pre_spans_ptr + a * 4;
                const std::int64_t* sb_p = ev_pre_spans_ptr + b * 4;
                if (sa_p[0] == sb_p[0] && sa_p[1] == sb_p[1] && sa_p[2] == sb_p[2] && sa_p[3] == sb_p[3]) {
                    return true;
                }
                const std::int64_t na_p = sa_p[3];
                const std::int64_t nb_p = sb_p[3];
                if (na_p != nb_p) return false;
                if (na_p > 0) {
                    const std::int64_t* oa = ev_pre_offs_ptr + sa_p[0];
                    const std::int64_t* ob = ev_pre_offs_ptr + sb_p[0];
                    if (std::memcmp(oa, ob, static_cast<std::size_t>(na_p + 1) * sizeof(std::int64_t)) != 0) return false;
                    const std::size_t wa_len = static_cast<std::size_t>(oa[na_p]);
                    const std::size_t wb_len = static_cast<std::size_t>(ob[nb_p]);
                    if (wa_len != wb_len) return false;
                    if (wa_len > 0 && std::memcmp(
                        ev_pre_weights_ptr + sa_p[1],
                        ev_pre_weights_ptr + sb_p[1],
                        wa_len * sizeof(double)) != 0) return false;
                    if (std::memcmp(
                        ev_pre_meta_ptr + sa_p[2] * 3,
                        ev_pre_meta_ptr + sb_p[2] * 3,
                        static_cast<std::size_t>(na_p) * 3 * sizeof(double)) != 0) return false;
                }
            }
            return true;
        };

        struct PreSpanKey {
            std::int64_t o0, w0, m0, n_pe;
            bool operator==(const PreSpanKey& o) const noexcept {
                return o0 == o.o0 && w0 == o.w0 && m0 == o.m0 && n_pe == o.n_pe;
            }
        };
        struct PreSpanHash {
            std::size_t operator()(const PreSpanKey& k) const noexcept {
                std::uint64_t x = static_cast<std::uint64_t>(k.o0) * 0x9e3779b97f4a7c15ULL;
                x ^= static_cast<std::uint64_t>(k.w0) * 0xbf58476d1ce4e5b9ULL;
                x ^= static_cast<std::uint64_t>(k.m0) * 0x94d049bb133111ebULL;
                x ^= static_cast<std::uint64_t>(k.n_pe) * 0x517cc1b727220a95ULL;
                return static_cast<std::size_t>(x ^ (x >> 32));
            }
        };
        std::unordered_map<PreSpanKey, std::uint64_t, PreSpanHash> pre_hash_memo;

        std::vector<std::vector<std::size_t>> groups;
        groups.reserve(n_evals);
        std::unordered_map<std::uint64_t, std::vector<std::size_t>> buckets;
        buckets.reserve(n_evals);
        for (std::size_t e = 0; e < n_evals; ++e) {
            std::uint64_t h = 14695981039346656037ULL;
            h = hash_bytes(h, ev_th2_0 + e * n_r, n_r * sizeof(double));
            h = hash_bytes(h, ev_th2_off + e * n_r, n_r * sizeof(double));
            h = hash_bytes(h, ev_pk + e * n_r, n_r * sizeof(double));
            h = hash_bytes(h, ev_ldx + e * n_r, n_r * sizeof(double));
            h = hash_bytes(h, ev_unb + e * n_r, n_r * sizeof(std::int8_t));
            h = hash_bytes(h, ev_em_th + e * n_r * k_em, n_r * k_em * sizeof(double));
            h = hash_bytes(h, ev_em_l + e * n_r * k_em, n_r * k_em * sizeof(double));
            h = hash_bytes(h, ev_em_g + e * n_r * k_em, n_r * k_em * sizeof(double));
            h = hash_bytes(h, ev_pt_p + e * n_r * 4, n_r * 4 * sizeof(double));
            h = hash_bytes(h, ev_pt_l + e * n_r, n_r * sizeof(double));
            h = hash_bytes(h, ev_pt_g + e * n_r, n_r * sizeof(double));
            if (ev_op_f64_ptr != nullptr && ev_op_f64_stride > 0) {
                h = hash_bytes(h, ev_op_f64_ptr + e * ev_op_f64_stride, ev_op_f64_stride * sizeof(double));
            }
            if (ev_wppm_params_ptr != nullptr && base_in.has_wppm && ev_wppm_stride > 0) {
                h = hash_bytes(h, ev_wppm_params_ptr + e * ev_wppm_stride, ev_wppm_stride * sizeof(double));
            }
            if (ev_pre_spans_ptr != nullptr) {
                const std::int64_t* sp = ev_pre_spans_ptr + e * 4;
                const PreSpanKey psk{sp[0], sp[1], sp[2], sp[3]};
                auto it_ph = pre_hash_memo.find(psk);
                std::uint64_t pre_h = 0;
                if (it_ph != pre_hash_memo.end()) {
                    pre_h = it_ph->second;
                } else {
                    pre_h = 14695981039346656037ULL;
                    pre_h = hash_bytes(pre_h, &psk.n_pe, sizeof(psk.n_pe));
                    if (psk.n_pe > 0) {
                        const std::int64_t* oe = ev_pre_offs_ptr + psk.o0;
                        const std::size_t we_len = static_cast<std::size_t>(oe[psk.n_pe]);
                        pre_h = hash_bytes(pre_h, ev_pre_meta_ptr + psk.m0 * 3, static_cast<std::size_t>(psk.n_pe) * 3 * sizeof(double));
                        if (we_len > 0) {
                            pre_h = hash_bytes(pre_h, ev_pre_weights_ptr + psk.w0, we_len * sizeof(double));
                        }
                    }
                    pre_hash_memo.emplace(psk, pre_h);
                }
                h ^= pre_h;
                h *= 1099511628211ULL;
            }
            auto& bvec = buckets[h];
            std::size_t found_g = std::numeric_limits<std::size_t>::max();
            for (std::size_t g_idx : bvec) {
                if (same_geom(e, groups[g_idx][0])) {
                    found_g = g_idx;
                    break;
                }
            }
            if (found_g != std::numeric_limits<std::size_t>::max()) {
                groups[found_g].push_back(e);
            } else {
                bvec.push_back(groups.size());
                groups.push_back({e});
            }
        }

        std::vector<CoreTailBounds> core_bounds;
        if (use_core_tail_approx && !groups.empty()) {
            std::size_t e_ref = n_evals - 1;
            if (n_cols > 0 && ev_minus[0] >= 0 && static_cast<std::size_t>(ev_minus[0]) < n_evals) {
                e_ref = static_cast<std::size_t>(ev_minus[0]);
            }
            std::size_t g_ref = 0;
            for (std::size_t gi = 0; gi < groups.size(); ++gi) {
                if (std::find(groups[gi].begin(), groups[gi].end(), e_ref) != groups[gi].end()) {
                    g_ref = gi;
                    break;
                }
            }
            core_bounds.resize(n_r * k_em);
            const auto ref_grp = groups[g_ref];
            groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(g_ref));
#ifdef _OPENMP
            const bool ref_omp = (clamp_threads() > 1) && (n_r * k_em >= 4 || n_x >= 4096);
#else
            const bool ref_omp = false;
#endif
            if (ref_grp.size() == 1) {
                UnbufferedInputs in_ref = fill_in_e(ref_grp[0]);
                in_ref.core_bounds_out = core_bounds.data();
                synthesize_phase_unbuffered_impl(in_ref, eval_bufs.data() + ref_grp[0] * n_x, ref_omp);
            } else {
                UnbufferedInputs rep_in = fill_in_e(ref_grp[0]);
                rep_in.core_bounds_out = core_bounds.data();
                synthesize_phase_group_unbuffered_impl(
                    rep_in, ref_grp.data(), ref_grp.size(), ev_int, n_r,
                    eval_bufs.data(), n_x, ref_omp);
            }
            base_in.core_bounds_in = core_bounds.data();
        }

        const std::size_t n_groups = groups.size();
#ifdef _OPENMP
        const int nthreads = clamp_threads();
        const bool can_omp = (nthreads > 1) && (n_evals * n_r * k_em >= 8 || n_evals * n_x >= 16384);
        const std::size_t n_bytes_tls = static_cast<std::size_t>(nthreads) * n_evals * n_x * sizeof(double);
        const bool _has_cell_sl_pre = (
            cell_eval_mask_opt && cell_eval_mask_opt->shape(0) == n_evals
            && base_th2_plus_off_opt && base_th2_plus_off_opt->shape(0) == n_r
            && base_pk_steps_opt && base_pk_steps_opt->shape(0) == n_r
            && base_loc_dxs_opt && base_loc_dxs_opt->shape(0) == n_r
            && base_unb_opt && base_unb_opt->shape(0) == n_r
            && base_spks_opt && base_spks_opt->shape(0) == n_r
            && base_sl_ridx_opt && base_sl_ilo_opt && base_sl_ihi_opt
            && base_sl_vals_opt && base_sl_offs_opt
            && base_sl_ilo_opt->shape(0) == base_sl_ridx_opt->shape(0)
            && base_sl_ihi_opt->shape(0) == base_sl_ridx_opt->shape(0)
            && base_sl_offs_opt->shape(0) == base_sl_ridx_opt->shape(0) + 1
        );
        const bool use_flat_omp = (
            n_groups > 0
            && can_omp
            && n_groups * n_r >= static_cast<std::size_t>(nthreads)
            && n_bytes_tls <= 128ULL * 1024ULL * 1024ULL
            && (_has_cell_sl_pre || n_groups < static_cast<std::size_t>(2 * nthreads) || (ev_pre_spans_ptr != nullptr && n_groups <= 24))
        );
        if (!use_flat_omp && n_groups > 0 && can_omp && n_groups >= static_cast<std::size_t>(2 * nthreads)) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
            for (std::ptrdiff_t g_i = 0; g_i < static_cast<std::ptrdiff_t>(n_groups); ++g_i) {
                const auto& grp = groups[static_cast<std::size_t>(g_i)];
                if (grp.size() == 1) {
                    run_eval(grp[0], false);
                } else {
                    UnbufferedInputs rep_in = fill_in_e(grp[0]);
                    synthesize_phase_group_unbuffered_impl(
                        rep_in, grp.data(), grp.size(), ev_int, n_r,
                        eval_bufs.data(), n_x, false);
                }
            }
        } else if (use_flat_omp) {
            const bool _has_cell_sl = _has_cell_sl_pre;
            std::vector<std::int8_t> _eff_cell_mask;
            const std::int8_t* _eff_cell_mask_ptr = nullptr;
            if (_has_cell_sl) {
                if (use_core_tail_approx && !core_bounds.empty()) {
                    _eff_cell_mask.assign(
                        cell_eval_mask_opt->data(),
                        cell_eval_mask_opt->data() + n_evals
                    );
                    // Exclude evals already computed as part of ref_grp before groups.erase().
                    std::vector<std::uint8_t> in_remaining(n_evals, 0);
                    for (const auto& grp : groups) {
                        for (std::size_t e : grp) {
                            in_remaining[e] = 1;
                        }
                    }
                    for (std::size_t e = 0; e < n_evals; ++e) {
                        if (!in_remaining[e]) _eff_cell_mask[e] = 0;
                    }
                    _eff_cell_mask_ptr = _eff_cell_mask.data();
                } else {
                    _eff_cell_mask_ptr = cell_eval_mask_opt->data();
                }
            }
            synthesize_phase_groups_flat_omp_impl(
                base_in, ev_th2_0, ev_th2_off, ev_int, ev_pk, ev_ldx, ev_unb,
                ev_em_th, ev_em_l, ev_em_g, ev_pt_p, ev_pt_l, ev_pt_g,
                ev_op_f64_ptr, ev_op_f64_stride,
                ev_wppm_params_ptr, ev_wppm_stride,
                groups, n_evals, eval_bufs.data(),
                _eff_cell_mask_ptr,
                _has_cell_sl ? base_th2_plus_off_opt->data() : nullptr,
                _has_cell_sl ? base_pk_steps_opt->data() : nullptr,
                _has_cell_sl ? base_loc_dxs_opt->data() : nullptr,
                _has_cell_sl ? base_unb_opt->data() : nullptr,
                _has_cell_sl ? base_spks_opt->data() : nullptr,
                _has_cell_sl ? base_sl_ridx_opt->data() : nullptr,
                _has_cell_sl ? base_sl_ilo_opt->data() : nullptr,
                _has_cell_sl ? base_sl_ihi_opt->data() : nullptr,
                _has_cell_sl ? base_sl_vals_opt->data() : nullptr,
                _has_cell_sl ? base_sl_offs_opt->data() : nullptr,
                _has_cell_sl ? base_sl_ridx_opt->shape(0) : 0,
                ev_pre_offs_ptr,
                ev_pre_weights_ptr,
                ev_pre_meta_ptr,
                ev_pre_spans_ptr);
        } else {
            for (std::size_t g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = groups[g_i];
                if (grp.size() == 1) {
                    run_eval(grp[0], can_omp);
                } else {
                    UnbufferedInputs rep_in = fill_in_e(grp[0]);
                    synthesize_phase_group_unbuffered_impl(
                        rep_in, grp.data(), grp.size(), ev_int, n_r,
                        eval_bufs.data(), n_x, can_omp);
                }
            }
        }
#else
        for (std::size_t g_i = 0; g_i < n_groups; ++g_i) {
            const auto& grp = groups[g_i];
            if (grp.size() == 1) {
                run_eval(grp[0], false);
            } else {
                UnbufferedInputs rep_in = fill_in_e(grp[0]);
                synthesize_phase_group_unbuffered_impl(
                    rep_in, grp.data(), grp.size(), ev_int, n_r,
                    eval_bufs.data(), n_x, false);
            }
        }
#endif
    }

#ifdef _OPENMP
    const int nthreads_c = clamp_threads();
    if (n_cols >= 2 && (n_cols * n_r * k_em >= 8 || n_cols * n_x >= 16384) && nthreads_c > 1) {
#pragma omp parallel num_threads(nthreads_c)
        {
            std::vector<double> dy_buf, tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                run_col(static_cast<std::size_t>(c), dy_buf, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> dy_buf, tmp_sorted, tmp_interp;
    for (std::size_t c = 0; c < n_cols; ++c) run_col(c, dy_buf, tmp_sorted, tmp_interp);
}

// 9. Tier-3 Parallel C++ FD for PeakBuffer Phases
void eval_pb_fd_cols_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& base_y_calc_arr,
    const NbArray2DConst<double>& prof_mat_arr,
    double u0,
    double u_max,
    double inv_dx,
    const NbArray2DConst<double>& ev_th2_src_arr,       // (N_evals, N_lines)
    const NbArray2DConst<double>& ev_th2_off_arr,       // (N_evals, N_lines)
    const NbArray2DConst<double>& ev_weights_arr,       // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_i_lo_arr,    // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_i_hi_arr,    // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_lo_row_arr,  // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_hi_row_arr,  // (N_evals, N_lines)
    const NbArray2DConst<double>& ev_t_arr,             // (N_evals, N_lines)
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray1DConst<std::int32_t>& col_ev_plus_arr,
    const NbArray1DConst<std::int32_t>& col_ev_minus_arr,
    const NbArray1DConst<double>& col_denom_arr,
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_evals = ev_th2_src_arr.shape(0);
    const std::size_t n_lines = ev_th2_src_arr.shape(1);
    const std::size_t n_ent = prof_mat_arr.shape(0);
    const std::size_t m_cols = prof_mat_arr.shape(1);
    const std::size_t n_cols = col_indices_arr.shape(0);
    if (n_x == 0 || n_evals == 0 || n_lines == 0 || n_cols == 0 || row_hi <= row_lo) return;

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const double* x_eval = x_eval_arr.data();
    const double* prof_mat = prof_mat_arr.data();
    const double* ev_th2 = ev_th2_src_arr.data();
    const double* ev_off = ev_th2_off_arr.data();
    const double* ev_w = ev_weights_arr.data();
    const std::int64_t* ev_ilo = ev_i_lo_arr.data();
    const std::int64_t* ev_ihi = ev_i_hi_arr.data();
    const std::int64_t* ev_lor = ev_lo_row_arr.data();
    const std::int64_t* ev_hir = ev_hi_row_arr.data();
    const double* ev_t = ev_t_arr.data();

    const double* base_y = base_y_calc_arr.data();
    const std::int64_t* cols = col_indices_arr.data();
    const std::int32_t* ev_plus = col_ev_plus_arr.data();
    const std::int32_t* ev_minus = col_ev_minus_arr.data();
    const double* denoms = col_denom_arr.data();
    double* jac_data = jac_out_arr.data();
    const std::size_t jac_cols = jac_out_arr.shape(1);

    nb::gil_scoped_release release;

    std::vector<double> eval_bufs(n_evals * n_x, 0.0);

    auto run_eval = [&](std::size_t e) {
        batch_pb_synthesize_impl(
            x_eval, n_x,
            ev_th2 + e * n_lines, ev_off + e * n_lines, ev_w + e * n_lines,
            ev_ilo + e * n_lines, ev_ihi + e * n_lines,
            ev_lor + e * n_lines, ev_hir + e * n_lines, ev_t + e * n_lines,
            prof_mat, n_lines, n_ent, m_cols, u0, u_max, inv_dx,
            eval_bufs.data() + e * n_x, false);
    };

    auto run_col = [&](std::size_t c, std::vector<double>& dy_buf,
                       std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp) {
        const std::int64_t col = cols[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
        const std::int32_t ep = ev_plus[c];
        const std::int32_t em = ev_minus[c];
        const double inv_den = 1.0 / denoms[c];
        const double* yp = eval_bufs.data() + static_cast<std::size_t>(ep) * n_x;
        const double* ym = (em >= 0) ? (eval_bufs.data() + static_cast<std::size_t>(em) * n_x) : base_y;
        dy_buf.resize(n_x);
        for (std::size_t i = 0; i < n_x; ++i) {
            dy_buf[i] = (yp[i] - ym[i]) * inv_den;
        }
        scatter_to_work_grid_col(
            dy_buf.data(), n_x, g, jac_data, jac_cols, row_lo, row_hi,
            col, sign, accumulate, tmp_sorted, tmp_interp);
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_evals >= 2 && (n_evals * n_lines >= 16 || n_evals * n_x >= 16384) && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t e = 0; e < static_cast<std::ptrdiff_t>(n_evals); ++e) {
            run_eval(static_cast<std::size_t>(e));
        }
    } else
#endif
    {
        for (std::size_t e = 0; e < n_evals; ++e) run_eval(e);
    }

#ifdef _OPENMP
    if (n_cols >= 2 && (n_cols * n_lines >= 16 || n_cols * n_x >= 16384) && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> dy_buf, tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                run_col(static_cast<std::size_t>(c), dy_buf, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> dy_buf, tmp_sorted, tmp_interp;
    for (std::size_t c = 0; c < n_cols; ++c) run_col(c, dy_buf, tmp_sorted, tmp_interp);
}

// 10. Tier-3 Parallel C++ FD for PeakBuffer Profile Columns (axial / exp_conv / hat / CS / Strain)
void eval_pb_profile_fd_cols_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& base_y_calc_arr,
    double u0,
    double u_max,
    double inv_dx,
    std::size_t m_cols,
    double peak_calc_step,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray1DConst<double>& em_lo_arr,
    const NbArray1DConst<double>& em_la_arr,
    const NbArray1DConst<double>& em_lh_arr,
    const NbArray1DConst<double>& em_lg_arr,
    const NbArray1DConst<std::int32_t>& ak_anchor_em_idx_arr,
    const NbArray1DConst<std::int32_t>& ak_cluster_idx_arr,
    const NbArray1DConst<std::int32_t>& ak_cluster_offs_arr,
    const NbArray1DConst<double>& ak_th2_anchors_arr,
    const NbArray1DConst<std::int32_t>& ak_anchor_offs_arr,
    const NbArray1DConst<double>& rel_u_arr,
    const NbArray3DConst<double>& ev_pt_params_arr,    // (N_evals, tot_ent, 4)
    const NbArray2DConst<double>& ev_pt_lor_arr,       // (N_evals, tot_ent)
    const NbArray2DConst<double>& ev_pt_gauss_arr,     // (N_evals, tot_ent)
    const NbArray1DConst<std::int32_t>& ev_op_offs_arr,
    const NbArray1DConst<std::int32_t>& ev_op_kinds_arr,
    const NbArray2DConst<double>& ev_op_f64_arr,
    const NbArray2DConst<std::int32_t>& ev_op_i32_arr,
    const NbArray2DConst<double>& shat_intervals_arr,
    const NbArray1DConst<double>& th2_src_arr,
    const NbArray2DConst<double>& ev_th2_off_arr,      // (N_evals, N_lines)
    const NbArray2DConst<double>& ev_weights_arr,      // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_i_lo_arr,   // (N_evals, N_lines)
    const NbArray2DConst<std::int64_t>& ev_i_hi_arr,   // (N_evals, N_lines)
    const NbArray1DConst<std::int64_t>& lo_row_arr,
    const NbArray1DConst<std::int64_t>& hi_row_arr,
    const NbArray1DConst<double>& t_arr,
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray1DConst<std::int32_t>& col_ev_plus_arr,
    const NbArray1DConst<std::int32_t>& col_ev_minus_arr,
    const NbArray1DConst<double>& col_denom_arr,
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_evals = ev_pt_params_arr.shape(0);
    const std::size_t tot_ent = ev_pt_params_arr.shape(1);
    const std::size_t n_ak = ak_anchor_em_idx_arr.shape(0);
    const std::size_t k_all = em_lo_arr.shape(0);
    const std::size_t n_lines = th2_src_arr.shape(0);
    const std::size_t n_cols = col_indices_arr.shape(0);
    if (n_x == 0 || n_evals == 0 || tot_ent == 0 || m_cols == 0 || n_ak == 0 || n_lines == 0 || n_cols == 0 || row_hi <= row_lo) {
        return;
    }

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const double* x_eval = x_eval_arr.data();
    const double* th2_src = th2_src_arr.data();
    const double* ev_off = ev_th2_off_arr.data();
    const double* ev_w = ev_weights_arr.data();
    const std::int64_t* ev_ilo = ev_i_lo_arr.data();
    const std::int64_t* ev_ihi = ev_i_hi_arr.data();
    const std::int64_t* lor = lo_row_arr.data();
    const std::int64_t* hir = hi_row_arr.data();
    const double* tv = t_arr.data();

    const double* base_y = base_y_calc_arr.data();
    const std::int64_t* cols = col_indices_arr.data();
    const std::int32_t* ev_plus = col_ev_plus_arr.data();
    const std::int32_t* ev_minus = col_ev_minus_arr.data();
    const double* denoms = col_denom_arr.data();
    double* jac_data = jac_out_arr.data();
    const std::size_t jac_cols = jac_out_arr.shape(1);

    const std::int32_t* ak_em = ak_anchor_em_idx_arr.data();
    const std::int32_t* ak_cl_idx = ak_cluster_idx_arr.data();
    const std::int32_t* ak_cl_offs = ak_cluster_offs_arr.data();
    const double* ak_anchors = ak_th2_anchors_arr.data();
    const std::int32_t* ak_a_offs = ak_anchor_offs_arr.data();
    const double* rel_u = rel_u_arr.data();
    const double* shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;

    nb::gil_scoped_release release;

    std::vector<double> prof_mats(n_evals * tot_ent * m_cols, 0.0);
    for (std::size_t ak = 0; ak < n_ak; ++ak) {
        const std::size_t a0 = static_cast<std::size_t>(ak_a_offs[ak]);
        const std::size_t a1 = static_cast<std::size_t>(ak_a_offs[ak + 1]);
        const std::size_t n_a_k = a1 - a0;
        const std::size_t c0 = static_cast<std::size_t>(ak_cl_offs[ak]);
        const std::size_t c1 = static_cast<std::size_t>(ak_cl_offs[ak + 1]);
        const std::size_t k_c = c1 - c0;
        if (n_a_k == 0 || k_c == 0) continue;
        build_peak_buffer_entries_batch_impl(
            n_evals,
            ak_anchors + a0,
            n_a_k,
            rel_u,
            m_cols,
            peak_calc_step,
            rs_mm,
            rp_mm,
            lam_ref,
            ymin_on_ymax,
            static_cast<PeakKind>(peak_kind_i),
            force_positive_fwhm,
            more_accurate_voigt,
            numerical_lor_gauss_conv,
            numerical_area,
            ev_pt_params_arr.data(),
            ev_pt_lor_arr.data(),
            ev_pt_gauss_arr.data(),
            em_lo_arr.data(),
            em_la_arr.data(),
            em_lh_arr.data(),
            em_lg_arr.data(),
            k_all,
            ak_cl_idx + c0,
            k_c,
            ak_em[ak],
            ev_op_offs_arr.data(),
            ev_op_kinds_arr.data(),
            ev_op_f64_arr.data(),
            ev_op_i32_arr.data(),
            shat_data,
            prof_mats.data(),
            a0,
            tot_ent
        );
    }

    std::vector<double> eval_bufs(n_evals * n_x, 0.0);
    const std::size_t pm_stride = tot_ent * m_cols;
    auto run_eval = [&](std::size_t e) {
        batch_pb_synthesize_impl(
            x_eval, n_x,
            th2_src, ev_off + e * n_lines, ev_w + e * n_lines,
            ev_ilo + e * n_lines, ev_ihi + e * n_lines,
            lor, hir, tv,
            prof_mats.data() + e * pm_stride,
            n_lines, tot_ent, m_cols, u0, u_max, inv_dx,
            eval_bufs.data() + e * n_x, false);
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_evals >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t e = 0; e < static_cast<std::ptrdiff_t>(n_evals); ++e) {
            run_eval(static_cast<std::size_t>(e));
        }
    } else
#endif
    {
        for (std::size_t e = 0; e < n_evals; ++e) run_eval(e);
    }

    auto run_col = [&](std::size_t c, std::vector<double>& dy_buf,
                       std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp) {
        const std::int64_t col = cols[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
        const std::int32_t ep = ev_plus[c];
        const std::int32_t em = ev_minus[c];
        const double inv_den = 1.0 / denoms[c];
        const double* yp = eval_bufs.data() + static_cast<std::size_t>(ep) * n_x;
        const double* ym = (em >= 0) ? (eval_bufs.data() + static_cast<std::size_t>(em) * n_x) : base_y;
        dy_buf.resize(n_x);
        for (std::size_t i = 0; i < n_x; ++i) {
            dy_buf[i] = (yp[i] - ym[i]) * inv_den;
        }
        scatter_to_work_grid_col(
            dy_buf.data(), n_x, g, jac_data, jac_cols, row_lo, row_hi,
            col, sign, accumulate, tmp_sorted, tmp_interp);
    };

#ifdef _OPENMP
    if (n_cols >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> dy_buf, tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                run_col(static_cast<std::size_t>(c), dy_buf, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> dy_buf, tmp_sorted, tmp_interp;
    for (std::size_t c = 0; c < n_cols; ++c) run_col(c, dy_buf, tmp_sorted, tmp_interp);
}

auto build_pb_profile_fd_mats_native(
    std::size_t m_cols,
    double peak_calc_step,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray1DConst<double>& em_lo_arr,
    const NbArray1DConst<double>& em_la_arr,
    const NbArray1DConst<double>& em_lh_arr,
    const NbArray1DConst<double>& em_lg_arr,
    const NbArray1DConst<std::int32_t>& ak_anchor_em_idx_arr,
    const NbArray1DConst<std::int32_t>& ak_cluster_idx_arr,
    const NbArray1DConst<std::int32_t>& ak_cluster_offs_arr,
    const NbArray1DConst<double>& ak_th2_anchors_arr,
    const NbArray1DConst<std::int32_t>& ak_anchor_offs_arr,
    const NbArray1DConst<double>& rel_u_arr,
    const NbArray3DConst<double>& ev_pt_params_arr,
    const NbArray2DConst<double>& ev_pt_lor_arr,
    const NbArray2DConst<double>& ev_pt_gauss_arr,
    const NbArray1DConst<std::int32_t>& ev_op_offs_arr,
    const NbArray1DConst<std::int32_t>& ev_op_kinds_arr,
    const NbArray2DConst<double>& ev_op_f64_arr,
    const NbArray2DConst<std::int32_t>& ev_op_i32_arr,
    const NbArray2DConst<double>& shat_intervals_arr
) {
    const std::size_t n_evals = ev_pt_params_arr.shape(0);
    const std::size_t tot_ent = ev_pt_params_arr.shape(1);
    const std::size_t n_ak = ak_anchor_em_idx_arr.shape(0);
    const std::size_t k_all = em_lo_arr.shape(0);
    auto out = make_numpy_2d<double>(n_evals * tot_ent, m_cols);
    double* out_ptr = out.data();
    if (n_evals == 0 || tot_ent == 0 || m_cols == 0 || n_ak == 0 || k_all == 0) {
        return out;
    }
    std::fill_n(out_ptr, n_evals * tot_ent * m_cols, 0.0);

    const std::int32_t* ak_em = ak_anchor_em_idx_arr.data();
    const std::int32_t* ak_cl_idx = ak_cluster_idx_arr.data();
    const std::int32_t* ak_cl_offs = ak_cluster_offs_arr.data();
    const double* ak_anchors = ak_th2_anchors_arr.data();
    const std::int32_t* ak_a_offs = ak_anchor_offs_arr.data();
    const double* rel_u = rel_u_arr.data();
    const double* shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;

    std::size_t max_n_a = 0;
    for (std::size_t ak = 0; ak < n_ak; ++ak) {
        const std::size_t n_a_k = static_cast<std::size_t>(ak_a_offs[ak + 1] - ak_a_offs[ak]);
        if (n_a_k > max_n_a) max_n_a = n_a_k;
    }

    nb::gil_scoped_release release;
#ifdef _OPENMP
    const int nthreads_pb = clamp_threads();
    const bool par_ak = (nthreads_pb > 1) && ((n_ak >= 4 && max_n_a <= 1) || (n_ak >= 16 && max_n_a <= 2));
#pragma omp parallel for num_threads(nthreads_pb) schedule(dynamic, 1) if (par_ak)
#endif
    for (std::ptrdiff_t ak_p = 0; ak_p < static_cast<std::ptrdiff_t>(n_ak); ++ak_p) {
        const std::size_t ak = static_cast<std::size_t>(ak_p);
        const std::size_t a0 = static_cast<std::size_t>(ak_a_offs[ak]);
        const std::size_t a1 = static_cast<std::size_t>(ak_a_offs[ak + 1]);
        const std::size_t n_a_k = a1 - a0;
        const std::size_t c0 = static_cast<std::size_t>(ak_cl_offs[ak]);
        const std::size_t c1 = static_cast<std::size_t>(ak_cl_offs[ak + 1]);
        const std::size_t k_c = c1 - c0;
        if (n_a_k == 0 || k_c == 0) continue;
        build_peak_buffer_entries_batch_impl(
            n_evals,
            ak_anchors + a0,
            n_a_k,
            rel_u,
            m_cols,
            peak_calc_step,
            rs_mm,
            rp_mm,
            lam_ref,
            ymin_on_ymax,
            static_cast<PeakKind>(peak_kind_i),
            force_positive_fwhm,
            more_accurate_voigt,
            numerical_lor_gauss_conv,
            numerical_area,
            ev_pt_params_arr.data(),
            ev_pt_lor_arr.data(),
            ev_pt_gauss_arr.data(),
            em_lo_arr.data(),
            em_la_arr.data(),
            em_lh_arr.data(),
            em_lg_arr.data(),
            k_all,
            ak_cl_idx + c0,
            k_c,
            ak_em[ak],
            ev_op_offs_arr.data(),
            ev_op_kinds_arr.data(),
            ev_op_f64_arr.data(),
            ev_op_i32_arr.data(),
            shat_data,
            out_ptr,
            a0,
            tot_ent
        );
    }
    return out;
}

void eval_pb_profile_fd_cols_from_mats_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& base_y_calc_arr,
    double u0,
    double u_max,
    double inv_dx,
    const NbArray2DConst<double>& prof_mats_arr,
    const NbArray1DConst<double>& th2_src_arr,
    const NbArray2DConst<double>& ev_th2_off_arr,
    const NbArray2DConst<double>& ev_weights_arr,
    const NbArray2DConst<std::int64_t>& ev_i_lo_arr,
    const NbArray2DConst<std::int64_t>& ev_i_hi_arr,
    const NbArray1DConst<std::int64_t>& lo_row_arr,
    const NbArray1DConst<std::int64_t>& hi_row_arr,
    const NbArray1DConst<double>& t_arr,
    const NbArray1DConst<std::int64_t>& col_indices_arr,
    const NbArray1DConst<std::int32_t>& col_ev_plus_arr,
    const NbArray1DConst<std::int32_t>& col_ev_minus_arr,
    const NbArray1DConst<double>& col_denom_arr,
    std::int64_t row_lo,
    std::int64_t row_hi,
    NbArray2DMut<double>& jac_out_arr,
    double sign,
    bool accumulate,
    std::optional<NbArray1DConst<std::int64_t>> x_sort_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> interp_idx_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> interp_w_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> fit_mask_idx_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_evals = ev_th2_off_arr.shape(0);
    const std::size_t m_cols = prof_mats_arr.shape(1);
    const std::size_t tot_ent = (n_evals > 0) ? (prof_mats_arr.shape(0) / n_evals) : 0;
    const std::size_t n_lines = th2_src_arr.shape(0);
    const std::size_t n_cols = col_indices_arr.shape(0);
    if (n_x == 0 || n_evals == 0 || tot_ent == 0 || m_cols == 0 || n_lines == 0 || n_cols == 0 || row_hi <= row_lo) {
        return;
    }

    const GridTransformView g = make_grid_view(x_sort_idx_opt, interp_idx_opt, interp_w_opt, fit_mask_idx_opt);
    const double* x_eval = x_eval_arr.data();
    const double* prof_mats = prof_mats_arr.data();
    const double* th2_src = th2_src_arr.data();
    const double* ev_off = ev_th2_off_arr.data();
    const double* ev_w = ev_weights_arr.data();
    const std::int64_t* ev_ilo = ev_i_lo_arr.data();
    const std::int64_t* ev_ihi = ev_i_hi_arr.data();
    const std::int64_t* lor = lo_row_arr.data();
    const std::int64_t* hir = hi_row_arr.data();
    const double* tv = t_arr.data();

    const double* base_y = base_y_calc_arr.data();
    const std::int64_t* cols = col_indices_arr.data();
    const std::int32_t* ev_plus = col_ev_plus_arr.data();
    const std::int32_t* ev_minus = col_ev_minus_arr.data();
    const double* denoms = col_denom_arr.data();
    double* jac_data = jac_out_arr.data();
    const std::size_t jac_cols = jac_out_arr.shape(1);

    nb::gil_scoped_release release;

    std::vector<double> eval_bufs(n_evals * n_x, 0.0);
    const std::size_t pm_stride = tot_ent * m_cols;
    auto run_eval = [&](std::size_t e) {
        batch_pb_synthesize_impl(
            x_eval, n_x,
            th2_src, ev_off + e * n_lines, ev_w + e * n_lines,
            ev_ilo + e * n_lines, ev_ihi + e * n_lines,
            lor, hir, tv,
            prof_mats + e * pm_stride,
            n_lines, tot_ent, m_cols, u0, u_max, inv_dx,
            eval_bufs.data() + e * n_x, false);
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_evals >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t e = 0; e < static_cast<std::ptrdiff_t>(n_evals); ++e) {
            run_eval(static_cast<std::size_t>(e));
        }
    } else
#endif
    {
        for (std::size_t e = 0; e < n_evals; ++e) run_eval(e);
    }

    auto run_col = [&](std::size_t c, std::vector<double>& dy_buf,
                       std::vector<double>& tmp_sorted, std::vector<double>& tmp_interp) {
        const std::int64_t col = cols[c];
        if (col < 0 || static_cast<std::size_t>(col) >= jac_cols) return;
        const std::int32_t ep = ev_plus[c];
        const std::int32_t em = ev_minus[c];
        const double inv_den = 1.0 / denoms[c];
        const double* yp = eval_bufs.data() + static_cast<std::size_t>(ep) * n_x;
        const double* ym = (em >= 0) ? (eval_bufs.data() + static_cast<std::size_t>(em) * n_x) : base_y;
        dy_buf.resize(n_x);
        for (std::size_t i = 0; i < n_x; ++i) {
            dy_buf[i] = (yp[i] - ym[i]) * inv_den;
        }
        scatter_to_work_grid_col(
            dy_buf.data(), n_x, g, jac_data, jac_cols, row_lo, row_hi,
            col, sign, accumulate, tmp_sorted, tmp_interp);
    };

#ifdef _OPENMP
    if (n_cols >= 2 && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> dy_buf, tmp_sorted, tmp_interp;
#pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_cols); ++c) {
                run_col(static_cast<std::size_t>(c), dy_buf, tmp_sorted, tmp_interp);
            }
        }
        return;
    }
#endif
    std::vector<double> dy_buf, tmp_sorted, tmp_interp;
    for (std::size_t c = 0; c < n_cols; ++c) run_col(c, dy_buf, tmp_sorted, tmp_interp);
}

}  // namespace

void register_jacobian_kernels(nb::module_& m_solver) {
    m_solver.def("eval_cheb_bkg_cols", &eval_cheb_bkg_cols_native,
                 nb::arg("x_calc").noconvert(),
                 nb::arg("lo"), nb::arg("hi"),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("orders").noconvert(),
                 nb::arg("coeff_derivs").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none());
    m_solver.def("synthesize_basis_derivs", &synthesize_basis_derivs_native,
                 nb::arg("n_x_calc"),
                 nb::arg("slice_refl_idx").noconvert(),
                 nb::arg("slice_i_lo").noconvert(),
                 nb::arg("slice_i_hi").noconvert(),
                 nb::arg("slice_phi_off").noconvert(),
                 nb::arg("slice_scale_x").noconvert(),
                 nb::arg("phi_pool").noconvert(),
                 nb::arg("dI_mat").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none());
    m_solver.def("compute_site_dF2_cols", &compute_site_dF2_cols_native,
                 nb::arg("n_cols"), nb::arg("n_refl"),
                 nb::arg("dF2_dxyz").noconvert(),
                 nb::arg("dF2_dbeq").noconvert(),
                 nb::arg("dF2_du6").noconvert(),
                 nb::arg("dF2_dflack").noconvert(),
                 nb::arg("A_sites").noconvert(),
                 nb::arg("B_sites").noconvert(),
                 nb::arg("A01").noconvert(),
                 nb::arg("A11").noconvert(),
                 nb::arg("B01").noconvert(),
                 nb::arg("B11").noconvert(),
                 nb::arg("flack"), nb::arg("has_flack"), nb::arg("ignore_friedel"),
                 nb::arg("f_re_sp").noconvert(),
                 nb::arg("f_im_sp").noconvert(),
                 nb::arg("tgt_col").noconvert(),
                 nb::arg("tgt_kind").noconvert(),
                 nb::arg("tgt_site").noconvert(),
                 nb::arg("tgt_comp").noconvert(),
                 nb::arg("tgt_coeff").noconvert(),
                 nb::arg("refl_scale").noconvert(),
                 nb::arg("d_out").noconvert(),
                 nb::arg("dF2_dstack").none() = nb::none());
    m_solver.def("scr_assemble_jacobian", &scr_assemble_jacobian_native,
                 nb::arg("n_refl"),
                 nb::arg("m_obs").noconvert(),
                 nb::arg("F2").noconvert(),
                 nb::arg("spks").noconvert(),
                 nb::arg("phase_scale"),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("col_kinds").noconvert(),
                 nb::arg("col_subidx").noconvert(),
                 nb::arg("col_scalar").noconvert(),
                 nb::arg("dF2_cols").noconvert(),
                 nb::arg("d_spks_cols").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert());
    m_solver.def("eval_vm_dual_multi", &eval_vm_dual_multi_native,
                 nb::arg("programs"),
                 nb::arg("base_prms").noconvert(),
                 nb::arg("res_scalars_mat").none() = nb::none(),
                 nb::arg("callbacks_per_prog") = nb::list(),
                 nb::arg("query_prog_idx").noconvert(),
                 nb::arg("query_seed_slot").noconvert());
    m_solver.def("eval_vm_dual_array_multi", &eval_vm_dual_array_multi_native,
                 nb::arg("prog"),
                 nb::arg("base_prms").noconvert(),
                 nb::arg("res_scalars").noconvert(),
                 nb::arg("res_arrays"),
                 nb::arg("query_seed_slots").noconvert(),
                 nb::arg("n_pts"));
    m_solver.def("eval_phase_unbuf_ad_cols", &eval_phase_unbuf_ad_cols_native,
                 nb::arg("x_eval").noconvert(),
                 nb::arg("th2_0").noconvert(),
                 nb::arg("th2_off").noconvert(),
                 nb::arg("intensities").noconvert(),
                 nb::arg("pk_steps").noconvert(),
                 nb::arg("loc_dxs").noconvert(),
                 nb::arg("unbounded_x").noconvert(),
                 nb::arg("rs_mm"),
                 nb::arg("em_th2_0").noconvert(),
                 nb::arg("em_w").noconvert(),
                 nb::arg("em_lor").noconvert(),
                 nb::arg("em_gauss").noconvert(),
                 nb::arg("lh_ratios").noconvert(),
                 nb::arg("peak_kind"),
                 nb::arg("force_positive_fwhm"),
                 nb::arg("more_accurate_voigt"),
                 nb::arg("numerical_lor_gauss_conv"),
                 nb::arg("numerical_area"),
                 nb::arg("pt_params").noconvert(),
                 nb::arg("pt_lor").noconvert(),
                 nb::arg("pt_gauss").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("d_th2_0").noconvert(),
                 nb::arg("d_th2_off").noconvert(),
                 nb::arg("d_intensities").noconvert(),
                 nb::arg("d_em_th2_0").noconvert(),
                 nb::arg("d_em_lor").noconvert(),
                 nb::arg("d_em_gauss").noconvert(),
                 nb::arg("d_pt_params").noconvert(),
                 nb::arg("d_pt_lor").noconvert(),
                 nb::arg("d_pt_gauss").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none(),
                 nb::arg("ymin_on_ymax") = 0.0,
                 nb::arg("lam_ref") = 1.540596,
                 nb::arg("em_lo").none() = nb::none());
    m_solver.def("eval_unbuf_fd_cols", &eval_unbuf_fd_cols_native,
                 nb::arg("x_eval").noconvert(),
                 nb::arg("base_y_calc").noconvert(),
                 nb::arg("rs_mm"), nb::arg("rp_mm"), nb::arg("lam_ref"), nb::arg("ymin_on_ymax"),
                 nb::arg("em_w").noconvert(),
                 nb::arg("lh_ratios").noconvert(),
                 nb::arg("em_lo").noconvert(),
                 nb::arg("peak_kind"),
                 nb::arg("force_positive_fwhm"),
                 nb::arg("more_accurate_voigt"),
                 nb::arg("numerical_lor_gauss_conv"),
                 nb::arg("numerical_area"),
                 nb::arg("op_offs").noconvert(),
                 nb::arg("op_kinds").noconvert(),
                 nb::arg("op_f64").noconvert(),
                 nb::arg("op_i32").noconvert(),
                 nb::arg("shat_intervals").noconvert(),
                 nb::arg("has_abs_edge"),
                 nb::arg("abs_edge_params").noconvert(),
                 nb::arg("wppm_offs").noconvert(),
                 nb::arg("wppm_kinds").noconvert(),
                 nb::arg("wppm_params").noconvert(),
                 nb::arg("wppm_correct_is").noconvert(),
                 nb::arg("ev_th2_0").noconvert(),
                 nb::arg("ev_th2_off").noconvert(),
                 nb::arg("ev_intensities").noconvert(),
                 nb::arg("ev_pk_steps").noconvert(),
                 nb::arg("ev_loc_dxs").noconvert(),
                 nb::arg("ev_unbounded").noconvert(),
                 nb::arg("ev_em_th2_0").noconvert(),
                 nb::arg("ev_em_lor").noconvert(),
                 nb::arg("ev_em_gauss").noconvert(),
                 nb::arg("ev_pt_params").noconvert(),
                 nb::arg("ev_pt_lor").noconvert(),
                 nb::arg("ev_pt_gauss").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("col_ev_plus").noconvert(),
                 nb::arg("col_ev_minus").noconvert(),
                 nb::arg("col_denom").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none(),
                 nb::arg("pre_kern_offs").none() = nb::none(),
                 nb::arg("pre_kern_weights").none() = nb::none(),
                 nb::arg("pre_kern_meta").none() = nb::none(),
                 nb::arg("ev_op_f64").none() = nb::none(),
                 nb::arg("ev_wppm_params").none() = nb::none(),
                 nb::arg("cell_eval_mask").none() = nb::none(),
                 nb::arg("base_th2_plus_off").none() = nb::none(),
                 nb::arg("base_pk_steps").none() = nb::none(),
                 nb::arg("base_loc_dxs").none() = nb::none(),
                 nb::arg("base_unb").none() = nb::none(),
                 nb::arg("base_spks").none() = nb::none(),
                 nb::arg("base_sl_ridx").none() = nb::none(),
                 nb::arg("base_sl_ilo").none() = nb::none(),
                 nb::arg("base_sl_ihi").none() = nb::none(),
                 nb::arg("base_sl_vals").none() = nb::none(),
                 nb::arg("base_sl_offs").none() = nb::none(),
                 nb::arg("ev_pre_offs").none() = nb::none(),
                 nb::arg("ev_pre_weights").none() = nb::none(),
                 nb::arg("ev_pre_meta").none() = nb::none(),
                 nb::arg("ev_pre_spans").none() = nb::none());
    m_solver.def("eval_pb_fd_cols", &eval_pb_fd_cols_native,
                 nb::arg("x_eval").noconvert(),
                 nb::arg("base_y_calc").noconvert(),
                 nb::arg("prof_mat").noconvert(),
                 nb::arg("u0"), nb::arg("u_max"), nb::arg("inv_dx"),
                 nb::arg("ev_th2_src").noconvert(),
                 nb::arg("ev_th2_off").noconvert(),
                 nb::arg("ev_weights").noconvert(),
                 nb::arg("ev_i_lo").noconvert(),
                 nb::arg("ev_i_hi").noconvert(),
                 nb::arg("ev_lo_row").noconvert(),
                 nb::arg("ev_hi_row").noconvert(),
                 nb::arg("ev_t").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("col_ev_plus").noconvert(),
                 nb::arg("col_ev_minus").noconvert(),
                 nb::arg("col_denom").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none());
    m_solver.def("eval_pb_profile_fd_cols", &eval_pb_profile_fd_cols_native,
                 nb::arg("x_eval").noconvert(),
                 nb::arg("base_y_calc").noconvert(),
                 nb::arg("u0"), nb::arg("u_max"), nb::arg("inv_dx"), nb::arg("m_cols"),
                 nb::arg("peak_calc_step"), nb::arg("rs_mm"), nb::arg("rp_mm"),
                 nb::arg("lam_ref"), nb::arg("ymin_on_ymax"),
                 nb::arg("peak_kind"), nb::arg("force_positive_fwhm"),
                 nb::arg("more_accurate_voigt"), nb::arg("numerical_lor_gauss_conv"), nb::arg("numerical_area"),
                 nb::arg("em_lo").noconvert(), nb::arg("em_la").noconvert(),
                 nb::arg("em_lh").noconvert(), nb::arg("em_lg").noconvert(),
                 nb::arg("ak_anchor_em_idx").noconvert(),
                 nb::arg("ak_cluster_idx").noconvert(),
                 nb::arg("ak_cluster_offs").noconvert(),
                 nb::arg("ak_th2_anchors").noconvert(),
                 nb::arg("ak_anchor_offs").noconvert(),
                 nb::arg("rel_u").noconvert(),
                 nb::arg("ev_pt_params").noconvert(),
                 nb::arg("ev_pt_lor").noconvert(),
                 nb::arg("ev_pt_gauss").noconvert(),
                 nb::arg("ev_op_offs").noconvert(),
                 nb::arg("ev_op_kinds").noconvert(),
                 nb::arg("ev_op_f64").noconvert(),
                 nb::arg("ev_op_i32").noconvert(),
                 nb::arg("shat_intervals").noconvert(),
                 nb::arg("th2_src").noconvert(),
                 nb::arg("ev_th2_off").noconvert(),
                 nb::arg("ev_weights").noconvert(),
                 nb::arg("ev_i_lo").noconvert(),
                 nb::arg("ev_i_hi").noconvert(),
                 nb::arg("lo_row").noconvert(),
                 nb::arg("hi_row").noconvert(),
                 nb::arg("t_arr").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("col_ev_plus").noconvert(),
                 nb::arg("col_ev_minus").noconvert(),
                 nb::arg("col_denom").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none());
    m_solver.def("build_pb_profile_fd_mats", &build_pb_profile_fd_mats_native,
                 nb::arg("m_cols"),
                 nb::arg("peak_calc_step"), nb::arg("rs_mm"), nb::arg("rp_mm"),
                 nb::arg("lam_ref"), nb::arg("ymin_on_ymax"),
                 nb::arg("peak_kind"), nb::arg("force_positive_fwhm"),
                 nb::arg("more_accurate_voigt"), nb::arg("numerical_lor_gauss_conv"), nb::arg("numerical_area"),
                 nb::arg("em_lo").noconvert(), nb::arg("em_la").noconvert(),
                 nb::arg("em_lh").noconvert(), nb::arg("em_lg").noconvert(),
                 nb::arg("ak_anchor_em_idx").noconvert(),
                 nb::arg("ak_cluster_idx").noconvert(),
                 nb::arg("ak_cluster_offs").noconvert(),
                 nb::arg("ak_th2_anchors").noconvert(),
                 nb::arg("ak_anchor_offs").noconvert(),
                 nb::arg("rel_u").noconvert(),
                 nb::arg("ev_pt_params").noconvert(),
                 nb::arg("ev_pt_lor").noconvert(),
                 nb::arg("ev_pt_gauss").noconvert(),
                 nb::arg("ev_op_offs").noconvert(),
                 nb::arg("ev_op_kinds").noconvert(),
                 nb::arg("ev_op_f64").noconvert(),
                 nb::arg("ev_op_i32").noconvert(),
                 nb::arg("shat_intervals").noconvert());
    m_solver.def("eval_pb_profile_fd_cols_from_mats", &eval_pb_profile_fd_cols_from_mats_native,
                 nb::arg("x_eval").noconvert(),
                 nb::arg("base_y_calc").noconvert(),
                 nb::arg("u0"), nb::arg("u_max"), nb::arg("inv_dx"),
                 nb::arg("prof_mats").noconvert(),
                 nb::arg("th2_src").noconvert(),
                 nb::arg("ev_th2_off").noconvert(),
                 nb::arg("ev_weights").noconvert(),
                 nb::arg("ev_i_lo").noconvert(),
                 nb::arg("ev_i_hi").noconvert(),
                 nb::arg("lo_row").noconvert(),
                 nb::arg("hi_row").noconvert(),
                 nb::arg("t_arr").noconvert(),
                 nb::arg("col_indices").noconvert(),
                 nb::arg("col_ev_plus").noconvert(),
                 nb::arg("col_ev_minus").noconvert(),
                 nb::arg("col_denom").noconvert(),
                 nb::arg("row_lo"), nb::arg("row_hi"),
                 nb::arg("jac_out").noconvert(),
                 nb::arg("sign") = -1.0,
                 nb::arg("accumulate") = false,
                 nb::arg("x_sort_idx").none() = nb::none(),
                 nb::arg("interp_idx").none() = nb::none(),
                 nb::arg("interp_w").none() = nb::none(),
                 nb::arg("fit_mask_idx").none() = nb::none());
    m_solver.def(
        "build_normal_matrix_native",
        [](const NbArray2DConst<double>& j_arr,
           const std::optional<NbArray1DConst<double>>& w_sqrt_opt) {
            const std::size_t m = j_arr.shape(0);
            const std::size_t p = j_arr.shape(1);
            auto a_out = make_numpy_2d<double>(p, p);
            double* a_ptr = a_out.data();
            if (p == 0) return a_out;
            std::fill_n(a_ptr, p * p, 0.0);
            if (m == 0) return a_out;
            const double* j_ptr = j_arr.data();
            const double* w_ptr = (w_sqrt_opt.has_value() && w_sqrt_opt->shape(0) == m) ? w_sqrt_opt->data() : nullptr;
            {
                nb::gil_scoped_release release;
                constexpr std::size_t kRowTile = 256;
                const std::size_t n_tiles = (m + kRowTile - 1) / kRowTile;
#ifdef _OPENMP
                const int nthreads = (m * p >= 4096) ? std::min<int>(clamp_threads(), static_cast<int>(n_tiles)) : 1;
#else
                const int nthreads = 1;
#endif
                std::vector<double> a_locals(static_cast<std::size_t>(nthreads) * p * p, 0.0);
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    double* a_loc = a_locals.data() + static_cast<std::size_t>(tid) * p * p;
                    std::vector<double> tile_t(p * kRowTile);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ti_s = 0; ti_s < static_cast<std::ptrdiff_t>(n_tiles); ++ti_s) {
                        const std::size_t ti = static_cast<std::size_t>(ti_s);
                        const std::size_t r0 = ti * kRowTile;
                        const std::size_t r1 = std::min(m, r0 + kRowTile);
                        const std::size_t len = r1 - r0;
                        if (w_ptr != nullptr) {
                            for (std::size_t r = 0; r < len; ++r) {
                                const double ws = w_ptr[r0 + r];
                                const double* jr = j_ptr + (r0 + r) * p;
                                for (std::size_t c = 0; c < p; ++c) {
                                    tile_t[c * kRowTile + r] = ws * jr[c];
                                }
                            }
                        } else {
                            for (std::size_t r = 0; r < len; ++r) {
                                const double* jr = j_ptr + (r0 + r) * p;
                                for (std::size_t c = 0; c < p; ++c) {
                                    tile_t[c * kRowTile + r] = jr[c];
                                }
                            }
                        }
                        for (std::size_t i = 0; i < p; ++i) {
                            const double* __restrict ci = tile_t.data() + i * kRowTile;
                            double* __restrict ai = a_loc + i * p;
                            for (std::size_t j = i; j < p; ++j) {
                                const double* __restrict cj = tile_t.data() + j * kRowTile;
                                double acc = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:acc)
#endif
                                for (std::size_t r = 0; r < len; ++r) {
                                    acc += ci[r] * cj[r];
                                }
                                ai[j] += acc;
                            }
                        }
                    }
                }
                for (int t = 0; t < nthreads; ++t) {
                    const double* a_loc = a_locals.data() + static_cast<std::size_t>(t) * p * p;
                    for (std::size_t i = 0; i < p; ++i) {
                        for (std::size_t j = i; j < p; ++j) {
                            a_ptr[i * p + j] += a_loc[i * p + j];
                        }
                    }
                }
                for (std::size_t i = 0; i < p; ++i) {
                    for (std::size_t j = 0; j < i; ++j) {
                        a_ptr[i * p + j] = a_ptr[j * p + i];
                    }
                }
            }
            return a_out;
        },
        nb::arg("j_arr").noconvert(),
        nb::arg("w_sqrt").none() = nb::none()
    );
}

}  // namespace newtopas_native

