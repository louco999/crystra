#include "domain_kernels.hpp"
#include "pocketfft_hdronly.h"
#include "vm_internal.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace newtopas_native {

namespace {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;
inline constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
inline constexpr double kSqrt2Pi = 2.506628274631000502415765284811045253;

// ---------------------------------------------------------------------------
// NumPy allocation helpers (MUST be called with GIL held)
// ---------------------------------------------------------------------------

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig> make_numpy_1d(std::size_t n) {
    T* raw = n > 0 ? new T[n]() : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig>(raw, 1, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig> make_numpy_2d(std::size_t r, std::size_t c) {
    const std::size_t tot = r * c;
    T* raw = tot > 0 ? new T[tot]() : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[2] = {r, c};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig>(raw, 2, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<3>, nb::c_contig> make_numpy_3d(
    std::size_t d0, std::size_t d1, std::size_t d2
) {
    const std::size_t tot = d0 * d1 * d2;
    T* raw = tot > 0 ? new T[tot]() : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[3] = {d0, d1, d2};
    return nb::ndarray<nb::numpy, T, nb::ndim<3>, nb::c_contig>(raw, 3, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig> vec_to_numpy_1d(std::vector<T>&& v) {
    const std::size_t n = v.size();
    if (n == 0) {
        return make_numpy_1d<T>(0);
    }
    auto* heap_v = new std::vector<T>(std::move(v));
    T* raw = heap_v->data();
    nb::capsule owner(heap_v, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig>(raw, 1, shape, owner);
}

template <typename T>
inline void check_ptr_1d(const NbArray1DConst<T>& arr, const char* name) {
    if (arr.shape(0) > 0 && arr.data() == nullptr) {
        throw std::invalid_argument(std::string("null ndarray pointer: ") + name);
    }
}

template <typename T>
inline void check_ptr_2d(const NbArray2DConst<T>& arr, const char* name) {
    if (arr.shape(0) > 0 && arr.shape(1) > 0 && arr.data() == nullptr) {
        throw std::invalid_argument(std::string("null ndarray pointer: ") + name);
    }
}

template <typename T>
inline void check_ptr_3d(const NbArray3DConst<T>& arr, const char* name) {
    if (arr.shape(0) > 0 && arr.shape(1) > 0 && arr.shape(2) > 0 && arr.data() == nullptr) {
        throw std::invalid_argument(std::string("null ndarray pointer: ") + name);
    }
}

template <typename T>
inline void check_ptr_1d_mut(const NbArray1DMut<T>& arr, const char* name) {
    if (arr.shape(0) > 0 && arr.data() == nullptr) {
        throw std::invalid_argument(std::string("null mutable ndarray pointer: ") + name);
    }
}

template <typename T>
inline void check_ptr_3d_mut(const NbArray3DMut<T>& arr, const char* name) {
    if (arr.shape(0) > 0 && arr.shape(1) > 0 && arr.shape(2) > 0 && arr.data() == nullptr) {
        throw std::invalid_argument(std::string("null mutable ndarray pointer: ") + name);
    }
}

inline double mod1(double x) noexcept {
    double r = x - std::floor(x);
    if (r >= 1.0) {
        r = 0.0;
    }
    return r;
}

inline std::int64_t pos_mod(std::int64_t a, std::int64_t m) noexcept {
    std::int64_t r = a % m;
    if (r < 0) {
        r += m;
    }
    return r;
}

// ===========================================================================
// 1. Stacking Faults Kernels
// ===========================================================================

void run_draw_ensemble_impl(
    const std::int64_t* init_states,
    const double* u_steps,
    const std::int64_t* edge_deg,
    const double* edge_cdfs_2d,
    const std::int64_t* edge_j_2d,
    const double* edge_da_2d,
    const double* edge_db_2d,
    const double* edge_dz_2d,
    const std::int64_t* edge_cid_2d,
    const double* heights,
    std::int64_t n_seq,
    std::int64_t n_v,
    std::int64_t u_cols,
    std::int64_t k,
    std::int64_t max_deg,
    std::int64_t cn_len,
    std::int64_t* seq_layers,
    double* seq_vx,
    double* seq_vy,
    double* seq_zcum,
    double* seq_tot_c,
    std::int64_t* raw_counts_2d,
    std::int64_t* cname_counts
) {
    if (n_seq <= 0 || n_v <= 0) {
        return;
    }
    const int nthreads = (n_seq >= 4) ? clamp_threads() : 1;
    const std::size_t kk = static_cast<std::size_t>(k * k);
    const std::size_t cn_sz = static_cast<std::size_t>(cn_len);
    std::vector<std::vector<std::int64_t>> tl_raw(static_cast<std::size_t>(nthreads), std::vector<std::int64_t>(kk, 0));
    std::vector<std::vector<std::int64_t>> tl_cn(static_cast<std::size_t>(nthreads), std::vector<std::int64_t>(cn_sz, 0));

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::int64_t* loc_raw = tl_raw[static_cast<std::size_t>(tid)].data();
        std::int64_t* loc_cn = tl_cn[static_cast<std::size_t>(tid)].data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t q = 0; q < n_seq; ++q) {
            std::int64_t st = init_states[q];
            if (st < 0) st = 0;
            if (st >= k) st = k - 1;
            double vx = 0.0;
            double vy = 0.0;
            double zc = 0.0;
            const std::int64_t row_off = q * n_v;
            const std::int64_t u_row_off = q * u_cols;
            for (std::int64_t m = 0; m < n_v; ++m) {
                seq_layers[row_off + m] = st;
                seq_vx[row_off + m] = mod1(vx);
                seq_vy[row_off + m] = mod1(vy);
                seq_zcum[row_off + m] = zc;
                if (m < n_v - 1) {
                    const std::int64_t deg = edge_deg[st];
                    const double u = u_steps[u_row_off + m];
                    const std::int64_t e_base = st * max_deg;
                    std::int64_t e_idx = 0;
                    while (e_idx < deg - 1 && edge_cdfs_2d[e_base + e_idx] <= u) {
                        ++e_idx;
                    }
                    std::int64_t nxt = edge_j_2d[e_base + e_idx];
                    if (nxt < 0) nxt = 0;
                    if (nxt >= k) nxt = k - 1;
                    loc_raw[st * k + nxt] += 1;
                    const std::int64_t cid = edge_cid_2d[e_base + e_idx];
                    if (cid >= 0 && cid < cn_len) {
                        loc_cn[cid] += 1;
                    }
                    vx += edge_da_2d[e_base + e_idx];
                    vy += edge_db_2d[e_base + e_idx];
                    zc += heights[st] + edge_dz_2d[e_base + e_idx];
                    st = nxt;
                } else {
                    zc += heights[st];
                }
            }
            seq_tot_c[q] = zc;
        }
    }

    for (int t = 0; t < nthreads; ++t) {
        const std::int64_t* lr = tl_raw[static_cast<std::size_t>(t)].data();
        for (std::size_t idx = 0; idx < kk; ++idx) {
            raw_counts_2d[idx] += lr[idx];
        }
        const std::int64_t* lc = tl_cn[static_cast<std::size_t>(t)].data();
        for (std::size_t idx = 0; idx < cn_sz; ++idx) {
            cname_counts[idx] += lc[idx];
        }
    }
}

void run_sf_corr_impl(
    const std::int64_t* l_unique,
    const double* seq_sz,
    const std::int64_t* u_grid,
    std::int64_t n_lu,
    std::int64_t n_seq,
    std::int64_t n_v,
    std::int64_t u_count,
    bool is_uniform_sz,
    std::complex<double>* c_out
) {
    if (n_lu <= 0 || u_count <= 0 || n_seq <= 0 || n_v <= 0) {
        return;
    }
    const double inv_nseq = 1.0 / static_cast<double>(n_seq);
    const std::size_t uu = static_cast<std::size_t>(u_count) * static_cast<std::size_t>(u_count);

    if (is_uniform_sz) {
        std::vector<std::int64_t> uniq_mods;
        std::vector<std::int64_t> mod_inv(static_cast<std::size_t>(n_lu));
        std::unordered_map<std::int64_t, std::int64_t> mod_map;
        mod_map.reserve(static_cast<std::size_t>(n_lu));
        for (std::int64_t l_idx = 0; l_idx < n_lu; ++l_idx) {
            const std::int64_t m_neg = pos_mod(-l_unique[l_idx], n_v);
            auto it = mod_map.find(m_neg);
            if (it == mod_map.end()) {
                const std::int64_t idx = static_cast<std::int64_t>(uniq_mods.size());
                uniq_mods.push_back(m_neg);
                mod_map.emplace(m_neg, idx);
                mod_inv[static_cast<std::size_t>(l_idx)] = idx;
            } else {
                mod_inv[static_cast<std::size_t>(l_idx)] = it->second;
            }
        }
        const std::int64_t n_umod = static_cast<std::int64_t>(uniq_mods.size());
        const std::int64_t half_nv = n_v / 2;
        const std::size_t c_mod_elems = static_cast<std::size_t>(n_umod) * uu;

        // Cap thread-local c_mod buffers to ~128 MB total
        int nthreads = (n_seq >= 4) ? clamp_threads() : 1;
        while (nthreads > 1 && static_cast<std::size_t>(nthreads) * c_mod_elems * sizeof(std::complex<double>) > (128ULL << 20)) {
            --nthreads;
        }
        std::vector<std::complex<double>> c_mod(c_mod_elems, std::complex<double>(0.0, 0.0));
        std::vector<std::vector<std::complex<double>>> tl_cmod(
            static_cast<std::size_t>(nthreads),
            std::vector<std::complex<double>>(c_mod_elems, std::complex<double>(0.0, 0.0))
        );

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::complex<double>* loc_cmod = tl_cmod[static_cast<std::size_t>(tid)].data();
            std::vector<double> oh_row(static_cast<std::size_t>(n_v), 0.0);
            std::vector<std::complex<double>> spec_row(static_cast<std::size_t>(half_nv + 1));
            std::vector<std::int64_t> active_u;
            std::vector<std::int64_t> active_pos(static_cast<std::size_t>(u_count), -1);
            std::vector<std::complex<double>> s_active;  // (n_active * n_umod)

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t q = 0; q < n_seq; ++q) {
                active_u.clear();
                const std::int64_t q_off = q * n_v;
                for (std::int64_t m = 0; m < n_v; ++m) {
                    const std::int64_t u = u_grid[q_off + m];
                    if (active_pos[static_cast<std::size_t>(u)] < 0) {
                        active_pos[static_cast<std::size_t>(u)] = static_cast<std::int64_t>(active_u.size());
                        active_u.push_back(u);
                    }
                }
                const std::int64_t n_act = static_cast<std::int64_t>(active_u.size());
                s_active.resize(static_cast<std::size_t>(n_act) * static_cast<std::size_t>(n_umod));

                for (std::int64_t ai = 0; ai < n_act; ++ai) {
                    const std::int64_t u_target = active_u[static_cast<std::size_t>(ai)];
                    std::fill(oh_row.begin(), oh_row.end(), 0.0);
                    for (std::int64_t m = 0; m < n_v; ++m) {
                        if (u_grid[q_off + m] == u_target) {
                            oh_row[static_cast<std::size_t>(m)] = 1.0;
                        }
                    }
                    pocketfft::rfft_1d(oh_row.data(), static_cast<std::size_t>(n_v),
                                       static_cast<std::size_t>(n_v), spec_row.data());
                    std::complex<double>* dst = s_active.data() + static_cast<std::size_t>(ai) * static_cast<std::size_t>(n_umod);
                    for (std::int64_t mi = 0; mi < n_umod; ++mi) {
                        const std::int64_t km = uniq_mods[static_cast<std::size_t>(mi)];
                        if (km <= half_nv) {
                            dst[mi] = spec_row[static_cast<std::size_t>(km)];
                        } else {
                            dst[mi] = std::conj(spec_row[static_cast<std::size_t>(n_v - km)]);
                        }
                    }
                }

                for (std::int64_t ai = 0; ai < n_act; ++ai) {
                    const std::int64_t u = active_u[static_cast<std::size_t>(ai)];
                    const std::complex<double>* su = s_active.data() + static_cast<std::size_t>(ai) * static_cast<std::size_t>(n_umod);
                    for (std::int64_t bi = ai; bi < n_act; ++bi) {
                        const std::int64_t v = active_u[static_cast<std::size_t>(bi)];
                        const std::complex<double>* sv = s_active.data() + static_cast<std::size_t>(bi) * static_cast<std::size_t>(n_umod);
                        for (std::int64_t mi = 0; mi < n_umod; ++mi) {
                            const std::complex<double> prod = su[mi] * std::conj(sv[mi]);
                            const std::size_t m_off = static_cast<std::size_t>(mi) * uu;
                            loc_cmod[m_off + static_cast<std::size_t>(u * u_count + v)] += prod;
                            if (u != v) {
                                loc_cmod[m_off + static_cast<std::size_t>(v * u_count + u)] += std::conj(prod);
                            }
                        }
                    }
                }

                for (const std::int64_t u : active_u) {
                    active_pos[static_cast<std::size_t>(u)] = -1;
                }
            }
        }

        for (int t = 0; t < nthreads; ++t) {
            const std::complex<double>* lc = tl_cmod[static_cast<std::size_t>(t)].data();
            for (std::size_t i = 0; i < c_mod_elems; ++i) {
                c_mod[i] += lc[i];
            }
        }
        for (std::size_t i = 0; i < c_mod_elems; ++i) {
            c_mod[i] *= inv_nseq;
        }

        const int c_threads = (n_lu * u_count >= 1024) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(c_threads) schedule(static)
#endif
        for (std::int64_t l_idx = 0; l_idx < n_lu; ++l_idx) {
            const std::int64_t mi = mod_inv[static_cast<std::size_t>(l_idx)];
            const std::complex<double>* src = c_mod.data() + static_cast<std::size_t>(mi) * uu;
            std::complex<double>* dst = c_out + static_cast<std::size_t>(l_idx) * uu;
            std::memcpy(dst, src, uu * sizeof(std::complex<double>));
        }
        return;
    }

    // Unequal-height path
    const std::int64_t l_abs_max = [&]() {
        std::int64_t mx = 0;
        for (std::int64_t i = 0; i < n_lu; ++i) {
            const std::int64_t v = std::abs(l_unique[i]);
            if (v > mx) mx = v;
        }
        return mx;
    }();
    const std::size_t n_fft = (l_abs_max > 0)
        ? std::max<std::size_t>(256, pocketfft::detail::next_pow2(static_cast<std::size_t>(4 * l_abs_max + 64)))
        : 0;
    const std::size_t n_pairs_chk = (static_cast<std::size_t>(u_count) * static_cast<std::size_t>(u_count + 1)) / 2;
    const bool prefer_ltile = (
        n_lu >= static_cast<std::int64_t>(4 * clamp_threads())
        && n_seq >= 8
        && n_pairs_chk * 16 <= (512ULL << 10)
        && static_cast<double>(n_lu) * static_cast<double>(n_v) <= 500000.0
    );
    const bool use_nufft = (
        !prefer_ltile
        && n_lu >= 16
        && n_seq >= 2
        && l_abs_max > 0
        && n_fft > 0
        && n_fft <= (1ULL << 18)
        && (static_cast<double>(n_lu) * static_cast<double>(n_v) > 2.0 * static_cast<double>(n_fft))
    );
    if (use_nufft) {
        constexpr int kW = 8;
        constexpr double kBeta = 36.8;
        const double inv_w = 1.0 / static_cast<double>(kW);
        const std::size_t half_fft = n_fft / 2;
        const std::size_t nfft_mask = n_fft - 1;
        const double nfft_d = static_cast<double>(n_fft);

        // Precompute exact grid deconvolution factors via unit impulse at x = 0
        std::vector<double> phi0(n_fft, 0.0);
        for (int d = -kW; d <= kW; ++d) {
            const double z = static_cast<double>(d) * inv_w;
            if (std::abs(z) < 1.0) {
                const std::size_t idx = static_cast<std::size_t>(
                    (static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n_fft)) & static_cast<std::int64_t>(nfft_mask)
                );
                phi0[idx] = std::exp(kBeta * (std::sqrt(1.0 - z * z) - 1.0));
            }
        }
        std::vector<std::complex<double>> phi0_spec(half_fft + 1);
        pocketfft::rfft_1d(phi0.data(), n_fft, n_fft, phi0_spec.data());
        std::vector<double> deconv(static_cast<std::size_t>(l_abs_max + 1), 1.0);
        for (std::int64_t k = 0; k <= l_abs_max; ++k) {
            const double denom = phi0_spec[static_cast<std::size_t>(k)].real();
            deconv[static_cast<std::size_t>(k)] = (std::abs(denom) > 1e-30) ? (1.0 / denom) : 1.0;
        }

        const std::size_t c_all_elems = static_cast<std::size_t>(n_lu) * uu;
        int nthreads = (n_seq >= 2) ? clamp_threads() : 1;
        while (nthreads > 1 && static_cast<std::size_t>(nthreads) * c_all_elems * sizeof(std::complex<double>) > (128ULL << 20)) {
            --nthreads;
        }
        std::fill(c_out, c_out + c_all_elems, std::complex<double>(0.0, 0.0));
        std::vector<std::vector<std::complex<double>>> tl_cmod(
            static_cast<std::size_t>(nthreads),
            std::vector<std::complex<double>>(c_all_elems, std::complex<double>(0.0, 0.0))
        );

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::complex<double>* loc_c = tl_cmod[static_cast<std::size_t>(tid)].data();
            std::vector<double> grid_buf(n_fft, 0.0);
            std::vector<std::complex<double>> spec_row(half_fft + 1);
            std::vector<std::int64_t> active_u;
            std::vector<std::int64_t> active_pos(static_cast<std::size_t>(u_count), -1);
            std::vector<std::complex<double>> s_active;

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t q = 0; q < n_seq; ++q) {
                active_u.clear();
                const std::int64_t q_off = q * n_v;
                for (std::int64_t m = 0; m < n_v; ++m) {
                    const std::int64_t u = u_grid[q_off + m];
                    if (active_pos[static_cast<std::size_t>(u)] < 0) {
                        active_pos[static_cast<std::size_t>(u)] = static_cast<std::int64_t>(active_u.size());
                        active_u.push_back(u);
                    }
                }
                const std::int64_t n_act = static_cast<std::int64_t>(active_u.size());
                s_active.resize(static_cast<std::size_t>(n_act) * static_cast<std::size_t>(n_lu));

                for (std::int64_t ai = 0; ai < n_act; ++ai) {
                    const std::int64_t u_target = active_u[static_cast<std::size_t>(ai)];
                    std::fill(grid_buf.begin(), grid_buf.end(), 0.0);
                    for (std::int64_t m = 0; m < n_v; ++m) {
                        if (u_grid[q_off + m] != u_target) continue;
                        const double sz = seq_sz[q_off + m];
                        const double x = sz - std::floor(sz);
                        const double g = nfft_d * x;
                        const std::int64_t rc = static_cast<std::int64_t>(std::llround(g));
                        for (int d = -kW; d <= kW; ++d) {
                            const double z = (static_cast<double>(rc + d) - g) * inv_w;
                            if (std::abs(z) < 1.0) {
                                const std::size_t idx = static_cast<std::size_t>(
                                    (rc + static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n_fft)) & static_cast<std::int64_t>(nfft_mask)
                                );
                                grid_buf[idx] += std::exp(kBeta * (std::sqrt(1.0 - z * z) - 1.0));
                            }
                        }
                    }
                    pocketfft::rfft_1d(grid_buf.data(), n_fft, n_fft, spec_row.data());
                    std::complex<double>* dst = s_active.data() + static_cast<std::size_t>(ai) * static_cast<std::size_t>(n_lu);
                    for (std::int64_t li = 0; li < n_lu; ++li) {
                        const std::int64_t lv = l_unique[li];
                        const std::size_t ak = static_cast<std::size_t>(std::abs(lv));
                        const std::complex<double> raw_v = (lv < 0) ? spec_row[ak] : std::conj(spec_row[ak]);
                        dst[li] = raw_v * deconv[ak];
                    }
                }

                for (std::int64_t ai = 0; ai < n_act; ++ai) {
                    const std::int64_t u = active_u[static_cast<std::size_t>(ai)];
                    const std::complex<double>* su = s_active.data() + static_cast<std::size_t>(ai) * static_cast<std::size_t>(n_lu);
                    for (std::int64_t bi = ai; bi < n_act; ++bi) {
                        const std::int64_t v = active_u[static_cast<std::size_t>(bi)];
                        const std::complex<double>* sv = s_active.data() + static_cast<std::size_t>(bi) * static_cast<std::size_t>(n_lu);
                        for (std::int64_t li = 0; li < n_lu; ++li) {
                            const std::complex<double> prod = su[li] * std::conj(sv[li]);
                            const std::size_t l_off = static_cast<std::size_t>(li) * uu;
                            loc_c[l_off + static_cast<std::size_t>(u * u_count + v)] += prod;
                            if (u != v) {
                                loc_c[l_off + static_cast<std::size_t>(v * u_count + u)] += std::conj(prod);
                            }
                        }
                    }
                }

                for (const std::int64_t u : active_u) {
                    active_pos[static_cast<std::size_t>(u)] = -1;
                }
            }
        }

        for (int t = 0; t < nthreads; ++t) {
            const std::complex<double>* lc = tl_cmod[static_cast<std::size_t>(t)].data();
            for (std::size_t i = 0; i < c_all_elems; ++i) {
                c_out[i] += lc[i];
            }
        }
        for (std::size_t i = 0; i < c_all_elems; ++i) {
            c_out[i] *= inv_nseq;
        }
        return;
    }

    const int nthreads = clamp_threads();
    const std::size_t n_pairs = (static_cast<std::size_t>(u_count) * static_cast<std::size_t>(u_count + 1)) / 2;
    if (n_lu >= static_cast<std::int64_t>(4 * nthreads) && n_seq >= 8 && n_pairs * 16 <= (512ULL << 10)) {
        struct LRun {
            std::int64_t rb;
            std::int64_t re;
        };
        std::vector<LRun> runs;
        runs.reserve(static_cast<std::size_t>(n_lu));
        std::int64_t r_beg = 0;
        while (r_beg < n_lu) {
            std::int64_t r_end = r_beg + 1;
            while (r_end < n_lu && l_unique[r_end] == l_unique[r_end - 1] + 1) {
                ++r_end;
            }
            runs.push_back(LRun{r_beg, r_end});
            r_beg = r_end;
        }
        std::vector<std::size_t> tri_row_off(static_cast<std::size_t>(u_count), 0);
        for (std::int64_t u = 1; u < u_count; ++u) {
            tri_row_off[static_cast<std::size_t>(u)] =
                tri_row_off[static_cast<std::size_t>(u - 1)] + static_cast<std::size_t>(u_count - (u - 1));
        }
        const std::int64_t l_tile = std::clamp<std::int64_t>(
            std::min<std::int64_t>(
                128,
                std::max<std::int64_t>(16, static_cast<std::int64_t>(24576) / std::max<std::int64_t>(1, static_cast<std::int64_t>(n_pairs)))
            ),
            16,
            128
        );
        const std::int64_t n_tiles = (n_lu + l_tile - 1) / l_tile;
        const double inv_nseq = 1.0 / static_cast<double>(n_seq);
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            const std::size_t tile_u_sz = static_cast<std::size_t>(u_count) * static_cast<std::size_t>(l_tile);
            const std::size_t tile_p_sz = n_pairs * static_cast<std::size_t>(l_tile);
            std::vector<double> s_re(tile_u_sz, 0.0);
            std::vector<double> s_im(tile_u_sz, 0.0);
            std::vector<double> loc_re(tile_p_sz, 0.0);
            std::vector<double> loc_im(tile_p_sz, 0.0);
            std::vector<std::int8_t> active_pos(static_cast<std::size_t>(u_count), -1);
            std::vector<std::int64_t> active_u;
            active_u.reserve(static_cast<std::size_t>(u_count));
            std::vector<LRun> sub_runs;
            sub_runs.reserve(runs.size());

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::int64_t ti = 0; ti < n_tiles; ++ti) {
                const std::int64_t lb = ti * l_tile;
                const std::int64_t le = std::min(n_lu, lb + l_tile);
                const std::int64_t tlen = le - lb;
                sub_runs.clear();
                for (const LRun& lr : runs) {
                    const std::int64_t sb = std::max(lr.rb, lb);
                    const std::int64_t se = std::min(lr.re, le);
                    if (sb < se) sub_runs.push_back(LRun{sb, se});
                }
                std::fill_n(loc_re.data(), n_pairs * static_cast<std::size_t>(tlen), 0.0);
                std::fill_n(loc_im.data(), n_pairs * static_cast<std::size_t>(tlen), 0.0);

                for (std::int64_t q = 0; q < n_seq; ++q) {
                    active_u.clear();
                    const std::int64_t q_off = q * n_v;
                    for (std::int64_t m = 0; m < n_v; ++m) {
                        const std::int64_t u = u_grid[q_off + m];
                        if (active_pos[static_cast<std::size_t>(u)] < 0) {
                            const std::size_t off_u = static_cast<std::size_t>(u) * static_cast<std::size_t>(tlen);
                            std::fill_n(s_re.data() + off_u, static_cast<std::size_t>(tlen), 0.0);
                            std::fill_n(s_im.data() + off_u, static_cast<std::size_t>(tlen), 0.0);
                            active_pos[static_cast<std::size_t>(u)] = 1;
                            active_u.push_back(u);
                        }
                        const double sz = seq_sz[q_off + m];
                        const double ang_step = kTwoPi * sz;
                        const double c1 = std::cos(ang_step);
                        const double s1 = std::sin(ang_step);
                        double ck[8], sk[8];
                        ck[0] = 1.0; sk[0] = 0.0;
                        for (int k = 1; k < 8; ++k) {
                            ck[k] = ck[k - 1] * c1 - sk[k - 1] * s1;
                            sk[k] = ck[k - 1] * s1 + sk[k - 1] * c1;
                        }
                        const double c8 = ck[7] * c1 - sk[7] * s1;
                        const double s8 = ck[7] * s1 + sk[7] * c1;
                        double* __restrict__ dst_re = s_re.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(tlen);
                        double* __restrict__ dst_im = s_im.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(tlen);
                        for (const LRun& sr : sub_runs) {
                            const double ang0 = kTwoPi * static_cast<double>(l_unique[sr.rb]) * sz;
                            const double rc0 = std::cos(ang0);
                            const double ic0 = std::sin(ang0);
                            double rc[8], ic[8];
                            for (int k = 0; k < 8; ++k) {
                                rc[k] = rc0 * ck[k] - ic0 * sk[k];
                                ic[k] = rc0 * sk[k] + ic0 * ck[k];
                            }
                            std::int64_t li = sr.rb;
                            for (; li + 8 <= sr.re; li += 8) {
                                const std::size_t base_k = static_cast<std::size_t>(li - lb);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (int k = 0; k < 8; ++k) {
                                    dst_re[base_k + static_cast<std::size_t>(k)] += rc[k];
                                    dst_im[base_k + static_cast<std::size_t>(k)] += ic[k];
                                    const double nt = rc[k] * c8 - ic[k] * s8;
                                    ic[k] = rc[k] * s8 + ic[k] * c8;
                                    rc[k] = nt;
                                }
                            }
                            if (li < sr.re) {
                                const double ang_t = kTwoPi * static_cast<double>(l_unique[li]) * sz;
                                double rct = std::cos(ang_t);
                                double ict = std::sin(ang_t);
                                for (; li < sr.re; ++li) {
                                    const std::size_t idx_t = static_cast<std::size_t>(li - lb);
                                    dst_re[idx_t] += rct;
                                    dst_im[idx_t] += ict;
                                    const double nt = rct * c1 - ict * s1;
                                    ict = rct * s1 + ict * c1;
                                    rct = nt;
                                }
                            }
                        }
                    }
                    std::sort(active_u.begin(), active_u.end());
                    const std::size_t n_act = active_u.size();
                    for (std::size_t ai = 0; ai < n_act; ++ai) {
                        const std::int64_t u = active_u[ai];
                        const double* __restrict__ ru = s_re.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(tlen);
                        const double* __restrict__ iu = s_im.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(tlen);
                        const std::size_t row_u = tri_row_off[static_cast<std::size_t>(u)];
                        for (std::size_t bi = ai; bi < n_act; ++bi) {
                            const std::int64_t v = active_u[bi];
                            const double* __restrict__ rv = s_re.data() + static_cast<std::size_t>(v) * static_cast<std::size_t>(tlen);
                            const double* __restrict__ iv = s_im.data() + static_cast<std::size_t>(v) * static_cast<std::size_t>(tlen);
                            const std::size_t pair_idx = row_u + static_cast<std::size_t>(v - u);
                            double* __restrict__ out_re = loc_re.data() + pair_idx * static_cast<std::size_t>(tlen);
                            double* __restrict__ out_im = loc_im.data() + pair_idx * static_cast<std::size_t>(tlen);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::int64_t li = 0; li < tlen; ++li) {
                                out_re[li] += ru[li] * rv[li] + iu[li] * iv[li];
                                out_im[li] += iu[li] * rv[li] - ru[li] * iv[li];
                            }
                        }
                    }
                    for (const std::int64_t u : active_u) {
                        active_pos[static_cast<std::size_t>(u)] = -1;
                    }
                }
                for (std::int64_t u = 0; u < u_count; ++u) {
                    const std::size_t row_u = tri_row_off[static_cast<std::size_t>(u)];
                    for (std::int64_t v = u; v < u_count; ++v) {
                        const std::size_t pair_idx = row_u + static_cast<std::size_t>(v - u);
                        const double* __restrict__ src_re = loc_re.data() + pair_idx * static_cast<std::size_t>(tlen);
                        const double* __restrict__ src_im = loc_im.data() + pair_idx * static_cast<std::size_t>(tlen);
                        for (std::int64_t lo = 0; lo < tlen; ++lo) {
                            std::complex<double>* __restrict__ c_blk = c_out + static_cast<std::size_t>(lb + lo) * uu;
                            const double sr = src_re[lo] * inv_nseq;
                            if (u == v) {
                                c_blk[static_cast<std::size_t>(u * u_count + u)] = std::complex<double>(sr, 0.0);
                            } else {
                                const double si = src_im[lo] * inv_nseq;
                                c_blk[static_cast<std::size_t>(u * u_count + v)] = std::complex<double>(sr, si);
                                c_blk[static_cast<std::size_t>(v * u_count + u)] = std::complex<double>(sr, -si);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    const std::size_t tl_l_bytes = static_cast<std::size_t>(nthreads) * static_cast<std::size_t>(n_lu) * n_pairs * (2 * sizeof(double));
    if (n_lu > 1 && n_seq >= 8 && tl_l_bytes <= (64ULL << 20)) {
        // Group l_unique into unit-step runs so each (q, m) evaluates cos/sin(2*pi*sz) once + complex rotator
        struct LRun {
            std::int64_t rb;
            std::int64_t re;
        };
        std::vector<LRun> runs;
        runs.reserve(static_cast<std::size_t>(n_lu));
        std::int64_t r_beg = 0;
        while (r_beg < n_lu) {
            std::int64_t r_end = r_beg + 1;
            while (r_end < n_lu && l_unique[r_end] == l_unique[r_end - 1] + 1) {
                ++r_end;
            }
            runs.push_back(LRun{r_beg, r_end});
            r_beg = r_end;
        }
        const std::size_t c_all_elems = static_cast<std::size_t>(n_lu) * uu;
        const std::size_t pair_lu_sz = n_pairs * static_cast<std::size_t>(n_lu);
        std::vector<std::vector<double>> tl_re(
            static_cast<std::size_t>(nthreads),
            std::vector<double>(pair_lu_sz, 0.0)
        );
        std::vector<std::vector<double>> tl_im(
            static_cast<std::size_t>(nthreads),
            std::vector<double>(pair_lu_sz, 0.0)
        );
        std::vector<std::size_t> tri_row_off(static_cast<std::size_t>(u_count), 0);
        for (std::int64_t u = 1; u < u_count; ++u) {
            tri_row_off[static_cast<std::size_t>(u)] =
                tri_row_off[static_cast<std::size_t>(u - 1)] + static_cast<std::size_t>(u_count - (u - 1));
        }
        const double inv_nseq = 1.0 / static_cast<double>(n_seq);
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* __restrict__ loc_re = tl_re[static_cast<std::size_t>(tid)].data();
            double* __restrict__ loc_im = tl_im[static_cast<std::size_t>(tid)].data();
            const std::size_t ul_sz = static_cast<std::size_t>(u_count) * static_cast<std::size_t>(n_lu);
            std::vector<double> s_re(ul_sz, 0.0);
            std::vector<double> s_im(ul_sz, 0.0);
            std::vector<std::int64_t> active_pos(static_cast<std::size_t>(u_count), -1);
            std::vector<std::int64_t> active_u;
            active_u.reserve(static_cast<std::size_t>(std::min<std::int64_t>(u_count, n_v)));

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t q = 0; q < n_seq; ++q) {
                active_u.clear();
                const std::int64_t q_off = q * n_v;
                for (std::int64_t m = 0; m < n_v; ++m) {
                    const std::int64_t u = u_grid[q_off + m];
                    if (active_pos[static_cast<std::size_t>(u)] < 0) {
                        const std::size_t off_u = static_cast<std::size_t>(u) * static_cast<std::size_t>(n_lu);
                        std::fill_n(s_re.data() + off_u, static_cast<std::size_t>(n_lu), 0.0);
                        std::fill_n(s_im.data() + off_u, static_cast<std::size_t>(n_lu), 0.0);
                        active_pos[static_cast<std::size_t>(u)] = 1;
                        active_u.push_back(u);
                    }
                    const double sz = seq_sz[q_off + m];
                    const double ang_step = kTwoPi * sz;
                    const double c1 = std::cos(ang_step);
                    const double s1 = std::sin(ang_step);
                    double ck[8], sk[8];
                    ck[0] = 1.0; sk[0] = 0.0;
                    for (int k = 1; k < 8; ++k) {
                        ck[k] = ck[k - 1] * c1 - sk[k - 1] * s1;
                        sk[k] = ck[k - 1] * s1 + sk[k - 1] * c1;
                    }
                    const double c8 = ck[7] * c1 - sk[7] * s1;
                    const double s8 = ck[7] * s1 + sk[7] * c1;
                    double* __restrict__ dst_re = s_re.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(n_lu);
                    double* __restrict__ dst_im = s_im.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(n_lu);
                    for (const LRun& lr : runs) {
                        for (std::int64_t blk = lr.rb; blk < lr.re; blk += 512) {
                            const std::int64_t blk_end = std::min(lr.re, blk + std::int64_t{512});
                            const double ang0 = kTwoPi * static_cast<double>(l_unique[blk]) * sz;
                            const double rc0 = std::cos(ang0);
                            const double ic0 = std::sin(ang0);
                            double rc[8], ic[8];
                            for (int k = 0; k < 8; ++k) {
                                rc[k] = rc0 * ck[k] - ic0 * sk[k];
                                ic[k] = rc0 * sk[k] + ic0 * ck[k];
                            }
                            std::int64_t li = blk;
                            for (; li + 8 <= blk_end; li += 8) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (int k = 0; k < 8; ++k) {
                                    const std::size_t idx_l = static_cast<std::size_t>(li + k);
                                    dst_re[idx_l] += rc[k];
                                    dst_im[idx_l] += ic[k];
                                    const double nt = rc[k] * c8 - ic[k] * s8;
                                    ic[k] = rc[k] * s8 + ic[k] * c8;
                                    rc[k] = nt;
                                }
                            }
                            if (li < blk_end) {
                                const double ang_t = kTwoPi * static_cast<double>(l_unique[li]) * sz;
                                double rct = std::cos(ang_t);
                                double ict = std::sin(ang_t);
                                for (; li < blk_end; ++li) {
                                    dst_re[static_cast<std::size_t>(li)] += rct;
                                    dst_im[static_cast<std::size_t>(li)] += ict;
                                    const double nt = rct * c1 - ict * s1;
                                    ict = rct * s1 + ict * c1;
                                    rct = nt;
                                }
                            }
                        }
                    }
                }
                std::sort(active_u.begin(), active_u.end());
                const std::size_t n_act = active_u.size();
                for (std::size_t ai = 0; ai < n_act; ++ai) {
                    const std::int64_t u = active_u[ai];
                    const double* __restrict__ ru = s_re.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(n_lu);
                    const double* __restrict__ iu = s_im.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(n_lu);
                    const std::size_t row_u = tri_row_off[static_cast<std::size_t>(u)];
                    for (std::size_t bi = ai; bi < n_act; ++bi) {
                        const std::int64_t v = active_u[bi];
                        const double* __restrict__ rv = s_re.data() + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_lu);
                        const double* __restrict__ iv = s_im.data() + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_lu);
                        const std::size_t p_idx = row_u + static_cast<std::size_t>(v - u);
                        double* __restrict__ out_re = loc_re + p_idx * static_cast<std::size_t>(n_lu);
                        double* __restrict__ out_im = loc_im + p_idx * static_cast<std::size_t>(n_lu);
                        if (u == v) {
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::int64_t li = 0; li < n_lu; ++li) {
                                out_re[li] += ru[li] * rv[li] + iu[li] * iv[li];
                            }
                        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::int64_t li = 0; li < n_lu; ++li) {
                                out_re[li] += ru[li] * rv[li] + iu[li] * iv[li];
                                out_im[li] += iu[li] * rv[li] - ru[li] * iv[li];
                            }
                        }
                    }
                }
                for (const std::int64_t u : active_u) {
                    active_pos[static_cast<std::size_t>(u)] = -1;
                }
            }
        }
        std::fill(c_out, c_out + c_all_elems, std::complex<double>(0.0, 0.0));
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_lu >= 16 && nthreads > 1)
#endif
        for (std::int64_t li = 0; li < n_lu; ++li) {
            std::complex<double>* __restrict__ c_blk = c_out + static_cast<std::size_t>(li) * uu;
            for (std::int64_t u = 0; u < u_count; ++u) {
                const std::size_t row_u = tri_row_off[static_cast<std::size_t>(u)];
                for (std::int64_t v = u; v < u_count; ++v) {
                    const std::size_t off_p = (row_u + static_cast<std::size_t>(v - u)) * static_cast<std::size_t>(n_lu) + static_cast<std::size_t>(li);
                    double s_r = 0.0, s_i = 0.0;
                    for (int t = 0; t < nthreads; ++t) {
                        s_r += tl_re[static_cast<std::size_t>(t)][off_p];
                        s_i += tl_im[static_cast<std::size_t>(t)][off_p];
                    }
                    s_r *= inv_nseq;
                    s_i *= inv_nseq;
                    if (u == v) {
                        c_blk[static_cast<std::size_t>(u * u_count + u)] = std::complex<double>(s_r, 0.0);
                    } else {
                        c_blk[static_cast<std::size_t>(u * u_count + v)] = std::complex<double>(s_r, s_i);
                        c_blk[static_cast<std::size_t>(v * u_count + u)] = std::complex<double>(s_r, -s_i);
                    }
                }
            }
        }
        return;
    }
    if (n_lu >= nthreads || n_seq < 8 || static_cast<std::size_t>(nthreads) * uu * sizeof(std::complex<double>) > (64ULL << 20)) {
        const int eff_threads = (n_lu > 1) ? std::min<int>(nthreads, static_cast<int>(n_lu)) : 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> s_re(static_cast<std::size_t>(u_count));
            std::vector<double> s_im(static_cast<std::size_t>(u_count));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::int64_t l_idx = 0; l_idx < n_lu; ++l_idx) {
                const double two_pi_l = kTwoPi * static_cast<double>(l_unique[l_idx]);
                std::complex<double>* c_blk = c_out + static_cast<std::size_t>(l_idx) * uu;
                std::fill(c_blk, c_blk + uu, std::complex<double>(0.0, 0.0));
                for (std::int64_t q = 0; q < n_seq; ++q) {
                    std::fill(s_re.begin(), s_re.end(), 0.0);
                    std::fill(s_im.begin(), s_im.end(), 0.0);
                    const std::int64_t q_off = q * n_v;
                    for (std::int64_t m = 0; m < n_v; ++m) {
                        const double ang = two_pi_l * seq_sz[q_off + m];
                        const std::int64_t u = u_grid[q_off + m];
                        s_re[static_cast<std::size_t>(u)] += std::cos(ang);
                        s_im[static_cast<std::size_t>(u)] += std::sin(ang);
                    }
                    for (std::int64_t u = 0; u < u_count; ++u) {
                        const double ru = s_re[static_cast<std::size_t>(u)];
                        const double iu = s_im[static_cast<std::size_t>(u)];
                        if (ru == 0.0 && iu == 0.0) continue;
                        for (std::int64_t v = u; v < u_count; ++v) {
                            const double rv = s_re[static_cast<std::size_t>(v)];
                            const double iv = s_im[static_cast<std::size_t>(v)];
                            if (rv == 0.0 && iv == 0.0) continue;
                            const double re_uv = ru * rv + iu * iv;
                            const double im_uv = iu * rv - ru * iv;
                            c_blk[static_cast<std::size_t>(u * u_count + v)] += std::complex<double>(re_uv, im_uv);
                        }
                    }
                }
                for (std::int64_t u = 0; u < u_count; ++u) {
                    c_blk[static_cast<std::size_t>(u * u_count + u)] *= inv_nseq;
                    for (std::int64_t v = u + 1; v < u_count; ++v) {
                        const std::complex<double> val = c_blk[static_cast<std::size_t>(u * u_count + v)] * inv_nseq;
                        c_blk[static_cast<std::size_t>(u * u_count + v)] = val;
                        c_blk[static_cast<std::size_t>(v * u_count + u)] = std::conj(val);
                    }
                }
            }
        }
    } else {
        // Few l_unique values, parallelize across sequences q
        std::vector<std::vector<std::complex<double>>> tl_c(
            static_cast<std::size_t>(nthreads),
            std::vector<std::complex<double>>(uu, std::complex<double>(0.0, 0.0))
        );
        for (std::int64_t l_idx = 0; l_idx < n_lu; ++l_idx) {
            const double two_pi_l = kTwoPi * static_cast<double>(l_unique[l_idx]);
            for (int t = 0; t < nthreads; ++t) {
                std::fill(tl_c[static_cast<std::size_t>(t)].begin(), tl_c[static_cast<std::size_t>(t)].end(), std::complex<double>(0.0, 0.0));
            }
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                std::complex<double>* loc_c = tl_c[static_cast<std::size_t>(tid)].data();
                std::vector<double> s_re(static_cast<std::size_t>(u_count));
                std::vector<double> s_im(static_cast<std::size_t>(u_count));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t q = 0; q < n_seq; ++q) {
                    std::fill(s_re.begin(), s_re.end(), 0.0);
                    std::fill(s_im.begin(), s_im.end(), 0.0);
                    const std::int64_t q_off = q * n_v;
                    for (std::int64_t m = 0; m < n_v; ++m) {
                        const double ang = two_pi_l * seq_sz[q_off + m];
                        const std::int64_t u = u_grid[q_off + m];
                        s_re[static_cast<std::size_t>(u)] += std::cos(ang);
                        s_im[static_cast<std::size_t>(u)] += std::sin(ang);
                    }
                    for (std::int64_t u = 0; u < u_count; ++u) {
                        const double ru = s_re[static_cast<std::size_t>(u)];
                        const double iu = s_im[static_cast<std::size_t>(u)];
                        if (ru == 0.0 && iu == 0.0) continue;
                        for (std::int64_t v = u; v < u_count; ++v) {
                            const double rv = s_re[static_cast<std::size_t>(v)];
                            const double iv = s_im[static_cast<std::size_t>(v)];
                            if (rv == 0.0 && iv == 0.0) continue;
                            loc_c[static_cast<std::size_t>(u * u_count + v)] += std::complex<double>(
                                ru * rv + iu * iv, iu * rv - ru * iv
                            );
                        }
                    }
                }
            }
            std::complex<double>* c_blk = c_out + static_cast<std::size_t>(l_idx) * uu;
            for (int t = 0; t < nthreads; ++t) {
                const std::complex<double>* lc = tl_c[static_cast<std::size_t>(t)].data();
                for (std::size_t idx = 0; idx < uu; ++idx) {
                    c_blk[idx] += lc[idx];
                }
            }
            for (std::int64_t u = 0; u < u_count; ++u) {
                c_blk[static_cast<std::size_t>(u * u_count + u)] *= inv_nseq;
                for (std::int64_t v = u + 1; v < u_count; ++v) {
                    const std::complex<double> val = c_blk[static_cast<std::size_t>(u * u_count + v)] * inv_nseq;
                    c_blk[static_cast<std::size_t>(u * u_count + v)] = val;
                    c_blk[static_cast<std::size_t>(v * u_count + u)] = std::conj(val);
                }
            }
        }
    }
}

nb::tuple draw_ensemble_native(
    const NbArray1DConst<std::int64_t>& init_states,
    const NbArray2DConst<double>& u_steps,
    const NbArray1DConst<std::int64_t>& edge_deg,
    const NbArray2DConst<double>& edge_cdfs_2d,
    const NbArray2DConst<std::int64_t>& edge_j_2d,
    const NbArray2DConst<double>& edge_da_2d,
    const NbArray2DConst<double>& edge_db_2d,
    const NbArray2DConst<double>& edge_dz_2d,
    const NbArray2DConst<std::int64_t>& edge_cid_2d,
    const NbArray1DConst<double>& heights,
    std::int64_t k,
    std::int64_t n_cnames
) {
    check_ptr_1d(init_states, "init_states");
    check_ptr_2d(u_steps, "u_steps");
    check_ptr_1d(edge_deg, "edge_deg");
    check_ptr_2d(edge_cdfs_2d, "edge_cdfs_2d");
    check_ptr_2d(edge_j_2d, "edge_j_2d");
    check_ptr_2d(edge_da_2d, "edge_da_2d");
    check_ptr_2d(edge_db_2d, "edge_db_2d");
    check_ptr_2d(edge_dz_2d, "edge_dz_2d");
    check_ptr_2d(edge_cid_2d, "edge_cid_2d");
    check_ptr_1d(heights, "heights");

    if (k < 1) {
        throw std::invalid_argument("k must be >= 1");
    }
    const std::int64_t n_seq = static_cast<std::int64_t>(init_states.shape(0));
    if (static_cast<std::int64_t>(u_steps.shape(0)) != n_seq) {
        throw std::invalid_argument("u_steps row count mismatch");
    }
    const std::int64_t u_cols = static_cast<std::int64_t>(u_steps.shape(1));
    const std::int64_t n_v = (n_seq > 0) ? (u_cols + 1) : 0;
    const std::int64_t max_deg = static_cast<std::int64_t>(edge_cdfs_2d.shape(1));
    const std::int64_t cn_len = std::max<std::int64_t>(1, n_cnames);

    if (static_cast<std::int64_t>(edge_deg.shape(0)) != k ||
        static_cast<std::int64_t>(heights.shape(0)) != k ||
        static_cast<std::int64_t>(edge_cdfs_2d.shape(0)) != k ||
        static_cast<std::int64_t>(edge_j_2d.shape(0)) != k ||
        static_cast<std::int64_t>(edge_da_2d.shape(0)) != k ||
        static_cast<std::int64_t>(edge_db_2d.shape(0)) != k ||
        static_cast<std::int64_t>(edge_dz_2d.shape(0)) != k ||
        static_cast<std::int64_t>(edge_cid_2d.shape(0)) != k) {
        throw std::invalid_argument("edge table dimension mismatch with k");
    }

    auto seq_layers = make_numpy_2d<std::int64_t>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_vx = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_vy = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_zcum = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_tot_c = make_numpy_1d<double>(static_cast<std::size_t>(n_seq));
    auto raw_counts_2d = make_numpy_2d<std::int64_t>(static_cast<std::size_t>(k), static_cast<std::size_t>(k));
    auto cname_counts = make_numpy_1d<std::int64_t>(static_cast<std::size_t>(cn_len));

    {
        nb::gil_scoped_release release;
        run_draw_ensemble_impl(
            init_states.data(), u_steps.data(), edge_deg.data(),
            edge_cdfs_2d.data(), edge_j_2d.data(), edge_da_2d.data(),
            edge_db_2d.data(), edge_dz_2d.data(), edge_cid_2d.data(),
            heights.data(), n_seq, n_v, u_cols, k, max_deg, cn_len,
            seq_layers.data(), seq_vx.data(), seq_vy.data(),
            seq_zcum.data(), seq_tot_c.data(),
            raw_counts_2d.data(), cname_counts.data()
        );
    }

    return nb::make_tuple(seq_layers, seq_vx, seq_vy, seq_zcum, seq_tot_c, raw_counts_2d, cname_counts);
}

nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<3>, nb::c_contig> compute_sf_corr_native(
    const NbArray1DConst<std::int64_t>& l_unique,
    const NbArray2DConst<double>& seq_sz,
    const NbArray2DConst<std::int64_t>& u_grid,
    std::int64_t u_count,
    bool is_uniform_sz
) {
    check_ptr_1d(l_unique, "l_unique");
    check_ptr_2d(seq_sz, "seq_sz");
    check_ptr_2d(u_grid, "u_grid");

    const std::int64_t n_lu = static_cast<std::int64_t>(l_unique.shape(0));
    const std::int64_t n_seq = static_cast<std::int64_t>(seq_sz.shape(0));
    const std::int64_t n_v = static_cast<std::int64_t>(seq_sz.shape(1));
    if (static_cast<std::int64_t>(u_grid.shape(0)) != n_seq ||
        static_cast<std::int64_t>(u_grid.shape(1)) != n_v) {
        throw std::invalid_argument("seq_sz and u_grid shape mismatch");
    }
    if (u_count < 0) {
        throw std::invalid_argument("u_count must be non-negative");
    }

    auto c_mat = make_numpy_3d<std::complex<double>>(
        static_cast<std::size_t>(n_lu),
        static_cast<std::size_t>(u_count),
        static_cast<std::size_t>(u_count)
    );
    {
        nb::gil_scoped_release release;
        run_sf_corr_impl(
            l_unique.data(), seq_sz.data(), u_grid.data(),
            n_lu, n_seq, n_v, u_count, is_uniform_sz, c_mat.data()
        );
    }
    return c_mat;
}

nb::tuple draw_ensemble_and_sf_corr_native(
    const NbArray1DConst<std::int64_t>& init_states,
    const NbArray2DConst<double>& u_steps,
    const NbArray1DConst<std::int64_t>& edge_deg,
    const NbArray2DConst<double>& edge_cdfs_2d,
    const NbArray2DConst<std::int64_t>& edge_j_2d,
    const NbArray2DConst<double>& edge_da_2d,
    const NbArray2DConst<double>& edge_db_2d,
    const NbArray2DConst<double>& edge_dz_2d,
    const NbArray2DConst<std::int64_t>& edge_cid_2d,
    const NbArray1DConst<double>& heights,
    std::int64_t k,
    std::int64_t n_cnames,
    double tol,
    std::int64_t mod_n,
    const NbArray1DConst<std::int64_t>& l_unique
) {
    check_ptr_1d(init_states, "init_states");
    check_ptr_2d(u_steps, "u_steps");
    check_ptr_1d(edge_deg, "edge_deg");
    check_ptr_2d(edge_cdfs_2d, "edge_cdfs_2d");
    check_ptr_2d(edge_j_2d, "edge_j_2d");
    check_ptr_2d(edge_da_2d, "edge_da_2d");
    check_ptr_2d(edge_db_2d, "edge_db_2d");
    check_ptr_2d(edge_dz_2d, "edge_dz_2d");
    check_ptr_2d(edge_cid_2d, "edge_cid_2d");
    check_ptr_1d(heights, "heights");
    check_ptr_1d(l_unique, "l_unique");

    if (k < 1 || mod_n < 2 || tol <= 0.0) {
        throw std::invalid_argument("invalid parameters to draw_ensemble_and_sf_corr_native");
    }
    const std::int64_t n_seq = static_cast<std::int64_t>(init_states.shape(0));
    if (static_cast<std::int64_t>(u_steps.shape(0)) != n_seq) {
        throw std::invalid_argument("u_steps row count mismatch");
    }
    const std::int64_t u_cols = static_cast<std::int64_t>(u_steps.shape(1));
    const std::int64_t n_v = (n_seq > 0) ? (u_cols + 1) : 0;
    const std::int64_t max_deg = static_cast<std::int64_t>(edge_cdfs_2d.shape(1));
    const std::int64_t cn_len = std::max<std::int64_t>(1, n_cnames);
    const std::int64_t n_lu = static_cast<std::int64_t>(l_unique.shape(0));

    auto seq_layers = make_numpy_2d<std::int64_t>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_vx = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_vy = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto seq_sz = make_numpy_2d<double>(static_cast<std::size_t>(n_seq), static_cast<std::size_t>(n_v));
    auto raw_counts_2d = make_numpy_2d<std::int64_t>(static_cast<std::size_t>(k), static_cast<std::size_t>(k));
    auto cname_counts = make_numpy_1d<std::int64_t>(static_cast<std::size_t>(cn_len));

    double gen_c = 1.0;
    std::vector<std::int64_t> u_layer_vec;
    std::vector<double> u_vx_vec;
    std::vector<double> u_vy_vec;
    std::vector<std::complex<double>> c_mat_vec;
    std::int64_t u_count = 0;

    {
        nb::gil_scoped_release release;
        std::vector<double> seq_tot_c(static_cast<std::size_t>(n_seq), 0.0);
        run_draw_ensemble_impl(
            init_states.data(), u_steps.data(), edge_deg.data(),
            edge_cdfs_2d.data(), edge_j_2d.data(), edge_da_2d.data(),
            edge_db_2d.data(), edge_dz_2d.data(), edge_cid_2d.data(),
            heights.data(), n_seq, n_v, u_cols, k, max_deg, cn_len,
            seq_layers.data(), seq_vx.data(), seq_vy.data(),
            seq_sz.data(), seq_tot_c.data(),
            raw_counts_2d.data(), cname_counts.data()
        );

        if (n_seq > 0 && n_v > 0) {
            double sum_c = 0.0;
            for (std::int64_t q = 0; q < n_seq; ++q) {
                sum_c += seq_tot_c[static_cast<std::size_t>(q)];
            }
            gen_c = sum_c / static_cast<double>(n_seq);
        } else {
            gen_c = 1.0;
        }
        const double inv_gen_c = 1.0 / std::max(gen_c, 1e-12);
        const std::size_t tot_nv = static_cast<std::size_t>(n_seq) * static_cast<std::size_t>(n_v);
        double* sz_ptr = seq_sz.data();
        for (std::size_t idx = 0; idx < tot_nv; ++idx) {
            sz_ptr[idx] *= inv_gen_c;
        }

        // Quantize and build sorted unique (layer, qx, qy) keys
        struct StateKey {
            std::int64_t layer;
            std::int64_t qx;
            std::int64_t qy;
            std::size_t orig_idx;
        };
        std::vector<StateKey> items(tot_nv);
        const std::int64_t* sl_ptr = seq_layers.data();
        const double* vx_ptr = seq_vx.data();
        const double* vy_ptr = seq_vy.data();

        const int qthreads = (tot_nv >= 4096) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(qthreads) schedule(static)
#endif
        for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(tot_nv); ++idx) {
            const std::int64_t qx = pos_mod(std::llrint(vx_ptr[idx] / tol), mod_n);
            const std::int64_t qy = pos_mod(std::llrint(vy_ptr[idx] / tol), mod_n);
            items[static_cast<std::size_t>(idx)] = StateKey{sl_ptr[idx], qx, qy, static_cast<std::size_t>(idx)};
        }

        std::sort(items.begin(), items.end(), [](const StateKey& a, const StateKey& b) {
            if (a.layer != b.layer) return a.layer < b.layer;
            if (a.qx != b.qx) return a.qx < b.qx;
            return a.qy < b.qy;
        });

        std::vector<std::int64_t> u_grid_vec(tot_nv, 0);
        if (tot_nv > 0) {
            std::int64_t cur_l = items[0].layer;
            std::int64_t cur_x = items[0].qx;
            std::int64_t cur_y = items[0].qy;
            u_layer_vec.push_back(cur_l);
            u_vx_vec.push_back(static_cast<double>(cur_x) * tol);
            u_vy_vec.push_back(static_cast<double>(cur_y) * tol);
            std::int64_t cur_id = 0;
            u_grid_vec[items[0].orig_idx] = 0;
            for (std::size_t i = 1; i < tot_nv; ++i) {
                if (items[i].layer != cur_l || items[i].qx != cur_x || items[i].qy != cur_y) {
                    cur_l = items[i].layer;
                    cur_x = items[i].qx;
                    cur_y = items[i].qy;
                    ++cur_id;
                    u_layer_vec.push_back(cur_l);
                    u_vx_vec.push_back(static_cast<double>(cur_x) * tol);
                    u_vy_vec.push_back(static_cast<double>(cur_y) * tol);
                }
                u_grid_vec[items[i].orig_idx] = cur_id;
            }
            u_count = cur_id + 1;
        }

        bool is_uniform_sz = (n_v > 0 && n_seq > 0);
        if (is_uniform_sz) {
            const double inv_nv = 1.0 / static_cast<double>(n_v);
            for (std::int64_t q = 0; q < n_seq && is_uniform_sz; ++q) {
                const std::int64_t q_off = q * n_v;
                for (std::int64_t m = 0; m < n_v; ++m) {
                    const double u = static_cast<double>(m) * inv_nv;
                    if (std::abs(sz_ptr[q_off + m] - u) > 1e-11 + 1e-5 * u) {
                        is_uniform_sz = false;
                        break;
                    }
                }
            }
        }

        c_mat_vec.assign(
            static_cast<std::size_t>(n_lu) * static_cast<std::size_t>(u_count) * static_cast<std::size_t>(u_count),
            std::complex<double>(0.0, 0.0)
        );
        run_sf_corr_impl(
            l_unique.data(), sz_ptr, u_grid_vec.data(),
            n_lu, n_seq, n_v, u_count, is_uniform_sz, c_mat_vec.data()
        );
    }

    auto u_layer_arr = vec_to_numpy_1d(std::move(u_layer_vec));
    auto u_vx_arr = vec_to_numpy_1d(std::move(u_vx_vec));
    auto u_vy_arr = vec_to_numpy_1d(std::move(u_vy_vec));
    auto c_mat = make_numpy_3d<std::complex<double>>(
        static_cast<std::size_t>(n_lu),
        static_cast<std::size_t>(u_count),
        static_cast<std::size_t>(u_count)
    );
    if (!c_mat_vec.empty()) {
        std::memcpy(c_mat.data(), c_mat_vec.data(), c_mat_vec.size() * sizeof(std::complex<double>));
    }

    return nb::make_tuple(
        gen_c,
        seq_layers,
        seq_vx,
        seq_vy,
        seq_sz,
        raw_counts_2d,
        cname_counts,
        u_layer_arr,
        u_vx_arr,
        u_vy_arr,
        c_mat
    );
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> compute_stacking_f2_native(
    const NbArray1DConst<double>& h_arr,
    const NbArray1DConst<double>& k_arr,
    const NbArray1DConst<double>& l_arr,
    const NbArray2DConst<std::complex<double>>& f_states_p,
    const std::optional<NbArray2DConst<std::complex<double>>>& f_states_m,
    const NbArray1DConst<double>& pi_arr,
    const NbArray1DConst<double>& heights,
    double gen_c,
    std::int64_t n_v,
    const NbArray1DConst<std::int32_t>& edge_offsets,
    const NbArray1DConst<std::int32_t>& edge_dst,
    const NbArray1DConst<double>& edge_p,
    const NbArray1DConst<double>& edge_da,
    const NbArray1DConst<double>& edge_db,
    const NbArray1DConst<double>& edge_dz
) {
    check_ptr_1d(h_arr, "h_arr");
    check_ptr_1d(k_arr, "k_arr");
    check_ptr_1d(l_arr, "l_arr");
    check_ptr_2d(f_states_p, "f_states_p");
    if (f_states_m.has_value()) {
        check_ptr_2d(*f_states_m, "f_states_m");
    }
    check_ptr_1d(pi_arr, "pi_arr");
    check_ptr_1d(heights, "heights");
    check_ptr_1d(edge_offsets, "edge_offsets");
    check_ptr_1d(edge_dst, "edge_dst");
    check_ptr_1d(edge_p, "edge_p");
    check_ptr_1d(edge_da, "edge_da");
    check_ptr_1d(edge_db, "edge_db");
    check_ptr_1d(edge_dz, "edge_dz");

    const std::int64_t n_hkl = static_cast<std::int64_t>(h_arr.shape(0));
    const std::int64_t k = static_cast<std::int64_t>(pi_arr.shape(0));
    if (k < 1 || n_v < 1) {
        throw std::invalid_argument("k and n_v must be >= 1");
    }
    if (static_cast<std::int64_t>(k_arr.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(l_arr.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(f_states_p.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(f_states_p.shape(1)) != k ||
        static_cast<std::int64_t>(heights.shape(0)) != k ||
        static_cast<std::int64_t>(edge_offsets.shape(0)) != k + 1) {
        throw std::invalid_argument("stacking_f2 shape mismatch");
    }
    if (f_states_m.has_value() &&
        (static_cast<std::int64_t>(f_states_m->shape(0)) != n_hkl ||
         static_cast<std::int64_t>(f_states_m->shape(1)) != k)) {
        throw std::invalid_argument("f_states_m shape mismatch");
    }
    const std::int64_t n_edges = static_cast<std::int64_t>(edge_dst.shape(0));
    if (edge_offsets.data()[k] != n_edges) {
        throw std::invalid_argument("edge_offsets[k] != len(edge_dst)");
    }

    auto out_f2 = make_numpy_1d<double>(static_cast<std::size_t>(n_hkl));
    if (n_hkl == 0) {
        return out_f2;
    }

    const bool has_fm = f_states_m.has_value();
    const std::complex<double>* fm_ptr = has_fm ? f_states_m->data() : nullptr;

    {
        nb::gil_scoped_release release;
        const double inv_gen_c = 1.0 / std::max(gen_c, 1e-12);
        std::vector<double> dz_base(static_cast<std::size_t>(k));
        for (std::int64_t i = 0; i < k; ++i) {
            dz_base[static_cast<std::size_t>(i)] = heights.data()[i] * inv_gen_c;
        }
        const int msb = static_cast<int>(std::bit_width(static_cast<std::uint64_t>(n_v))) - 1;
        const double rel_floor = std::max(1e-11, 1e-13 * static_cast<double>(std::max<std::int64_t>(n_v, 1)));

        const double* hp = h_arr.data();
        const double* kp = k_arr.data();
        const double* lp = l_arr.data();
        const std::complex<double>* fp_ptr = f_states_p.data();
        const double* pi_ptr = pi_arr.data();
        const std::int32_t* off_ptr = edge_offsets.data();
        const std::int32_t* dst_ptr = edge_dst.data();
        const double* ep_ptr = edge_p.data();
        const double* eda_ptr = edge_da.data();
        const double* edb_ptr = edge_db.data();
        const double* edz_ptr = edge_dz.data();
        double* out_ptr = out_f2.data();

        const int nthreads = (n_hkl >= 16) ? clamp_threads() : 1;

        if (k == 1) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
            for (std::int64_t n = 0; n < n_hkl; ++n) {
                const double hv = hp[n];
                const double kv = kp[n];
                const double lv = lp[n];
                std::complex<double> t_val(0.0, 0.0);
                for (std::int32_t e = off_ptr[0]; e < off_ptr[1]; ++e) {
                    const double ph = kTwoPi * (hv * eda_ptr[e] + kv * edb_ptr[e] + lv * (dz_base[0] + edz_ptr[e] * inv_gen_c));
                    t_val += ep_ptr[e] * std::complex<double>(std::cos(ph), std::sin(ph));
                }
                std::complex<double> p_cur(1.0, 0.0);
                std::complex<double> a_cur(0.0, 0.0);
                std::complex<double> b_cur(0.0, 0.0);
                std::int64_t cur_n = 0;
                for (int bit = msb; bit >= 0; --bit) {
                    if (cur_n > 0) {
                        b_cur = b_cur + static_cast<double>(cur_n) * a_cur + p_cur * b_cur;
                        a_cur = a_cur + p_cur * a_cur;
                        p_cur = p_cur * p_cur;
                        cur_n *= 2;
                    }
                    if ((static_cast<std::uint64_t>(n_v) >> bit) & 1ULL) {
                        b_cur = b_cur + a_cur + p_cur;
                        a_cur = a_cur + p_cur;
                        p_cur = p_cur * t_val;
                        cur_n += 1;
                    }
                }
                const std::complex<double> s_val = b_cur - static_cast<double>(n_v);
                const std::complex<double> fp_0 = fp_ptr[n];
                const double diag_p = static_cast<double>(n_v) * pi_ptr[0] * std::norm(fp_0);
                const double off_p = 2.0 * (pi_ptr[0] * std::conj(fp_0) * s_val * fp_0).real();
                const double raw_p = diag_p + off_p;
                double f2 = (raw_p > rel_floor * std::max(diag_p, 0.0)) ? raw_p : 0.0;
                if (has_fm) {
                    const std::complex<double> fm_0 = fm_ptr[n];
                    const double diag_m = static_cast<double>(n_v) * pi_ptr[0] * std::norm(fm_0);
                    const double off_m = 2.0 * (pi_ptr[0] * std::conj(fm_0) * std::conj(s_val) * fm_0).real();
                    const double raw_m = diag_m + off_m;
                    const double f2_m = (raw_m > rel_floor * std::max(diag_m, 0.0)) ? raw_m : 0.0;
                    f2 = 0.5 * (f2 + f2_m);
                }
                out_ptr[n] = f2;
            }
        } else {
        // General K >= 2 path
        const std::size_t kk = static_cast<std::size_t>(k * k);
        auto mat_mul = [k](const std::complex<double>* a, const std::complex<double>* b, std::complex<double>* c) {
            for (std::int64_t i = 0; i < k; ++i) {
                for (std::int64_t j = 0; j < k; ++j) {
                    std::complex<double> sum(0.0, 0.0);
                    for (std::int64_t p = 0; p < k; ++p) {
                        sum += a[i * k + p] * b[p * k + j];
                    }
                    c[i * k + j] = sum;
                }
            }
        };

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<std::complex<double>> t_mat(kk);
            std::vector<std::complex<double>> p_cur(kk);
            std::vector<std::complex<double>> a_cur(kk);
            std::vector<std::complex<double>> b_cur(kk);
            std::vector<std::complex<double>> tmp(kk);
            std::vector<std::complex<double>> tmp2(kk);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t n = 0; n < n_hkl; ++n) {
                const double hv = hp[n];
                const double kv = kp[n];
                const double lv = lp[n];
                std::fill(t_mat.begin(), t_mat.end(), std::complex<double>(0.0, 0.0));
                for (std::int64_t i = 0; i < k; ++i) {
                    const double dz_b = dz_base[static_cast<std::size_t>(i)];
                    for (std::int32_t e = off_ptr[i]; e < off_ptr[i + 1]; ++e) {
                        const std::int32_t j = dst_ptr[e];
                        const double ph = kTwoPi * (hv * eda_ptr[e] + kv * edb_ptr[e] + lv * (dz_b + edz_ptr[e] * inv_gen_c));
                        t_mat[static_cast<std::size_t>(i * k + j)] += ep_ptr[e] * std::complex<double>(std::cos(ph), std::sin(ph));
                    }
                }

                std::fill(p_cur.begin(), p_cur.end(), std::complex<double>(0.0, 0.0));
                for (std::int64_t i = 0; i < k; ++i) {
                    p_cur[static_cast<std::size_t>(i * k + i)] = std::complex<double>(1.0, 0.0);
                }
                std::fill(a_cur.begin(), a_cur.end(), std::complex<double>(0.0, 0.0));
                std::fill(b_cur.begin(), b_cur.end(), std::complex<double>(0.0, 0.0));
                std::int64_t cur_n = 0;

                for (int bit = msb; bit >= 0; --bit) {
                    if (cur_n > 0) {
                        mat_mul(p_cur.data(), b_cur.data(), tmp.data());
                        const double cn_d = static_cast<double>(cur_n);
                        for (std::size_t idx = 0; idx < kk; ++idx) {
                            b_cur[idx] += cn_d * a_cur[idx] + tmp[idx];
                        }
                        mat_mul(p_cur.data(), a_cur.data(), tmp.data());
                        for (std::size_t idx = 0; idx < kk; ++idx) {
                            a_cur[idx] += tmp[idx];
                        }
                        mat_mul(p_cur.data(), p_cur.data(), tmp2.data());
                        p_cur.swap(tmp2);
                        cur_n *= 2;
                    }
                    if ((static_cast<std::uint64_t>(n_v) >> bit) & 1ULL) {
                        for (std::size_t idx = 0; idx < kk; ++idx) {
                            b_cur[idx] += a_cur[idx] + p_cur[idx];
                            a_cur[idx] += p_cur[idx];
                        }
                        mat_mul(p_cur.data(), t_mat.data(), tmp.data());
                        p_cur.swap(tmp);
                        cur_n += 1;
                    }
                }

                // S = B_cur - n_v * I
                for (std::int64_t i = 0; i < k; ++i) {
                    b_cur[static_cast<std::size_t>(i * k + i)] -= static_cast<double>(n_v);
                }

                const std::complex<double>* fp_row = fp_ptr + n * k;
                double diag_p = 0.0;
                double off_p = 0.0;
                for (std::int64_t i = 0; i < k; ++i) {
                    const double pii = pi_ptr[i];
                    diag_p += pii * std::norm(fp_row[i]);
                    const std::complex<double> wi = pii * std::conj(fp_row[i]);
                    std::complex<double> row_sum(0.0, 0.0);
                    for (std::int64_t j = 0; j < k; ++j) {
                        row_sum += b_cur[static_cast<std::size_t>(i * k + j)] * fp_row[j];
                    }
                    off_p += (wi * row_sum).real();
                }
                diag_p *= static_cast<double>(n_v);
                const double raw_p = diag_p + 2.0 * off_p;
                double f2 = (raw_p > rel_floor * std::max(diag_p, 0.0)) ? raw_p : 0.0;

                if (has_fm) {
                    // S(conj(T)) == conj(S(T))
                    const std::complex<double>* fm_row = fm_ptr + n * k;
                    double diag_m = 0.0;
                    double off_m = 0.0;
                    for (std::int64_t i = 0; i < k; ++i) {
                        const double pii = pi_ptr[i];
                        diag_m += pii * std::norm(fm_row[i]);
                        const std::complex<double> wi = pii * std::conj(fm_row[i]);
                        std::complex<double> row_sum(0.0, 0.0);
                        for (std::int64_t j = 0; j < k; ++j) {
                            row_sum += std::conj(b_cur[static_cast<std::size_t>(i * k + j)]) * fm_row[j];
                        }
                        off_m += (wi * row_sum).real();
                    }
                    diag_m *= static_cast<double>(n_v);
                    const double raw_m = diag_m + 2.0 * off_m;
                    const double f2_m = (raw_m > rel_floor * std::max(diag_m, 0.0)) ? raw_m : 0.0;
                    f2 = 0.5 * (f2 + f2_m);
                }
                out_ptr[n] = f2;
            }
        }
        }
    }
    return out_f2;
}

nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<3>, nb::c_contig> compute_stacking_smat_native(
    const NbArray1DConst<double>& h_arr,
    const NbArray1DConst<double>& k_arr,
    const NbArray1DConst<double>& l_arr,
    const NbArray1DConst<double>& heights,
    double gen_c,
    std::int64_t n_v,
    const NbArray1DConst<std::int32_t>& edge_offsets,
    const NbArray1DConst<std::int32_t>& edge_dst,
    const NbArray1DConst<double>& edge_p,
    const NbArray1DConst<double>& edge_da,
    const NbArray1DConst<double>& edge_db,
    const NbArray1DConst<double>& edge_dz
) {
    check_ptr_1d(h_arr, "h_arr");
    check_ptr_1d(k_arr, "k_arr");
    check_ptr_1d(l_arr, "l_arr");
    check_ptr_1d(heights, "heights");
    check_ptr_1d(edge_offsets, "edge_offsets");
    check_ptr_1d(edge_dst, "edge_dst");
    check_ptr_1d(edge_p, "edge_p");
    check_ptr_1d(edge_da, "edge_da");
    check_ptr_1d(edge_db, "edge_db");
    check_ptr_1d(edge_dz, "edge_dz");

    const std::int64_t n_hkl = static_cast<std::int64_t>(h_arr.shape(0));
    const std::int64_t k = static_cast<std::int64_t>(heights.shape(0));
    if (k <= 0) {
        throw std::invalid_argument("k must be > 0");
    }
    if (static_cast<std::int64_t>(edge_offsets.shape(0)) != k + 1) {
        throw std::invalid_argument("edge_offsets shape mismatch");
    }
    const std::int64_t n_edges = static_cast<std::int64_t>(edge_dst.shape(0));
    if (edge_offsets.data()[k] != n_edges) {
        throw std::invalid_argument("edge_offsets[k] != len(edge_dst)");
    }

    auto out_smat = make_numpy_3d<std::complex<double>>(
        static_cast<std::size_t>(n_hkl),
        static_cast<std::size_t>(k),
        static_cast<std::size_t>(k)
    );
    if (n_hkl == 0 || n_v <= 0) {
        return out_smat;
    }

    {
        nb::gil_scoped_release release;
        const double inv_gen_c = 1.0 / std::max(gen_c, 1e-12);
        std::vector<double> dz_base(static_cast<std::size_t>(k));
        for (std::int64_t i = 0; i < k; ++i) {
            dz_base[static_cast<std::size_t>(i)] = heights.data()[i] * inv_gen_c;
        }
        const int msb = static_cast<int>(std::bit_width(static_cast<std::uint64_t>(n_v))) - 1;
        const double* hp = h_arr.data();
        const double* kp = k_arr.data();
        const double* lp = l_arr.data();
        const std::int32_t* off_ptr = edge_offsets.data();
        const std::int32_t* dst_ptr = edge_dst.data();
        const double* ep_ptr = edge_p.data();
        const double* eda_ptr = edge_da.data();
        const double* edb_ptr = edge_db.data();
        const double* edz_ptr = edge_dz.data();
        std::complex<double>* s_out = out_smat.data();
        const int nthreads = (n_hkl >= 16) ? clamp_threads() : 1;

        if (k == 1) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
            for (std::int64_t n = 0; n < n_hkl; ++n) {
                const double hv = hp[n], kv = kp[n], lv = lp[n];
                std::complex<double> t_val(0.0, 0.0);
                for (std::int32_t e = off_ptr[0]; e < off_ptr[1]; ++e) {
                    const double ph = kTwoPi * (hv * eda_ptr[e] + kv * edb_ptr[e] + lv * (dz_base[0] + edz_ptr[e] * inv_gen_c));
                    t_val += ep_ptr[e] * std::complex<double>(std::cos(ph), std::sin(ph));
                }
                std::complex<double> p_cur(1.0, 0.0), a_cur(0.0, 0.0), b_cur(0.0, 0.0);
                std::int64_t cur_n = 0;
                for (int bit = msb; bit >= 0; --bit) {
                    if (cur_n > 0) {
                        b_cur = b_cur + static_cast<double>(cur_n) * a_cur + p_cur * b_cur;
                        a_cur = a_cur + p_cur * a_cur;
                        p_cur = p_cur * p_cur;
                        cur_n *= 2;
                    }
                    if ((static_cast<std::uint64_t>(n_v) >> bit) & 1ULL) {
                        b_cur = b_cur + a_cur + p_cur;
                        a_cur = a_cur + p_cur;
                        p_cur = p_cur * t_val;
                        cur_n += 1;
                    }
                }
                s_out[n] = b_cur - static_cast<double>(n_v);
            }
        } else {
            const std::size_t kk = static_cast<std::size_t>(k * k);
            auto mat_mul = [k](const std::complex<double>* a, const std::complex<double>* b, std::complex<double>* c) {
                for (std::int64_t i = 0; i < k; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        std::complex<double> sum(0.0, 0.0);
                        for (std::int64_t p = 0; p < k; ++p) {
                            sum += a[i * k + p] * b[p * k + j];
                        }
                        c[i * k + j] = sum;
                    }
                }
            };
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
                std::vector<std::complex<double>> t_mat(kk), p_cur(kk), a_cur(kk), b_cur(kk), tmp(kk), tmp2(kk);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t n = 0; n < n_hkl; ++n) {
                    const double hv = hp[n], kv = kp[n], lv = lp[n];
                    std::fill(t_mat.begin(), t_mat.end(), std::complex<double>(0.0, 0.0));
                    for (std::int64_t i = 0; i < k; ++i) {
                        const double dz_b = dz_base[static_cast<std::size_t>(i)];
                        for (std::int32_t e = off_ptr[i]; e < off_ptr[i + 1]; ++e) {
                            const std::int32_t j = dst_ptr[e];
                            const double ph = kTwoPi * (hv * eda_ptr[e] + kv * edb_ptr[e] + lv * (dz_b + edz_ptr[e] * inv_gen_c));
                            t_mat[static_cast<std::size_t>(i * k + j)] += ep_ptr[e] * std::complex<double>(std::cos(ph), std::sin(ph));
                        }
                    }
                    std::fill(p_cur.begin(), p_cur.end(), std::complex<double>(0.0, 0.0));
                    for (std::int64_t i = 0; i < k; ++i) p_cur[static_cast<std::size_t>(i * k + i)] = std::complex<double>(1.0, 0.0);
                    std::fill(a_cur.begin(), a_cur.end(), std::complex<double>(0.0, 0.0));
                    std::fill(b_cur.begin(), b_cur.end(), std::complex<double>(0.0, 0.0));
                    std::int64_t cur_n = 0;
                    for (int bit = msb; bit >= 0; --bit) {
                        if (cur_n > 0) {
                            mat_mul(p_cur.data(), b_cur.data(), tmp.data());
                            const double cn_d = static_cast<double>(cur_n);
                            for (std::size_t idx = 0; idx < kk; ++idx) b_cur[idx] += cn_d * a_cur[idx] + tmp[idx];
                            mat_mul(p_cur.data(), a_cur.data(), tmp.data());
                            for (std::size_t idx = 0; idx < kk; ++idx) a_cur[idx] += tmp[idx];
                            mat_mul(p_cur.data(), p_cur.data(), tmp2.data());
                            p_cur.swap(tmp2);
                            cur_n *= 2;
                        }
                        if ((static_cast<std::uint64_t>(n_v) >> bit) & 1ULL) {
                            for (std::size_t idx = 0; idx < kk; ++idx) {
                                b_cur[idx] += a_cur[idx] + p_cur[idx];
                                a_cur[idx] += p_cur[idx];
                            }
                            mat_mul(p_cur.data(), t_mat.data(), tmp.data());
                            p_cur.swap(tmp);
                            cur_n += 1;
                        }
                    }
                    for (std::int64_t i = 0; i < k; ++i) {
                        b_cur[static_cast<std::size_t>(i * k + i)] -= static_cast<double>(n_v);
                    }
                    std::memcpy(s_out + static_cast<std::size_t>(n) * kk, b_cur.data(), kk * sizeof(std::complex<double>));
                }
            }
        }
    }
    return out_smat;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> contract_stacking_f2_native(
    const NbArray3DConst<std::complex<double>>& s_mat,
    const NbArray2DConst<std::complex<double>>& f_states_p,
    const std::optional<NbArray2DConst<std::complex<double>>>& f_states_m,
    const NbArray1DConst<double>& pi_arr,
    std::int64_t n_v
) {
    check_ptr_3d(s_mat, "s_mat");
    check_ptr_2d(f_states_p, "f_states_p");
    check_ptr_1d(pi_arr, "pi_arr");

    const std::int64_t n_hkl = static_cast<std::int64_t>(s_mat.shape(0));
    const std::int64_t k = static_cast<std::int64_t>(s_mat.shape(1));
    if (static_cast<std::int64_t>(s_mat.shape(2)) != k ||
        static_cast<std::int64_t>(f_states_p.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(f_states_p.shape(1)) != k ||
        static_cast<std::int64_t>(pi_arr.shape(0)) != k) {
        throw std::invalid_argument("contract_stacking_f2_native shape mismatch");
    }
    if (f_states_m.has_value() &&
        (static_cast<std::int64_t>(f_states_m->shape(0)) != n_hkl ||
         static_cast<std::int64_t>(f_states_m->shape(1)) != k)) {
        throw std::invalid_argument("f_states_m shape mismatch");
    }

    auto out_f2 = make_numpy_1d<double>(static_cast<std::size_t>(n_hkl));
    if (n_hkl == 0) {
        return out_f2;
    }

    const bool has_fm = f_states_m.has_value();
    const std::complex<double>* fm_ptr = has_fm ? f_states_m->data() : nullptr;
    const std::complex<double>* sm_ptr = s_mat.data();
    const std::complex<double>* fp_ptr = f_states_p.data();
    const double* pi_ptr = pi_arr.data();
    double* out_ptr = out_f2.data();

    {
        nb::gil_scoped_release release;
        const double rel_floor = std::max(1e-11, 1e-13 * static_cast<double>(std::max<std::int64_t>(n_v, 1)));
        const std::size_t kk = static_cast<std::size_t>(k * k);
        const int nthreads = (n_hkl >= 64) ? clamp_threads() : 1;

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
        for (std::int64_t n = 0; n < n_hkl; ++n) {
            const std::complex<double>* s_blk = sm_ptr + static_cast<std::size_t>(n) * kk;
            const std::complex<double>* fp_row = fp_ptr + n * k;
            double diag_p = 0.0;
            double off_p = 0.0;
            for (std::int64_t i = 0; i < k; ++i) {
                const double pii = pi_ptr[i];
                diag_p += pii * std::norm(fp_row[i]);
                const std::complex<double> wi = pii * std::conj(fp_row[i]);
                std::complex<double> row_sum(0.0, 0.0);
                for (std::int64_t j = 0; j < k; ++j) {
                    row_sum += s_blk[static_cast<std::size_t>(i * k + j)] * fp_row[j];
                }
                off_p += (wi * row_sum).real();
            }
            diag_p *= static_cast<double>(n_v);
            const double raw_p = diag_p + 2.0 * off_p;
            double f2 = (raw_p > rel_floor * std::max(diag_p, 0.0)) ? raw_p : 0.0;
            if (has_fm) {
                const std::complex<double>* fm_row = fm_ptr + n * k;
                double diag_m = 0.0;
                double off_m = 0.0;
                for (std::int64_t i = 0; i < k; ++i) {
                    const double pii = pi_ptr[i];
                    diag_m += pii * std::norm(fm_row[i]);
                    const std::complex<double> wi = pii * std::conj(fm_row[i]);
                    std::complex<double> row_sum(0.0, 0.0);
                    for (std::int64_t j = 0; j < k; ++j) {
                        row_sum += std::conj(s_blk[static_cast<std::size_t>(i * k + j)]) * fm_row[j];
                    }
                    off_m += (wi * row_sum).real();
                }
                diag_m *= static_cast<double>(n_v);
                const double raw_m = diag_m + 2.0 * off_m;
                const double f2_m = (raw_m > rel_floor * std::max(diag_m, 0.0)) ? raw_m : 0.0;
                f2 = 0.5 * (f2 + f2_m);
            }
            out_ptr[n] = f2;
        }
    }
    return out_f2;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> contract_sf_mc_f2_native(
    const NbArray1DConst<double>& h_arr,
    const NbArray1DConst<double>& k_arr,
    const NbArray1DConst<std::int64_t>& l_inv,
    const NbArray2DConst<std::complex<double>>& f_tr_p,
    const std::optional<NbArray2DConst<std::complex<double>>>& f_tr_m,
    const NbArray1DConst<std::int64_t>& u_layer_idx,
    const NbArray1DConst<double>& u_vx,
    const NbArray1DConst<double>& u_vy,
    const NbArray3DConst<std::complex<double>>& c_mat,
    std::int64_t n_v
) {
    check_ptr_1d(h_arr, "h_arr");
    check_ptr_1d(k_arr, "k_arr");
    check_ptr_1d(l_inv, "l_inv");
    check_ptr_2d(f_tr_p, "f_tr_p");
    if (f_tr_m.has_value()) {
        check_ptr_2d(*f_tr_m, "f_tr_m");
    }
    check_ptr_1d(u_layer_idx, "u_layer_idx");
    check_ptr_1d(u_vx, "u_vx");
    check_ptr_1d(u_vy, "u_vy");
    check_ptr_3d(c_mat, "c_mat");

    const std::int64_t n_hkl = static_cast<std::int64_t>(h_arr.shape(0));
    const std::int64_t k = static_cast<std::int64_t>(f_tr_p.shape(1));
    const std::int64_t u_cnt = static_cast<std::int64_t>(u_layer_idx.shape(0));
    const std::int64_t n_lu = static_cast<std::int64_t>(c_mat.shape(0));
    if (static_cast<std::int64_t>(k_arr.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(l_inv.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(f_tr_p.shape(0)) != n_hkl ||
        static_cast<std::int64_t>(u_vx.shape(0)) != u_cnt ||
        static_cast<std::int64_t>(u_vy.shape(0)) != u_cnt ||
        static_cast<std::int64_t>(c_mat.shape(1)) != u_cnt ||
        static_cast<std::int64_t>(c_mat.shape(2)) != u_cnt) {
        throw std::invalid_argument("contract_sf_mc_f2_native shape mismatch");
    }
    if (f_tr_m.has_value() &&
        (static_cast<std::int64_t>(f_tr_m->shape(0)) != n_hkl ||
         static_cast<std::int64_t>(f_tr_m->shape(1)) != k)) {
        throw std::invalid_argument("f_tr_m shape mismatch");
    }

    auto out_f2 = make_numpy_1d<double>(static_cast<std::size_t>(n_hkl));
    if (n_hkl == 0 || u_cnt == 0) {
        return out_f2;
    }

    const bool has_fm = f_tr_m.has_value();
    const std::complex<double>* fm_ptr = has_fm ? f_tr_m->data() : nullptr;

    {
        nb::gil_scoped_release release;
        const double rel_floor_mc = std::max(1e-11, 1e-13 * static_cast<double>(std::max<std::int64_t>(n_v, 1)));
        const double nv_over_u = static_cast<double>(n_v) / static_cast<double>(u_cnt);
        const std::size_t uu = static_cast<std::size_t>(u_cnt) * static_cast<std::size_t>(u_cnt);
        const double* hp = h_arr.data();
        const double* kp = k_arr.data();
        const std::int64_t* linv_ptr = l_inv.data();
        const std::complex<double>* fp_ptr = f_tr_p.data();
        const std::int64_t* ul_ptr = u_layer_idx.data();
        const double* vx_ptr = u_vx.data();
        const double* vy_ptr = u_vy.data();
        const std::complex<double>* c_ptr = c_mat.data();
        double* out_ptr = out_f2.data();

        // Group HKLs by l_i and process in tiles of kHklTile=8 so c_blk[l_i] streams once per 8 HKLs
        std::vector<std::size_t> l_offs(static_cast<std::size_t>(n_lu) + 1, 0);
        for (std::int64_t n = 0; n < n_hkl; ++n) {
            const std::int64_t l_i = linv_ptr[n];
            if (l_i >= 0 && l_i < n_lu) {
                ++l_offs[static_cast<std::size_t>(l_i) + 1];
            } else {
                out_ptr[n] = 0.0;
            }
        }
        for (std::int64_t li = 0; li < n_lu; ++li) {
            l_offs[static_cast<std::size_t>(li) + 1] += l_offs[static_cast<std::size_t>(li)];
        }
        const std::size_t n_valid_hkl = l_offs[static_cast<std::size_t>(n_lu)];
        std::vector<std::int64_t> l_hkls(n_valid_hkl);
        {
            std::vector<std::size_t> l_cur(l_offs.begin(), l_offs.begin() + static_cast<std::ptrdiff_t>(n_lu));
            for (std::int64_t n = 0; n < n_hkl; ++n) {
                const std::int64_t l_i = linv_ptr[n];
                if (l_i >= 0 && l_i < n_lu) {
                    l_hkls[l_cur[static_cast<std::size_t>(l_i)]++] = n;
                }
            }
        }

        constexpr std::size_t kHklTile = 8;
        struct McTask {
            std::int64_t l_i;
            std::size_t beg;
            std::size_t end;
        };
        std::vector<McTask> tasks;
        tasks.reserve(static_cast<std::size_t>(n_lu) + n_valid_hkl / kHklTile);
        for (std::int64_t li = 0; li < n_lu; ++li) {
            const std::size_t sb = l_offs[static_cast<std::size_t>(li)];
            const std::size_t se = l_offs[static_cast<std::size_t>(li) + 1];
            for (std::size_t p = sb; p < se; p += kHklTile) {
                tasks.push_back(McTask{li, p, std::min(se, p + kHklTile)});
            }
        }

        bool use_int_hk_tab = false;
        std::int64_t max_abs_h = 0, max_abs_k = 0;
        if (n_hkl > 0 && u_cnt > 0) {
            bool ok_hk = true;
            for (std::int64_t n = 0; n < n_hkl; ++n) {
                const double hv = hp[n], kv = kp[n];
                const double hr = std::rint(hv), kr = std::rint(kv);
                if (std::abs(hv - hr) > 1e-12 || std::abs(kv - kr) > 1e-12) {
                    ok_hk = false;
                    break;
                }
                const std::int64_t ah = static_cast<std::int64_t>(std::abs(hr));
                const std::int64_t ak = static_cast<std::int64_t>(std::abs(kr));
                if (ah > 64 || ak > 64) {
                    ok_hk = false;
                    break;
                }
                if (ah > max_abs_h) max_abs_h = ah;
                if (ak > max_abs_k) max_abs_k = ak;
            }
            if (ok_hk && n_valid_hkl * static_cast<std::size_t>(u_cnt) >
                static_cast<std::size_t>(max_abs_h + max_abs_k + 2) * static_cast<std::size_t>(u_cnt)) {
                use_int_hk_tab = true;
            }
        }
        const std::size_t u_str = static_cast<std::size_t>(u_cnt);
        std::vector<double> ch_tab, sh_tab, ck_tab, sk_tab;
        if (use_int_hk_tab) {
            ch_tab.resize(static_cast<std::size_t>(max_abs_h + 1) * u_str);
            sh_tab.resize(static_cast<std::size_t>(max_abs_h + 1) * u_str);
            ck_tab.resize(static_cast<std::size_t>(max_abs_k + 1) * u_str);
            sk_tab.resize(static_cast<std::size_t>(max_abs_k + 1) * u_str);
            for (std::size_t u = 0; u < u_str; ++u) {
                ch_tab[u] = 1.0;
                sh_tab[u] = 0.0;
                ck_tab[u] = 1.0;
                sk_tab[u] = 0.0;
            }
            for (std::int64_t ah = 1; ah <= max_abs_h; ++ah) {
                double* cr = ch_tab.data() + static_cast<std::size_t>(ah) * u_str;
                double* sr = sh_tab.data() + static_cast<std::size_t>(ah) * u_str;
                const double w = kTwoPi * static_cast<double>(ah);
                for (std::size_t u = 0; u < u_str; ++u) {
                    const double ang = w * vx_ptr[u];
                    cr[u] = std::cos(ang);
                    sr[u] = std::sin(ang);
                }
            }
            for (std::int64_t ak = 1; ak <= max_abs_k; ++ak) {
                double* cr = ck_tab.data() + static_cast<std::size_t>(ak) * u_str;
                double* sr = sk_tab.data() + static_cast<std::size_t>(ak) * u_str;
                const double w = kTwoPi * static_cast<double>(ak);
                for (std::size_t u = 0; u < u_str; ++u) {
                    const double ang = w * vy_ptr[u];
                    cr[u] = std::cos(ang);
                    sr[u] = std::sin(ang);
                }
            }
        }

        const int nthreads = (n_hkl * u_cnt >= 256) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && tasks.size() >= 2)
#endif
        {
            std::vector<double> gp_re(static_cast<std::size_t>(u_cnt) * kHklTile);
            std::vector<double> gp_im(static_cast<std::size_t>(u_cnt) * kHklTile);
            std::vector<double> gm_re(has_fm ? (static_cast<std::size_t>(u_cnt) * kHklTile) : 0);
            std::vector<double> gm_im(has_fm ? (static_cast<std::size_t>(u_cnt) * kHklTile) : 0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t ti = 0; ti < static_cast<std::ptrdiff_t>(tasks.size()); ++ti) {
                const McTask& tk = tasks[static_cast<std::size_t>(ti)];
                const std::size_t m = tk.end - tk.beg;
                const std::complex<double>* c_blk = c_ptr + static_cast<std::size_t>(tk.l_i) * uu;
                double norm_sum_p[kHklTile] = {0.0};
                double norm_sum_m[kHklTile] = {0.0};
                double raw_p[kHklTile] = {0.0};
                double raw_m[kHklTile] = {0.0};

                for (std::size_t q = 0; q < m; ++q) {
                    const std::int64_t n = l_hkls[tk.beg + q];
                    const double hv = hp[n];
                    const double kv = kp[n];
                    const std::complex<double>* fp_row = fp_ptr + n * k;
                    const std::complex<double>* fm_row = has_fm ? (fm_ptr + n * k) : nullptr;
                    double nsp = 0.0;
                    double nsm = 0.0;
                    if (use_int_hk_tab) {
                        const std::int64_t hi = static_cast<std::int64_t>(std::rint(hv));
                        const std::int64_t ki = static_cast<std::int64_t>(std::rint(kv));
                        const std::size_t ah = static_cast<std::size_t>(hi < 0 ? -hi : hi);
                        const std::size_t ak = static_cast<std::size_t>(ki < 0 ? -ki : ki);
                        const double sgnh = (hi < 0) ? -1.0 : 1.0;
                        const double sgnk = (ki < 0) ? -1.0 : 1.0;
                        const double* chr = ch_tab.data() + ah * u_str;
                        const double* shr = sh_tab.data() + ah * u_str;
                        const double* ckr = ck_tab.data() + ak * u_str;
                        const double* skr = sk_tab.data() + ak * u_str;
                        for (std::int64_t u = 0; u < u_cnt; ++u) {
                            const double ch = chr[u];
                            const double sh = sgnh * shr[u];
                            const double ck = ckr[u];
                            const double sk = sgnk * skr[u];
                            const double ca = ch * ck - sh * sk;
                            const double sa = sh * ck + ch * sk;
                            const std::int64_t ly = ul_ptr[u];
                            const std::complex<double> fpv = fp_row[ly];
                            const double gpr = fpv.real() * ca - fpv.imag() * sa;
                            const double gpi = fpv.real() * sa + fpv.imag() * ca;
                            const std::size_t idx = static_cast<std::size_t>(u) * kHklTile + q;
                            gp_re[idx] = gpr;
                            gp_im[idx] = gpi;
                            nsp += gpr * gpr + gpi * gpi;
                            if (has_fm) {
                                const std::complex<double> fmv = fm_row[ly];
                                const double gmr = fmv.real() * ca + fmv.imag() * sa;
                                const double gmi = fmv.imag() * ca - fmv.real() * sa;
                                gm_re[idx] = gmr;
                                gm_im[idx] = gmi;
                                nsm += gmr * gmr + gmi * gmi;
                            }
                        }
                    } else {
                        for (std::int64_t u = 0; u < u_cnt; ++u) {
                            const double ang = kTwoPi * (hv * vx_ptr[u] + kv * vy_ptr[u]);
                            const double ca = std::cos(ang), sa = std::sin(ang);
                            const std::int64_t ly = ul_ptr[u];
                            const std::complex<double> fpv = fp_row[ly];
                            const double gpr = fpv.real() * ca - fpv.imag() * sa;
                            const double gpi = fpv.real() * sa + fpv.imag() * ca;
                            const std::size_t idx = static_cast<std::size_t>(u) * kHklTile + q;
                            gp_re[idx] = gpr;
                            gp_im[idx] = gpi;
                            nsp += gpr * gpr + gpi * gpi;
                            if (has_fm) {
                                const std::complex<double> fmv = fm_row[ly];
                                const double gmr = fmv.real() * ca + fmv.imag() * sa;
                                const double gmi = fmv.imag() * ca - fmv.real() * sa;
                                gm_re[idx] = gmr;
                                gm_im[idx] = gmi;
                                nsm += gmr * gmr + gmi * gmi;
                            }
                        }
                    }
                    norm_sum_p[q] = nsp;
                    norm_sum_m[q] = nsm;
                }
                if (m < kHklTile) {
                    for (std::int64_t u = 0; u < u_cnt; ++u) {
                        const std::size_t base = static_cast<std::size_t>(u) * kHklTile;
                        for (std::size_t q = m; q < kHklTile; ++q) {
                            gp_re[base + q] = 0.0;
                            gp_im[base + q] = 0.0;
                            if (has_fm) {
                                gm_re[base + q] = 0.0;
                                gm_im[base + q] = 0.0;
                            }
                        }
                    }
                }

                for (std::int64_t u = 0; u < u_cnt; ++u) {
                    const std::complex<double>* c_row = c_blk + static_cast<std::size_t>(u * u_cnt);
                    const std::size_t ubase = static_cast<std::size_t>(u) * kHklTile;
                    double ap_r[kHklTile] = {0.0};
                    double ap_i[kHklTile] = {0.0};
                    if (!has_fm) {
                        for (std::int64_t v = 0; v < u_cnt; ++v) {
                            const double cr = c_row[v].real();
                            const double ci = c_row[v].imag();
                            const double* __restrict__ vr = gp_re.data() + static_cast<std::size_t>(v) * kHklTile;
                            const double* __restrict__ vi = gp_im.data() + static_cast<std::size_t>(v) * kHklTile;
                            for (std::size_t q = 0; q < kHklTile; ++q) {
                                const double gr = vr[q], gi = vi[q];
                                ap_r[q] += cr * gr + ci * gi;
                                ap_i[q] += ci * gr - cr * gi;
                            }
                        }
                    } else {
                        double am_r[kHklTile] = {0.0};
                        double am_i[kHklTile] = {0.0};
                        for (std::int64_t v = 0; v < u_cnt; ++v) {
                            const double cr = c_row[v].real();
                            const double ci = c_row[v].imag();
                            const std::size_t vbase = static_cast<std::size_t>(v) * kHklTile;
                            const double* __restrict__ pr = gp_re.data() + vbase;
                            const double* __restrict__ pi = gp_im.data() + vbase;
                            const double* __restrict__ mr = gm_re.data() + vbase;
                            const double* __restrict__ mi = gm_im.data() + vbase;
                            for (std::size_t q = 0; q < kHklTile; ++q) {
                                const double p_r = pr[q], p_i = pi[q];
                                const double m_r = mr[q], m_i = mi[q];
                                ap_r[q] += cr * p_r + ci * p_i;
                                ap_i[q] += ci * p_r - cr * p_i;
                                am_r[q] += cr * m_r - ci * m_i;
                                am_i[q] += -ci * m_r - cr * m_i;
                            }
                        }
                        const double* __restrict__ umr = gm_re.data() + ubase;
                        const double* __restrict__ umi = gm_im.data() + ubase;
                        for (std::size_t q = 0; q < kHklTile; ++q) {
                            raw_m[q] += umr[q] * am_r[q] - umi[q] * am_i[q];
                        }
                    }
                    const double* __restrict__ upr = gp_re.data() + ubase;
                    const double* __restrict__ upi = gp_im.data() + ubase;
                    for (std::size_t q = 0; q < kHklTile; ++q) {
                        raw_p[q] += upr[q] * ap_r[q] - upi[q] * ap_i[q];
                    }
                }

                for (std::size_t q = 0; q < m; ++q) {
                    const std::int64_t n = l_hkls[tk.beg + q];
                    const double diag_est_p = nv_over_u * norm_sum_p[q];
                    double f2 = (raw_p[q] > rel_floor_mc * diag_est_p) ? raw_p[q] : 0.0;
                    if (has_fm) {
                        const double diag_est_m = nv_over_u * norm_sum_m[q];
                        const double f2_m = (raw_m[q] > rel_floor_mc * diag_est_m) ? raw_m[q] : 0.0;
                        f2 = 0.5 * (f2 + f2_m);
                    }
                    out_ptr[n] = f2;
                }
            }
        }
    }
    return out_f2;
}

// ===========================================================================
// 2. PDF Kernels
// ===========================================================================

nb::tuple build_pairs_native(
    const NbArray2DConst<double>& cart_flat,
    const NbArray1DConst<double>& bb_flat,
    const NbArray1DConst<std::int64_t>& si_flat,
    const NbArray1DConst<std::int64_t>& sj_flat,
    const NbArray1DConst<bool>& same_atom_flat,
    const NbArray1DConst<bool>& same_op_flat,
    const NbArray2DConst<double>& all_sh,
    const NbArray1DConst<bool>& is_zero_sh,
    double r2_max
) {
    check_ptr_2d(cart_flat, "cart_flat");
    check_ptr_1d(bb_flat, "bb_flat");
    check_ptr_1d(si_flat, "si_flat");
    check_ptr_1d(sj_flat, "sj_flat");
    check_ptr_1d(same_atom_flat, "same_atom_flat");
    check_ptr_1d(same_op_flat, "same_op_flat");
    check_ptr_2d(all_sh, "all_sh");
    check_ptr_1d(is_zero_sh, "is_zero_sh");

    const std::int64_t n_p = static_cast<std::int64_t>(cart_flat.shape(0));
    const std::int64_t m_sh = static_cast<std::int64_t>(all_sh.shape(0));
    if (cart_flat.shape(1) != 3 || all_sh.shape(1) != 3 ||
        static_cast<std::int64_t>(bb_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(si_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(sj_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(same_atom_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(same_op_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(is_zero_sh.shape(0)) != m_sh) {
        throw std::invalid_argument("build_pairs_native shape mismatch");
    }

    auto r_arr = make_numpy_1d<double>(0);
    auto bb_arr = make_numpy_1d<double>(0);
    auto si_arr = make_numpy_1d<std::int64_t>(0);
    auto sj_arr = make_numpy_1d<std::int64_t>(0);
    auto eq0_arr = make_numpy_1d<bool>(0);
    std::int64_t total_pairs = 0;

    if (m_sh > 0 && n_p > 0) {
        const double* cf = cart_flat.data();
        const double* bb = bb_flat.data();
        const std::int64_t* si = si_flat.data();
        const std::int64_t* sj = sj_flat.data();
        const bool* sa = same_atom_flat.data();
        const bool* so = same_op_flat.data();
        const double* sh = all_sh.data();
        const bool* zsh = is_zero_sh.data();

        thread_local std::vector<double> cf_x, cf_y, cf_z;
        static thread_local std::vector<std::vector<double>> tl_r, tl_bb;
        static thread_local std::vector<std::vector<std::int64_t>> tl_si, tl_sj;
        static thread_local std::vector<std::vector<std::uint8_t>> tl_eq;
        std::vector<std::int64_t> offsets;
        int nthreads = 1;
        std::size_t n_act_sh = 0;

        {
            nb::gil_scoped_release release;
            const std::size_t np_u = static_cast<std::size_t>(n_p);
            if (cf_x.size() < np_u) {
                cf_x.resize(np_u);
                cf_y.resize(np_u);
                cf_z.resize(np_u);
            }
            double* cfx = cf_x.data();
            double* cfy = cf_y.data();
            double* cfz = cf_z.data();
            double max_cf_r2 = 0.0;
            double cfx_min = 1e30, cfx_max = -1e30;
            double cfy_min = 1e30, cfy_max = -1e30;
            double cfz_min = 1e30, cfz_max = -1e30;
            for (std::int64_t p_idx = 0; p_idx < n_p; ++p_idx) {
                const double x = cf[p_idx * 3 + 0];
                const double y = cf[p_idx * 3 + 1];
                const double z = cf[p_idx * 3 + 2];
                cfx[p_idx] = x;
                cfy[p_idx] = y;
                cfz[p_idx] = z;
                const double r2c = x * x + y * y + z * z;
                if (r2c > max_cf_r2) max_cf_r2 = r2c;
                if (x < cfx_min) cfx_min = x;
                if (x > cfx_max) cfx_max = x;
                if (y < cfy_min) cfy_min = y;
                if (y > cfy_max) cfy_max = y;
                if (z < cfz_min) cfz_min = z;
                if (z > cfz_max) cfz_max = z;
            }
            const double r_max_bp = std::sqrt(std::max(0.0, r2_max));
            const double max_cf_r = std::sqrt(max_cf_r2);
            const double sh_hi_cut = r_max_bp + max_cf_r + 1e-9;
            const double sh_hi_cut2 = sh_hi_cut * sh_hi_cut;
            const double sh_int_lo = max_cf_r + 1e-4;
            const double sh_int_hi = (r_max_bp > max_cf_r + 1e-9) ? (r_max_bp - max_cf_r - 1e-9) : -1.0;

            struct FastBuildShift {
                double sx, sy, sz;
                bool z_sh;
                bool all_in;
            };
            thread_local std::vector<FastBuildShift> fast_sh;
            fast_sh.clear();
            fast_sh.reserve(static_cast<std::size_t>(m_sh));
            for (std::int64_t s_idx = 0; s_idx < m_sh; ++s_idx) {
                const double sx = sh[s_idx * 3 + 0];
                const double sy = sh[s_idx * 3 + 1];
                const double sz = sh[s_idx * 3 + 2];
                const double sn2 = sx * sx + sy * sy + sz * sz;
                if (sn2 <= sh_hi_cut2 &&
                    sx + cfx_max >= -r_max_bp && sx + cfx_min <= r_max_bp &&
                    sy + cfy_max >= -r_max_bp && sy + cfy_min <= r_max_bp &&
                    sz + cfz_max >= -r_max_bp && sz + cfz_min <= r_max_bp) {
                    const bool zs = zsh[s_idx];
                    const double sn = std::sqrt(sn2);
                    const bool ai = (!zs && sh_int_hi >= sh_int_lo && sn >= sh_int_lo && sn <= sh_int_hi);
                    fast_sh.push_back(FastBuildShift{sx, sy, sz, zs, ai});
                }
            }
            n_act_sh = fast_sh.size();
            if (n_act_sh > 0) {
                nthreads = (static_cast<std::int64_t>(n_act_sh) * n_p >= 4096) ? clamp_threads() : 1;
                if (static_cast<std::size_t>(nthreads) > n_act_sh) {
                    nthreads = static_cast<int>(n_act_sh);
                }
                if (static_cast<int>(tl_r.size()) < nthreads) {
                    tl_r.resize(static_cast<std::size_t>(nthreads));
                    tl_bb.resize(static_cast<std::size_t>(nthreads));
                    tl_si.resize(static_cast<std::size_t>(nthreads));
                    tl_sj.resize(static_cast<std::size_t>(nthreads));
                    tl_eq.resize(static_cast<std::size_t>(nthreads));
                }
                const FastBuildShift* ash = fast_sh.data();
                auto* tl_r_p = tl_r.data();
                auto* tl_bb_p = tl_bb.data();
                auto* tl_si_p = tl_si.data();
                auto* tl_sj_p = tl_sj.data();
                auto* tl_eq_p = tl_eq.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    auto& r_loc = tl_r_p[static_cast<std::size_t>(tid)];
                    auto& bb_loc = tl_bb_p[static_cast<std::size_t>(tid)];
                    auto& si_loc = tl_si_p[static_cast<std::size_t>(tid)];
                    auto& sj_loc = tl_sj_p[static_cast<std::size_t>(tid)];
                    auto& eq_loc = tl_eq_p[static_cast<std::size_t>(tid)];
                    r_loc.clear(); bb_loc.clear(); si_loc.clear(); sj_loc.clear(); eq_loc.clear();
                    const std::size_t s_beg = (n_act_sh * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
                    const std::size_t s_end = (n_act_sh * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads);
                    for (std::size_t s_i = s_beg; s_i < s_end; ++s_i) {
                        const double sx = ash[s_i].sx;
                        const double sy = ash[s_i].sy;
                        const double sz = ash[s_i].sz;
                        const bool z_sh = ash[s_i].z_sh;
                        if (ash[s_i].all_in) {
                            const std::size_t base_sz = r_loc.size();
                            const std::size_t np_u_loc = static_cast<std::size_t>(n_p);
                            r_loc.resize(base_sz + np_u_loc);
                            bb_loc.resize(base_sz + np_u_loc);
                            si_loc.resize(base_sz + np_u_loc);
                            sj_loc.resize(base_sz + np_u_loc);
                            eq_loc.resize(base_sz + np_u_loc);
                            double* rl = r_loc.data() + base_sz;
                            double* bbl = bb_loc.data() + base_sz;
                            std::int64_t* sil = si_loc.data() + base_sz;
                            std::int64_t* sjl = sj_loc.data() + base_sz;
                            std::uint8_t* eql = eq_loc.data() + base_sz;
                            for (std::int64_t p_idx = 0; p_idx < n_p; ++p_idx) {
                                const double dx = cfx[p_idx] + sx;
                                const double dy = cfy[p_idx] + sy;
                                const double dz = cfz[p_idx] + sz;
                                rl[p_idx] = std::sqrt(dx * dx + dy * dy + dz * dz);
                                bbl[p_idx] = bb[p_idx];
                                sil[p_idx] = si[p_idx];
                                sjl[p_idx] = sj[p_idx];
                                eql[p_idx] = 0;
                            }
                        } else {
                            for (std::int64_t p_idx = 0; p_idx < n_p; ++p_idx) {
                                if (z_sh && sa[p_idx]) continue;
                                const double dx = cfx[p_idx] + sx;
                                const double dy = cfy[p_idx] + sy;
                                const double dz = cfz[p_idx] + sz;
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 > 1e-10 && d2 <= r2_max) {
                                    r_loc.push_back(std::sqrt(d2));
                                    bb_loc.push_back(bb[p_idx]);
                                    si_loc.push_back(si[p_idx]);
                                    sj_loc.push_back(sj[p_idx]);
                                    eq_loc.push_back((z_sh && so[p_idx]) ? 1 : 0);
                                }
                            }
                        }
                    }
                }
                offsets.assign(static_cast<std::size_t>(nthreads + 1), 0);
                for (int t = 0; t < nthreads; ++t) {
                    offsets[static_cast<std::size_t>(t + 1)] = offsets[static_cast<std::size_t>(t)] + static_cast<std::int64_t>(tl_r[static_cast<std::size_t>(t)].size());
                }
                total_pairs = offsets[static_cast<std::size_t>(nthreads)];
            }
        }

        if (total_pairs > 0) {
            const std::size_t tot = static_cast<std::size_t>(total_pairs);
            r_arr = make_numpy_1d_uninit<double>(tot);
            bb_arr = make_numpy_1d_uninit<double>(tot);
            si_arr = make_numpy_1d_uninit<std::int64_t>(tot);
            sj_arr = make_numpy_1d_uninit<std::int64_t>(tot);
            eq0_arr = make_numpy_1d_uninit<bool>(tot);

            nb::gil_scoped_release release;
            double* r_out = r_arr.data();
            double* bb_out = bb_arr.data();
            std::int64_t* si_out = si_arr.data();
            std::int64_t* sj_out = sj_arr.data();
            bool* eq0_out = eq0_arr.data();
            const auto* tl_r_p = tl_r.data();
            const auto* tl_bb_p = tl_bb.data();
            const auto* tl_si_p = tl_si.data();
            const auto* tl_sj_p = tl_sj.data();
            const auto* tl_eq_p = tl_eq.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                const std::size_t pos = static_cast<std::size_t>(offsets[static_cast<std::size_t>(tid)]);
                const auto& r_loc = tl_r_p[static_cast<std::size_t>(tid)];
                const std::size_t cnt = r_loc.size();
                if (cnt > 0) {
                    std::memcpy(r_out + pos, r_loc.data(), cnt * sizeof(double));
                    std::memcpy(bb_out + pos, tl_bb_p[static_cast<std::size_t>(tid)].data(), cnt * sizeof(double));
                    std::memcpy(si_out + pos, tl_si_p[static_cast<std::size_t>(tid)].data(), cnt * sizeof(std::int64_t));
                    std::memcpy(sj_out + pos, tl_sj_p[static_cast<std::size_t>(tid)].data(), cnt * sizeof(std::int64_t));
                    const std::uint8_t* eq_src = tl_eq_p[static_cast<std::size_t>(tid)].data();
                    for (std::size_t i = 0; i < cnt; ++i) {
                        eq0_out[pos + i] = (eq_src[i] != 0);
                    }
                }
            }
        }
    }
    return nb::make_tuple(r_arr, bb_arr, si_arr, sj_arr, eq0_arr);
}

struct PdfStreamingSpecKPlan {
    std::uint64_t hash = 0;
    std::int64_t n_fine = 0;
    double dr_fine = 0.0;
    double cut_factor = 0.0;
    std::vector<double> sig_nodes;
    std::size_t n_fft = 0;
    std::size_t n_spec = 0;
    std::vector<std::complex<double>> spec_k_all;
    std::vector<std::int64_t> kq_max;
    std::vector<std::size_t> kern_offs;
    std::vector<double> kern_sym_flat;
};

static constexpr std::int64_t kPdfDirectKernMaxHalfWidth = 320;

static inline void apply_pdf_stream_kern_direct_range(
    const double* __restrict hq,
    std::int64_t b_lo,
    std::int64_t b_hi,
    std::int64_t n_fine,
    std::int64_t kq,
    const double* __restrict kern_sym,
    std::int64_t j_out_lo,
    std::int64_t j_out_hi,
    double* __restrict dst
) {
    if (b_lo >= b_hi || j_out_lo >= j_out_hi) return;
    const std::int64_t act_j_lo = std::max<std::int64_t>(j_out_lo, b_lo - kq);
    const std::int64_t act_j_hi = std::min<std::int64_t>(j_out_hi, b_hi + kq);
    if (act_j_lo >= act_j_hi) return;

    const std::int64_t b_scan_lo = std::max<std::int64_t>(b_lo, act_j_lo - kq);
    const std::int64_t b_scan_hi = std::min<std::int64_t>(b_hi, act_j_hi + kq);
    if (b_scan_lo >= b_scan_hi) return;

    const std::int64_t g_int_lo = std::max(act_j_lo, b_lo + kq);
    const std::int64_t g_int_hi = std::min(act_j_hi, b_hi - kq);

    bool use_dense_gather = false;
    if (kq >= 8 && (g_int_hi - g_int_lo) >= 16) {
        std::int64_t nnz = 0;
        const std::int64_t in_span = b_scan_hi - b_scan_lo;
        const std::int64_t thresh = (in_span + 5) / 6;
        for (std::int64_t b = b_scan_lo; b < b_scan_hi; ++b) {
            nnz += (hq[b] != 0.0) ? 1 : 0;
            if (nnz >= thresh) {
                use_dense_gather = true;
                break;
            }
        }
    }

    if (use_dense_gather) {
        const double* __restrict kp_half = kern_sym + kq;
        const double kc = kp_half[0];
        const std::int64_t pre_end = std::min(act_j_hi, g_int_lo);
        for (std::int64_t j = act_j_lo; j < pre_end; ++j) {
            const std::int64_t bs = std::max(b_lo, j - kq);
            const std::int64_t be = std::min(b_hi - 1, j + kq);
            const std::int64_t koff = kq - j;
            double acc = 0.0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (std::int64_t b = bs; b <= be; ++b) {
                acc += hq[b] * kern_sym[b + koff];
            }
            dst[j] += acc;
        }

        std::int64_t j = g_int_lo;
        for (; j + 8 <= g_int_hi; j += 8) {
            double acc0 = dst[j + 0] + hq[j + 0] * kc;
            double acc1 = dst[j + 1] + hq[j + 1] * kc;
            double acc2 = dst[j + 2] + hq[j + 2] * kc;
            double acc3 = dst[j + 3] + hq[j + 3] * kc;
            double acc4 = dst[j + 4] + hq[j + 4] * kc;
            double acc5 = dst[j + 5] + hq[j + 5] * kc;
            double acc6 = dst[j + 6] + hq[j + 6] * kc;
            double acc7 = dst[j + 7] + hq[j + 7] * kc;
            const double* __restrict hn = hq + j;
            const double* __restrict hp = hq + j;
            for (std::int64_t d = 1; d <= kq; ++d) {
                const double kd = kp_half[d];
                const double* __restrict hnd = hn - d;
                const double* __restrict hpd = hp + d;
                acc0 += (hnd[0] + hpd[0]) * kd;
                acc1 += (hnd[1] + hpd[1]) * kd;
                acc2 += (hnd[2] + hpd[2]) * kd;
                acc3 += (hnd[3] + hpd[3]) * kd;
                acc4 += (hnd[4] + hpd[4]) * kd;
                acc5 += (hnd[5] + hpd[5]) * kd;
                acc6 += (hnd[6] + hpd[6]) * kd;
                acc7 += (hnd[7] + hpd[7]) * kd;
            }
            dst[j + 0] = acc0;
            dst[j + 1] = acc1;
            dst[j + 2] = acc2;
            dst[j + 3] = acc3;
            dst[j + 4] = acc4;
            dst[j + 5] = acc5;
            dst[j + 6] = acc6;
            dst[j + 7] = acc7;
        }
        for (; j < g_int_hi; ++j) {
            double acc = hq[j] * kc;
            const double* __restrict hn = hq + j;
            const double* __restrict hp = hq + j;
            for (std::int64_t d = 1; d <= kq; ++d) {
                acc += (hn[-d] + hp[d]) * kp_half[d];
            }
            dst[j] += acc;
        }

        const std::int64_t post_beg = std::max(act_j_lo, g_int_hi);
        for (std::int64_t j = post_beg; j < act_j_hi; ++j) {
            const std::int64_t bs = std::max(b_lo, j - kq);
            const std::int64_t be = std::min(b_hi - 1, j + kq);
            const std::int64_t koff = kq - j;
            double acc = 0.0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (std::int64_t b = bs; b <= be; ++b) {
                acc += hq[b] * kern_sym[b + koff];
            }
            dst[j] += acc;
        }
        return;
    }

    const std::int64_t klen = 2 * kq + 1;
    const std::int64_t int_lo = std::max(b_scan_lo, std::max(kq, j_out_lo + kq));
    const std::int64_t int_hi = std::min(b_scan_hi, std::min(n_fine - kq, j_out_hi - kq));
    const std::int64_t pre_hi = std::min(b_scan_hi, int_lo);
    for (std::int64_t b = b_scan_lo; b < pre_hi; ++b) {
        const double v = hq[b];
        if (v == 0.0) continue;
        const std::int64_t j_lo = std::max(j_out_lo, b - kq);
        const std::int64_t j_hi = std::min(j_out_hi - 1, b + kq);
        const std::int64_t d_off = kq - b;
        for (std::int64_t j = j_lo; j <= j_hi; ++j) {
            dst[j] += v * kern_sym[j + d_off];
        }
    }
    if (int_lo < int_hi) {
        std::int64_t b = int_lo;
        if (klen >= 4) {
            for (; b + 4 <= int_hi; b += 4) {
                const double v0 = hq[b + 0];
                const double v1 = hq[b + 1];
                const double v2 = hq[b + 2];
                const double v3 = hq[b + 3];
                if (v0 == 0.0 && v1 == 0.0 && v2 == 0.0 && v3 == 0.0) continue;
                double* __restrict dptr = dst + (b - kq);
                dptr[0] += v0 * kern_sym[0];
                dptr[1] += v0 * kern_sym[1] + v1 * kern_sym[0];
                dptr[2] += v0 * kern_sym[2] + v1 * kern_sym[1] + v2 * kern_sym[0];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                for (std::int64_t j = 3; j < klen; ++j) {
                    dptr[j] += v0 * kern_sym[j] + v1 * kern_sym[j - 1] + v2 * kern_sym[j - 2] + v3 * kern_sym[j - 3];
                }
                dptr[klen + 0] += v1 * kern_sym[klen - 1] + v2 * kern_sym[klen - 2] + v3 * kern_sym[klen - 3];
                dptr[klen + 1] += v2 * kern_sym[klen - 1] + v3 * kern_sym[klen - 2];
                dptr[klen + 2] += v3 * kern_sym[klen - 1];
            }
        }
        for (; b < int_hi; ++b) {
            const double v = hq[b];
            if (v == 0.0) continue;
            double* __restrict dptr = dst + (b - kq);
            for (std::int64_t d = 0; d < klen; ++d) {
                dptr[d] += v * kern_sym[d];
            }
        }
    }
    for (std::int64_t b = std::max(b_scan_lo, int_hi); b < b_scan_hi; ++b) {
        const double v = hq[b];
        if (v == 0.0) continue;
        const std::int64_t j_lo = std::max(j_out_lo, b - kq);
        const std::int64_t j_hi = std::min(j_out_hi - 1, b + kq);
        const std::int64_t d_off = kq - b;
        for (std::int64_t j = j_lo; j <= j_hi; ++j) {
            dst[j] += v * kern_sym[j + d_off];
        }
    }
}

static inline void apply_pdf_stream_kern_direct(
    const double* __restrict hq,
    std::int64_t b_lo,
    std::int64_t b_hi,
    std::int64_t n_fine,
    std::int64_t kq,
    const double* __restrict kern_sym,
    double* __restrict dst
) {
    apply_pdf_stream_kern_direct_range(hq, b_lo, b_hi, n_fine, kq, kern_sym, 0, n_fine, dst);
}

static std::shared_ptr<const PdfStreamingSpecKPlan> get_or_build_pdf_stream_spec_k_plan(
    const double* snodes,
    std::size_t n_sig_bins,
    std::int64_t n_fine,
    double dr_fine,
    double cut_factor
);

struct PdfActiveShift {
    double sx, sy, sz, sn2;
};

struct PdfStreamingShiftPlan {
    std::uint64_t hash = 0;
    std::vector<double> raw_shifts;
    std::vector<std::uint8_t> raw_zero_flags;
    std::vector<PdfActiveShift> sh_act;
    std::vector<double> sh_sx;
    std::vector<double> sh_sy;
    std::vector<double> sh_sz;
    std::vector<double> sh_sn2;
    bool shifts_symm_ok = false;
};

std::shared_ptr<const PdfStreamingShiftPlan> get_or_build_pdf_shift_plan(
    const double* sh_ptr,
    const bool* zsh_ptr,
    std::size_t m_sh
);

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> build_pairs_and_hist_native(
    const NbArray2DConst<double>& cart_flat,
    const NbArray1DConst<double>& bb_flat,
    const NbArray1DConst<std::int64_t>& pair_type,
    const NbArray1DConst<bool>& pair_keep_flat,
    const NbArray2DConst<double>& all_sh,
    const NbArray1DConst<bool>& is_zero_sh,
    double r2_split,
    double r2_max,
    double r_lut_0,
    double inv_dr_lut,
    const NbArray2DConst<double>& pair_sigma_lut,
    double dr_fine,
    double sig_min,
    double inv_dsig,
    const NbArray1DConst<double>& sig_nodes,
    std::int64_t n_fine,
    double cut_factor,
    double denom_bb
) {
    check_ptr_2d(cart_flat, "cart_flat");
    check_ptr_1d(bb_flat, "bb_flat");
    check_ptr_1d(pair_type, "pair_type");
    check_ptr_1d(pair_keep_flat, "pair_keep_flat");
    check_ptr_2d(all_sh, "all_sh");
    check_ptr_1d(is_zero_sh, "is_zero_sh");
    check_ptr_2d(pair_sigma_lut, "pair_sigma_lut");
    check_ptr_1d(sig_nodes, "sig_nodes");

    const std::int64_t n_p = static_cast<std::int64_t>(cart_flat.shape(0));
    const std::int64_t m_sh = static_cast<std::int64_t>(all_sh.shape(0));
    const std::int64_t n_lut = static_cast<std::int64_t>(pair_sigma_lut.shape(1));
    const std::int64_t n_sig_bins = static_cast<std::int64_t>(sig_nodes.shape(0));
    if (cart_flat.shape(1) != 3 || all_sh.shape(1) != 3 ||
        static_cast<std::int64_t>(bb_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(pair_type.shape(0)) != n_p ||
        static_cast<std::int64_t>(pair_keep_flat.shape(0)) != n_p ||
        static_cast<std::int64_t>(is_zero_sh.shape(0)) != m_sh ||
        n_sig_bins < 1 || n_fine < 2 || n_lut < 1 || dr_fine <= 0.0) {
        throw std::invalid_argument("build_pairs_and_hist_native invalid arguments");
    }

    auto out_acc = make_numpy_1d<double>(static_cast<std::size_t>(n_fine));
    if (m_sh == 0 || n_p == 0) {
        return out_acc;
    }

    {
        nb::gil_scoped_release release;
        const double* cf = cart_flat.data();
        const double* bb = bb_flat.data();
        const std::int64_t* pt = pair_type.data();
        const bool* pk = pair_keep_flat.data();
        const double* sh = all_sh.data();
        const bool* zsh = is_zero_sh.data();
        const double* lut = pair_sigma_lut.data();
        const double* snodes = sig_nodes.data();
        const double inv_dr_fine = 1.0 / dr_fine;

        std::vector<double> act_cfx;
        std::vector<double> act_cfy;
        std::vector<double> act_cfz;
        std::vector<double> act_bb;
        std::vector<std::int64_t> act_pt;
        act_cfx.reserve(static_cast<std::size_t>(n_p));
        act_cfy.reserve(static_cast<std::size_t>(n_p));
        act_cfz.reserve(static_cast<std::size_t>(n_p));
        act_bb.reserve(static_cast<std::size_t>(n_p));
        act_pt.reserve(static_cast<std::size_t>(n_p));
        double max_cf_r = 0.0;
        for (std::int64_t p_idx = 0; p_idx < n_p; ++p_idx) {
            if (pk[p_idx]) {
                const double x = cf[p_idx * 3 + 0];
                const double y = cf[p_idx * 3 + 1];
                const double z = cf[p_idx * 3 + 2];
                const double r2c = x * x + y * y + z * z;
                if (r2c > max_cf_r) max_cf_r = r2c;
                act_cfx.push_back(x);
                act_cfy.push_back(y);
                act_cfz.push_back(z);
                act_bb.push_back(bb[p_idx]);
                act_pt.push_back(pt[p_idx]);
            }
        }
        max_cf_r = std::sqrt(max_cf_r);
        const double sh_lo_cut = (std::sqrt(std::max(0.0, r2_split)) > max_cf_r) ? (std::sqrt(std::max(0.0, r2_split)) - max_cf_r) : 0.0;
        const double sh_lo_cut2 = sh_lo_cut * sh_lo_cut;
        const double sh_hi_cut = std::sqrt(std::max(0.0, r2_max)) + max_cf_r;
        const double sh_hi_cut2 = sh_hi_cut * sh_hi_cut;

        const auto shift_plan = get_or_build_pdf_shift_plan(sh, zsh, m_sh);
        const auto& sh_act = shift_plan->sh_act;
        auto it_sh_beg = std::lower_bound(sh_act.begin(), sh_act.end(), sh_lo_cut2,
            [](const PdfActiveShift& s, double v) { return s.sn2 < v; });
        auto it_sh_end = std::upper_bound(it_sh_beg, sh_act.end(), sh_hi_cut2,
            [](double v, const PdfActiveShift& s) { return v < s.sn2; });
        const std::size_t sh_beg_idx = static_cast<std::size_t>(it_sh_beg - sh_act.begin());
        const std::size_t sh_end_idx = static_cast<std::size_t>(it_sh_end - sh_act.begin());
        const PdfActiveShift* sh_act_p = sh_act.data();

        const double r_split_v = std::sqrt(std::max(0.0, r2_split));
        const double r_max_v = std::sqrt(std::max(0.0, r2_max));
        const std::int64_t k_split_lut = (n_lut > 1 && inv_dr_lut > 0.0)
            ? std::clamp(static_cast<std::int64_t>(std::floor((r_split_v - r_lut_0) * inv_dr_lut)), std::int64_t{0}, n_lut - 1)
            : 0;
        const std::int64_t k_max_lut = (n_lut > 1 && inv_dr_lut > 0.0)
            ? std::clamp(static_cast<std::int64_t>(std::ceil((r_max_v - r_lut_0) * inv_dr_lut)), std::int64_t{0}, n_lut - 1)
            : (n_lut - 1);
        const std::size_t n_pair_types = pair_sigma_lut.shape(0);
        std::vector<std::uint8_t> pt_is_flat(n_pair_types, 0);
        std::vector<std::int64_t> pt_flat_q0(n_pair_types, 0);
        std::vector<double> pt_flat_wq0(n_pair_types, 1.0);
        std::vector<double> pt_flat_wq1(n_pair_types, 0.0);
        std::vector<double> pt_r_flat(n_pair_types, 1e300);
        auto sig_to_q = [&](double sv, std::int64_t& q0_o, double& wq0_o, double& wq1_o) {
            if (n_sig_bins <= 1) { q0_o = 0; wq0_o = 1.0; wq1_o = 0.0; return; }
            const double fs = (sv - sig_min) * inv_dsig;
            if (fs <= 0.0) { q0_o = 0; wq1_o = 0.0; }
            else if (fs >= static_cast<double>(n_sig_bins - 1)) { q0_o = n_sig_bins - 2; wq1_o = 1.0; }
            else { q0_o = static_cast<std::int64_t>(fs); wq1_o = fs - static_cast<double>(q0_o); }
            wq0_o = 1.0 - wq1_o;
        };
        for (std::size_t pti = 0; pti < n_pair_types; ++pti) {
            const double* lrow = lut + pti * n_lut;
            if (n_sig_bins <= 1) {
                pt_is_flat[pti] = 1;
                continue;
            }
            const double tail_sv = lrow[k_max_lut];
            std::int64_t k_fl = k_max_lut;
            while (k_fl > k_split_lut && std::abs(lrow[k_fl - 1] - tail_sv) <= 1e-13) {
                --k_fl;
            }
            if (k_fl <= k_split_lut && std::abs(lrow[k_split_lut] - tail_sv) <= 1e-13) {
                pt_is_flat[pti] = 1;
                sig_to_q(tail_sv, pt_flat_q0[pti], pt_flat_wq0[pti], pt_flat_wq1[pti]);
            } else {
                pt_r_flat[pti] = (inv_dr_lut > 0.0 && k_fl < k_max_lut)
                    ? (r_lut_0 + static_cast<double>(k_fl) / inv_dr_lut)
                    : 1e300;
                sig_to_q(tail_sv, pt_flat_q0[pti], pt_flat_wq0[pti], pt_flat_wq1[pti]);
            }
        }

        const std::int64_t n_act_p = static_cast<std::int64_t>(act_bb.size());
        if (n_act_p > 0 && sh_end_idx > sh_beg_idx) {
        const double all_in_lo = r_split_v + max_cf_r;
        const double all_in_hi = (r_max_v > max_cf_r) ? (r_max_v - max_cf_r) : 0.0;
        const double all_in_lo2 = all_in_lo * all_in_lo;
        const double all_in_hi2 = all_in_hi * all_in_hi;
        const bool has_all_in_band = (all_in_hi > all_in_lo);

        // Compact active sigma bins over [r_split_v, r_max_v]
        std::vector<std::uint8_t> qb_used_mask(static_cast<std::size_t>(n_sig_bins), 0);
        if (n_sig_bins <= 1) {
            qb_used_mask[0] = 1;
        } else {
            std::vector<std::uint8_t> pt_seen(n_pair_types, 0);
            for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                pt_seen[static_cast<std::size_t>(act_pt[ai])] = 1;
            }
            for (std::size_t pti = 0; pti < n_pair_types; ++pti) {
                if (!pt_seen[pti]) continue;
                if (pt_is_flat[pti]) {
                    const std::size_t q0 = static_cast<std::size_t>(pt_flat_q0[pti]);
                    qb_used_mask[q0] = 1;
                    if (q0 + 1 < static_cast<std::size_t>(n_sig_bins)) qb_used_mask[q0 + 1] = 1;
                } else {
                    const double* lrow = lut + pti * n_lut;
                    double s_lo = lrow[k_split_lut], s_hi = lrow[k_split_lut];
                    for (std::int64_t kl = k_split_lut + 1; kl <= k_max_lut; ++kl) {
                        const double sv = lrow[kl];
                        if (sv < s_lo) s_lo = sv;
                        if (sv > s_hi) s_hi = sv;
                    }
                    std::int64_t q_lo = 0, q_hi = 0;
                    double w0_tmp, w1_tmp;
                    sig_to_q(s_lo, q_lo, w0_tmp, w1_tmp);
                    sig_to_q(s_hi, q_hi, w0_tmp, w1_tmp);
                    const std::size_t q_end = std::min<std::size_t>(static_cast<std::size_t>(n_sig_bins - 1), static_cast<std::size_t>(q_hi + 1));
                    for (std::size_t qb = static_cast<std::size_t>(q_lo); qb <= q_end; ++qb) {
                        qb_used_mask[qb] = 1;
                    }
                }
            }
        }
        std::vector<std::int64_t> qb_to_comp(static_cast<std::size_t>(n_sig_bins), -1);
        std::vector<std::int64_t> comp_to_qb;
        comp_to_qb.reserve(static_cast<std::size_t>(n_sig_bins));
        for (std::int64_t qb = 0; qb < n_sig_bins; ++qb) {
            if (qb_used_mask[static_cast<std::size_t>(qb)]) {
                qb_to_comp[static_cast<std::size_t>(qb)] = static_cast<std::int64_t>(comp_to_qb.size());
                comp_to_qb.push_back(qb);
            }
        }
        const std::int64_t n_comp_qb = static_cast<std::int64_t>(comp_to_qb.size());
        struct BphConstSlot {
            std::int64_t q0;
            double wq0, wq1;
        };
        bool bph_use_const_slots = false;
        std::vector<BphConstSlot> bph_const_slots;
        std::vector<std::int64_t> pt_comp_q0(n_pair_types, 0);
        if (n_sig_bins > 1) {
            bool any_var_bph = false;
            for (std::size_t pti = 0; pti < n_pair_types; ++pti) {
                if (!pt_is_flat[pti] && r_split_v < pt_r_flat[pti]) {
                    any_var_bph = true;
                    break;
                }
            }
            if (!any_var_bph) {
                bph_use_const_slots = true;
                for (std::size_t pti = 0; pti < n_pair_types; ++pti) {
                    const std::int64_t q0_o = pt_flat_q0[pti];
                    const double wq0_o = pt_flat_wq0[pti], wq1_o = pt_flat_wq1[pti];
                    std::size_t found_s = bph_const_slots.size();
                    for (std::size_t si_s = 0; si_s < bph_const_slots.size(); ++si_s) {
                        if (bph_const_slots[si_s].q0 == q0_o && std::abs(bph_const_slots[si_s].wq1 - wq1_o) <= 1e-13) {
                            found_s = si_s;
                            break;
                        }
                    }
                    if (found_s == bph_const_slots.size()) {
                        bph_const_slots.push_back(BphConstSlot{q0_o, wq0_o, wq1_o});
                    }
                    pt_comp_q0[pti] = static_cast<std::int64_t>(found_s);
                }
            } else {
                for (std::size_t pti = 0; pti < n_pair_types; ++pti) {
                    if (pt_is_flat[pti] || pt_r_flat[pti] < 1e299) {
                        const std::int64_t cq = qb_to_comp[static_cast<std::size_t>(pt_flat_q0[pti])];
                        pt_comp_q0[pti] = (cq >= 0) ? cq : 0;
                    }
                }
            }
        }
        const std::int64_t n_hist_qb = bph_use_const_slots ? static_cast<std::int64_t>(bph_const_slots.size()) : n_comp_qb;

        const std::int64_t b_bph_lo = std::clamp(
            static_cast<std::int64_t>(std::floor(r_split_v * inv_dr_fine)),
            std::int64_t{0},
            std::max<std::int64_t>(0, n_fine - 2)
        );
        const std::int64_t b_bph_hi = std::min<std::int64_t>(
            n_fine,
            std::max<std::int64_t>(b_bph_lo + 2, static_cast<std::int64_t>(std::ceil(r_max_v * inv_dr_fine)) + 3)
        );
        const std::size_t b_bph_span = static_cast<std::size_t>(b_bph_hi - b_bph_lo);
        const std::size_t hist_sz = static_cast<std::size_t>(n_hist_qb) * static_cast<std::size_t>(n_fine);
        const int nthreads = clamp_threads();
        thread_local std::vector<std::vector<double>> ws_h_locals;
        if (static_cast<int>(ws_h_locals.size()) < nthreads) {
            ws_h_locals.resize(static_cast<std::size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            auto& h_vec = ws_h_locals[static_cast<std::size_t>(t)];
            if (h_vec.size() < hist_sz) h_vec.resize(hist_sz);
        }
        std::vector<double>* h_vecs_ptr = ws_h_locals.data();
        std::vector<std::vector<std::uint8_t>> qb_touched_locals(
            static_cast<std::size_t>(nthreads),
            std::vector<std::uint8_t>(static_cast<std::size_t>(n_hist_qb), 0)
        );
        const double* act_cfx_p = act_cfx.data();
        const double* act_cfy_p = act_cfy.data();
        const double* act_cfz_p = act_cfz.data();
        const double* act_bb_p = act_bb.data();
        const std::int64_t* act_pt_p = act_pt.data();
        std::vector<std::int64_t> act_cb;
        const bool bph_flat_cb = (n_sig_bins <= 1) || bph_use_const_slots;
        if (bph_flat_cb) {
            act_cb.resize(static_cast<std::size_t>(n_act_p), 0);
            if (bph_use_const_slots) {
                for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                    act_cb[static_cast<std::size_t>(ai)] = pt_comp_q0[static_cast<std::size_t>(act_pt_p[ai])];
                }
            }
        }
        const std::int64_t* act_cb_p = bph_flat_cb ? act_cb.data() : nullptr;

        if (bph_flat_cb && n_act_p >= 64) {
            const double* sh_sx_b = shift_plan->sh_sx.data();
            const double* sh_sy_b = shift_plan->sh_sy.data();
            const double* sh_sz_b = shift_plan->sh_sz.data();
            const double* sh_sn2_b = shift_plan->sh_sn2.data();
            const double* sn2_beg_p = sh_sn2_b + sh_beg_idx;
            const double* sn2_end_p = sh_sn2_b + sh_end_idx;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double* h_loc = h_vecs_ptr[static_cast<std::size_t>(tid)].data();
                for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                    std::fill_n(h_loc + static_cast<std::size_t>(cb) * static_cast<std::size_t>(n_fine) + static_cast<std::size_t>(b_bph_lo), b_bph_span, 0.0);
                }
                std::uint8_t* qb_tloc = qb_touched_locals[static_cast<std::size_t>(tid)].data();
                constexpr std::size_t kTileBph = 64;
                double d2_tile[kTileBph];
                double rv_tile[kTileBph];

#ifdef _OPENMP
#pragma omp for schedule(static, 4)
#endif
                for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                    const double w = act_bb_p[ai];
                    if (w == 0.0) continue;
                    const std::int64_t cs_i = act_cb_p[ai];
                    qb_tloc[cs_i] = 1;
                    double* __restrict row0 = h_loc + cs_i * n_fine;
                    const double cx = act_cfx_p[ai];
                    const double cy = act_cfy_p[ai];
                    const double cz = act_cfz_p[ai];
                    const double r0 = std::sqrt(cx * cx + cy * cy + cz * cz);
                    const double lo_s = (r_split_v > r0) ? (r_split_v - r0) : 0.0;
                    const double hi_s = r_max_v + r0;
                    const double* p_beg = std::lower_bound(sn2_beg_p, sn2_end_p, lo_s * lo_s);
                    const double* p_end = std::upper_bound(p_beg, sn2_end_p, hi_s * hi_s);
                    const std::size_t s_lo = static_cast<std::size_t>(p_beg - sh_sn2_b);
                    const std::size_t s_hi = static_cast<std::size_t>(p_end - sh_sn2_b);
                    if (s_lo >= s_hi) continue;

                    const double in_lo = std::max(r_split_v, 1e-5) + r0;
                    const double in_hi = (r_max_v > r0) ? (r_max_v - r0) : 0.0;
                    std::size_t s_in_lo = s_hi;
                    std::size_t s_in_hi = s_hi;
                    if (in_hi > in_lo) {
                        const double* p_il = std::upper_bound(p_beg, p_end, in_lo * in_lo);
                        const double* p_ih = std::upper_bound(p_il, p_end, in_hi * in_hi);
                        s_in_lo = static_cast<std::size_t>(p_il - sh_sn2_b);
                        s_in_hi = static_cast<std::size_t>(p_ih - sh_sn2_b);
                    }

                    auto bin_tile_rv = [&](std::size_t n_cnt) {
                        for (std::size_t k = 0; k < n_cnt; ++k) {
                            const double fb = rv_tile[k] * inv_dr_fine;
                            std::int64_t b0 = static_cast<std::int64_t>(fb);
                            double wb1;
                            if (b0 < 0) {
                                b0 = 0;
                                wb1 = 0.0;
                            } else if (b0 >= n_fine - 1) {
                                b0 = n_fine - 2;
                                wb1 = 1.0;
                            } else {
                                wb1 = fb - static_cast<double>(b0);
                            }
                            const double wb0 = 1.0 - wb1;
                            row0[b0] += w * wb0;
                            row0[b0 + 1] += w * wb1;
                        }
                    };

                    auto run_fringe = [&](std::size_t sb, std::size_t se) {
                        for (std::size_t s0 = sb; s0 < se; s0 += kTileBph) {
                            const std::size_t cnt = std::min(kTileBph, se - s0);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double dx = cx + sh_sx_b[s0 + k];
                                const double dy = cy + sh_sy_b[s0 + k];
                                const double dz = cz + sh_sz_b[s0 + k];
                                d2_tile[k] = dx * dx + dy * dy + dz * dz;
                            }
                            std::size_t n_hit = 0;
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double d2 = d2_tile[k];
                                if (d2 > r2_split && d2 <= r2_max) {
                                    rv_tile[n_hit++] = d2;
                                }
                            }
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t k = 0; k < n_hit; ++k) {
                                rv_tile[k] = std::sqrt(rv_tile[k]);
                            }
                            bin_tile_rv(n_hit);
                        }
                    };

                    run_fringe(s_lo, s_in_lo);
                    for (std::size_t s0 = s_in_lo; s0 < s_in_hi; s0 += kTileBph) {
                        const std::size_t cnt = std::min(kTileBph, s_in_hi - s0);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                        for (std::size_t k = 0; k < cnt; ++k) {
                            const double dx = cx + sh_sx_b[s0 + k];
                            const double dy = cy + sh_sy_b[s0 + k];
                            const double dz = cz + sh_sz_b[s0 + k];
                            d2_tile[k] = dx * dx + dy * dy + dz * dz;
                        }
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                        for (std::size_t k = 0; k < cnt; ++k) {
                            rv_tile[k] = std::sqrt(d2_tile[k]);
                        }
                        bin_tile_rv(cnt);
                    }
                    run_fringe(s_in_hi, s_hi);
                }
            }
        } else {

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* h_loc = h_vecs_ptr[static_cast<std::size_t>(tid)].data();
            for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                std::fill_n(h_loc + static_cast<std::size_t>(cb) * static_cast<std::size_t>(n_fine) + static_cast<std::size_t>(b_bph_lo), b_bph_span, 0.0);
            }
            std::uint8_t* qb_tloc = qb_touched_locals[static_cast<std::size_t>(tid)].data();
            std::vector<double> d2_buf(static_cast<std::size_t>(n_act_p));
            std::vector<double> rv_buf(static_cast<std::size_t>(n_act_p));
            double* d2_ptr = d2_buf.data();
            double* rv_ptr = rv_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static, 8)
#endif
            for (std::size_t s_idx = sh_beg_idx; s_idx < sh_end_idx; ++s_idx) {
                const double sx = sh_act_p[s_idx].sx;
                const double sy = sh_act_p[s_idx].sy;
                const double sz = sh_act_p[s_idx].sz;
                const double sn2 = sh_act_p[s_idx].sn2;
                const bool shift_all_in = has_all_in_band && (sn2 > all_in_lo2 && sn2 <= all_in_hi2);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                    const double dx = act_cfx_p[ai] + sx;
                    const double dy = act_cfy_p[ai] + sy;
                    const double dz = act_cfz_p[ai] + sz;
                    d2_ptr[ai] = dx * dx + dy * dy + dz * dz;
                }
                if (shift_all_in) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                    for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                        rv_ptr[ai] = std::sqrt(d2_ptr[ai]);
                    }
                }
                if (bph_flat_cb && !shift_all_in) {
                    std::int64_t n_hit = 0;
                    for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                        const double d2 = d2_ptr[ai];
                        if (d2 > r2_split && d2 <= r2_max) {
                            rv_ptr[n_hit] = d2;
                            d2_ptr[n_hit] = static_cast<double>(ai);
                            ++n_hit;
                        }
                    }
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                    for (std::int64_t hi = 0; hi < n_hit; ++hi) {
                        rv_ptr[hi] = std::sqrt(rv_ptr[hi]);
                    }
                    for (std::int64_t hi = 0; hi < n_hit; ++hi) {
                        const std::int64_t ai = static_cast<std::int64_t>(d2_ptr[hi]);
                        const double rv = rv_ptr[hi];
                        const double fb = rv * inv_dr_fine;
                        std::int64_t b0 = static_cast<std::int64_t>(fb);
                        double wb1;
                        if (b0 < 0) {
                            b0 = 0;
                            wb1 = 0.0;
                        } else if (b0 >= n_fine - 1) {
                            b0 = n_fine - 2;
                            wb1 = 1.0;
                        } else {
                            wb1 = fb - static_cast<double>(b0);
                        }
                        const double wb0 = 1.0 - wb1;
                        const double w = act_bb_p[ai];
                        const std::int64_t cs_i = act_cb_p[ai];
                        double* row0 = h_loc + cs_i * n_fine;
                        row0[b0] += w * wb0;
                        row0[b0 + 1] += w * wb1;
                        qb_tloc[cs_i] = 1;
                    }
                } else {
                for (std::int64_t ai = 0; ai < n_act_p; ++ai) {
                    const double d2 = d2_ptr[ai];
                    if (shift_all_in || (d2 > r2_split && d2 <= r2_max)) {
                        const double rv = shift_all_in ? rv_ptr[ai] : std::sqrt(d2);
                        const double fb = rv * inv_dr_fine;
                        std::int64_t b0 = static_cast<std::int64_t>(fb);
                        double wb1;
                        if (b0 < 0) {
                            b0 = 0;
                            wb1 = 0.0;
                        } else if (b0 >= n_fine - 1) {
                            b0 = n_fine - 2;
                            wb1 = 1.0;
                        } else {
                            wb1 = fb - static_cast<double>(b0);
                        }
                        const double wb0 = 1.0 - wb1;
                        const double w = act_bb_p[ai];
                        if (bph_flat_cb) {
                            const std::int64_t cs_i = act_cb_p[ai];
                            double* row0 = h_loc + cs_i * n_fine;
                            row0[b0] += w * wb0;
                            row0[b0 + 1] += w * wb1;
                            qb_tloc[cs_i] = 1;
                        } else {
                            const std::int64_t pti = act_pt_p[ai];
                            std::int64_t cq0;
                            double wq0, wq1;
                            if (pt_is_flat[static_cast<std::size_t>(pti)] || rv >= pt_r_flat[static_cast<std::size_t>(pti)]) {
                                cq0 = pt_comp_q0[static_cast<std::size_t>(pti)];
                                wq0 = pt_flat_wq0[static_cast<std::size_t>(pti)];
                                wq1 = pt_flat_wq1[static_cast<std::size_t>(pti)];
                            } else {
                                const double u_lut = (rv - r_lut_0) * inv_dr_lut;
                                const double* lut_row = lut + pti * n_lut;
                                double sig;
                                if (u_lut <= 0.0) {
                                    sig = lut_row[0];
                                } else if (u_lut >= static_cast<double>(n_lut - 1)) {
                                    sig = lut_row[n_lut - 1];
                                } else {
                                    const std::int64_t i_lut = static_cast<std::int64_t>(u_lut);
                                    const double f_lut = u_lut - static_cast<double>(i_lut);
                                    sig = (1.0 - f_lut) * lut_row[i_lut] + f_lut * lut_row[i_lut + 1];
                                }
                                const double fs = (sig - sig_min) * inv_dsig;
                                std::int64_t q0;
                                if (fs <= 0.0) {
                                    q0 = 0;
                                    wq1 = 0.0;
                                } else if (fs >= static_cast<double>(n_sig_bins - 1)) {
                                    q0 = n_sig_bins - 2;
                                    wq1 = 1.0;
                                } else {
                                    q0 = static_cast<std::int64_t>(fs);
                                    wq1 = fs - static_cast<double>(q0);
                                }
                                wq0 = 1.0 - wq1;
                                cq0 = qb_to_comp[static_cast<std::size_t>(q0)];
                            }
                            double* row0 = h_loc + cq0 * n_fine;
                            if (wq0 != 0.0) {
                                const double w_0 = w * wq0;
                                row0[b0] += w_0 * wb0;
                                row0[b0 + 1] += w_0 * wb1;
                                qb_tloc[cq0] = 1;
                            }
                            if (wq1 != 0.0) {
                                double* row1 = row0 + n_fine;
                                const double w_1 = w * wq1;
                                row1[b0] += w_1 * wb0;
                                row1[b0 + 1] += w_1 * wb1;
                                qb_tloc[cq0 + 1] = 1;
                            }
                        }
                    }
                }
                }
            }
        }
        }

        std::vector<std::uint8_t> qb_any_touched(static_cast<std::size_t>(n_hist_qb), 0);
        for (int t = 0; t < nthreads; ++t) {
            const std::uint8_t* qt = qb_touched_locals[static_cast<std::size_t>(t)].data();
            for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                qb_any_touched[static_cast<std::size_t>(cb)] |= qt[cb];
            }
        }

        thread_local std::vector<double> ws_h_tot;
        if (ws_h_tot.size() < hist_sz) ws_h_tot.resize(hist_sz);
        for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
            if (!qb_any_touched[static_cast<std::size_t>(cb)]) continue;
            const std::size_t off = static_cast<std::size_t>(cb) * static_cast<std::size_t>(n_fine);
            double* ht = ws_h_tot.data() + off;
            std::fill_n(ht, static_cast<std::size_t>(n_fine), 0.0);
            for (int t = 0; t < nthreads; ++t) {
                if (!qb_touched_locals[static_cast<std::size_t>(t)][static_cast<std::size_t>(cb)]) continue;
                const double* hl = ws_h_locals[static_cast<std::size_t>(t)].data() + off;
                for (std::int64_t b = b_bph_lo; b < b_bph_hi; ++b) {
                    ht[b] += hl[b];
                }
            }
        }

        const auto spec_plan = get_or_build_pdf_stream_spec_k_plan(
            snodes, static_cast<std::size_t>(n_sig_bins), n_fine, dr_fine, cut_factor
        );
        const std::size_t n_fft = spec_plan->n_fft;
        const std::size_t n_spec = spec_plan->n_spec;
        const auto& spec_k_all = spec_plan->spec_k_all;
        const auto& kq_max_vec = spec_plan->kq_max;
        const auto& kern_offs = spec_plan->kern_offs;
        const auto& kern_sym_flat = spec_plan->kern_sym_flat;

        std::vector<std::int64_t> bph_cslot_kq;
        std::vector<std::size_t> bph_cslot_koff;
        std::vector<double> bph_cslot_kflat;
        std::vector<std::complex<double>> bph_cslot_spec;
        if (bph_use_const_slots) {
            bph_cslot_kq.resize(static_cast<std::size_t>(n_hist_qb));
            bph_cslot_koff.resize(static_cast<std::size_t>(n_hist_qb));
            bool any_lg_bph = false;
            for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                const auto& cs_s = bph_const_slots[static_cast<std::size_t>(cb)];
                const std::size_t q0 = static_cast<std::size_t>(cs_s.q0);
                const bool has_q1 = (cs_s.wq1 != 0.0 && q0 + 1 < static_cast<std::size_t>(n_sig_bins));
                const std::int64_t kq0 = kq_max_vec[q0];
                const std::int64_t kq = has_q1 ? std::max(kq0, kq_max_vec[q0 + 1]) : kq0;
                bph_cslot_kq[static_cast<std::size_t>(cb)] = kq;
                bph_cslot_koff[static_cast<std::size_t>(cb)] = bph_cslot_kflat.size();
                bph_cslot_kflat.resize(bph_cslot_kflat.size() + static_cast<std::size_t>(2 * kq + 1), 0.0);
                double* dst_k = bph_cslot_kflat.data() + bph_cslot_koff[static_cast<std::size_t>(cb)];
                const double* k0p = kern_sym_flat.data() + kern_offs[q0];
                if (!has_q1) {
                    for (std::int64_t d = -kq0; d <= kq0; ++d) {
                        dst_k[static_cast<std::size_t>(kq + d)] = cs_s.wq0 * k0p[static_cast<std::size_t>(kq0 + d)];
                    }
                } else {
                    const std::int64_t kq1 = kq_max_vec[q0 + 1];
                    const double* k1p = kern_sym_flat.data() + kern_offs[q0 + 1];
                    for (std::int64_t d = -kq1; d <= kq1; ++d) {
                        dst_k[static_cast<std::size_t>(kq + d)] += cs_s.wq1 * k1p[static_cast<std::size_t>(kq1 + d)];
                    }
                    for (std::int64_t d = -kq0; d <= kq0; ++d) {
                        dst_k[static_cast<std::size_t>(kq + d)] += cs_s.wq0 * k0p[static_cast<std::size_t>(kq0 + d)];
                    }
                }
                if (kq > kPdfDirectKernMaxHalfWidth) any_lg_bph = true;
            }
            if (any_lg_bph) {
                bph_cslot_spec.resize(static_cast<std::size_t>(n_hist_qb) * n_spec);
                for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                    if (bph_cslot_kq[static_cast<std::size_t>(cb)] <= kPdfDirectKernMaxHalfWidth) continue;
                    const auto& cs_s = bph_const_slots[static_cast<std::size_t>(cb)];
                    const std::size_t q0 = static_cast<std::size_t>(cs_s.q0);
                    const bool has_q1 = (cs_s.wq1 != 0.0 && q0 + 1 < static_cast<std::size_t>(n_sig_bins));
                    std::complex<double>* ds = bph_cslot_spec.data() + static_cast<std::size_t>(cb) * n_spec;
                    const std::complex<double>* sk0 = spec_k_all.data() + q0 * n_spec;
                    if (!has_q1) {
                        for (std::size_t s = 0; s < n_spec; ++s) ds[s] = cs_s.wq0 * sk0[s];
                    } else {
                        const std::complex<double>* sk1 = spec_k_all.data() + (q0 + 1) * n_spec;
                        for (std::size_t s = 0; s < n_spec; ++s) ds[s] = cs_s.wq0 * sk0[s] + cs_s.wq1 * sk1[s];
                    }
                }
            }
        }

        const int fft_threads = std::min<int>(nthreads, static_cast<int>(n_hist_qb));
        bool need_any_fft = false;
        for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
            if (!qb_any_touched[static_cast<std::size_t>(cb)]) continue;
            const std::int64_t kq_c = bph_use_const_slots
                ? bph_cslot_kq[static_cast<std::size_t>(cb)]
                : kq_max_vec[static_cast<std::size_t>(comp_to_qb[static_cast<std::size_t>(cb)])];
            if (kq_c > kPdfDirectKernMaxHalfWidth) {
                need_any_fft = true;
                break;
            }
        }
        std::vector<double> dir_locals(
            static_cast<std::size_t>(fft_threads) * static_cast<std::size_t>(n_fine), 0.0
        );
        std::vector<std::complex<double>> spec_sum_locals;
        std::vector<std::uint8_t> tid_used_fft(static_cast<std::size_t>(fft_threads), 0);
        if (need_any_fft) {
            spec_sum_locals.assign(
                static_cast<std::size_t>(fft_threads) * n_spec,
                std::complex<double>(0.0, 0.0)
            );
        }
        const double* h_tot_ptr = ws_h_tot.data();
        double* dir_loc_ptr = dir_locals.data();
        std::complex<double>* spec_sum_ptr = need_any_fft ? spec_sum_locals.data() : nullptr;
        const std::complex<double>* spec_k_ptr = spec_k_all.data();
        std::uint8_t* tid_fft_ptr = tid_used_fft.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(fft_threads) if(fft_threads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* d_loc = dir_loc_ptr + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n_fine);
            std::complex<double>* spec_loc = need_any_fft ? (spec_sum_ptr + static_cast<std::size_t>(tid) * n_spec) : nullptr;
            std::vector<std::complex<double>> spec_h;
            if (need_any_fft) spec_h.resize(n_spec);

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t cb = 0; cb < n_hist_qb; ++cb) {
                if (!qb_any_touched[static_cast<std::size_t>(cb)]) continue;
                const double* hq = h_tot_ptr + cb * n_fine;
                std::int64_t nz_lo = -1, nz_hi = 0;
                for (std::int64_t b = b_bph_lo; b < b_bph_hi; ++b) {
                    if (hq[b] != 0.0) {
                        if (nz_lo < 0) nz_lo = b;
                        nz_hi = b + 1;
                    }
                }
                if (nz_lo < 0) continue;

                const std::int64_t kq = bph_use_const_slots
                    ? bph_cslot_kq[static_cast<std::size_t>(cb)]
                    : kq_max_vec[static_cast<std::size_t>(comp_to_qb[static_cast<std::size_t>(cb)])];
                if (kq <= kPdfDirectKernMaxHalfWidth) {
                    const double* kp = bph_use_const_slots
                        ? (bph_cslot_kflat.data() + bph_cslot_koff[static_cast<std::size_t>(cb)])
                        : (kern_sym_flat.data() + kern_offs[static_cast<std::size_t>(comp_to_qb[static_cast<std::size_t>(cb)])]);
                    apply_pdf_stream_kern_direct(
                        hq, nz_lo, nz_hi, n_fine, kq, kp, d_loc
                    );
                } else {
                    tid_fft_ptr[tid] = 1;
                    const std::complex<double>* spec_k = bph_use_const_slots
                        ? (bph_cslot_spec.data() + static_cast<std::size_t>(cb) * n_spec)
                        : (spec_k_ptr + static_cast<std::size_t>(comp_to_qb[static_cast<std::size_t>(cb)]) * n_spec);
                    pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_fine), n_fft, spec_h.data());
                    for (std::size_t s = 0; s < n_spec; ++s) {
                        spec_loc[s] += spec_h[s] * spec_k[s];
                    }
                }
            }
        }

        double* dst = out_acc.data();
        std::fill_n(dst, static_cast<std::size_t>(n_fine), 0.0);
        for (int t = 0; t < fft_threads; ++t) {
            const double* dl = dir_locals.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_fine);
            for (std::int64_t b = 0; b < n_fine; ++b) {
                dst[b] += dl[b];
            }
        }
        bool any_fft_used = false;
        for (int t = 0; t < fft_threads; ++t) {
            if (tid_used_fft[static_cast<std::size_t>(t)]) { any_fft_used = true; break; }
        }
        if (any_fft_used) {
            for (int t = 1; t < fft_threads; ++t) {
                if (!tid_used_fft[static_cast<std::size_t>(t)]) continue;
                const std::complex<double>* sl = spec_sum_locals.data() + static_cast<std::size_t>(t) * n_spec;
                for (std::size_t s = 0; s < n_spec; ++s) {
                    spec_sum_locals[s] += sl[s];
                }
            }
            std::vector<double> conv_buf(n_fft);
            pocketfft::irfft_1d(spec_sum_locals.data(), n_fft, conv_buf.data());
            for (std::int64_t b = 0; b < n_fine; ++b) {
                dst[b] += conv_buf[static_cast<std::size_t>(b)];
            }
        }
        const double inv_denom = 1.0 / denom_bb;
        for (std::int64_t b = 0; b < n_fine; ++b) {
            dst[b] *= inv_denom;
        }
        }
    }

    return out_acc;
}

struct SpecKPlanData {
    std::vector<std::complex<double>> spec_k_all;
    std::vector<double> kern_flat;
    std::size_t kern_stride = 0;
};

static std::shared_ptr<const SpecKPlanData> get_or_build_spec_k_plan(
    std::int64_t n_sb_e,
    std::int64_t n_f_e,
    std::int64_t pad_e_pre,
    std::size_t n_fft_e_pre,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e
) {
    struct SpecKEntry {
        std::int64_t n_sb = 0;
        std::int64_t n_f = 0;
        std::int64_t pad = 0;
        std::size_t n_fft = 0;
        double sig_min = 0.0;
        double sig_max = 0.0;
        double dr_f = 0.0;
        std::shared_ptr<const SpecKPlanData> plan;
    };
    static std::mutex s_sk_mtx;
    static SpecKEntry s_sk_cache;
    const std::size_t n_spec_e_pre = n_fft_e_pre / 2 + 1;
    {
        std::lock_guard<std::mutex> lk(s_sk_mtx);
        if (s_sk_cache.plan &&
            s_sk_cache.n_sb == n_sb_e && s_sk_cache.n_f == n_f_e && s_sk_cache.pad == pad_e_pre &&
            s_sk_cache.n_fft == n_fft_e_pre && s_sk_cache.sig_min == sig_min_e &&
            s_sk_cache.sig_max == sig_max_e && s_sk_cache.dr_f == dr_f_e &&
            s_sk_cache.plan->spec_k_all.size() == static_cast<std::size_t>(n_sb_e) * n_spec_e_pre) {
            return s_sk_cache.plan;
        }
    }
    const std::size_t kern_len_pre = static_cast<std::size_t>(2 * pad_e_pre + 1);
    auto plan = std::make_shared<SpecKPlanData>();
    plan->spec_k_all.resize(static_cast<std::size_t>(n_sb_e) * n_spec_e_pre);
    plan->kern_stride = kern_len_pre;
    plan->kern_flat.resize(static_cast<std::size_t>(n_sb_e) * kern_len_pre);
    for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
        const double sig_node = (n_sb_e == 1)
            ? sig_min_e
            : (sig_min_e + (sig_max_e - sig_min_e) * static_cast<double>(qb) / static_cast<double>(n_sb_e - 1));
        const double inv_sig = 1.0 / sig_node;
        double* kern_tmp = plan->kern_flat.data() + static_cast<std::size_t>(qb) * kern_len_pre;
        double ksum = 0.0;
        for (std::int64_t j = 0; j < static_cast<std::int64_t>(kern_len_pre); ++j) {
            const double xk = static_cast<double>(j - pad_e_pre) * dr_f_e;
            const double u = xk * inv_sig;
            const double kv = std::exp(-0.5 * u * u);
            kern_tmp[static_cast<std::size_t>(j)] = kv;
            ksum += kv;
        }
        const double inv_knorm = 1.0 / (ksum * dr_f_e);
        for (std::size_t j = 0; j < kern_len_pre; ++j) {
            kern_tmp[j] *= inv_knorm;
        }
        pocketfft::rfft_1d(kern_tmp, kern_len_pre, n_fft_e_pre,
                           plan->spec_k_all.data() + static_cast<std::size_t>(qb) * n_spec_e_pre);
    }
    std::shared_ptr<const SpecKPlanData> res = plan;
    {
        std::lock_guard<std::mutex> lk(s_sk_mtx);
        s_sk_cache.n_sb = n_sb_e;
        s_sk_cache.n_f = n_f_e;
        s_sk_cache.pad = pad_e_pre;
        s_sk_cache.n_fft = n_fft_e_pre;
        s_sk_cache.sig_min = sig_min_e;
        s_sk_cache.sig_max = sig_max_e;
        s_sk_cache.dr_f = dr_f_e;
        s_sk_cache.plan = res;
    }
    return res;
}

static std::shared_ptr<const std::vector<std::complex<double>>> get_or_build_spec_k_all(
    std::int64_t n_sb_e,
    std::int64_t n_f_e,
    std::int64_t pad_e_pre,
    std::size_t n_fft_e_pre,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e
) {
    auto plan = get_or_build_spec_k_plan(
        n_sb_e, n_f_e, pad_e_pre, n_fft_e_pre, sig_min_e, sig_max_e, dr_f_e
    );
    return std::shared_ptr<const std::vector<std::complex<double>>>(plan, &plan->spec_k_all);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> bin_raw_pairs_and_convolve_native(
    const NbArray1DConst<double>& r_pairs,
    const NbArray1DConst<double>& sig_pairs,
    const NbArray1DConst<double>& w_pairs,
    const NbArray1DConst<double>& r_sorted,
    double denom_bb,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e,
    std::int64_t n_sb_e,
    std::int64_t n_f_e
) {
    check_ptr_1d(r_pairs, "r_pairs");
    check_ptr_1d(sig_pairs, "sig_pairs");
    check_ptr_1d(w_pairs, "w_pairs");
    check_ptr_1d(r_sorted, "r_sorted");

    const std::int64_t n_pr = static_cast<std::int64_t>(r_pairs.shape(0));
    const std::int64_t n_pts = static_cast<std::int64_t>(r_sorted.shape(0));
    if (static_cast<std::int64_t>(sig_pairs.shape(0)) != n_pr ||
        static_cast<std::int64_t>(w_pairs.shape(0)) != n_pr ||
        n_sb_e < 1 || n_f_e < 2 || dr_f_e <= 0.0) {
        throw std::invalid_argument("bin_raw_pairs_and_convolve_native invalid arguments");
    }

    auto out_acc = make_numpy_1d<double>(static_cast<std::size_t>(n_pts));
    if (n_pr == 0 || n_pts == 0) {
        return out_acc;
    }

    {
        nb::gil_scoped_release release;
        const double* rp = r_pairs.data();
        const double* sp = sig_pairs.data();
        const double* wp = w_pairs.data();
        const double* r_pts = r_sorted.data();
        const double inv_denom = 1.0 / denom_bb;
        const double inv_dr = 1.0 / dr_f_e;
        const double inv_ds_e = (n_sb_e > 1) ? (static_cast<double>(n_sb_e - 1) / std::max(sig_max_e - sig_min_e, 1e-12)) : 0.0;

        const std::size_t hist_sz = static_cast<std::size_t>(n_sb_e) * static_cast<std::size_t>(n_f_e);
        const std::int64_t pad_e_pre = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e_pre = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e_pre + 1));

        std::shared_ptr<const std::vector<std::complex<double>>> spec_k_all = get_or_build_spec_k_all(
            n_sb_e, n_f_e, pad_e_pre, n_fft_e_pre, sig_min_e, sig_max_e, dr_f_e
        );
        const int nthreads = (n_pr >= 1024) ? clamp_threads() : 1;
        thread_local std::vector<std::vector<double>> ws_h_locals;
        thread_local std::vector<double> ws_h_tot;
        if (static_cast<int>(ws_h_locals.size()) < nthreads) {
            ws_h_locals.resize(static_cast<std::size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            auto& hv = ws_h_locals[static_cast<std::size_t>(t)];
            if (hv.size() < hist_sz) hv.resize(hist_sz, 0.0);
        }
        if (ws_h_tot.size() < hist_sz) ws_h_tot.resize(hist_sz, 0.0);
        std::vector<std::vector<std::uint8_t>> qb_touched_locals(
            static_cast<std::size_t>(nthreads),
            std::vector<std::uint8_t>(static_cast<std::size_t>(n_sb_e), 0)
        );
        std::vector<double>* h_vecs_ptr = ws_h_locals.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* h_loc = h_vecs_ptr[static_cast<std::size_t>(tid)].data();
            std::fill_n(h_loc, hist_sz, 0.0);
            std::uint8_t* qt = qb_touched_locals[static_cast<std::size_t>(tid)].data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t s = 0; s < n_pr; ++s) {
                const double w = wp[s] * inv_denom;
                if (w == 0.0) continue;
                const double fr = rp[s] * inv_dr;
                if (fr < 0.0) continue;
                const std::int64_t b0 = static_cast<std::int64_t>(fr);
                if (b0 < 0 || b0 + 1 >= n_f_e) continue;
                const double wb1 = fr - static_cast<double>(b0);
                const double wb0 = 1.0 - wb1;
                if (n_sb_e <= 1) {
                    h_loc[b0] += w * wb0;
                    h_loc[b0 + 1] += w * wb1;
                    qt[0] = 1;
                } else {
                    const double fs = (sp[s] - sig_min_e) * inv_ds_e;
                    std::int64_t q0;
                    double wq1;
                    if (fs <= 0.0) {
                        q0 = 0;
                        wq1 = 0.0;
                    } else if (fs >= static_cast<double>(n_sb_e - 1)) {
                        q0 = n_sb_e - 2;
                        wq1 = 1.0;
                    } else {
                        q0 = static_cast<std::int64_t>(fs);
                        wq1 = fs - static_cast<double>(q0);
                    }
                    const double wq0 = 1.0 - wq1;
                    double* row0 = h_loc + q0 * n_f_e;
                    double* row1 = row0 + n_f_e;
                    row0[b0] += w * wq0 * wb0;
                    row0[b0 + 1] += w * wq0 * wb1;
                    row1[b0] += w * wq1 * wb0;
                    row1[b0 + 1] += w * wq1 * wb1;
                    qt[static_cast<std::size_t>(q0)] = 1;
                    qt[static_cast<std::size_t>(q0 + 1)] = 1;
                }
            }
        }

        std::vector<std::uint8_t> qb_any_touched(static_cast<std::size_t>(n_sb_e), 0);
        for (int t = 0; t < nthreads; ++t) {
            const std::uint8_t* qt = qb_touched_locals[static_cast<std::size_t>(t)].data();
            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                qb_any_touched[static_cast<std::size_t>(qb)] |= qt[static_cast<std::size_t>(qb)];
            }
        }

        for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
            if (!qb_any_touched[static_cast<std::size_t>(qb)]) continue;
            const std::size_t off = static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
            double* ht = ws_h_tot.data() + off;
            std::fill_n(ht, static_cast<std::size_t>(n_f_e), 0.0);
            for (int t = 0; t < nthreads; ++t) {
                if (!qb_touched_locals[static_cast<std::size_t>(t)][static_cast<std::size_t>(qb)]) continue;
                const double* hl = ws_h_locals[static_cast<std::size_t>(t)].data() + off;
                for (std::int64_t b = 0; b < n_f_e; ++b) {
                    ht[b] += hl[b];
                }
            }
        }

        const std::int64_t pad_e = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e + 1));
        const std::size_t n_spec_e = n_fft_e / 2 + 1;

        const int fft_threads = std::min<int>(clamp_threads(), static_cast<int>(n_sb_e));
        std::vector<std::complex<double>> spec_sum_locals(
            static_cast<std::size_t>(fft_threads) * n_spec_e,
            std::complex<double>(0.0, 0.0)
        );
        const double* h_tot_ptr = ws_h_tot.data();
        std::complex<double>* spec_sum_ptr = spec_sum_locals.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(fft_threads) if(fft_threads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::complex<double>* spec_loc = spec_sum_ptr + static_cast<std::size_t>(tid) * n_spec_e;
            std::vector<std::complex<double>> spec_h(n_spec_e);

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                if (!qb_any_touched[static_cast<std::size_t>(qb)]) continue;
                const double* hq = h_tot_ptr + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                bool any_nz = false;
                for (std::int64_t b = 0; b < n_f_e; ++b) {
                    if (hq[b] != 0.0) {
                        any_nz = true;
                        break;
                    }
                }
                if (!any_nz) continue;

                const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                for (std::size_t s = 0; s < n_spec_e; ++s) {
                    spec_loc[s] += spec_h[s] * spec_k_qb[s];
                }
            }
        }

        for (int t = 1; t < fft_threads; ++t) {
            const std::complex<double>* sl = spec_sum_locals.data() + static_cast<std::size_t>(t) * n_spec_e;
            for (std::size_t s = 0; s < n_spec_e; ++s) {
                spec_sum_locals[s] += sl[s];
            }
        }
        std::vector<double> conv_buf(n_fft_e);
        pocketfft::irfft_1d(spec_sum_locals.data(), n_fft_e, conv_buf.data());
        const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);

        // Linear interpolation of conv_tot on [0, dr_f_e, ..., (n_f_e-1)*dr_f_e] onto r_sorted
        const double r_fine_max = static_cast<double>(n_f_e - 1) * dr_f_e;
        double* dst = out_acc.data();
        for (std::int64_t k = 0; k < n_pts; ++k) {
            const double rv = r_pts[k];
            if (rv < 0.0 || rv > r_fine_max) {
                dst[k] = 0.0;
                continue;
            }
            const double fr = rv * inv_dr;
            std::int64_t b0 = static_cast<std::int64_t>(fr);
            if (b0 >= n_f_e - 1) {
                dst[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
            } else {
                const double alpha = fr - static_cast<double>(b0);
                const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                dst[k] = y0 + alpha * (y1 - y0);
            }
        }
    }

    return out_acc;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> bin_raw_pairs_site_const_native(
    const NbArray1DConst<double>& r_pairs,
    const NbArray1DConst<std::int64_t>& si_pairs,
    const NbArray1DConst<std::int64_t>& sj_pairs,
    const NbArray1DConst<double>& w_pairs,
    const NbArray1DConst<double>& r_sorted,
    const NbArray2DConst<double>& sig_lut,
    double denom_bb,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e,
    std::int64_t n_sb_e,
    std::int64_t n_f_e
) {
    check_ptr_1d(r_pairs, "r_pairs");
    check_ptr_1d(si_pairs, "si_pairs");
    check_ptr_1d(sj_pairs, "sj_pairs");
    check_ptr_1d(w_pairs, "w_pairs");
    check_ptr_1d(r_sorted, "r_sorted");
    check_ptr_2d(sig_lut, "sig_lut");

    const std::int64_t n_pr = static_cast<std::int64_t>(r_pairs.shape(0));
    const std::int64_t n_pts = static_cast<std::int64_t>(r_sorted.shape(0));
    const std::size_t n_sites = sig_lut.shape(0);
    if (static_cast<std::int64_t>(si_pairs.shape(0)) != n_pr ||
        static_cast<std::int64_t>(sj_pairs.shape(0)) != n_pr ||
        static_cast<std::int64_t>(w_pairs.shape(0)) != n_pr ||
        sig_lut.shape(1) != n_sites || n_sites == 0 ||
        n_sb_e < 1 || n_f_e < 2 || dr_f_e <= 0.0) {
        throw std::invalid_argument("bin_raw_pairs_site_const_native invalid arguments");
    }

    auto out_acc = make_numpy_1d<double>(static_cast<std::size_t>(n_pts));
    if (n_pr == 0 || n_pts == 0) {
        return out_acc;
    }

    {
        nb::gil_scoped_release release;
        const double* rp = r_pairs.data();
        const std::int64_t* sip = si_pairs.data();
        const std::int64_t* sjp = sj_pairs.data();
        const double* wp = w_pairs.data();
        const double* r_pts = r_sorted.data();
        const double* slut = sig_lut.data();
        const double inv_denom = 1.0 / denom_bb;
        const double inv_dr = 1.0 / dr_f_e;
        const double inv_ds_e = (n_sb_e > 1) ? (static_cast<double>(n_sb_e - 1) / std::max(sig_max_e - sig_min_e, 1e-12)) : 0.0;

        const std::size_t n_s2 = n_sites * n_sites;
        std::vector<std::int64_t> q0_lut(n_s2, 0);
        std::vector<double> wq0_lut(n_s2, 1.0);
        std::vector<double> wq1_lut(n_s2, 0.0);
        if (n_sb_e > 1) {
            for (std::size_t k = 0; k < n_s2; ++k) {
                const double fs = (slut[k] - sig_min_e) * inv_ds_e;
                std::int64_t q0;
                double wq1;
                if (fs <= 0.0) { q0 = 0; wq1 = 0.0; }
                else if (fs >= static_cast<double>(n_sb_e - 1)) { q0 = n_sb_e - 2; wq1 = 1.0; }
                else { q0 = static_cast<std::int64_t>(fs); wq1 = fs - static_cast<double>(q0); }
                q0_lut[k] = q0;
                wq1_lut[k] = wq1;
                wq0_lut[k] = 1.0 - wq1;
            }
        }
        const std::int64_t* q0_p = q0_lut.data();
        const double* wq0_p = wq0_lut.data();
        const double* wq1_p = wq1_lut.data();

        const std::size_t hist_sz = static_cast<std::size_t>(n_sb_e) * static_cast<std::size_t>(n_f_e);
        const std::int64_t pad_e = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e + 1));
        const std::size_t n_spec_e = n_fft_e / 2 + 1;

        auto spec_k_plan = get_or_build_spec_k_plan(
            n_sb_e, n_f_e, pad_e, n_fft_e, sig_min_e, sig_max_e, dr_f_e
        );
        const std::vector<std::complex<double>>& spec_k_all_vec = spec_k_plan->spec_k_all;
        const std::vector<double>& kern_flat_vec = spec_k_plan->kern_flat;
        const std::size_t kern_stride = spec_k_plan->kern_stride;
        double r_max_pr = 0.0;
        for (std::int64_t s = 0; s < n_pr; ++s) {
            if (rp[s] > r_max_pr) r_max_pr = rp[s];
        }
        const std::int64_t b_pr_hi = std::min<std::int64_t>(
            n_f_e,
            std::max<std::int64_t>(2, static_cast<std::int64_t>(std::ceil(r_max_pr * inv_dr)) + 3)
        );
        const int nthreads = (n_pr >= 1024) ? clamp_threads() : 1;
        thread_local std::vector<std::vector<double>> ws_h_locals;
        thread_local std::vector<double> ws_h_tot;
        if (static_cast<int>(ws_h_locals.size()) < nthreads) {
            ws_h_locals.resize(static_cast<std::size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            auto& hv = ws_h_locals[static_cast<std::size_t>(t)];
            if (hv.size() < hist_sz) hv.resize(hist_sz, 0.0);
        }
        if (ws_h_tot.size() < hist_sz) ws_h_tot.resize(hist_sz, 0.0);
        std::vector<std::vector<std::uint8_t>> qb_touched_locals(
            static_cast<std::size_t>(nthreads),
            std::vector<std::uint8_t>(static_cast<std::size_t>(n_sb_e), 0)
        );
        std::vector<double>* h_vecs_ptr = ws_h_locals.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* h_loc = h_vecs_ptr[static_cast<std::size_t>(tid)].data();
            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                std::fill_n(h_loc + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e), static_cast<std::size_t>(b_pr_hi), 0.0);
            }
            std::uint8_t* qt = qb_touched_locals[static_cast<std::size_t>(tid)].data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t s = 0; s < n_pr; ++s) {
                const double w = wp[s] * inv_denom;
                if (w == 0.0) continue;
                const double fr = rp[s] * inv_dr;
                if (fr < 0.0) continue;
                const std::int64_t b0 = static_cast<std::int64_t>(fr);
                if (b0 < 0 || b0 + 1 >= n_f_e) continue;
                const double wb1 = fr - static_cast<double>(b0);
                const double wb0 = 1.0 - wb1;
                if (n_sb_e <= 1) {
                    h_loc[b0] += w * wb0;
                    h_loc[b0 + 1] += w * wb1;
                    qt[0] = 1;
                } else {
                    const std::size_t idx_l = static_cast<std::size_t>(sip[s]) * n_sites + static_cast<std::size_t>(sjp[s]);
                    const std::int64_t q0 = q0_p[idx_l];
                    const double wq0 = wq0_p[idx_l];
                    const double wq1 = wq1_p[idx_l];
                    double* row0 = h_loc + q0 * n_f_e;
                    double* row1 = row0 + n_f_e;
                    row0[b0] += w * wq0 * wb0;
                    row0[b0 + 1] += w * wq0 * wb1;
                    row1[b0] += w * wq1 * wb0;
                    row1[b0 + 1] += w * wq1 * wb1;
                    qt[static_cast<std::size_t>(q0)] = 1;
                    qt[static_cast<std::size_t>(q0 + 1)] = 1;
                }
            }
        }

        std::vector<std::uint8_t> qb_any_touched(static_cast<std::size_t>(n_sb_e), 0);
        for (int t = 0; t < nthreads; ++t) {
            const std::uint8_t* qt = qb_touched_locals[static_cast<std::size_t>(t)].data();
            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                qb_any_touched[static_cast<std::size_t>(qb)] |= qt[static_cast<std::size_t>(qb)];
            }
        }

        for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
            if (!qb_any_touched[static_cast<std::size_t>(qb)]) continue;
            const std::size_t off = static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
            double* ht = ws_h_tot.data() + off;
            std::fill_n(ht, static_cast<std::size_t>(n_f_e), 0.0);
            for (int t = 0; t < nthreads; ++t) {
                if (!qb_touched_locals[static_cast<std::size_t>(t)][static_cast<std::size_t>(qb)]) continue;
                const double* hl = ws_h_locals[static_cast<std::size_t>(t)].data() + off;
                for (std::int64_t b = 0; b < b_pr_hi; ++b) {
                    ht[b] += hl[b];
                }
            }
        }

        const double* h_tot_ptr = ws_h_tot.data();
        const double r_fine_max = static_cast<double>(n_f_e - 1) * dr_f_e;
        double* dst = out_acc.data();
        if (pad_e <= kPdfDirectKernMaxHalfWidth) {
            const int fft_threads = std::min<int>(clamp_threads(), static_cast<int>(n_sb_e));
            std::vector<double> dir_locals(
                static_cast<std::size_t>(fft_threads) * static_cast<std::size_t>(n_f_e), 0.0
            );
            double* dir_loc_ptr = dir_locals.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(fft_threads) if(fft_threads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double* d_loc = dir_loc_ptr + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n_f_e);
#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
                for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                    if (!qb_any_touched[static_cast<std::size_t>(qb)]) continue;
                    const double* hq = h_tot_ptr + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                    std::int64_t nz_lo = -1, nz_hi = 0;
                    for (std::int64_t b = 0; b < b_pr_hi; ++b) {
                        if (hq[b] != 0.0) { nz_lo = b; break; }
                    }
                    if (nz_lo < 0) continue;
                    for (std::int64_t b = b_pr_hi; b-- > nz_lo;) {
                        if (hq[b] != 0.0) { nz_hi = b + 1; break; }
                    }
                    const double* kp = kern_flat_vec.data() + static_cast<std::size_t>(qb) * kern_stride;
                    apply_pdf_stream_kern_direct(hq, nz_lo, nz_hi, n_f_e, pad_e, kp, d_loc);
                }
            }
            const std::int64_t conv_hi = std::min<std::int64_t>(n_f_e, b_pr_hi + pad_e + 1);
            std::vector<double> conv_sum(static_cast<std::size_t>(n_f_e), 0.0);
            for (int t = 0; t < fft_threads; ++t) {
                const double* dl = dir_loc_ptr + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_f_e);
                for (std::int64_t b = 0; b < conv_hi; ++b) {
                    conv_sum[static_cast<std::size_t>(b)] += dl[b];
                }
            }
            const double* conv_tot = conv_sum.data();
            for (std::int64_t k = 0; k < n_pts; ++k) {
                const double rv = r_pts[k];
                if (rv < 0.0 || rv > r_fine_max) {
                    dst[k] = 0.0;
                    continue;
                }
                const double fr = rv * inv_dr;
                std::int64_t b0 = static_cast<std::int64_t>(fr);
                if (b0 >= n_f_e - 1) {
                    dst[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                } else {
                    const double alpha = fr - static_cast<double>(b0);
                    const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                    const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                    dst[k] = y0 + alpha * (y1 - y0);
                }
            }
        } else {
            const int fft_threads = std::min<int>(clamp_threads(), static_cast<int>(n_sb_e));
            std::vector<std::complex<double>> spec_sum_locals(
                static_cast<std::size_t>(fft_threads) * n_spec_e,
                std::complex<double>(0.0, 0.0)
            );
            std::complex<double>* spec_sum_ptr = spec_sum_locals.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(fft_threads) if(fft_threads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                std::complex<double>* spec_loc = spec_sum_ptr + static_cast<std::size_t>(tid) * n_spec_e;
                std::vector<std::complex<double>> spec_h(n_spec_e);

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
                for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                    if (!qb_any_touched[static_cast<std::size_t>(qb)]) continue;
                    const double* hq = h_tot_ptr + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                    bool any_nz = false;
                    for (std::int64_t b = 0; b < b_pr_hi; ++b) {
                        if (hq[b] != 0.0) { any_nz = true; break; }
                    }
                    if (!any_nz) continue;

                    const std::complex<double>* spec_k_qb = spec_k_all_vec.data() + static_cast<std::size_t>(qb) * n_spec_e;
                    pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                    for (std::size_t s = 0; s < n_spec_e; ++s) {
                        spec_loc[s] += spec_h[s] * spec_k_qb[s];
                    }
                }
            }

            for (int t = 1; t < fft_threads; ++t) {
                const std::complex<double>* sl = spec_sum_locals.data() + static_cast<std::size_t>(t) * n_spec_e;
                for (std::size_t s = 0; s < n_spec_e; ++s) {
                    spec_sum_locals[s] += sl[s];
                }
            }
            std::vector<double> conv_buf(n_fft_e);
            pocketfft::irfft_1d(spec_sum_locals.data(), n_fft_e, conv_buf.data());
            const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);
            for (std::int64_t k = 0; k < n_pts; ++k) {
                const double rv = r_pts[k];
                if (rv < 0.0 || rv > r_fine_max) {
                    dst[k] = 0.0;
                    continue;
                }
                const double fr = rv * inv_dr;
                std::int64_t b0 = static_cast<std::int64_t>(fr);
                if (b0 >= n_f_e - 1) {
                    dst[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                } else {
                    const double alpha = fr - static_cast<double>(b0);
                    const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                    const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                    dst[k] = y0 + alpha * (y1 - y0);
                }
            }
        }
    }

    return out_acc;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> compute_pdf_sigma_native(
    const NbArray1DConst<double>& r_ij_arr,
    const NbArray1DConst<std::int64_t>& si_arr,
    const NbArray1DConst<std::int64_t>& sj_arr,
    const NbArray1DConst<std::uint8_t>& eq0_arr,
    const NbArray2DConst<double>& v_mat_arr,
    double r_lo,
    double inv_du,
    double eight_pi2,
    double two_sqrt_2ln2,
    double min_beq,
    const NbArray2DConst<std::uint8_t>& rule_m1_arr,
    const NbArray2DConst<std::uint8_t>& rule_m2_arr,
    const NbArray1DConst<std::uint8_t>& rule_only_eq0_arr,
    const NbArray1DConst<std::uint8_t>& rule_is_x_arr,
    const NbArray1DConst<double>& rule_const_arr,
    const NbArray2DConst<double>& rule_luts_arr,
    const NbArray1DConst<double>& rule_r_lo_arr,
    const NbArray1DConst<double>& rule_inv_du_arr
) {
    const std::size_t n_pairs = r_ij_arr.shape(0);
    const std::size_t n_sites = v_mat_arr.shape(0);
    const std::size_t n_grid = v_mat_arr.shape(1);
    const std::size_t n_rules = rule_only_eq0_arr.shape(0);
    const std::size_t n_pr_grid = rule_luts_arr.shape(1);
    if (si_arr.shape(0) != n_pairs || sj_arr.shape(0) != n_pairs || eq0_arr.shape(0) != n_pairs || n_grid == 0) {
        throw std::invalid_argument("compute_pdf_sigma_native shape mismatch");
    }
    if (n_rules > 0) {
        if (rule_m1_arr.shape(0) != n_rules || rule_m1_arr.shape(1) != n_sites ||
            rule_m2_arr.shape(0) != n_rules || rule_m2_arr.shape(1) != n_sites ||
            rule_is_x_arr.shape(0) != n_rules || rule_const_arr.shape(0) != n_rules ||
            rule_luts_arr.shape(0) != n_rules || rule_r_lo_arr.shape(0) != n_rules ||
            rule_inv_du_arr.shape(0) != n_rules) {
            throw std::invalid_argument("compute_pdf_sigma_native rule shape mismatch");
        }
    }

    auto out_sig = make_numpy_1d<double>(n_pairs);
    if (n_pairs == 0) return out_sig;

    {
        nb::gil_scoped_release release;
        const double* r_p = r_ij_arr.data();
        const std::int64_t* si_p = si_arr.data();
        const std::int64_t* sj_p = sj_arr.data();
        const std::uint8_t* eq0_p = eq0_arr.data();
        const double* v_mat = v_mat_arr.data();
        double* dst = out_sig.data();

        const std::uint8_t* m1_base = n_rules > 0 ? rule_m1_arr.data() : nullptr;
        const std::uint8_t* m2_base = n_rules > 0 ? rule_m2_arr.data() : nullptr;
        const std::uint8_t* r_eq0 = n_rules > 0 ? rule_only_eq0_arr.data() : nullptr;
        const std::uint8_t* r_isx = n_rules > 0 ? rule_is_x_arr.data() : nullptr;
        const double* r_cst = n_rules > 0 ? rule_const_arr.data() : nullptr;
        const double* r_luts = n_rules > 0 ? rule_luts_arr.data() : nullptr;
        const double* r_rlo = n_rules > 0 ? rule_r_lo_arr.data() : nullptr;
        const double* r_idu = n_rules > 0 ? rule_inv_du_arr.data() : nullptr;
        const double inv_8pi2 = 1.0 / eight_pi2;
        const double inv_2s2l2 = 1.0 / two_sqrt_2ln2;
        const double max_pos = static_cast<double>(n_grid - 1);
        const std::size_t max_k = (n_grid >= 2) ? (n_grid - 2) : 0;
        const double max_pos_pr = (n_pr_grid >= 1) ? static_cast<double>(n_pr_grid - 1) : 0.0;
        const std::size_t max_kr_pr = (n_pr_grid >= 2) ? (n_pr_grid - 2) : 0;

        if (n_grid <= 1 && n_rules == 0 && n_sites <= 128) {
            std::vector<double> sig_lut(n_sites * n_sites);
            for (std::size_t s1 = 0; s1 < n_sites; ++s1) {
                const double b1 = v_mat[s1 * n_grid];
                for (std::size_t s2 = 0; s2 < n_sites; ++s2) {
                    sig_lut[s1 * n_sites + s2] = std::sqrt(std::max(b1 + v_mat[s2 * n_grid], min_beq) * inv_8pi2);
                }
            }
            const double* sl_p = sig_lut.data();
#ifdef _OPENMP
            const int nthreads_lut = (n_pairs >= 16384) ? clamp_threads() : 1;
#pragma omp parallel for schedule(static) num_threads(nthreads_lut) if(n_pairs >= 16384 && nthreads_lut > 1)
#endif
            for (std::ptrdiff_t p = 0; p < static_cast<std::ptrdiff_t>(n_pairs); ++p) {
                const std::size_t pu = static_cast<std::size_t>(p);
                dst[pu] = sl_p[static_cast<std::size_t>(si_p[pu]) * n_sites + static_cast<std::size_t>(sj_p[pu])];
            }
        } else {
#ifdef _OPENMP
        const int nthreads = (n_pairs >= 4096) ? clamp_threads() : 1;
#pragma omp parallel for schedule(static) num_threads(nthreads) if(n_pairs >= 4096 && nthreads > 1)
#endif
        for (std::ptrdiff_t p = 0; p < static_cast<std::ptrdiff_t>(n_pairs); ++p) {
            const std::size_t pu = static_cast<std::size_t>(p);
            const double r = r_p[pu];
            const std::size_t s1 = static_cast<std::size_t>(si_p[pu]);
            const std::size_t s2 = static_cast<std::size_t>(sj_p[pu]);
            double b1, b2;
            if (n_grid <= 1) {
                b1 = v_mat[s1 * n_grid];
                b2 = v_mat[s2 * n_grid];
            } else {
                const double pos = std::clamp((r - r_lo) * inv_du, 0.0, max_pos);
                const std::size_t k = std::min(static_cast<std::size_t>(pos), max_k);
                const double t = pos - static_cast<double>(k);
                const double* row1 = v_mat + s1 * n_grid;
                const double* row2 = v_mat + s2 * n_grid;
                b1 = row1[k] + t * (row1[k + 1] - row1[k]);
                b2 = row2[k] + t * (row2[k + 1] - row2[k]);
            }
            double sig = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
            if (n_rules > 0) {
                const std::uint8_t is_eq0 = eq0_p[pu];
                for (std::size_t rl = 0; rl < n_rules; ++rl) {
                    if (r_eq0[rl] && !is_eq0) continue;
                    const std::uint8_t* m1 = m1_base + rl * n_sites;
                    const std::uint8_t* m2 = m2_base + rl * n_sites;
                    if (!((m1[s1] && m2[s2]) || (m2[s1] && m1[s2]))) continue;
                    if (r_isx[rl]) {
                        double fw;
                        if (n_pr_grid <= 1) {
                            fw = r_luts[rl * n_pr_grid];
                        } else {
                            const double pos_r = std::clamp((r - r_rlo[rl]) * r_idu[rl], 0.0, max_pos_pr);
                            const std::size_t kr = std::min(static_cast<std::size_t>(pos_r), max_kr_pr);
                            const double tr = pos_r - static_cast<double>(kr);
                            const double* lut = r_luts + rl * n_pr_grid;
                            fw = lut[kr] + tr * (lut[kr + 1] - lut[kr]);
                        }
                        sig = std::max(1e-5, fw * inv_2s2l2);
                    } else {
                        sig = std::max(1e-5, r_cst[rl] * inv_2s2l2);
                    }
                }
            }
            dst[pu] = sig;
        }
        }
    }
    return out_sig;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> eval_pdf_site_fd_cols_native(
    const NbArray2DConst<double>& xyz_base,
    const NbArray2DConst<double>& L_chol,
    const NbArray1DConst<double>& b_vec,
    const NbArray1DConst<std::int64_t>& sidx_vec,
    const NbArray1DConst<std::int64_t>& op_vec,
    const NbArray2DConst<double>& all_sh,
    const NbArray1DConst<bool>& is_zero_sh,
    double r2_max,
    const NbArray1DConst<double>& r_ij_m,
    const NbArray1DConst<double>& sigma_ij_m,
    const NbArray1DConst<double>& w_bb_m,
    const NbArray1DConst<std::int64_t>& si_m,
    const NbArray1DConst<std::int64_t>& sj_m,
    std::int64_t partial_mode,
    const NbArray1DConst<std::uint8_t>& p_m1,
    const NbArray1DConst<std::uint8_t>& p_m2,
    const NbArray2DConst<double>& v_mat_arr,
    double r_lo,
    double inv_du,
    double eight_pi2,
    double two_sqrt_2ln2,
    double min_beq,
    const NbArray2DConst<std::uint8_t>& rule_m1_arr,
    const NbArray2DConst<std::uint8_t>& rule_m2_arr,
    const NbArray1DConst<std::uint8_t>& rule_only_eq0_arr,
    const NbArray1DConst<std::uint8_t>& rule_is_x_arr,
    const NbArray1DConst<double>& rule_const_arr,
    const NbArray2DConst<double>& rule_luts_arr,
    const NbArray1DConst<double>& rule_r_lo_arr,
    const NbArray1DConst<double>& rule_inv_du_arr,
    const NbArray1DConst<double>& r_sorted,
    double denom_bb,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e,
    std::int64_t n_sb_e,
    std::int64_t n_f_e,
    const NbArray1DConst<std::int64_t>& col_mod_offs,
    const NbArray1DConst<std::int64_t>& col_mod_atoms,
    const NbArray2DConst<double>& col_mod_xyz,
    const NbArray1DConst<std::int64_t>& col_site_offs,
    const NbArray1DConst<std::int64_t>& col_site_ids,
    const std::optional<NbArray2DConst<double>>& col_b_vec_opt = std::nullopt
) {
    const std::size_t n_at = xyz_base.shape(0);
    const std::size_t m_sh = all_sh.shape(0);
    const std::size_t n_pairs = r_ij_m.shape(0);
    const std::size_t n_sites = v_mat_arr.shape(0);
    const std::size_t n_grid = v_mat_arr.shape(1);
    const std::size_t n_rules = rule_only_eq0_arr.shape(0);
    const std::size_t n_pr_grid = rule_luts_arr.shape(1);
    const std::size_t n_pts = r_sorted.shape(0);
    const std::size_t n_cols = (col_mod_offs.shape(0) > 0) ? (col_mod_offs.shape(0) - 1) : 0;

    const bool has_col_b = col_b_vec_opt.has_value();
    if (has_col_b && (col_b_vec_opt->shape(0) != n_cols || col_b_vec_opt->shape(1) != n_at)) {
        throw std::invalid_argument("eval_pdf_site_fd_cols_native: col_b_vec shape mismatch");
    }
    const double* col_b_ptr = has_col_b ? col_b_vec_opt->data() : nullptr;

    if (xyz_base.shape(1) != 3 || L_chol.shape(0) != 3 || L_chol.shape(1) != 3 ||
        b_vec.shape(0) != n_at || sidx_vec.shape(0) != n_at || op_vec.shape(0) != n_at ||
        all_sh.shape(1) != 3 || is_zero_sh.shape(0) != m_sh ||
        (sigma_ij_m.shape(0) != n_pairs && !(n_grid <= 1 && n_rules == 0 && sigma_ij_m.shape(0) == 0)) || w_bb_m.shape(0) != n_pairs ||
        si_m.shape(0) != n_pairs || sj_m.shape(0) != n_pairs ||
        col_mod_xyz.shape(0) != col_mod_atoms.shape(0) ||
        (col_mod_xyz.shape(0) > 0 && col_mod_xyz.shape(1) != 3) ||
        col_site_offs.shape(0) != n_cols + 1 ||
        n_grid == 0 || n_sb_e < 1 || n_f_e < 2 || dr_f_e <= 0.0 || denom_bb == 0.0) {
        throw std::invalid_argument("eval_pdf_site_fd_cols_native invalid arguments");
    }

    auto out_mat = (n_cols > 0 && n_pts > 0) ? make_numpy_2d_uninit<double>(n_cols, n_pts) : make_numpy_2d<double>(n_cols, n_pts);
    if (n_cols == 0 || n_pts == 0) {
        return out_mat;
    }

    {
        nb::gil_scoped_release release;

        const double* xyz0 = xyz_base.data();
        const double* L = L_chol.data();
        const double* b_ptr = b_vec.data();
        const std::int64_t* sidx_ptr = sidx_vec.data();
        const std::int64_t* op_ptr = op_vec.data();
        const double* sh_ptr = all_sh.data();
        const bool* zsh_ptr = is_zero_sh.data();

        (void)n_pairs;

        const std::uint8_t* pm1_ptr = p_m1.data();
        const std::uint8_t* pm2_ptr = p_m2.data();

        const double* v_mat = v_mat_arr.data();
        const std::uint8_t* m1_base = n_rules > 0 ? rule_m1_arr.data() : nullptr;
        const std::uint8_t* m2_base = n_rules > 0 ? rule_m2_arr.data() : nullptr;
        const std::uint8_t* r_eq0 = n_rules > 0 ? rule_only_eq0_arr.data() : nullptr;
        const std::uint8_t* r_isx = n_rules > 0 ? rule_is_x_arr.data() : nullptr;
        const double* r_cst = n_rules > 0 ? rule_const_arr.data() : nullptr;
        const double* r_luts = n_rules > 0 ? rule_luts_arr.data() : nullptr;
        const double* r_rlo = n_rules > 0 ? rule_r_lo_arr.data() : nullptr;
        const double* r_idu = n_rules > 0 ? rule_inv_du_arr.data() : nullptr;

        const double* r_pts = r_sorted.data();
        const std::int64_t* c_moffs = col_mod_offs.data();
        const std::int64_t* c_matoms = col_mod_atoms.data();
        const double* c_mxyz = col_mod_xyz.data();
        const std::int64_t* c_soffs = col_site_offs.data();
        (void)col_site_ids;
        double* out_ptr = out_mat.data();

        // Precompute base Cartesian positions cart_base = xyz_base @ L_chol.T
        std::vector<double> cart_base(n_at * 3);
        for (std::size_t a = 0; a < n_at; ++a) {
            const double fx = xyz0[a * 3 + 0];
            const double fy = xyz0[a * 3 + 1];
            const double fz = xyz0[a * 3 + 2];
            cart_base[a * 3 + 0] = fx * L[0] + fy * L[1] + fz * L[2];
            cart_base[a * 3 + 1] = fx * L[3] + fy * L[4] + fz * L[5];
            cart_base[a * 3 + 2] = fx * L[6] + fy * L[7] + fz * L[8];
        }

        auto shift_plan = get_or_build_pdf_shift_plan(sh_ptr, zsh_ptr, m_sh);
        const auto& sh_act = shift_plan->sh_act;
        const std::size_t n_sh_act = sh_act.size();
        const bool shifts_symm_ok = shift_plan->shifts_symm_ok;
        std::size_t n_zero_sh = 0;
        for (std::size_t s_idx = 0; s_idx < m_sh; ++s_idx) {
            if (zsh_ptr[s_idx]) ++n_zero_sh;
        }
        const double r_max_lim = std::sqrt(std::max(0.0, r2_max));

        const std::int64_t pad_e = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e + 1));
        const std::size_t n_spec_e = n_fft_e / 2 + 1;
        auto spec_k_plan_sfd = get_or_build_spec_k_plan(
            n_sb_e, n_f_e, pad_e, n_fft_e, sig_min_e, sig_max_e, dr_f_e
        );
        const auto& spec_k_all_sfd = spec_k_plan_sfd->spec_k_all;
        const std::shared_ptr<const std::vector<std::complex<double>>> spec_k_all(spec_k_plan_sfd, &spec_k_all_sfd);
        const double* kern_flat_sfd = spec_k_plan_sfd->kern_flat.data();
        const std::size_t kern_stride_sfd = spec_k_plan_sfd->kern_stride;
        const bool site_use_direct_conv = (pad_e <= kPdfDirectKernMaxHalfWidth);
        const double inv_dr_site = 1.0 / dr_f_e;
        const std::int64_t b_site_hi = std::min<std::int64_t>(
            n_f_e,
            std::max<std::int64_t>(2, static_cast<std::int64_t>(std::ceil(r_max_lim * inv_dr_site)) + 4)
        );

        const double inv_denom = 1.0 / denom_bb;
        const double inv_dr = 1.0 / dr_f_e;
        const double inv_ds_e = (n_sb_e > 1) ? (static_cast<double>(n_sb_e - 1) / std::max(sig_max_e - sig_min_e, 1e-12)) : 0.0;
        const double inv_8pi2 = 1.0 / eight_pi2;
        const double inv_2s2l2 = 1.0 / two_sqrt_2ln2;
        const double max_pos = static_cast<double>(n_grid - 1);
        const std::size_t max_k = (n_grid >= 2) ? (n_grid - 2) : 0;
        const double max_pos_pr = (n_pr_grid >= 1) ? static_cast<double>(n_pr_grid - 1) : 0.0;
        const std::size_t max_kr_pr = (n_pr_grid >= 2) ? (n_pr_grid - 2) : 0;
        const std::size_t hist_sz = static_cast<std::size_t>(n_sb_e) * static_cast<std::size_t>(n_f_e);
        const double r_fine_max = static_cast<double>(n_f_e - 1) * dr_f_e;

        const bool flat_sig = (n_grid <= 1 && n_rules == 0);
        bool has_flat_tail = false;
        double r_flat_lim = 1e30;
        std::vector<std::int64_t> q0_lut;
        std::vector<double> wq0_lut;
        std::vector<double> wq1_lut;
        if (flat_sig && n_sb_e > 1) {
            q0_lut.resize(n_sites * n_sites);
            wq0_lut.resize(n_sites * n_sites);
            wq1_lut.resize(n_sites * n_sites);
            for (std::size_t s1 = 0; s1 < n_sites; ++s1) {
                const double b1 = v_mat[s1 * n_grid];
                for (std::size_t s2 = 0; s2 < n_sites; ++s2) {
                    const double b2 = v_mat[s2 * n_grid];
                    const double sv = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
                    const std::size_t idx_l = s1 * n_sites + s2;
                    const double fs = (sv - sig_min_e) * inv_ds_e;
                    std::int64_t q0;
                    double wq1;
                    if (fs <= 0.0) {
                        q0 = 0;
                        wq1 = 0.0;
                    } else if (fs >= static_cast<double>(n_sb_e - 1)) {
                        q0 = n_sb_e - 2;
                        wq1 = 1.0;
                    } else {
                        q0 = static_cast<std::int64_t>(fs);
                        wq1 = fs - static_cast<double>(q0);
                    }
                    q0_lut[idx_l] = q0;
                    wq1_lut[idx_l] = wq1;
                    wq0_lut[idx_l] = 1.0 - wq1;
                }
            }
        } else if (!flat_sig && n_rules == 0 && n_grid >= 2 && inv_du > 0.0) {
            std::size_t k_tail = n_grid - 1;
            while (k_tail > 0) {
                bool eq_prev = true;
                for (std::size_t s = 0; s < n_sites; ++s) {
                    const double* row = v_mat + s * n_grid;
                    if (std::abs(row[k_tail - 1] - row[n_grid - 1]) > 1e-12) {
                        eq_prev = false;
                        break;
                    }
                }
                if (!eq_prev) break;
                --k_tail;
            }
            if (k_tail + 1 < n_grid) {
                has_flat_tail = true;
                r_flat_lim = r_lo + static_cast<double>(k_tail) / inv_du;
                if (n_sb_e > 1) {
                    q0_lut.resize(n_sites * n_sites);
                    wq0_lut.resize(n_sites * n_sites);
                    wq1_lut.resize(n_sites * n_sites);
                    for (std::size_t s1 = 0; s1 < n_sites; ++s1) {
                        const double b1 = v_mat[s1 * n_grid + (n_grid - 1)];
                        for (std::size_t s2 = 0; s2 < n_sites; ++s2) {
                            const double b2 = v_mat[s2 * n_grid + (n_grid - 1)];
                            const double sv = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
                            const std::size_t idx_l = s1 * n_sites + s2;
                            const double fs = (sv - sig_min_e) * inv_ds_e;
                            std::int64_t q0;
                            double wq1;
                            if (fs <= 0.0) {
                                q0 = 0;
                                wq1 = 0.0;
                            } else if (fs >= static_cast<double>(n_sb_e - 1)) {
                                q0 = n_sb_e - 2;
                                wq1 = 1.0;
                            } else {
                                q0 = static_cast<std::int64_t>(fs);
                                wq1 = fs - static_cast<double>(q0);
                            }
                            q0_lut[idx_l] = q0;
                            wq1_lut[idx_l] = wq1;
                            wq0_lut[idx_l] = 1.0 - wq1;
                        }
                    }
                }
            }
        }

        const int nthreads = (n_cols >= 2) ? std::min<int>(clamp_threads(), static_cast<int>(n_cols)) : 1;

        struct SubPair {
            double c0x, c0y, c0z, w0;
            double cpx, cpy, cpz, wp;
            double max_sh2;
            std::int64_t si, sj;
            bool sa, so, same_w;
        };

        std::vector<std::vector<std::size_t>> col_groups;
        if (n_cols >= 4) {
            std::vector<std::vector<std::size_t>> atom_sigs(n_cols);
            for (std::size_t col_k = 0; col_k < n_cols; ++col_k) {
                const std::int64_t m_beg = c_moffs[col_k];
                const std::int64_t m_end = c_moffs[col_k + 1];
                const std::int64_t s_beg = c_soffs[col_k];
                const std::int64_t s_end = c_soffs[col_k + 1];
                auto& sig = atom_sigs[col_k];
                if (m_beg < m_end && s_beg < s_end) {
                    sig.reserve(static_cast<std::size_t>(m_end - m_beg));
                    for (std::int64_t m = m_beg; m < m_end; ++m) {
                        const std::size_t a = static_cast<std::size_t>(c_matoms[m]);
                        if (a < n_at) sig.push_back(a);
                    }
                }
                if (has_col_b) {
                    const double* b_cur_k = col_b_ptr + col_k * n_at;
                    for (std::size_t a = 0; a < n_at; ++a) {
                        if (std::abs(b_cur_k[a] - b_ptr[a]) > 1e-15) sig.push_back(a);
                    }
                }
                if (!sig.empty()) {
                    std::sort(sig.begin(), sig.end());
                    sig.erase(std::unique(sig.begin(), sig.end()), sig.end());
                }
            }
            for (std::size_t col_k = 0; col_k < n_cols; ++col_k) {
                const auto& sig = atom_sigs[col_k];
                if (sig.empty()) {
                    col_groups.push_back({col_k});
                    continue;
                }
                bool placed = false;
                for (auto& g : col_groups) {
                    if (g.size() < 8 && atom_sigs[g[0]] == sig) {
                        g.push_back(col_k);
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    col_groups.push_back({col_k});
                }
            }
        }
        const bool use_col_groups = (
            !col_groups.empty()
            && col_groups.size() < n_cols
        );
        const bool outer_omp_g = (
            use_col_groups
            && col_groups.size() >= static_cast<std::size_t>(std::max(2, clamp_threads()))
        );

        if (use_col_groups) {
            struct SubPairG {
                double c0x, c0y, c0z, w0;
                double max_sh2;
                std::int64_t si, sj;
                bool sa, so;
            };
            struct CpVec {
                double x, y, z;
                double dvx, dvy, dvz, dv2;
            };
            const int nthreads_g = outer_omp_g
                ? std::min<int>(clamp_threads(), static_cast<int>(col_groups.size()))
                : clamp_threads();
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads_g) if(outer_omp_g && nthreads_g > 1)
#endif
            {
                std::vector<double> cart_p_g;
                std::vector<std::uint8_t> in_mod(n_at, 0);
                std::vector<std::size_t> rows_a;
                std::vector<std::size_t> rows_o;
                std::vector<SubPairG> sub_pairs_g;
                std::vector<CpVec> cp_vecs;
                std::vector<double> wp_vecs;
                std::vector<std::uint8_t> same_w_vecs;
                std::vector<double> h_tot_g;
                std::vector<std::uint8_t> qb_touched_g;
                std::vector<std::complex<double>> spec_h(n_spec_e);
                std::vector<std::complex<double>> spec_sum(n_spec_e);
                std::vector<double> conv_buf(n_fft_e);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (std::ptrdiff_t g_s = 0; g_s < static_cast<std::ptrdiff_t>(col_groups.size()); ++g_s) {
                    const auto& grp = col_groups[static_cast<std::size_t>(g_s)];
                    const std::size_t kg = grp.size();
                    if (kg == 0) continue;
                    const std::size_t c0_k = grp[0];
                    if (!has_col_b && (c_moffs[c0_k] >= c_moffs[c0_k + 1] || c_soffs[c0_k] >= c_soffs[c0_k + 1])) {
                        for (std::size_t col_k : grp) {
                            double* dst_row = out_ptr + col_k * n_pts;
                            std::fill(dst_row, dst_row + n_pts, 0.0);
                        }
                        continue;
                    }

                    cart_p_g.resize(kg * n_at * 3);
                    std::fill(in_mod.begin(), in_mod.end(), 0);
                    rows_a.clear();
                    double max_disp_g = 0.0;
                    for (std::size_t gc = 0; gc < kg; ++gc) {
                        const std::size_t col_k = grp[gc];
                        double* cp_base = cart_p_g.data() + gc * n_at * 3;
                        std::memcpy(cp_base, cart_base.data(), n_at * 3 * sizeof(double));
                        for (std::int64_t m = c_moffs[col_k]; m < c_moffs[col_k + 1]; ++m) {
                            const std::size_t a = static_cast<std::size_t>(c_matoms[m]);
                            if (a < n_at) {
                                const double fx = c_mxyz[m * 3 + 0];
                                const double fy = c_mxyz[m * 3 + 1];
                                const double fz = c_mxyz[m * 3 + 2];
                                const double px = fx * L[0] + fy * L[1] + fz * L[2];
                                const double py = fx * L[3] + fy * L[4] + fz * L[5];
                                const double pz = fx * L[6] + fy * L[7] + fz * L[8];
                                cp_base[a * 3 + 0] = px;
                                cp_base[a * 3 + 1] = py;
                                cp_base[a * 3 + 2] = pz;
                                const double ddx = px - cart_base[a * 3 + 0];
                                const double ddy = py - cart_base[a * 3 + 1];
                                const double ddz = pz - cart_base[a * 3 + 2];
                                const double dnorm = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
                                if (dnorm > max_disp_g) max_disp_g = dnorm;
                                if (!in_mod[a]) {
                                    in_mod[a] = 1;
                                    rows_a.push_back(a);
                                }
                            }
                        }
                        if (has_col_b) {
                            const double* b_cur_k = col_b_ptr + col_k * n_at;
                            for (std::size_t a = 0; a < n_at; ++a) {
                                if (std::abs(b_cur_k[a] - b_ptr[a]) > 1e-15 && !in_mod[a]) {
                                    in_mod[a] = 1;
                                    rows_a.push_back(a);
                                }
                            }
                        }
                    }
                    if (rows_a.empty()) {
                        for (std::size_t col_k : grp) {
                            double* dst_row = out_ptr + col_k * n_pts;
                            std::fill(dst_row, dst_row + n_pts, 0.0);
                        }
                        continue;
                    }
                    rows_o.clear();
                    for (std::size_t a = 0; a < n_at; ++a) {
                        if (!in_mod[a]) rows_o.push_back(a);
                    }

                    sub_pairs_g.clear();
                    cp_vecs.clear();
                    wp_vecs.clear();
                    same_w_vecs.clear();
                    const std::size_t est_p = rows_a.size() * n_at + (shifts_symm_ok ? 0 : rows_o.size() * rows_a.size());
                    sub_pairs_g.reserve(est_p);
                    cp_vecs.reserve(est_p * kg);
                    if (has_col_b) {
                        wp_vecs.reserve(est_p * kg);
                        same_w_vecs.reserve(est_p * kg);
                    }

                    auto push_sub_g = [&](std::size_t ai, std::size_t aj, double mult) {
                        const std::int64_t si_v = sidx_ptr[ai];
                        const std::int64_t sj_v = sidx_ptr[aj];
                        if (partial_mode == 1) {
                            if (!(pm1_ptr[si_v] || pm1_ptr[sj_v])) return;
                        } else if (partial_mode == 2) {
                            if (!((pm1_ptr[si_v] && pm2_ptr[sj_v]) || (pm2_ptr[si_v] && pm1_ptr[sj_v]))) return;
                        }
                        const double c0x = cart_base[aj * 3 + 0] - cart_base[ai * 3 + 0];
                        const double c0y = cart_base[aj * 3 + 1] - cart_base[ai * 3 + 1];
                        const double c0z = cart_base[aj * 3 + 2] - cart_base[ai * 3 + 2];
                        const double w0_v = mult * b_ptr[ai] * b_ptr[aj] * inv_denom;
                        double max_cn = std::sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
                        bool any_chg = false;
                        const std::size_t cp_start = cp_vecs.size();
                        for (std::size_t gc = 0; gc < kg; ++gc) {
                            const double* cp_base = cart_p_g.data() + gc * n_at * 3;
                            const double cpx = cp_base[aj * 3 + 0] - cp_base[ai * 3 + 0];
                            const double cpy = cp_base[aj * 3 + 1] - cp_base[ai * 3 + 1];
                            const double cpz = cp_base[aj * 3 + 2] - cp_base[ai * 3 + 2];
                            const bool xyz_chg = (std::abs(cpx - c0x) + std::abs(cpy - c0y) + std::abs(cpz - c0z) > 1e-15);
                            bool w_same = true;
                            double wp_v = w0_v;
                            if (has_col_b) {
                                const double* b_cur_k = col_b_ptr + grp[gc] * n_at;
                                wp_v = mult * b_cur_k[ai] * b_cur_k[aj] * inv_denom;
                                w_same = (std::abs(wp_v - w0_v) <= 1e-15);
                                wp_vecs.push_back(wp_v);
                                same_w_vecs.push_back(w_same ? 1 : 0);
                            }
                            if (xyz_chg || !w_same) {
                                any_chg = true;
                            }
                            const double cpn = std::sqrt(cpx * cpx + cpy * cpy + cpz * cpz);
                            if (cpn > max_cn) max_cn = cpn;
                            const double dvx_c = cpx - c0x;
                            const double dvy_c = cpy - c0y;
                            const double dvz_c = cpz - c0z;
                            const double dv2_c = dvx_c * dvx_c + dvy_c * dvy_c + dvz_c * dvz_c;
                            cp_vecs.push_back(CpVec{cpx, cpy, cpz, dvx_c, dvy_c, dvz_c, dv2_c});
                        }
                        if (!any_chg) {
                            cp_vecs.resize(cp_start);
                            if (has_col_b) {
                                wp_vecs.resize(cp_start);
                                same_w_vecs.resize(cp_start);
                            }
                            return;
                        }
                        const double lim_r = r_max_lim + max_cn + 1e-6;
                        sub_pairs_g.push_back(SubPairG{
                            c0x, c0y, c0z, w0_v,
                            lim_r * lim_r,
                            si_v, sj_v,
                            (ai == aj),
                            (op_ptr[ai] == op_ptr[aj])
                        });
                    };

                    if (shifts_symm_ok) {
                        const std::size_t na = rows_a.size();
                        for (std::size_t ka = 0; ka < na; ++ka) {
                            const std::size_t ai = rows_a[ka];
                            for (std::size_t kb = ka; kb < na; ++kb) {
                                push_sub_g(ai, rows_a[kb], (ka == kb) ? 1.0 : 2.0);
                            }
                            for (std::size_t aj : rows_o) {
                                push_sub_g(ai, aj, 2.0);
                            }
                        }
                    } else {
                        for (std::size_t ai : rows_a) {
                            for (std::size_t aj = 0; aj < n_at; ++aj) {
                                push_sub_g(ai, aj, 1.0);
                            }
                        }
                        for (std::size_t ai : rows_o) {
                            for (std::size_t aj : rows_a) {
                                push_sub_g(ai, aj, 1.0);
                            }
                        }
                    }

                    if (h_tot_g.size() < kg * hist_sz) {
                        h_tot_g.assign(kg * hist_sz, 0.0);
                    }
                    qb_touched_g.assign(kg * static_cast<std::size_t>(n_sb_e), 0);
                    double* ht_all = h_tot_g.data();
                    std::uint8_t* qt_all = qb_touched_g.data();
                    const double d_cull_hi = r_max_lim + 2.0 * max_disp_g + 1e-5;
                    const double d2_cull_hi = d_cull_hi * d_cull_hi;

                    auto calc_sig_nonflat_g = [&](double r, std::size_t s1, std::size_t s2, bool is_eq0) -> double {
                        double b1, b2;
                        if (n_grid <= 1) {
                            b1 = v_mat[s1 * n_grid];
                            b2 = v_mat[s2 * n_grid];
                        } else {
                            const double pos = std::clamp((r - r_lo) * inv_du, 0.0, max_pos);
                            const std::size_t k = std::min(static_cast<std::size_t>(pos), max_k);
                            const double t = pos - static_cast<double>(k);
                            const double* row1 = v_mat + s1 * n_grid;
                            const double* row2 = v_mat + s2 * n_grid;
                            b1 = row1[k] + t * (row1[k + 1] - row1[k]);
                            b2 = row2[k] + t * (row2[k + 1] - row2[k]);
                        }
                        double sig = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
                        if (n_rules > 0) {
                            for (std::size_t rl = 0; rl < n_rules; ++rl) {
                                if (r_eq0[rl] && !is_eq0) continue;
                                const std::uint8_t* m1 = m1_base + rl * n_sites;
                                const std::uint8_t* m2 = m2_base + rl * n_sites;
                                if (!((m1[s1] && m2[s2]) || (m2[s1] && m1[s2]))) continue;
                                if (r_isx[rl]) {
                                    double fw;
                                    if (n_pr_grid <= 1) {
                                        fw = r_luts[rl * n_pr_grid];
                                    } else {
                                        const double pos_r = std::clamp((r - r_rlo[rl]) * r_idu[rl], 0.0, max_pos_pr);
                                        const std::size_t kr = std::min(static_cast<std::size_t>(pos_r), max_kr_pr);
                                        const double tr = pos_r - static_cast<double>(kr);
                                        const double* lut = r_luts + rl * n_pr_grid;
                                        fw = lut[kr] + tr * (lut[kr + 1] - lut[kr]);
                                    }
                                    sig = std::max(1e-5, fw * inv_2s2l2);
                                } else {
                                    sig = std::max(1e-5, r_cst[rl] * inv_2s2l2);
                                }
                            }
                        }
                        return sig;
                    };

                    auto bin_lut_g = [&](double* ht_p, std::uint8_t* qt_p, double rv, std::size_t idx_l, double w_sc) {
                        const double fr = rv * inv_dr;
                        if (fr < 0.0) return;
                        const std::int64_t b0 = static_cast<std::int64_t>(fr);
                        if (b0 + 1 >= n_f_e) return;
                        const double wb1 = fr - static_cast<double>(b0);
                        const double wb0 = 1.0 - wb1;
                        if (n_sb_e <= 1) {
                            ht_p[static_cast<std::size_t>(b0)] += w_sc * wb0;
                            ht_p[static_cast<std::size_t>(b0 + 1)] += w_sc * wb1;
                            qt_p[0] = 1;
                        } else {
                            const std::int64_t q0 = q0_lut[idx_l];
                            const double wq0 = wq0_lut[idx_l];
                            const double wq1 = wq1_lut[idx_l];
                            double* row0 = ht_p + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                            double* row1 = row0 + n_f_e;
                            row0[b0] += w_sc * wq0 * wb0;
                            row0[b0 + 1] += w_sc * wq0 * wb1;
                            row1[b0] += w_sc * wq1 * wb0;
                            row1[b0 + 1] += w_sc * wq1 * wb1;
                            qt_p[static_cast<std::size_t>(q0)] = 1;
                            qt_p[static_cast<std::size_t>(q0 + 1)] = 1;
                        }
                    };

                    auto bin_sv_g = [&](double* ht_p, std::uint8_t* qt_p, double rv, std::int64_t q0, double wq0, double wq1, double w_sc) {
                        const double fr = rv * inv_dr;
                        if (fr < 0.0) return;
                        const std::int64_t b0 = static_cast<std::int64_t>(fr);
                        if (b0 + 1 >= n_f_e) return;
                        const double wb1 = fr - static_cast<double>(b0);
                        const double wb0 = 1.0 - wb1;
                        if (n_sb_e <= 1) {
                            ht_p[static_cast<std::size_t>(b0)] += w_sc * wb0;
                            ht_p[static_cast<std::size_t>(b0 + 1)] += w_sc * wb1;
                            qt_p[0] = 1;
                        } else {
                            double* row0 = ht_p + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                            double* row1 = row0 + n_f_e;
                            row0[b0] += w_sc * wq0 * wb0;
                            row0[b0 + 1] += w_sc * wq0 * wb1;
                            row1[b0] += w_sc * wq1 * wb0;
                            row1[b0 + 1] += w_sc * wq1 * wb1;
                            qt_p[static_cast<std::size_t>(q0)] = 1;
                            qt_p[static_cast<std::size_t>(q0 + 1)] = 1;
                        }
                    };

                    auto q_weights_for_sv = [&](double sv, std::int64_t& q0_o, double& wq0_o, double& wq1_o) {
                        if (n_sb_e <= 1) { q0_o = 0; wq0_o = 1.0; wq1_o = 0.0; return; }
                        const double fs = (sv - sig_min_e) * inv_ds_e;
                        if (fs <= 0.0) { q0_o = 0; wq1_o = 0.0; }
                        else if (fs >= static_cast<double>(n_sb_e - 1)) { q0_o = n_sb_e - 2; wq1_o = 1.0; }
                        else { q0_o = static_cast<std::int64_t>(fs); wq1_o = fs - static_cast<double>(q0_o); }
                        wq0_o = 1.0 - wq1_o;
                    };

                    const double max_step2 = 2.0 * max_disp_g + 1e-8;
                    const double r_safe_lo = std::max(0.25, 100.0 * max_step2);
                    const double r_safe_hi = r_max_lim - 2.0 * max_step2;
                    const bool allow_fast_int = (max_step2 <= 0.02 * r_safe_lo && r_safe_hi > r_safe_lo);

                    auto process_pair_shift_g = [&](const SubPairG& sp, const CpVec* cps, const double* wps, const std::uint8_t* sws, double sx, double sy, double sz, bool z_sh) {
                        const double c0dx = sp.c0x + sx;
                        const double c0dy = sp.c0y + sy;
                        const double c0dz = sp.c0z + sz;
                        const double d2_0 = c0dx * c0dx + c0dy * c0dy + c0dz * c0dz;
                        const bool in0 = (d2_0 > 1e-10 && d2_0 <= r2_max);
                        if (!in0 && d2_0 > d2_cull_hi) return;

                        const std::size_t s1 = static_cast<std::size_t>(sp.si);
                        const std::size_t s2 = static_cast<std::size_t>(sp.sj);
                        const std::size_t idx_l = s1 * n_sites + s2;
                        const bool is_eq0 = (z_sh && sp.so);

                        double r0 = 0.0, fr0 = 0.0;
                        std::int64_t b0 = -1;
                        bool b0_in = false;
                        bool base_use_lut = flat_sig;
                        double sv0 = 0.0;
                        std::int64_t q0_0 = 0;
                        double wq0_0 = 1.0, wq1_0 = 0.0;

                        if (in0) {
                            r0 = std::sqrt(d2_0);
                            fr0 = r0 * inv_dr;
                            b0 = static_cast<std::int64_t>(fr0);
                            b0_in = (b0 >= 0 && b0 + 1 < n_f_e);
                            if (flat_sig || (has_flat_tail && r0 >= r_flat_lim)) {
                                base_use_lut = true;
                                if (n_sb_e > 1) {
                                    q0_0 = q0_lut[idx_l];
                                    wq0_0 = wq0_lut[idx_l];
                                    wq1_0 = wq1_lut[idx_l];
                                }
                            } else {
                                base_use_lut = false;
                                sv0 = calc_sig_nonflat_g(r0, s1, s2, is_eq0);
                                q_weights_for_sv(sv0, q0_0, wq0_0, wq1_0);
                            }
                            if (allow_fast_int && b0_in && r0 >= r_safe_lo && r0 <= r_safe_hi && (base_use_lut ? (flat_sig || r0 - max_step2 >= r_flat_lim) : (max_step2 <= 5e-4))) {
                                const double inv_d2_0 = 1.0 / d2_0;
                                const double wb1_0 = fr0 - static_cast<double>(b0);
                                const double wb0_0 = 1.0 - wb1_0;
                                for (std::size_t gc = 0; gc < kg; ++gc) {
                                    const bool same_w_g = has_col_b ? (sws[gc] != 0) : true;
                                    const double wp_g = has_col_b ? wps[gc] : sp.w0;
                                    const double dd2 = 2.0 * (c0dx * cps[gc].dvx + c0dy * cps[gc].dvy + c0dz * cps[gc].dvz) + cps[gc].dv2;
                                    if (dd2 == 0.0 && same_w_g) continue;
                                    const double u = dd2 * inv_d2_0;
                                    const double d_r = r0 * (u * (0.5 - u * (0.125 - 0.0625 * u)));
                                    const double d_fr = d_r * inv_dr;
                                    const double frp = fr0 + d_fr;
                                    const std::int64_t bp = static_cast<std::int64_t>(frp);
                                    double* ht_p = ht_all + gc * hist_sz;
                                    std::uint8_t* qt_p = qt_all + gc * static_cast<std::size_t>(n_sb_e);
                                    if (bp == b0) {
                                        const double dw = sp.w0 * d_fr;
                                        if (same_w_g) {
                                            if (n_sb_e <= 1) {
                                                ht_p[static_cast<std::size_t>(b0)] -= dw;
                                                ht_p[static_cast<std::size_t>(b0 + 1)] += dw;
                                                qt_p[0] = 1;
                                            } else {
                                                double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                double* row1 = row0 + n_f_e;
                                                row0[b0] -= dw * wq0_0; row0[b0 + 1] += dw * wq0_0;
                                                row1[b0] -= dw * wq1_0; row1[b0 + 1] += dw * wq1_0;
                                                qt_p[static_cast<std::size_t>(q0_0)] = 1;
                                                qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                            }
                                        } else {
                                            const double dwp = wp_g - sp.w0;
                                            const double wb1_p = wb1_0 + d_fr;
                                            const double wb0_p = 1.0 - wb1_p;
                                            const double add0 = dwp * wb0_p - dw;
                                            const double add1 = dwp * wb1_p + dw;
                                            if (n_sb_e <= 1) {
                                                ht_p[static_cast<std::size_t>(b0)] += add0;
                                                ht_p[static_cast<std::size_t>(b0 + 1)] += add1;
                                                qt_p[0] = 1;
                                            } else {
                                                double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                double* row1 = row0 + n_f_e;
                                                row0[b0] += add0 * wq0_0; row0[b0 + 1] += add1 * wq0_0;
                                                row1[b0] += add0 * wq1_0; row1[b0 + 1] += add1 * wq1_0;
                                                qt_p[static_cast<std::size_t>(q0_0)] = 1;
                                                qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                            }
                                        }
                                    } else if (bp >= 0 && bp + 1 < n_f_e) {
                                        const double wb1_p = frp - static_cast<double>(bp);
                                        const double wb0_p = 1.0 - wb1_p;
                                        if (n_sb_e <= 1) {
                                            ht_p[static_cast<std::size_t>(b0)] -= sp.w0 * wb0_0;
                                            ht_p[static_cast<std::size_t>(b0 + 1)] -= sp.w0 * wb1_0;
                                            ht_p[static_cast<std::size_t>(bp)] += wp_g * wb0_p;
                                            ht_p[static_cast<std::size_t>(bp + 1)] += wp_g * wb1_p;
                                            qt_p[0] = 1;
                                        } else {
                                            double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                            double* row1 = row0 + n_f_e;
                                            row0[b0] -= sp.w0 * wq0_0 * wb0_0; row0[b0 + 1] -= sp.w0 * wq0_0 * wb1_0;
                                            row1[b0] -= sp.w0 * wq1_0 * wb0_0; row1[b0 + 1] -= sp.w0 * wq1_0 * wb1_0;
                                            row0[bp] += wp_g * wq0_0 * wb0_p; row0[bp + 1] += wp_g * wq0_0 * wb1_p;
                                            row1[bp] += wp_g * wq1_0 * wb0_p; row1[bp + 1] += wp_g * wq1_0 * wb1_p;
                                            qt_p[static_cast<std::size_t>(q0_0)] = 1;
                                            qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                        }
                                    }
                                }
                                return;
                            }
                        }

                        for (std::size_t gc = 0; gc < kg; ++gc) {
                            const bool same_w_g = has_col_b ? (sws[gc] != 0) : true;
                            const double wp_g = has_col_b ? wps[gc] : sp.w0;
                            if (cps[gc].x == sp.c0x && cps[gc].y == sp.c0y && cps[gc].z == sp.c0z) {
                                if (!same_w_g && in0) {
                                    double* ht_p = ht_all + gc * hist_sz;
                                    std::uint8_t* qt_p = qt_all + gc * static_cast<std::size_t>(n_sb_e);
                                    if (base_use_lut) bin_lut_g(ht_p, qt_p, r0, idx_l, wp_g - sp.w0);
                                    else bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, wp_g - sp.w0);
                                }
                                continue;
                            }
                            const double dxp = cps[gc].x + sx;
                            const double dyp = cps[gc].y + sy;
                            const double dzp = cps[gc].z + sz;
                            const double d2_p = dxp * dxp + dyp * dyp + dzp * dzp;
                            const bool inp = (d2_p > 1e-10 && d2_p <= r2_max);
                            if (!in0 && !inp) continue;
                            double* ht_p = ht_all + gc * hist_sz;
                            std::uint8_t* qt_p = qt_all + gc * static_cast<std::size_t>(n_sb_e);
                            if (in0 && inp) {
                                const double dd2 = d2_p - d2_0;
                                if (dd2 == 0.0) {
                                    if (!same_w_g) {
                                        if (base_use_lut) bin_lut_g(ht_p, qt_p, r0, idx_l, wp_g - sp.w0);
                                        else bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, wp_g - sp.w0);
                                    }
                                    continue;
                                }
                                const double rp = (std::abs(dd2) <= 1e-3 * d2_0)
                                    ? (r0 + (dd2 / (2.0 * r0)) * (1.0 - dd2 / (4.0 * d2_0)))
                                    : std::sqrt(d2_p);
                                const double frp = rp * inv_dr;
                                const std::int64_t bp = static_cast<std::int64_t>(frp);
                                if (b0_in && b0 == bp && (base_use_lut ? (flat_sig || rp >= r_flat_lim) : (std::abs(rp - r0) <= 1e-3))) {
                                    const double dw = sp.w0 * (frp - fr0);
                                    if (same_w_g) {
                                        if (n_sb_e <= 1) {
                                            ht_p[static_cast<std::size_t>(b0)] -= dw;
                                            ht_p[static_cast<std::size_t>(b0 + 1)] += dw;
                                            qt_p[0] = 1;
                                        } else {
                                            double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                            double* row1 = row0 + n_f_e;
                                            row0[b0] -= dw * wq0_0;
                                            row0[b0 + 1] += dw * wq0_0;
                                            row1[b0] -= dw * wq1_0;
                                            row1[b0 + 1] += dw * wq1_0;
                                            qt_p[static_cast<std::size_t>(q0_0)] = 1;
                                            qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                        }
                                    } else {
                                        const double dwp = wp_g - sp.w0;
                                        const double wb1_p = frp - static_cast<double>(b0);
                                        const double wb0_p = 1.0 - wb1_p;
                                        const double add0 = dwp * wb0_p - dw;
                                        const double add1 = dwp * wb1_p + dw;
                                        if (n_sb_e <= 1) {
                                            ht_p[static_cast<std::size_t>(b0)] += add0;
                                            ht_p[static_cast<std::size_t>(b0 + 1)] += add1;
                                            qt_p[0] = 1;
                                        } else {
                                            double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                            double* row1 = row0 + n_f_e;
                                            row0[b0] += add0 * wq0_0;
                                            row0[b0 + 1] += add1 * wq0_0;
                                            row1[b0] += add0 * wq1_0;
                                            row1[b0 + 1] += add1 * wq1_0;
                                            qt_p[static_cast<std::size_t>(q0_0)] = 1;
                                            qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                        }
                                    }
                                } else {
                                    if (flat_sig || (has_flat_tail && rp >= r_flat_lim)) {
                                        bin_lut_g(ht_p, qt_p, rp, idx_l, wp_g);
                                    } else if (!base_use_lut && std::abs(rp - r0) <= 1e-3) {
                                        bin_sv_g(ht_p, qt_p, rp, q0_0, wq0_0, wq1_0, wp_g);
                                    } else {
                                        std::int64_t q0_p = 0; double wq0_p = 1.0, wq1_p = 0.0;
                                        q_weights_for_sv(calc_sig_nonflat_g(rp, s1, s2, is_eq0), q0_p, wq0_p, wq1_p);
                                        bin_sv_g(ht_p, qt_p, rp, q0_p, wq0_p, wq1_p, wp_g);
                                    }
                                    bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, -sp.w0);
                                }
                            } else if (inp) {
                                const double rp = std::sqrt(d2_p);
                                if (flat_sig || (has_flat_tail && rp >= r_flat_lim)) {
                                    bin_lut_g(ht_p, qt_p, rp, idx_l, wp_g);
                                } else {
                                    std::int64_t q0_p = 0; double wq0_p = 1.0, wq1_p = 0.0;
                                    q_weights_for_sv(calc_sig_nonflat_g(rp, s1, s2, is_eq0), q0_p, wq0_p, wq1_p);
                                    bin_sv_g(ht_p, qt_p, rp, q0_p, wq0_p, wq1_p, wp_g);
                                }
                            } else {
                                bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, -sp.w0);
                            }
                        }
                    };

                    const std::size_t n_sub = sub_pairs_g.size();
                    if (!outer_omp_g && nthreads_g > 1 && n_sub >= 16) {
#ifdef _OPENMP
                        thread_local std::vector<std::vector<double>> h_tls_f;
                        thread_local std::vector<std::vector<std::uint8_t>> qb_tls_f;
                        if (static_cast<int>(h_tls_f.size()) < nthreads_g) {
                            h_tls_f.resize(static_cast<std::size_t>(nthreads_g));
                            qb_tls_f.resize(static_cast<std::size_t>(nthreads_g));
                        }
                        const std::size_t need_h_sz = kg * hist_sz;
                        const std::size_t need_q_sz = kg * static_cast<std::size_t>(n_sb_e);
                        for (int t = 0; t < nthreads_g; ++t) {
                            auto& hv = h_tls_f[static_cast<std::size_t>(t)];
                            auto& qv = qb_tls_f[static_cast<std::size_t>(t)];
                            if (hv.size() < need_h_sz) hv.assign(need_h_sz, 0.0);
                            if (qv.size() < need_q_sz) qv.assign(need_q_sz, 0);
                        }
                        auto process_pair_shift_f = [&](double* ht_f, std::uint8_t* qt_f, const SubPairG& sp, const CpVec* cps, const double* wps, const std::uint8_t* sws, double sx, double sy, double sz, bool z_sh) {
                            const double c0dx = sp.c0x + sx;
                            const double c0dy = sp.c0y + sy;
                            const double c0dz = sp.c0z + sz;
                            const double d2_0 = c0dx * c0dx + c0dy * c0dy + c0dz * c0dz;
                            const bool in0 = (d2_0 > 1e-10 && d2_0 <= r2_max);
                            if (!in0 && d2_0 > d2_cull_hi) return;
                            const std::size_t s1 = static_cast<std::size_t>(sp.si);
                            const std::size_t s2 = static_cast<std::size_t>(sp.sj);
                            const std::size_t idx_l = s1 * n_sites + s2;
                            const bool is_eq0 = (z_sh && sp.so);
                            double r0 = 0.0, fr0 = 0.0;
                            std::int64_t b0 = -1;
                            bool b0_in = false, base_use_lut = flat_sig;
                            std::int64_t q0_0 = 0;
                            double wq0_0 = 1.0, wq1_0 = 0.0;
                            if (in0) {
                                r0 = std::sqrt(d2_0);
                                fr0 = r0 * inv_dr;
                                b0 = static_cast<std::int64_t>(fr0);
                                b0_in = (b0 >= 0 && b0 + 1 < n_f_e);
                                if (flat_sig || (has_flat_tail && r0 >= r_flat_lim)) {
                                    base_use_lut = true;
                                    if (n_sb_e > 1) { q0_0 = q0_lut[idx_l]; wq0_0 = wq0_lut[idx_l]; wq1_0 = wq1_lut[idx_l]; }
                                } else {
                                    base_use_lut = false;
                                    q_weights_for_sv(calc_sig_nonflat_g(r0, s1, s2, is_eq0), q0_0, wq0_0, wq1_0);
                                }
                                if (allow_fast_int && b0_in && r0 >= r_safe_lo && r0 <= r_safe_hi && (base_use_lut ? (flat_sig || r0 - max_step2 >= r_flat_lim) : (max_step2 <= 5e-4))) {
                                    const double inv_d2_0 = 1.0 / d2_0;
                                    const double wb1_0 = fr0 - static_cast<double>(b0);
                                    const double wb0_0 = 1.0 - wb1_0;
                                    for (std::size_t gc = 0; gc < kg; ++gc) {
                                        const bool same_w_g = has_col_b ? (sws[gc] != 0) : true;
                                        const double wp_g = has_col_b ? wps[gc] : sp.w0;
                                        const double dd2 = 2.0 * (c0dx * cps[gc].dvx + c0dy * cps[gc].dvy + c0dz * cps[gc].dvz) + cps[gc].dv2;
                                        if (dd2 == 0.0 && same_w_g) continue;
                                        const double u = dd2 * inv_d2_0;
                                        const double d_r = r0 * (u * (0.5 - u * (0.125 - 0.0625 * u)));
                                        const double d_fr = d_r * inv_dr;
                                        const double frp = fr0 + d_fr;
                                        const std::int64_t bp = static_cast<std::int64_t>(frp);
                                        double* ht_p = ht_f + gc * hist_sz;
                                        std::uint8_t* qt_p = qt_f + gc * static_cast<std::size_t>(n_sb_e);
                                        if (bp == b0) {
                                            const double dw = sp.w0 * d_fr;
                                            if (same_w_g) {
                                                if (n_sb_e <= 1) {
                                                    ht_p[static_cast<std::size_t>(b0)] -= dw;
                                                    ht_p[static_cast<std::size_t>(b0 + 1)] += dw;
                                                    qt_p[0] = 1;
                                                } else {
                                                    double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                    double* row1 = row0 + n_f_e;
                                                    row0[b0] -= dw * wq0_0; row0[b0 + 1] += dw * wq0_0;
                                                    row1[b0] -= dw * wq1_0; row1[b0 + 1] += dw * wq1_0;
                                                    qt_p[static_cast<std::size_t>(q0_0)] = 1; qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                                }
                                            } else {
                                                const double dwp = wp_g - sp.w0;
                                                const double wb1_p = wb1_0 + d_fr;
                                                const double wb0_p = 1.0 - wb1_p;
                                                const double add0 = dwp * wb0_p - dw;
                                                const double add1 = dwp * wb1_p + dw;
                                                if (n_sb_e <= 1) {
                                                    ht_p[static_cast<std::size_t>(b0)] += add0;
                                                    ht_p[static_cast<std::size_t>(b0 + 1)] += add1;
                                                    qt_p[0] = 1;
                                                } else {
                                                    double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                    double* row1 = row0 + n_f_e;
                                                    row0[b0] += add0 * wq0_0; row0[b0 + 1] += add1 * wq0_0;
                                                    row1[b0] += add0 * wq1_0; row1[b0 + 1] += add1 * wq1_0;
                                                    qt_p[static_cast<std::size_t>(q0_0)] = 1; qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                                }
                                            }
                                        } else if (bp >= 0 && bp + 1 < n_f_e) {
                                            const double wb1_p = frp - static_cast<double>(bp);
                                            const double wb0_p = 1.0 - wb1_p;
                                            if (n_sb_e <= 1) {
                                                ht_p[static_cast<std::size_t>(b0)] -= sp.w0 * wb0_0;
                                                ht_p[static_cast<std::size_t>(b0 + 1)] -= sp.w0 * wb1_0;
                                                ht_p[static_cast<std::size_t>(bp)] += wp_g * wb0_p;
                                                ht_p[static_cast<std::size_t>(bp + 1)] += wp_g * wb1_p;
                                                qt_p[0] = 1;
                                            } else {
                                                double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                double* row1 = row0 + n_f_e;
                                                row0[b0] -= sp.w0 * wq0_0 * wb0_0; row0[b0 + 1] -= sp.w0 * wq0_0 * wb1_0;
                                                row1[b0] -= sp.w0 * wq1_0 * wb0_0; row1[b0 + 1] -= sp.w0 * wq1_0 * wb1_0;
                                                row0[bp] += wp_g * wq0_0 * wb0_p; row0[bp + 1] += wp_g * wq0_0 * wb1_p;
                                                row1[bp] += wp_g * wq1_0 * wb0_p; row1[bp + 1] += wp_g * wq1_0 * wb1_p;
                                                qt_p[static_cast<std::size_t>(q0_0)] = 1; qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                            }
                                        }
                                    }
                                    return;
                                }
                            }
                            for (std::size_t gc = 0; gc < kg; ++gc) {
                                const bool same_w_g = has_col_b ? (sws[gc] != 0) : true;
                                const double wp_g = has_col_b ? wps[gc] : sp.w0;
                                if (cps[gc].x == sp.c0x && cps[gc].y == sp.c0y && cps[gc].z == sp.c0z) {
                                    if (!same_w_g && in0) {
                                        double* ht_p = ht_f + gc * hist_sz;
                                        std::uint8_t* qt_p = qt_f + gc * static_cast<std::size_t>(n_sb_e);
                                        if (base_use_lut) bin_lut_g(ht_p, qt_p, r0, idx_l, wp_g - sp.w0);
                                        else bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, wp_g - sp.w0);
                                    }
                                    continue;
                                }
                                const double dxp = cps[gc].x + sx, dyp = cps[gc].y + sy, dzp = cps[gc].z + sz;
                                const double d2_p = dxp * dxp + dyp * dyp + dzp * dzp;
                                const bool inp = (d2_p > 1e-10 && d2_p <= r2_max);
                                if (!in0 && !inp) continue;
                                double* ht_p = ht_f + gc * hist_sz;
                                std::uint8_t* qt_p = qt_f + gc * static_cast<std::size_t>(n_sb_e);
                                if (in0 && inp) {
                                    const double dd2 = d2_p - d2_0;
                                    if (dd2 == 0.0) {
                                        if (!same_w_g) {
                                            if (base_use_lut) bin_lut_g(ht_p, qt_p, r0, idx_l, wp_g - sp.w0);
                                            else bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, wp_g - sp.w0);
                                        }
                                        continue;
                                    }
                                    const double rp = (std::abs(dd2) <= 1e-3 * d2_0) ? (r0 + (dd2 / (2.0 * r0)) * (1.0 - dd2 / (4.0 * d2_0))) : std::sqrt(d2_p);
                                    const double frp = rp * inv_dr;
                                    const std::int64_t bp = static_cast<std::int64_t>(frp);
                                    if (b0_in && b0 == bp && (base_use_lut ? (flat_sig || rp >= r_flat_lim) : (std::abs(rp - r0) <= 1e-3))) {
                                        const double dw = sp.w0 * (frp - fr0);
                                        if (same_w_g) {
                                            if (n_sb_e <= 1) {
                                                ht_p[static_cast<std::size_t>(b0)] -= dw;
                                                ht_p[static_cast<std::size_t>(b0 + 1)] += dw;
                                                qt_p[0] = 1;
                                            } else {
                                                double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                double* row1 = row0 + n_f_e;
                                                row0[b0] -= dw * wq0_0; row0[b0 + 1] += dw * wq0_0;
                                                row1[b0] -= dw * wq1_0; row1[b0 + 1] += dw * wq1_0;
                                                qt_p[static_cast<std::size_t>(q0_0)] = 1; qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                            }
                                        } else {
                                            const double dwp = wp_g - sp.w0;
                                            const double wb1_p = frp - static_cast<double>(b0);
                                            const double wb0_p = 1.0 - wb1_p;
                                            const double add0 = dwp * wb0_p - dw;
                                            const double add1 = dwp * wb1_p + dw;
                                            if (n_sb_e <= 1) {
                                                ht_p[static_cast<std::size_t>(b0)] += add0;
                                                ht_p[static_cast<std::size_t>(b0 + 1)] += add1;
                                                qt_p[0] = 1;
                                            } else {
                                                double* row0 = ht_p + static_cast<std::size_t>(q0_0) * static_cast<std::size_t>(n_f_e);
                                                double* row1 = row0 + n_f_e;
                                                row0[b0] += add0 * wq0_0; row0[b0 + 1] += add1 * wq0_0;
                                                row1[b0] += add0 * wq1_0; row1[b0 + 1] += add1 * wq1_0;
                                                qt_p[static_cast<std::size_t>(q0_0)] = 1; qt_p[static_cast<std::size_t>(q0_0 + 1)] = 1;
                                            }
                                        }
                                    } else {
                                        if (flat_sig || (has_flat_tail && rp >= r_flat_lim)) bin_lut_g(ht_p, qt_p, rp, idx_l, wp_g);
                                        else if (!base_use_lut && std::abs(rp - r0) <= 1e-3) bin_sv_g(ht_p, qt_p, rp, q0_0, wq0_0, wq1_0, wp_g);
                                        else {
                                            std::int64_t q0_p = 0; double wq0_p = 1.0, wq1_p = 0.0;
                                            q_weights_for_sv(calc_sig_nonflat_g(rp, s1, s2, is_eq0), q0_p, wq0_p, wq1_p);
                                            bin_sv_g(ht_p, qt_p, rp, q0_p, wq0_p, wq1_p, wp_g);
                                        }
                                        bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, -sp.w0);
                                    }
                                } else if (inp) {
                                    const double rp = std::sqrt(d2_p);
                                    if (flat_sig || (has_flat_tail && rp >= r_flat_lim)) bin_lut_g(ht_p, qt_p, rp, idx_l, wp_g);
                                    else {
                                        std::int64_t q0_p = 0; double wq0_p = 1.0, wq1_p = 0.0;
                                        q_weights_for_sv(calc_sig_nonflat_g(rp, s1, s2, is_eq0), q0_p, wq0_p, wq1_p);
                                        bin_sv_g(ht_p, qt_p, rp, q0_p, wq0_p, wq1_p, wp_g);
                                    }
                                } else {
                                    bin_sv_g(ht_p, qt_p, r0, q0_0, wq0_0, wq1_0, -sp.w0);
                                }
                            }
                        };
                        std::vector<double>* h_tls_ptr = h_tls_f.data();
                        std::vector<std::uint8_t>* qb_tls_ptr = qb_tls_f.data();
#pragma omp parallel num_threads(nthreads_g)
                        {
                            const int tid = omp_get_thread_num();
                            double* ht_f = h_tls_ptr[static_cast<std::size_t>(tid)].data();
                            std::uint8_t* qt_f = qb_tls_ptr[static_cast<std::size_t>(tid)].data();
#pragma omp for schedule(static, 4)
                            for (std::ptrdiff_t p_s = 0; p_s < static_cast<std::ptrdiff_t>(n_sub); ++p_s) {
                                const std::size_t p = static_cast<std::size_t>(p_s);
                                const SubPairG& sp = sub_pairs_g[p];
                                const CpVec* cps = cp_vecs.data() + p * kg;
                                const double* wps = has_col_b ? (wp_vecs.data() + p * kg) : nullptr;
                                const std::uint8_t* sws = has_col_b ? (same_w_vecs.data() + p * kg) : nullptr;
                                if (n_zero_sh > 0 && !sp.sa) {
                                    for (std::size_t zc = 0; zc < n_zero_sh; ++zc) {
                                        process_pair_shift_f(ht_f, qt_f, sp, cps, wps, sws, 0.0, 0.0, 0.0, true);
                                    }
                                }
                                const double lim_sn2 = sp.max_sh2;
                                for (std::size_t s_idx = 0; s_idx < n_sh_act; ++s_idx) {
                                    const PdfActiveShift& sh = sh_act[s_idx];
                                    if (sh.sn2 > lim_sn2) break;
                                    process_pair_shift_f(ht_f, qt_f, sp, cps, wps, sws, sh.sx, sh.sy, sh.sz, false);
                                }
                            }
                        }
                        {
                            const std::size_t n_qtot = kg * static_cast<std::size_t>(n_sb_e);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads_g) if(n_qtot >= 4)
                            for (std::ptrdiff_t q_s = 0; q_s < static_cast<std::ptrdiff_t>(n_qtot); ++q_s) {
                                const std::size_t q_i = static_cast<std::size_t>(q_s);
                                bool any_t = false;
                                for (int tid = 0; tid < nthreads_g; ++tid) {
                                    if (qb_tls_ptr[static_cast<std::size_t>(tid)][q_i]) { any_t = true; break; }
                                }
                                if (!any_t) continue;
                                qt_all[q_i] = 1;
                                double* dst_q = ht_all + q_i * static_cast<std::size_t>(n_f_e);
                                for (int tid = 0; tid < nthreads_g; ++tid) {
                                    if (!qb_tls_ptr[static_cast<std::size_t>(tid)][q_i]) continue;
                                    qb_tls_ptr[static_cast<std::size_t>(tid)][q_i] = 0;
                                    double* src_q = h_tls_ptr[static_cast<std::size_t>(tid)].data() + q_i * static_cast<std::size_t>(n_f_e);
                                    for (std::int64_t b = 0; b < n_f_e; ++b) {
                                        dst_q[b] += src_q[b];
                                        src_q[b] = 0.0;
                                    }
                                }
                            }
                        }
#else
                        for (std::size_t p = 0; p < n_sub; ++p) {
                            const SubPairG& sp = sub_pairs_g[p];
                            const CpVec* cps = cp_vecs.data() + p * kg;
                            const double* wps = has_col_b ? (wp_vecs.data() + p * kg) : nullptr;
                            const std::uint8_t* sws = has_col_b ? (same_w_vecs.data() + p * kg) : nullptr;
                            if (n_zero_sh > 0 && !sp.sa) {
                                for (std::size_t zc = 0; zc < n_zero_sh; ++zc) {
                                    process_pair_shift_g(sp, cps, wps, sws, 0.0, 0.0, 0.0, true);
                                }
                            }
                            const double lim_sn2 = sp.max_sh2;
                            for (std::size_t s_idx = 0; s_idx < n_sh_act; ++s_idx) {
                                const PdfActiveShift& sh = sh_act[s_idx];
                                if (sh.sn2 > lim_sn2) break;
                                process_pair_shift_g(sp, cps, wps, sws, sh.sx, sh.sy, sh.sz, false);
                            }
                        }
#endif
                    } else {
                        for (std::size_t p = 0; p < n_sub; ++p) {
                            const SubPairG& sp = sub_pairs_g[p];
                            const CpVec* cps = cp_vecs.data() + p * kg;
                            const double* wps = has_col_b ? (wp_vecs.data() + p * kg) : nullptr;
                            const std::uint8_t* sws = has_col_b ? (same_w_vecs.data() + p * kg) : nullptr;
                            if (n_zero_sh > 0 && !sp.sa) {
                                for (std::size_t zc = 0; zc < n_zero_sh; ++zc) {
                                    process_pair_shift_g(sp, cps, wps, sws, 0.0, 0.0, 0.0, true);
                                }
                            }
                            const double lim_sn2 = sp.max_sh2;
                            for (std::size_t s_idx = 0; s_idx < n_sh_act; ++s_idx) {
                                const PdfActiveShift& sh = sh_act[s_idx];
                                if (sh.sn2 > lim_sn2) break;
                                process_pair_shift_g(sp, cps, wps, sws, sh.sx, sh.sy, sh.sz, false);
                            }
                        }
                    }

                    if (!outer_omp_g && kg >= 2 && nthreads_g > 1) {
#ifdef _OPENMP
                        std::vector<std::pair<std::size_t, std::int64_t>> fft_tasks;
                        fft_tasks.reserve(kg * static_cast<std::size_t>(n_sb_e));
                        for (std::size_t gc = 0; gc < kg; ++gc) {
                            const std::uint8_t* qt_p = qt_all + gc * static_cast<std::size_t>(n_sb_e);
                            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                                if (qt_p[static_cast<std::size_t>(qb)]) {
                                    fft_tasks.emplace_back(gc, qb);
                                }
                            }
                        }
                        if (fft_tasks.empty()) {
                            for (std::size_t gc = 0; gc < kg; ++gc) {
                                std::fill_n(out_ptr + grp[gc] * n_pts, n_pts, 0.0);
                            }
                            continue;
                        }
                        std::vector<std::vector<std::complex<double>>> spec_sum_tls(
                            static_cast<std::size_t>(nthreads_g),
                            std::vector<std::complex<double>>(kg * n_spec_e, std::complex<double>(0.0, 0.0))
                        );
                        std::vector<std::uint8_t> gc_any_tls(static_cast<std::size_t>(nthreads_g) * kg, 0);
#pragma omp parallel num_threads(nthreads_g)
                        {
                            const int tid = omp_get_thread_num();
                            std::vector<std::complex<double>> spec_h_l(n_spec_e);
                            std::complex<double>* sum_loc = spec_sum_tls[static_cast<std::size_t>(tid)].data();
                            std::uint8_t* any_loc = gc_any_tls.data() + static_cast<std::size_t>(tid) * kg;
#pragma omp for schedule(dynamic, 1)
                            for (std::ptrdiff_t ti = 0; ti < static_cast<std::ptrdiff_t>(fft_tasks.size()); ++ti) {
                                const std::size_t gc = fft_tasks[static_cast<std::size_t>(ti)].first;
                                const std::int64_t qb = fft_tasks[static_cast<std::size_t>(ti)].second;
                                double* hq = ht_all + (gc * static_cast<std::size_t>(n_sb_e) + static_cast<std::size_t>(qb)) * static_cast<std::size_t>(n_f_e);
                                bool any_nz = false;
                                for (std::int64_t b = 0; b < n_f_e; ++b) {
                                    if (hq[b] != 0.0) { any_nz = true; break; }
                                }
                                if (!any_nz) {
                                    std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                                    continue;
                                }
                                any_loc[gc] = 1;
                                const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                                pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h_l.data());
                                std::complex<double>* dst_s = sum_loc + gc * n_spec_e;
                                for (std::size_t s = 0; s < n_spec_e; ++s) {
                                    dst_s[s] += spec_h_l[s] * spec_k_qb[s];
                                }
                                std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                            }
                            std::vector<std::complex<double>> spec_tot_l(n_spec_e);
                            std::vector<double> conv_buf_l(n_fft_e);
#pragma omp for schedule(static, 1)
                            for (std::ptrdiff_t gc_s = 0; gc_s < static_cast<std::ptrdiff_t>(kg); ++gc_s) {
                                const std::size_t gc = static_cast<std::size_t>(gc_s);
                                const std::size_t col_k = grp[gc];
                                double* dst_row = out_ptr + col_k * n_pts;
                                bool has_any_gc = false;
                                for (int t = 0; t < nthreads_g; ++t) {
                                    if (gc_any_tls[static_cast<std::size_t>(t) * kg + gc]) { has_any_gc = true; break; }
                                }
                                if (!has_any_gc) {
                                    std::fill_n(dst_row, n_pts, 0.0);
                                    continue;
                                }
                                std::fill(spec_tot_l.begin(), spec_tot_l.end(), std::complex<double>(0.0, 0.0));
                                for (int t = 0; t < nthreads_g; ++t) {
                                    const std::complex<double>* sl = spec_sum_tls[static_cast<std::size_t>(t)].data() + gc * n_spec_e;
                                    for (std::size_t s = 0; s < n_spec_e; ++s) {
                                        spec_tot_l[s] += sl[s];
                                    }
                                }
                                pocketfft::irfft_1d(spec_tot_l.data(), n_fft_e, conv_buf_l.data());
                                const double* conv_tot = conv_buf_l.data() + static_cast<std::size_t>(pad_e);
                                for (std::size_t k = 0; k < n_pts; ++k) {
                                    const double rv = r_pts[k];
                                    if (rv < 0.0 || rv > r_fine_max) { dst_row[k] = 0.0; continue; }
                                    const double fr = rv * inv_dr;
                                    std::int64_t b0 = static_cast<std::int64_t>(fr);
                                    if (b0 >= n_f_e - 1) dst_row[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                                    else {
                                        const double alpha = fr - static_cast<double>(b0);
                                        const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                                        dst_row[k] = y0 + alpha * (conv_tot[static_cast<std::size_t>(b0 + 1)] - y0);
                                    }
                                }
                            }
                        }
                        continue;
#endif
                    }

                    for (std::size_t gc = 0; gc < kg; ++gc) {
                        const std::size_t col_k = grp[gc];
                        double* dst_row = out_ptr + col_k * n_pts;
                        double* ht_p = ht_all + gc * hist_sz;
                        std::uint8_t* qt_p = qt_all + gc * static_cast<std::size_t>(n_sb_e);
                        if (site_use_direct_conv) {
                            const std::int64_t conv_lim = std::min<std::int64_t>(n_f_e, b_site_hi + pad_e + 1);
                            std::fill_n(conv_buf.data(), static_cast<std::size_t>(conv_lim), 0.0);
                            bool any_qb = false;
                            for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                                if (!qt_p[static_cast<std::size_t>(qb)]) continue;
                                double* hq = ht_p + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                                std::int64_t nz_lo = -1, nz_hi = 0;
                                for (std::int64_t b = 0; b < b_site_hi; ++b) {
                                    if (hq[b] != 0.0) { nz_lo = b; break; }
                                }
                                if (nz_lo < 0) continue;
                                for (std::int64_t b = b_site_hi; b-- > nz_lo;) {
                                    if (hq[b] != 0.0) { nz_hi = b + 1; break; }
                                }
                                any_qb = true;
                                const double* kp = kern_flat_sfd + static_cast<std::size_t>(qb) * kern_stride_sfd;
                                apply_pdf_stream_kern_direct(hq, nz_lo, nz_hi, n_f_e, pad_e, kp, conv_buf.data());
                                std::fill_n(hq + static_cast<std::size_t>(nz_lo), static_cast<std::size_t>(nz_hi - nz_lo), 0.0);
                            }
                            if (!any_qb) {
                                std::fill_n(dst_row, n_pts, 0.0);
                                continue;
                            }
                            const double* conv_tot = conv_buf.data();
                            for (std::size_t k = 0; k < n_pts; ++k) {
                                const double rv = r_pts[k];
                                if (rv < 0.0 || rv > r_fine_max) {
                                    dst_row[k] = 0.0;
                                    continue;
                                }
                                const double fr = rv * inv_dr;
                                std::int64_t b0 = static_cast<std::int64_t>(fr);
                                if (b0 >= n_f_e - 1) {
                                    dst_row[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                                } else {
                                    const double alpha = fr - static_cast<double>(b0);
                                    const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                                    const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                                    dst_row[k] = y0 + alpha * (y1 - y0);
                                }
                            }
                            continue;
                        }
                        bool any_qb = false;
                        std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                        for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                            if (!qt_p[static_cast<std::size_t>(qb)]) continue;
                            double* hq = ht_p + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                            bool any_nz = false;
                            for (std::int64_t b = 0; b < b_site_hi; ++b) {
                                if (hq[b] != 0.0) { any_nz = true; break; }
                            }
                            if (!any_nz) {
                                continue;
                            }
                            any_qb = true;
                            const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                            pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                            for (std::size_t s = 0; s < n_spec_e; ++s) {
                                spec_sum[s] += spec_h[s] * spec_k_qb[s];
                            }
                            std::fill_n(hq, static_cast<std::size_t>(b_site_hi), 0.0);
                        }
                        if (!any_qb) {
                            std::fill_n(dst_row, n_pts, 0.0);
                            continue;
                        }
                        pocketfft::irfft_1d(spec_sum.data(), n_fft_e, conv_buf.data());
                        const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);
                        for (std::size_t k = 0; k < n_pts; ++k) {
                            const double rv = r_pts[k];
                            if (rv < 0.0 || rv > r_fine_max) {
                                dst_row[k] = 0.0;
                                continue;
                            }
                            const double fr = rv * inv_dr;
                            std::int64_t b0 = static_cast<std::int64_t>(fr);
                            if (b0 >= n_f_e - 1) {
                                dst_row[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                            } else {
                                const double alpha = fr - static_cast<double>(b0);
                                const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                                const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                                dst_row[k] = y0 + alpha * (y1 - y0);
                            }
                        }
                    }
                }
            }
        } else {

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
            std::vector<double> cart_p(n_at * 3);
            std::vector<double> b_p_buf(n_at);
            std::vector<std::uint8_t> in_mod(n_at, 0);
            std::vector<std::size_t> rows_a;
            std::vector<std::size_t> rows_o;
            std::vector<SubPair> sub_pairs;
            std::vector<double> h_tot;
            std::vector<std::uint8_t> qb_touched(static_cast<std::size_t>(n_sb_e), 0);
            std::vector<std::complex<double>> spec_h(n_spec_e);
            std::vector<std::complex<double>> spec_sum(n_spec_e);
            std::vector<double> conv_buf(n_fft_e);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t k_s = 0; k_s < static_cast<std::ptrdiff_t>(n_cols); ++k_s) {
                const std::size_t col_k = static_cast<std::size_t>(k_s);
                const std::int64_t m_beg = c_moffs[col_k];
                const std::int64_t m_end = c_moffs[col_k + 1];
                const std::int64_t s_beg = c_soffs[col_k];
                const std::int64_t s_end = c_soffs[col_k + 1];
                double* dst_row = out_ptr + col_k * n_pts;

                if ((m_beg >= m_end || s_beg >= s_end) && !has_col_b) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }

                std::memcpy(cart_p.data(), cart_base.data(), n_at * 3 * sizeof(double));
                const double* b_cur = has_col_b ? (col_b_ptr + col_k * n_at) : b_ptr;
                std::fill(in_mod.begin(), in_mod.end(), 0);
                rows_a.clear();
                for (std::int64_t m = m_beg; m < m_end; ++m) {
                    const std::size_t a = static_cast<std::size_t>(c_matoms[m]);
                    if (a < n_at) {
                        const double fx = c_mxyz[m * 3 + 0];
                        const double fy = c_mxyz[m * 3 + 1];
                        const double fz = c_mxyz[m * 3 + 2];
                        cart_p[a * 3 + 0] = fx * L[0] + fy * L[1] + fz * L[2];
                        cart_p[a * 3 + 1] = fx * L[3] + fy * L[4] + fz * L[5];
                        cart_p[a * 3 + 2] = fx * L[6] + fy * L[7] + fz * L[8];
                        if (!in_mod[a]) {
                            in_mod[a] = 1;
                            rows_a.push_back(a);
                        }
                    }
                }
                if (has_col_b) {
                    for (std::size_t a = 0; a < n_at; ++a) {
                        if (std::abs(b_cur[a] - b_ptr[a]) > 1e-15) {
                            if (!in_mod[a]) {
                                in_mod[a] = 1;
                                rows_a.push_back(a);
                            }
                        }
                    }
                }
                if (rows_a.empty()) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }
                rows_o.clear();
                for (std::size_t a = 0; a < n_at; ++a) {
                    if (!in_mod[a]) rows_o.push_back(a);
                }

                sub_pairs.clear();
                sub_pairs.reserve(rows_a.size() * n_at + (shifts_symm_ok ? 0 : rows_o.size() * rows_a.size()));
                auto push_sub = [&](std::size_t ai, std::size_t aj, double mult) {
                    const std::int64_t si_v = sidx_ptr[ai];
                    const std::int64_t sj_v = sidx_ptr[aj];
                    if (partial_mode == 1) {
                        if (!(pm1_ptr[si_v] || pm1_ptr[sj_v])) return;
                    } else if (partial_mode == 2) {
                        if (!((pm1_ptr[si_v] && pm2_ptr[sj_v]) || (pm2_ptr[si_v] && pm1_ptr[sj_v]))) return;
                    }
                    const double c0x = cart_base[aj * 3 + 0] - cart_base[ai * 3 + 0];
                    const double c0y = cart_base[aj * 3 + 1] - cart_base[ai * 3 + 1];
                    const double c0z = cart_base[aj * 3 + 2] - cart_base[ai * 3 + 2];
                    const double cpx = cart_p[aj * 3 + 0] - cart_p[ai * 3 + 0];
                    const double cpy = cart_p[aj * 3 + 1] - cart_p[ai * 3 + 1];
                    const double cpz = cart_p[aj * 3 + 2] - cart_p[ai * 3 + 2];
                    const double w0_v = mult * b_ptr[ai] * b_ptr[aj] * inv_denom;
                    const double wp_v = mult * b_cur[ai] * b_cur[aj] * inv_denom;
                    if (std::abs(wp_v - w0_v) <= 1e-15 &&
                        std::abs(cpx - c0x) + std::abs(cpy - c0y) + std::abs(cpz - c0z) <= 1e-15) {
                        return;
                    }
                    const double c0_n = std::sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
                    const double cp_n = std::sqrt(cpx * cpx + cpy * cpy + cpz * cpz);
                    const double lim_r = r_max_lim + std::max(c0_n, cp_n) + 1e-6;
                    sub_pairs.push_back(SubPair{
                        c0x, c0y, c0z, w0_v,
                        cpx, cpy, cpz, wp_v,
                        lim_r * lim_r,
                        si_v, sj_v,
                        (ai == aj),
                        (op_ptr[ai] == op_ptr[aj]),
                        std::abs(wp_v - w0_v) <= 1e-15
                    });
                };

                if (shifts_symm_ok) {
                    const std::size_t na = rows_a.size();
                    for (std::size_t ka = 0; ka < na; ++ka) {
                        const std::size_t ai = rows_a[ka];
                        for (std::size_t kb = ka; kb < na; ++kb) {
                            push_sub(ai, rows_a[kb], (ka == kb) ? 1.0 : 2.0);
                        }
                        for (std::size_t aj : rows_o) {
                            push_sub(ai, aj, 2.0);
                        }
                    }
                } else {
                    for (std::size_t ai : rows_a) {
                        for (std::size_t aj = 0; aj < n_at; ++aj) {
                            push_sub(ai, aj, 1.0);
                        }
                    }
                    for (std::size_t ai : rows_o) {
                        for (std::size_t aj : rows_a) {
                            push_sub(ai, aj, 1.0);
                        }
                    }
                }

                if (h_tot.size() < hist_sz) {
                    h_tot.resize(hist_sz, 0.0);
                }
                std::fill(qb_touched.begin(), qb_touched.end(), 0);
                double* ht_ptr = h_tot.data();
                std::uint8_t* qt_ptr = qb_touched.data();

                auto bin_one = [&](double rv, double sv, double w_scaled) {
                    if (rv < 0.0) return;
                    const double fr = rv * inv_dr;
                    const std::int64_t b0 = static_cast<std::int64_t>(fr);
                    if (b0 + 1 >= n_f_e) return;
                    const double wb1 = fr - static_cast<double>(b0);
                    const double wb0 = 1.0 - wb1;
                    if (n_sb_e <= 1) {
                        ht_ptr[static_cast<std::size_t>(b0)] += w_scaled * wb0;
                        ht_ptr[static_cast<std::size_t>(b0 + 1)] += w_scaled * wb1;
                        qt_ptr[0] = 1;
                    } else {
                        const double fs = (sv - sig_min_e) * inv_ds_e;
                        std::int64_t q0;
                        double wq1;
                        if (fs <= 0.0) {
                            q0 = 0;
                            wq1 = 0.0;
                        } else if (fs >= static_cast<double>(n_sb_e - 1)) {
                            q0 = n_sb_e - 2;
                            wq1 = 1.0;
                        } else {
                            q0 = static_cast<std::int64_t>(fs);
                            wq1 = fs - static_cast<double>(q0);
                        }
                        const double wq0 = 1.0 - wq1;
                        double* row0 = ht_ptr + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                        double* row1 = row0 + n_f_e;
                        row0[b0] += w_scaled * wq0 * wb0;
                        row0[b0 + 1] += w_scaled * wq0 * wb1;
                        row1[b0] += w_scaled * wq1 * wb0;
                        row1[b0 + 1] += w_scaled * wq1 * wb1;
                        qt_ptr[static_cast<std::size_t>(q0)] = 1;
                        qt_ptr[static_cast<std::size_t>(q0 + 1)] = 1;
                    }
                };

                auto bin_one_lut = [&](double rv, std::size_t idx_l, double w_scaled) {
                    if (rv < 0.0) return;
                    const double fr = rv * inv_dr;
                    const std::int64_t b0 = static_cast<std::int64_t>(fr);
                    if (b0 + 1 >= n_f_e) return;
                    const double wb1 = fr - static_cast<double>(b0);
                    const double wb0 = 1.0 - wb1;
                    if (n_sb_e <= 1) {
                        ht_ptr[static_cast<std::size_t>(b0)] += w_scaled * wb0;
                        ht_ptr[static_cast<std::size_t>(b0 + 1)] += w_scaled * wb1;
                        qt_ptr[0] = 1;
                    } else {
                        const std::int64_t q0 = q0_lut[idx_l];
                        const double wq0 = wq0_lut[idx_l];
                        const double wq1 = wq1_lut[idx_l];
                        double* row0 = ht_ptr + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                        double* row1 = row0 + n_f_e;
                        row0[b0] += w_scaled * wq0 * wb0;
                        row0[b0 + 1] += w_scaled * wq0 * wb1;
                        row1[b0] += w_scaled * wq1 * wb0;
                        row1[b0 + 1] += w_scaled * wq1 * wb1;
                        qt_ptr[static_cast<std::size_t>(q0)] = 1;
                        qt_ptr[static_cast<std::size_t>(q0 + 1)] = 1;
                    }
                };

                auto calc_sig_nonflat = [&](double r, std::size_t s1, std::size_t s2, bool is_eq0) -> double {
                    double b1, b2;
                    if (n_grid <= 1) {
                        b1 = v_mat[s1 * n_grid];
                        b2 = v_mat[s2 * n_grid];
                    } else {
                        const double pos = std::clamp((r - r_lo) * inv_du, 0.0, max_pos);
                        const std::size_t kg = std::min(static_cast<std::size_t>(pos), max_k);
                        const double tg = pos - static_cast<double>(kg);
                        const double* row1 = v_mat + s1 * n_grid;
                        const double* row2 = v_mat + s2 * n_grid;
                        b1 = row1[kg] + tg * (row1[kg + 1] - row1[kg]);
                        b2 = row2[kg] + tg * (row2[kg + 1] - row2[kg]);
                    }
                    double sig = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
                    if (n_rules > 0) {
                        for (std::size_t rl = 0; rl < n_rules; ++rl) {
                            if (r_eq0[rl] && !is_eq0) continue;
                            const std::uint8_t* m1 = m1_base + rl * n_sites;
                            const std::uint8_t* m2 = m2_base + rl * n_sites;
                            if (!((m1[s1] && m2[s2]) || (m2[s1] && m1[s2]))) continue;
                            if (r_isx[rl]) {
                                double fw;
                                if (n_pr_grid <= 1) {
                                    fw = r_luts[rl * n_pr_grid];
                                } else {
                                    const double pos_r = std::clamp((r - r_rlo[rl]) * r_idu[rl], 0.0, max_pos_pr);
                                    const std::size_t kr = std::min(static_cast<std::size_t>(pos_r), max_kr_pr);
                                    const double tr = pos_r - static_cast<double>(kr);
                                    const double* lut = r_luts + rl * n_pr_grid;
                                    fw = lut[kr] + tr * (lut[kr + 1] - lut[kr]);
                                }
                                sig = std::max(1e-5, fw * inv_2s2l2);
                            } else {
                                sig = std::max(1e-5, r_cst[rl] * inv_2s2l2);
                            }
                        }
                    }
                    return sig;
                };

                auto process_pair_shift = [&](const SubPair& sp, double sx, double sy, double sz, bool z_sh) {
                    const double dx0 = sp.c0x + sx;
                    const double dy0 = sp.c0y + sy;
                    const double dz0 = sp.c0z + sz;
                    const double d2_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                    const double dxp = sp.cpx + sx;
                    const double dyp = sp.cpy + sy;
                    const double dzp = sp.cpz + sz;
                    const double d2_p = dxp * dxp + dyp * dyp + dzp * dzp;
                    const bool in0 = (d2_0 > 1e-10 && d2_0 <= r2_max);
                    const bool inp = (d2_p > 1e-10 && d2_p <= r2_max);
                    if (!in0 && !inp) return;

                    const std::size_t s1 = static_cast<std::size_t>(sp.si);
                    const std::size_t s2 = static_cast<std::size_t>(sp.sj);
                    if (flat_sig) {
                        const std::size_t idx_l = s1 * n_sites + s2;
                        if (in0 && inp) {
                            const double r0 = std::sqrt(d2_0);
                            const double dd2 = d2_p - d2_0;
                            const double rp = (std::abs(dd2) <= 1e-3 * d2_0)
                                ? (r0 + (dd2 / (2.0 * r0)) * (1.0 - dd2 / (4.0 * d2_0)))
                                : std::sqrt(d2_p);
                            const double fr0 = r0 * inv_dr;
                            const double frp = rp * inv_dr;
                            const std::int64_t b0 = (fr0 >= 0.0) ? static_cast<std::int64_t>(fr0) : -1;
                            const std::int64_t bp = (frp >= 0.0) ? static_cast<std::int64_t>(frp) : -1;
                            if (b0 == bp && b0 >= 0 && b0 + 1 < n_f_e) {
                                const double dw = sp.w0 * (frp - fr0);
                                if (n_sb_e <= 1) {
                                    ht_ptr[static_cast<std::size_t>(b0)] -= dw;
                                    ht_ptr[static_cast<std::size_t>(b0 + 1)] += dw;
                                    qt_ptr[0] = 1;
                                } else {
                                    const std::int64_t q0 = q0_lut[idx_l];
                                    const double wq0 = wq0_lut[idx_l];
                                    const double wq1 = wq1_lut[idx_l];
                                    double* row0 = ht_ptr + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                                    double* row1 = row0 + n_f_e;
                                    row0[b0] -= dw * wq0;
                                    row0[b0 + 1] += dw * wq0;
                                    row1[b0] -= dw * wq1;
                                    row1[b0 + 1] += dw * wq1;
                                    qt_ptr[static_cast<std::size_t>(q0)] = 1;
                                    qt_ptr[static_cast<std::size_t>(q0 + 1)] = 1;
                                }
                                if (!sp.same_w) {
                                    bin_one_lut(rp, idx_l, sp.wp - sp.w0);
                                }
                            } else {
                                bin_one_lut(rp, idx_l, sp.wp);
                                bin_one_lut(r0, idx_l, -sp.w0);
                            }
                        } else if (inp) {
                            bin_one_lut(std::sqrt(d2_p), idx_l, sp.wp);
                        } else {
                            bin_one_lut(std::sqrt(d2_0), idx_l, -sp.w0);
                        }
                    } else {
                        const bool is_eq0 = (z_sh && sp.so);
                        if (in0 && inp) {
                            const double r0 = std::sqrt(d2_0);
                            const double dd2 = d2_p - d2_0;
                            const double rp = (std::abs(dd2) <= 1e-3 * d2_0)
                                ? (r0 + (dd2 / (2.0 * r0)) * (1.0 - dd2 / (4.0 * d2_0)))
                                : std::sqrt(d2_p);
                            if (has_flat_tail && r0 >= r_flat_lim && rp >= r_flat_lim) {
                                const std::size_t idx_l = s1 * n_sites + s2;
                                const double fr0 = r0 * inv_dr;
                                const double frp = rp * inv_dr;
                                const std::int64_t b0 = static_cast<std::int64_t>(std::floor(fr0));
                                const std::int64_t bp = static_cast<std::int64_t>(std::floor(frp));
                                if (b0 == bp && b0 >= 0 && b0 + 1 < n_f_e) {
                                    const double dw = sp.w0 * (frp - fr0);
                                    if (n_sb_e <= 1) {
                                        ht_ptr[static_cast<std::size_t>(b0)] -= dw;
                                        ht_ptr[static_cast<std::size_t>(b0 + 1)] += dw;
                                        qt_ptr[0] = 1;
                                    } else {
                                        const std::int64_t q0 = q0_lut[idx_l];
                                        const double wq0 = wq0_lut[idx_l];
                                        const double wq1 = wq1_lut[idx_l];
                                        double* row0 = ht_ptr + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                                        double* row1 = row0 + n_f_e;
                                        row0[b0] -= dw * wq0;
                                        row0[b0 + 1] += dw * wq0;
                                        row1[b0] -= dw * wq1;
                                        row1[b0 + 1] += dw * wq1;
                                        qt_ptr[static_cast<std::size_t>(q0)] = 1;
                                        qt_ptr[static_cast<std::size_t>(q0 + 1)] = 1;
                                    }
                                    if (!sp.same_w) {
                                        bin_one_lut(rp, idx_l, sp.wp - sp.w0);
                                    }
                                } else {
                                    bin_one_lut(rp, idx_l, sp.wp);
                                    bin_one_lut(r0, idx_l, -sp.w0);
                                }
                                return;
                            }
                            const double sv0 = calc_sig_nonflat(r0, s1, s2, is_eq0);
                            const double fr0 = r0 * inv_dr;
                            const double frp = rp * inv_dr;
                            const std::int64_t b0 = (fr0 >= 0.0) ? static_cast<std::int64_t>(fr0) : -1;
                            const std::int64_t bp = (frp >= 0.0) ? static_cast<std::int64_t>(frp) : -1;
                            if (b0 == bp && b0 >= 0 && b0 + 1 < n_f_e && std::abs(rp - r0) <= 1e-3) {
                                const double dw = sp.w0 * (frp - fr0);
                                if (n_sb_e <= 1) {
                                    ht_ptr[static_cast<std::size_t>(b0)] -= dw;
                                    ht_ptr[static_cast<std::size_t>(b0 + 1)] += dw;
                                    qt_ptr[0] = 1;
                                } else {
                                    const double fs = (sv0 - sig_min_e) * inv_ds_e;
                                    std::int64_t q0;
                                    double wq1;
                                    if (fs <= 0.0) {
                                        q0 = 0;
                                        wq1 = 0.0;
                                    } else if (fs >= static_cast<double>(n_sb_e - 1)) {
                                        q0 = n_sb_e - 2;
                                        wq1 = 1.0;
                                    } else {
                                        q0 = static_cast<std::int64_t>(fs);
                                        wq1 = fs - static_cast<double>(q0);
                                    }
                                    const double wq0 = 1.0 - wq1;
                                    double* row0 = ht_ptr + static_cast<std::size_t>(q0) * static_cast<std::size_t>(n_f_e);
                                    double* row1 = row0 + n_f_e;
                                    row0[b0] -= dw * wq0;
                                    row0[b0 + 1] += dw * wq0;
                                    row1[b0] -= dw * wq1;
                                    row1[b0 + 1] += dw * wq1;
                                    qt_ptr[static_cast<std::size_t>(q0)] = 1;
                                    qt_ptr[static_cast<std::size_t>(q0 + 1)] = 1;
                                }
                                if (!sp.same_w) {
                                    bin_one(rp, sv0, sp.wp - sp.w0);
                                }
                            } else {
                                const double svp = (std::abs(rp - r0) <= 1e-3) ? sv0 : calc_sig_nonflat(rp, s1, s2, is_eq0);
                                bin_one(rp, svp, sp.wp);
                                bin_one(r0, sv0, -sp.w0);
                            }
                        } else if (inp) {
                            const double rp = std::sqrt(d2_p);
                            bin_one(rp, calc_sig_nonflat(rp, s1, s2, is_eq0), sp.wp);
                        } else {
                            const double r0 = std::sqrt(d2_0);
                            bin_one(r0, calc_sig_nonflat(r0, s1, s2, is_eq0), -sp.w0);
                        }
                    }
                };

                // Direct dipole + non-dipole difference over all active shifts (zero Step 2 scan needed)
                const std::size_t n_sub = sub_pairs.size();
                for (std::size_t p = 0; p < n_sub; ++p) {
                    const SubPair& sp = sub_pairs[p];
                    if (n_zero_sh > 0 && !sp.sa) {
                        for (std::size_t zc = 0; zc < n_zero_sh; ++zc) {
                            process_pair_shift(sp, 0.0, 0.0, 0.0, true);
                        }
                    }
                    const double lim_sn2 = sp.max_sh2;
                    for (std::size_t s_idx = 0; s_idx < n_sh_act; ++s_idx) {
                        const PdfActiveShift& sh = sh_act[s_idx];
                        if (sh.sn2 > lim_sn2) break;
                        process_pair_shift(sp, sh.sx, sh.sy, sh.sz, false);
                    }
                }

                // 3) Convolve non-zero sigma bins and accumulate onto spec_sum -> 1 irfft
                bool any_qb = false;
                std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                    if (!qb_touched[static_cast<std::size_t>(qb)]) continue;
                    double* hq = ht_ptr + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                    bool any_nz = false;
                    for (std::int64_t b = 0; b < n_f_e; ++b) {
                        if (hq[b] != 0.0) {
                            any_nz = true;
                            break;
                        }
                    }
                    if (!any_nz) {
                        std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                        continue;
                    }
                    any_qb = true;
                    const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                    pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                    for (std::size_t s = 0; s < n_spec_e; ++s) {
                        spec_sum[s] += spec_h[s] * spec_k_qb[s];
                    }
                    std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                }
                if (!any_qb) {
                    std::fill_n(dst_row, n_pts, 0.0);
                    continue;
                }
                pocketfft::irfft_1d(spec_sum.data(), n_fft_e, conv_buf.data());
                const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);

                // 4) Interpolate onto r_sorted
                for (std::size_t k = 0; k < n_pts; ++k) {
                    const double rv = r_pts[k];
                    if (rv < 0.0 || rv > r_fine_max) {
                        dst_row[k] = 0.0;
                        continue;
                    }
                    const double fr = rv * inv_dr;
                    std::int64_t b0 = static_cast<std::int64_t>(std::floor(fr));
                    if (b0 >= n_f_e - 1) {
                        dst_row[k] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                    } else {
                        const double alpha = fr - static_cast<double>(b0);
                        const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                        const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                        dst_row[k] = y0 + alpha * (y1 - y0);
                    }
                }
            }
        }
        }
    }

    return out_mat;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> eval_pdf_occ_fd_cols_native(
    const NbArray1DConst<double>& r_ij_m,
    const NbArray1DConst<double>& sigma_ij_m,
    const NbArray1DConst<double>& w_bb_m,
    const NbArray1DConst<std::int64_t>& si_m,
    const NbArray1DConst<std::int64_t>& sj_m,
    std::int64_t n_sites,
    const NbArray1DConst<double>& r_sorted,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e,
    std::int64_t n_sb_e,
    std::int64_t n_f_e,
    const NbArray1DConst<std::int64_t>& col_site_idx,
    const NbArray1DConst<double>& col_ratio,
    const NbArray1DConst<double>& col_denom_p
) {
    const std::size_t n_pairs = r_ij_m.shape(0);
    const std::size_t n_pts = r_sorted.shape(0);
    const std::size_t n_cols = col_site_idx.shape(0);
    if (sigma_ij_m.shape(0) != n_pairs || w_bb_m.shape(0) != n_pairs ||
        si_m.shape(0) != n_pairs || sj_m.shape(0) != n_pairs ||
        col_ratio.shape(0) != n_cols || col_denom_p.shape(0) != n_cols ||
        n_sites < 1 || n_sb_e < 1 || n_f_e < 2 || dr_f_e <= 0.0) {
        throw std::invalid_argument("eval_pdf_occ_fd_cols_native invalid arguments");
    }
    auto out_mat = make_numpy_2d<double>(n_cols, n_pts);
    if (n_cols == 0 || n_pts == 0 || n_pairs == 0) {
        return out_mat;
    }

    {
        nb::gil_scoped_release release;
        const double* rp = r_ij_m.data();
        const double* sp = sigma_ij_m.data();
        const double* wp = w_bb_m.data();
        const std::int64_t* sip = si_m.data();
        const std::int64_t* sjp = sj_m.data();
        const double* r_pts = r_sorted.data();
        const std::int64_t* c_sidx = col_site_idx.data();
        const double* c_rat = col_ratio.data();
        const double* c_den = col_denom_p.data();
        double* out_ptr = out_mat.data();

        const std::size_t ns = static_cast<std::size_t>(n_sites);
        std::vector<std::size_t> site_cnt(ns, 0);
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t s1 = static_cast<std::size_t>(sip[p]);
            const std::size_t s2 = static_cast<std::size_t>(sjp[p]);
            if (s1 < ns) site_cnt[s1] += 1;
            if (s2 < ns && s2 != s1) site_cnt[s2] += 1;
        }
        std::vector<std::size_t> site_offs(ns + 1, 0);
        for (std::size_t s = 0; s < ns; ++s) site_offs[s + 1] = site_offs[s] + site_cnt[s];
        std::vector<std::size_t> site_cur = site_offs;
        std::vector<std::size_t> site_pair_idx(site_offs[ns]);
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t s1 = static_cast<std::size_t>(sip[p]);
            const std::size_t s2 = static_cast<std::size_t>(sjp[p]);
            if (s1 < ns) site_pair_idx[site_cur[s1]++] = p;
            if (s2 < ns && s2 != s1) site_pair_idx[site_cur[s2]++] = p;
        }

        const std::int64_t pad_e = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e + 1));
        const std::size_t n_spec_e = n_fft_e / 2 + 1;
        std::shared_ptr<const std::vector<std::complex<double>>> spec_k_all = get_or_build_spec_k_all(
            n_sb_e, n_f_e, pad_e, n_fft_e, sig_min_e, sig_max_e, dr_f_e
        );

        const double inv_dr = 1.0 / dr_f_e;
        const double inv_ds_e = (n_sb_e > 1) ? (static_cast<double>(n_sb_e - 1) / std::max(sig_max_e - sig_min_e, 1e-12)) : 0.0;
        const std::size_t hist_sz = static_cast<std::size_t>(n_sb_e) * static_cast<std::size_t>(n_f_e);
        const double r_fine_max = static_cast<double>(n_f_e - 1) * dr_f_e;
        const int nthreads = (n_cols >= 2) ? std::min<int>(clamp_threads(), static_cast<int>(n_cols)) : 1;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
            std::vector<double> h_tot;
            std::vector<std::uint8_t> qb_touched(static_cast<std::size_t>(n_sb_e), 0);
            std::vector<std::complex<double>> spec_h(n_spec_e);
            std::vector<std::complex<double>> spec_sum(n_spec_e);
            std::vector<double> conv_buf(n_fft_e);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(n_cols); ++ks) {
                const std::size_t k = static_cast<std::size_t>(ks);
                const std::int64_t s_io = c_sidx[k];
                double* dst_row = out_ptr + k * n_pts;
                if (s_io < 0 || static_cast<std::size_t>(s_io) >= ns || c_den[k] == 0.0) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }
                const std::size_t s_u = static_cast<std::size_t>(s_io);
                const std::size_t p_beg = site_offs[s_u];
                const std::size_t p_end = site_offs[s_u + 1];
                if (p_beg >= p_end) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }
                const double ratio = c_rat[k];
                const double ratio2_m1 = ratio * ratio - 1.0;
                const double ratio_m1 = ratio - 1.0;
                const double inv_den = 1.0 / c_den[k];
                if (h_tot.size() < hist_sz) h_tot.resize(hist_sz, 0.0);
                std::fill(qb_touched.begin(), qb_touched.end(), 0);
                double* ht = h_tot.data();
                for (std::size_t q = p_beg; q < p_end; ++q) {
                    const std::size_t p = site_pair_idx[q];
                    const bool same_ss = (sip[p] == s_io && sjp[p] == s_io);
                    const double w = wp[p] * (same_ss ? ratio2_m1 : ratio_m1) * inv_den;
                    if (w == 0.0) continue;
                    const double fr = rp[p] * inv_dr;
                    if (fr < 0.0) continue;
                    const std::int64_t b0 = static_cast<std::int64_t>(fr);
                    if (b0 < 0 || b0 + 1 >= n_f_e) continue;
                    const double wb1 = fr - static_cast<double>(b0);
                    const double wb0 = 1.0 - wb1;
                    if (n_sb_e <= 1) {
                        ht[b0] += w * wb0;
                        ht[b0 + 1] += w * wb1;
                        qb_touched[0] = 1;
                    } else {
                        const double fs = (sp[p] - sig_min_e) * inv_ds_e;
                        std::int64_t q0;
                        double wq1;
                        if (fs <= 0.0) { q0 = 0; wq1 = 0.0; }
                        else if (fs >= static_cast<double>(n_sb_e - 1)) { q0 = n_sb_e - 2; wq1 = 1.0; }
                        else { q0 = static_cast<std::int64_t>(fs); wq1 = fs - static_cast<double>(q0); }
                        const double wq0 = 1.0 - wq1;
                        double* row0 = ht + q0 * n_f_e;
                        double* row1 = row0 + n_f_e;
                        row0[b0] += w * wq0 * wb0;
                        row0[b0 + 1] += w * wq0 * wb1;
                        row1[b0] += w * wq1 * wb0;
                        row1[b0 + 1] += w * wq1 * wb1;
                        qb_touched[static_cast<std::size_t>(q0)] = 1;
                        qb_touched[static_cast<std::size_t>(q0 + 1)] = 1;
                    }
                }
                bool any_qb = false;
                std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                    if (!qb_touched[static_cast<std::size_t>(qb)]) continue;
                    double* hq = ht + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                    bool any_nz = false;
                    for (std::int64_t b = 0; b < n_f_e; ++b) {
                        if (hq[b] != 0.0) { any_nz = true; break; }
                    }
                    if (!any_nz) {
                        std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                        continue;
                    }
                    any_qb = true;
                    const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                    pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                    for (std::size_t s = 0; s < n_spec_e; ++s) spec_sum[s] += spec_h[s] * spec_k_qb[s];
                    std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                }
                if (!any_qb) {
                    std::fill_n(dst_row, n_pts, 0.0);
                    continue;
                }
                pocketfft::irfft_1d(spec_sum.data(), n_fft_e, conv_buf.data());
                const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);
                for (std::size_t j = 0; j < n_pts; ++j) {
                    const double rv = r_pts[j];
                    if (rv < 0.0 || rv > r_fine_max) {
                        dst_row[j] = 0.0;
                    } else {
                        const double fr = rv * inv_dr;
                        std::int64_t b0 = static_cast<std::int64_t>(fr);
                        if (b0 >= n_f_e - 1) {
                            dst_row[j] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                        } else {
                            const double alpha = fr - static_cast<double>(b0);
                            const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                            const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                            dst_row[j] = y0 + alpha * (y1 - y0);
                        }
                    }
                }
            }
        }
    }
    return out_mat;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> eval_pdf_beq_fd_cols_native(
    const NbArray1DConst<double>& r_ij_m,
    const NbArray1DConst<double>& sigma_ij_m,
    const NbArray1DConst<double>& w_bb_m,
    const NbArray1DConst<std::int64_t>& si_m,
    const NbArray1DConst<std::int64_t>& sj_m,
    const NbArray1DConst<std::uint8_t>& eq0_m,
    const NbArray2DConst<double>& v_mat_arr,
    double r_lo,
    double inv_du,
    double eight_pi2,
    double two_sqrt_2ln2,
    double min_beq,
    const NbArray2DConst<std::uint8_t>& rule_m1_arr,
    const NbArray2DConst<std::uint8_t>& rule_m2_arr,
    const NbArray1DConst<std::uint8_t>& rule_only_eq0_arr,
    const NbArray1DConst<std::uint8_t>& rule_is_x_arr,
    const NbArray1DConst<double>& rule_const_arr,
    const NbArray2DConst<double>& rule_luts_arr,
    const NbArray1DConst<double>& rule_r_lo_arr,
    const NbArray1DConst<double>& rule_inv_du_arr,
    const NbArray1DConst<double>& r_sorted,
    double denom_bb,
    double sig_min_e,
    double sig_max_e,
    double dr_f_e,
    std::int64_t n_sb_e,
    std::int64_t n_f_e,
    const NbArray1DConst<std::int64_t>& col_site_idx,
    const NbArray1DConst<double>& col_beq_new
) {
    const std::size_t n_pairs = r_ij_m.shape(0);
    const std::size_t n_sites = v_mat_arr.shape(0);
    const std::size_t n_grid = v_mat_arr.shape(1);
    const std::size_t n_rules = rule_only_eq0_arr.shape(0);
    const std::size_t n_pr_grid = rule_luts_arr.shape(1);
    const std::size_t n_pts = r_sorted.shape(0);
    const std::size_t n_cols = col_site_idx.shape(0);
    if (sigma_ij_m.shape(0) != n_pairs || w_bb_m.shape(0) != n_pairs ||
        si_m.shape(0) != n_pairs || sj_m.shape(0) != n_pairs || eq0_m.shape(0) != n_pairs ||
        col_beq_new.shape(0) != n_cols || n_sites < 1 || n_grid == 0 ||
        n_sb_e < 1 || n_f_e < 2 || dr_f_e <= 0.0 || denom_bb == 0.0) {
        throw std::invalid_argument("eval_pdf_beq_fd_cols_native invalid arguments");
    }
    auto out_mat = make_numpy_2d<double>(n_cols, n_pts);
    if (n_cols == 0 || n_pts == 0 || n_pairs == 0) {
        return out_mat;
    }

    {
        nb::gil_scoped_release release;
        const double* rp = r_ij_m.data();
        const double* sp = sigma_ij_m.data();
        const double* wp = w_bb_m.data();
        const std::int64_t* sip = si_m.data();
        const std::int64_t* sjp = sj_m.data();
        const std::uint8_t* eq0_p = eq0_m.data();
        const double* v_mat = v_mat_arr.data();
        const std::uint8_t* m1_base = n_rules > 0 ? rule_m1_arr.data() : nullptr;
        const std::uint8_t* m2_base = n_rules > 0 ? rule_m2_arr.data() : nullptr;
        const std::uint8_t* r_eq0 = n_rules > 0 ? rule_only_eq0_arr.data() : nullptr;
        const std::uint8_t* r_isx = n_rules > 0 ? rule_is_x_arr.data() : nullptr;
        const double* r_cst = n_rules > 0 ? rule_const_arr.data() : nullptr;
        const double* r_luts = n_rules > 0 ? rule_luts_arr.data() : nullptr;
        const double* r_rlo = n_rules > 0 ? rule_r_lo_arr.data() : nullptr;
        const double* r_idu = n_rules > 0 ? rule_inv_du_arr.data() : nullptr;
        const double* r_pts = r_sorted.data();
        const std::int64_t* c_sidx = col_site_idx.data();
        const double* c_bnew = col_beq_new.data();
        double* out_ptr = out_mat.data();

        std::vector<std::size_t> site_cnt(n_sites, 0);
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t s1 = static_cast<std::size_t>(sip[p]);
            const std::size_t s2 = static_cast<std::size_t>(sjp[p]);
            if (s1 < n_sites) site_cnt[s1] += 1;
            if (s2 < n_sites && s2 != s1) site_cnt[s2] += 1;
        }
        std::vector<std::size_t> site_offs(n_sites + 1, 0);
        for (std::size_t s = 0; s < n_sites; ++s) site_offs[s + 1] = site_offs[s] + site_cnt[s];
        std::vector<std::size_t> site_cur = site_offs;
        std::vector<std::size_t> site_pair_idx(site_offs[n_sites]);
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t s1 = static_cast<std::size_t>(sip[p]);
            const std::size_t s2 = static_cast<std::size_t>(sjp[p]);
            if (s1 < n_sites) site_pair_idx[site_cur[s1]++] = p;
            if (s2 < n_sites && s2 != s1) site_pair_idx[site_cur[s2]++] = p;
        }

        const std::int64_t pad_e = static_cast<std::int64_t>(std::ceil(6.0 * sig_max_e / dr_f_e)) + 4;
        const std::size_t n_fft_e = std::bit_ceil(static_cast<std::size_t>(n_f_e + 2 * pad_e + 1));
        const std::size_t n_spec_e = n_fft_e / 2 + 1;
        std::shared_ptr<const std::vector<std::complex<double>>> spec_k_all;
        if (n_sb_e > 1) {
            spec_k_all = get_or_build_spec_k_all(
                n_sb_e, n_f_e, pad_e, n_fft_e, sig_min_e, sig_max_e, dr_f_e
            );
        }

        const double inv_denom = 1.0 / denom_bb;
        const double inv_dr = 1.0 / dr_f_e;
        const double inv_ds_e = (n_sb_e > 1) ? (static_cast<double>(n_sb_e - 1) / std::max(sig_max_e - sig_min_e, 1e-12)) : 0.0;
        const double inv_8pi2 = 1.0 / eight_pi2;
        const double inv_2s2l2 = 1.0 / two_sqrt_2ln2;
        const double max_pos = static_cast<double>(n_grid - 1);
        const std::size_t max_k = (n_grid >= 2) ? (n_grid - 2) : 0;
        const double max_pos_pr = (n_pr_grid >= 1) ? static_cast<double>(n_pr_grid - 1) : 0.0;
        const std::size_t max_kr_pr = (n_pr_grid >= 2) ? (n_pr_grid - 2) : 0;
        const std::size_t hist_sz = static_cast<std::size_t>(n_sb_e) * static_cast<std::size_t>(n_f_e);
        const double r_fine_max = static_cast<double>(n_f_e - 1) * dr_f_e;
        const double r_pts_max = (n_pts > 0) ? r_pts[n_pts - 1] : 0.0;
        const int nthreads = (n_cols >= 2) ? std::min<int>(clamp_threads(), static_cast<int>(n_cols)) : 1;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
            std::vector<double> h_tot;
            std::vector<std::uint8_t> qb_touched(static_cast<std::size_t>(n_sb_e), 0);
            std::vector<std::complex<double>> spec_h(n_spec_e);
            std::vector<std::complex<double>> spec_sum(n_spec_e);
            std::vector<double> conv_buf(n_fft_e);

            std::vector<double> col_r;
            std::vector<double> col_sp;
            std::vector<double> col_s0;
            std::vector<double> col_w;
            std::vector<double> col_h_tot;
            std::vector<std::uint8_t> col_qb_touched;
            std::vector<double> col_kern_tmp;
            std::vector<std::complex<double>> col_spec_k;
            std::vector<std::complex<double>> col_spec_h;
            std::vector<std::complex<double>> col_spec_sum;
            std::vector<double> col_conv_buf;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(n_cols); ++ks) {
                const std::size_t k = static_cast<std::size_t>(ks);
                const std::int64_t s_ib = c_sidx[k];
                double* dst_row = out_ptr + k * n_pts;
                if (s_ib < 0 || static_cast<std::size_t>(s_ib) >= n_sites) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }
                const std::size_t s_u = static_cast<std::size_t>(s_ib);
                const std::size_t p_beg = site_offs[s_u];
                const std::size_t p_end = site_offs[s_u + 1];
                if (p_beg >= p_end) {
                    std::fill(dst_row, dst_row + n_pts, 0.0);
                    continue;
                }
                const double b_new = c_bnew[k];
                col_r.clear();
                col_sp.clear();
                col_s0.clear();
                col_w.clear();
                double col_smin = std::numeric_limits<double>::infinity();
                double col_smax = -std::numeric_limits<double>::infinity();
                double col_rmax = r_pts_max;

                for (std::size_t q = p_beg; q < p_end; ++q) {
                    const std::size_t p = site_pair_idx[q];
                    const double r = rp[p];
                    const std::size_t s1 = static_cast<std::size_t>(sip[p]);
                    const std::size_t s2 = static_cast<std::size_t>(sjp[p]);
                    double b1, b2;
                    if (n_grid <= 1) {
                        b1 = (s1 == s_u) ? b_new : v_mat[s1 * n_grid];
                        b2 = (s2 == s_u) ? b_new : v_mat[s2 * n_grid];
                    } else {
                        const double pos = std::clamp((r - r_lo) * inv_du, 0.0, max_pos);
                        const std::size_t kk = std::min(static_cast<std::size_t>(pos), max_k);
                        const double t = pos - static_cast<double>(kk);
                        if (s1 == s_u) b1 = b_new;
                        else {
                            const double* row1 = v_mat + s1 * n_grid;
                            b1 = row1[kk] + t * (row1[kk + 1] - row1[kk]);
                        }
                        if (s2 == s_u) b2 = b_new;
                        else {
                            const double* row2 = v_mat + s2 * n_grid;
                            b2 = row2[kk] + t * (row2[kk + 1] - row2[kk]);
                        }
                    }
                    double sig_p = std::sqrt(std::max(b1 + b2, min_beq) * inv_8pi2);
                    if (n_rules > 0) {
                        const std::uint8_t is_eq0 = eq0_p[p];
                        for (std::size_t rl = 0; rl < n_rules; ++rl) {
                            if (r_eq0[rl] && !is_eq0) continue;
                            const std::uint8_t* m1 = m1_base + rl * n_sites;
                            const std::uint8_t* m2 = m2_base + rl * n_sites;
                            if (!((m1[s1] && m2[s2]) || (m2[s1] && m1[s2]))) continue;
                            if (r_isx[rl]) {
                                double fw;
                                if (n_pr_grid <= 1) fw = r_luts[rl * n_pr_grid];
                                else {
                                    const double pos_r = std::clamp((r - r_rlo[rl]) * r_idu[rl], 0.0, max_pos_pr);
                                    const std::size_t kr = std::min(static_cast<std::size_t>(pos_r), max_kr_pr);
                                    const double tr = pos_r - static_cast<double>(kr);
                                    const double* lut = r_luts + rl * n_pr_grid;
                                    fw = lut[kr] + tr * (lut[kr + 1] - lut[kr]);
                                }
                                sig_p = std::max(1e-5, fw * inv_2s2l2);
                            } else {
                                sig_p = std::max(1e-5, r_cst[rl] * inv_2s2l2);
                            }
                        }
                    }
                    const double sig_0 = sp[p];
                    if (sig_p == sig_0) continue;
                    const double w = wp[p] * inv_denom;
                    col_r.push_back(r);
                    col_sp.push_back(sig_p);
                    col_s0.push_back(sig_0);
                    col_w.push_back(w);
                    col_smin = std::min(col_smin, std::min(sig_p, sig_0));
                    col_smax = std::max(col_smax, std::max(sig_p, sig_0));
                    col_rmax = std::max(col_rmax, r);
                }

                const std::size_t n_col_pairs = col_r.size();
                if (n_col_pairs == 0) {
                    std::fill_n(dst_row, n_pts, 0.0);
                    continue;
                }

                const bool use_shared = (n_sb_e > 1 && spec_k_all && col_smin >= sig_min_e && col_smax <= sig_max_e);
                if (use_shared) {
                    if (h_tot.size() < hist_sz) {
                        h_tot.resize(hist_sz, 0.0);
                    }
                    std::fill(qb_touched.begin(), qb_touched.end(), 0);
                    double* ht = h_tot.data();
                    auto bin_b = [&](double rv, double sv, double w_sc) {
                        const double fr = rv * inv_dr;
                        const std::int64_t b0 = static_cast<std::int64_t>(std::floor(fr));
                        if (b0 < 0 || b0 + 1 >= n_f_e) return;
                        const double wb1 = fr - static_cast<double>(b0);
                        const double wb0 = 1.0 - wb1;
                        const double fs = (sv - sig_min_e) * inv_ds_e;
                        std::int64_t q0;
                        double wq1;
                        if (fs <= 0.0) { q0 = 0; wq1 = 0.0; }
                        else if (fs >= static_cast<double>(n_sb_e - 1)) { q0 = n_sb_e - 2; wq1 = 1.0; }
                        else { q0 = static_cast<std::int64_t>(fs); wq1 = fs - static_cast<double>(q0); }
                        const double wq0 = 1.0 - wq1;
                        double* row0 = ht + q0 * n_f_e;
                        double* row1 = row0 + n_f_e;
                        row0[b0] += w_sc * wq0 * wb0;
                        row0[b0 + 1] += w_sc * wq0 * wb1;
                        row1[b0] += w_sc * wq1 * wb0;
                        row1[b0 + 1] += w_sc * wq1 * wb1;
                        qb_touched[static_cast<std::size_t>(q0)] = 1;
                        qb_touched[static_cast<std::size_t>(q0 + 1)] = 1;
                    };
                    for (std::size_t cp_i = 0; cp_i < n_col_pairs; ++cp_i) {
                        bin_b(col_r[cp_i], col_sp[cp_i], col_w[cp_i]);
                        bin_b(col_r[cp_i], col_s0[cp_i], -col_w[cp_i]);
                    }
                    bool any_qb = false;
                    std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                    for (std::int64_t qb = 0; qb < n_sb_e; ++qb) {
                        if (!qb_touched[static_cast<std::size_t>(qb)]) continue;
                        double* hq = ht + static_cast<std::size_t>(qb) * static_cast<std::size_t>(n_f_e);
                        bool any_nz = false;
                        for (std::int64_t b = 0; b < n_f_e; ++b) {
                            if (hq[b] != 0.0) { any_nz = true; break; }
                        }
                        if (!any_nz) {
                            std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                            continue;
                        }
                        any_qb = true;
                        const std::complex<double>* spec_k_qb = spec_k_all->data() + static_cast<std::size_t>(qb) * n_spec_e;
                        pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_f_e), n_fft_e, spec_h.data());
                        for (std::size_t s = 0; s < n_spec_e; ++s) spec_sum[s] += spec_h[s] * spec_k_qb[s];
                        std::fill_n(hq, static_cast<std::size_t>(n_f_e), 0.0);
                    }
                    if (!any_qb) {
                        std::fill_n(dst_row, n_pts, 0.0);
                        continue;
                    }
                    pocketfft::irfft_1d(spec_sum.data(), n_fft_e, conv_buf.data());
                    const double* conv_tot = conv_buf.data() + static_cast<std::size_t>(pad_e);
                    for (std::size_t j = 0; j < n_pts; ++j) {
                        const double rv = r_pts[j];
                        if (rv < 0.0 || rv > r_fine_max) {
                            dst_row[j] = 0.0;
                        } else {
                            const double fr = rv * inv_dr;
                            std::int64_t b0 = static_cast<std::int64_t>(fr);
                            if (b0 >= n_f_e - 1) {
                                dst_row[j] = conv_tot[static_cast<std::size_t>(n_f_e - 1)];
                            } else {
                                const double alpha = fr - static_cast<double>(b0);
                                const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                                const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                                dst_row[j] = y0 + alpha * (y1 - y0);
                            }
                        }
                    }
                } else {
                    if (col_smax <= col_smin) {
                        std::fill_n(dst_row, n_pts, 0.0);
                        continue;
                    }
                    const std::int64_t col_n_sb = (col_smax <= col_smin * 1.001) ? 2 : std::max<std::int64_t>(n_sb_e, 2);
                    const std::int64_t col_n_f = std::max(
                        n_f_e,
                        static_cast<std::int64_t>(std::ceil((col_rmax + 5.0 * col_smax + 1.0) / dr_f_e)) + 2
                    );
                    const std::int64_t col_pad = static_cast<std::int64_t>(std::ceil(6.0 * col_smax / dr_f_e)) + 4;
                    const std::size_t col_n_fft = std::bit_ceil(static_cast<std::size_t>(col_n_f + 2 * col_pad + 1));
                    const std::size_t col_n_spec = col_n_fft / 2 + 1;
                    const double col_inv_ds = static_cast<double>(col_n_sb - 1) / std::max(col_smax - col_smin, 1e-12);
                    const std::size_t col_hist_sz = static_cast<std::size_t>(col_n_sb) * static_cast<std::size_t>(col_n_f);
                    const std::size_t col_kern_len = static_cast<std::size_t>(2 * col_pad + 1);
                    const double col_r_fine_max = static_cast<double>(col_n_f - 1) * dr_f_e;

                    if (col_h_tot.size() < col_hist_sz) col_h_tot.resize(col_hist_sz, 0.0);
                    std::fill_n(col_h_tot.data(), col_hist_sz, 0.0);
                    col_qb_touched.assign(static_cast<std::size_t>(col_n_sb), 0);
                    if (col_kern_tmp.size() < col_kern_len) col_kern_tmp.resize(col_kern_len);
                    col_spec_k.resize(static_cast<std::size_t>(col_n_sb) * col_n_spec);
                    if (col_spec_h.size() < col_n_spec) col_spec_h.resize(col_n_spec);
                    col_spec_sum.assign(col_n_spec, std::complex<double>(0.0, 0.0));
                    if (col_conv_buf.size() < col_n_fft) col_conv_buf.resize(col_n_fft);

                    for (std::int64_t qb = 0; qb < col_n_sb; ++qb) {
                        const double sig_node = col_smin + (col_smax - col_smin) * static_cast<double>(qb) / static_cast<double>(col_n_sb - 1);
                        const double inv_sig = 1.0 / sig_node;
                        double ksum = 0.0;
                        for (std::int64_t j = 0; j < static_cast<std::int64_t>(col_kern_len); ++j) {
                            const double xk = static_cast<double>(j - col_pad) * dr_f_e;
                            const double u = xk * inv_sig;
                            const double kv = std::exp(-0.5 * u * u);
                            col_kern_tmp[static_cast<std::size_t>(j)] = kv;
                            ksum += kv;
                        }
                        const double inv_knorm = 1.0 / (ksum * dr_f_e);
                        for (std::size_t j = 0; j < col_kern_len; ++j) col_kern_tmp[j] *= inv_knorm;
                        pocketfft::rfft_1d(
                            col_kern_tmp.data(),
                            col_kern_len,
                            col_n_fft,
                            col_spec_k.data() + static_cast<std::size_t>(qb) * col_n_spec
                        );
                    }

                    double* cht = col_h_tot.data();
                    auto bin_col = [&](double rv, double sv, double w_sc) {
                        const double fr = rv * inv_dr;
                        const std::int64_t b0 = static_cast<std::int64_t>(std::floor(fr));
                        if (b0 < 0 || b0 + 1 >= col_n_f) return;
                        const double wb1 = fr - static_cast<double>(b0);
                        const double wb0 = 1.0 - wb1;
                        const double fs = (sv - col_smin) * col_inv_ds;
                        std::int64_t q0;
                        double wq1;
                        if (fs <= 0.0) { q0 = 0; wq1 = 0.0; }
                        else if (fs >= static_cast<double>(col_n_sb - 1)) { q0 = col_n_sb - 2; wq1 = 1.0; }
                        else { q0 = static_cast<std::int64_t>(fs); wq1 = fs - static_cast<double>(q0); }
                        const double wq0 = 1.0 - wq1;
                        double* row0 = cht + q0 * col_n_f;
                        double* row1 = row0 + col_n_f;
                        row0[b0] += w_sc * wq0 * wb0;
                        row0[b0 + 1] += w_sc * wq0 * wb1;
                        row1[b0] += w_sc * wq1 * wb0;
                        row1[b0 + 1] += w_sc * wq1 * wb1;
                        col_qb_touched[static_cast<std::size_t>(q0)] = 1;
                        col_qb_touched[static_cast<std::size_t>(q0 + 1)] = 1;
                    };
                    for (std::size_t cp_i = 0; cp_i < n_col_pairs; ++cp_i) {
                        bin_col(col_r[cp_i], col_sp[cp_i], col_w[cp_i]);
                        bin_col(col_r[cp_i], col_s0[cp_i], -col_w[cp_i]);
                    }
                    bool any_qb = false;
                    for (std::int64_t qb = 0; qb < col_n_sb; ++qb) {
                        if (!col_qb_touched[static_cast<std::size_t>(qb)]) continue;
                        double* hq = cht + static_cast<std::size_t>(qb) * static_cast<std::size_t>(col_n_f);
                        bool any_nz = false;
                        for (std::int64_t b = 0; b < col_n_f; ++b) {
                            if (hq[b] != 0.0) { any_nz = true; break; }
                        }
                        if (!any_nz) continue;
                        any_qb = true;
                        const std::complex<double>* spec_k_qb = col_spec_k.data() + static_cast<std::size_t>(qb) * col_n_spec;
                        pocketfft::rfft_1d(hq, static_cast<std::size_t>(col_n_f), col_n_fft, col_spec_h.data());
                        for (std::size_t s = 0; s < col_n_spec; ++s) col_spec_sum[s] += col_spec_h[s] * spec_k_qb[s];
                    }
                    if (!any_qb) {
                        std::fill_n(dst_row, n_pts, 0.0);
                        continue;
                    }
                    pocketfft::irfft_1d(col_spec_sum.data(), col_n_fft, col_conv_buf.data());
                    const double* conv_tot = col_conv_buf.data() + static_cast<std::size_t>(col_pad);
                    for (std::size_t j = 0; j < n_pts; ++j) {
                        const double rv = r_pts[j];
                        if (rv < 0.0 || rv > col_r_fine_max) {
                            dst_row[j] = 0.0;
                        } else {
                            const double fr = rv * inv_dr;
                            std::int64_t b0 = static_cast<std::int64_t>(fr);
                            if (b0 >= col_n_f - 1) {
                                dst_row[j] = conv_tot[static_cast<std::size_t>(col_n_f - 1)];
                            } else {
                                const double alpha = fr - static_cast<double>(b0);
                                const double y0 = conv_tot[static_cast<std::size_t>(b0)];
                                const double y1 = conv_tot[static_cast<std::size_t>(b0 + 1)];
                                dst_row[j] = y0 + alpha * (y1 - y0);
                            }
                        }
                    }
                }
            }
        }
    }
    return out_mat;
}

struct PdfStreamingSpecKPlan_Defined {};

inline std::uint64_t fnv1a_bytes(const void* data, std::size_t nbytes, std::uint64_t seed = 14695981039346656037ULL) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::shared_ptr<const PdfStreamingShiftPlan> get_or_build_pdf_shift_plan(
    const double* sh_ptr,
    const bool* zsh_ptr,
    std::size_t m_sh
) {
    static std::mutex mu;
    static std::vector<std::shared_ptr<const PdfStreamingShiftPlan>> lru;
    constexpr std::size_t kMaxPlans = 8;

    std::uint64_t h = fnv1a_bytes(&m_sh, sizeof(m_sh));
    if (m_sh > 0) {
        h = fnv1a_bytes(sh_ptr, m_sh * 3 * sizeof(double), h);
        for (std::size_t i = 0; i < m_sh; ++i) {
            std::uint8_t z = zsh_ptr[i] ? 1U : 0U;
            h = fnv1a_bytes(&z, 1, h);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mu);
        for (std::size_t idx = 0; idx < lru.size(); ++idx) {
            const auto& entry = lru[idx];
            if (entry->hash != h || entry->raw_shifts.size() != m_sh * 3 || entry->raw_zero_flags.size() != m_sh) {
                continue;
            }
            if (m_sh > 0 && std::memcmp(entry->raw_shifts.data(), sh_ptr, m_sh * 3 * sizeof(double)) != 0) {
                continue;
            }
            bool z_match = true;
            for (std::size_t i = 0; i < m_sh; ++i) {
                if ((entry->raw_zero_flags[i] != 0) != zsh_ptr[i]) {
                    z_match = false;
                    break;
                }
            }
            if (!z_match) continue;
            auto hit = entry;
            if (idx + 1 != lru.size()) {
                lru.erase(lru.begin() + static_cast<std::ptrdiff_t>(idx));
                lru.push_back(hit);
            }
            return hit;
        }
    }

    auto plan = std::make_shared<PdfStreamingShiftPlan>();
    plan->hash = h;
    plan->raw_shifts.assign(sh_ptr, sh_ptr + m_sh * 3);
    plan->raw_zero_flags.resize(m_sh);
    plan->sh_act.reserve(m_sh);
    for (std::size_t s_idx = 0; s_idx < m_sh; ++s_idx) {
        const bool is_z = zsh_ptr[s_idx];
        plan->raw_zero_flags[s_idx] = is_z ? 1U : 0U;
        if (is_z) continue;
        const double sx = sh_ptr[s_idx * 3 + 0];
        const double sy = sh_ptr[s_idx * 3 + 1];
        const double sz = sh_ptr[s_idx * 3 + 2];
        plan->sh_act.push_back(PdfActiveShift{sx, sy, sz, sx * sx + sy * sy + sz * sz});
    }
    std::sort(plan->sh_act.begin(), plan->sh_act.end(), [](const PdfActiveShift& a, const PdfActiveShift& b) {
        return a.sn2 < b.sn2;
    });
    const std::size_t n_sh_act = plan->sh_act.size();
    plan->sh_sx.resize(n_sh_act);
    plan->sh_sy.resize(n_sh_act);
    plan->sh_sz.resize(n_sh_act);
    plan->sh_sn2.resize(n_sh_act);
    for (std::size_t i = 0; i < n_sh_act; ++i) {
        plan->sh_sx[i] = plan->sh_act[i].sx;
        plan->sh_sy[i] = plan->sh_act[i].sy;
        plan->sh_sz[i] = plan->sh_act[i].sz;
        plan->sh_sn2[i] = plan->sh_act[i].sn2;
    }
    bool symm_ok = (n_sh_act % 2 == 0) && (n_sh_act > 0);
    if (symm_ok) {
        std::size_t p_lo = 0;
        while (p_lo < n_sh_act && symm_ok) {
            std::size_t p_hi = p_lo + 1;
            const double sn = plan->sh_act[p_lo].sn2;
            while (p_hi < n_sh_act && std::abs(plan->sh_act[p_hi].sn2 - sn) <= 1e-9 * std::max(1.0, sn)) ++p_hi;
            for (std::size_t a = p_lo; a < p_hi; ++a) {
                bool found_neg = false;
                for (std::size_t b = p_lo; b < p_hi; ++b) {
                    if (std::abs(plan->sh_act[a].sx + plan->sh_act[b].sx) <= 1e-8
                        && std::abs(plan->sh_act[a].sy + plan->sh_act[b].sy) <= 1e-8
                        && std::abs(plan->sh_act[a].sz + plan->sh_act[b].sz) <= 1e-8) {
                        found_neg = true;
                        break;
                    }
                }
                if (!found_neg) {
                    symm_ok = false;
                    break;
                }
            }
            p_lo = p_hi;
        }
    }
    plan->shifts_symm_ok = symm_ok;

    {
        std::lock_guard<std::mutex> lock(mu);
        if (lru.size() >= kMaxPlans) {
            lru.erase(lru.begin());
        }
        lru.push_back(plan);
    }
    return plan;
}

static std::shared_ptr<const PdfStreamingSpecKPlan> get_or_build_pdf_stream_spec_k_plan(
    const double* snodes,
    std::size_t n_sig_bins,
    std::int64_t n_fine,
    double dr_fine,
    double cut_factor
) {
    static std::mutex mu;
    static std::vector<std::shared_ptr<const PdfStreamingSpecKPlan>> lru;
    constexpr std::size_t kMaxPlans = 8;

    std::uint64_t h = fnv1a_bytes(&n_fine, sizeof(n_fine));
    h = fnv1a_bytes(&dr_fine, sizeof(dr_fine), h);
    h = fnv1a_bytes(&cut_factor, sizeof(cut_factor), h);
    h = fnv1a_bytes(snodes, n_sig_bins * sizeof(double), h);

    {
        std::lock_guard<std::mutex> lock(mu);
        for (std::size_t idx = 0; idx < lru.size(); ++idx) {
            const auto& entry = lru[idx];
            if (entry->hash != h
                || entry->n_fine != n_fine
                || entry->dr_fine != dr_fine
                || entry->cut_factor != cut_factor
                || entry->sig_nodes.size() != n_sig_bins) {
                continue;
            }
            if (n_sig_bins > 0 && std::memcmp(entry->sig_nodes.data(), snodes, n_sig_bins * sizeof(double)) != 0) {
                continue;
            }
            auto hit = entry;
            if (idx + 1 != lru.size()) {
                lru.erase(lru.begin() + static_cast<std::ptrdiff_t>(idx));
                lru.push_back(hit);
            }
            return hit;
        }
    }

    auto plan = std::make_shared<PdfStreamingSpecKPlan>();
    plan->hash = h;
    plan->n_fine = n_fine;
    plan->dr_fine = dr_fine;
    plan->cut_factor = cut_factor;
    plan->sig_nodes.assign(snodes, snodes + n_sig_bins);

    const double sig_max = snodes[n_sig_bins - 1];
    const std::int64_t pad_k = static_cast<std::int64_t>(std::ceil(cut_factor * sig_max / dr_fine)) + 2;
    const std::size_t n_fft = std::bit_ceil(static_cast<std::size_t>(n_fine + 2 * pad_k + 1));
    const std::size_t n_spec = n_fft / 2 + 1;
    plan->n_fft = n_fft;
    plan->n_spec = n_spec;
    plan->kq_max.resize(n_sig_bins);
    plan->kern_offs.resize(n_sig_bins + 1);
    std::size_t tot_k_sym = 0;
    for (std::size_t qb = 0; qb < n_sig_bins; ++qb) {
        const std::int64_t kq = static_cast<std::int64_t>(std::ceil(cut_factor * snodes[qb] / dr_fine)) + 1;
        plan->kq_max[qb] = kq;
        plan->kern_offs[qb] = tot_k_sym;
        tot_k_sym += static_cast<std::size_t>(2 * kq + 1);
    }
    plan->kern_offs[n_sig_bins] = tot_k_sym;
    plan->kern_sym_flat.resize(tot_k_sym);
    const bool any_large_kq = (plan->kq_max[n_sig_bins - 1] > kPdfDirectKernMaxHalfWidth);
    if (any_large_kq) {
        plan->spec_k_all.resize(n_sig_bins * n_spec);
    }

    std::vector<double> kern_pad;
    if (any_large_kq) kern_pad.assign(n_fft, 0.0);
    for (std::size_t qb = 0; qb < n_sig_bins; ++qb) {
        const double sq = snodes[qb];
        const double inv_sq = 1.0 / sq;
        const double norm_sq = 1.0 / (kSqrt2Pi * sq);
        const std::int64_t kq_max = plan->kq_max[qb];
        double* ksym = plan->kern_sym_flat.data() + plan->kern_offs[qb];
        ksym[kq_max] = norm_sq;
        for (std::int64_t j = 1; j <= kq_max; ++j) {
            const double u = (static_cast<double>(j) * dr_fine) * inv_sq;
            const double kv = std::exp(-0.5 * u * u) * norm_sq;
            ksym[kq_max - j] = kv;
            ksym[kq_max + j] = kv;
        }
        if (any_large_kq) {
            std::fill(kern_pad.begin(), kern_pad.end(), 0.0);
            kern_pad[0] = norm_sq;
            for (std::int64_t j = 1; j <= kq_max; ++j) {
                const double kv = ksym[kq_max + j];
                if (static_cast<std::size_t>(j) < n_fft) {
                    kern_pad[static_cast<std::size_t>(j)] = kv;
                    kern_pad[n_fft - static_cast<std::size_t>(j)] = kv;
                }
            }
            pocketfft::rfft_1d(kern_pad.data(), n_fft, n_fft, plan->spec_k_all.data() + qb * n_spec);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mu);
        if (lru.size() >= kMaxPlans) {
            lru.erase(lru.begin());
        }
        lru.push_back(plan);
    }
    return plan;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> eval_pdf_streaming_site_fd_cols_native(
    const NbArray2DConst<double>& st_xyz0_arr,     // (n_at, 3) fractional
    const NbArray2DConst<double>& L_st_arr,        // (3, 3)
    const NbArray1DConst<double>& st_b0_arr,       // (n_at,)
    const NbArray1DConst<std::int64_t>& st_si_arr, // (n_at,)
    const NbArray1DConst<bool>& pk_st_arr,         // (n_at * n_at,)
    const NbArray2DConst<double>& all_sh_st_arr,   // (m_sh, 3)
    const NbArray1DConst<bool>& is_z_st_arr,       // (m_sh,)
    double r2_split,
    double r2_max,
    double r_lut_0,
    double inv_dr_lut,
    const NbArray2DConst<double>& pair_sigma_lut_arr, // (n_sites * n_sites, n_lut)
    std::int64_t n_sites,
    double dr_fine,
    double sig_min,
    double inv_dsig,
    const NbArray1DConst<double>& sig_nodes_arr,   // (n_sig_bins,)
    std::int64_t n_fine,
    double cut_factor,
    double denom_bb,
    const NbArray1DConst<std::int64_t>& col_mod_offs,
    const NbArray1DConst<std::int64_t>& col_mod_atoms,
    const NbArray2DConst<double>& col_mod_xyz,
    const std::optional<NbArray2DConst<double>>& col_st_b_opt = std::nullopt
) {
    const std::size_t n_at = st_xyz0_arr.shape(0);
    const std::size_t m_sh = all_sh_st_arr.shape(0);
    const std::size_t n_lut = pair_sigma_lut_arr.shape(1);
    const std::size_t n_sig_bins = sig_nodes_arr.shape(0);
    const std::size_t n_cols = (col_mod_offs.shape(0) > 0) ? (col_mod_offs.shape(0) - 1) : 0;

    if (st_xyz0_arr.shape(1) != 3 || L_st_arr.shape(0) != 3 || L_st_arr.shape(1) != 3
        || st_b0_arr.shape(0) != n_at || st_si_arr.shape(0) != n_at
        || pk_st_arr.shape(0) != n_at * n_at || all_sh_st_arr.shape(1) != 3
        || is_z_st_arr.shape(0) != m_sh || n_sig_bins < 1 || n_fine < 2
        || n_lut < 1 || dr_fine <= 0.0 || denom_bb == 0.0
        || col_mod_xyz.shape(0) != col_mod_atoms.shape(0)
        || (col_mod_xyz.shape(0) > 0 && col_mod_xyz.shape(1) != 3)) {
        throw std::invalid_argument("eval_pdf_streaming_site_fd_cols_native invalid arguments");
    }
    const bool has_col_b = col_st_b_opt.has_value();
    if (has_col_b && (col_st_b_opt->shape(0) != n_cols || col_st_b_opt->shape(1) != n_at)) {
        throw std::invalid_argument("eval_pdf_streaming_site_fd_cols_native: col_st_b shape mismatch");
    }

    auto out_mat = make_numpy_2d<double>(n_cols, static_cast<std::size_t>(n_fine));
    if (n_cols == 0 || m_sh == 0 || n_at == 0) {
        if (n_cols > 0) std::fill_n(out_mat.data(), n_cols * static_cast<std::size_t>(n_fine), 0.0);
        return out_mat;
    }

    {
        nb::gil_scoped_release release;

        const double* xyz0 = st_xyz0_arr.data();
        const double* L = L_st_arr.data();
        const double* b0_ptr = st_b0_arr.data();
        const std::int64_t* si_ptr = st_si_arr.data();
        const bool* pk_ptr = pk_st_arr.data();
        const double* sh_ptr = all_sh_st_arr.data();
        const bool* zsh_ptr = is_z_st_arr.data();
        const double* lut = pair_sigma_lut_arr.data();
        const double* snodes = sig_nodes_arr.data();
        const std::int64_t* c_moffs = col_mod_offs.data();
        const std::int64_t* c_matoms = col_mod_atoms.data();
        const double* c_mxyz = col_mod_xyz.data();
        const double* col_b_ptr = has_col_b ? col_st_b_opt->data() : nullptr;

        std::vector<double> cart0(n_at * 3);
        for (std::size_t a = 0; a < n_at; ++a) {
            const double fx = xyz0[a * 3 + 0], fy = xyz0[a * 3 + 1], fz = xyz0[a * 3 + 2];
            cart0[a * 3 + 0] = L[0] * fx + L[1] * fy + L[2] * fz;
            cart0[a * 3 + 1] = L[3] * fx + L[4] * fy + L[5] * fz;
            cart0[a * 3 + 2] = L[6] * fx + L[7] * fy + L[8] * fz;
        }

        const auto spec_plan = get_or_build_pdf_stream_spec_k_plan(
            snodes, n_sig_bins, n_fine, dr_fine, cut_factor
        );
        const std::size_t n_fft = spec_plan->n_fft;
        const std::size_t n_spec = spec_plan->n_spec;
        const auto& spec_k_all = spec_plan->spec_k_all;

        const double inv_dr_fine = 1.0 / dr_fine;
        const double inv_denom = 1.0 / denom_bb;
        const double r_split_val = std::sqrt(std::max(0.0, r2_split));
        const double r_max_val = std::sqrt(std::max(0.0, r2_max));
        const std::size_t hist_sz = n_sig_bins * static_cast<std::size_t>(n_fine);
        const int nthreads = (n_cols >= 2) ? std::min<int>(clamp_threads(), static_cast<int>(n_cols)) : 1;
        double* out_ptr = out_mat.data();

        const auto shift_plan = get_or_build_pdf_shift_plan(sh_ptr, zsh_ptr, m_sh);
        const auto& sh_act = shift_plan->sh_act;
        const std::size_t n_sh_act = sh_act.size();
        const PdfActiveShift* sh_act_ptr = sh_act.data();

        // Check centrosymmetry of active shifts & pk_ptr & lut to deduplicate (ai, aj) <-> (aj, ai)
        bool symm_ok = shift_plan->shifts_symm_ok;
        if (symm_ok) {
            for (std::size_t ai = 0; ai < n_at && symm_ok; ++ai) {
                for (std::size_t aj = ai + 1; aj < n_at; ++aj) {
                    if (pk_ptr[ai * n_at + aj] != pk_ptr[aj * n_at + ai]) {
                        symm_ok = false;
                        break;
                    }
                }
            }
        }
        if (symm_ok) {
            for (std::int64_t si = 0; si < n_sites && symm_ok; ++si) {
                for (std::int64_t sj = si + 1; sj < n_sites && symm_ok; ++sj) {
                    const double* r1 = lut + (si * n_sites + sj) * n_lut;
                    const double* r2 = lut + (sj * n_sites + si) * n_lut;
                    for (std::size_t q = 0; q < n_lut; ++q) {
                        if (std::abs(r1[q] - r2[q]) > 1e-12) { symm_ok = false; break; }
                    }
                }
            }
        }

        struct StreamDiffPair {
            double c0x, c0y, c0z, w0;
            double cpx, cpy, cpz, wp;
            double ddx, ddy, ddz, dd2;
            double r0_max, band_lo2, band_hi2;
            std::int64_t pti;
            std::int64_t flat_q0;
            double flat_wq0, flat_wq1;
            bool const_sig;
        };

        struct StreamColGroup {
            std::vector<std::int64_t> sorted_atoms;
            std::vector<std::size_t> cols;
        };
        std::vector<StreamColGroup> st_col_groups;
        if (n_cols >= 2 && n_sh_act > 0) {
            std::vector<std::int64_t> tmp_atoms;
            for (std::size_t col_k = 0; col_k < n_cols; ++col_k) {
                const std::int64_t m_beg = c_moffs[col_k];
                const std::int64_t m_end = c_moffs[col_k + 1];
                tmp_atoms.clear();
                if (m_beg < m_end) {
                    tmp_atoms.assign(c_matoms + m_beg, c_matoms + m_end);
                }
                if (has_col_b) {
                    const double* b_cur_k = col_b_ptr + col_k * n_at;
                    for (std::size_t a = 0; a < n_at; ++a) {
                        if (std::abs(b_cur_k[a] - b0_ptr[a]) > 1e-15) {
                            tmp_atoms.push_back(static_cast<std::int64_t>(a));
                        }
                    }
                }
                if (tmp_atoms.empty()) continue;
                std::sort(tmp_atoms.begin(), tmp_atoms.end());
                tmp_atoms.erase(std::unique(tmp_atoms.begin(), tmp_atoms.end()), tmp_atoms.end());
                bool matched = false;
                for (auto& cg : st_col_groups) {
                    if (cg.sorted_atoms == tmp_atoms) {
                        cg.cols.push_back(col_k);
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    st_col_groups.push_back(StreamColGroup{tmp_atoms, {col_k}});
                }
            }
        }

        const bool use_st_col_groups = (
            !st_col_groups.empty()
            && st_col_groups.size() < n_cols
        );

        if (use_st_col_groups) {
            for (std::size_t col_k = 0; col_k < n_cols; ++col_k) {
                std::fill_n(out_ptr + col_k * static_cast<std::size_t>(n_fine), static_cast<std::size_t>(n_fine), 0.0);
            }
            const int n_gthreads = clamp_threads();
            const std::size_t n_grp = st_col_groups.size();
            std::vector<std::uint8_t> grp_in_mod(n_grp * n_at, 0);
            std::vector<std::uint8_t> any_in_mod(n_at, 0);
            std::vector<double> cart_p(n_at * 3);
            std::vector<double> all_cart_p(n_cols * n_at * 3);
            for (std::size_t gi_s = 0; gi_s < n_grp; ++gi_s) {
                const auto& cg = st_col_groups[gi_s];
                for (std::int64_t a_i : cg.sorted_atoms) {
                    const std::size_t a = static_cast<std::size_t>(a_i);
                    if (a < n_at) {
                        grp_in_mod[gi_s * n_at + a] = 1;
                        any_in_mod[a] = 1;
                    }
                }
                for (std::size_t q = 0; q < cg.cols.size(); ++q) {
                    const std::size_t col_k = cg.cols[q];
                    double* cp = all_cart_p.data() + col_k * n_at * 3;
                    std::memcpy(cp, cart0.data(), n_at * 3 * sizeof(double));
                    const std::int64_t m_beg = c_moffs[col_k];
                    const std::int64_t m_end = c_moffs[col_k + 1];
                    for (std::int64_t m = m_beg; m < m_end; ++m) {
                        const std::size_t a = static_cast<std::size_t>(c_matoms[m]);
                        if (a < n_at) {
                            const double fx = c_mxyz[m * 3 + 0], fy = c_mxyz[m * 3 + 1], fz = c_mxyz[m * 3 + 2];
                            cp[a * 3 + 0] = L[0] * fx + L[1] * fy + L[2] * fz;
                            cp[a * 3 + 1] = L[3] * fx + L[4] * fy + L[5] * fz;
                            cp[a * 3 + 2] = L[6] * fx + L[7] * fy + L[8] * fz;
                        }
                    }
                }
            }

            struct PairColTarget {
                std::size_t col_k;
                double ddx, ddy, ddz, dd2, wp, blo2, bhi2;
                std::uint8_t same_w;
            };
            struct UniqueBasePair {
                double c0x, c0y, c0z, w0, r0_base;
                std::int64_t pti;
                std::int64_t flat_q0;
                double flat_wq0, flat_wq1;
                double u_blo2, u_bhi2;
                double max_blo2, min_bhi2;
                double u_max_dp;
                std::size_t s_beg, s_end;
                std::size_t cs_beg, cs_end;
                bool const_sig;
                bool uniform_bounds;
                bool all_same_w;
            };

            std::vector<UniqueBasePair> unique_pairs;
            std::vector<PairColTarget> pair_col_targets;
            unique_pairs.reserve((n_at * (n_at + 1)) / 2);
            std::vector<std::uint8_t> qb_used_mask(n_sig_bins, 0);
            if (n_sig_bins <= 1) qb_used_mask[0] = 1;
            bool any_var_sig = false;

            const double* sh_sx_p = shift_plan->sh_sx.data();
            const double* sh_sy_p = shift_plan->sh_sy.data();
            const double* sh_sz_p = shift_plan->sh_sz.data();
            const double* sh_sn2_p = shift_plan->sh_sn2.data();

            const std::int64_t n_lut_i64 = static_cast<std::int64_t>(n_lut);
            const std::int64_t k_split_fd = (n_lut_i64 > 1 && inv_dr_lut > 0.0)
                ? std::clamp(static_cast<std::int64_t>(std::floor((r_split_val - r_lut_0) * inv_dr_lut)), std::int64_t{0}, n_lut_i64 - 1)
                : 0;
            const std::int64_t k_max_fd = (n_lut_i64 > 1 && inv_dr_lut > 0.0)
                ? std::clamp(static_cast<std::int64_t>(std::ceil((r_max_val - r_lut_0) * inv_dr_lut)), std::int64_t{0}, n_lut_i64 - 1)
                : (n_lut_i64 - 1);
            auto sig_to_q_fd = [&](double sv, std::int64_t& q0_o, double& wq0_o, double& wq1_o) {
                if (n_sig_bins <= 1) { q0_o = 0; wq0_o = 1.0; wq1_o = 0.0; return; }
                const double fs = (sv - sig_min) * inv_dsig;
                if (fs <= 0.0) { q0_o = 0; wq1_o = 0.0; }
                else if (fs >= static_cast<double>(n_sig_bins - 1)) { q0_o = n_sig_bins - 2; wq1_o = 1.0; }
                else { q0_o = static_cast<std::int64_t>(fs); wq1_o = fs - static_cast<double>(q0_o); }
                wq0_o = 1.0 - wq1_o;
            };
            const std::size_t n_pt_fd = static_cast<std::size_t>(n_sites) * static_cast<std::size_t>(n_sites);
            std::vector<std::uint8_t> pt_csig_fd(n_pt_fd, 1);
            std::vector<std::int64_t> pt_fq0_fd(n_pt_fd, 0);
            std::vector<double> pt_fwq0_fd(n_pt_fd, 1.0), pt_fwq1_fd(n_pt_fd, 0.0);
            std::vector<std::uint8_t> pt_qb_computed(n_pt_fd, 0);

            for (std::size_t ai = 0; ai < n_at; ++ai) {
                const std::int64_t sia = si_ptr[ai];
                const std::size_t aj_start = symm_ok ? ai : 0;
                for (std::size_t aj = aj_start; aj < n_at; ++aj) {
                    if (!any_in_mod[ai] && !any_in_mod[aj]) continue;
                    if (!pk_ptr[ai * n_at + aj]) continue;
                    const double pair_mult = (symm_ok && aj != ai) ? 2.0 : 1.0;
                    const std::int64_t sja = si_ptr[aj];
                    const double w0_st = pair_mult * b0_ptr[ai] * b0_ptr[aj] * inv_denom;
                    if (w0_st == 0.0 && !has_col_b) continue;

                    const double c0x = cart0[aj * 3 + 0] - cart0[ai * 3 + 0];
                    const double c0y = cart0[aj * 3 + 1] - cart0[ai * 3 + 1];
                    const double c0z = cart0[aj * 3 + 2] - cart0[ai * 3 + 2];
                    const double r0_base = std::sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
                    const std::int64_t pti_val = sia * n_sites + sja;
                    const std::size_t pti_u = static_cast<std::size_t>(pti_val);
                    if (!pt_qb_computed[pti_u]) {
                        pt_qb_computed[pti_u] = 1;
                        if (n_sig_bins > 1) {
                            const double* lrow_p = lut + pti_val * n_lut;
                            double s_lo = lrow_p[k_split_fd], s_hi = lrow_p[k_split_fd];
                            for (std::int64_t kl = k_split_fd + 1; kl <= k_max_fd; ++kl) {
                                const double sv = lrow_p[kl];
                                if (sv < s_lo) s_lo = sv;
                                if (sv > s_hi) s_hi = sv;
                            }
                            if (s_hi - s_lo <= 1e-10) {
                                pt_csig_fd[pti_u] = 1;
                                sig_to_q_fd(s_hi, pt_fq0_fd[pti_u], pt_fwq0_fd[pti_u], pt_fwq1_fd[pti_u]);
                                qb_used_mask[static_cast<std::size_t>(pt_fq0_fd[pti_u])] = 1;
                                if (static_cast<std::size_t>(pt_fq0_fd[pti_u]) + 1 < n_sig_bins) {
                                    qb_used_mask[static_cast<std::size_t>(pt_fq0_fd[pti_u]) + 1] = 1;
                                }
                            } else {
                                pt_csig_fd[pti_u] = 0;
                                any_var_sig = true;
                                std::int64_t q_lo = 0, q_hi = 0;
                                double w0_t, w1_t;
                                sig_to_q_fd(s_lo, q_lo, w0_t, w1_t);
                                sig_to_q_fd(s_hi, q_hi, w0_t, w1_t);
                                const std::size_t q_end = std::min<std::size_t>(n_sig_bins - 1, static_cast<std::size_t>(q_hi + 1));
                                for (std::size_t qb = static_cast<std::size_t>(q_lo); qb <= q_end; ++qb) {
                                    qb_used_mask[qb] = 1;
                                }
                            }
                        }
                    }
                    const bool c_sig = (pt_csig_fd[pti_u] != 0);
                    const std::int64_t fq0 = pt_fq0_fd[pti_u];
                    const double fwq0 = pt_fwq0_fd[pti_u], fwq1 = pt_fwq1_fd[pti_u];

                    const std::size_t cs_beg = pair_col_targets.size();
                    double u_max_dp = 0.0;
                    double u_blo2 = 1e300, u_bhi2 = -1.0;
                    double max_blo2 = -1.0, min_bhi2 = 1e300;
                    bool all_sw = true;
                    for (std::size_t gi_s = 0; gi_s < n_grp; ++gi_s) {
                        if (!grp_in_mod[gi_s * n_at + ai] && !grp_in_mod[gi_s * n_at + aj]) continue;
                        const auto& cg = st_col_groups[gi_s];
                        for (std::size_t q = 0; q < cg.cols.size(); ++q) {
                            const std::size_t col_k = cg.cols[q];
                            const double* cp = all_cart_p.data() + col_k * n_at * 3;
                            const double* b_cur_q = has_col_b ? (col_b_ptr + col_k * n_at) : b0_ptr;
                            const double cpx = cp[aj * 3 + 0] - cp[ai * 3 + 0];
                            const double cpy = cp[aj * 3 + 1] - cp[ai * 3 + 1];
                            const double cpz = cp[aj * 3 + 2] - cp[ai * 3 + 2];
                            const double ddx = cpx - c0x, ddy = cpy - c0y, ddz = cpz - c0z;
                            const double dd2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            const double wp_st = has_col_b ? (pair_mult * b_cur_q[ai] * b_cur_q[aj] * inv_denom) : w0_st;
                            const std::uint8_t same_w = (!has_col_b || std::abs(wp_st - w0_st) <= 1e-15) ? 1 : 0;
                            if (dd2 <= 1e-30 && same_w) continue;
                            if (!same_w) all_sw = false;
                            const double dp_dr = std::sqrt(dd2) + 1e-12;
                            if (dp_dr > u_max_dp) u_max_dp = dp_dr;
                            const double b_lo = (r_split_val > dp_dr) ? (r_split_val - dp_dr) : 0.0;
                            const double b_hi = r_max_val + dp_dr;
                            const double blo2 = b_lo * b_lo, bhi2 = b_hi * b_hi;
                            if (blo2 < u_blo2) u_blo2 = blo2;
                            if (bhi2 > u_bhi2) u_bhi2 = bhi2;
                            if (blo2 > max_blo2) max_blo2 = blo2;
                            if (bhi2 < min_bhi2) min_bhi2 = bhi2;
                            pair_col_targets.push_back(PairColTarget{col_k, ddx, ddy, ddz, dd2, wp_st, blo2, bhi2, same_w});
                        }
                    }
                    const std::size_t cs_end = pair_col_targets.size();
                    if (cs_end <= cs_beg) continue;

                    const double r_max_bnd = r0_base + u_max_dp;
                    const double s_lo = (r_split_val > r_max_bnd) ? (r_split_val - r_max_bnd) : 0.0;
                    const double s_hi = r_max_val + r_max_bnd;
                    const double s_lo2 = s_lo * s_lo, s_hi2 = s_hi * s_hi;
                    const double* s_beg_it = std::lower_bound(sh_sn2_p, sh_sn2_p + n_sh_act, s_lo2);
                    const double* s_end_it = std::upper_bound(s_beg_it, sh_sn2_p + n_sh_act, s_hi2);
                    const std::size_t idx_beg = static_cast<std::size_t>(s_beg_it - sh_sn2_p);
                    const std::size_t idx_end = static_cast<std::size_t>(s_end_it - sh_sn2_p);
                    if (idx_beg >= idx_end) {
                        pair_col_targets.resize(cs_beg);
                        continue;
                    }
                    const bool uni_bnd = (u_blo2 == max_blo2 && u_bhi2 == min_bhi2);
                    unique_pairs.push_back(UniqueBasePair{
                        c0x, c0y, c0z, w0_st, r0_base, pti_val, fq0, fwq0, fwq1,
                        u_blo2, u_bhi2, max_blo2, min_bhi2, u_max_dp, idx_beg, idx_end, cs_beg, cs_end, c_sig, uni_bnd, all_sw
                    });
                }
            }
            if (unique_pairs.empty()) return out_mat;

            std::vector<std::size_t> qb_to_comp(n_sig_bins, 0);
            std::vector<std::size_t> comp_to_qb;
            comp_to_qb.reserve(n_sig_bins);
            for (std::size_t qb = 0; qb < n_sig_bins; ++qb) {
                if (qb_used_mask[qb]) {
                    qb_to_comp[qb] = comp_to_qb.size();
                    comp_to_qb.push_back(qb);
                }
            }
            const std::size_t n_comp_qb = comp_to_qb.size();
            const std::size_t hist_comp_sz = n_comp_qb * static_cast<std::size_t>(n_fine);
            const std::size_t* qb_to_comp_p = qb_to_comp.data();

            struct ConstSigSlot {
                std::int64_t q0;
                double wq0, wq1;
            };
            std::vector<ConstSigSlot> const_slots;
            const bool use_const_slots = (!any_var_sig && n_sig_bins > 1);
            if (use_const_slots) {
                for (auto& up : unique_pairs) {
                    const std::int64_t q0_orig = up.flat_q0;
                    const double wq0_o = up.flat_wq0, wq1_o = up.flat_wq1;
                    std::size_t found_s = const_slots.size();
                    for (std::size_t si_s = 0; si_s < const_slots.size(); ++si_s) {
                        if (const_slots[si_s].q0 == q0_orig && std::abs(const_slots[si_s].wq1 - wq1_o) <= 1e-13) {
                            found_s = si_s;
                            break;
                        }
                    }
                    if (found_s == const_slots.size()) {
                        const_slots.push_back(ConstSigSlot{q0_orig, wq0_o, wq1_o});
                    }
                    up.flat_q0 = static_cast<std::int64_t>(found_s);
                    up.flat_wq0 = 1.0;
                    up.flat_wq1 = 0.0;
                }
            } else {
                for (auto& up : unique_pairs) {
                    if (up.const_sig && n_sig_bins > 1) {
                        up.flat_q0 = static_cast<std::int64_t>(qb_to_comp_p[static_cast<std::size_t>(up.flat_q0)]);
                    }
                }
            }
            const std::size_t n_hist_qb = use_const_slots ? const_slots.size() : n_comp_qb;

            const auto& kq_max_vec = spec_plan->kq_max;
            const auto& kern_offs = spec_plan->kern_offs;
            const auto& kern_sym_flat = spec_plan->kern_sym_flat;
            const bool any_large_kq = (kq_max_vec[n_sig_bins - 1] > kPdfDirectKernMaxHalfWidth);
            std::vector<std::int64_t> cslot_kq;
            std::vector<std::size_t> cslot_koff;
            std::vector<double> cslot_kflat;
            std::vector<std::complex<double>> cslot_spec;
            if (use_const_slots) {
                cslot_kq.resize(n_hist_qb);
                cslot_koff.resize(n_hist_qb);
                if (any_large_kq) cslot_spec.resize(n_hist_qb * n_spec);
                for (std::size_t cb = 0; cb < n_hist_qb; ++cb) {
                    const auto& cs_s = const_slots[cb];
                    const std::size_t q0 = static_cast<std::size_t>(cs_s.q0);
                    const bool has_q1 = (cs_s.wq1 != 0.0 && q0 + 1 < n_sig_bins);
                    const std::int64_t kq0 = kq_max_vec[q0];
                    const std::int64_t kq = has_q1 ? std::max(kq0, kq_max_vec[q0 + 1]) : kq0;
                    cslot_kq[cb] = kq;
                    cslot_koff[cb] = cslot_kflat.size();
                    const std::size_t klen = static_cast<std::size_t>(2 * kq + 1);
                    cslot_kflat.resize(cslot_kflat.size() + klen, 0.0);
                    double* dst_k = cslot_kflat.data() + cslot_koff[cb];
                    const double* k0p = kern_sym_flat.data() + kern_offs[q0];
                    if (!has_q1) {
                        for (std::int64_t d = -kq0; d <= kq0; ++d) {
                            dst_k[static_cast<std::size_t>(kq + d)] = cs_s.wq0 * k0p[static_cast<std::size_t>(kq0 + d)];
                        }
                    } else {
                        const std::int64_t kq1 = kq_max_vec[q0 + 1];
                        const double* k1p = kern_sym_flat.data() + kern_offs[q0 + 1];
                        for (std::int64_t d = -kq1; d <= kq1; ++d) {
                            dst_k[static_cast<std::size_t>(kq + d)] += cs_s.wq1 * k1p[static_cast<std::size_t>(kq1 + d)];
                        }
                        for (std::int64_t d = -kq0; d <= kq0; ++d) {
                            dst_k[static_cast<std::size_t>(kq + d)] += cs_s.wq0 * k0p[static_cast<std::size_t>(kq0 + d)];
                        }
                    }
                    if (kq > kPdfDirectKernMaxHalfWidth) {
                        std::complex<double>* ds = cslot_spec.data() + cb * n_spec;
                        const std::complex<double>* sk0 = spec_k_all.data() + q0 * n_spec;
                        if (!has_q1) {
                            for (std::size_t s = 0; s < n_spec; ++s) ds[s] = cs_s.wq0 * sk0[s];
                        } else {
                            const std::complex<double>* sk1 = spec_k_all.data() + (q0 + 1) * n_spec;
                            for (std::size_t s = 0; s < n_spec; ++s) ds[s] = cs_s.wq0 * sk0[s] + cs_s.wq1 * sk1[s];
                        }
                    }
                }
            }

            std::size_t max_grp_atoms = 0;
            for (const auto& cg : st_col_groups) {
                if (cg.sorted_atoms.size() > max_grp_atoms) max_grp_atoms = cg.sorted_atoms.size();
            }
            const bool use_per_group_stream = false;

            if (use_per_group_stream) {
                struct GrpPairSpan {
                    std::size_t up_i;
                    std::size_t cs_beg;
                    std::size_t cs_end;
                };
                std::vector<std::size_t> col_to_grp(n_cols, 0);
                std::vector<std::size_t> col_to_loc(n_cols, 0);
                for (std::size_t gi_s = 0; gi_s < n_grp; ++gi_s) {
                    const auto& cg = st_col_groups[gi_s];
                    for (std::size_t q = 0; q < cg.cols.size(); ++q) {
                        col_to_grp[cg.cols[q]] = gi_s;
                        col_to_loc[cg.cols[q]] = q;
                    }
                }
                std::vector<std::vector<GrpPairSpan>> grp_spans(n_grp);
                for (std::size_t up_i = 0; up_i < unique_pairs.size(); ++up_i) {
                    const auto& up = unique_pairs[up_i];
                    std::size_t cs = up.cs_beg;
                    while (cs < up.cs_end) {
                        const std::size_t gi_cur = col_to_grp[pair_col_targets[cs].col_k];
                        std::size_t cs_e = cs + 1;
                        while (cs_e < up.cs_end && col_to_grp[pair_col_targets[cs_e].col_k] == gi_cur) {
                            ++cs_e;
                        }
                        grp_spans[gi_cur].push_back(GrpPairSpan{up_i, cs, cs_e});
                        cs = cs_e;
                    }
                }
                std::vector<std::size_t> grp_order(n_grp);
                for (std::size_t gi_s = 0; gi_s < n_grp; ++gi_s) grp_order[gi_s] = gi_s;
                std::sort(grp_order.begin(), grp_order.end(), [&](std::size_t a, std::size_t b) {
                    return st_col_groups[a].sorted_atoms.size() > st_col_groups[b].sorted_atoms.size();
                });

                const std::int64_t b_stream_lo = std::clamp(
                    static_cast<std::int64_t>(std::floor(r_split_val * inv_dr_fine)),
                    std::int64_t{0},
                    std::max<std::int64_t>(0, n_fine - 2)
                );
                const std::size_t b_span = static_cast<std::size_t>(n_fine - b_stream_lo);
                const std::size_t* qb_to_comp_g = qb_to_comp.data();
                const UniqueBasePair* up_ptr_g = unique_pairs.data();
                const PairColTarget* pct_ptr_g = pair_col_targets.data();
                const int n_pthreads = std::min<int>(n_gthreads, static_cast<int>(n_grp));

                struct GrpStreamTlsBuf {
                    std::vector<double> h;
                    std::vector<std::uint8_t> qb_cb;
                    std::vector<std::uint8_t> qb_col;
                    std::vector<double> gx;
                    std::vector<double> gy;
                    std::vector<double> gz;
                    std::vector<double> gr0;
                    std::vector<double> gr1;
                    std::vector<std::uint8_t> bo_seen;
                    std::vector<std::size_t> touched_bo;
                    std::vector<double> hq_sum;
                    std::vector<std::complex<double>> spec_h;
                    std::vector<std::complex<double>> spec_sum;
                    std::vector<double> conv_buf;
                };
                static thread_local std::vector<GrpStreamTlsBuf> st_grp_tbufs;
                if (static_cast<int>(st_grp_tbufs.size()) < n_pthreads) {
                    st_grp_tbufs.resize(static_cast<std::size_t>(n_pthreads));
                }
                auto* st_grp_p = st_grp_tbufs.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(n_pthreads) if(n_pthreads > 1)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    auto& gb = st_grp_p[static_cast<std::size_t>(tid)];
                    if (gb.hq_sum.size() != static_cast<std::size_t>(n_fine)) {
                        gb.hq_sum.assign(static_cast<std::size_t>(n_fine), 0.0);
                    }
                    if (gb.gx.size() < b_span) {
                        gb.gx.assign(b_span, 0.0);
                        gb.gy.assign(b_span, 0.0);
                        gb.gz.assign(b_span, 0.0);
                        gb.gr0.assign(b_span, 0.0);
                        gb.gr1.assign(b_span, 0.0);
                        gb.bo_seen.assign(b_span, 0);
                    }
                    double* const gx_pg = gb.gx.data();
                    double* const gy_pg = gb.gy.data();
                    double* const gz_pg = gb.gz.data();
                    double* const gr0_pg = gb.gr0.data();
                    double* const gr1_pg = gb.gr1.data();
                    std::uint8_t* const bo_seen_pg = gb.bo_seen.data();
                    gb.touched_bo.reserve(std::min<std::size_t>(b_span, 4096));
                    if (any_large_kq) {
                        if (gb.spec_h.size() != n_spec) gb.spec_h.resize(n_spec);
                        if (gb.spec_sum.size() != n_spec) gb.spec_sum.resize(n_spec);
                        if (gb.conv_buf.size() != n_fft) gb.conv_buf.resize(n_fft);
                    }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (std::ptrdiff_t go_i = 0; go_i < static_cast<std::ptrdiff_t>(n_grp); ++go_i) {
                        const std::size_t gi_s = grp_order[static_cast<std::size_t>(go_i)];
                        const auto& spans_g = grp_spans[gi_s];
                        if (spans_g.empty()) continue;
                        const auto& cg = st_col_groups[gi_s];
                        const std::size_t kg = cg.cols.size();
                        const std::size_t cb_stride_g = b_span * kg;
                        const std::size_t need_h_g = n_hist_qb * cb_stride_g;
                        const std::size_t need_qc_g = n_hist_qb * kg;
                        if (gb.h.size() < need_h_g) {
                            gb.h.assign(need_h_g, 0.0);
                            gb.qb_cb.assign(n_hist_qb, 0);
                            gb.qb_col.assign(need_qc_g, 0);
                        } else {
                            if (gb.qb_cb.size() < n_hist_qb) gb.qb_cb.assign(n_hist_qb, 0);
                            if (gb.qb_col.size() < need_qc_g) gb.qb_col.assign(need_qc_g, 0);
                            double* hd = gb.h.data();
                            for (std::size_t cb = 0; cb < n_hist_qb; ++cb) {
                                if (gb.qb_cb[cb]) {
                                    std::fill_n(hd + cb * cb_stride_g, cb_stride_g, 0.0);
                                    gb.qb_cb[cb] = 0;
                                }
                            }
                            std::fill_n(gb.qb_col.data(), need_qc_g, std::uint8_t{0});
                        }
                        double* const h_base = gb.h.data();
                        std::uint8_t* const qb_cb_base = gb.qb_cb.data();
                        std::uint8_t* const qb_col_base = gb.qb_col.data();
                        const std::size_t* c2l_p = col_to_loc.data();

                        for (const auto& sp_g : spans_g) {
                            const UniqueBasePair& up = up_ptr_g[sp_g.up_i];
                            const double c0x = up.c0x, c0y = up.c0y, c0z = up.c0z;
                            const double w0_dp = up.w0;
                            const bool csig_dp = up.const_sig;
                            const std::int64_t fq0_dp = up.flat_q0;
                            const double fwq0_dp = up.flat_wq0, fwq1_dp = up.flat_wq1;
                            const double* lut_row_dp = lut + up.pti * n_lut;
                            const std::size_t cs_beg = sp_g.cs_beg, cs_end = sp_g.cs_end;
                            double g_blo2 = 1e300, g_bhi2 = -1.0;
                            double g_max_blo2 = -1.0, g_min_bhi2 = 1e300;
                            double g_max_dp2 = 0.0;
                            bool g_all_same_w = true;
                            for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                const auto& t_g = pct_ptr_g[cs];
                                if (t_g.blo2 < g_blo2) g_blo2 = t_g.blo2;
                                if (t_g.bhi2 > g_bhi2) g_bhi2 = t_g.bhi2;
                                if (t_g.blo2 > g_max_blo2) g_max_blo2 = t_g.blo2;
                                if (t_g.bhi2 < g_min_bhi2) g_min_bhi2 = t_g.bhi2;
                                if (t_g.dd2 > g_max_dp2) g_max_dp2 = t_g.dd2;
                                if (!t_g.same_w) g_all_same_w = false;
                            }
                            const double g_max_dp = std::sqrt(g_max_dp2) + 1e-12;
                            const double g_max_dfb = g_max_dp * inv_dr_fine;
                            const bool g_uni_bnd = (g_blo2 == g_max_blo2 && g_bhi2 == g_min_bhi2);
                            const bool use_local_g_acc = (
                                csig_dp && (n_sig_bins <= 1 || use_const_slots)
                                && (g_all_same_w ? w0_dp != 0.0 : true)
                                && (0.5 * g_max_dp2 * inv_dr_fine <= 1e-10 * std::sqrt(std::max(1.0, r2_split)))
                            );
                            gb.touched_bo.clear();

                            auto process_lane_g = [&](double dx0, double dy0, double dz0, double d20, double r0) {
                                const bool in0 = (d20 > r2_split && d20 <= r2_max);
                                const bool skip_tgt_bnd = g_uni_bnd || (d20 > g_max_blo2 && d20 <= g_min_bhi2);
                                const double inv_r0 = 1.0 / r0;
                                const double inv_d20 = inv_r0 * inv_r0;
                                const double fb0 = r0 * inv_dr_fine;
                                std::int64_t b0_0 = static_cast<std::int64_t>(fb0);
                                double wb1_0 = 0.0;
                                if (b0_0 < 0) { b0_0 = 0; wb1_0 = 0.0; }
                                else if (b0_0 >= n_fine - 1) { b0_0 = n_fine - 2; wb1_0 = 1.0; }
                                else { wb1_0 = fb0 - static_cast<double>(b0_0); }
                                if (b0_0 < b_stream_lo) { b0_0 = b_stream_lo; wb1_0 = 0.0; }
                                const double wb0_0 = 1.0 - wb1_0;
                                const double f_rem = fb0 - static_cast<double>(b0_0);
                                std::int64_t q0_orig = 0;
                                std::int64_t cq0_0 = fq0_dp;
                                double wq0_0 = fwq0_dp, wq1_0 = fwq1_dp;
                                double sig0_0 = 0.0, r_cell_lo = 1e300, r_cell_hi = -1e300, dsig_dr_0 = 0.0;
                                if (!csig_dp && n_sig_bins > 1) {
                                    const double u_lut = (r0 - r_lut_0) * inv_dr_lut;
                                    double sig0;
                                    if (u_lut <= 0.0) sig0 = lut_row_dp[0];
                                    else if (u_lut >= static_cast<double>(n_lut - 1)) sig0 = lut_row_dp[n_lut - 1];
                                    else {
                                        const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                        const double fl = u_lut - static_cast<double>(il);
                                        const double l0 = lut_row_dp[il];
                                        const double l1 = lut_row_dp[il + 1];
                                        sig0 = (1.0 - fl) * l0 + fl * l1;
                                        const double dr_lut = 1.0 / inv_dr_lut;
                                        r_cell_lo = r_lut_0 + static_cast<double>(il) * dr_lut;
                                        r_cell_hi = r_cell_lo + dr_lut;
                                        dsig_dr_0 = (l1 - l0) * inv_dr_lut;
                                    }
                                    sig0_0 = sig0;
                                    const double fs0 = (sig0 - sig_min) * inv_dsig;
                                    if (fs0 <= 0.0) { q0_orig = 0; wq1_0 = 0.0; }
                                    else if (fs0 >= static_cast<double>(n_sig_bins - 1)) { q0_orig = n_sig_bins - 2; wq1_0 = 1.0; }
                                    else { q0_orig = static_cast<std::int64_t>(fs0); wq1_0 = fs0 - static_cast<double>(q0_orig); }
                                    wq0_0 = 1.0 - wq1_0;
                                    cq0_0 = static_cast<std::int64_t>(qb_to_comp_g[static_cast<std::size_t>(q0_orig)]);
                                }
                                const std::size_t b0_off = static_cast<std::size_t>(b0_0 - b_stream_lo);
                                double* const p0_row0 = h_base + static_cast<std::size_t>(cq0_0) * cb_stride_g + b0_off * kg;
                                double* const p0_row1 = p0_row0 + cb_stride_g;
                                const bool has_wq0_0 = (wq0_0 != 0.0);
                                const bool has_wq1_0 = (wq1_0 != 0.0);
                                std::uint8_t* const qb_col_r0 = qb_col_base + static_cast<std::size_t>(cq0_0) * kg;
                                std::uint8_t* const qb_col_r1 = qb_col_r0 + kg;
                                if (in0) {
                                    if (n_sig_bins > 1) {
                                        if (has_wq0_0 && !qb_cb_base[cq0_0]) qb_cb_base[cq0_0] = 1;
                                        if (has_wq1_0 && !qb_cb_base[cq0_0 + 1]) qb_cb_base[cq0_0 + 1] = 1;
                                    } else if (!qb_cb_base[0]) {
                                        qb_cb_base[0] = 1;
                                    }
                                }

                                if ((g_all_same_w ? w0_dp != 0.0 : true) && in0 && skip_tgt_bnd && b0_0 >= 0 && b0_0 < n_fine - 1
                                    && f_rem >= g_max_dfb && f_rem < 1.0 - g_max_dfb && g_max_dp2 <= 1e-4 * d20) {
                                    const bool sig_int_ok = csig_dp || (
                                        r0 - g_max_dp >= r_cell_lo && r0 + g_max_dp <= r_cell_hi
                                        && (dsig_dr_0 == 0.0 || (
                                            wq1_0 >= std::abs(dsig_dr_0) * g_max_dp * inv_dsig
                                            && wq1_0 < 1.0 - std::abs(dsig_dr_0) * g_max_dp * inv_dsig
                                        ))
                                    );
                                    if (sig_int_ok) {
                                        const double inv_r0_dfb = inv_r0 * inv_dr_fine;
                                        const double vx = dx0 * inv_r0_dfb, vy = dy0 * inv_r0_dfb, vz = dz0 * inv_r0_dfb;
                                        if (use_local_g_acc) {
                                            if (!bo_seen_pg[b0_off]) {
                                                bo_seen_pg[b0_off] = 1;
                                                gb.touched_bo.push_back(b0_off);
                                            }
                                            if (g_all_same_w) {
                                                gx_pg[b0_off] += vx;
                                                gy_pg[b0_off] += vy;
                                                gz_pg[b0_off] += vz;
                                            } else {
                                                gx_pg[b0_off] += vx;
                                                gy_pg[b0_off] += vy;
                                                gz_pg[b0_off] += vz;
                                                gr0_pg[b0_off] += 1.0 - f_rem;
                                                gr1_pg[b0_off] += f_rem;
                                            }
                                            return;
                                        }
                                        if (g_all_same_w) {
                                            if (n_sig_bins <= 1) {
                                                for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                                    const PairColTarget& tgt = pct_ptr_g[cs];
                                                    const std::size_t loc_q = c2l_p[tgt.col_k];
                                                    const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                                    const double t_q = d_d2 * inv_d20;
                                                    const double dr_ex = r0 * (t_q / (std::sqrt(1.0 + t_q) + 1.0));
                                                    const double c1 = w0_dp * (dr_ex * inv_dr_fine);
                                                    p0_row0[loc_q] -= c1;
                                                    p0_row0[loc_q + kg] += c1;
                                                    if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                                }
                                            } else if (csig_dp || dsig_dr_0 == 0.0) {
                                                const double w_q0 = w0_dp * wq0_0, w_q1 = w0_dp * wq1_0;
                                                for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                                    const PairColTarget& tgt = pct_ptr_g[cs];
                                                    const std::size_t loc_q = c2l_p[tgt.col_k];
                                                    const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                                    const double t_q = d_d2 * inv_d20;
                                                    const double dr_ex = r0 * (t_q / (std::sqrt(1.0 + t_q) + 1.0));
                                                    const double df_b = dr_ex * inv_dr_fine;
                                                    if (has_wq0_0) {
                                                        const double c1 = w_q0 * df_b;
                                                        p0_row0[loc_q] -= c1;
                                                        p0_row0[loc_q + kg] += c1;
                                                        if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                    }
                                                    if (has_wq1_0) {
                                                        const double c1 = w_q1 * df_b;
                                                        p0_row1[loc_q] -= c1;
                                                        p0_row1[loc_q + kg] += c1;
                                                        if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                    }
                                                }
                                            } else {
                                                const double wq_dr = dsig_dr_0 * inv_dsig;
                                                const double w_q0 = w0_dp * wq0_0, w_q1 = w0_dp * wq1_0;
                                                for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                                    const PairColTarget& tgt = pct_ptr_g[cs];
                                                    const std::size_t loc_q = c2l_p[tgt.col_k];
                                                    const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                                    const double t_q = d_d2 * inv_d20;
                                                    const double dr_ex = r0 * (t_q / (std::sqrt(1.0 + t_q) + 1.0));
                                                    const double df_b = dr_ex * inv_dr_fine;
                                                    const double dq = w0_dp * wq_dr * dr_ex;
                                                    const double fp = f_rem + df_b;
                                                    p0_row0[loc_q] -= w_q0 * df_b + dq * (1.0 - fp);
                                                    p0_row0[loc_q + kg] += w_q0 * df_b - dq * fp;
                                                    p0_row1[loc_q] += -w_q1 * df_b + dq * (1.0 - fp);
                                                    p0_row1[loc_q + kg] += w_q1 * df_b + dq * fp;
                                                    if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                    if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                }
                                            }
                                        } else {
                                            const double wq_dr = (!csig_dp && dsig_dr_0 != 0.0) ? (dsig_dr_0 * inv_dsig) : 0.0;
                                            for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                                const PairColTarget& tgt = pct_ptr_g[cs];
                                                const std::size_t loc_q = c2l_p[tgt.col_k];
                                                double dr_ex = 0.0;
                                                if (tgt.dd2 > 1e-30) {
                                                    const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                                    const double t_q = d_d2 * inv_d20;
                                                    dr_ex = r0 * (t_q / (std::sqrt(1.0 + t_q) + 1.0));
                                                }
                                                const double df_b = dr_ex * inv_dr_fine;
                                                const double dw_w = tgt.same_w ? 0.0 : (tgt.wp - w0_dp);
                                                const double fp = f_rem + df_b;
                                                const double c0 = -w0_dp * df_b + dw_w * (1.0 - fp);
                                                const double c1 =  w0_dp * df_b + dw_w * fp;
                                                if (n_sig_bins <= 1) {
                                                    p0_row0[loc_q] += c0;
                                                    p0_row0[loc_q + kg] += c1;
                                                    if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                                } else if (wq_dr == 0.0) {
                                                    if (has_wq0_0) {
                                                        p0_row0[loc_q] += c0 * wq0_0;
                                                        p0_row0[loc_q + kg] += c1 * wq0_0;
                                                        if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                    }
                                                    if (has_wq1_0) {
                                                        p0_row1[loc_q] += c0 * wq1_0;
                                                        p0_row1[loc_q + kg] += c1 * wq1_0;
                                                        if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                    }
                                                } else {
                                                    const double dq = tgt.wp * wq_dr * dr_ex;
                                                    p0_row0[loc_q] += c0 * wq0_0 - dq * (1.0 - fp);
                                                    p0_row0[loc_q + kg] += c1 * wq0_0 - dq * fp;
                                                    p0_row1[loc_q] += c0 * wq1_0 + dq * (1.0 - fp);
                                                    p0_row1[loc_q + kg] += c1 * wq1_0 + dq * fp;
                                                    if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                    if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                }
                                            }
                                        }
                                        return;
                                    }
                                }

                                for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                    const PairColTarget& tgt = pct_ptr_g[cs];
                                    if (!skip_tgt_bnd && (d20 <= tgt.blo2 || d20 > tgt.bhi2)) continue;
                                    const std::size_t loc_q = c2l_p[tgt.col_k];
                                    const double dd2_q = tgt.dd2;
                                    const double wp_dp = tgt.wp;
                                    if (dd2_q <= 1e-30) {
                                        if (!in0) continue;
                                        const double dw_w = wp_dp - w0_dp;
                                        if (n_sig_bins <= 1) {
                                            p0_row0[loc_q] += dw_w * wb0_0;
                                            p0_row0[loc_q + kg] += dw_w * wb1_0;
                                            if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                        } else {
                                            if (has_wq0_0) {
                                                const double d0 = dw_w * wq0_0;
                                                p0_row0[loc_q] += d0 * wb0_0;
                                                p0_row0[loc_q + kg] += d0 * wb1_0;
                                                if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                            }
                                            if (has_wq1_0) {
                                                const double d1 = dw_w * wq1_0;
                                                p0_row1[loc_q] += d1 * wb0_0;
                                                p0_row1[loc_q + kg] += d1 * wb1_0;
                                                if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                            }
                                        }
                                        continue;
                                    }
                                    const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + dd2_q;
                                    const double d2p = d20 + d_d2;
                                    const bool inp = (d2p > r2_split && d2p <= r2_max);
                                    if (!in0 && !inp) continue;
                                    double dr_v = 0.0, rp = 0.0;
                                    bool have_rp = false;
                                    if (in0 && inp) {
                                        const double t_dd = d_d2 * inv_d20;
                                        dr_v = (std::abs(t_dd) <= 1e-4)
                                            ? (0.5 * d_d2 * inv_r0) * (1.0 - t_dd * (0.25 - 0.125 * t_dd))
                                            : (d_d2 / (r0 + std::sqrt(d2p)));
                                        rp = r0 + dr_v;
                                        have_rp = true;
                                        const double df_b = dr_v * inv_dr_fine;
                                        const double fp_rem = f_rem + df_b;
                                        if (b0_0 >= 0 && b0_0 < n_fine - 1 && fp_rem >= 0.0 && fp_rem < 1.0) {
                                            if (csig_dp) {
                                                const double dw_w = tgt.same_w ? 0.0 : (wp_dp - w0_dp);
                                                const double c0 = -w0_dp * df_b + dw_w * (1.0 - fp_rem);
                                                const double c1 = w0_dp * df_b + dw_w * fp_rem;
                                                if (n_sig_bins <= 1) {
                                                    p0_row0[loc_q] += c0;
                                                    p0_row0[loc_q + kg] += c1;
                                                    if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                                } else {
                                                    if (has_wq0_0) {
                                                        p0_row0[loc_q] += c0 * wq0_0;
                                                        p0_row0[loc_q + kg] += c1 * wq0_0;
                                                        if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                    }
                                                    if (has_wq1_0) {
                                                        p0_row1[loc_q] += c0 * wq1_0;
                                                        p0_row1[loc_q + kg] += c1 * wq1_0;
                                                        if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                    }
                                                }
                                                continue;
                                            } else {
                                                double sigp;
                                                if (rp >= r_cell_lo && rp <= r_cell_hi) {
                                                    sigp = sig0_0 + dr_v * dsig_dr_0;
                                                } else {
                                                    const double u_lut = (rp - r_lut_0) * inv_dr_lut;
                                                    if (u_lut <= 0.0) sigp = lut_row_dp[0];
                                                    else if (u_lut >= static_cast<double>(n_lut - 1)) sigp = lut_row_dp[n_lut - 1];
                                                    else {
                                                        const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                                        const double fl = u_lut - static_cast<double>(il);
                                                        sigp = (1.0 - fl) * lut_row_dp[il] + fl * lut_row_dp[il + 1];
                                                    }
                                                }
                                                const double fsp = (sigp - sig_min) * inv_dsig;
                                                std::int64_t q0p;
                                                double wq1p;
                                                if (fsp <= 0.0) { q0p = 0; wq1p = 0.0; }
                                                else if (fsp >= static_cast<double>(n_sig_bins - 1)) { q0p = n_sig_bins - 2; wq1p = 1.0; }
                                                else { q0p = static_cast<std::int64_t>(fsp); wq1p = fsp - static_cast<double>(q0p); }
                                                if (q0p == q0_orig) {
                                                    const double wq0p = 1.0 - wq1p;
                                                    const double w0_q0 = w0_dp * wq0_0, wp_q0 = wp_dp * wq0p;
                                                    const double dw_q0 = wp_q0 - w0_q0;
                                                    const double w0_q1 = w0_dp * wq1_0, wp_q1 = wp_dp * wq1p;
                                                    const double dw_q1 = wp_q1 - w0_q1;
                                                    if (w0_q0 != 0.0 || wp_q0 != 0.0) {
                                                        p0_row0[loc_q] += -w0_q0 * df_b + dw_q0 * (1.0 - fp_rem);
                                                        p0_row0[loc_q + kg] += w0_q0 * df_b + dw_q0 * fp_rem;
                                                        if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                                        if (!qb_cb_base[cq0_0]) qb_cb_base[cq0_0] = 1;
                                                    }
                                                    if (w0_q1 != 0.0 || wp_q1 != 0.0) {
                                                        p0_row1[loc_q] += -w0_q1 * df_b + dw_q1 * (1.0 - fp_rem);
                                                        p0_row1[loc_q + kg] += w0_q1 * df_b + dw_q1 * fp_rem;
                                                        if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                                        if (!qb_cb_base[cq0_0 + 1]) qb_cb_base[cq0_0 + 1] = 1;
                                                    }
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if (in0 && w0_dp != 0.0) {
                                        if (n_sig_bins <= 1) {
                                            p0_row0[loc_q] -= w0_dp * wb0_0;
                                            p0_row0[loc_q + kg] -= w0_dp * wb1_0;
                                            if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                        } else {
                                            if (has_wq0_0) {
                                                const double d0 = w0_dp * wq0_0;
                                                p0_row0[loc_q] -= d0 * wb0_0;
                                                p0_row0[loc_q + kg] -= d0 * wb1_0;
                                                if (!qb_col_r0[loc_q]) qb_col_r0[loc_q] = 1;
                                            }
                                            if (has_wq1_0) {
                                                const double d1 = w0_dp * wq1_0;
                                                p0_row1[loc_q] -= d1 * wb0_0;
                                                p0_row1[loc_q + kg] -= d1 * wb1_0;
                                                if (!qb_col_r1[loc_q]) qb_col_r1[loc_q] = 1;
                                            }
                                        }
                                    }
                                    if (inp && wp_dp != 0.0) {
                                        if (!have_rp) rp = std::sqrt(d2p);
                                        const double fbp = rp * inv_dr_fine;
                                        std::int64_t b0p = static_cast<std::int64_t>(fbp);
                                        double wb1p = 0.0;
                                        if (b0p < 0) { b0p = 0; wb1p = 0.0; }
                                        else if (b0p >= n_fine - 1) { b0p = n_fine - 2; wb1p = 1.0; }
                                        else { wb1p = fbp - static_cast<double>(b0p); }
                                        if (b0p < b_stream_lo) { b0p = b_stream_lo; wb1p = 0.0; }
                                        const double wb0p = 1.0 - wb1p;
                                        const std::size_t bp_off = static_cast<std::size_t>(b0p - b_stream_lo);
                                        if (n_sig_bins <= 1) {
                                            double* const p_row = h_base + bp_off * kg;
                                            p_row[loc_q] += wp_dp * wb0p;
                                            p_row[loc_q + kg] += wp_dp * wb1p;
                                            if (!qb_cb_base[0]) qb_cb_base[0] = 1;
                                            if (!qb_col_base[loc_q]) qb_col_base[loc_q] = 1;
                                        } else {
                                            std::int64_t cqp = fq0_dp;
                                            double wq0p = fwq0_dp, wq1p = fwq1_dp;
                                            if (!csig_dp) {
                                                double sigp;
                                                if (rp >= r_cell_lo && rp <= r_cell_hi) {
                                                    sigp = sig0_0 + (rp - r0) * dsig_dr_0;
                                                } else {
                                                    const double u_lut = (rp - r_lut_0) * inv_dr_lut;
                                                    if (u_lut <= 0.0) sigp = lut_row_dp[0];
                                                    else if (u_lut >= static_cast<double>(n_lut - 1)) sigp = lut_row_dp[n_lut - 1];
                                                    else {
                                                        const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                                        const double fl = u_lut - static_cast<double>(il);
                                                        sigp = (1.0 - fl) * lut_row_dp[il] + fl * lut_row_dp[il + 1];
                                                    }
                                                }
                                                const double fsp = (sigp - sig_min) * inv_dsig;
                                                std::int64_t q0p;
                                                if (fsp <= 0.0) { q0p = 0; wq1p = 0.0; }
                                                else if (fsp >= static_cast<double>(n_sig_bins - 1)) { q0p = n_sig_bins - 2; wq1p = 1.0; }
                                                else { q0p = static_cast<std::int64_t>(fsp); wq1p = fsp - static_cast<double>(q0p); }
                                                wq0p = 1.0 - wq1p;
                                                cqp = static_cast<std::int64_t>(qb_to_comp_g[static_cast<std::size_t>(q0p)]);
                                            }
                                            double* const pp_row0 = h_base + static_cast<std::size_t>(cqp) * cb_stride_g + bp_off * kg;
                                            if (wq0p != 0.0) {
                                                const double dp0 = wp_dp * wq0p;
                                                pp_row0[loc_q] += dp0 * wb0p;
                                                pp_row0[loc_q + kg] += dp0 * wb1p;
                                                if (!qb_cb_base[cqp]) qb_cb_base[cqp] = 1;
                                                if (!qb_col_base[static_cast<std::size_t>(cqp) * kg + loc_q]) {
                                                    qb_col_base[static_cast<std::size_t>(cqp) * kg + loc_q] = 1;
                                                }
                                            }
                                            if (wq1p != 0.0) {
                                                double* const pp_row1 = pp_row0 + cb_stride_g;
                                                const double dp1 = wp_dp * wq1p;
                                                pp_row1[loc_q] += dp1 * wb0p;
                                                pp_row1[loc_q + kg] += dp1 * wb1p;
                                                if (!qb_cb_base[cqp + 1]) qb_cb_base[cqp + 1] = 1;
                                                if (!qb_col_base[static_cast<std::size_t>(cqp + 1) * kg + loc_q]) {
                                                    qb_col_base[static_cast<std::size_t>(cqp + 1) * kg + loc_q] = 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            };

                            std::size_t s_idx = up.s_beg;
                            const std::size_t s_end = up.s_end;
                            for (; s_idx + 4 <= s_end; s_idx += 4) {
                                const double dx0 = c0x + sh_sx_p[s_idx + 0], dx1 = c0x + sh_sx_p[s_idx + 1], dx2 = c0x + sh_sx_p[s_idx + 2], dx3 = c0x + sh_sx_p[s_idx + 3];
                                const double dy0 = c0y + sh_sy_p[s_idx + 0], dy1 = c0y + sh_sy_p[s_idx + 1], dy2 = c0y + sh_sy_p[s_idx + 2], dy3 = c0y + sh_sy_p[s_idx + 3];
                                const double dz0 = c0z + sh_sz_p[s_idx + 0], dz1 = c0z + sh_sz_p[s_idx + 1], dz2 = c0z + sh_sz_p[s_idx + 2], dz3 = c0z + sh_sz_p[s_idx + 3];
                                const double d20_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                                const double d20_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
                                const double d20_2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
                                const double d20_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;
                                const bool m0 = (d20_0 > g_blo2 && d20_0 <= g_bhi2);
                                const bool m1 = (d20_1 > g_blo2 && d20_1 <= g_bhi2);
                                const bool m2 = (d20_2 > g_blo2 && d20_2 <= g_bhi2);
                                const bool m3 = (d20_3 > g_blo2 && d20_3 <= g_bhi2);
                                if (!(m0 || m1 || m2 || m3)) continue;
                                if (m0 && m1 && m2 && m3) {
                                    const double r_v[4] = {
                                        std::sqrt(d20_0), std::sqrt(d20_1), std::sqrt(d20_2), std::sqrt(d20_3)
                                    };
                                    process_lane_g(dx0, dy0, dz0, d20_0, r_v[0]);
                                    process_lane_g(dx1, dy1, dz1, d20_1, r_v[1]);
                                    process_lane_g(dx2, dy2, dz2, d20_2, r_v[2]);
                                    process_lane_g(dx3, dy3, dz3, d20_3, r_v[3]);
                                } else {
                                    if (m0) process_lane_g(dx0, dy0, dz0, d20_0, std::sqrt(d20_0));
                                    if (m1) process_lane_g(dx1, dy1, dz1, d20_1, std::sqrt(d20_1));
                                    if (m2) process_lane_g(dx2, dy2, dz2, d20_2, std::sqrt(d20_2));
                                    if (m3) process_lane_g(dx3, dy3, dz3, d20_3, std::sqrt(d20_3));
                                }
                            }
                            for (; s_idx < s_end; ++s_idx) {
                                const double dx0 = c0x + sh_sx_p[s_idx];
                                const double dy0 = c0y + sh_sy_p[s_idx];
                                const double dz0 = c0z + sh_sz_p[s_idx];
                                const double d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                                if (d20 > g_blo2 && d20 <= g_bhi2) {
                                    process_lane_g(dx0, dy0, dz0, d20, std::sqrt(d20));
                                }
                            }
                            if (use_local_g_acc && !gb.touched_bo.empty()) {
                                const std::size_t cb0 = (n_sig_bins <= 1) ? 0 : static_cast<std::size_t>(fq0_dp);
                                qb_cb_base[cb0] = 1;
                                std::uint8_t* qc0 = qb_col_base + cb0 * kg;
                                for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                    qc0[c2l_p[pct_ptr_g[cs].col_k]] = 1;
                                }
                                double* const h_c0 = h_base + cb0 * cb_stride_g;
                                for (std::size_t bo : gb.touched_bo) {
                                    bo_seen_pg[bo] = 0;
                                    const double vx = gx_pg[bo], vy = gy_pg[bo], vz = gz_pg[bo];
                                    if (g_all_same_w) {
                                        gx_pg[bo] = 0.0; gy_pg[bo] = 0.0; gz_pg[bo] = 0.0;
                                        if (vx == 0.0 && vy == 0.0 && vz == 0.0) continue;
                                        double* const r0 = h_c0 + bo * kg;
                                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                            const PairColTarget& tgt = pct_ptr_g[cs];
                                            const std::size_t loc_q = c2l_p[tgt.col_k];
                                            const double c1 = w0_dp * (vx * tgt.ddx + vy * tgt.ddy + vz * tgt.ddz);
                                            r0[loc_q] -= c1;
                                            r0[loc_q + kg] += c1;
                                        }
                                    } else {
                                        const double rw0 = gr0_pg[bo], rw1 = gr1_pg[bo];
                                        gx_pg[bo] = 0.0; gy_pg[bo] = 0.0; gz_pg[bo] = 0.0; gr0_pg[bo] = 0.0; gr1_pg[bo] = 0.0;
                                        if (vx == 0.0 && vy == 0.0 && vz == 0.0 && rw0 == 0.0 && rw1 == 0.0) continue;
                                        double* const r0 = h_c0 + bo * kg;
                                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                            const PairColTarget& tgt = pct_ptr_g[cs];
                                            const std::size_t loc_q = c2l_p[tgt.col_k];
                                            const double sdf = (tgt.dd2 <= 1e-30) ? 0.0 : (vx * tgt.ddx + vy * tgt.ddy + vz * tgt.ddz);
                                            const double dw_w = tgt.same_w ? 0.0 : (tgt.wp - w0_dp);
                                            r0[loc_q] += dw_w * rw0 - tgt.wp * sdf;
                                            r0[loc_q + kg] += dw_w * rw1 + tgt.wp * sdf;
                                        }
                                    }
                                }
                                gb.touched_bo.clear();
                            }
                        }

                        double* const hq_tail = gb.hq_sum.data() + static_cast<std::size_t>(b_stream_lo);
                        for (std::size_t q = 0; q < kg; ++q) {
                            const std::size_t col_k = cg.cols[q];
                            double* dst_row = out_ptr + col_k * static_cast<std::size_t>(n_fine);
                            bool any_fft_used = false;
                            if (any_large_kq) {
                                std::fill(gb.spec_sum.begin(), gb.spec_sum.end(), std::complex<double>(0.0, 0.0));
                            }
                            for (std::size_t cb = 0; cb < n_hist_qb; ++cb) {
                                if (!qb_col_base[cb * kg + q]) continue;
                                const double* src = h_base + cb * cb_stride_g + q;
                                std::int64_t nz_lo = -1, nz_hi = 0;
                                for (std::size_t bo = 0; bo < b_span; ++bo) {
                                    const double v = src[bo * kg];
                                    hq_tail[bo] = v;
                                    if (v != 0.0) {
                                        const std::int64_t b = b_stream_lo + static_cast<std::int64_t>(bo);
                                        if (nz_lo < 0) nz_lo = b;
                                        nz_hi = b + 1;
                                    }
                                }
                                if (nz_lo < 0) continue;
                                const std::int64_t kq = use_const_slots ? cslot_kq[cb] : kq_max_vec[comp_to_qb[cb]];
                                if (kq <= kPdfDirectKernMaxHalfWidth) {
                                    const double* kp = use_const_slots
                                        ? (cslot_kflat.data() + cslot_koff[cb])
                                        : (kern_sym_flat.data() + kern_offs[comp_to_qb[cb]]);
                                    apply_pdf_stream_kern_direct(
                                        gb.hq_sum.data(), nz_lo, nz_hi, n_fine, kq, kp, dst_row
                                    );
                                } else {
                                    any_fft_used = true;
                                    const std::complex<double>* sk = use_const_slots
                                        ? (cslot_spec.data() + cb * n_spec)
                                        : (spec_k_all.data() + comp_to_qb[cb] * n_spec);
                                    pocketfft::rfft_1d(gb.hq_sum.data(), static_cast<std::size_t>(n_fine), n_fft, gb.spec_h.data());
                                    for (std::size_t s = 0; s < n_spec; ++s) gb.spec_sum[s] += gb.spec_h[s] * sk[s];
                                }
                            }
                            if (any_fft_used) {
                                pocketfft::irfft_1d(gb.spec_sum.data(), n_fft, gb.conv_buf.data());
                                for (std::int64_t b = 0; b < n_fine; ++b) {
                                    dst_row[b] += gb.conv_buf[static_cast<std::size_t>(b)];
                                }
                            }
                        }
                    }
                }
                return out_mat;
            }

            // Build balanced shift-chunked work items over unique pairs
            struct PairShiftWork {
                std::size_t up_i;
                std::size_t s_beg;
                std::size_t s_end;
            };
            const std::size_t kMaxShiftChunk = 2048;
            std::vector<PairShiftWork> work_items;
            work_items.reserve(unique_pairs.size() * 2);
            for (std::size_t up_i = 0; up_i < unique_pairs.size(); ++up_i) {
                const std::size_t sb = unique_pairs[up_i].s_beg;
                const std::size_t se = unique_pairs[up_i].s_end;
                for (std::size_t s0 = sb; s0 < se; s0 += kMaxShiftChunk) {
                    work_items.push_back(PairShiftWork{up_i, s0, std::min(se, s0 + kMaxShiftChunk)});
                }
            }
            const std::size_t n_work = work_items.size();
            // Layout: tbuf.h[(cb * n_cols + col_k) * b_span + (b - b_stream_lo)]
            // Each (cb, col_k) slice fits in L1/L2 cache (~31 KB) and eliminates transpose completely.
            const std::int64_t b_stream_lo = std::clamp(
                static_cast<std::int64_t>(std::floor(r_split_val * inv_dr_fine)),
                std::int64_t{0},
                std::max<std::int64_t>(0, n_fine - 2)
            );
            const std::int64_t b_stream_hi = std::min<std::int64_t>(
                n_fine,
                std::max<std::int64_t>(b_stream_lo + 2, static_cast<std::int64_t>(std::ceil(r_max_val * inv_dr_fine)) + 3)
            );
            const std::size_t b_span = static_cast<std::size_t>(b_stream_hi - b_stream_lo);
            const std::size_t cb_stride = n_cols * b_span;
            const std::size_t n_bit_words = (b_span + 63) / 64;
            struct PwBinAcc {
                double x = 0.0, y = 0.0, z = 0.0, r0 = 0.0, r1 = 0.0;
            };
            struct StreamFdTlsThreadBuf {
                std::size_t prev_n_cols = 0;
                std::size_t prev_b_span = 0;
                std::size_t prev_n_comp_qb = 0;
                std::vector<double> h;
                std::vector<std::uint8_t> qb_cb;
                std::vector<std::uint8_t> qb_col;
                std::vector<PwBinAcc> pw_acc;
                std::vector<std::uint64_t> bo_bits;
                std::vector<std::uint32_t> bo_list;
            };
            (void)hist_comp_sz;
            static thread_local std::vector<StreamFdTlsThreadBuf> st_tbufs;
            const int n_wthreads = std::min<int>(n_gthreads, static_cast<int>(std::max<std::size_t>(1, n_work)));
            if (static_cast<int>(st_tbufs.size()) < n_wthreads) {
                st_tbufs.resize(static_cast<std::size_t>(n_wthreads));
            }
            auto* st_tbufs_p = st_tbufs.data();
            const UniqueBasePair* up_ptr = unique_pairs.data();
            const PairColTarget* pct_ptr = pair_col_targets.data();
            const PairShiftWork* wi_ptr = work_items.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(n_wthreads) if(n_wthreads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& tbuf = st_tbufs_p[static_cast<std::size_t>(tid)];
                const std::size_t need_h_sz = n_hist_qb * cb_stride;
                const std::size_t need_qc_sz = n_hist_qb * n_cols;
                if (tbuf.prev_n_cols == n_cols && tbuf.prev_b_span == b_span && tbuf.prev_n_comp_qb == n_hist_qb
                    && tbuf.h.size() == need_h_sz && tbuf.qb_cb.size() == n_hist_qb && tbuf.qb_col.size() == need_qc_sz) {
                    double* hd = tbuf.h.data();
                    for (std::size_t cb = 0; cb < n_hist_qb; ++cb) {
                        if (tbuf.qb_cb[cb]) {
                            std::uint8_t* qc_r = tbuf.qb_col.data() + cb * n_cols;
                            double* h_cb = hd + cb * cb_stride;
                            for (std::size_t ck = 0; ck < n_cols; ++ck) {
                                if (qc_r[ck]) {
                                    std::fill_n(h_cb + ck * b_span, b_span, 0.0);
                                    qc_r[ck] = 0;
                                }
                            }
                            tbuf.qb_cb[cb] = 0;
                        }
                    }
                } else {
                    tbuf.prev_n_cols = n_cols;
                    tbuf.prev_b_span = b_span;
                    tbuf.prev_n_comp_qb = n_hist_qb;
                    tbuf.h.assign(need_h_sz, 0.0);
                    tbuf.qb_cb.assign(n_hist_qb, 0);
                    tbuf.qb_col.assign(need_qc_sz, 0);
                }
                if (tbuf.pw_acc.size() < b_span) {
                    tbuf.pw_acc.assign(b_span, PwBinAcc{});
                }
                if (tbuf.bo_bits.size() < n_bit_words) {
                    tbuf.bo_bits.assign(n_bit_words, 0ULL);
                }
                tbuf.bo_list.reserve(std::min<std::size_t>(b_span, 4096));
                double* const h_base = tbuf.h.data();
                std::uint8_t* const qb_cb_base = tbuf.qb_cb.data();
                std::uint8_t* const qb_col_base = tbuf.qb_col.data();
                PwBinAcc* const pw_acc_p = tbuf.pw_acc.data();
                std::uint64_t* const bo_bits_p = tbuf.bo_bits.data();

                auto add_bins = [&](std::size_t cb_v, std::size_t col_v, std::size_t bo_v, double v0, double v1) {
                    double* p = h_base + cb_v * cb_stride + col_v * b_span + bo_v;
                    p[0] += v0;
                    p[1] += v1;
                    if (!qb_cb_base[cb_v]) qb_cb_base[cb_v] = 1;
                    if (!qb_col_base[cb_v * n_cols + col_v]) qb_col_base[cb_v * n_cols + col_v] = 1;
                };

                constexpr std::size_t kSfdTile = 64;
                double tile_dx[kSfdTile];
                double tile_dy[kSfdTile];
                double tile_dz[kSfdTile];
                double tile_d2[kSfdTile];
                double tile_r0[kSfdTile];
                std::uint16_t tile_hit_idx[kSfdTile];

#ifdef _OPENMP
#pragma omp for schedule(static, 4)
#endif
                for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(n_work); ++wi) {
                    const PairShiftWork& pw = wi_ptr[static_cast<std::size_t>(wi)];
                    const UniqueBasePair& up = up_ptr[pw.up_i];
                    const double c0x = up.c0x, c0y = up.c0y, c0z = up.c0z;
                    const double w0_dp = up.w0;
                    const bool csig_dp = up.const_sig;
                    const std::int64_t fq0_dp = up.flat_q0;
                    const double fwq0_dp = up.flat_wq0, fwq1_dp = up.flat_wq1;
                    const double* lut_row_dp = lut + up.pti * n_lut;
                    const double u_blo2 = up.u_blo2, u_bhi2 = up.u_bhi2;
                    const double max_blo2 = up.max_blo2, min_bhi2 = up.min_bhi2;
                    const bool uni_bnd = up.uniform_bounds;
                    const bool all_same_w_up = up.all_same_w;
                    const double u_max_dp_up = up.u_max_dp;
                    const double u_max_dp2_up = u_max_dp_up * u_max_dp_up;
                    const double u_max_dfb_up = u_max_dp_up * inv_dr_fine;
                    const std::size_t cs_beg = up.cs_beg, cs_end = up.cs_end;

                    auto process_lane = [&](double dx0, double dy0, double dz0, double d20, double r0) {
                        const bool in0 = (d20 > r2_split && d20 <= r2_max);
                        const bool skip_tgt_bnd = uni_bnd || (d20 > max_blo2 && d20 <= min_bhi2);
                        const double inv_r0 = 1.0 / r0;
                        const double inv_d20 = inv_r0 * inv_r0;
                        const double fb0 = r0 * inv_dr_fine;
                        std::int64_t b0_0 = static_cast<std::int64_t>(fb0);
                        double wb1_0 = 0.0;
                        if (b0_0 < 0) { b0_0 = 0; wb1_0 = 0.0; }
                        else if (b0_0 >= n_fine - 1) { b0_0 = n_fine - 2; wb1_0 = 1.0; }
                        else { wb1_0 = fb0 - static_cast<double>(b0_0); }
                        if (b0_0 < b_stream_lo) { b0_0 = b_stream_lo; wb1_0 = 0.0; }
                        const double wb0_0 = 1.0 - wb1_0;
                        const double f_rem = fb0 - static_cast<double>(b0_0);
                        std::int64_t q0_orig = 0;
                        std::int64_t cq0_0 = fq0_dp;
                        double wq0_0 = fwq0_dp, wq1_0 = fwq1_dp;
                        double sig0_0 = 0.0, r_cell_lo = 1e300, r_cell_hi = -1e300, dsig_dr_0 = 0.0;
                        if (!csig_dp && n_sig_bins > 1) {
                            const double u_lut = (r0 - r_lut_0) * inv_dr_lut;
                            double sig0;
                            if (u_lut <= 0.0) sig0 = lut_row_dp[0];
                            else if (u_lut >= static_cast<double>(n_lut - 1)) sig0 = lut_row_dp[n_lut - 1];
                            else {
                                const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                const double fl = u_lut - static_cast<double>(il);
                                const double l0 = lut_row_dp[il];
                                const double l1 = lut_row_dp[il + 1];
                                sig0 = (1.0 - fl) * l0 + fl * l1;
                                const double dr_lut = 1.0 / inv_dr_lut;
                                r_cell_lo = r_lut_0 + static_cast<double>(il) * dr_lut;
                                r_cell_hi = r_cell_lo + dr_lut;
                                dsig_dr_0 = (l1 - l0) * inv_dr_lut;
                            }
                            sig0_0 = sig0;
                            const double fs0 = (sig0 - sig_min) * inv_dsig;
                            if (fs0 <= 0.0) { q0_orig = 0; wq1_0 = 0.0; }
                            else if (fs0 >= static_cast<double>(n_sig_bins - 1)) { q0_orig = n_sig_bins - 2; wq1_0 = 1.0; }
                            else { q0_orig = static_cast<std::int64_t>(fs0); wq1_0 = fs0 - static_cast<double>(q0_orig); }
                            wq0_0 = 1.0 - wq1_0;
                            cq0_0 = static_cast<std::int64_t>(qb_to_comp_p[static_cast<std::size_t>(q0_orig)]);
                        }
                        const std::size_t b0_off = static_cast<std::size_t>(b0_0 - b_stream_lo);
                        const std::size_t cb0_u = (n_sig_bins <= 1) ? 0 : static_cast<std::size_t>(cq0_0);
                        const std::size_t cb1_u = cb0_u + 1;
                        const bool has_wq0_0 = (wq0_0 != 0.0);
                        const bool has_wq1_0 = (wq1_0 != 0.0);

                        if ((all_same_w_up ? w0_dp != 0.0 : true) && in0 && skip_tgt_bnd && b0_0 >= 0 && b0_0 < n_fine - 1
                            && f_rem >= u_max_dfb_up && f_rem < 1.0 - u_max_dfb_up && u_max_dp2_up <= 1e-4 * d20) {
                            const bool sig_int_ok = csig_dp || (
                                r0 - u_max_dp_up >= r_cell_lo && r0 + u_max_dp_up <= r_cell_hi
                                && (dsig_dr_0 == 0.0 || (
                                    wq1_0 >= std::abs(dsig_dr_0) * u_max_dp_up * inv_dsig
                                    && wq1_0 < 1.0 - std::abs(dsig_dr_0) * u_max_dp_up * inv_dsig
                                ))
                            );
                            if (sig_int_ok) {
                                const double inv_r0_dfb = inv_r0 * inv_dr_fine;
                                const double vx = dx0 * inv_r0_dfb, vy = dy0 * inv_r0_dfb, vz = dz0 * inv_r0_dfb;
                                if (all_same_w_up) {
                                    if (n_sig_bins <= 1) {
                                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                            const PairColTarget& tgt = pct_ptr[cs];
                                            const double c1 = w0_dp * (vx * tgt.ddx + vy * tgt.ddy + vz * tgt.ddz);
                                            add_bins(0, tgt.col_k, b0_off, -c1, c1);
                                        }
                                    } else if (csig_dp || dsig_dr_0 == 0.0) {
                                        const double w_q0 = w0_dp * wq0_0, w_q1 = w0_dp * wq1_0;
                                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                            const PairColTarget& tgt = pct_ptr[cs];
                                            const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                            const double t_q = d_d2 * inv_d20;
                                            const double s_q = (std::abs(t_q) <= 1e-2)
                                                ? (1.0 + t_q * (0.5 - t_q * (0.125 - t_q * (0.0625 - 0.0390625 * t_q))))
                                                : std::sqrt(1.0 + t_q);
                                            const double dr_ex = r0 * (t_q / (s_q + 1.0));
                                            const double df_b = dr_ex * inv_dr_fine;
                                            if (has_wq0_0) add_bins(cb0_u, tgt.col_k, b0_off, -w_q0 * df_b, w_q0 * df_b);
                                            if (has_wq1_0) add_bins(cb1_u, tgt.col_k, b0_off, -w_q1 * df_b, w_q1 * df_b);
                                        }
                                    } else {
                                        const double wq_dr = dsig_dr_0 * inv_dsig;
                                        const double w_q0 = w0_dp * wq0_0, w_q1 = w0_dp * wq1_0;
                                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                            const PairColTarget& tgt = pct_ptr[cs];
                                            const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                            const double t_q = d_d2 * inv_d20;
                                            const double s_q = (std::abs(t_q) <= 1e-2)
                                                ? (1.0 + t_q * (0.5 - t_q * (0.125 - t_q * (0.0625 - 0.0390625 * t_q))))
                                                : std::sqrt(1.0 + t_q);
                                            const double dr_ex = r0 * (t_q / (s_q + 1.0));
                                            const double df_b = dr_ex * inv_dr_fine;
                                            const double dq = w0_dp * wq_dr * dr_ex;
                                            const double fp = f_rem + df_b;
                                            add_bins(cb0_u, tgt.col_k, b0_off, -(w_q0 * df_b + dq * (1.0 - fp)), w_q0 * df_b - dq * fp);
                                            add_bins(cb1_u, tgt.col_k, b0_off, -w_q1 * df_b + dq * (1.0 - fp), w_q1 * df_b + dq * fp);
                                        }
                                    }
                                } else {
                                    const double wq_dr = (!csig_dp && dsig_dr_0 != 0.0) ? (dsig_dr_0 * inv_dsig) : 0.0;
                                    for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                        const PairColTarget& tgt = pct_ptr[cs];
                                        double dr_ex = 0.0;
                                        if (tgt.dd2 > 1e-30) {
                                            const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + tgt.dd2;
                                            const double t_q = d_d2 * inv_d20;
                                            const double s_q = (std::abs(t_q) <= 1e-2)
                                                ? (1.0 + t_q * (0.5 - t_q * (0.125 - t_q * (0.0625 - 0.0390625 * t_q))))
                                                : std::sqrt(1.0 + t_q);
                                            dr_ex = r0 * (t_q / (s_q + 1.0));
                                        }
                                        const double df_b = dr_ex * inv_dr_fine;
                                        const double dw_w = tgt.same_w ? 0.0 : (tgt.wp - w0_dp);
                                        const double fp = f_rem + df_b;
                                        const double c0 = -w0_dp * df_b + dw_w * (1.0 - fp);
                                        const double c1 =  w0_dp * df_b + dw_w * fp;
                                        if (n_sig_bins <= 1) {
                                            add_bins(0, tgt.col_k, b0_off, c0, c1);
                                        } else if (wq_dr == 0.0) {
                                            if (has_wq0_0) add_bins(cb0_u, tgt.col_k, b0_off, c0 * wq0_0, c1 * wq0_0);
                                            if (has_wq1_0) add_bins(cb1_u, tgt.col_k, b0_off, c0 * wq1_0, c1 * wq1_0);
                                        } else {
                                            const double dq = tgt.wp * wq_dr * dr_ex;
                                            add_bins(cb0_u, tgt.col_k, b0_off, c0 * wq0_0 - dq * (1.0 - fp), c1 * wq0_0 - dq * fp);
                                            add_bins(cb1_u, tgt.col_k, b0_off, c0 * wq1_0 + dq * (1.0 - fp), c1 * wq1_0 + dq * fp);
                                        }
                                    }
                                }
                                return;
                            }
                        }

                        for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                            const PairColTarget& tgt = pct_ptr[cs];
                            if (!skip_tgt_bnd && (d20 <= tgt.blo2 || d20 > tgt.bhi2)) continue;
                            const std::size_t col_k = tgt.col_k;
                            const double dd2_q = tgt.dd2;
                            const double wp_dp = tgt.wp;
                            if (dd2_q <= 1e-30) {
                                if (!in0) continue;
                                const double dw_w = wp_dp - w0_dp;
                                if (n_sig_bins <= 1) {
                                    add_bins(0, col_k, b0_off, dw_w * wb0_0, dw_w * wb1_0);
                                } else {
                                    if (has_wq0_0) add_bins(cb0_u, col_k, b0_off, dw_w * wq0_0 * wb0_0, dw_w * wq0_0 * wb1_0);
                                    if (has_wq1_0) add_bins(cb1_u, col_k, b0_off, dw_w * wq1_0 * wb0_0, dw_w * wq1_0 * wb1_0);
                                }
                                continue;
                            }
                            const double d_d2 = 2.0 * (dx0 * tgt.ddx + dy0 * tgt.ddy + dz0 * tgt.ddz) + dd2_q;
                            const double d2p = d20 + d_d2;
                            const bool inp = (d2p > r2_split && d2p <= r2_max);
                            if (!in0 && !inp) continue;
                            double dr_v = 0.0, rp = 0.0;
                            bool have_rp = false;
                            if (in0 && inp) {
                                const double t_dd = d_d2 * inv_d20;
                                dr_v = (std::abs(t_dd) <= 1e-3)
                                    ? (0.5 * d_d2 * inv_r0) * (1.0 - t_dd * (0.25 - t_dd * (0.125 - 0.078125 * t_dd)))
                                    : (d_d2 / (r0 + std::sqrt(d2p)));
                                rp = r0 + dr_v;
                                have_rp = true;
                                const double fb_p = rp * inv_dr_fine;
                                const double fp_rem = fb_p - static_cast<double>(b0_0);
                                if (csig_dp) {
                                    if (b0_0 >= 0 && b0_0 < n_fine - 1 && fp_rem >= 0.0 && fp_rem < 1.0) {
                                        const double dw_w = tgt.same_w ? 0.0 : (wp_dp - w0_dp);
                                        const double c0 = -w0_dp * (dr_v * inv_dr_fine) + dw_w * (1.0 - fp_rem);
                                        const double c1 =  w0_dp * (dr_v * inv_dr_fine) + dw_w * fp_rem;
                                        if (n_sig_bins <= 1) {
                                            add_bins(0, col_k, b0_off, c0, c1);
                                        } else {
                                            if (has_wq0_0) add_bins(cb0_u, col_k, b0_off, c0 * wq0_0, c1 * wq0_0);
                                            if (has_wq1_0) add_bins(cb1_u, col_k, b0_off, c0 * wq1_0, c1 * wq1_0);
                                        }
                                        continue;
                                    }
                                    if (b0_0 >= 0 && b0_0 < n_fine - 1) {
                                        if (n_sig_bins <= 1) {
                                            add_bins(0, col_k, b0_off, -w0_dp * wb0_0, -w0_dp * wb1_0);
                                        } else {
                                            if (has_wq0_0) add_bins(cb0_u, col_k, b0_off, -w0_dp * wq0_0 * wb0_0, -w0_dp * wq0_0 * wb1_0);
                                            if (has_wq1_0) add_bins(cb1_u, col_k, b0_off, -w0_dp * wq1_0 * wb0_0, -w0_dp * wq1_0 * wb1_0);
                                        }
                                    }
                                    const std::int64_t bp = static_cast<std::int64_t>(std::floor(fb_p));
                                    if (bp >= b_stream_lo && bp < n_fine - 1) {
                                        const double wb1p = fb_p - static_cast<double>(bp);
                                        const double wb0p = 1.0 - wb1p;
                                        const std::size_t bp_off = static_cast<std::size_t>(bp - b_stream_lo);
                                        if (n_sig_bins <= 1) {
                                            add_bins(0, col_k, bp_off, wp_dp * wb0p, wp_dp * wb1p);
                                        } else {
                                            if (has_wq0_0) add_bins(cb0_u, col_k, bp_off, wp_dp * wq0_0 * wb0p, wp_dp * wq0_0 * wb1p);
                                            if (has_wq1_0) add_bins(cb1_u, col_k, bp_off, wp_dp * wq1_0 * wb0p, wp_dp * wq1_0 * wb1p);
                                        }
                                    }
                                    continue;
                                }
                                const double df_b = dr_v * inv_dr_fine;
                                if (b0_0 >= 0 && b0_0 < n_fine - 1 && fp_rem >= 0.0 && fp_rem < 1.0) {
                                    double sigp;
                                    if (rp >= r_cell_lo && rp <= r_cell_hi) {
                                        sigp = sig0_0 + dr_v * dsig_dr_0;
                                    } else {
                                        const double u_lut = (rp - r_lut_0) * inv_dr_lut;
                                        if (u_lut <= 0.0) sigp = lut_row_dp[0];
                                        else if (u_lut >= static_cast<double>(n_lut - 1)) sigp = lut_row_dp[n_lut - 1];
                                        else {
                                            const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                            const double fl = u_lut - static_cast<double>(il);
                                            sigp = (1.0 - fl) * lut_row_dp[il] + fl * lut_row_dp[il + 1];
                                        }
                                    }
                                    const double fsp = (sigp - sig_min) * inv_dsig;
                                    std::int64_t q0p;
                                    double wq1p;
                                    if (fsp <= 0.0) { q0p = 0; wq1p = 0.0; }
                                    else if (fsp >= static_cast<double>(n_sig_bins - 1)) { q0p = n_sig_bins - 2; wq1p = 1.0; }
                                    else { q0p = static_cast<std::int64_t>(fsp); wq1p = fsp - static_cast<double>(q0p); }
                                    if (q0p == q0_orig) {
                                        const double wq0p = 1.0 - wq1p;
                                        const double w0_q0 = w0_dp * wq0_0, wp_q0 = wp_dp * wq0p;
                                        const double dw_q0 = wp_q0 - w0_q0;
                                        const double w0_q1 = w0_dp * wq1_0, wp_q1 = wp_dp * wq1p;
                                        const double dw_q1 = wp_q1 - w0_q1;
                                        if (w0_q0 != 0.0 || wp_q0 != 0.0) add_bins(cb0_u, col_k, b0_off, -w0_q0 * df_b + dw_q0 * (1.0 - fp_rem), w0_q0 * df_b + dw_q0 * fp_rem);
                                        if (w0_q1 != 0.0 || wp_q1 != 0.0) add_bins(cb1_u, col_k, b0_off, -w0_q1 * df_b + dw_q1 * (1.0 - fp_rem), w0_q1 * df_b + dw_q1 * fp_rem);
                                        continue;
                                    }
                                }
                            }
                            if (in0 && w0_dp != 0.0) {
                                if (n_sig_bins <= 1) {
                                    add_bins(0, col_k, b0_off, -w0_dp * wb0_0, -w0_dp * wb1_0);
                                } else {
                                    if (has_wq0_0) add_bins(cb0_u, col_k, b0_off, -w0_dp * wq0_0 * wb0_0, -w0_dp * wq0_0 * wb1_0);
                                    if (has_wq1_0) add_bins(cb1_u, col_k, b0_off, -w0_dp * wq1_0 * wb0_0, -w0_dp * wq1_0 * wb1_0);
                                }
                            }
                            if (inp && wp_dp != 0.0) {
                                if (!have_rp) rp = std::sqrt(d2p);
                                const double fbp = rp * inv_dr_fine;
                                std::int64_t b0p = static_cast<std::int64_t>(fbp);
                                double wb1p = 0.0;
                                if (b0p < 0) { b0p = 0; wb1p = 0.0; }
                                else if (b0p >= n_fine - 1) { b0p = n_fine - 2; wb1p = 1.0; }
                                else { wb1p = fbp - static_cast<double>(b0p); }
                                if (b0p < b_stream_lo) { b0p = b_stream_lo; wb1p = 0.0; }
                                const double wb0p = 1.0 - wb1p;
                                const std::size_t bp_off = static_cast<std::size_t>(b0p - b_stream_lo);
                                if (n_sig_bins <= 1) {
                                    add_bins(0, col_k, bp_off, wp_dp * wb0p, wp_dp * wb1p);
                                } else {
                                    std::int64_t cqp = fq0_dp;
                                    double wq0p = fwq0_dp, wq1p = fwq1_dp;
                                    if (!csig_dp) {
                                        double sigp;
                                        if (rp >= r_cell_lo && rp <= r_cell_hi) {
                                            sigp = sig0_0 + (rp - r0) * dsig_dr_0;
                                        } else {
                                            const double u_lut = (rp - r_lut_0) * inv_dr_lut;
                                            if (u_lut <= 0.0) sigp = lut_row_dp[0];
                                            else if (u_lut >= static_cast<double>(n_lut - 1)) sigp = lut_row_dp[n_lut - 1];
                                            else {
                                                const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                                const double fl = u_lut - static_cast<double>(il);
                                                sigp = (1.0 - fl) * lut_row_dp[il] + fl * lut_row_dp[il + 1];
                                            }
                                        }
                                        const double fsp = (sigp - sig_min) * inv_dsig;
                                        std::int64_t q0p;
                                        if (fsp <= 0.0) { q0p = 0; wq1p = 0.0; }
                                        else if (fsp >= static_cast<double>(n_sig_bins - 1)) { q0p = n_sig_bins - 2; wq1p = 1.0; }
                                        else { q0p = static_cast<std::int64_t>(fsp); wq1p = fsp - static_cast<double>(q0p); }
                                        wq0p = 1.0 - wq1p;
                                        cqp = static_cast<std::int64_t>(qb_to_comp_p[static_cast<std::size_t>(q0p)]);
                                    }
                                    if (wq0p != 0.0) add_bins(static_cast<std::size_t>(cqp), col_k, bp_off, wp_dp * wq0p * wb0p, wp_dp * wq0p * wb1p);
                                    if (wq1p != 0.0) add_bins(static_cast<std::size_t>(cqp + 1), col_k, bp_off, wp_dp * wq1p * wb0p, wp_dp * wq1p * wb1p);
                                }
                            }
                        }
                    };

                    const bool use_pw_g = (csig_dp && (cs_end - cs_beg >= 2) && (all_same_w_up ? w0_dp != 0.0 : true));
                    bool any_fast_hit = false;

                    const double r_ublo = std::sqrt(std::max(0.0, u_blo2));
                    const double r_ubhi = std::sqrt(std::max(0.0, u_bhi2));
                    const double r_sp = std::sqrt(std::max(0.0, r2_split));
                    const double r_mx = std::sqrt(std::max(0.0, r2_max));
                    const double r_mb0 = uni_bnd ? 0.0 : std::sqrt(std::max(0.0, max_blo2));
                    const double r_mb1 = uni_bnd ? r_mx : std::sqrt(std::max(0.0, min_bhi2));
                    const double g_min_r = std::max({r_sp, r_mb0, 100.0 * std::sqrt(std::max(0.0, u_max_dp2_up))}) + 1e-7;
                    const double g_max_r = std::min(r_mx, r_mb1) - 1e-7;
                    const double eff_lo_r = use_pw_g ? std::max(r_ublo, g_min_r) : r_ublo;
                    const double eff_hi_r = use_pw_g ? std::min(r_ubhi, g_max_r) : r_ubhi;
                    const double c0_len = std::sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
                    const double s_safe_lo_r = eff_lo_r + c0_len + 1e-6;
                    const double s_safe_hi_r = eff_hi_r - c0_len - 1e-6;
                    std::size_t s_in_lo = pw.s_end;
                    std::size_t s_in_hi = pw.s_end;
                    if (s_safe_hi_r > s_safe_lo_r && pw.s_end - pw.s_beg >= 16) {
                        const double* sn2_l = std::lower_bound(sh_sn2_p + pw.s_beg, sh_sn2_p + pw.s_end, s_safe_lo_r * s_safe_lo_r);
                        const double* sn2_h = std::lower_bound(sn2_l, sh_sn2_p + pw.s_end, s_safe_hi_r * s_safe_hi_r);
                        s_in_lo = static_cast<std::size_t>(sn2_l - sh_sn2_p);
                        s_in_hi = static_cast<std::size_t>(sn2_h - sh_sn2_p);
                    }
                    bool in_all_pw_g = false;
                    if (use_pw_g && s_in_lo < s_in_hi) {
                        if (s_safe_lo_r - c0_len > g_min_r && s_safe_hi_r + c0_len < g_max_r) {
                            in_all_pw_g = true;
                        }
                    }

                    auto run_fringe_sfd = [&](std::size_t r_beg, std::size_t r_end) {
                        for (std::size_t s0 = r_beg; s0 < r_end; s0 += kSfdTile) {
                            const std::size_t cnt = std::min(kSfdTile, r_end - s0);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double dx = c0x + sh_sx_p[s0 + k];
                                const double dy = c0y + sh_sy_p[s0 + k];
                                const double dz = c0z + sh_sz_p[s0 + k];
                                tile_dx[k] = dx;
                                tile_dy[k] = dy;
                                tile_dz[k] = dz;
                                tile_d2[k] = dx * dx + dy * dy + dz * dz;
                            }
                            std::size_t n_hit = 0;
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double d2v = tile_d2[k];
                                if (d2v > u_blo2 && d2v <= u_bhi2) {
                                    tile_hit_idx[n_hit] = static_cast<std::uint16_t>(k);
                                    tile_r0[n_hit] = d2v;
                                    ++n_hit;
                                }
                            }
                            if (n_hit == 0) continue;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                tile_r0[hi] = std::sqrt(tile_r0[hi]);
                            }
                            for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                const std::size_t k = tile_hit_idx[hi];
                                const double dx0 = tile_dx[k];
                                const double dy0 = tile_dy[k];
                                const double dz0 = tile_dz[k];
                                const double d20 = tile_d2[k];
                                const double r0 = tile_r0[hi];
                                if (use_pw_g && (d20 > r2_split && d20 <= r2_max)
                                    && (uni_bnd || (d20 > max_blo2 && d20 <= min_bhi2))
                                    && (u_max_dp2_up <= 1e-4 * d20)) {
                                    const double fb0 = r0 * inv_dr_fine;
                                    const std::int64_t b0_0 = static_cast<std::int64_t>(fb0);
                                    if (b0_0 >= b_stream_lo && b0_0 < n_fine - 1) {
                                        const double f_rem = fb0 - static_cast<double>(b0_0);
                                        if (f_rem >= u_max_dfb_up && f_rem < 1.0 - u_max_dfb_up) {
                                            const std::size_t b0_off = static_cast<std::size_t>(b0_0 - b_stream_lo);
                                            const double inv_r0_dfb = (1.0 / r0) * inv_dr_fine;
                                            bo_bits_p[b0_off >> 6] |= (1ULL << (b0_off & 63));
                                            any_fast_hit = true;
                                            PwBinAcc& ba = pw_acc_p[b0_off];
                                            ba.x += dx0 * inv_r0_dfb;
                                            ba.y += dy0 * inv_r0_dfb;
                                            ba.z += dz0 * inv_r0_dfb;
                                            if (!all_same_w_up) {
                                                ba.r0 += 1.0 - f_rem;
                                                ba.r1 += f_rem;
                                            }
                                            continue;
                                        }
                                    }
                                }
                                process_lane(dx0, dy0, dz0, d20, r0);
                            }
                        }
                    };
                    if (s_in_lo >= s_in_hi) {
                        run_fringe_sfd(pw.s_beg, pw.s_end);
                    } else {
                        run_fringe_sfd(pw.s_beg, s_in_lo);
                        for (std::size_t s0 = s_in_lo; s0 < s_in_hi; s0 += kSfdTile) {
                            const std::size_t cnt = std::min(kSfdTile, s_in_hi - s0);
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double dx = c0x + sh_sx_p[s0 + k];
                                const double dy = c0y + sh_sy_p[s0 + k];
                                const double dz = c0z + sh_sz_p[s0 + k];
                                tile_dx[k] = dx;
                                tile_dy[k] = dy;
                                tile_dz[k] = dz;
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                tile_d2[k] = d2;
                                tile_r0[k] = std::sqrt(d2);
                            }
                            if (in_all_pw_g) {
                                double tile_inv_r0[kSfdTile];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (std::size_t k = 0; k < cnt; ++k) {
                                    tile_inv_r0[k] = inv_dr_fine / tile_r0[k];
                                }
                                for (std::size_t k = 0; k < cnt; ++k) {
                                    const double r0 = tile_r0[k];
                                    const double fb0 = r0 * inv_dr_fine;
                                    const std::int64_t b0_0 = static_cast<std::int64_t>(fb0);
                                    if (b0_0 >= b_stream_lo && b0_0 < n_fine - 1) {
                                        const double f_rem = fb0 - static_cast<double>(b0_0);
                                        if (f_rem >= u_max_dfb_up && f_rem < 1.0 - u_max_dfb_up) {
                                            const std::size_t b0_off = static_cast<std::size_t>(b0_0 - b_stream_lo);
                                            const double inv_r0_dfb = tile_inv_r0[k];
                                            bo_bits_p[b0_off >> 6] |= (1ULL << (b0_off & 63));
                                            any_fast_hit = true;
                                            PwBinAcc& ba = pw_acc_p[b0_off];
                                            ba.x += tile_dx[k] * inv_r0_dfb;
                                            ba.y += tile_dy[k] * inv_r0_dfb;
                                            ba.z += tile_dz[k] * inv_r0_dfb;
                                            if (!all_same_w_up) {
                                                ba.r0 += 1.0 - f_rem;
                                                ba.r1 += f_rem;
                                            }
                                            continue;
                                        }
                                    }
                                    process_lane(tile_dx[k], tile_dy[k], tile_dz[k], tile_d2[k], r0);
                                }
                            } else {
                                for (std::size_t k = 0; k < cnt; ++k) {
                                    const double dx0 = tile_dx[k];
                                    const double dy0 = tile_dy[k];
                                    const double dz0 = tile_dz[k];
                                    const double d20 = tile_d2[k];
                                    const double r0 = tile_r0[k];
                                    if (use_pw_g && (d20 > r2_split && d20 <= r2_max)
                                        && (uni_bnd || (d20 > max_blo2 && d20 <= min_bhi2))
                                        && (u_max_dp2_up <= 1e-4 * d20)) {
                                        const double fb0 = r0 * inv_dr_fine;
                                        const std::int64_t b0_0 = static_cast<std::int64_t>(fb0);
                                        if (b0_0 >= b_stream_lo && b0_0 < n_fine - 1) {
                                            const double f_rem = fb0 - static_cast<double>(b0_0);
                                            if (f_rem >= u_max_dfb_up && f_rem < 1.0 - u_max_dfb_up) {
                                                const std::size_t b0_off = static_cast<std::size_t>(b0_0 - b_stream_lo);
                                                const double inv_r0_dfb = (1.0 / r0) * inv_dr_fine;
                                                bo_bits_p[b0_off >> 6] |= (1ULL << (b0_off & 63));
                                                any_fast_hit = true;
                                                PwBinAcc& ba = pw_acc_p[b0_off];
                                                ba.x += dx0 * inv_r0_dfb;
                                                ba.y += dy0 * inv_r0_dfb;
                                                ba.z += dz0 * inv_r0_dfb;
                                                if (!all_same_w_up) {
                                                    ba.r0 += 1.0 - f_rem;
                                                    ba.r1 += f_rem;
                                                }
                                                continue;
                                            }
                                        }
                                    }
                                    process_lane(dx0, dy0, dz0, d20, r0);
                                }
                            }
                        }
                        run_fringe_sfd(s_in_hi, pw.s_end);
                    }

                    if (use_pw_g && any_fast_hit) {
                        tbuf.bo_list.clear();
                        for (std::size_t wi_b = 0; wi_b < n_bit_words; ++wi_b) {
                            std::uint64_t w = bo_bits_p[wi_b];
                            if (w) {
                                bo_bits_p[wi_b] = 0ULL;
                                const std::size_t base_bo = wi_b << 6;
                                while (w) {
                                    const unsigned bit = static_cast<unsigned>(std::countr_zero(w));
                                    tbuf.bo_list.push_back(static_cast<std::uint32_t>(base_bo + bit));
                                    w &= (w - 1);
                                }
                            }
                        }
                        const std::size_t cb0 = (n_sig_bins <= 1) ? 0 : static_cast<std::size_t>(fq0_dp);
                        const bool has_wq0_g = (n_sig_bins <= 1) || (fwq0_dp != 0.0);
                        const bool has_wq1_g = (n_sig_bins > 1) && (fwq1_dp != 0.0);
                        if (has_wq0_g) {
                            qb_cb_base[cb0] = 1;
                            std::uint8_t* qc0 = qb_col_base + cb0 * n_cols;
                            for (std::size_t cs = cs_beg; cs < cs_end; ++cs) qc0[pct_ptr[cs].col_k] = 1;
                        }
                        if (has_wq1_g) {
                            qb_cb_base[cb0 + 1] = 1;
                            std::uint8_t* qc1 = qb_col_base + (cb0 + 1) * n_cols;
                            for (std::size_t cs = cs_beg; cs < cs_end; ++cs) qc1[pct_ptr[cs].col_k] = 1;
                        }
                        double* const h_c0_cb = h_base + cb0 * cb_stride;
                        double* const h_c1_cb = h_c0_cb + cb_stride;
                        const std::size_t n_bo_l = tbuf.bo_list.size();
                        const std::uint32_t* bo_l_p = tbuf.bo_list.data();
                        if (all_same_w_up) {
                            if (n_sig_bins <= 1 || !has_wq1_g) {
                                const double w_eff = (n_sig_bins <= 1) ? w0_dp : (w0_dp * fwq0_dp);
                                std::size_t cs = cs_beg;
                                for (; cs + 4 <= cs_end; cs += 4) {
                                    const bool last_blk = (cs + 4 == cs_end);
                                    const PairColTarget& t0 = pct_ptr[cs + 0];
                                    const PairColTarget& t1 = pct_ptr[cs + 1];
                                    const PairColTarget& t2 = pct_ptr[cs + 2];
                                    const PairColTarget& t3 = pct_ptr[cs + 3];
                                    const double dx0 = w_eff * t0.ddx, dy0 = w_eff * t0.ddy, dz0 = w_eff * t0.ddz;
                                    const double dx1 = w_eff * t1.ddx, dy1 = w_eff * t1.ddy, dz1 = w_eff * t1.ddz;
                                    const double dx2 = w_eff * t2.ddx, dy2 = w_eff * t2.ddy, dz2 = w_eff * t2.ddz;
                                    const double dx3 = w_eff * t3.ddx, dy3 = w_eff * t3.ddy, dz3 = w_eff * t3.ddz;
                                    double* __restrict r0 = h_c0_cb + t0.col_k * b_span;
                                    double* __restrict r1 = h_c0_cb + t1.col_k * b_span;
                                    double* __restrict r2 = h_c0_cb + t2.col_k * b_span;
                                    double* __restrict r3 = h_c0_cb + t3.col_k * b_span;
                                    for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                        const std::size_t bo = bo_l_p[bi];
                                        PwBinAcc& ba = pw_acc_p[bo];
                                        const double bx = ba.x, by = ba.y, bz = ba.z;
                                        const double c0 = bx * dx0 + by * dy0 + bz * dz0;
                                        const double c1 = bx * dx1 + by * dy1 + bz * dz1;
                                        const double c2 = bx * dx2 + by * dy2 + bz * dz2;
                                        const double c3 = bx * dx3 + by * dy3 + bz * dz3;
                                        r0[bo] -= c0; r0[bo + 1] += c0;
                                        r1[bo] -= c1; r1[bo + 1] += c1;
                                        r2[bo] -= c2; r2[bo + 1] += c2;
                                        r3[bo] -= c3; r3[bo + 1] += c3;
                                        if (last_blk) { ba.x = 0.0; ba.y = 0.0; ba.z = 0.0; }
                                    }
                                }
                                for (; cs < cs_end; ++cs) {
                                    const PairColTarget& tgt = pct_ptr[cs];
                                    const double ddx_w = w_eff * tgt.ddx;
                                    const double ddy_w = w_eff * tgt.ddy;
                                    const double ddz_w = w_eff * tgt.ddz;
                                    double* __restrict row0 = h_c0_cb + tgt.col_k * b_span;
                                    if (cs + 1 < cs_end) {
                                        for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                            const std::size_t bo = bo_l_p[bi];
                                            const PwBinAcc& ba = pw_acc_p[bo];
                                            const double c1 = ba.x * ddx_w + ba.y * ddy_w + ba.z * ddz_w;
                                            row0[bo] -= c1;
                                            row0[bo + 1] += c1;
                                        }
                                    } else {
                                        for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                            const std::size_t bo = bo_l_p[bi];
                                            PwBinAcc& ba = pw_acc_p[bo];
                                            const double c1 = ba.x * ddx_w + ba.y * ddy_w + ba.z * ddz_w;
                                            row0[bo] -= c1;
                                            row0[bo + 1] += c1;
                                            ba.x = 0.0; ba.y = 0.0; ba.z = 0.0;
                                        }
                                    }
                                }
                            } else {
                                const double w_e0 = w0_dp * fwq0_dp, w_e1 = w0_dp * fwq1_dp;
                                std::size_t cs = cs_beg;
                                if (has_wq0_g) {
                                    for (; cs + 4 <= cs_end; cs += 4) {
                                        const bool last_blk = (cs + 4 == cs_end);
                                        const PairColTarget& t0 = pct_ptr[cs + 0];
                                        const PairColTarget& t1 = pct_ptr[cs + 1];
                                        const PairColTarget& t2 = pct_ptr[cs + 2];
                                        const PairColTarget& t3 = pct_ptr[cs + 3];
                                        const double ddx0 = t0.ddx, ddy0 = t0.ddy, ddz0 = t0.ddz;
                                        const double ddx1 = t1.ddx, ddy1 = t1.ddy, ddz1 = t1.ddz;
                                        const double ddx2 = t2.ddx, ddy2 = t2.ddy, ddz2 = t2.ddz;
                                        const double ddx3 = t3.ddx, ddy3 = t3.ddy, ddz3 = t3.ddz;
                                        double* __restrict r0a = h_c0_cb + t0.col_k * b_span;
                                        double* __restrict r0b = h_c1_cb + t0.col_k * b_span;
                                        double* __restrict r1a = h_c0_cb + t1.col_k * b_span;
                                        double* __restrict r1b = h_c1_cb + t1.col_k * b_span;
                                        double* __restrict r2a = h_c0_cb + t2.col_k * b_span;
                                        double* __restrict r2b = h_c1_cb + t2.col_k * b_span;
                                        double* __restrict r3a = h_c0_cb + t3.col_k * b_span;
                                        double* __restrict r3b = h_c1_cb + t3.col_k * b_span;
                                        for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                            const std::size_t bo = bo_l_p[bi];
                                            PwBinAcc& ba = pw_acc_p[bo];
                                            const double bx = ba.x, by = ba.y, bz = ba.z;
                                            const double df0 = bx * ddx0 + by * ddy0 + bz * ddz0;
                                            const double df1 = bx * ddx1 + by * ddy1 + bz * ddz1;
                                            const double df2 = bx * ddx2 + by * ddy2 + bz * ddz2;
                                            const double df3 = bx * ddx3 + by * ddy3 + bz * ddz3;
                                            const double a0 = w_e0 * df0, b0 = w_e1 * df0;
                                            const double a1 = w_e0 * df1, b1 = w_e1 * df1;
                                            const double a2 = w_e0 * df2, b2 = w_e1 * df2;
                                            const double a3 = w_e0 * df3, b3 = w_e1 * df3;
                                            r0a[bo] -= a0; r0a[bo + 1] += a0; r0b[bo] -= b0; r0b[bo + 1] += b0;
                                            r1a[bo] -= a1; r1a[bo + 1] += a1; r1b[bo] -= b1; r1b[bo + 1] += b1;
                                            r2a[bo] -= a2; r2a[bo + 1] += a2; r2b[bo] -= b2; r2b[bo + 1] += b2;
                                            r3a[bo] -= a3; r3a[bo + 1] += a3; r3b[bo] -= b3; r3b[bo + 1] += b3;
                                            if (last_blk) { ba.x = 0.0; ba.y = 0.0; ba.z = 0.0; }
                                        }
                                    }
                                }
                                for (; cs < cs_end; ++cs) {
                                    const PairColTarget& tgt = pct_ptr[cs];
                                    const double ddx = tgt.ddx, ddy = tgt.ddy, ddz = tgt.ddz;
                                    double* __restrict row0 = has_wq0_g ? (h_c0_cb + tgt.col_k * b_span) : nullptr;
                                    double* __restrict row1 = h_c1_cb + tgt.col_k * b_span;
                                    const bool last_cs = (cs + 1 == cs_end);
                                    for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                        const std::size_t bo = bo_l_p[bi];
                                        PwBinAcc& ba = pw_acc_p[bo];
                                        const double df_b = ba.x * ddx + ba.y * ddy + ba.z * ddz;
                                        if (has_wq0_g) {
                                            const double c0v = w_e0 * df_b;
                                            row0[bo] -= c0v;
                                            row0[bo + 1] += c0v;
                                        }
                                        const double c1v = w_e1 * df_b;
                                        row1[bo] -= c1v;
                                        row1[bo + 1] += c1v;
                                        if (last_cs) {
                                            ba.x = 0.0; ba.y = 0.0; ba.z = 0.0;
                                        }
                                    }
                                }
                            }
                        } else if (cs_end - cs_beg == 3 && n_sig_bins > 1) {
                            const PairColTarget& t0 = pct_ptr[cs_beg];
                            const PairColTarget& t1 = pct_ptr[cs_beg + 1];
                            const PairColTarget& t2 = pct_ptr[cs_beg + 2];
                            const double ddx0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddx) : 0.0;
                            const double ddy0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddy) : 0.0;
                            const double ddz0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddz) : 0.0;
                            const double dw0 = t0.same_w ? 0.0 : (t0.wp - w0_dp);
                            const double ddx1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddx) : 0.0;
                            const double ddy1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddy) : 0.0;
                            const double ddz1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddz) : 0.0;
                            const double dw1 = t1.same_w ? 0.0 : (t1.wp - w0_dp);
                            const double ddx2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddx) : 0.0;
                            const double ddy2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddy) : 0.0;
                            const double ddz2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddz) : 0.0;
                            const double dw2 = t2.same_w ? 0.0 : (t2.wp - w0_dp);
                            double* __restrict r0_0 = h_c0_cb + t0.col_k * b_span;
                            double* __restrict r0_1 = h_c0_cb + t1.col_k * b_span;
                            double* __restrict r0_2 = h_c0_cb + t2.col_k * b_span;
                            double* __restrict r1_0 = has_wq1_g ? (h_c1_cb + t0.col_k * b_span) : nullptr;
                            double* __restrict r1_1 = has_wq1_g ? (h_c1_cb + t1.col_k * b_span) : nullptr;
                            double* __restrict r1_2 = has_wq1_g ? (h_c1_cb + t2.col_k * b_span) : nullptr;
                            for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                const std::size_t bo = bo_l_p[bi];
                                PwBinAcc& ba = pw_acc_p[bo];
                                const double bx = ba.x, by = ba.y, bz = ba.z, br0 = ba.r0, br1 = ba.r1;
                                ba.x = 0.0; ba.y = 0.0; ba.z = 0.0; ba.r0 = 0.0; ba.r1 = 0.0;
                                const double s0 = bx * ddx0 + by * ddy0 + bz * ddz0;
                                const double c0_0 = dw0 * br0 - s0, c1_0 = dw0 * br1 + s0;
                                const double s1 = bx * ddx1 + by * ddy1 + bz * ddz1;
                                const double c0_1 = dw1 * br0 - s1, c1_1 = dw1 * br1 + s1;
                                const double s2 = bx * ddx2 + by * ddy2 + bz * ddz2;
                                const double c0_2 = dw2 * br0 - s2, c1_2 = dw2 * br1 + s2;
                                if (has_wq0_g) {
                                    r0_0[bo] += c0_0 * fwq0_dp; r0_0[bo + 1] += c1_0 * fwq0_dp;
                                    r0_1[bo] += c0_1 * fwq0_dp; r0_1[bo + 1] += c1_1 * fwq0_dp;
                                    r0_2[bo] += c0_2 * fwq0_dp; r0_2[bo + 1] += c1_2 * fwq0_dp;
                                }
                                if (has_wq1_g) {
                                    r1_0[bo] += c0_0 * fwq1_dp; r1_0[bo + 1] += c1_0 * fwq1_dp;
                                    r1_1[bo] += c0_1 * fwq1_dp; r1_1[bo + 1] += c1_1 * fwq1_dp;
                                    r1_2[bo] += c0_2 * fwq1_dp; r1_2[bo + 1] += c1_2 * fwq1_dp;
                                }
                            }
                        } else if (cs_end - cs_beg == 6 && n_sig_bins > 1) {
                            const PairColTarget& t0 = pct_ptr[cs_beg];
                            const PairColTarget& t1 = pct_ptr[cs_beg + 1];
                            const PairColTarget& t2 = pct_ptr[cs_beg + 2];
                            const PairColTarget& t3 = pct_ptr[cs_beg + 3];
                            const PairColTarget& t4 = pct_ptr[cs_beg + 4];
                            const PairColTarget& t5 = pct_ptr[cs_beg + 5];
                            const double ddx0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddx) : 0.0;
                            const double ddy0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddy) : 0.0;
                            const double ddz0 = (t0.dd2 > 1e-30) ? (t0.wp * t0.ddz) : 0.0;
                            const double dw0 = t0.same_w ? 0.0 : (t0.wp - w0_dp);
                            const double ddx1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddx) : 0.0;
                            const double ddy1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddy) : 0.0;
                            const double ddz1 = (t1.dd2 > 1e-30) ? (t1.wp * t1.ddz) : 0.0;
                            const double dw1 = t1.same_w ? 0.0 : (t1.wp - w0_dp);
                            const double ddx2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddx) : 0.0;
                            const double ddy2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddy) : 0.0;
                            const double ddz2 = (t2.dd2 > 1e-30) ? (t2.wp * t2.ddz) : 0.0;
                            const double dw2 = t2.same_w ? 0.0 : (t2.wp - w0_dp);
                            const double ddx3 = (t3.dd2 > 1e-30) ? (t3.wp * t3.ddx) : 0.0;
                            const double ddy3 = (t3.dd2 > 1e-30) ? (t3.wp * t3.ddy) : 0.0;
                            const double ddz3 = (t3.dd2 > 1e-30) ? (t3.wp * t3.ddz) : 0.0;
                            const double dw3 = t3.same_w ? 0.0 : (t3.wp - w0_dp);
                            const double ddx4 = (t4.dd2 > 1e-30) ? (t4.wp * t4.ddx) : 0.0;
                            const double ddy4 = (t4.dd2 > 1e-30) ? (t4.wp * t4.ddy) : 0.0;
                            const double ddz4 = (t4.dd2 > 1e-30) ? (t4.wp * t4.ddz) : 0.0;
                            const double dw4 = t4.same_w ? 0.0 : (t4.wp - w0_dp);
                            const double ddx5 = (t5.dd2 > 1e-30) ? (t5.wp * t5.ddx) : 0.0;
                            const double ddy5 = (t5.dd2 > 1e-30) ? (t5.wp * t5.ddy) : 0.0;
                            const double ddz5 = (t5.dd2 > 1e-30) ? (t5.wp * t5.ddz) : 0.0;
                            const double dw5 = t5.same_w ? 0.0 : (t5.wp - w0_dp);
                            double* __restrict r0_0 = h_c0_cb + t0.col_k * b_span;
                            double* __restrict r0_1 = h_c0_cb + t1.col_k * b_span;
                            double* __restrict r0_2 = h_c0_cb + t2.col_k * b_span;
                            double* __restrict r0_3 = h_c0_cb + t3.col_k * b_span;
                            double* __restrict r0_4 = h_c0_cb + t4.col_k * b_span;
                            double* __restrict r0_5 = h_c0_cb + t5.col_k * b_span;
                            double* __restrict r1_0 = has_wq1_g ? (h_c1_cb + t0.col_k * b_span) : nullptr;
                            double* __restrict r1_1 = has_wq1_g ? (h_c1_cb + t1.col_k * b_span) : nullptr;
                            double* __restrict r1_2 = has_wq1_g ? (h_c1_cb + t2.col_k * b_span) : nullptr;
                            double* __restrict r1_3 = has_wq1_g ? (h_c1_cb + t3.col_k * b_span) : nullptr;
                            double* __restrict r1_4 = has_wq1_g ? (h_c1_cb + t4.col_k * b_span) : nullptr;
                            double* __restrict r1_5 = has_wq1_g ? (h_c1_cb + t5.col_k * b_span) : nullptr;
                            for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                const std::size_t bo = bo_l_p[bi];
                                PwBinAcc& ba = pw_acc_p[bo];
                                const double bx = ba.x, by = ba.y, bz = ba.z, br0 = ba.r0, br1 = ba.r1;
                                ba.x = 0.0; ba.y = 0.0; ba.z = 0.0; ba.r0 = 0.0; ba.r1 = 0.0;
                                const double s0 = bx * ddx0 + by * ddy0 + bz * ddz0;
                                const double c0_0 = dw0 * br0 - s0, c1_0 = dw0 * br1 + s0;
                                const double s1 = bx * ddx1 + by * ddy1 + bz * ddz1;
                                const double c0_1 = dw1 * br0 - s1, c1_1 = dw1 * br1 + s1;
                                const double s2 = bx * ddx2 + by * ddy2 + bz * ddz2;
                                const double c0_2 = dw2 * br0 - s2, c1_2 = dw2 * br1 + s2;
                                const double s3 = bx * ddx3 + by * ddy3 + bz * ddz3;
                                const double c0_3 = dw3 * br0 - s3, c1_3 = dw3 * br1 + s3;
                                const double s4 = bx * ddx4 + by * ddy4 + bz * ddz4;
                                const double c0_4 = dw4 * br0 - s4, c1_4 = dw4 * br1 + s4;
                                const double s5 = bx * ddx5 + by * ddy5 + bz * ddz5;
                                const double c0_5 = dw5 * br0 - s5, c1_5 = dw5 * br1 + s5;
                                if (has_wq0_g) {
                                    r0_0[bo] += c0_0 * fwq0_dp; r0_0[bo + 1] += c1_0 * fwq0_dp;
                                    r0_1[bo] += c0_1 * fwq0_dp; r0_1[bo + 1] += c1_1 * fwq0_dp;
                                    r0_2[bo] += c0_2 * fwq0_dp; r0_2[bo + 1] += c1_2 * fwq0_dp;
                                    r0_3[bo] += c0_3 * fwq0_dp; r0_3[bo + 1] += c1_3 * fwq0_dp;
                                    r0_4[bo] += c0_4 * fwq0_dp; r0_4[bo + 1] += c1_4 * fwq0_dp;
                                    r0_5[bo] += c0_5 * fwq0_dp; r0_5[bo + 1] += c1_5 * fwq0_dp;
                                }
                                if (has_wq1_g) {
                                    r1_0[bo] += c0_0 * fwq1_dp; r1_0[bo + 1] += c1_0 * fwq1_dp;
                                    r1_1[bo] += c0_1 * fwq1_dp; r1_1[bo + 1] += c1_1 * fwq1_dp;
                                    r1_2[bo] += c0_2 * fwq1_dp; r1_2[bo + 1] += c1_2 * fwq1_dp;
                                    r1_3[bo] += c0_3 * fwq1_dp; r1_3[bo + 1] += c1_3 * fwq1_dp;
                                    r1_4[bo] += c0_4 * fwq1_dp; r1_4[bo + 1] += c1_4 * fwq1_dp;
                                    r1_5[bo] += c0_5 * fwq1_dp; r1_5[bo + 1] += c1_5 * fwq1_dp;
                                }
                            }
                        } else {
                            for (std::size_t cs = cs_beg; cs < cs_end; ++cs) {
                                const PairColTarget& tgt = pct_ptr[cs];
                                const bool has_dd = (tgt.dd2 > 1e-30);
                                const double ddx = has_dd ? (tgt.wp * tgt.ddx) : 0.0;
                                const double ddy = has_dd ? (tgt.wp * tgt.ddy) : 0.0;
                                const double ddz = has_dd ? (tgt.wp * tgt.ddz) : 0.0;
                                const double dw_w = tgt.same_w ? 0.0 : (tgt.wp - w0_dp);
                                double* __restrict row0 = h_c0_cb + tgt.col_k * b_span;
                                double* __restrict row1 = (n_sig_bins > 1 && has_wq1_g) ? (h_c1_cb + tgt.col_k * b_span) : nullptr;
                                const bool last_cs = (cs + 1 == cs_end);
                                for (std::size_t bi = 0; bi < n_bo_l; ++bi) {
                                    const std::size_t bo = bo_l_p[bi];
                                    PwBinAcc& ba = pw_acc_p[bo];
                                    const double sdf = has_dd ? (ba.x * ddx + ba.y * ddy + ba.z * ddz) : 0.0;
                                    const double c0 = dw_w * ba.r0 - sdf;
                                    const double c1 = dw_w * ba.r1 + sdf;
                                    if (n_sig_bins <= 1) {
                                        row0[bo] += c0;
                                        row0[bo + 1] += c1;
                                    } else {
                                        if (has_wq0_g) {
                                            row0[bo] += c0 * fwq0_dp;
                                            row0[bo + 1] += c1 * fwq0_dp;
                                        }
                                        if (has_wq1_g) {
                                            row1[bo] += c0 * fwq1_dp;
                                            row1[bo + 1] += c1 * fwq1_dp;
                                        }
                                    }
                                    if (last_cs) {
                                        ba.x = 0.0; ba.y = 0.0; ba.z = 0.0; ba.r0 = 0.0; ba.r1 = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            std::vector<std::size_t> all_active_cols;
            all_active_cols.reserve(n_cols);
            for (const auto& cg : st_col_groups) {
                for (std::size_t col_k : cg.cols) all_active_cols.push_back(col_k);
            }
            const std::size_t n_act = all_active_cols.size();
            if (n_act == 0) return out_mat;

            struct ActCbWork {
                std::size_t cb;
                std::vector<int> active_ts;
            };
            std::vector<ActCbWork> act_cbs;
            act_cbs.reserve(n_hist_qb);
            for (std::size_t cb = 0; cb < n_hist_qb; ++cb) {
                std::vector<int> ts;
                for (int t = 0; t < n_wthreads; ++t) {
                    const auto& qbc = st_tbufs_p[static_cast<std::size_t>(t)].qb_col;
                    const std::uint8_t* qc_row = qbc.data() + cb * n_cols;
                    bool any_c = false;
                    for (std::size_t ci = 0; ci < n_act; ++ci) {
                        if (qc_row[all_active_cols[ci]]) {
                            any_c = true;
                            break;
                        }
                    }
                    if (any_c) ts.push_back(t);
                }
                if (!ts.empty()) {
                    act_cbs.push_back(ActCbWork{cb, std::move(ts)});
                }
            }
            if (act_cbs.empty()) return out_mat;

            const std::size_t n_act_cb = act_cbs.size();
            if (!any_large_kq && n_gthreads > 1 && n_act <= static_cast<std::size_t>(4 * n_gthreads) && b_span >= 512) {
                std::int64_t max_kq_act = 0;
                for (std::size_t c_loc = 0; c_loc < n_act_cb; ++c_loc) {
                    const std::size_t cb = act_cbs[c_loc].cb;
                    const std::int64_t kq = use_const_slots ? cslot_kq[cb] : kq_max_vec[comp_to_qb[cb]];
                    if (kq > max_kq_act) max_kq_act = kq;
                }
                const std::int64_t out_act_lo = std::max<std::int64_t>(0, b_stream_lo - max_kq_act);
                const std::int64_t out_act_hi = std::min<std::int64_t>(n_fine, b_stream_hi + max_kq_act);
                const std::int64_t out_span = std::max<std::int64_t>(1, out_act_hi - out_act_lo);
                const std::size_t tgt_chunks = (n_act < static_cast<std::size_t>(2 * n_gthreads))
                    ? static_cast<std::size_t>(n_act <= 2 ? 2 * n_gthreads : n_gthreads)
                    : 2;
                const std::size_t n_chunks = std::min<std::size_t>(
                    static_cast<std::size_t>(std::max<std::int64_t>(1, out_span / 256)),
                    tgt_chunks
                );
                const std::size_t nc_eff = std::max<std::size_t>(1, n_chunks);
                const std::size_t total_tasks = n_act * nc_eff;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_gthreads)
#endif
                {
                    static thread_local std::vector<double> hq_sum;
                    if (hq_sum.size() < static_cast<std::size_t>(n_fine)) {
                        hq_sum.resize(static_cast<std::size_t>(n_fine), 0.0);
                    }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (std::ptrdiff_t ti_s = 0; ti_s < static_cast<std::ptrdiff_t>(total_tasks); ++ti_s) {
                        const std::size_t ti_u = static_cast<std::size_t>(ti_s);
                        const std::size_t ci = ti_u / nc_eff;
                        const std::size_t ch = ti_u % nc_eff;
                        const std::size_t col_k = all_active_cols[ci];
                        const std::int64_t j_out_lo = out_act_lo + static_cast<std::int64_t>((ch * static_cast<std::size_t>(out_span)) / nc_eff);
                        const std::int64_t j_out_hi = out_act_lo + static_cast<std::int64_t>(((ch + 1) * static_cast<std::size_t>(out_span)) / nc_eff);
                        if (j_out_lo >= j_out_hi) continue;
                        double* dst_row = out_ptr + col_k * static_cast<std::size_t>(n_fine);

                        for (std::size_t c_loc = 0; c_loc < n_act_cb; ++c_loc) {
                            const auto& cbw = act_cbs[c_loc];
                            const std::size_t cb = cbw.cb;
                            const std::int64_t kq = use_const_slots ? cslot_kq[cb] : kq_max_vec[comp_to_qb[cb]];
                            const std::int64_t sum_lo = std::max<std::int64_t>(b_stream_lo, j_out_lo - kq);
                            const std::int64_t sum_hi = std::min<std::int64_t>(b_stream_hi, j_out_hi + kq);
                            if (sum_lo >= sum_hi) continue;

                            const double* src_first = nullptr;
                            std::size_t first_ti = 0;
                            for (std::size_t ti = 0; ti < cbw.active_ts.size(); ++ti) {
                                const int t = cbw.active_ts[ti];
                                if (st_tbufs_p[static_cast<std::size_t>(t)].qb_col[cb * n_cols + col_k]) {
                                    src_first = st_tbufs_p[static_cast<std::size_t>(t)].h.data() + cb * cb_stride + col_k * b_span;
                                    first_ti = ti;
                                    break;
                                }
                            }
                            if (src_first == nullptr) continue;

                            const std::size_t off_lo = static_cast<std::size_t>(sum_lo - b_stream_lo);
                            const std::size_t seg_len = static_cast<std::size_t>(sum_hi - sum_lo);
                            double* __restrict h_dst = hq_sum.data() + static_cast<std::size_t>(sum_lo);
                            std::memcpy(h_dst, src_first + off_lo, seg_len * sizeof(double));
                            for (std::size_t ti = first_ti + 1; ti < cbw.active_ts.size(); ++ti) {
                                const int t = cbw.active_ts[ti];
                                if (!st_tbufs_p[static_cast<std::size_t>(t)].qb_col[cb * n_cols + col_k]) continue;
                                const double* __restrict srct = st_tbufs_p[static_cast<std::size_t>(t)].h.data() + cb * cb_stride + col_k * b_span + off_lo;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (std::size_t bo = 0; bo < seg_len; ++bo) {
                                    h_dst[bo] += srct[bo];
                                }
                            }

                            std::int64_t nz_lo = -1;
                            std::int64_t nz_hi = 0;
                            for (std::size_t bo = 0; bo < seg_len; ++bo) {
                                if (h_dst[bo] != 0.0) {
                                    nz_lo = sum_lo + static_cast<std::int64_t>(bo);
                                    break;
                                }
                            }
                            if (nz_lo < 0) continue;
                            for (std::size_t bo = seg_len; bo-- > 0;) {
                                if (h_dst[bo] != 0.0) {
                                    nz_hi = sum_lo + static_cast<std::int64_t>(bo + 1);
                                    break;
                                }
                            }

                            const double* kp = use_const_slots
                                ? (cslot_kflat.data() + cslot_koff[cb])
                                : (kern_sym_flat.data() + kern_offs[comp_to_qb[cb]]);
                            apply_pdf_stream_kern_direct_range(
                                hq_sum.data(), nz_lo, nz_hi, n_fine, kq, kp, j_out_lo, j_out_hi, dst_row
                            );
                        }
                    }
                }
                return out_mat;
            }
            const int n_fthreads = std::min<int>(n_gthreads, static_cast<int>(std::max<std::size_t>(1, n_act)));
#ifdef _OPENMP
#pragma omp parallel num_threads(n_fthreads) if(n_fthreads > 1)
#endif
            {
                static thread_local std::vector<double> hq_sum;
                if (any_large_kq) {
                    hq_sum.assign(static_cast<std::size_t>(n_fine), 0.0);
                } else if (hq_sum.size() < static_cast<std::size_t>(n_fine)) {
                    hq_sum.resize(static_cast<std::size_t>(n_fine), 0.0);
                }
                std::vector<std::complex<double>> spec_h;
                std::vector<std::complex<double>> spec_sum_loc;
                std::vector<double> conv_buf;
                if (any_large_kq) {
                    spec_h.resize(n_spec);
                    spec_sum_loc.resize(n_spec);
                    conv_buf.resize(n_fft);
                }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (std::ptrdiff_t ci_s = 0; ci_s < static_cast<std::ptrdiff_t>(n_act); ++ci_s) {
                    const std::size_t ci = static_cast<std::size_t>(ci_s);
                    const std::size_t col_k = all_active_cols[ci];
                    double* dst_row = out_ptr + col_k * static_cast<std::size_t>(n_fine);
                    bool any_fft_used = false;
                    if (any_large_kq) {
                        std::fill(spec_sum_loc.begin(), spec_sum_loc.end(), std::complex<double>(0.0, 0.0));
                    }
                    for (std::size_t c_loc = 0; c_loc < n_act_cb; ++c_loc) {
                        const auto& cbw = act_cbs[c_loc];
                        const std::size_t cb = cbw.cb;
                        const double* src_first = nullptr;
                        std::size_t first_ti = 0;
                        for (std::size_t ti = 0; ti < cbw.active_ts.size(); ++ti) {
                            const int t = cbw.active_ts[ti];
                            if (st_tbufs_p[static_cast<std::size_t>(t)].qb_col[cb * n_cols + col_k]) {
                                src_first = st_tbufs_p[static_cast<std::size_t>(t)].h.data() + cb * cb_stride + col_k * b_span;
                                first_ti = ti;
                                break;
                            }
                        }
                        if (src_first == nullptr) continue;

                        double* __restrict h_dst = hq_sum.data() + static_cast<std::size_t>(b_stream_lo);
                        std::memcpy(h_dst, src_first, b_span * sizeof(double));
                        for (std::size_t ti = first_ti + 1; ti < cbw.active_ts.size(); ++ti) {
                            const int t = cbw.active_ts[ti];
                            if (!st_tbufs_p[static_cast<std::size_t>(t)].qb_col[cb * n_cols + col_k]) continue;
                            const double* __restrict srct = st_tbufs_p[static_cast<std::size_t>(t)].h.data() + cb * cb_stride + col_k * b_span;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t bo = 0; bo < b_span; ++bo) {
                                h_dst[bo] += srct[bo];
                            }
                        }

                        std::int64_t nz_lo = -1;
                        std::int64_t nz_hi = 0;
                        for (std::size_t bo = 0; bo < b_span; ++bo) {
                            if (h_dst[bo] != 0.0) {
                                nz_lo = b_stream_lo + static_cast<std::int64_t>(bo);
                                break;
                            }
                        }
                        if (nz_lo < 0) continue;
                        for (std::size_t bo = b_span; bo-- > 0;) {
                            if (h_dst[bo] != 0.0) {
                                nz_hi = b_stream_lo + static_cast<std::int64_t>(bo + 1);
                                break;
                            }
                        }

                        if (use_const_slots) {
                            const std::int64_t kq = cslot_kq[cb];
                            if (kq <= kPdfDirectKernMaxHalfWidth) {
                                apply_pdf_stream_kern_direct(
                                    hq_sum.data(), nz_lo, nz_hi, n_fine, kq,
                                    cslot_kflat.data() + cslot_koff[cb], dst_row
                                );
                            } else {
                                any_fft_used = true;
                                const std::complex<double>* sk = cslot_spec.data() + cb * n_spec;
                                pocketfft::rfft_1d(hq_sum.data(), static_cast<std::size_t>(n_fine), n_fft, spec_h.data());
                                for (std::size_t s = 0; s < n_spec; ++s) spec_sum_loc[s] += spec_h[s] * sk[s];
                            }
                        } else {
                            const std::size_t qb = comp_to_qb[cb];
                            const std::int64_t kq = kq_max_vec[qb];
                            if (kq <= kPdfDirectKernMaxHalfWidth) {
                                apply_pdf_stream_kern_direct(
                                    hq_sum.data(), nz_lo, nz_hi, n_fine, kq,
                                    kern_sym_flat.data() + kern_offs[qb], dst_row
                                );
                            } else {
                                any_fft_used = true;
                                const std::complex<double>* sk = spec_k_all.data() + qb * n_spec;
                                pocketfft::rfft_1d(hq_sum.data(), static_cast<std::size_t>(n_fine), n_fft, spec_h.data());
                                for (std::size_t s = 0; s < n_spec; ++s) spec_sum_loc[s] += spec_h[s] * sk[s];
                            }
                        }
                        std::fill_n(hq_sum.data() + static_cast<std::size_t>(nz_lo), static_cast<std::size_t>(nz_hi - nz_lo), 0.0);
                    }
                    if (any_large_kq && any_fft_used) {
                        pocketfft::irfft_1d(spec_sum_loc.data(), n_fft, conv_buf.data());
                        for (std::int64_t b = 0; b < n_fine; ++b) {
                            dst_row[b] += conv_buf[static_cast<std::size_t>(b)];
                        }
                    }
                }
            }
            return out_mat;
        }

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<double> cart_p(n_at * 3);
            std::vector<std::uint8_t> in_mod(n_at, 0);
            std::vector<StreamDiffPair> diff_pairs;
            std::vector<double> h_tot(hist_sz, 0.0);
            std::vector<std::uint8_t> qb_touched(n_sig_bins, 0);
            std::vector<std::complex<double>> spec_h(n_spec);
            std::vector<std::complex<double>> spec_sum(n_spec);
            std::vector<double> conv_buf(n_fft);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t k_s = 0; k_s < static_cast<std::ptrdiff_t>(n_cols); ++k_s) {
                const std::size_t col_k = static_cast<std::size_t>(k_s);
                const std::int64_t m_beg = c_moffs[col_k];
                const std::int64_t m_end = c_moffs[col_k + 1];
                double* dst_row = out_ptr + col_k * static_cast<std::size_t>(n_fine);
                std::fill_n(dst_row, static_cast<std::size_t>(n_fine), 0.0);
                if (m_beg >= m_end && !has_col_b) continue;
                if (n_sh_act == 0) continue;

                std::memcpy(cart_p.data(), cart0.data(), n_at * 3 * sizeof(double));
                const double* b_cur = has_col_b ? (col_b_ptr + col_k * n_at) : b0_ptr;
                std::fill(in_mod.begin(), in_mod.end(), 0);
                bool any_mod = false;
                for (std::int64_t m = m_beg; m < m_end; ++m) {
                    const std::size_t a = static_cast<std::size_t>(c_matoms[m]);
                    if (a < n_at) {
                        const double fx = c_mxyz[m * 3 + 0];
                        const double fy = c_mxyz[m * 3 + 1];
                        const double fz = c_mxyz[m * 3 + 2];
                        cart_p[a * 3 + 0] = L[0] * fx + L[1] * fy + L[2] * fz;
                        cart_p[a * 3 + 1] = L[3] * fx + L[4] * fy + L[5] * fz;
                        cart_p[a * 3 + 2] = L[6] * fx + L[7] * fy + L[8] * fz;
                        in_mod[a] = 1;
                        any_mod = true;
                    }
                }
                if (has_col_b) {
                    for (std::size_t a = 0; a < n_at; ++a) {
                        if (std::abs(b_cur[a] - b0_ptr[a]) > 1e-15) {
                            in_mod[a] = 1;
                            any_mod = true;
                        }
                    }
                }
                if (!any_mod) continue;

                diff_pairs.clear();
                for (std::size_t ai = 0; ai < n_at; ++ai) {
                    const std::int64_t sia = si_ptr[ai];
                    const std::size_t aj_start = symm_ok ? ai : 0;
                    for (std::size_t aj = aj_start; aj < n_at; ++aj) {
                        if (!in_mod[ai] && !in_mod[aj]) continue;
                        if (!pk_ptr[ai * n_at + aj]) continue;
                        const double pair_mult = (symm_ok && aj != ai) ? 2.0 : 1.0;
                        const std::int64_t sja = si_ptr[aj];
                        const double c0x = cart0[aj * 3 + 0] - cart0[ai * 3 + 0];
                        const double c0y = cart0[aj * 3 + 1] - cart0[ai * 3 + 1];
                        const double c0z = cart0[aj * 3 + 2] - cart0[ai * 3 + 2];
                        const double cpx = cart_p[aj * 3 + 0] - cart_p[ai * 3 + 0];
                        const double cpy = cart_p[aj * 3 + 1] - cart_p[ai * 3 + 1];
                        const double cpz = cart_p[aj * 3 + 2] - cart_p[ai * 3 + 2];
                        const double ddx = cpx - c0x, ddy = cpy - c0y, ddz = cpz - c0z;
                        const double dd2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        const double w0_st = pair_mult * b0_ptr[ai] * b0_ptr[aj] * inv_denom;
                        const double wp_st = pair_mult * b_cur[ai] * b_cur[aj] * inv_denom;
                        if (std::abs(wp_st - w0_st) <= 1e-15 && dd2 <= 1e-30) continue;
                        const double r0_2 = c0x * c0x + c0y * c0y + c0z * c0z;
                        const double rp_2 = cpx * cpx + cpy * cpy + cpz * cpz;
                        const double r0_max = std::sqrt(std::max(r0_2, rp_2));
                        const double dp_dr = std::sqrt(dd2) + 1e-12;
                        const double b_lo = (r_split_val > dp_dr) ? (r_split_val - dp_dr) : 0.0;
                        const double b_hi = r_max_val + dp_dr;
                        const std::int64_t pti_val = sia * n_sites + sja;
                        const double* lrow_p = lut + pti_val * n_lut;
                        const bool c_sig = (n_sig_bins <= 1) || (std::abs(lrow_p[n_lut - 1] - lrow_p[0]) <= 1e-12 && std::abs(lrow_p[n_lut / 2] - lrow_p[0]) <= 1e-12);
                        std::int64_t fq0 = 0;
                        double fwq0 = 1.0, fwq1 = 0.0;
                        if (c_sig && n_sig_bins > 1) {
                            const double fs = (lrow_p[0] - sig_min) * inv_dsig;
                            if (fs <= 0.0) { fq0 = 0; fwq1 = 0.0; }
                            else if (fs >= static_cast<double>(n_sig_bins - 1)) { fq0 = n_sig_bins - 2; fwq1 = 1.0; }
                            else { fq0 = static_cast<std::int64_t>(fs); fwq1 = fs - static_cast<double>(fq0); }
                            fwq0 = 1.0 - fwq1;
                        }
                        diff_pairs.push_back(StreamDiffPair{
                            c0x, c0y, c0z,
                            w0_st,
                            cpx, cpy, cpz,
                            wp_st,
                            ddx, ddy, ddz, dd2,
                            r0_max,
                            b_lo * b_lo,
                            b_hi * b_hi,
                            pti_val,
                            fq0, fwq0, fwq1,
                            c_sig
                        });
                    }
                }
                if (diff_pairs.empty()) continue;

                std::fill(qb_touched.begin(), qb_touched.end(), 0);
                double* h_tot_p = h_tot.data();
                std::uint8_t* qb_t_p = qb_touched.data();
                auto bin_stream = [&](double rv, std::int64_t pti, double w) {
                    const double u_lut = (rv - r_lut_0) * inv_dr_lut;
                    const double* lut_row = lut + pti * n_lut;
                    double sig;
                    if (u_lut <= 0.0) {
                        sig = lut_row[0];
                    } else if (u_lut >= static_cast<double>(n_lut - 1)) {
                        sig = lut_row[n_lut - 1];
                    } else {
                        const std::int64_t i_lut = static_cast<std::int64_t>(u_lut);
                        const double f_lut = u_lut - static_cast<double>(i_lut);
                        sig = (1.0 - f_lut) * lut_row[i_lut] + f_lut * lut_row[i_lut + 1];
                    }
                    const double fb = rv * inv_dr_fine;
                    std::int64_t b0 = static_cast<std::int64_t>(fb);
                    double wb1;
                    if (b0 < 0) {
                        b0 = 0;
                        wb1 = 0.0;
                    } else if (b0 >= n_fine - 1) {
                        b0 = n_fine - 2;
                        wb1 = 1.0;
                    } else {
                        wb1 = fb - static_cast<double>(b0);
                    }
                    const double wb0 = 1.0 - wb1;
                    if (n_sig_bins <= 1) {
                        h_tot_p[b0] += w * wb0;
                        h_tot_p[b0 + 1] += w * wb1;
                        qb_t_p[0] = 1;
                    } else {
                        const double fs = (sig - sig_min) * inv_dsig;
                        std::int64_t q0;
                        double wq1;
                        if (fs <= 0.0) {
                            q0 = 0;
                            wq1 = 0.0;
                        } else if (fs >= static_cast<double>(n_sig_bins - 1)) {
                            q0 = n_sig_bins - 2;
                            wq1 = 1.0;
                        } else {
                            q0 = static_cast<std::int64_t>(fs);
                            wq1 = fs - static_cast<double>(q0);
                        }
                        const double wq0 = 1.0 - wq1;
                        double* row0 = h_tot_p + q0 * n_fine;
                        double* row1 = row0 + n_fine;
                        row0[b0] += w * wq0 * wb0;
                        row0[b0 + 1] += w * wq0 * wb1;
                        row1[b0] += w * wq1 * wb0;
                        row1[b0 + 1] += w * wq1 * wb1;
                        qb_t_p[q0] = 1;
                        qb_t_p[q0 + 1] = 1;
                    }
                };

                const std::size_t n_dp = diff_pairs.size();
                for (std::size_t pi = 0; pi < n_dp; ++pi) {
                    const StreamDiffPair& dp = diff_pairs[pi];
                    const double s_lo = (r_split_val > dp.r0_max) ? (r_split_val - dp.r0_max) : 0.0;
                    const double s_hi = r_max_val + dp.r0_max;
                    const double s_lo2 = s_lo * s_lo;
                    const double s_hi2 = s_hi * s_hi;
                    auto it_beg = std::lower_bound(sh_act.begin(), sh_act.end(), s_lo2,
                        [](const PdfActiveShift& s, double v) { return s.sn2 < v; });
                    auto it_end = std::upper_bound(it_beg, sh_act.end(), s_hi2,
                        [](double v, const PdfActiveShift& s) { return v < s.sn2; });
                    const std::size_t idx_beg = static_cast<std::size_t>(it_beg - sh_act.begin());
                    const std::size_t idx_end = static_cast<std::size_t>(it_end - sh_act.begin());
                    const double b_lo2 = dp.band_lo2;
                    const double b_hi2 = dp.band_hi2;
                    const double dw_w = dp.wp - dp.w0;
                    const double ddx = dp.ddx, ddy = dp.ddy, ddz = dp.ddz, dd2 = dp.dd2;
                    const bool const_sig_dp = dp.const_sig;
                    const std::int64_t dp_fq0 = dp.flat_q0;
                    const double dp_fwq0 = dp.flat_wq0;
                    const double dp_fwq1 = dp.flat_wq1;
                    const bool occ_only_dp = (dd2 <= 1e-30);
                    auto bin_stream_flat = [&](double rv, double w) {
                        const double fb = rv * inv_dr_fine;
                        std::int64_t b0 = static_cast<std::int64_t>(fb);
                        double wb1;
                        if (b0 < 0) { b0 = 0; wb1 = 0.0; }
                        else if (b0 >= n_fine - 1) { b0 = n_fine - 2; wb1 = 1.0; }
                        else { wb1 = fb - static_cast<double>(b0); }
                        const double wb0 = 1.0 - wb1;
                        if (n_sig_bins <= 1) {
                            h_tot_p[b0] += w * wb0;
                            h_tot_p[b0 + 1] += w * wb1;
                            qb_t_p[0] = 1;
                        } else {
                            double* row0 = h_tot_p + dp_fq0 * n_fine;
                            double* row1 = row0 + n_fine;
                            row0[b0] += w * dp_fwq0 * wb0;
                            row0[b0 + 1] += w * dp_fwq0 * wb1;
                            row1[b0] += w * dp_fwq1 * wb0;
                            row1[b0 + 1] += w * dp_fwq1 * wb1;
                            qb_t_p[dp_fq0] = 1;
                            qb_t_p[dp_fq0 + 1] = 1;
                        }
                    };
                    if (occ_only_dp) {
                        for (std::size_t s_idx = idx_beg; s_idx < idx_end; ++s_idx) {
                            const PdfActiveShift& sh = sh_act_ptr[s_idx];
                            const double dx0 = dp.c0x + sh.sx, dy0 = dp.c0y + sh.sy, dz0 = dp.c0z + sh.sz;
                            const double d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                            if (d20 <= r2_split || d20 > r2_max) continue;
                            const double r0 = std::sqrt(d20);
                            if (const_sig_dp) bin_stream_flat(r0, dw_w);
                            else bin_stream(r0, dp.pti, dw_w);
                        }
                        continue;
                    }
                    for (std::size_t s_idx = idx_beg; s_idx < idx_end; ++s_idx) {
                        const PdfActiveShift& sh = sh_act_ptr[s_idx];
                        const double dx0 = dp.c0x + sh.sx, dy0 = dp.c0y + sh.sy, dz0 = dp.c0z + sh.sz;
                        const double d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                        if (d20 <= b_lo2 || d20 > b_hi2) continue;
                        const double d2p = d20 + 2.0 * (dx0 * ddx + dy0 * ddy + dz0 * ddz) + dd2;
                        const bool in0 = (d20 > r2_split && d20 <= r2_max);
                        const bool inp = (d2p > r2_split && d2p <= r2_max);
                        if (in0 && inp) {
                            const double r0 = std::sqrt(d20);
                            const double d_d2 = d2p - d20;
                            const double t_dd = d_d2 / d20;
                            const double dr_v = (std::abs(t_dd) <= 1e-4)
                                ? (0.5 * d_d2 / r0) * (1.0 - t_dd * (0.25 - 0.125 * t_dd))
                                : (d_d2 / (r0 + std::sqrt(d2p)));
                            const double fb0 = r0 * inv_dr_fine;
                            const std::int64_t b0 = static_cast<std::int64_t>(fb0);
                            const double f_rem = fb0 - static_cast<double>(b0);
                            const double df_b = dr_v * inv_dr_fine;
                            const double fp_rem = f_rem + df_b;
                            if (b0 >= 0 && b0 < n_fine - 1 && fp_rem >= 0.0 && fp_rem < 1.0 && const_sig_dp) {
                                const double c0 = -dp.w0 * df_b + dw_w * (1.0 - fp_rem);
                                const double c1 =  dp.w0 * df_b + dw_w * fp_rem;
                                if (n_sig_bins <= 1) {
                                    h_tot_p[b0] += c0;
                                    h_tot_p[b0 + 1] += c1;
                                    qb_t_p[0] = 1;
                                    continue;
                                }
                                double* row0 = h_tot_p + dp_fq0 * n_fine;
                                double* row1 = row0 + n_fine;
                                row0[b0] += c0 * dp_fwq0;
                                row0[b0 + 1] += c1 * dp_fwq0;
                                row1[b0] += c0 * dp_fwq1;
                                row1[b0 + 1] += c1 * dp_fwq1;
                                qb_t_p[dp_fq0] = 1;
                                qb_t_p[dp_fq0 + 1] = 1;
                                continue;
                            }
                        }
                        if (const_sig_dp) {
                            if (in0) bin_stream_flat(std::sqrt(d20), -dp.w0);
                            if (inp) bin_stream_flat(std::sqrt(d2p), dp.wp);
                        } else {
                            if (in0) bin_stream(std::sqrt(d20), dp.pti, -dp.w0);
                            if (inp) bin_stream(std::sqrt(d2p), dp.pti, dp.wp);
                        }
                    }
                }

                const auto& kq_max_vec = spec_plan->kq_max;
                const auto& kern_offs = spec_plan->kern_offs;
                const auto& kern_sym_flat = spec_plan->kern_sym_flat;
                bool any_fft_used = false;
                if (kq_max_vec[n_sig_bins - 1] > kPdfDirectKernMaxHalfWidth) {
                    std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                }
                for (std::size_t qb = 0; qb < n_sig_bins; ++qb) {
                    if (!qb_touched[qb]) continue;
                    double* hq = h_tot.data() + qb * static_cast<std::size_t>(n_fine);
                    std::int64_t nz_lo = -1, nz_hi = 0;
                    for (std::int64_t b = 0; b < n_fine; ++b) {
                        if (hq[b] != 0.0) {
                            if (nz_lo < 0) nz_lo = b;
                            nz_hi = b + 1;
                        }
                    }
                    if (nz_lo < 0) continue;
                    const std::int64_t kq = kq_max_vec[qb];
                    if (kq <= kPdfDirectKernMaxHalfWidth) {
                        apply_pdf_stream_kern_direct(
                            hq, nz_lo, nz_hi, n_fine, kq,
                            kern_sym_flat.data() + kern_offs[qb], dst_row
                        );
                    } else {
                        any_fft_used = true;
                        const std::complex<double>* sk = spec_k_all.data() + qb * n_spec;
                        pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_fine), n_fft, spec_h.data());
                        for (std::size_t s = 0; s < n_spec; ++s) {
                            spec_sum[s] += spec_h[s] * sk[s];
                        }
                    }
                    std::fill_n(hq, static_cast<std::size_t>(n_fine), 0.0);
                }
                if (any_fft_used) {
                    pocketfft::irfft_1d(spec_sum.data(), n_fft, conv_buf.data());
                    for (std::int64_t b = 0; b < n_fine; ++b) {
                        dst_row[b] += conv_buf[static_cast<std::size_t>(b)];
                    }
                }
            }
        }
    }

    return out_mat;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> eval_pdf_streaming_occ_fd_cols_native(
    const NbArray2DConst<double>& st_xyz0_arr,     // (n_at, 3) fractional
    const NbArray2DConst<double>& L_st_arr,        // (3, 3)
    const NbArray1DConst<double>& st_b0_arr,       // (n_at,)
    const NbArray1DConst<std::int64_t>& st_si_arr, // (n_at,)
    const NbArray1DConst<bool>& pk_st_arr,         // (n_at * n_at,)
    const NbArray2DConst<double>& all_sh_st_arr,   // (m_sh, 3)
    const NbArray1DConst<bool>& is_z_st_arr,       // (m_sh,)
    double r2_split,
    double r2_max,
    double r_lut_0,
    double inv_dr_lut,
    const NbArray2DConst<double>& pair_sigma_lut_arr, // (n_sites * n_sites, n_lut)
    std::int64_t n_sites,
    double dr_fine,
    double sig_min,
    double inv_dsig,
    const NbArray1DConst<double>& sig_nodes_arr,   // (n_sig_bins,)
    std::int64_t n_fine,
    double cut_factor,
    const NbArray1DConst<std::int64_t>& col_site_idx,
    const NbArray1DConst<double>& col_ratio,
    const NbArray1DConst<double>& col_denom_p
) {
    const std::size_t n_at = st_xyz0_arr.shape(0);
    const std::size_t m_sh = all_sh_st_arr.shape(0);
    const std::size_t n_lut = pair_sigma_lut_arr.shape(1);
    const std::size_t n_sig_bins = sig_nodes_arr.shape(0);
    const std::size_t n_cols = col_site_idx.shape(0);
    if (st_xyz0_arr.shape(1) != 3 || L_st_arr.shape(0) != 3 || L_st_arr.shape(1) != 3
        || st_b0_arr.shape(0) != n_at || st_si_arr.shape(0) != n_at
        || pk_st_arr.shape(0) != n_at * n_at || all_sh_st_arr.shape(1) != 3
        || is_z_st_arr.shape(0) != m_sh || n_sig_bins < 1 || n_fine < 2
        || n_lut < 1 || dr_fine <= 0.0
        || col_ratio.shape(0) != n_cols || col_denom_p.shape(0) != n_cols) {
        throw std::invalid_argument("eval_pdf_streaming_occ_fd_cols_native invalid arguments");
    }
    auto out_mat = make_numpy_2d<double>(n_cols, static_cast<std::size_t>(n_fine));
    if (n_cols == 0 || m_sh == 0 || n_at == 0) {
        if (n_cols > 0) std::fill_n(out_mat.data(), n_cols * static_cast<std::size_t>(n_fine), 0.0);
        return out_mat;
    }

    {
        nb::gil_scoped_release release;
        const double* xyz0 = st_xyz0_arr.data();
        const double* L = L_st_arr.data();
        const double* b0_ptr = st_b0_arr.data();
        const std::int64_t* si_ptr = st_si_arr.data();
        const bool* pk_ptr = pk_st_arr.data();
        const double* sh_ptr = all_sh_st_arr.data();
        const bool* zsh_ptr = is_z_st_arr.data();
        const double* lut = pair_sigma_lut_arr.data();
        const double* snodes = sig_nodes_arr.data();
        const std::int64_t* c_sidx = col_site_idx.data();
        const double* c_rat = col_ratio.data();
        const double* c_den = col_denom_p.data();
        double* out_ptr = out_mat.data();

        std::vector<double> cart0(n_at * 3);
        for (std::size_t a = 0; a < n_at; ++a) {
            const double fx = xyz0[a * 3 + 0], fy = xyz0[a * 3 + 1], fz = xyz0[a * 3 + 2];
            cart0[a * 3 + 0] = L[0] * fx + L[1] * fy + L[2] * fz;
            cart0[a * 3 + 1] = L[3] * fx + L[4] * fy + L[5] * fz;
            cart0[a * 3 + 2] = L[6] * fx + L[7] * fy + L[8] * fz;
        }
        const auto spec_plan = get_or_build_pdf_stream_spec_k_plan(
            snodes, n_sig_bins, n_fine, dr_fine, cut_factor
        );
        const std::size_t n_fft = spec_plan->n_fft;
        const std::size_t n_spec = spec_plan->n_spec;
        const auto& spec_k_all = spec_plan->spec_k_all;
        const auto shift_plan = get_or_build_pdf_shift_plan(sh_ptr, zsh_ptr, m_sh);
        const auto& sh_act = shift_plan->sh_act;
        const std::size_t n_sh_act = sh_act.size();
        const PdfActiveShift* sh_act_ptr = sh_act.data();

        bool symm_ok = shift_plan->shifts_symm_ok;
        for (std::size_t ai = 0; ai < n_at && symm_ok; ++ai) {
            for (std::size_t aj = ai + 1; aj < n_at; ++aj) {
                if (pk_ptr[ai * n_at + aj] != pk_ptr[aj * n_at + ai]) { symm_ok = false; break; }
            }
        }
        for (std::int64_t si = 0; si < n_sites && symm_ok; ++si) {
            for (std::int64_t sj = si + 1; sj < n_sites && symm_ok; ++sj) {
                const double* r1 = lut + (si * n_sites + sj) * n_lut;
                const double* r2 = lut + (sj * n_sites + si) * n_lut;
                for (std::size_t q = 0; q < n_lut; ++q) {
                    if (std::abs(r1[q] - r2[q]) > 1e-12) { symm_ok = false; break; }
                }
            }
        }

        const double inv_dr_fine = 1.0 / dr_fine;
        const double r_split_val = std::sqrt(std::max(0.0, r2_split));
        const double r_max_val = std::sqrt(std::max(0.0, r2_max));
        const std::size_t hist_sz = n_sig_bins * static_cast<std::size_t>(n_fine);
        const int nthreads = (n_cols >= 2) ? std::min<int>(clamp_threads(), static_cast<int>(n_cols)) : 1;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
            std::vector<double> h_tot(hist_sz, 0.0);
            std::vector<std::uint8_t> qb_touched(n_sig_bins, 0);
            std::vector<std::complex<double>> spec_h(n_spec);
            std::vector<std::complex<double>> spec_sum(n_spec);
            std::vector<double> conv_buf(n_fft);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(n_cols); ++ks) {
                const std::size_t k = static_cast<std::size_t>(ks);
                const std::int64_t s_io = c_sidx[k];
                double* dst_row = out_ptr + k * static_cast<std::size_t>(n_fine);
                std::fill_n(dst_row, static_cast<std::size_t>(n_fine), 0.0);
                if (s_io < 0 || s_io >= n_sites || c_den[k] == 0.0 || n_sh_act == 0) continue;

                const double ratio = c_rat[k];
                const double ratio_m1 = ratio - 1.0;
                const double ratio2_m1 = ratio * ratio - 1.0;
                const double inv_den = 1.0 / c_den[k];
                std::fill(qb_touched.begin(), qb_touched.end(), 0);
                double* h_tot_p = h_tot.data();
                std::uint8_t* qb_t_p = qb_touched.data();

                for (std::size_t ai = 0; ai < n_at; ++ai) {
                    const std::int64_t sia = si_ptr[ai];
                    const std::size_t aj_start = symm_ok ? ai : 0;
                    for (std::size_t aj = aj_start; aj < n_at; ++aj) {
                        const std::int64_t sja = si_ptr[aj];
                        if (sia != s_io && sja != s_io) continue;
                        if (!pk_ptr[ai * n_at + aj]) continue;
                        const double pair_mult = (symm_ok && aj != ai) ? 2.0 : 1.0;
                        const bool same_ss = (sia == s_io && sja == s_io);
                        const double w = pair_mult * b0_ptr[ai] * b0_ptr[aj] * (same_ss ? ratio2_m1 : ratio_m1) * inv_den;
                        if (w == 0.0) continue;

                        const double c0x = cart0[aj * 3 + 0] - cart0[ai * 3 + 0];
                        const double c0y = cart0[aj * 3 + 1] - cart0[ai * 3 + 1];
                        const double c0z = cart0[aj * 3 + 2] - cart0[ai * 3 + 2];
                        const double r0_base = std::sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
                        const double s_lo = (r_split_val > r0_base) ? (r_split_val - r0_base) : 0.0;
                        const double s_hi = r_max_val + r0_base;
                        const double s_lo2 = s_lo * s_lo, s_hi2 = s_hi * s_hi;
                        auto it_beg = std::lower_bound(sh_act.begin(), sh_act.end(), s_lo2,
                            [](const PdfActiveShift& s, double v) { return s.sn2 < v; });
                        auto it_end = std::upper_bound(it_beg, sh_act.end(), s_hi2,
                            [](double v, const PdfActiveShift& s) { return v < s.sn2; });
                        const std::size_t idx_beg = static_cast<std::size_t>(it_beg - sh_act.begin());
                        const std::size_t idx_end = static_cast<std::size_t>(it_end - sh_act.begin());
                        if (idx_beg >= idx_end) continue;

                        const std::int64_t pti_val = sia * n_sites + sja;
                        const double* lut_row = lut + pti_val * n_lut;
                        const bool c_sig = (n_sig_bins <= 1) || (std::abs(lut_row[n_lut - 1] - lut_row[0]) <= 1e-12 && std::abs(lut_row[n_lut / 2] - lut_row[0]) <= 1e-12);
                        std::int64_t fq0 = 0;
                        double fwq0 = 1.0, fwq1 = 0.0;
                        if (c_sig && n_sig_bins > 1) {
                            const double fs = (lut_row[0] - sig_min) * inv_dsig;
                            if (fs <= 0.0) { fq0 = 0; fwq1 = 0.0; }
                            else if (fs >= static_cast<double>(n_sig_bins - 1)) { fq0 = n_sig_bins - 2; fwq1 = 1.0; }
                            else { fq0 = static_cast<std::int64_t>(fs); fwq1 = fs - static_cast<double>(fq0); }
                            fwq0 = 1.0 - fwq1;
                        }

                        for (std::size_t s_idx = idx_beg; s_idx < idx_end; ++s_idx) {
                            const PdfActiveShift& sh = sh_act_ptr[s_idx];
                            const double dx0 = c0x + sh.sx, dy0 = c0y + sh.sy, dz0 = c0z + sh.sz;
                            const double d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                            if (d20 <= r2_split || d20 > r2_max) continue;
                            const double rv = std::sqrt(d20);
                            const double fb = rv * inv_dr_fine;
                            std::int64_t b0 = static_cast<std::int64_t>(fb);
                            double wb1;
                            if (b0 < 0) { b0 = 0; wb1 = 0.0; }
                            else if (b0 >= n_fine - 1) { b0 = n_fine - 2; wb1 = 1.0; }
                            else { wb1 = fb - static_cast<double>(b0); }
                            const double wb0 = 1.0 - wb1;
                            if (n_sig_bins <= 1) {
                                h_tot_p[b0] += w * wb0;
                                h_tot_p[b0 + 1] += w * wb1;
                                qb_t_p[0] = 1;
                            } else {
                                std::int64_t q0 = fq0;
                                double wq0 = fwq0, wq1 = fwq1;
                                if (!c_sig) {
                                    const double u_lut = (rv - r_lut_0) * inv_dr_lut;
                                    double sig;
                                    if (u_lut <= 0.0) sig = lut_row[0];
                                    else if (u_lut >= static_cast<double>(n_lut - 1)) sig = lut_row[n_lut - 1];
                                    else {
                                        const std::int64_t il = static_cast<std::int64_t>(u_lut);
                                        const double fl = u_lut - static_cast<double>(il);
                                        sig = (1.0 - fl) * lut_row[il] + fl * lut_row[il + 1];
                                    }
                                    const double fs = (sig - sig_min) * inv_dsig;
                                    if (fs <= 0.0) { q0 = 0; wq1 = 0.0; }
                                    else if (fs >= static_cast<double>(n_sig_bins - 1)) { q0 = n_sig_bins - 2; wq1 = 1.0; }
                                    else { q0 = static_cast<std::int64_t>(fs); wq1 = fs - static_cast<double>(q0); }
                                    wq0 = 1.0 - wq1;
                                }
                                double* row0 = h_tot_p + q0 * n_fine;
                                double* row1 = row0 + n_fine;
                                row0[b0] += w * wq0 * wb0; row0[b0 + 1] += w * wq0 * wb1;
                                row1[b0] += w * wq1 * wb0; row1[b0 + 1] += w * wq1 * wb1;
                                qb_t_p[q0] = 1; qb_t_p[q0 + 1] = 1;
                            }
                        }
                    }
                }

                const auto& kq_max_vec = spec_plan->kq_max;
                const auto& kern_offs = spec_plan->kern_offs;
                const auto& kern_sym_flat = spec_plan->kern_sym_flat;
                bool any_fft_used = false;
                if (kq_max_vec[n_sig_bins - 1] > kPdfDirectKernMaxHalfWidth) {
                    std::fill(spec_sum.begin(), spec_sum.end(), std::complex<double>(0.0, 0.0));
                }
                for (std::size_t qb = 0; qb < n_sig_bins; ++qb) {
                    if (!qb_touched[qb]) continue;
                    double* hq = h_tot_p + qb * static_cast<std::size_t>(n_fine);
                    std::int64_t nz_lo = -1, nz_hi = 0;
                    for (std::int64_t b = 0; b < n_fine; ++b) {
                        if (hq[b] != 0.0) {
                            if (nz_lo < 0) nz_lo = b;
                            nz_hi = b + 1;
                        }
                    }
                    if (nz_lo < 0) { std::fill_n(hq, static_cast<std::size_t>(n_fine), 0.0); continue; }
                    const std::int64_t kq = kq_max_vec[qb];
                    if (kq <= kPdfDirectKernMaxHalfWidth) {
                        apply_pdf_stream_kern_direct(
                            hq, nz_lo, nz_hi, n_fine, kq,
                            kern_sym_flat.data() + kern_offs[qb], dst_row
                        );
                    } else {
                        any_fft_used = true;
                        const std::complex<double>* sk = spec_k_all.data() + qb * n_spec;
                        pocketfft::rfft_1d(hq, static_cast<std::size_t>(n_fine), n_fft, spec_h.data());
                        for (std::size_t s = 0; s < n_spec; ++s) spec_sum[s] += spec_h[s] * sk[s];
                    }
                    std::fill_n(hq, static_cast<std::size_t>(n_fine), 0.0);
                }
                if (any_fft_used) {
                    pocketfft::irfft_1d(spec_sum.data(), n_fft, conv_buf.data());
                    for (std::int64_t b = 0; b < n_fine; ++b) {
                        dst_row[b] += conv_buf[static_cast<std::size_t>(b)];
                    }
                }
            }
        }
    }
    return out_mat;
}

nb::tuple group_shells_native(
    const NbArray1DConst<double>& r_ij,
    const NbArray1DConst<double>& sigma_ij,
    const NbArray1DConst<double>& w_bb,
    double denom_bb,
    double cut_factor
) {
    check_ptr_1d(r_ij, "r_ij");
    check_ptr_1d(sigma_ij, "sigma_ij");
    check_ptr_1d(w_bb, "w_bb");

    const std::int64_t n = static_cast<std::int64_t>(r_ij.shape(0));
    if (static_cast<std::int64_t>(sigma_ij.shape(0)) != n ||
        static_cast<std::int64_t>(w_bb.shape(0)) != n) {
        throw std::invalid_argument("group_shells_native shape mismatch");
    }

    std::vector<double> sh_r;
    std::vector<double> sh_rk;
    std::vector<double> sh_sig;
    std::vector<double> sh_cut;
    std::vector<double> sh_amp;
    double max_shell_cut = 0.0;

    if (n > 0) {
        nb::gil_scoped_release release;
        const double* rp = r_ij.data();
        const double* sp = sigma_ij.data();
        const double* wp = w_bb.data();

        struct PairKey {
            std::int64_t rk;
            std::int64_t sk;
            std::int64_t idx;
        };

        std::vector<std::int64_t> rk_arr(static_cast<std::size_t>(n));
        std::vector<std::int64_t> sk_arr(static_cast<std::size_t>(n));
        std::int64_t rk_min = std::numeric_limits<std::int64_t>::max();
        std::int64_t rk_max = std::numeric_limits<std::int64_t>::min();

        const int nthreads = (n >= 4096) ? clamp_threads() : 1;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(min:rk_min) reduction(max:rk_max)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t i = 0; i < n; ++i) {
                const std::int64_t rki = std::llrint(rp[i] * 1e6);
                const std::int64_t ski = std::llrint(sp[i] * 1e6);
                rk_arr[static_cast<std::size_t>(i)] = rki;
                sk_arr[static_cast<std::size_t>(i)] = ski;
                if (rki < rk_min) rk_min = rki;
                if (rki > rk_max) rk_max = rki;
            }
        }

        const int nbuckets = (n >= 8192 && rk_max > rk_min) ? nthreads : 1;
        std::vector<std::vector<PairKey>> buckets(static_cast<std::size_t>(nbuckets));
        const double rk_span = static_cast<double>(std::max<std::int64_t>(1, rk_max - rk_min + 1));

        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t rki = rk_arr[static_cast<std::size_t>(i)];
            int b = 0;
            if (nbuckets > 1) {
                b = static_cast<int>((static_cast<double>(rki - rk_min) / rk_span) * static_cast<double>(nbuckets));
                if (b < 0) b = 0;
                if (b >= nbuckets) b = nbuckets - 1;
            }
            buckets[static_cast<std::size_t>(b)].push_back(PairKey{rki, sk_arr[static_cast<std::size_t>(i)], i});
        }

        std::vector<std::vector<double>> b_r(static_cast<std::size_t>(nbuckets));
        std::vector<std::vector<double>> b_rk(static_cast<std::size_t>(nbuckets));
        std::vector<std::vector<double>> b_sig(static_cast<std::size_t>(nbuckets));
        std::vector<std::vector<double>> b_cut(static_cast<std::size_t>(nbuckets));
        std::vector<std::vector<double>> b_amp(static_cast<std::size_t>(nbuckets));
        std::vector<double> b_max_cut(static_cast<std::size_t>(nbuckets), 0.0);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nbuckets) schedule(dynamic, 1)
#endif
        for (int b = 0; b < nbuckets; ++b) {
            auto& bk = buckets[static_cast<std::size_t>(b)];
            if (bk.empty()) continue;
            std::sort(bk.begin(), bk.end(), [](const PairKey& a, const PairKey& c) {
                if (a.rk != c.rk) return a.rk < c.rk;
                if (a.sk != c.sk) return a.sk < c.sk;
                return a.idx < c.idx;
            });

            std::size_t pos = 0;
            const std::size_t m = bk.size();
            double local_max_cut = 0.0;
            while (pos < m) {
                const std::int64_t rk0 = bk[pos].rk;
                const std::int64_t sk0 = bk[pos].sk;
                const std::int64_t idx0 = bk[pos].idx;
                double w_sum = wp[idx0];
                std::size_t end = pos + 1;
                while (end < m && bk[end].rk == rk0 && bk[end].sk == sk0) {
                    w_sum += wp[bk[end].idx];
                    ++end;
                }
                const double sig0 = sp[idx0];
                const double cut0 = sig0 * cut_factor;
                if (cut0 > local_max_cut) local_max_cut = cut0;
                const double amp0 = (w_sum / denom_bb) / (kSqrt2Pi * sig0);

                b_r[static_cast<std::size_t>(b)].push_back(rp[idx0]);
                b_rk[static_cast<std::size_t>(b)].push_back(static_cast<double>(rk0) * 1e-6);
                b_sig[static_cast<std::size_t>(b)].push_back(sig0);
                b_cut[static_cast<std::size_t>(b)].push_back(cut0);
                b_amp[static_cast<std::size_t>(b)].push_back(amp0);
                pos = end;
            }
            b_max_cut[static_cast<std::size_t>(b)] = local_max_cut;
        }

        std::size_t tot_sh = 0;
        for (int b = 0; b < nbuckets; ++b) {
            tot_sh += b_r[static_cast<std::size_t>(b)].size();
            if (b_max_cut[static_cast<std::size_t>(b)] > max_shell_cut) {
                max_shell_cut = b_max_cut[static_cast<std::size_t>(b)];
            }
        }
        sh_r.reserve(tot_sh);
        sh_rk.reserve(tot_sh);
        sh_sig.reserve(tot_sh);
        sh_cut.reserve(tot_sh);
        sh_amp.reserve(tot_sh);
        for (int b = 0; b < nbuckets; ++b) {
            sh_r.insert(sh_r.end(), b_r[static_cast<std::size_t>(b)].begin(), b_r[static_cast<std::size_t>(b)].end());
            sh_rk.insert(sh_rk.end(), b_rk[static_cast<std::size_t>(b)].begin(), b_rk[static_cast<std::size_t>(b)].end());
            sh_sig.insert(sh_sig.end(), b_sig[static_cast<std::size_t>(b)].begin(), b_sig[static_cast<std::size_t>(b)].end());
            sh_cut.insert(sh_cut.end(), b_cut[static_cast<std::size_t>(b)].begin(), b_cut[static_cast<std::size_t>(b)].end());
            sh_amp.insert(sh_amp.end(), b_amp[static_cast<std::size_t>(b)].begin(), b_amp[static_cast<std::size_t>(b)].end());
        }
    }

    return nb::make_tuple(
        vec_to_numpy_1d(std::move(sh_r)),
        vec_to_numpy_1d(std::move(sh_rk)),
        vec_to_numpy_1d(std::move(sh_sig)),
        vec_to_numpy_1d(std::move(sh_cut)),
        vec_to_numpy_1d(std::move(sh_amp)),
        max_shell_cut
    );
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> eval_pdf_peaks_exact_native(
    const NbArray1DConst<double>& r_sorted,
    const NbArray1DConst<double>& shell_rk,
    const NbArray1DConst<double>& shell_r,
    const NbArray1DConst<double>& shell_sig,
    const NbArray1DConst<double>& shell_cut,
    const NbArray1DConst<double>& shell_amp,
    double max_cut
) {
    check_ptr_1d(r_sorted, "r_sorted");
    check_ptr_1d(shell_rk, "shell_rk");
    check_ptr_1d(shell_r, "shell_r");
    check_ptr_1d(shell_sig, "shell_sig");
    check_ptr_1d(shell_cut, "shell_cut");
    check_ptr_1d(shell_amp, "shell_amp");

    const std::int64_t n_pts = static_cast<std::int64_t>(r_sorted.shape(0));
    const std::int64_t n_sh = static_cast<std::int64_t>(shell_r.shape(0));
    if (static_cast<std::int64_t>(shell_rk.shape(0)) != n_sh ||
        static_cast<std::int64_t>(shell_sig.shape(0)) != n_sh ||
        static_cast<std::int64_t>(shell_cut.shape(0)) != n_sh ||
        static_cast<std::int64_t>(shell_amp.shape(0)) != n_sh) {
        throw std::invalid_argument("eval_pdf_peaks_exact_native shape mismatch");
    }

    auto out_acc = make_numpy_1d<double>(static_cast<std::size_t>(n_pts));
    if (n_pts == 0 || n_sh == 0) {
        return out_acc;
    }

    {
        nb::gil_scoped_release release;
        const double* r_pts = r_sorted.data();
        const double* rk = shell_rk.data();
        const double* sr = shell_r.data();
        const double* ss = shell_sig.data();
        const double* sc = shell_cut.data();
        const double* sa = shell_amp.data();
        double* dst = out_acc.data();

        const int nthreads = (n_pts >= 64) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 32)
#endif
        for (std::int64_t k = 0; k < n_pts; ++k) {
            const double rv = r_pts[k];
            const double lo_key = rv - max_cut - 1e-4;
            const double hi_key = rv + max_cut + 1e-4;
            const std::int64_t l0 = std::lower_bound(rk, rk + n_sh, lo_key) - rk;
            const std::int64_t l1 = std::upper_bound(rk + l0, rk + n_sh, hi_key) - rk;
            double tot = 0.0;
            for (std::int64_t s = l0; s < l1; ++s) {
                const double dr = rv - sr[s];
                if (std::abs(dr) <= sc[s]) {
                    const double u = dr / ss[s];
                    tot += sa[s] * std::exp(-0.5 * u * u);
                }
            }
            dst[k] = tot;
        }
    }

    return out_acc;
}

// ===========================================================================
// 3. GRS/MD Kernels
// ===========================================================================

std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>, int, int>
ewald_coulomb_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<double>& b_mat,
    const NbArray1DConst<double>& qa,
    const NbArray1DConst<double>& qb,
    const NbArray1DConst<std::uint8_t>& in_a,
    const NbArray1DConst<std::uint8_t>& in_b,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n_groups,
    int n1_lim, int n2_lim, int n3_lim,
    int m1_lim, int m2_lim, int m3_lim,
    double vol, double eta_eff, double r_cut, double k_cut, double dedup_tol,
    bool no_self_interaction, bool need_forces
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_2d(b_mat, "b_mat");
    check_ptr_1d(qa, "qa");
    check_ptr_1d(qb, "qb");
    check_ptr_1d(in_a, "in_a");
    check_ptr_1d(in_b, "in_b");
    check_ptr_1d(group_ids, "group_ids");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 || b_mat.shape(0) != 3 || b_mat.shape(1) != 3 ||
        static_cast<std::int64_t>(qa.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(qb.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(in_a.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(in_b.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(group_ids.shape(0)) != n_atoms) {
        throw std::invalid_argument("ewald_coulomb_native shape mismatch");
    }

    auto forces = make_numpy_2d<double>(static_cast<std::size_t>(n_atoms), 3);
    if (n_atoms == 0) {
        return std::make_tuple(0.0, forces, -1, -1);
    }

    double total_energy = 0.0;
    int err_i = -1;
    int err_j = -1;

    {
        nb::gil_scoped_release release;
        const double* fp = fracs.data();
        const double* cp = carts.data();
        const double* lm = l_mat.data();
        const double* bm = b_mat.data();
        const double* qap = qa.data();
        const double* qbp = qb.data();
        const std::uint8_t* iap = in_a.data();
        const std::uint8_t* ibp = in_b.data();
        const std::int32_t* gids = group_ids.data();

        // Build shift_carts in C++
        struct ShiftEntry {
            int ix, iy, iz;
            double sx, sy, sz;
        };
        const std::size_t n_sx = static_cast<std::size_t>(2 * n1_lim + 1);
        const std::size_t n_sy = static_cast<std::size_t>(2 * n2_lim + 1);
        const std::size_t n_sz = static_cast<std::size_t>(2 * n3_lim + 1);
        std::vector<ShiftEntry> shifts;
        shifts.reserve(n_sx * n_sy * n_sz);
        for (int ix = -n1_lim; ix <= n1_lim; ++ix) {
            for (int iy = -n2_lim; iy <= n2_lim; ++iy) {
                for (int iz = -n3_lim; iz <= n3_lim; ++iz) {
                    const double fx = static_cast<double>(ix);
                    const double fy = static_cast<double>(iy);
                    const double fz = static_cast<double>(iz);
                    shifts.push_back(ShiftEntry{
                        ix, iy, iz,
                        lm[0] * fx + lm[1] * fy + lm[2] * fz,
                        lm[3] * fx + lm[4] * fy + lm[5] * fz,
                        lm[6] * fx + lm[7] * fy + lm[8] * fz
                    });
                }
            }
        }
        const std::int64_t n_shifts = static_cast<std::int64_t>(shifts.size());

        std::vector<std::int64_t> active_i;
        active_i.reserve(static_cast<std::size_t>(n_atoms));
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            if (iap[i] != 0 || ibp[i] != 0) {
                active_i.push_back(i);
            }
        }
        const std::int64_t n_act_i = static_cast<std::int64_t>(active_i.size());
        double e_real = 0.0;
        if (n_act_i > 0) {
        const int nthreads_r = (n_act_i > 1 && n_act_i * n_shifts >= 1024)
            ? std::min<int>(clamp_threads(), static_cast<int>(n_act_i))
            : 1;
        std::vector<std::vector<double>> f_tls(
            static_cast<std::size_t>(nthreads_r),
            std::vector<double>(static_cast<std::size_t>(need_forces ? (n_atoms * 3) : 0), 0.0)
        );
        std::vector<double> e_real_per_atom(static_cast<std::size_t>(n_atoms), 0.0);
        std::vector<int> err_i_tl(static_cast<std::size_t>(nthreads_r), -1);
        std::vector<int> err_j_tl(static_cast<std::size_t>(nthreads_r), -1);

        const double r_cut2 = r_cut * r_cut;
        const double dedup2 = dedup_tol * dedup_tol;
        const double two_eta_over_sqrt_pi = 2.0 * eta_eff / kSqrtPi;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads_r)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double* floc = need_forces ? f_tls[static_cast<std::size_t>(tid)].data() : nullptr;
            int loc_ei = -1;
            int loc_ej = -1;

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t ai = 0; ai < n_act_i; ++ai) {
                if (loc_ei >= 0) continue;
                const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                const bool a_i = iap[i] != 0;
                const bool b_i = ibp[i] != 0;
                const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                const std::int32_t gi = gids[i];
                double e_i = 0.0;

                for (std::int64_t j = 0; j < n_atoms; ++j) {
                    if (no_self_interaction && gi == gids[j]) continue;
                    double q_prod = 0.0;
                    if (a_i && (ibp[j] != 0)) {
                        q_prod = qap[i] * qbp[j];
                    } else if (b_i && (iap[j] != 0)) {
                        q_prod = qbp[i] * qap[j];
                    } else {
                        continue;
                    }
                    if (std::abs(q_prod) < 1e-30) continue;

                    const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                    const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                    const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                    const double dx_b = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                    const double dy_b = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                    const double dz_b = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;

                    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
                    for (std::int64_t s = 0; s < n_shifts; ++s) {
                        const ShiftEntry& sh = shifts[static_cast<std::size_t>(s)];
                        if (i == j &&
                            std::abs(static_cast<double>(sh.ix) + bs0) < 0.5 &&
                            std::abs(static_cast<double>(sh.iy) + bs1) < 0.5 &&
                            std::abs(static_cast<double>(sh.iz) + bs2) < 0.5) {
                            continue;
                        }
                        const double dx = dx_b + sh.sx;
                        const double dy = dy_b + sh.sy;
                        const double dz = dz_b + sh.sz;
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 <= dedup2) {
                            loc_ei = static_cast<int>(i);
                            loc_ej = static_cast<int>(j);
                            break;
                        }
                        if (r2 <= r_cut2) {
                            const double r = std::sqrt(r2);
                            const double er = eta_eff * r;
                            const double erfc_v = std::erfc(er);
                            e_i += 0.5 * q_prod * (erfc_v / r);
                            if (need_forces) {
                                const double exp_v = std::exp(-(er * er));
                                const double dphi_dr = -(erfc_v / r2 + two_eta_over_sqrt_pi * exp_v / r);
                                const double cf = (0.5 * q_prod * dphi_dr / r);
                                fx_acc += cf * dx;
                                fy_acc += cf * dy;
                                fz_acc += cf * dz;
                            }
                        }
                    }
                    if (loc_ei >= 0) break;
                    if (need_forces) {
                        floc[i * 3 + 0] += fx_acc;
                        floc[i * 3 + 1] += fy_acc;
                        floc[i * 3 + 2] += fz_acc;
                        floc[j * 3 + 0] -= fx_acc;
                        floc[j * 3 + 1] -= fy_acc;
                        floc[j * 3 + 2] -= fz_acc;
                    }
                }
                if (loc_ei < 0) {
                    e_real_per_atom[static_cast<std::size_t>(i)] = e_i;
                }
            }
            err_i_tl[static_cast<std::size_t>(tid)] = loc_ei;
            err_j_tl[static_cast<std::size_t>(tid)] = loc_ej;
        }

        for (int t = 0; t < nthreads_r; ++t) {
            if (err_i_tl[static_cast<std::size_t>(t)] >= 0) {
                if (err_i < 0 || err_i_tl[static_cast<std::size_t>(t)] < err_i ||
                    (err_i_tl[static_cast<std::size_t>(t)] == err_i && err_j_tl[static_cast<std::size_t>(t)] < err_j)) {
                    err_i = err_i_tl[static_cast<std::size_t>(t)];
                    err_j = err_j_tl[static_cast<std::size_t>(t)];
                }
            }
        }
        if (err_i < 0) {
            for (std::int64_t i = 0; i < n_atoms; ++i) {
                e_real += e_real_per_atom[static_cast<std::size_t>(i)];
            }
            if (need_forces) {
                double* fdst = forces.data();
                for (int t = 0; t < nthreads_r; ++t) {
                    const double* fl = f_tls[static_cast<std::size_t>(t)].data();
                    for (std::int64_t idx = 0; idx < n_atoms * 3; ++idx) {
                        fdst[idx] += fl[idx];
                    }
                }
            }
        }
        }
        if (err_i < 0) {

        // k=0 and self terms
        std::vector<double> q_a_vec(static_cast<std::size_t>(n_atoms), 0.0);
        std::vector<double> q_b_vec(static_cast<std::size_t>(n_atoms), 0.0);
        std::vector<double> q_ca_vec(static_cast<std::size_t>(n_atoms), 0.0);
        std::vector<double> q_cb_vec(static_cast<std::size_t>(n_atoms), 0.0);
        double q_a_sum = 0.0, q_b_sum = 0.0, q_ca_sum = 0.0, q_cb_sum = 0.0;
        double self_dot = 0.0;
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            const bool a_i = iap[i] != 0;
            const bool b_i = ibp[i] != 0;
            if (a_i) {
                q_a_vec[static_cast<std::size_t>(i)] = qap[i];
                q_a_sum += qap[i];
            }
            if (b_i) {
                q_b_vec[static_cast<std::size_t>(i)] = qbp[i];
                q_b_sum += qbp[i];
            }
            if (a_i && b_i) {
                q_ca_vec[static_cast<std::size_t>(i)] = qap[i];
                q_cb_vec[static_cast<std::size_t>(i)] = qbp[i];
                q_ca_sum += qap[i];
                q_cb_sum += qbp[i];
                self_dot += qap[i] * qbp[i];
            }
        }

        const double k0_pref = kPi / (vol * eta_eff * eta_eff);
        double e_k0 = -k0_pref * (q_a_sum * q_b_sum - 0.5 * q_ca_sum * q_cb_sum);
        double e_self = 0.0;
        std::vector<bool> group_active(static_cast<std::size_t>(std::max(1, n_groups)), false);
        if (no_self_interaction && n_groups > 0) {
            std::vector<double> g_qa(static_cast<std::size_t>(n_groups), 0.0);
            std::vector<double> g_qb(static_cast<std::size_t>(n_groups), 0.0);
            std::vector<double> g_qca(static_cast<std::size_t>(n_groups), 0.0);
            std::vector<double> g_qcb(static_cast<std::size_t>(n_groups), 0.0);
            for (std::int64_t i = 0; i < n_atoms; ++i) {
                const int g = gids[i];
                if (g < 0 || g >= n_groups) continue;
                const double av = q_a_vec[static_cast<std::size_t>(i)];
                const double bv = q_b_vec[static_cast<std::size_t>(i)];
                if (av != 0.0 || bv != 0.0) {
                    group_active[static_cast<std::size_t>(g)] = true;
                }
                g_qa[static_cast<std::size_t>(g)] += av;
                g_qb[static_cast<std::size_t>(g)] += bv;
                g_qca[static_cast<std::size_t>(g)] += q_ca_vec[static_cast<std::size_t>(i)];
                g_qcb[static_cast<std::size_t>(g)] += q_cb_vec[static_cast<std::size_t>(i)];
            }
            for (int g = 0; g < n_groups; ++g) {
                if (!group_active[static_cast<std::size_t>(g)]) continue;
                e_k0 += k0_pref * (
                    g_qa[static_cast<std::size_t>(g)] * g_qb[static_cast<std::size_t>(g)]
                    - 0.5 * g_qca[static_cast<std::size_t>(g)] * g_qcb[static_cast<std::size_t>(g)]
                );
            }
        } else {
            e_self = -(eta_eff / kSqrtPi) * self_dot;
        }

        // Reciprocal space (positive half-space symmetry: +k and -k give identical E and F)
        struct KVec {
            double kx, ky, kz, gk_half;
        };
        const double k_cut2 = k_cut * k_cut;
        const double inv_4eta2 = 1.0 / (4.0 * eta_eff * eta_eff);
        const double rec_pref = 4.0 * kPi / vol;
        std::vector<KVec> kvecs;
        for (int mx = 0; mx <= m1_lim; ++mx) {
            const int my_lo = (mx == 0) ? 0 : -m2_lim;
            for (int my = my_lo; my <= m2_lim; ++my) {
                const int mz_lo = (mx == 0 && my == 0) ? 1 : -m3_lim;
                for (int mz = mz_lo; mz <= m3_lim; ++mz) {
                    const double fmx = static_cast<double>(mx);
                    const double fmy = static_cast<double>(my);
                    const double fmz = static_cast<double>(mz);
                    const double kx = bm[0] * fmx + bm[1] * fmy + bm[2] * fmz;
                    const double ky = bm[3] * fmx + bm[4] * fmy + bm[5] * fmz;
                    const double kz = bm[6] * fmx + bm[7] * fmy + bm[8] * fmz;
                    const double k2 = kx * kx + ky * ky + kz * kz;
                    if (k2 <= k_cut2 && k2 > 0.0) {
                        const double gk = rec_pref * std::exp(-k2 * inv_4eta2) / k2;
                        kvecs.push_back(KVec{kx, ky, kz, gk});
                    }
                }
            }
        }

        double e_rec = 0.0;
        const std::int64_t n_k = static_cast<std::int64_t>(kvecs.size());
        if (n_k > 0) {
            const int nthreads_k = (n_k >= 64) ? clamp_threads() : 1;
            std::vector<double> e_rec_per_k(static_cast<std::size_t>(n_k), 0.0);
            std::vector<std::vector<double>> f_k_tls(
                static_cast<std::size_t>(nthreads_k),
                std::vector<double>(static_cast<std::size_t>(need_forces ? (n_atoms * 3) : 0), 0.0)
            );

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads_k)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double* floc = need_forces ? f_k_tls[static_cast<std::size_t>(tid)].data() : nullptr;
                std::vector<double> cos_p(static_cast<std::size_t>(n_atoms));
                std::vector<double> sin_p(static_cast<std::size_t>(n_atoms));
                const std::size_t g_sz = static_cast<std::size_t>(std::max(1, n_groups));
                std::vector<double> ssa_r, ssa_i, ssb_r, ssb_i, ssca_r, ssca_i, sscb_r, sscb_i;
                if (no_self_interaction && n_groups > 0) {
                    ssa_r.resize(g_sz); ssa_i.resize(g_sz);
                    ssb_r.resize(g_sz); ssb_i.resize(g_sz);
                    ssca_r.resize(g_sz); ssca_i.resize(g_sz);
                    sscb_r.resize(g_sz); sscb_i.resize(g_sz);
                }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t ki = 0; ki < n_k; ++ki) {
                    const KVec& kv = kvecs[static_cast<std::size_t>(ki)];
                    double sa_r = 0.0, sa_i = 0.0, sb_r = 0.0, sb_i = 0.0;
                    double sca_r = 0.0, sca_i = 0.0, scb_r = 0.0, scb_i = 0.0;
                    if (no_self_interaction && n_groups > 0) {
                        std::fill(ssa_r.begin(), ssa_r.end(), 0.0);
                        std::fill(ssa_i.begin(), ssa_i.end(), 0.0);
                        std::fill(ssb_r.begin(), ssb_r.end(), 0.0);
                        std::fill(ssb_i.begin(), ssb_i.end(), 0.0);
                        std::fill(ssca_r.begin(), ssca_r.end(), 0.0);
                        std::fill(ssca_i.begin(), ssca_i.end(), 0.0);
                        std::fill(sscb_r.begin(), sscb_r.end(), 0.0);
                        std::fill(sscb_i.begin(), sscb_i.end(), 0.0);
                    }
                    for (std::int64_t i = 0; i < n_atoms; ++i) {
                        const double ph = kv.kx * cp[i * 3 + 0] + kv.ky * cp[i * 3 + 1] + kv.kz * cp[i * 3 + 2];
                        const double c = std::cos(ph);
                        const double s = std::sin(ph);
                        cos_p[static_cast<std::size_t>(i)] = c;
                        sin_p[static_cast<std::size_t>(i)] = s;
                        const double av = q_a_vec[static_cast<std::size_t>(i)];
                        const double bv = q_b_vec[static_cast<std::size_t>(i)];
                        const double cav = q_ca_vec[static_cast<std::size_t>(i)];
                        const double cbv = q_cb_vec[static_cast<std::size_t>(i)];
                        sa_r += c * av; sa_i += s * av;
                        sb_r += c * bv; sb_i += s * bv;
                        sca_r += c * cav; sca_i += s * cav;
                        scb_r += c * cbv; scb_i += s * cbv;
                        if (no_self_interaction && n_groups > 0) {
                            const int g = gids[i];
                            if (g >= 0 && g < n_groups) {
                                ssa_r[static_cast<std::size_t>(g)] += c * av;
                                ssa_i[static_cast<std::size_t>(g)] += s * av;
                                ssb_r[static_cast<std::size_t>(g)] += c * bv;
                                ssb_i[static_cast<std::size_t>(g)] += s * bv;
                                ssca_r[static_cast<std::size_t>(g)] += c * cav;
                                ssca_i[static_cast<std::size_t>(g)] += s * cav;
                                sscb_r[static_cast<std::size_t>(g)] += c * cbv;
                                sscb_i[static_cast<std::size_t>(g)] += s * cbv;
                            }
                        }
                    }

                    double spec = 2.0 * (sa_r * sb_r + sa_i * sb_i) - (sca_r * scb_r + sca_i * scb_i);
                    if (no_self_interaction && n_groups > 0) {
                        for (int g = 0; g < n_groups; ++g) {
                            if (!group_active[static_cast<std::size_t>(g)]) continue;
                            const std::size_t gs = static_cast<std::size_t>(g);
                            spec -= 2.0 * (ssa_r[gs] * ssb_r[gs] + ssa_i[gs] * ssb_i[gs])
                                    - (ssca_r[gs] * sscb_r[gs] + ssca_i[gs] * sscb_i[gs]);
                        }
                    }
                    e_rec_per_k[static_cast<std::size_t>(ki)] = kv.gk_half * spec;

                    if (need_forces) {
                        for (std::int64_t i = 0; i < n_atoms; ++i) {
                            const double c = cos_p[static_cast<std::size_t>(i)];
                            const double s = sin_p[static_cast<std::size_t>(i)];
                            const double av = q_a_vec[static_cast<std::size_t>(i)];
                            const double bv = q_b_vec[static_cast<std::size_t>(i)];
                            const double cav = q_ca_vec[static_cast<std::size_t>(i)];
                            const double cbv = q_cb_vec[static_cast<std::size_t>(i)];
                            double coeff_i = 2.0 * av * (c * sb_i - s * sb_r)
                                             + 2.0 * bv * (c * sa_i - s * sa_r)
                                             - (cav * (c * scb_i - s * scb_r) + cbv * (c * sca_i - s * sca_r));
                            if (no_self_interaction && n_groups > 0) {
                                const int g = gids[i];
                                if (g >= 0 && g < n_groups && group_active[static_cast<std::size_t>(g)]) {
                                    const std::size_t gs = static_cast<std::size_t>(g);
                                    coeff_i -= (
                                        2.0 * av * (c * ssb_i[gs] - s * ssb_r[gs])
                                        + 2.0 * bv * (c * ssa_i[gs] - s * ssa_r[gs])
                                        - cav * (c * sscb_i[gs] - s * sscb_r[gs])
                                        - cbv * (c * ssca_i[gs] - s * ssca_r[gs])
                                    );
                                }
                            }
                            const double g_c = kv.gk_half * coeff_i;
                            floc[i * 3 + 0] -= g_c * kv.kx;
                            floc[i * 3 + 1] -= g_c * kv.ky;
                            floc[i * 3 + 2] -= g_c * kv.kz;
                        }
                    }
                }
            }

            for (std::int64_t ki = 0; ki < n_k; ++ki) {
                e_rec += e_rec_per_k[static_cast<std::size_t>(ki)];
            }
            if (need_forces) {
                double* fdst = forces.data();
                for (int t = 0; t < nthreads_k; ++t) {
                    const double* fl = f_k_tls[static_cast<std::size_t>(t)].data();
                    for (std::int64_t idx = 0; idx < n_atoms * 3; ++idx) {
                        fdst[idx] += fl[idx];
                    }
                }
            }
        }

        total_energy = e_real + e_rec + e_self + e_k0;
        }
    }

    return std::make_tuple(total_energy, forces, err_i, err_j);
}

std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>, int>
siv_coulomb_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<double>& qa,
    const NbArray1DConst<double>& qb,
    const NbArray1DConst<std::uint8_t>& in_a,
    const NbArray1DConst<std::uint8_t>& in_b,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n1_lim, int n2_lim, int n3_lim,
    double l_max, double s1, double s2, double r_cut,
    double dedup_tol, double r0_smooth,
    bool no_self_interaction, bool need_forces
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_1d(qa, "qa");
    check_ptr_1d(qb, "qb");
    check_ptr_1d(in_a, "in_a");
    check_ptr_1d(in_b, "in_b");
    check_ptr_1d(group_ids, "group_ids");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        static_cast<std::int64_t>(qa.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(qb.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(in_a.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(in_b.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(group_ids.shape(0)) != n_atoms) {
        throw std::invalid_argument("siv_coulomb_native shape mismatch");
    }

    auto forces = make_numpy_2d<double>(static_cast<std::size_t>(n_atoms), 3);
    if (n_atoms == 0 || l_max <= 0.0 || s2 <= s1 || r_cut <= 0.0) {
        return std::make_tuple(0.0, forces, 0);
    }

    double energy = 0.0;
    int err_code = 0;

    {
        nb::gil_scoped_release release;
        const double* fp = fracs.data();
        const double* cp = carts.data();
        const double* lm = l_mat.data();
        const double* qap = qa.data();
        const double* qbp = qb.data();
        const std::uint8_t* iap = in_a.data();
        const std::uint8_t* ibp = in_b.data();
        const std::int32_t* gids = group_ids.data();

        struct SivShift { double x, y, z, sn2; };
        const double a_norm = std::sqrt(lm[0]*lm[0] + lm[3]*lm[3] + lm[6]*lm[6]);
        const double b_norm_l = std::sqrt(lm[1]*lm[1] + lm[4]*lm[4] + lm[7]*lm[7]);
        const double c_norm = std::sqrt(lm[2]*lm[2] + lm[5]*lm[5] + lm[8]*lm[8]);
        const double half_cell_sum = 0.5 * (a_norm + b_norm_l + c_norm) + 1e-6;
        const double r_eff_cut = std::min(r_cut, 2.0 * l_max * s2);
        const double r_eff_cut2 = r_eff_cut * r_eff_cut;
        const double sh_max_cut = r_eff_cut + half_cell_sum;
        const double sh_max_cut2 = sh_max_cut * sh_max_cut;

        struct SivShiftCache {
            std::array<double, 9> lm{};
            int n1 = 0, n2 = 0, n3 = 0;
            double cut2 = -1.0;
            std::vector<SivShift> shifts;
        };
        static thread_local std::array<SivShiftCache, 4> siv_sh_ring;
        static thread_local std::size_t siv_sh_pos = 0;
        const std::vector<SivShift>* siv_shifts_ptr = nullptr;
        for (const auto& ce : siv_sh_ring) {
            if (ce.cut2 == sh_max_cut2 && ce.n1 == n1_lim && ce.n2 == n2_lim && ce.n3 == n3_lim
                && std::equal(lm, lm + 9, ce.lm.begin())) {
                siv_shifts_ptr = &ce.shifts;
                break;
            }
        }
        if (siv_shifts_ptr == nullptr) {
            SivShiftCache& dst = siv_sh_ring[siv_sh_pos & 3];
            siv_sh_pos = (siv_sh_pos + 1) & 3;
            std::copy(lm, lm + 9, dst.lm.begin());
            dst.n1 = n1_lim; dst.n2 = n2_lim; dst.n3 = n3_lim; dst.cut2 = sh_max_cut2;
            dst.shifts.clear();
            const std::size_t n_sx = static_cast<std::size_t>(2 * n1_lim + 1);
            const std::size_t n_sy = static_cast<std::size_t>(2 * n2_lim + 1);
            const std::size_t n_sz = static_cast<std::size_t>(2 * n3_lim + 1);
            dst.shifts.reserve(n_sx * n_sy * n_sz);
            for (int ix = -n1_lim; ix <= n1_lim; ++ix) {
                for (int iy = -n2_lim; iy <= n2_lim; ++iy) {
                    for (int iz = -n3_lim; iz <= n3_lim; ++iz) {
                        const double fx = static_cast<double>(ix);
                        const double fy = static_cast<double>(iy);
                        const double fz = static_cast<double>(iz);
                        const double sx = lm[0] * fx + lm[1] * fy + lm[2] * fz;
                        const double sy = lm[3] * fx + lm[4] * fy + lm[5] * fz;
                        const double sz = lm[6] * fx + lm[7] * fy + lm[8] * fz;
                        const double sn2 = sx * sx + sy * sy + sz * sz;
                        if (sn2 <= sh_max_cut2) {
                            dst.shifts.push_back(SivShift{sx, sy, sz, sn2});
                        }
                    }
                }
            }
            std::sort(dst.shifts.begin(), dst.shifts.end(), [](const SivShift& u, const SivShift& v) {
                return u.sn2 < v.sn2;
            });
            siv_shifts_ptr = &dst.shifts;
        }
        const std::vector<SivShift>& siv_shifts = *siv_shifts_ptr;
        const std::int64_t n_shifts = static_cast<std::int64_t>(siv_shifts.size());
        (void)n_shifts;

        const double inv_span = 1.0 / (s2 - s1);
        const double inv_l = 1.0 / l_max;
        const double inv_l3 = inv_l * inv_l * inv_l;
        const double inv_l4 = inv_l3 * inv_l;
        const double inv_s2_v = 1.0 / (s2 * s2);
        const double inv_s2_3 = inv_s2_v / s2;
        const double log_s2 = std::log(s2);
        const double inv_r0 = 1.0 / r0_smooth;
        const double inv_r0_2 = inv_r0 * inv_r0;
        const double r_s1_cut = (s1 > 0.0) ? (2.0 * l_max * s1) : 0.0;
        const double r_s1_cut2 = r_s1_cut * r_s1_cut;
        const double inv_s1_2 = (s1 > 0.0) ? (1.0 / (s1 * s1)) : 0.0;
        const double inv_s1_3 = (s1 > 0.0) ? (inv_s1_2 / s1) : 0.0;
        const double log_s1 = (s1 > 0.0) ? std::log(s1) : 0.0;
        const double c_const_s1 = (s1 > 0.0) ? (-inv_l * (log_s2 - log_s1) * inv_span) : 0.0;
        const double c_r2_s1 = (s1 > 0.0) ? (-(0.125 * inv_l3) * (inv_s2_v - inv_s1_2) * inv_span) : 0.0;
        const double c_r3_s1 = (s1 > 0.0) ? ((inv_l4 / 48.0) * (inv_s2_3 - inv_s1_3) * inv_span) : 0.0;
        const double fc_r_s1 = (s1 > 0.0) ? (-(0.25 * inv_l3) * (inv_s2_v - inv_s1_2) * inv_span) : 0.0;
        const double fc_r2_s1 = (s1 > 0.0) ? ((inv_l4 / 16.0) * (inv_s2_3 - inv_s1_3) * inv_span) : 0.0;

        std::vector<std::int64_t> active_i;
        active_i.reserve(static_cast<std::size_t>(n_atoms));
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            if (iap[i] != 0 || ibp[i] != 0) {
                active_i.push_back(i);
            }
        }
        const std::int64_t n_act_i = static_cast<std::int64_t>(active_i.size());
        if (n_act_i > 0) {
        const int nthreads = (n_act_i > 1 && n_act_i * n_shifts >= 1024)
            ? std::min<int>(clamp_threads(), static_cast<int>(n_act_i))
            : 1;
        std::vector<double> e_per_pair_base(static_cast<std::size_t>(n_act_i), 0.0);
        std::vector<int> err_tl(static_cast<std::size_t>(nthreads), 0);
        std::vector<std::vector<double>> f_tls(
            static_cast<std::size_t>(nthreads),
            std::vector<double>(static_cast<std::size_t>(need_forces ? (n_atoms * 3) : 0), 0.0)
        );

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            int loc_err = 0;
            double* floc = need_forces ? f_tls[static_cast<std::size_t>(tid)].data() : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t ai = 0; ai < n_act_i; ++ai) {
                if (loc_err != 0) continue;
                const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                const bool a_i = iap[i] != 0;
                const bool b_i = ibp[i] != 0;
                const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                const std::int32_t gi = gids[i];
                double e_i = 0.0;

                for (std::int64_t aj = ai + 1; aj < n_act_i; ++aj) {
                    const std::int64_t j = active_i[static_cast<std::size_t>(aj)];
                    if (no_self_interaction && gi == gids[j]) continue;
                    double qp = 0.0;
                    if (a_i && (ibp[j] != 0)) qp += qap[i] * qbp[j];
                    else if (b_i && (iap[j] != 0)) qp += qbp[i] * qap[j];
                    if ((iap[j] != 0) && b_i) qp += qap[j] * qbp[i];
                    else if ((ibp[j] != 0) && a_i) qp += qbp[j] * qap[i];
                    if (std::abs(qp) < 1e-30) continue;

                    const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                    const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                    const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                    const double dx_base = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                    const double dy_base = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                    const double dz_base = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;

                    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
                    const double bn = std::sqrt(dx_base * dx_base + dy_base * dy_base + dz_base * dz_base);
                    const double s_lo = (bn > r_eff_cut) ? (bn - r_eff_cut) : 0.0;
                    const double s_hi = r_eff_cut + bn;
                    const double s_lo2 = s_lo * s_lo;
                    const double s_hi2 = s_hi * s_hi;
                    auto it_beg = (s_lo2 > 0.0)
                        ? std::lower_bound(siv_shifts.begin(), siv_shifts.end(), s_lo2,
                            [](const SivShift& s, double v) { return s.sn2 < v; })
                        : siv_shifts.begin();
                    for (auto it = it_beg; it != siv_shifts.end(); ++it) {
                        if (it->sn2 > s_hi2) break;
                        const double dx = dx_base + it->x;
                        const double dy = dy_base + it->y;
                        const double dz = dz_base + it->z;
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 >= r_eff_cut2) continue;
                        const double r = std::sqrt(r2);
                        double de_unit = 0.0;
                        double dw_dr = 0.0;
                        const bool do_f = (need_forces && r > dedup_tol);
                        if (s1 > 0.0 && r2 <= r_s1_cut2) {
                            double f_inv_r, df_inv_r = 0.0;
                            if (r < r0_smooth) {
                                const double u = r * inv_r0;
                                f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                if (do_f) {
                                    df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                }
                            } else {
                                const double inv_r = 1.0 / r;
                                f_inv_r = inv_r;
                                if (do_f) {
                                    df_inv_r = -(inv_r * inv_r);
                                }
                            }
                            de_unit = f_inv_r + c_const_s1 + r2 * c_r2_s1 + (r2 * r) * c_r3_s1;
                            if (do_f) {
                                dw_dr = df_inv_r + r * fc_r_s1 + r2 * fc_r2_s1;
                            }
                        } else {
                            const double cr = r * (0.5 * inv_l);
                            const double a0 = (s1 >= cr) ? s1 : cr;
                            if (a0 >= s2) continue;
                            if (a0 <= 0.0) {
                                loc_err = 1;
                                break;
                            }
                            double f_inv_r, df_inv_r = 0.0;
                            if (r < r0_smooth) {
                                const double u = r * inv_r0;
                                f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                if (need_forces) {
                                    df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                }
                            } else {
                                const double inv_r = 1.0 / r;
                                f_inv_r = inv_r;
                                if (need_forces) {
                                    df_inv_r = -(inv_r * inv_r);
                                }
                            }

                            const double ra2 = r * r;
                            const double ra3 = ra2 * r;
                            const double v2 = (
                                s2 * f_inv_r
                                - inv_l * log_s2
                                - ra2 * (0.125 * inv_l3) * inv_s2_v
                                + ra3 * (inv_l4 / 48.0) * inv_s2_3
                            );
                            const double inv_a2 = 1.0 / (a0 * a0);
                            const double inv_a3 = inv_a2 / a0;
                            const double v0 = (
                                a0 * f_inv_r
                                - inv_l * std::log(a0)
                                - ra2 * (0.125 * inv_l3) * inv_a2
                                + ra3 * (inv_l4 / 48.0) * inv_a3
                            );
                            de_unit = (v2 - v0) * inv_span;

                            if (do_f) {
                                const double dv2 = (
                                    s2 * df_inv_r
                                    - r * (0.25 * inv_l3) * inv_s2_v
                                    + ra2 * (inv_l4 / 16.0) * inv_s2_3
                                );
                                double dv0 = (
                                    a0 * df_inv_r
                                    - r * (0.25 * inv_l3) * inv_a2
                                    + ra2 * (inv_l4 / 16.0) * inv_a3
                                );
                                if (cr > s1) {
                                    const double inv_a4 = inv_a3 / a0;
                                    const double phi_a0 = (
                                        f_inv_r
                                        - inv_l / a0
                                        + ra2 * (0.25 * inv_l3) * inv_a3
                                        - ra3 * (inv_l4 / 16.0) * inv_a4
                                    );
                                    dv0 += phi_a0 * (0.5 * inv_l);
                                }
                                dw_dr = (dv2 - dv0) * inv_span;
                            }
                        }
                        e_i += qp * de_unit;

                        if (do_f) {
                            const double cf = qp * dw_dr / r;
                            fx_acc += cf * dx;
                            fy_acc += cf * dy;
                            fz_acc += cf * dz;
                        }
                    }
                    if (loc_err != 0) break;
                    if (need_forces) {
                        floc[i * 3 + 0] += fx_acc;
                        floc[i * 3 + 1] += fy_acc;
                        floc[i * 3 + 2] += fz_acc;
                        floc[j * 3 + 0] -= fx_acc;
                        floc[j * 3 + 1] -= fy_acc;
                        floc[j * 3 + 2] -= fz_acc;
                    }
                }
                if (loc_err == 0) {
                    e_per_pair_base[static_cast<std::size_t>(ai)] = e_i;
                }
            }
            err_tl[static_cast<std::size_t>(tid)] = loc_err;
        }

        for (int t = 0; t < nthreads; ++t) {
            if (err_tl[static_cast<std::size_t>(t)] != 0) {
                err_code = err_tl[static_cast<std::size_t>(t)];
                break;
            }
        }
        if (err_code == 0) {
            for (std::int64_t ai = 0; ai < n_act_i; ++ai) {
                energy += e_per_pair_base[static_cast<std::size_t>(ai)];
            }
            if (need_forces) {
                double* fdst = forces.data();
                for (int t = 0; t < nthreads; ++t) {
                    const double* fl = f_tls[static_cast<std::size_t>(t)].data();
                    for (std::int64_t idx = 0; idx < n_atoms * 3; ++idx) {
                        fdst[idx] += fl[idx];
                    }
                }
            }
        }
        }
    }

    return std::make_tuple(energy, forces, err_code);
}

template <bool PerTermForces>
static int siv_coulomb_batch_impl(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<double>& qa_terms,
    const NbArray2DConst<double>& qb_terms,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<double>& r_cut_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n1_lim,
    int n2_lim,
    int n3_lim,
    double l_max,
    double s1,
    double s2,
    double r_cut_max,
    double dedup_tol,
    double r0_smooth,
    bool no_self_interaction,
    bool need_forces,
    double* edst,
    double* fdst
) {
    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = qa_terms.shape(0);
    int err_code = 0;
    if (n_terms == 0 || n_atoms < 2) {
        return 0;
    }

    {
        nb::gil_scoped_release release;
        const double* fp = fracs.data();
        const double* cp = carts.data();
        const double* lm = l_mat.data();
        const double* qap_all = qa_terms.data();
        const double* qbp_all = qb_terms.data();
        const std::uint8_t* iap_all = in_a_terms.data();
        const std::uint8_t* ibp_all = in_b_terms.data();
        const double* rcut_t = r_cut_terms.data();
        const std::int32_t* gids = group_ids.data();
        const std::size_t nat_u = static_cast<std::size_t>(n_atoms);
        const std::size_t nat3_u = nat_u * 3;

        struct SivShiftSoA {
            std::vector<double> x, y, z, sn2;
        };
        const double a_norm = std::sqrt(lm[0]*lm[0] + lm[3]*lm[3] + lm[6]*lm[6]);
        const double b_norm_l = std::sqrt(lm[1]*lm[1] + lm[4]*lm[4] + lm[7]*lm[7]);
        const double c_norm = std::sqrt(lm[2]*lm[2] + lm[5]*lm[5] + lm[8]*lm[8]);
        const double half_cell_sum = 0.5 * (a_norm + b_norm_l + c_norm) + 1e-6;
        const double r_eff_cut = std::min(r_cut_max, 2.0 * l_max * s2);
        const double r_eff_cut2 = r_eff_cut * r_eff_cut;
        const double sh_max_cut = r_eff_cut + half_cell_sum;
        const double sh_max_cut2 = sh_max_cut * sh_max_cut;

        struct SivShiftCache {
            std::array<double, 9> lm{};
            int n1 = 0, n2 = 0, n3 = 0;
            double cut2 = -1.0;
            SivShiftSoA shifts;
        };
        static thread_local std::array<SivShiftCache, 4> siv_b_ring;
        static thread_local std::size_t siv_b_pos = 0;
        const SivShiftSoA* siv_shifts_ptr = nullptr;
        for (const auto& ce : siv_b_ring) {
            if (ce.cut2 == sh_max_cut2 && ce.n1 == n1_lim && ce.n2 == n2_lim && ce.n3 == n3_lim
                && std::equal(lm, lm + 9, ce.lm.begin())) {
                siv_shifts_ptr = &ce.shifts;
                break;
            }
        }
        if (siv_shifts_ptr == nullptr) {
            SivShiftCache& dst = siv_b_ring[siv_b_pos & 3];
            siv_b_pos = (siv_b_pos + 1) & 3;
            std::copy(lm, lm + 9, dst.lm.begin());
            dst.n1 = n1_lim; dst.n2 = n2_lim; dst.n3 = n3_lim; dst.cut2 = sh_max_cut2;
            struct SivShiftTmp { double x, y, z, sn2; };
            std::vector<SivShiftTmp> tmp_sh;
            const std::size_t n_sx = static_cast<std::size_t>(2 * n1_lim + 1);
            const std::size_t n_sy = static_cast<std::size_t>(2 * n2_lim + 1);
            const std::size_t n_sz = static_cast<std::size_t>(2 * n3_lim + 1);
            tmp_sh.reserve(n_sx * n_sy * n_sz);
            for (int ix = -n1_lim; ix <= n1_lim; ++ix) {
                for (int iy = -n2_lim; iy <= n2_lim; ++iy) {
                    for (int iz = -n3_lim; iz <= n3_lim; ++iz) {
                        const double fx = static_cast<double>(ix);
                        const double fy = static_cast<double>(iy);
                        const double fz = static_cast<double>(iz);
                        const double sx = lm[0] * fx + lm[1] * fy + lm[2] * fz;
                        const double sy = lm[3] * fx + lm[4] * fy + lm[5] * fz;
                        const double sz = lm[6] * fx + lm[7] * fy + lm[8] * fz;
                        const double sn2 = sx * sx + sy * sy + sz * sz;
                        if (sn2 <= sh_max_cut2) {
                            tmp_sh.push_back(SivShiftTmp{sx, sy, sz, sn2});
                        }
                    }
                }
            }
            std::sort(tmp_sh.begin(), tmp_sh.end(), [](const SivShiftTmp& u, const SivShiftTmp& v) {
                return u.sn2 < v.sn2;
            });
            const std::size_t m_sh = tmp_sh.size();
            dst.shifts.x.resize(m_sh);
            dst.shifts.y.resize(m_sh);
            dst.shifts.z.resize(m_sh);
            dst.shifts.sn2.resize(m_sh);
            for (std::size_t q = 0; q < m_sh; ++q) {
                dst.shifts.x[q] = tmp_sh[q].x;
                dst.shifts.y[q] = tmp_sh[q].y;
                dst.shifts.z[q] = tmp_sh[q].z;
                dst.shifts.sn2[q] = tmp_sh[q].sn2;
            }
            siv_shifts_ptr = &dst.shifts;
        }
        const SivShiftSoA& siv_shifts = *siv_shifts_ptr;
        const std::int64_t n_shifts = static_cast<std::int64_t>(siv_shifts.sn2.size());

        std::vector<double> rcut2_t(n_terms);
        for (std::size_t t = 0; t < n_terms; ++t) {
            const double re_t = std::min(rcut_t[t], 2.0 * l_max * s2);
            rcut2_t[t] = re_t * re_t;
        }

        const double inv_span = 1.0 / (s2 - s1);
        const double inv_l = 1.0 / l_max;
        const double inv_l3 = inv_l * inv_l * inv_l;
        const double inv_l4 = inv_l3 * inv_l;
        const double inv_s2_v = 1.0 / (s2 * s2);
        const double inv_s2_3 = inv_s2_v / s2;
        const double log_s2 = std::log(s2);
        const double inv_r0 = 1.0 / r0_smooth;
        const double inv_r0_2 = inv_r0 * inv_r0;
        const double r_s1_cut = (s1 > 0.0) ? (2.0 * l_max * s1) : 0.0;
        const double r_s1_cut2 = r_s1_cut * r_s1_cut;
        const double inv_s1_2 = (s1 > 0.0) ? (1.0 / (s1 * s1)) : 0.0;
        const double inv_s1_3 = (s1 > 0.0) ? (inv_s1_2 / s1) : 0.0;
        const double log_s1 = (s1 > 0.0) ? std::log(s1) : 0.0;
        const double c_const_s1 = (s1 > 0.0) ? (-inv_l * (log_s2 - log_s1) * inv_span) : 0.0;
        const double c_r2_s1 = (s1 > 0.0) ? (-(0.125 * inv_l3) * (inv_s2_v - inv_s1_2) * inv_span) : 0.0;
        const double c_r3_s1 = (s1 > 0.0) ? ((inv_l4 / 48.0) * (inv_s2_3 - inv_s1_3) * inv_span) : 0.0;
        const double fc_r_s1 = (s1 > 0.0) ? (-(0.25 * inv_l3) * (inv_s2_v - inv_s1_2) * inv_span) : 0.0;
        const double fc_r2_s1 = (s1 > 0.0) ? ((inv_l4 / 16.0) * (inv_s2_3 - inv_s1_3) * inv_span) : 0.0;
        const double v0_log_const = inv_l * (std::log(2.0 * l_max) + 1.0 / 6.0);
        const double r_s2_cut = 2.0 * l_max * s2;
        const double v2_r2_c = 0.125 * inv_l3 * inv_s2_v;
        const double v2_r3_c = (inv_l4 / 48.0) * inv_s2_3;
        const double dv2_r1_c = 0.25 * inv_l3 * inv_s2_v;
        const double dv2_r2_c = (inv_l4 / 16.0) * inv_s2_3;

        std::vector<std::int64_t> active_i;
        active_i.reserve(nat_u);
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            bool act = false;
            for (std::size_t t = 0; t < n_terms; ++t) {
                if (iap_all[t * nat_u + static_cast<std::size_t>(i)] != 0 ||
                    ibp_all[t * nat_u + static_cast<std::size_t>(i)] != 0) {
                    act = true;
                    break;
                }
            }
            if (act) active_i.push_back(i);
        }
        const std::int64_t n_act_i = static_cast<std::int64_t>(active_i.size());
        if (n_act_i >= 2) {
            const int nthreads = (n_act_i * n_shifts >= 1024)
                ? std::min<int>(clamp_threads(), static_cast<int>(n_act_i))
                : 1;
            const std::size_t f_stride = PerTermForces ? (n_terms * nat3_u) : nat3_u;
            std::vector<int> err_tl(static_cast<std::size_t>(nthreads), 0);
            struct SivBatchTls {
                std::vector<double> e;
                std::vector<double> f;
            };
            static thread_local std::vector<SivBatchTls> siv_tbufs;
            static thread_local std::vector<int> siv_err_tl;
            if (static_cast<int>(siv_tbufs.size()) < nthreads) {
                siv_tbufs.resize(static_cast<std::size_t>(nthreads));
            }
            if (static_cast<int>(siv_err_tl.size()) < nthreads) {
                siv_err_tl.resize(static_cast<std::size_t>(nthreads), 0);
            }
            auto* siv_tb_p = siv_tbufs.data();
            int* err_tl_p = siv_err_tl.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& tb = siv_tb_p[static_cast<std::size_t>(tid)];
                if (tb.e.size() < n_terms) tb.e.resize(n_terms);
                std::fill_n(tb.e.data(), n_terms, 0.0);
                if (need_forces) {
                    if (tb.f.size() < f_stride) tb.f.resize(f_stride);
                    std::fill_n(tb.f.data(), f_stride, 0.0);
                }
                int loc_err = 0;
                double* eloc = tb.e.data();
                double* floc = need_forces ? tb.f.data() : nullptr;
                std::array<double, 64> qp_stack{};
                std::vector<double> qp_heap;
                double* qp_pair = (n_terms <= 64) ? qp_stack.data() : (qp_heap.assign(n_terms, 0.0), qp_heap.data());
                std::vector<double> fx_t(PerTermForces && need_forces ? n_terms : 0, 0.0);
                std::vector<double> fy_t(PerTermForces && need_forces ? n_terms : 0, 0.0);
                std::vector<double> fz_t(PerTermForces && need_forces ? n_terms : 0, 0.0);
                constexpr std::size_t kSivTile = 64;
                double t_dx[kSivTile], t_dy[kSivTile], t_dz[kSivTile], t_d2[kSivTile];
                std::uint16_t t_hit[kSivTile];
                double t_r[kSivTile];

#ifdef _OPENMP
#pragma omp for schedule(static, 2)
#endif
                for (std::int64_t ai_step = 0; ai_step < n_act_i; ++ai_step) {
                    const std::int64_t ai = (ai_step & 1) ? (n_act_i - 1 - (ai_step >> 1)) : (ai_step >> 1);
                    if (loc_err != 0) continue;
                    const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                    const std::size_t iu = static_cast<std::size_t>(i);
                    const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                    const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                    const std::int32_t gi = gids[i];

                    for (std::int64_t aj = ai + 1; aj < n_act_i; ++aj) {
                        const std::int64_t j = active_i[static_cast<std::size_t>(aj)];
                        if (no_self_interaction && gi == gids[j]) continue;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        double rcut2_pair = 0.0;
                        bool any_qp = false;
                        double qp_common = 0.0;
                        bool all_same_cut = true;
                        for (std::size_t t = 0; t < n_terms; ++t) {
                            const std::size_t off = t * nat_u;
                            const bool a_i = iap_all[off + iu] != 0;
                            const bool b_i = ibp_all[off + iu] != 0;
                            const bool a_j = iap_all[off + ju] != 0;
                            const bool b_j = ibp_all[off + ju] != 0;
                            double qp = 0.0;
                            if (a_i && b_j) qp += qap_all[off + iu] * qbp_all[off + ju];
                            else if (b_i && a_j) qp += qbp_all[off + iu] * qap_all[off + ju];
                            if (a_j && b_i) qp += qap_all[off + ju] * qbp_all[off + iu];
                            else if (b_j && a_i) qp += qbp_all[off + ju] * qap_all[off + iu];
                            qp_pair[t] = qp;
                            if (std::abs(qp) >= 1e-30) {
                                any_qp = true;
                                qp_common += qp;
                                if (rcut2_t[t] > rcut2_pair) rcut2_pair = rcut2_t[t];
                                if (rcut2_t[t] != r_eff_cut2) all_same_cut = false;
                            }
                        }
                        if (!any_qp) continue;
                        const double rcut_pair = std::sqrt(rcut2_pair);

                        const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                        const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                        const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                        const double dx_base = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                        const double dy_base = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                        const double dz_base = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;

                        const double bn = std::sqrt(dx_base * dx_base + dy_base * dy_base + dz_base * dz_base);
                        const double s_lo = (bn > rcut_pair) ? (bn - rcut_pair) : 0.0;
                        const double s_hi = rcut_pair + bn;
                        const double s_lo2 = s_lo * s_lo;
                        const double s_hi2 = s_hi * s_hi;
                        auto it_beg = (s_lo2 > 0.0)
                            ? std::lower_bound(siv_shifts.sn2.begin(), siv_shifts.sn2.end(), s_lo2)
                            : siv_shifts.sn2.begin();
                        auto it_end = std::upper_bound(it_beg, siv_shifts.sn2.end(), s_hi2);
                        const std::size_t sh_beg = static_cast<std::size_t>(it_beg - siv_shifts.sn2.begin());
                        const std::size_t sh_end = static_cast<std::size_t>(it_end - siv_shifts.sn2.begin());
                        const double* sh_x = siv_shifts.x.data();
                        const double* sh_y = siv_shifts.y.data();
                        const double* sh_z = siv_shifts.z.data();

                        if (all_same_cut) {
                            double de_acc = 0.0;
                            double dwr_x = 0.0, dwr_y = 0.0, dwr_z = 0.0;
                            double log_r_buf[kSivTile], log_out_buf[kSivTile];
                            std::uint16_t log_hi_idx[kSivTile];
                            for (std::size_t s0 = sh_beg; s0 < sh_end; s0 += kSivTile) {
                                const std::size_t cnt = std::min(kSivTile, sh_end - s0);
                                const double* sx_p = sh_x + s0;
                                const double* sy_p = sh_y + s0;
                                const double* sz_p = sh_z + s0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (std::size_t k = 0; k < cnt; ++k) {
                                    const double dx = dx_base + sx_p[k];
                                    const double dy = dy_base + sy_p[k];
                                    const double dz = dz_base + sz_p[k];
                                    t_dx[k] = dx;
                                    t_dy[k] = dy;
                                    t_dz[k] = dz;
                                    t_d2[k] = dx * dx + dy * dy + dz * dz;
                                }
                                std::size_t n_hit = 0;
                                for (std::size_t k = 0; k < cnt; ++k) {
                                    if (t_d2[k] < rcut2_pair) {
                                        t_hit[n_hit] = static_cast<std::uint16_t>(k);
                                        t_r[n_hit] = t_d2[k];
                                        ++n_hit;
                                    }
                                }
                                if (n_hit == 0) continue;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                    t_r[hi] = std::sqrt(t_r[hi]);
                                }
                                bool all_ge_r0 = (s1 > 0.0);
                                if (all_ge_r0) {
                                    for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                        if (t_r[hi] < r0_smooth || (need_forces && t_r[hi] <= dedup_tol)) {
                                            all_ge_r0 = false;
                                            break;
                                        }
                                    }
                                }
                                if (all_ge_r0) {
                                    std::size_t n_log = 0;
                                    for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                        const double r = t_r[hi];
                                        if (r > r_s1_cut && r < r_s2_cut) {
                                            log_hi_idx[n_log] = static_cast<std::uint16_t>(hi);
                                            log_r_buf[n_log] = r;
                                            ++n_log;
                                        }
                                    }
                                    if (n_log > 0) {
                                        Eigen::Map<Eigen::ArrayXd>(log_out_buf, static_cast<Eigen::Index>(n_log)) =
                                            Eigen::Map<const Eigen::ArrayXd>(log_r_buf, static_cast<Eigen::Index>(n_log)).log();
                                        for (std::size_t li = 0; li < n_log; ++li) {
                                            const std::size_t hi = log_hi_idx[li];
                                            const std::size_t k = t_hit[hi];
                                            const double r2 = t_d2[k];
                                            const double r = t_r[hi];
                                            const double inv_r = 1.0 / r;
                                            const double v2 = s2 * inv_r - inv_l * log_s2 - r2 * v2_r2_c + (r2 * r) * v2_r3_c;
                                            const double v0 = v0_log_const - inv_l * log_out_buf[li];
                                            de_acc += (v2 - v0) * inv_span;
                                            if (need_forces) {
                                                const double dv2 = -s2 * (inv_r * inv_r) - r * dv2_r1_c + r2 * dv2_r2_c;
                                                const double dw_dr = (dv2 + inv_l * inv_r) * inv_span;
                                                const double dw_over_r = dw_dr * inv_r;
                                                dwr_x += dw_over_r * t_dx[k];
                                                dwr_y += dw_over_r * t_dy[k];
                                                dwr_z += dw_over_r * t_dz[k];
                                            }
                                        }
                                    }
                                    for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                        const std::size_t k = t_hit[hi];
                                        const double r2 = t_d2[k];
                                        if (r2 <= r_s1_cut2) {
                                            const double r = t_r[hi];
                                            const double inv_r = 1.0 / r;
                                            de_acc += inv_r + c_const_s1 + r2 * c_r2_s1 + (r2 * r) * c_r3_s1;
                                            if (need_forces) {
                                                const double dw_dr = -(inv_r * inv_r) + r * fc_r_s1 + r2 * fc_r2_s1;
                                                const double dw_over_r = dw_dr * inv_r;
                                                dwr_x += dw_over_r * t_dx[k];
                                                dwr_y += dw_over_r * t_dy[k];
                                                dwr_z += dw_over_r * t_dz[k];
                                            }
                                        }
                                    }
                                } else {
                                    for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                        const std::size_t k = t_hit[hi];
                                        const double r2 = t_d2[k];
                                        const double r = t_r[hi];
                                        double de_unit = 0.0;
                                        double dw_dr = 0.0;
                                        const bool do_f = (need_forces && r > dedup_tol);
                                        if (s1 > 0.0 && r2 <= r_s1_cut2) {
                                            double f_inv_r, df_inv_r = 0.0;
                                            if (r < r0_smooth) {
                                                const double u = r * inv_r0;
                                                f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                                if (do_f) df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                            } else {
                                                const double inv_r = 1.0 / r;
                                                f_inv_r = inv_r;
                                                if (do_f) df_inv_r = -(inv_r * inv_r);
                                            }
                                            de_unit = f_inv_r + c_const_s1 + r2 * c_r2_s1 + (r2 * r) * c_r3_s1;
                                            if (do_f) {
                                                dw_dr = df_inv_r + r * fc_r_s1 + r2 * fc_r2_s1;
                                            }
                                        } else {
                                            const double cr = r * (0.5 * inv_l);
                                            const double a0 = (s1 >= cr) ? s1 : cr;
                                            if (a0 >= s2) continue;
                                            if (a0 <= 0.0) {
                                                loc_err = 1;
                                                break;
                                            }
                                            double f_inv_r, df_inv_r = 0.0;
                                            if (r < r0_smooth) {
                                                const double u = r * inv_r0;
                                                f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                                if (need_forces) df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                            } else {
                                                const double inv_r = 1.0 / r;
                                                f_inv_r = inv_r;
                                                if (need_forces) df_inv_r = -(inv_r * inv_r);
                                            }
                                            const double ra3 = r2 * r;
                                            const double v2 = (
                                                s2 * f_inv_r
                                                - inv_l * log_s2
                                                - r2 * (0.125 * inv_l3) * inv_s2_v
                                                + ra3 * (inv_l4 / 48.0) * inv_s2_3
                                            );
                                            const double inv_a2 = 1.0 / (a0 * a0);
                                            const double inv_a3 = inv_a2 / a0;
                                            const double v0 = (
                                                a0 * f_inv_r
                                                - inv_l * std::log(a0)
                                                - r2 * (0.125 * inv_l3) * inv_a2
                                                + ra3 * (inv_l4 / 48.0) * inv_a3
                                            );
                                            de_unit = (v2 - v0) * inv_span;
                                            if (do_f) {
                                                const double dv2 = (
                                                    s2 * df_inv_r
                                                    - r * (0.25 * inv_l3) * inv_s2_v
                                                    + r2 * (inv_l4 / 16.0) * inv_s2_3
                                                );
                                                double dv0 = (
                                                    a0 * df_inv_r
                                                    - r * (0.25 * inv_l3) * inv_a2
                                                    + r2 * (inv_l4 / 16.0) * inv_a3
                                                );
                                                if (cr > s1) {
                                                    const double inv_a4 = inv_a3 / a0;
                                                    const double phi_a0 = (
                                                        f_inv_r
                                                        - inv_l / a0
                                                        + r2 * (0.25 * inv_l3) * inv_a3
                                                        - ra3 * (inv_l4 / 16.0) * inv_a4
                                                    );
                                                    dv0 += phi_a0 * (0.5 * inv_l);
                                                }
                                                dw_dr = (dv2 - dv0) * inv_span;
                                            }
                                        }
                                        de_acc += de_unit;
                                        if (do_f) {
                                            const double dw_over_r = dw_dr / r;
                                            dwr_x += dw_over_r * t_dx[k];
                                            dwr_y += dw_over_r * t_dy[k];
                                            dwr_z += dw_over_r * t_dz[k];
                                        }
                                    }
                                }
                                if (loc_err != 0) break;
                            }
                            if (loc_err != 0) break;
                            for (std::size_t t = 0; t < n_terms; ++t) {
                                const double qpt = qp_pair[t];
                                if (qpt != 0.0) eloc[t] += qpt * de_acc;
                            }
                            if (need_forces) {
                                if constexpr (PerTermForces) {
                                    for (std::size_t t = 0; t < n_terms; ++t) {
                                        const double qpt = qp_pair[t];
                                        if (qpt != 0.0) {
                                            const double fx_t_v = qpt * dwr_x;
                                            const double fy_t_v = qpt * dwr_y;
                                            const double fz_t_v = qpt * dwr_z;
                                            const std::size_t toff = t * nat3_u;
                                            floc[toff + iu * 3 + 0] += fx_t_v;
                                            floc[toff + iu * 3 + 1] += fy_t_v;
                                            floc[toff + iu * 3 + 2] += fz_t_v;
                                            floc[toff + ju * 3 + 0] -= fx_t_v;
                                            floc[toff + ju * 3 + 1] -= fy_t_v;
                                            floc[toff + ju * 3 + 2] -= fz_t_v;
                                        }
                                    }
                                } else {
                                    const double fx_acc = qp_common * dwr_x;
                                    const double fy_acc = qp_common * dwr_y;
                                    const double fz_acc = qp_common * dwr_z;
                                    floc[i * 3 + 0] += fx_acc;
                                    floc[i * 3 + 1] += fy_acc;
                                    floc[i * 3 + 2] += fz_acc;
                                    floc[j * 3 + 0] -= fx_acc;
                                    floc[j * 3 + 1] -= fy_acc;
                                    floc[j * 3 + 2] -= fz_acc;
                                }
                            }
                        } else {
                            double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
                            if constexpr (PerTermForces) {
                                if (need_forces) {
                                    std::fill(fx_t.begin(), fx_t.end(), 0.0);
                                    std::fill(fy_t.begin(), fy_t.end(), 0.0);
                                    std::fill(fz_t.begin(), fz_t.end(), 0.0);
                                }
                            }
                            for (std::size_t s = sh_beg; s < sh_end; ++s) {
                                const double dx = dx_base + sh_x[s];
                                const double dy = dy_base + sh_y[s];
                                const double dz = dz_base + sh_z[s];
                                const double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 >= rcut2_pair) continue;
                                const double r = std::sqrt(r2);
                                double de_unit = 0.0;
                                double dw_dr = 0.0;
                                const bool do_f = (need_forces && r > dedup_tol);
                                if (s1 > 0.0 && r2 <= r_s1_cut2) {
                                    double f_inv_r, df_inv_r = 0.0;
                                    if (r < r0_smooth) {
                                        const double u = r * inv_r0;
                                        f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                        if (do_f) df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                    } else {
                                        const double inv_r = 1.0 / r;
                                        f_inv_r = inv_r;
                                        if (do_f) df_inv_r = -(inv_r * inv_r);
                                    }
                                    de_unit = f_inv_r + c_const_s1 + r2 * c_r2_s1 + (r2 * r) * c_r3_s1;
                                    if (do_f) {
                                        dw_dr = df_inv_r + r * fc_r_s1 + r2 * fc_r2_s1;
                                    }
                                } else {
                                    const double cr = r * (0.5 * inv_l);
                                    const double a0 = (s1 >= cr) ? s1 : cr;
                                    if (a0 >= s2) continue;
                                    if (a0 <= 0.0) {
                                        loc_err = 1;
                                        break;
                                    }
                                    double f_inv_r, df_inv_r = 0.0;
                                    if (r < r0_smooth) {
                                        const double u = r * inv_r0;
                                        f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0;
                                        if (need_forces) df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2;
                                    } else {
                                        const double inv_r = 1.0 / r;
                                        f_inv_r = inv_r;
                                        if (need_forces) df_inv_r = -(inv_r * inv_r);
                                    }
                                    const double ra3 = r2 * r;
                                    const double v2 = (
                                        s2 * f_inv_r
                                        - inv_l * log_s2
                                        - r2 * (0.125 * inv_l3) * inv_s2_v
                                        + ra3 * (inv_l4 / 48.0) * inv_s2_3
                                    );
                                    const double inv_a2 = 1.0 / (a0 * a0);
                                    const double inv_a3 = inv_a2 / a0;
                                    const double v0 = (
                                        a0 * f_inv_r
                                        - inv_l * std::log(a0)
                                        - r2 * (0.125 * inv_l3) * inv_a2
                                        + ra3 * (inv_l4 / 48.0) * inv_a3
                                    );
                                    de_unit = (v2 - v0) * inv_span;
                                    if (do_f) {
                                        const double dv2 = (
                                            s2 * df_inv_r
                                            - r * (0.25 * inv_l3) * inv_s2_v
                                            + r2 * (inv_l4 / 16.0) * inv_s2_3
                                        );
                                        double dv0 = (
                                            a0 * df_inv_r
                                            - r * (0.25 * inv_l3) * inv_a2
                                            + r2 * (inv_l4 / 16.0) * inv_a3
                                        );
                                        if (cr > s1) {
                                            const double inv_a4 = inv_a3 / a0;
                                            const double phi_a0 = (
                                                f_inv_r
                                                - inv_l / a0
                                                + r2 * (0.25 * inv_l3) * inv_a3
                                                - ra3 * (inv_l4 / 16.0) * inv_a4
                                            );
                                            dv0 += phi_a0 * (0.5 * inv_l);
                                        }
                                        dw_dr = (dv2 - dv0) * inv_span;
                                    }
                                }
                                double qp_here = 0.0;
                                const double dw_over_r = do_f ? (dw_dr / r) : 0.0;
                                for (std::size_t t = 0; t < n_terms; ++t) {
                                    if (qp_pair[t] != 0.0 && r2 < rcut2_t[t]) {
                                        eloc[t] += qp_pair[t] * de_unit;
                                        if constexpr (PerTermForces) {
                                            if (do_f) {
                                                const double cf_t = qp_pair[t] * dw_over_r;
                                                fx_t[t] += cf_t * dx;
                                                fy_t[t] += cf_t * dy;
                                                fz_t[t] += cf_t * dz;
                                            }
                                        } else {
                                            qp_here += qp_pair[t];
                                        }
                                    }
                                }
                                if constexpr (!PerTermForces) {
                                    if (do_f && qp_here != 0.0) {
                                        const double cf = qp_here * dw_over_r;
                                        fx_acc += cf * dx;
                                        fy_acc += cf * dy;
                                        fz_acc += cf * dz;
                                    }
                                }
                            }
                            if (loc_err != 0) break;
                            if (need_forces) {
                                if constexpr (PerTermForces) {
                                    for (std::size_t t = 0; t < n_terms; ++t) {
                                        const std::size_t toff = t * nat3_u;
                                        floc[toff + iu * 3 + 0] += fx_t[t];
                                        floc[toff + iu * 3 + 1] += fy_t[t];
                                        floc[toff + iu * 3 + 2] += fz_t[t];
                                        floc[toff + ju * 3 + 0] -= fx_t[t];
                                        floc[toff + ju * 3 + 1] -= fy_t[t];
                                        floc[toff + ju * 3 + 2] -= fz_t[t];
                                    }
                                } else {
                                    floc[i * 3 + 0] += fx_acc;
                                    floc[i * 3 + 1] += fy_acc;
                                    floc[i * 3 + 2] += fz_acc;
                                    floc[j * 3 + 0] -= fx_acc;
                                    floc[j * 3 + 1] -= fy_acc;
                                    floc[j * 3 + 2] -= fz_acc;
                                }
                            }
                        }
                    }
                }
                err_tl_p[static_cast<std::size_t>(tid)] = loc_err;
            }

            for (int t = 0; t < nthreads; ++t) {
                if (err_tl_p[static_cast<std::size_t>(t)] != 0) {
                    err_code = err_tl_p[static_cast<std::size_t>(t)];
                    break;
                }
            }
            if (err_code == 0) {
                for (int t = 0; t < nthreads; ++t) {
                    const double* el = siv_tb_p[static_cast<std::size_t>(t)].e.data();
                    for (std::size_t ti = 0; ti < n_terms; ++ti) {
                        edst[ti] += el[ti];
                    }
                }
                if (need_forces) {
                    for (int t = 0; t < nthreads; ++t) {
                        const double* fl = siv_tb_p[static_cast<std::size_t>(t)].f.data();
                        for (std::size_t idx = 0; idx < f_stride; ++idx) {
                            fdst[idx] += fl[idx];
                        }
                    }
                }
            }
        }
    }
    return err_code;
}

std::tuple<nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>, nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>, int> siv_coulomb_batch_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<double>& qa_terms,
    const NbArray2DConst<double>& qb_terms,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<double>& r_cut_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n1_lim,
    int n2_lim,
    int n3_lim,
    double l_max,
    double s1,
    double s2,
    double r_cut_max,
    double dedup_tol,
    double r0_smooth,
    bool no_self_interaction,
    bool need_forces
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_2d(qa_terms, "qa_terms");
    check_ptr_2d(qb_terms, "qb_terms");
    check_ptr_2d(in_a_terms, "in_a_terms");
    check_ptr_2d(in_b_terms, "in_b_terms");
    check_ptr_1d(r_cut_terms, "r_cut_terms");
    check_ptr_1d(group_ids, "group_ids");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = qa_terms.shape(0);
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        qb_terms.shape(0) != n_terms || in_a_terms.shape(0) != n_terms ||
        in_b_terms.shape(0) != n_terms || r_cut_terms.shape(0) != n_terms ||
        qa_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        qb_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_a_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_b_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        group_ids.shape(0) != static_cast<std::size_t>(n_atoms)) {
        throw std::invalid_argument("siv_coulomb_batch_native shape mismatch");
    }

    auto energies_out = make_numpy_1d<double>(n_terms);
    auto forces_out = make_numpy_2d<double>(static_cast<std::size_t>(n_atoms), 3);
    const int err_code = siv_coulomb_batch_impl<false>(
        fracs, carts, l_mat, qa_terms, qb_terms, in_a_terms, in_b_terms, r_cut_terms, group_ids,
        n1_lim, n2_lim, n3_lim, l_max, s1, s2, r_cut_max, dedup_tol, r0_smooth,
        no_self_interaction, need_forces, energies_out.data(), forces_out.data()
    );
    return std::make_tuple(energies_out, forces_out, err_code);
}

std::tuple<nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>, nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>, int> siv_coulomb_batch_term_forces_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<double>& qa_terms,
    const NbArray2DConst<double>& qb_terms,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<double>& r_cut_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n1_lim,
    int n2_lim,
    int n3_lim,
    double l_max,
    double s1,
    double s2,
    double r_cut_max,
    double dedup_tol,
    double r0_smooth,
    bool no_self_interaction,
    bool need_forces
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_2d(qa_terms, "qa_terms");
    check_ptr_2d(qb_terms, "qb_terms");
    check_ptr_2d(in_a_terms, "in_a_terms");
    check_ptr_2d(in_b_terms, "in_b_terms");
    check_ptr_1d(r_cut_terms, "r_cut_terms");
    check_ptr_1d(group_ids, "group_ids");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = qa_terms.shape(0);
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        qb_terms.shape(0) != n_terms || in_a_terms.shape(0) != n_terms ||
        in_b_terms.shape(0) != n_terms || r_cut_terms.shape(0) != n_terms ||
        qa_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        qb_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_a_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_b_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        group_ids.shape(0) != static_cast<std::size_t>(n_atoms)) {
        throw std::invalid_argument("siv_coulomb_batch_term_forces_native shape mismatch");
    }

    auto energies_out = make_numpy_1d<double>(n_terms);
    auto forces_out = make_numpy_2d<double>(n_terms, static_cast<std::size_t>(n_atoms) * 3);
    const int err_code = siv_coulomb_batch_impl<true>(
        fracs, carts, l_mat, qa_terms, qb_terms, in_a_terms, in_b_terms, r_cut_terms, group_ids,
        n1_lim, n2_lim, n3_lim, l_max, s1, s2, r_cut_max, dedup_tol, r0_smooth,
        no_self_interaction, need_forces, energies_out.data(), forces_out.data()
    );
    return std::make_tuple(energies_out, forces_out, err_code);
}

// RPN bytecode VM for repulsion equations
enum RpnOp : std::int32_t {
    OP_PUSH_CONST = 0,
    OP_PUSH_R = 1,
    OP_PUSH_RI = 2,
    OP_NEG = 3,
    OP_NOT = 4,
    OP_ADD = 5,
    OP_SUB = 6,
    OP_MUL = 7,
    OP_DIV = 8,
    OP_POW = 9,
    OP_MOD = 10,
    OP_LT = 11,
    OP_LE = 12,
    OP_GT = 13,
    OP_GE = 14,
    OP_EQ = 15,
    OP_NE = 16,
    OP_ABS = 17,
    OP_SIGN = 18,
    OP_SQRT = 19,
    OP_EXP = 20,
    OP_LN = 21,
    OP_LOG10 = 22,
    OP_SIN = 23,
    OP_COS = 24,
    OP_TAN = 25,
    OP_SINH = 26,
    OP_COSH = 27,
    OP_TANH = 28,
    OP_ASIN = 29,
    OP_ACOS = 30,
    OP_ATAN = 31,
    OP_ATAN2 = 32,
    OP_FLOOR = 33,
    OP_CEIL = 34,
    OP_ROUND = 35,
    OP_INT = 36,
    OP_MIN = 37,
    OP_MAX = 38,
    OP_ERF_APPROX = 39,
    OP_ERFC_APPROX = 40,
    OP_JMP_IF_FALSE = 41,
    OP_JMP = 42,
    OP_DUP_JMP_IF_FALSE = 43,
    OP_DUP_JMP_IF_TRUE = 44,
    OP_TO_BOOL = 45,
    OP_LOAD_LOC = 46,
    OP_STORE_LOC = 47,
};

inline bool eval_rpn(
    const std::int32_t* opcodes,
    std::int64_t n_insts,
    const double* consts,
    std::int64_t n_consts,
    double r_val,
    double ri_val,
    double* stack_buf,
    std::size_t stack_cap,
    double* locals_buf,
    std::size_t locals_cap,
    double& out_val
) noexcept {
    std::size_t sp = 0;
    std::int64_t pc = 0;
    while (pc < n_insts) {
        const std::int32_t op = opcodes[2 * pc];
        const std::int32_t arg = opcodes[2 * pc + 1];
        switch (op) {
            case OP_PUSH_CONST: {
                if (sp >= stack_cap || arg < 0 || arg >= n_consts) return false;
                stack_buf[sp++] = consts[arg];
                ++pc;
                break;
            }
            case OP_PUSH_R: {
                if (sp >= stack_cap) return false;
                stack_buf[sp++] = r_val;
                ++pc;
                break;
            }
            case OP_PUSH_RI: {
                if (sp >= stack_cap) return false;
                stack_buf[sp++] = ri_val;
                ++pc;
                break;
            }
            case OP_NEG: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = -stack_buf[sp - 1];
                ++pc;
                break;
            }
            case OP_NOT: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = (stack_buf[sp - 1] == 0.0) ? 1.0 : 0.0;
                ++pc;
                break;
            }
            case OP_ADD: {
                if (sp < 2) return false;
                stack_buf[sp - 2] += stack_buf[sp - 1];
                --sp;
                ++pc;
                break;
            }
            case OP_SUB: {
                if (sp < 2) return false;
                stack_buf[sp - 2] -= stack_buf[sp - 1];
                --sp;
                ++pc;
                break;
            }
            case OP_MUL: {
                if (sp < 2) return false;
                stack_buf[sp - 2] *= stack_buf[sp - 1];
                --sp;
                ++pc;
                break;
            }
            case OP_DIV: {
                if (sp < 2) return false;
                const double den = stack_buf[sp - 1];
                if (den == 0.0) return false;
                stack_buf[sp - 2] /= den;
                --sp;
                ++pc;
                break;
            }
            case OP_POW: {
                if (sp < 2) return false;
                const double b = stack_buf[sp - 1];
                const double a = stack_buf[sp - 2];
                if (a == 0.0 && b < 0.0) return false;
                const double res = std::pow(a, b);
                if (!std::isfinite(res)) return false;
                stack_buf[sp - 2] = res;
                --sp;
                ++pc;
                break;
            }
            case OP_MOD: {
                if (sp < 2) return false;
                const double b = stack_buf[sp - 1];
                const double a = stack_buf[sp - 2];
                if (b == 0.0) return false;
                stack_buf[sp - 2] = a - std::floor(a / b) * b;
                --sp;
                ++pc;
                break;
            }
            case OP_LT: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] < stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_LE: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] <= stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_GT: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] > stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_GE: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] >= stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_EQ: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] == stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_NE: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = (stack_buf[sp - 2] != stack_buf[sp - 1]) ? 1.0 : 0.0;
                --sp;
                ++pc;
                break;
            }
            case OP_ABS: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::abs(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_SIGN: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                stack_buf[sp - 1] = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
                ++pc;
                break;
            }
            case OP_SQRT: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                if (x < 0.0) return false;
                stack_buf[sp - 1] = std::sqrt(x);
                ++pc;
                break;
            }
            case OP_EXP: {
                if (sp < 1) return false;
                const double res = std::exp(stack_buf[sp - 1]);
                if (!std::isfinite(res)) return false;
                stack_buf[sp - 1] = res;
                ++pc;
                break;
            }
            case OP_LN: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                if (x <= 0.0) return false;
                stack_buf[sp - 1] = std::log(x);
                ++pc;
                break;
            }
            case OP_LOG10: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                if (x <= 0.0) return false;
                stack_buf[sp - 1] = std::log10(x);
                ++pc;
                break;
            }
            case OP_SIN: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::sin(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_COS: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::cos(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_TAN: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::tan(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_SINH: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::sinh(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_COSH: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::cosh(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_TANH: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::tanh(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_ASIN: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                if (x < -1.0 || x > 1.0) return false;
                stack_buf[sp - 1] = std::asin(x);
                ++pc;
                break;
            }
            case OP_ACOS: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                if (x < -1.0 || x > 1.0) return false;
                stack_buf[sp - 1] = std::acos(x);
                ++pc;
                break;
            }
            case OP_ATAN: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::atan(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_ATAN2: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = std::atan2(stack_buf[sp - 2], stack_buf[sp - 1]);
                --sp;
                ++pc;
                break;
            }
            case OP_FLOOR: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::floor(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_CEIL: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::ceil(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_ROUND: {
                if (sp < 1) return false;
                const double x = stack_buf[sp - 1];
                stack_buf[sp - 1] = (x != 0.0) ? std::copysign(std::floor(std::abs(x) + 0.5), x) : 0.0;
                ++pc;
                break;
            }
            case OP_INT: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::trunc(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_MIN: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = std::min(stack_buf[sp - 2], stack_buf[sp - 1]);
                --sp;
                ++pc;
                break;
            }
            case OP_MAX: {
                if (sp < 2) return false;
                stack_buf[sp - 2] = std::max(stack_buf[sp - 2], stack_buf[sp - 1]);
                --sp;
                ++pc;
                break;
            }
            case OP_ERF_APPROX: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::erf(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_ERFC_APPROX: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = std::erfc(stack_buf[sp - 1]);
                ++pc;
                break;
            }
            case OP_JMP_IF_FALSE: {
                if (sp < 1 || arg < 0 || arg > n_insts) return false;
                const double cond = stack_buf[--sp];
                pc = (cond == 0.0) ? arg : (pc + 1);
                break;
            }
            case OP_JMP: {
                if (arg < 0 || arg > n_insts) return false;
                pc = arg;
                break;
            }
            case OP_DUP_JMP_IF_FALSE: {
                if (sp < 1 || arg < 0 || arg > n_insts) return false;
                if (stack_buf[sp - 1] == 0.0) {
                    stack_buf[sp - 1] = 0.0;
                    pc = arg;
                } else {
                    --sp;
                    ++pc;
                }
                break;
            }
            case OP_DUP_JMP_IF_TRUE: {
                if (sp < 1 || arg < 0 || arg > n_insts) return false;
                if (stack_buf[sp - 1] != 0.0) {
                    stack_buf[sp - 1] = 1.0;
                    pc = arg;
                } else {
                    --sp;
                    ++pc;
                }
                break;
            }
            case OP_TO_BOOL: {
                if (sp < 1) return false;
                stack_buf[sp - 1] = (stack_buf[sp - 1] != 0.0) ? 1.0 : 0.0;
                ++pc;
                break;
            }
            case OP_LOAD_LOC: {
                if (sp >= stack_cap || arg < 0 || static_cast<std::size_t>(arg) >= locals_cap) return false;
                stack_buf[sp++] = locals_buf[arg];
                ++pc;
                break;
            }
            case OP_STORE_LOC: {
                if (sp < 1 || arg < 0 || static_cast<std::size_t>(arg) >= locals_cap) return false;
                locals_buf[arg] = stack_buf[--sp];
                ++pc;
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1 || !std::isfinite(stack_buf[0])) {
        return false;
    }
    out_val = stack_buf[0];
    return true;
}

std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>, int>
eval_repulsion_pairs_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<std::uint8_t>& in_a,
    const NbArray1DConst<std::uint8_t>& in_b,
    const NbArray1DConst<std::int32_t>& group_ids,
    int n1_lim, int n2_lim, int n3_lim,
    double r_cut2,
    bool is_siv_mode,
    bool no_self_interaction,
    int from_n,
    int to_n,
    double pair_wt,
    bool need_forces,
    const NbArray1DConst<std::int32_t>& opcodes,
    const NbArray1DConst<double>& consts
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_1d(in_a, "in_a");
    check_ptr_1d(in_b, "in_b");
    check_ptr_1d(group_ids, "group_ids");
    check_ptr_1d(opcodes, "opcodes");
    check_ptr_1d(consts, "consts");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        static_cast<std::int64_t>(in_a.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(in_b.shape(0)) != n_atoms ||
        static_cast<std::int64_t>(group_ids.shape(0)) != n_atoms ||
        (opcodes.shape(0) % 2) != 0) {
        throw std::invalid_argument("eval_repulsion_pairs_native shape mismatch");
    }

    auto forces = make_numpy_2d<double>(static_cast<std::size_t>(n_atoms), 3);
    if (n_atoms == 0) {
        return std::make_tuple(0.0, forces, 1);
    }

    double e_rep = 0.0;
    int ok_flag = 1;

    {
        nb::gil_scoped_release release;
        const double* fp = fracs.data();
        const double* cp = carts.data();
        const double* lm = l_mat.data();
        const std::uint8_t* iap = in_a.data();
        const std::uint8_t* ibp = in_b.data();
        const std::int32_t* gids = group_ids.data();
        const std::int32_t* ops = opcodes.data();
        const std::int64_t n_insts = static_cast<std::int64_t>(opcodes.shape(0) / 2);
        const double* cnst = consts.data();
        const std::int64_t n_consts = static_cast<std::int64_t>(consts.shape(0));

        struct ShiftEntry {
            int ix, iy, iz;
            double sx, sy, sz, sn2;
        };
        const double a_norm = std::sqrt(lm[0]*lm[0] + lm[3]*lm[3] + lm[6]*lm[6]);
        const double b_norm_l = std::sqrt(lm[1]*lm[1] + lm[4]*lm[4] + lm[7]*lm[7]);
        const double c_norm = std::sqrt(lm[2]*lm[2] + lm[5]*lm[5] + lm[8]*lm[8]);
        const double half_cell_sum = 0.5 * (a_norm + b_norm_l + c_norm) + 1e-6;
        const double r_cut_v = std::sqrt(std::max(0.0, r_cut2));
        const double sh_max_cut = r_cut_v + half_cell_sum;
        const double sh_max_cut2 = sh_max_cut * sh_max_cut;

        struct RepShiftCache {
            std::array<double, 9> lm{};
            int n1 = 0, n2 = 0, n3 = 0;
            double cut2 = -1.0;
            std::vector<ShiftEntry> shifts;
        };
        static thread_local std::array<RepShiftCache, 4> rep_sh_ring;
        static thread_local std::size_t rep_sh_pos = 0;
        const std::vector<ShiftEntry>* shifts_ptr = nullptr;
        for (const auto& ce : rep_sh_ring) {
            if (ce.cut2 == sh_max_cut2 && ce.n1 == n1_lim && ce.n2 == n2_lim && ce.n3 == n3_lim
                && std::equal(lm, lm + 9, ce.lm.begin())) {
                shifts_ptr = &ce.shifts;
                break;
            }
        }
        if (shifts_ptr == nullptr) {
            RepShiftCache& dst = rep_sh_ring[rep_sh_pos & 3];
            rep_sh_pos = (rep_sh_pos + 1) & 3;
            std::copy(lm, lm + 9, dst.lm.begin());
            dst.n1 = n1_lim; dst.n2 = n2_lim; dst.n3 = n3_lim; dst.cut2 = sh_max_cut2;
            dst.shifts.clear();
            const std::size_t n_sx = static_cast<std::size_t>(2 * n1_lim + 1);
            const std::size_t n_sy = static_cast<std::size_t>(2 * n2_lim + 1);
            const std::size_t n_sz = static_cast<std::size_t>(2 * n3_lim + 1);
            dst.shifts.reserve(n_sx * n_sy * n_sz);
            for (int ix = -n1_lim; ix <= n1_lim; ++ix) {
                for (int iy = -n2_lim; iy <= n2_lim; ++iy) {
                    for (int iz = -n3_lim; iz <= n3_lim; ++iz) {
                        const double fx = static_cast<double>(ix);
                        const double fy = static_cast<double>(iy);
                        const double fz = static_cast<double>(iz);
                        const double sx = lm[0] * fx + lm[1] * fy + lm[2] * fz;
                        const double sy = lm[3] * fx + lm[4] * fy + lm[5] * fz;
                        const double sz = lm[6] * fx + lm[7] * fy + lm[8] * fz;
                        const double sn2 = sx * sx + sy * sy + sz * sz;
                        if (sn2 <= sh_max_cut2) {
                            dst.shifts.push_back(ShiftEntry{ix, iy, iz, sx, sy, sz, sn2});
                        }
                    }
                }
            }
            std::sort(dst.shifts.begin(), dst.shifts.end(), [](const ShiftEntry& u, const ShiftEntry& v) {
                return u.sn2 < v.sn2;
            });
            shifts_ptr = &dst.shifts;
        }
        const std::vector<ShiftEntry>& shifts = *shifts_ptr;
        const std::int64_t n_shifts = static_cast<std::int64_t>(shifts.size());
        const bool do_slice = (from_n >= 0 || to_n >= 0);

        struct NbrRec {
            double r;
            std::int64_t j;
            int ix, iy, iz;
            double dx, dy, dz;
        };

        std::vector<std::int64_t> active_i;
        active_i.reserve(static_cast<std::size_t>(n_atoms));
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            if (iap[i] != 0 || ibp[i] != 0) {
                active_i.push_back(i);
            }
        }
        const std::int64_t n_act_i = static_cast<std::int64_t>(active_i.size());
        if (n_act_i > 0) {
        const std::int64_t work_est = n_act_i * n_atoms * n_shifts;
        const int nthreads = (n_act_i > 1 && work_est >= (need_forces ? 65536 : 262144))
            ? std::min<int>(clamp_threads(), static_cast<int>(n_act_i))
            : 1;
        if (nthreads == 1 && !do_slice) {
            int loc_ok = 1;
            double* floc = need_forces ? forces.data() : nullptr;
            std::array<double, 256> stack_buf{};
            std::array<double, 128> locals_buf{};
            for (std::int64_t ai = 0; ai < n_act_i; ++ai) {
                if (!loc_ok) break;
                const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                const bool a_i = iap[i] != 0;
                const bool b_i = ibp[i] != 0;
                const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                const std::int32_t gi = gids[i];
                double e_i = 0.0;
                for (std::int64_t j = 0; j < n_atoms; ++j) {
                    if (is_siv_mode && i == j) continue;
                    if (no_self_interaction && gi == gids[j]) continue;
                    if (!((a_i && (ibp[j] != 0)) || (b_i && (iap[j] != 0)))) continue;
                    const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                    const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                    const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                    const double dx_b = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                    const double dy_b = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                    const double dz_b = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;
                    const double bn = std::sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b);
                    const double s_lo = (bn > r_cut_v) ? (bn - r_cut_v) : 0.0;
                    const double s_hi = r_cut_v + bn;
                    const double s_lo2 = s_lo * s_lo;
                    const double s_hi2 = s_hi * s_hi;
                    auto it_beg = (s_lo2 > 0.0)
                        ? std::lower_bound(shifts.begin(), shifts.end(), s_lo2,
                            [](const ShiftEntry& s, double v) { return s.sn2 < v; })
                        : shifts.begin();
                    for (auto it = it_beg; it != shifts.end(); ++it) {
                        if (it->sn2 > s_hi2) break;
                        const ShiftEntry& sh = *it;
                        if (i == j &&
                            std::abs(static_cast<double>(sh.ix) + bs0) < 0.5 &&
                            std::abs(static_cast<double>(sh.iy) + bs1) < 0.5 &&
                            std::abs(static_cast<double>(sh.iz) + bs2) < 0.5) {
                            continue;
                        }
                        const double dx = dx_b + sh.sx;
                        const double dy = dy_b + sh.sy;
                        const double dz = dz_b + sh.sz;
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= r_cut2) {
                            const double r = std::sqrt(d2);
                            double v_rep = 0.0;
                            if (!eval_rpn(ops, n_insts, cnst, n_consts, r, 0.0,
                                          stack_buf.data(), stack_buf.size(),
                                          locals_buf.data(), locals_buf.size(), v_rep)) {
                                loc_ok = 0;
                                break;
                            }
                            e_i += pair_wt * v_rep;
                            if (need_forces && r > 1e-12) {
                                const double h = std::max(1e-6, 1e-6 * r);
                                const double r_lo = std::max(1e-12, r - h);
                                const double r_hi = r + h;
                                double v_lo = 0.0, v_hi = 0.0;
                                if (!eval_rpn(ops, n_insts, cnst, n_consts, r_lo, 0.0,
                                              stack_buf.data(), stack_buf.size(),
                                              locals_buf.data(), locals_buf.size(), v_lo) ||
                                    !eval_rpn(ops, n_insts, cnst, n_consts, r_hi, 0.0,
                                              stack_buf.data(), stack_buf.size(),
                                              locals_buf.data(), locals_buf.size(), v_hi)) {
                                    loc_ok = 0;
                                    break;
                                }
                                const double dv_dr = (v_hi - v_lo) / (r_hi - r_lo);
                                if (std::abs(dv_dr) > 0.0) {
                                    const double cf = pair_wt * dv_dr / r;
                                    const double fx = cf * dx;
                                    const double fy = cf * dy;
                                    const double fz = cf * dz;
                                    floc[i * 3 + 0] += fx;
                                    floc[i * 3 + 1] += fy;
                                    floc[i * 3 + 2] += fz;
                                    floc[j * 3 + 0] -= fx;
                                    floc[j * 3 + 1] -= fy;
                                    floc[j * 3 + 2] -= fz;
                                }
                            }
                        }
                    }
                    if (!loc_ok) break;
                }
                e_rep += e_i;
            }
            if (!loc_ok) ok_flag = 0;
        } else {
        static thread_local std::vector<double> e_per_atom;
        static thread_local std::vector<int> ok_tl;
        static thread_local std::vector<std::vector<double>> f_tls;
        if (e_per_atom.size() < static_cast<std::size_t>(n_atoms)) e_per_atom.resize(static_cast<std::size_t>(n_atoms));
        std::fill_n(e_per_atom.data(), static_cast<std::size_t>(n_atoms), 0.0);
        if (ok_tl.size() < static_cast<std::size_t>(nthreads)) ok_tl.resize(static_cast<std::size_t>(nthreads));
        std::fill_n(ok_tl.data(), static_cast<std::size_t>(nthreads), 1);
        if (static_cast<int>(f_tls.size()) < nthreads) f_tls.resize(static_cast<std::size_t>(nthreads));
        const std::size_t f_len = need_forces ? static_cast<std::size_t>(n_atoms * 3) : 0;
        for (int t = 0; t < nthreads; ++t) {
            auto& ft = f_tls[static_cast<std::size_t>(t)];
            if (ft.size() < f_len) ft.resize(f_len);
            if (f_len > 0) std::fill_n(ft.data(), f_len, 0.0);
        }
        double* e_pa_p = e_per_atom.data();
        int* ok_tl_p = ok_tl.data();
        auto* f_tls_p = f_tls.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            int loc_ok = 1;
            double* floc = need_forces ? f_tls_p[static_cast<std::size_t>(tid)].data() : nullptr;
            std::vector<NbrRec> nbrs;
            if (do_slice && nbrs.capacity() < 256) nbrs.reserve(256);
            std::array<double, 256> stack_buf{};
            std::array<double, 128> locals_buf{};

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t ai = 0; ai < n_act_i; ++ai) {
                if (!loc_ok) continue;
                const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                const bool a_i = iap[i] != 0;
                const bool b_i = ibp[i] != 0;

                const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                const std::int32_t gi = gids[i];

                if (!do_slice) {
                    double e_i = 0.0;
                    for (std::int64_t j = 0; j < n_atoms; ++j) {
                        if (is_siv_mode && i == j) continue;
                        if (no_self_interaction && gi == gids[j]) continue;
                        if (!((a_i && (ibp[j] != 0)) || (b_i && (iap[j] != 0)))) continue;

                        const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                        const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                        const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                        const double dx_b = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                        const double dy_b = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                        const double dz_b = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;

                        const double bn = std::sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b);
                        const double s_lo = (bn > r_cut_v) ? (bn - r_cut_v) : 0.0;
                        const double s_hi = r_cut_v + bn;
                        const double s_lo2 = s_lo * s_lo;
                        const double s_hi2 = s_hi * s_hi;
                        auto it_beg = (s_lo2 > 0.0)
                            ? std::lower_bound(shifts.begin(), shifts.end(), s_lo2,
                                [](const ShiftEntry& s, double v) { return s.sn2 < v; })
                            : shifts.begin();
                        for (auto it = it_beg; it != shifts.end(); ++it) {
                            if (it->sn2 > s_hi2) break;
                            const ShiftEntry& sh = *it;
                            if (i == j &&
                                std::abs(static_cast<double>(sh.ix) + bs0) < 0.5 &&
                                std::abs(static_cast<double>(sh.iy) + bs1) < 0.5 &&
                                std::abs(static_cast<double>(sh.iz) + bs2) < 0.5) {
                                continue;
                            }
                            const double dx = dx_b + sh.sx;
                            const double dy = dy_b + sh.sy;
                            const double dz = dz_b + sh.sz;
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= r_cut2) {
                                const double r = std::sqrt(d2);
                                double v_rep = 0.0;
                                if (!eval_rpn(ops, n_insts, cnst, n_consts, r, 0.0,
                                              stack_buf.data(), stack_buf.size(),
                                              locals_buf.data(), locals_buf.size(), v_rep)) {
                                    loc_ok = 0;
                                    break;
                                }
                                e_i += pair_wt * v_rep;
                                if (need_forces && r > 1e-12) {
                                    const double h = std::max(1e-6, 1e-6 * r);
                                    const double r_lo = std::max(1e-12, r - h);
                                    const double r_hi = r + h;
                                    double v_lo = 0.0, v_hi = 0.0;
                                    if (!eval_rpn(ops, n_insts, cnst, n_consts, r_lo, 0.0,
                                                  stack_buf.data(), stack_buf.size(),
                                                  locals_buf.data(), locals_buf.size(), v_lo) ||
                                        !eval_rpn(ops, n_insts, cnst, n_consts, r_hi, 0.0,
                                                  stack_buf.data(), stack_buf.size(),
                                                  locals_buf.data(), locals_buf.size(), v_hi)) {
                                        loc_ok = 0;
                                        break;
                                    }
                                    const double dv_dr = (v_hi - v_lo) / (r_hi - r_lo);
                                    if (std::abs(dv_dr) > 0.0) {
                                        const double cf = pair_wt * dv_dr / r;
                                        const double fx = cf * dx;
                                        const double fy = cf * dy;
                                        const double fz = cf * dz;
                                        floc[i * 3 + 0] += fx;
                                        floc[i * 3 + 1] += fy;
                                        floc[i * 3 + 2] += fz;
                                        floc[j * 3 + 0] -= fx;
                                        floc[j * 3 + 1] -= fy;
                                        floc[j * 3 + 2] -= fz;
                                    }
                                }
                            }
                        }
                        if (!loc_ok) break;
                    }
                    if (loc_ok != 0) {
                        e_pa_p[static_cast<std::size_t>(i)] = e_i;
                    }
                    continue;
                }

                nbrs.clear();
                for (std::int64_t j = 0; j < n_atoms; ++j) {
                    if (is_siv_mode && i == j) continue;
                    if (no_self_interaction && gi == gids[j]) continue;
                    if (!((a_i && (ibp[j] != 0)) || (b_i && (iap[j] != 0)))) continue;

                    const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                    const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                    const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                    const double dx_b = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                    const double dy_b = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                    const double dz_b = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;

                    const double bn = std::sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b);
                    const double s_lo = (bn > r_cut_v) ? (bn - r_cut_v) : 0.0;
                    const double s_hi = r_cut_v + bn;
                    const double s_lo2 = s_lo * s_lo;
                    const double s_hi2 = s_hi * s_hi;
                    auto it_beg = (s_lo2 > 0.0)
                        ? std::lower_bound(shifts.begin(), shifts.end(), s_lo2,
                            [](const ShiftEntry& s, double v) { return s.sn2 < v; })
                        : shifts.begin();
                    for (auto it = it_beg; it != shifts.end(); ++it) {
                        if (it->sn2 > s_hi2) break;
                        const ShiftEntry& sh = *it;
                        if (i == j &&
                            std::abs(static_cast<double>(sh.ix) + bs0) < 0.5 &&
                            std::abs(static_cast<double>(sh.iy) + bs1) < 0.5 &&
                            std::abs(static_cast<double>(sh.iz) + bs2) < 0.5) {
                            continue;
                        }
                        const double dx = dx_b + sh.sx;
                        const double dy = dy_b + sh.sy;
                        const double dz = dz_b + sh.sz;
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= r_cut2) {
                            nbrs.push_back(NbrRec{std::sqrt(d2), j, sh.ix, sh.iy, sh.iz, dx, dy, dz});
                        }
                    }
                }

                if (nbrs.empty()) continue;

                std::size_t i0 = 0;
                std::size_t i1 = nbrs.size();
                if (do_slice) {
                    std::sort(nbrs.begin(), nbrs.end(), [](const NbrRec& a, const NbrRec& b) {
                        if (a.r != b.r) return a.r < b.r;
                        if (a.j != b.j) return a.j < b.j;
                        if (a.ix != b.ix) return a.ix < b.ix;
                        if (a.iy != b.iy) return a.iy < b.iy;
                        return a.iz < b.iz;
                    });
                    i0 = static_cast<std::size_t>(std::max(0, from_n));
                    if (to_n >= 0) {
                        i1 = std::min(nbrs.size(), static_cast<std::size_t>(to_n + 1));
                    }
                    if (i0 >= i1) continue;
                }

                double e_i = 0.0;
                for (std::size_t idx_n = i0; idx_n < i1; ++idx_n) {
                    const NbrRec& nb_rec = nbrs[idx_n];
                    const double ri_val = static_cast<double>(idx_n - i0);
                    double v_rep = 0.0;
                    if (!eval_rpn(ops, n_insts, cnst, n_consts, nb_rec.r, ri_val,
                                  stack_buf.data(), stack_buf.size(),
                                  locals_buf.data(), locals_buf.size(), v_rep)) {
                        loc_ok = 0;
                        break;
                    }
                    e_i += pair_wt * v_rep;
                    if (need_forces && nb_rec.r > 1e-12) {
                        const double h = std::max(1e-6, 1e-6 * nb_rec.r);
                        const double r_lo = std::max(1e-12, nb_rec.r - h);
                        const double r_hi = nb_rec.r + h;
                        double v_lo = 0.0, v_hi = 0.0;
                        if (!eval_rpn(ops, n_insts, cnst, n_consts, r_lo, ri_val,
                                      stack_buf.data(), stack_buf.size(),
                                      locals_buf.data(), locals_buf.size(), v_lo) ||
                            !eval_rpn(ops, n_insts, cnst, n_consts, r_hi, ri_val,
                                      stack_buf.data(), stack_buf.size(),
                                      locals_buf.data(), locals_buf.size(), v_hi)) {
                            loc_ok = 0;
                            break;
                        }
                        const double dv_dr = (v_hi - v_lo) / (r_hi - r_lo);
                        if (std::abs(dv_dr) > 0.0) {
                            const double cf = pair_wt * dv_dr / nb_rec.r;
                            const double fx = cf * nb_rec.dx;
                            const double fy = cf * nb_rec.dy;
                            const double fz = cf * nb_rec.dz;
                            floc[i * 3 + 0] += fx;
                            floc[i * 3 + 1] += fy;
                            floc[i * 3 + 2] += fz;
                            floc[nb_rec.j * 3 + 0] -= fx;
                            floc[nb_rec.j * 3 + 1] -= fy;
                            floc[nb_rec.j * 3 + 2] -= fz;
                        }
                    }
                }
                if (loc_ok != 0) {
                    e_pa_p[static_cast<std::size_t>(i)] = e_i;
                }
            }
            ok_tl_p[static_cast<std::size_t>(tid)] = loc_ok;
        }

        for (int t = 0; t < nthreads; ++t) {
            if (!ok_tl[static_cast<std::size_t>(t)]) {
                ok_flag = 0;
                break;
            }
        }
        if (ok_flag != 0) {
            for (std::int64_t i = 0; i < n_atoms; ++i) {
                e_rep += e_per_atom[static_cast<std::size_t>(i)];
            }
            if (need_forces) {
                double* fdst = forces.data();
                for (int t = 0; t < nthreads; ++t) {
                    const double* fl = f_tls[static_cast<std::size_t>(t)].data();
                    for (std::int64_t idx = 0; idx < n_atoms * 3; ++idx) {
                        fdst[idx] += fl[idx];
                    }
                }
            }
        }
        }
        }
    }

    return std::make_tuple(e_rep, forces, ok_flag);
}

template <bool PerTermForces>
static int eval_repulsion_pairs_batch_impl(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    const NbArray1DConst<double>& r_cut2_terms,
    const NbArray1DConst<std::uint8_t>& no_self_terms,
    const NbArray1DConst<double>& pair_wt_terms,
    int n1_lim, int n2_lim, int n3_lim,
    double r_cut2_max,
    bool is_siv_mode,
    bool need_forces,
    const NbArray1DConst<std::int32_t>& term_op_offs,
    const NbArray1DConst<std::int32_t>& flat_opcodes,
    const NbArray1DConst<std::int32_t>& term_cnst_offs,
    const NbArray1DConst<double>& flat_consts,
    double* e_out_p,
    double* f_out_p
) {
    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = in_a_terms.shape(0);
    if (n_atoms == 0 || n_terms == 0) {
        return 1;
    }

    int ok_flag = 1;
    {
        nb::gil_scoped_release release;
        const double* fp = fracs.data();
        const double* cp = carts.data();
        const double* lm = l_mat.data();
        const std::uint8_t* iap = in_a_terms.data();
        const std::uint8_t* ibp = in_b_terms.data();
        const std::int32_t* gids = group_ids.data();
        const double* rcut2_p = r_cut2_terms.data();
        const std::uint8_t* noself_p = no_self_terms.data();
        const double* pwt_p = pair_wt_terms.data();
        const std::int32_t* op_offs_p = term_op_offs.data();
        const std::int32_t* ops_base = flat_opcodes.data();
        const std::int32_t* cnst_offs_p = term_cnst_offs.data();
        const double* cnst_base = flat_consts.data();
        const std::size_t nat_u = static_cast<std::size_t>(n_atoms);
        const std::size_t nat3_u = nat_u * 3;

        struct RepShiftSoA {
            std::vector<int> ix, iy, iz;
            std::vector<double> sx, sy, sz, sn2;
        };
        const double a_norm = std::sqrt(lm[0]*lm[0] + lm[3]*lm[3] + lm[6]*lm[6]);
        const double b_norm_l = std::sqrt(lm[1]*lm[1] + lm[4]*lm[4] + lm[7]*lm[7]);
        const double c_norm = std::sqrt(lm[2]*lm[2] + lm[5]*lm[5] + lm[8]*lm[8]);
        const double half_cell_sum = 0.5 * (a_norm + b_norm_l + c_norm) + 1e-6;
        const double r_cut_v = std::sqrt(std::max(0.0, r_cut2_max));
        const double sh_max_cut = r_cut_v + half_cell_sum;
        const double sh_max_cut2 = sh_max_cut * sh_max_cut;

        struct RepShiftCache {
            std::array<double, 9> lm{};
            int n1 = 0, n2 = 0, n3 = 0;
            double cut2 = -1.0;
            RepShiftSoA shifts;
        };
        static thread_local std::array<RepShiftCache, 4> rep_sh_ring;
        static thread_local std::size_t rep_sh_pos = 0;
        const RepShiftSoA* shifts_ptr = nullptr;
        for (const auto& ce : rep_sh_ring) {
            if (ce.cut2 == sh_max_cut2 && ce.n1 == n1_lim && ce.n2 == n2_lim && ce.n3 == n3_lim
                && std::equal(lm, lm + 9, ce.lm.begin())) {
                shifts_ptr = &ce.shifts;
                break;
            }
        }
        if (shifts_ptr == nullptr) {
            RepShiftCache& dst = rep_sh_ring[rep_sh_pos & 3];
            rep_sh_pos = (rep_sh_pos + 1) & 3;
            std::copy(lm, lm + 9, dst.lm.begin());
            dst.n1 = n1_lim; dst.n2 = n2_lim; dst.n3 = n3_lim; dst.cut2 = sh_max_cut2;
            struct ShiftTmp { int ix, iy, iz; double sx, sy, sz, sn2; };
            std::vector<ShiftTmp> tmp_sh;
            const std::size_t n_sx = static_cast<std::size_t>(2 * n1_lim + 1);
            const std::size_t n_sy = static_cast<std::size_t>(2 * n2_lim + 1);
            const std::size_t n_sz = static_cast<std::size_t>(2 * n3_lim + 1);
            tmp_sh.reserve(n_sx * n_sy * n_sz);
            for (int ix = -n1_lim; ix <= n1_lim; ++ix) {
                for (int iy = -n2_lim; iy <= n2_lim; ++iy) {
                    for (int iz = -n3_lim; iz <= n3_lim; ++iz) {
                        const double fx = static_cast<double>(ix);
                        const double fy = static_cast<double>(iy);
                        const double fz = static_cast<double>(iz);
                        const double sx = lm[0] * fx + lm[1] * fy + lm[2] * fz;
                        const double sy = lm[3] * fx + lm[4] * fy + lm[5] * fz;
                        const double sz = lm[6] * fx + lm[7] * fy + lm[8] * fz;
                        const double sn2 = sx * sx + sy * sy + sz * sz;
                        if (sn2 <= sh_max_cut2) {
                            tmp_sh.push_back(ShiftTmp{ix, iy, iz, sx, sy, sz, sn2});
                        }
                    }
                }
            }
            std::sort(tmp_sh.begin(), tmp_sh.end(), [](const ShiftTmp& u, const ShiftTmp& v) {
                return u.sn2 < v.sn2;
            });
            const std::size_t m_sh = tmp_sh.size();
            dst.shifts.ix.resize(m_sh);
            dst.shifts.iy.resize(m_sh);
            dst.shifts.iz.resize(m_sh);
            dst.shifts.sx.resize(m_sh);
            dst.shifts.sy.resize(m_sh);
            dst.shifts.sz.resize(m_sh);
            dst.shifts.sn2.resize(m_sh);
            for (std::size_t q = 0; q < m_sh; ++q) {
                dst.shifts.ix[q] = tmp_sh[q].ix;
                dst.shifts.iy[q] = tmp_sh[q].iy;
                dst.shifts.iz[q] = tmp_sh[q].iz;
                dst.shifts.sx[q] = tmp_sh[q].sx;
                dst.shifts.sy[q] = tmp_sh[q].sy;
                dst.shifts.sz[q] = tmp_sh[q].sz;
                dst.shifts.sn2[q] = tmp_sh[q].sn2;
            }
            shifts_ptr = &dst.shifts;
        }
        const RepShiftSoA& shifts = *shifts_ptr;
        const std::int64_t n_shifts = static_cast<std::int64_t>(shifts.sn2.size());

        std::vector<std::int64_t> active_i;
        active_i.reserve(nat_u);
        for (std::int64_t i = 0; i < n_atoms; ++i) {
            bool any_t = false;
            for (std::size_t t = 0; t < n_terms; ++t) {
                const std::size_t idx_tn = t * nat_u + static_cast<std::size_t>(i);
                if (iap[idx_tn] != 0 || ibp[idx_tn] != 0) {
                    any_t = true;
                    break;
                }
            }
            if (any_t) active_i.push_back(i);
        }
        const std::int64_t n_act_i = static_cast<std::int64_t>(active_i.size());
        if (n_act_i > 0) {
            const std::int64_t work_est = n_act_i * n_act_i * n_shifts / 2;
            const int nthreads = (n_act_i > 1 && work_est >= (need_forces ? 32768 : 131072))
                ? std::min<int>(clamp_threads(), static_cast<int>(n_act_i))
                : 1;

            const std::size_t f_stride = PerTermForces ? (n_terms * nat3_u) : nat3_u;
            struct RepBatchTls {
                std::vector<double> e;
                std::vector<double> f;
            };
            static thread_local std::vector<RepBatchTls> rep_tbufs;
            static thread_local std::vector<int> rep_ok_tl;
            if (static_cast<int>(rep_tbufs.size()) < nthreads) rep_tbufs.resize(static_cast<std::size_t>(nthreads));
            if (static_cast<int>(rep_ok_tl.size()) < nthreads) rep_ok_tl.resize(static_cast<std::size_t>(nthreads), 1);
            auto* rep_tb_p = rep_tbufs.data();
            int* ok_tl_p = rep_ok_tl.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
            {
#ifdef _OPENMP
                const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
                const int tid = 0;
#endif
                auto& tb = rep_tb_p[static_cast<std::size_t>(tid)];
                if (tb.e.size() < n_terms) tb.e.resize(n_terms);
                std::fill_n(tb.e.data(), n_terms, 0.0);
                if (need_forces) {
                    if (tb.f.size() < f_stride) tb.f.resize(f_stride);
                    std::fill_n(tb.f.data(), f_stride, 0.0);
                }
                int loc_ok = 1;
                double* eloc = tb.e.data();
                double* floc = need_forces ? tb.f.data() : nullptr;
                std::array<double, 256> stack_buf{};
                std::array<double, 128> locals_buf{};
                std::vector<std::size_t> active_ts;
                active_ts.reserve(n_terms);
                constexpr std::size_t kRepTile = 64;
                double t_dx[kRepTile], t_dy[kRepTile], t_dz[kRepTile], t_d2[kRepTile], t_r[kRepTile];
                std::uint16_t t_hit[kRepTile];
                const int* ix_base = shifts.ix.data();
                const int* iy_base = shifts.iy.data();
                const int* iz_base = shifts.iz.data();
                const double* sx_base = shifts.sx.data();
                const double* sy_base = shifts.sy.data();
                const double* sz_base = shifts.sz.data();

#ifdef _OPENMP
#pragma omp for schedule(static, 2)
#endif
                for (std::int64_t ai_step = 0; ai_step < n_act_i; ++ai_step) {
                    const std::int64_t ai = (ai_step & 1) ? (n_act_i - 1 - (ai_step >> 1)) : (ai_step >> 1);
                    if (!loc_ok) continue;
                    const std::int64_t i = active_i[static_cast<std::size_t>(ai)];
                    const std::size_t iu = static_cast<std::size_t>(i);
                    const double fi0 = fp[i * 3 + 0], fi1 = fp[i * 3 + 1], fi2 = fp[i * 3 + 2];
                    const double ci0 = cp[i * 3 + 0], ci1 = cp[i * 3 + 1], ci2 = cp[i * 3 + 2];
                    const std::int32_t gi = gids[i];

                    for (std::int64_t aj = ai; aj < n_act_i; ++aj) {
                        const std::int64_t j = active_i[static_cast<std::size_t>(aj)];
                        if (is_siv_mode && i == j) continue;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        active_ts.clear();
                        const bool same_grp = (gi == gids[j]);
                        double rcut2_pair = 0.0;
                        for (std::size_t t = 0; t < n_terms; ++t) {
                            if (noself_p[t] != 0 && same_grp) continue;
                            const std::size_t row_off = t * nat_u;
                            const bool a_i = iap[row_off + iu] != 0;
                            const bool b_i = ibp[row_off + iu] != 0;
                            const bool a_j = iap[row_off + ju] != 0;
                            const bool b_j = ibp[row_off + ju] != 0;
                            if ((a_i && b_j) || (b_i && a_j)) {
                                active_ts.push_back(t);
                                if (rcut2_p[t] > rcut2_pair) rcut2_pair = rcut2_p[t];
                            }
                        }
                        if (active_ts.empty()) continue;
                        const double rcut_pair = std::sqrt(std::max(0.0, rcut2_pair));
                        const double sym_mult = (i == j) ? 1.0 : 2.0;

                        const double bs0 = std::rint(fi0 - fp[j * 3 + 0]);
                        const double bs1 = std::rint(fi1 - fp[j * 3 + 1]);
                        const double bs2 = std::rint(fi2 - fp[j * 3 + 2]);
                        const double dx_b = cp[j * 3 + 0] + (lm[0] * bs0 + lm[1] * bs1 + lm[2] * bs2) - ci0;
                        const double dy_b = cp[j * 3 + 1] + (lm[3] * bs0 + lm[4] * bs1 + lm[5] * bs2) - ci1;
                        const double dz_b = cp[j * 3 + 2] + (lm[6] * bs0 + lm[7] * bs1 + lm[8] * bs2) - ci2;
                        const double bn = std::sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b);
                        const double s_lo = (bn > rcut_pair) ? (bn - rcut_pair) : 0.0;
                        const double s_hi = rcut_pair + bn;
                        const double s_lo2 = s_lo * s_lo;
                        const double s_hi2 = s_hi * s_hi;
                        auto it_beg = (s_lo2 > 0.0)
                            ? std::lower_bound(shifts.sn2.begin(), shifts.sn2.end(), s_lo2)
                            : shifts.sn2.begin();
                        auto it_end = std::upper_bound(it_beg, shifts.sn2.end(), s_hi2);
                        const std::size_t sh_beg = static_cast<std::size_t>(it_beg - shifts.sn2.begin());
                        const std::size_t sh_end = static_cast<std::size_t>(it_end - shifts.sn2.begin());

                        for (std::size_t s0 = sh_beg; s0 < sh_end; s0 += kRepTile) {
                            const std::size_t cnt = std::min(kRepTile, sh_end - s0);
                            const double* sx_p = sx_base + s0;
                            const double* sy_p = sy_base + s0;
                            const double* sz_p = sz_base + s0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double dx = dx_b + sx_p[k];
                                const double dy = dy_b + sy_p[k];
                                const double dz = dz_b + sz_p[k];
                                t_dx[k] = dx;
                                t_dy[k] = dy;
                                t_dz[k] = dz;
                                t_d2[k] = dx * dx + dy * dy + dz * dz;
                            }
                            std::size_t n_hit = 0;
                            for (std::size_t k = 0; k < cnt; ++k) {
                                if (t_d2[k] <= rcut2_pair) {
                                    if (i == j &&
                                        std::abs(static_cast<double>(ix_base[s0 + k]) + bs0) < 0.5 &&
                                        std::abs(static_cast<double>(iy_base[s0 + k]) + bs1) < 0.5 &&
                                        std::abs(static_cast<double>(iz_base[s0 + k]) + bs2) < 0.5) {
                                        continue;
                                    }
                                    t_hit[n_hit] = static_cast<std::uint16_t>(k);
                                    t_r[n_hit] = t_d2[k];
                                    ++n_hit;
                                }
                            }
                            if (n_hit == 0) continue;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                t_r[hi] = std::sqrt(t_r[hi]);
                            }
                            for (std::size_t hi = 0; hi < n_hit; ++hi) {
                                const std::size_t k = t_hit[hi];
                                const double d2 = t_d2[k];
                                const double r = t_r[hi];
                                const double h = std::max(1e-6, 1e-6 * r);
                                const double r_lo = std::max(1e-12, r - h);
                                const double r_hi = r + h;
                                for (std::size_t t : active_ts) {
                                    if (d2 > rcut2_p[t]) continue;
                                    const std::int32_t op0 = op_offs_p[t];
                                    const std::int32_t n_insts = (op_offs_p[t + 1] - op0) / 2;
                                    const std::int32_t* ops = ops_base + op0;
                                    const std::int32_t c0 = cnst_offs_p[t];
                                    const std::int32_t n_consts = cnst_offs_p[t + 1] - c0;
                                    const double* cnst = cnst_base + c0;
                                    double v_rep = 0.0;
                                    if (!eval_rpn(ops, n_insts, cnst, n_consts, r, 0.0,
                                                  stack_buf.data(), stack_buf.size(),
                                                  locals_buf.data(), locals_buf.size(), v_rep)) {
                                        loc_ok = 0;
                                        break;
                                    }
                                    const double wt = sym_mult * pwt_p[t];
                                    eloc[t] += wt * v_rep;
                                    if (need_forces && i != j && r > 1e-12) {
                                        double v_lo = 0.0, v_hi = 0.0;
                                        if (!eval_rpn(ops, n_insts, cnst, n_consts, r_lo, 0.0,
                                                      stack_buf.data(), stack_buf.size(),
                                                      locals_buf.data(), locals_buf.size(), v_lo) ||
                                            !eval_rpn(ops, n_insts, cnst, n_consts, r_hi, 0.0,
                                                      stack_buf.data(), stack_buf.size(),
                                                      locals_buf.data(), locals_buf.size(), v_hi)) {
                                            loc_ok = 0;
                                            break;
                                        }
                                        const double dv_dr = (v_hi - v_lo) / (r_hi - r_lo);
                                        if (std::abs(dv_dr) > 0.0) {
                                            const double cf = wt * dv_dr / r;
                                            const double fx = cf * t_dx[k];
                                            const double fy = cf * t_dy[k];
                                            const double fz = cf * t_dz[k];
                                            if constexpr (PerTermForces) {
                                                const std::size_t toff = t * nat3_u;
                                                floc[toff + iu * 3 + 0] += fx;
                                                floc[toff + iu * 3 + 1] += fy;
                                                floc[toff + iu * 3 + 2] += fz;
                                                floc[toff + ju * 3 + 0] -= fx;
                                                floc[toff + ju * 3 + 1] -= fy;
                                                floc[toff + ju * 3 + 2] -= fz;
                                            } else {
                                                floc[iu * 3 + 0] += fx;
                                                floc[iu * 3 + 1] += fy;
                                                floc[iu * 3 + 2] += fz;
                                                floc[ju * 3 + 0] -= fx;
                                                floc[ju * 3 + 1] -= fy;
                                                floc[ju * 3 + 2] -= fz;
                                            }
                                        }
                                    }
                                }
                                if (!loc_ok) break;
                            }
                            if (!loc_ok) break;
                        }
                        if (!loc_ok) break;
                    }
                }
                ok_tl_p[static_cast<std::size_t>(tid)] = loc_ok;
            }
            for (int t = 0; t < nthreads; ++t) {
                if (!ok_tl_p[static_cast<std::size_t>(t)]) {
                    ok_flag = 0;
                    break;
                }
            }
            if (ok_flag != 0) {
                for (int thr = 0; thr < nthreads; ++thr) {
                    const double* el = rep_tb_p[static_cast<std::size_t>(thr)].e.data();
                    for (std::size_t t = 0; t < n_terms; ++t) {
                        e_out_p[t] += el[t];
                    }
                }
                if (need_forces) {
                    for (int thr = 0; thr < nthreads; ++thr) {
                        const double* fl = rep_tb_p[static_cast<std::size_t>(thr)].f.data();
                        for (std::size_t idx = 0; idx < f_stride; ++idx) {
                            f_out_p[idx] += fl[idx];
                        }
                    }
                }
            }
        }
    }

    return ok_flag;
}

std::tuple<
    nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    int
>
eval_repulsion_pairs_batch_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    const NbArray1DConst<double>& r_cut2_terms,
    const NbArray1DConst<std::uint8_t>& no_self_terms,
    const NbArray1DConst<double>& pair_wt_terms,
    int n1_lim, int n2_lim, int n3_lim,
    double r_cut2_max,
    bool is_siv_mode,
    bool need_forces,
    const NbArray1DConst<std::int32_t>& term_op_offs,
    const NbArray1DConst<std::int32_t>& flat_opcodes,
    const NbArray1DConst<std::int32_t>& term_cnst_offs,
    const NbArray1DConst<double>& flat_consts
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_2d(in_a_terms, "in_a_terms");
    check_ptr_2d(in_b_terms, "in_b_terms");
    check_ptr_1d(group_ids, "group_ids");
    check_ptr_1d(r_cut2_terms, "r_cut2_terms");
    check_ptr_1d(no_self_terms, "no_self_terms");
    check_ptr_1d(pair_wt_terms, "pair_wt_terms");
    check_ptr_1d(term_op_offs, "term_op_offs");
    check_ptr_1d(flat_opcodes, "flat_opcodes");
    check_ptr_1d(term_cnst_offs, "term_cnst_offs");
    check_ptr_1d(flat_consts, "flat_consts");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = in_a_terms.shape(0);
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        in_a_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_b_terms.shape(0) != n_terms || in_b_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        static_cast<std::int64_t>(group_ids.shape(0)) != n_atoms ||
        r_cut2_terms.shape(0) != n_terms || no_self_terms.shape(0) != n_terms ||
        pair_wt_terms.shape(0) != n_terms ||
        term_op_offs.shape(0) != n_terms + 1 || term_cnst_offs.shape(0) != n_terms + 1) {
        throw std::invalid_argument("eval_repulsion_pairs_batch_native shape mismatch");
    }

    auto e_out = make_numpy_1d<double>(n_terms);
    auto forces = make_numpy_2d<double>(static_cast<std::size_t>(n_atoms), 3);
    const int ok_flag = eval_repulsion_pairs_batch_impl<false>(
        fracs, carts, l_mat, in_a_terms, in_b_terms, group_ids,
        r_cut2_terms, no_self_terms, pair_wt_terms,
        n1_lim, n2_lim, n3_lim, r_cut2_max, is_siv_mode, need_forces,
        term_op_offs, flat_opcodes, term_cnst_offs, flat_consts,
        e_out.data(), forces.data()
    );
    return std::make_tuple(e_out, forces, ok_flag);
}

std::tuple<
    nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    int
>
eval_repulsion_pairs_batch_term_forces_native(
    const NbArray2DConst<double>& fracs,
    const NbArray2DConst<double>& carts,
    const NbArray2DConst<double>& l_mat,
    const NbArray2DConst<std::uint8_t>& in_a_terms,
    const NbArray2DConst<std::uint8_t>& in_b_terms,
    const NbArray1DConst<std::int32_t>& group_ids,
    const NbArray1DConst<double>& r_cut2_terms,
    const NbArray1DConst<std::uint8_t>& no_self_terms,
    const NbArray1DConst<double>& pair_wt_terms,
    int n1_lim, int n2_lim, int n3_lim,
    double r_cut2_max,
    bool is_siv_mode,
    bool need_forces,
    const NbArray1DConst<std::int32_t>& term_op_offs,
    const NbArray1DConst<std::int32_t>& flat_opcodes,
    const NbArray1DConst<std::int32_t>& term_cnst_offs,
    const NbArray1DConst<double>& flat_consts
) {
    check_ptr_2d(fracs, "fracs");
    check_ptr_2d(carts, "carts");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_2d(in_a_terms, "in_a_terms");
    check_ptr_2d(in_b_terms, "in_b_terms");
    check_ptr_1d(group_ids, "group_ids");
    check_ptr_1d(r_cut2_terms, "r_cut2_terms");
    check_ptr_1d(no_self_terms, "no_self_terms");
    check_ptr_1d(pair_wt_terms, "pair_wt_terms");
    check_ptr_1d(term_op_offs, "term_op_offs");
    check_ptr_1d(flat_opcodes, "flat_opcodes");
    check_ptr_1d(term_cnst_offs, "term_cnst_offs");
    check_ptr_1d(flat_consts, "flat_consts");

    const std::int64_t n_atoms = static_cast<std::int64_t>(fracs.shape(0));
    const std::size_t n_terms = in_a_terms.shape(0);
    if (fracs.shape(1) != 3 || carts.shape(0) != static_cast<std::size_t>(n_atoms) || carts.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        in_a_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        in_b_terms.shape(0) != n_terms || in_b_terms.shape(1) != static_cast<std::size_t>(n_atoms) ||
        static_cast<std::int64_t>(group_ids.shape(0)) != n_atoms ||
        r_cut2_terms.shape(0) != n_terms || no_self_terms.shape(0) != n_terms ||
        pair_wt_terms.shape(0) != n_terms ||
        term_op_offs.shape(0) != n_terms + 1 || term_cnst_offs.shape(0) != n_terms + 1) {
        throw std::invalid_argument("eval_repulsion_pairs_batch_term_forces_native shape mismatch");
    }

    auto e_out = make_numpy_1d<double>(n_terms);
    auto forces = make_numpy_2d<double>(n_terms, static_cast<std::size_t>(n_atoms) * 3);
    const int ok_flag = eval_repulsion_pairs_batch_impl<true>(
        fracs, carts, l_mat, in_a_terms, in_b_terms, group_ids,
        r_cut2_terms, no_self_terms, pair_wt_terms,
        n1_lim, n2_lim, n3_lim, r_cut2_max, is_siv_mode, need_forces,
        term_op_offs, flat_opcodes, term_cnst_offs, flat_consts,
        e_out.data(), forces.data()
    );
    return std::make_tuple(e_out, forces, ok_flag);
}

nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>, nb::c_contig>
site_multiplicities_batch_native(
    const NbArray3DConst<double>& r_all_arr,
    const NbArray2DConst<double>& t_all_arr,
    std::int64_t id_g_idx,
    const NbArray2DConst<double>& coords_arr,
    double tol
) {
    const std::int64_t n_ops = static_cast<std::int64_t>(r_all_arr.shape(0));
    const std::int64_t n_sites = static_cast<std::int64_t>(coords_arr.shape(0));
    if (r_all_arr.shape(1) != 3 || r_all_arr.shape(2) != 3 ||
        static_cast<std::int64_t>(t_all_arr.shape(0)) != n_ops || t_all_arr.shape(1) != 3 ||
        coords_arr.shape(1) != 3) {
        throw std::invalid_argument("site_multiplicities_batch_native: shape mismatch");
    }
    auto out_arr = make_numpy_1d<std::int64_t>(static_cast<std::size_t>(n_sites));
    std::int64_t* out_p = out_arr.data();
    const double* r_p = r_all_arr.data();
    const double* t_p = t_all_arr.data();
    const double* c_p = coords_arr.data();

    if (n_ops <= 0 || id_g_idx < 0 || id_g_idx >= n_ops) {
        for (std::int64_t s = 0; s < n_sites; ++s) out_p[s] = -1;
        return out_arr;
    }
    if (n_ops == 1) {
        for (std::int64_t s = 0; s < n_sites; ++s) out_p[s] = 1;
        return out_arr;
    }

    constexpr double kSnapTol = 1e-11;
    const double hi_snap = 1.0 - kSnapTol;
    const double m_hi = (tol < 0.25) ? std::max(4.0 * tol, 1e-6) : tol;
    auto wrap_snap = [&](double v) -> double {
        double w = v - std::floor(v);
        if (w < kSnapTol || w > hi_snap) return 0.0;
        return w;
    };

    for (std::int64_t s = 0; s < n_sites; ++s) {
        const double w0 = wrap_snap(c_p[s * 3 + 0]);
        const double w1 = wrap_snap(c_p[s * 3 + 1]);
        const double w2 = wrap_snap(c_p[s * 3 + 2]);
        std::int64_t n_stab = 1;
        bool ambig = false;
        for (std::int64_t op = 0; op < n_ops; ++op) {
            if (op == id_g_idx) continue;
            const double* rm = r_p + op * 9;
            const double* tv = t_p + op * 3;
            double d0 = rm[0] * w0 + rm[1] * w1 + rm[2] * w2 + tv[0] - w0;
            d0 -= std::round(d0);
            const double ad0 = std::abs(d0);
            if (ad0 <= m_hi) {
                double d1 = rm[3] * w0 + rm[4] * w1 + rm[5] * w2 + tv[1] - w1;
                d1 -= std::round(d1);
                const double ad1 = std::abs(d1);
                if (ad1 <= m_hi) {
                    double d2 = rm[6] * w0 + rm[7] * w1 + rm[8] * w2 + tv[2] - w2;
                    d2 -= std::round(d2);
                    const double ad2 = std::abs(d2);
                    if (ad2 <= m_hi) {
                        if (ad0 < tol && ad1 < tol && ad2 < tol) {
                            ++n_stab;
                        } else {
                            ambig = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!ambig && (n_ops % n_stab) == 0) {
            out_p[s] = n_ops / n_stab;
        } else {
            out_p[s] = -1;
        }
    }
    return out_arr;
}

std::tuple<
    nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::c_contig>
> compute_occ_merge_native(
    const NbArray2DConst<double>& l_mat_arr,
    const NbArray1DConst<double>& rec_abc_arr,
    const NbArray3DConst<double>& r_all_arr,
    const NbArray2DConst<double>& t_all_arr,
    std::int64_t id_g_idx,
    const NbArray2DConst<double>& coords_arr,
    const NbArray1DConst<double>& radii_arr,
    const NbArray1DConst<std::int32_t>& grp_flat_arr,
    const NbArray1DConst<std::int32_t>& grp_offs_arr,
    bool need_grads
) {
    if (l_mat_arr.shape(0) != 3 || l_mat_arr.shape(1) != 3 || rec_abc_arr.shape(0) != 3) {
        throw std::invalid_argument("compute_occ_merge_native: invalid cell inputs");
    }
    const std::int64_t n_ops = static_cast<std::int64_t>(r_all_arr.shape(0));
    const std::int64_t n_sites = static_cast<std::int64_t>(coords_arr.shape(0));
    const std::int64_t n_groups = static_cast<std::int64_t>(grp_offs_arr.shape(0)) - 1;
    if (n_groups < 0 || static_cast<std::int64_t>(radii_arr.shape(0)) != n_sites || coords_arr.shape(1) != 3
        || r_all_arr.shape(1) != 3 || r_all_arr.shape(2) != 3
        || static_cast<std::int64_t>(t_all_arr.shape(0)) != n_ops || t_all_arr.shape(1) != 3) {
        throw std::invalid_argument("compute_occ_merge_native: shape mismatch");
    }

    auto occ_out = make_numpy_1d<double>(static_cast<std::size_t>(n_sites));
    double* occ_ptr = occ_out.data();
    for (std::int64_t s = 0; s < n_sites; ++s) {
        occ_ptr[s] = -1.0;
    }

    const std::size_t g_n = need_grads ? static_cast<std::size_t>(n_sites) : 0;
    auto grad_out = make_numpy_3d<double>(g_n, g_n, need_grads ? 3 : 0);
    if (need_grads && g_n > 0) {
        std::fill_n(grad_out.data(), g_n * g_n * 3, 0.0);
    }
    if (n_sites == 0 || n_ops == 0 || n_groups == 0) {
        return std::make_tuple(occ_out, grad_out);
    }

    const double* L = l_mat_arr.data();
    const double* rec_abc = rec_abc_arr.data();
    const double* r_all = r_all_arr.data();
    const double* t_all = t_all_arr.data();
    const double* coords = coords_arr.data();
    const double* radii = radii_arr.data();
    const std::int32_t* grp_flat = grp_flat_arr.data();
    const std::int32_t* grp_offs = grp_offs_arr.data();
    double* g_out = grad_out.data();

    auto mod1 = [](double v) noexcept -> double {
        double w = v - std::floor(v);
        if (w >= 1.0) w = 0.0;
        if (w < 0.0) w = 0.0;
        return w;
    };

    std::vector<double> all_imgs(static_cast<std::size_t>(n_sites * n_ops * 3));
    std::vector<double> xi_ref(static_cast<std::size_t>(n_sites * 3));
    for (std::int64_t s = 0; s < n_sites; ++s) {
        const double cx = coords[s * 3 + 0];
        const double cy = coords[s * 3 + 1];
        const double cz = coords[s * 3 + 2];
        xi_ref[s * 3 + 0] = mod1(cx);
        xi_ref[s * 3 + 1] = mod1(cy);
        xi_ref[s * 3 + 2] = mod1(cz);
        for (std::int64_t g = 0; g < n_ops; ++g) {
            const double* R = r_all + g * 9;
            const double* t = t_all + g * 3;
            double* dst = all_imgs.data() + (s * n_ops + g) * 3;
            dst[0] = mod1(R[0] * cx + R[1] * cy + R[2] * cz + t[0]);
            dst[1] = mod1(R[3] * cx + R[4] * cy + R[5] * cz + t[1]);
            dst[2] = mod1(R[6] * cx + R[7] * cy + R[8] * cz + t[2]);
        }
    }

    std::vector<double> row_grad;
    if (need_grads) {
        row_grad.resize(static_cast<std::size_t>(n_sites * 3), 0.0);
    }

    for (std::int64_t gi = 0; gi < n_groups; ++gi) {
        const std::int32_t off0 = grp_offs[gi];
        const std::int32_t off1 = grp_offs[gi + 1];
        if (off1 <= off0) continue;

        double r_max_grp = 0.0;
        for (std::int32_t p = off0; p < off1; ++p) {
            const std::int32_t idx = grp_flat[p];
            if (idx < 0 || idx >= n_sites) {
                throw std::invalid_argument("compute_occ_merge_native: site index out of range");
            }
            if (radii[idx] > r_max_grp) r_max_grp = radii[idx];
        }
        if (r_max_grp <= 0.0) {
            for (std::int32_t p = off0; p < off1; ++p) {
                const std::int32_t idx = grp_flat[p];
                occ_ptr[idx] = 1.0;
                if (need_grads) {
                    std::fill_n(g_out + static_cast<std::size_t>(idx * n_sites * 3), static_cast<std::size_t>(n_sites * 3), 0.0);
                }
            }
            continue;
        }

        const double max_pair_d = 2.0 * r_max_grp;
        const int kx = static_cast<int>(std::ceil(max_pair_d * rec_abc[0] + 0.5));
        const int ky = static_cast<int>(std::ceil(max_pair_d * rec_abc[1] + 0.5));
        const int kz = static_cast<int>(std::ceil(max_pair_d * rec_abc[2] + 0.5));

        for (std::int32_t pi = off0; pi < off1; ++pi) {
            const std::int32_t i = grp_flat[pi];
            const double ri = radii[i];
            if (ri <= 0.0) {
                occ_ptr[i] = 1.0;
                if (need_grads) {
                    std::fill_n(g_out + static_cast<std::size_t>(i * n_sites * 3), static_cast<std::size_t>(n_sites * 3), 0.0);
                }
                continue;
            }
            if (need_grads) {
                std::fill(row_grad.begin(), row_grad.end(), 0.0);
            }
            const double xi0 = xi_ref[i * 3 + 0];
            const double xi1 = xi_ref[i * 3 + 1];
            const double xi2 = xi_ref[i * 3 + 2];
            const double ri3 = ri * ri * ri;
            double overlap_total = 0.0;

            for (std::int32_t pj = off0; pj < off1; ++pj) {
                const std::int32_t j = grp_flat[pj];
                const double rj = radii[j];
                if (rj <= 0.0) continue;
                const double r_sum = ri + rj;
                const double r_sum2 = r_sum * r_sum;
                const double r_diff = std::abs(ri - rj);

                for (std::int64_t g = 0; g < n_ops; ++g) {
                    const double* im = all_imgs.data() + (j * n_ops + g) * 3;
                    double bd0 = im[0] - xi0;
                    double bd1 = im[1] - xi1;
                    double bd2 = im[2] - xi2;
                    bd0 -= std::nearbyint(bd0);
                    bd1 -= std::nearbyint(bd1);
                    bd2 -= std::nearbyint(bd2);
                    const double* R = r_all + g * 9;
                    const bool skip_self_base = (j == i && g == id_g_idx);

                    for (int nx = -kx; nx <= kx; ++nx) {
                        const double f0 = bd0 + static_cast<double>(nx);
                        for (int ny = -ky; ny <= ky; ++ny) {
                            const double f1 = bd1 + static_cast<double>(ny);
                            for (int nz = -kz; nz <= kz; ++nz) {
                                if (skip_self_base && nx == 0 && ny == 0 && nz == 0) continue;
                                const double f2 = bd2 + static_cast<double>(nz);
                                const double c0 = L[0] * f0 + L[1] * f1 + L[2] * f2;
                                const double c1 = L[3] * f0 + L[4] * f1 + L[5] * f2;
                                const double c2 = L[6] * f0 + L[7] * f1 + L[8] * f2;
                                const double d2 = c0 * c0 + c1 * c1 + c2 * c2;
                                if (d2 >= r_sum2) continue;
                                const double dist = std::sqrt(d2);
                                if (dist <= r_diff) {
                                    const double t = rj / ri;
                                    overlap_total += std::min(t * t * t, 1.0);
                                    continue;
                                }
                                const double dm = r_sum - dist;
                                const double num = dm * dm * (d2 + 2.0 * dist * r_sum - 3.0 * r_diff * r_diff);
                                const double frac = num / (16.0 * dist * ri3);
                                if (frac <= 0.0) continue;
                                overlap_total += frac;
                                if (need_grads && d2 > 1e-28) {
                                    const double df_dd = -3.0 * (r_sum2 - d2) * (d2 - r_diff * r_diff) / (16.0 * ri3 * d2);
                                    const double fac = df_dd / dist;
                                    // g_fv = fac * L^T * c
                                    const double gf0 = fac * (L[0] * c0 + L[3] * c1 + L[6] * c2);
                                    const double gf1 = fac * (L[1] * c0 + L[4] * c1 + L[7] * c2);
                                    const double gf2 = fac * (L[2] * c0 + L[5] * c1 + L[8] * c2);
                                    row_grad[j * 3 + 0] += R[0] * gf0 + R[3] * gf1 + R[6] * gf2;
                                    row_grad[j * 3 + 1] += R[1] * gf0 + R[4] * gf1 + R[7] * gf2;
                                    row_grad[j * 3 + 2] += R[2] * gf0 + R[5] * gf1 + R[8] * gf2;
                                    row_grad[i * 3 + 0] -= gf0;
                                    row_grad[i * 3 + 1] -= gf1;
                                    row_grad[i * 3 + 2] -= gf2;
                                }
                            }
                        }
                    }
                }
            }
            const double occ_i = 1.0 / (1.0 + overlap_total);
            occ_ptr[i] = occ_i;
            if (need_grads) {
                const double sc = -(occ_i * occ_i);
                double* dst_row = g_out + static_cast<std::size_t>(i * n_sites * 3);
                for (std::int64_t k = 0; k < n_sites * 3; ++k) {
                    dst_row[k] = sc * row_grad[k];
                }
            }
        }
    }
    return std::make_tuple(occ_out, grad_out);
}

std::tuple<
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>
> eval_rigid_body_pipeline_native(
    const NbArray2DConst<double>& l_mat_arr,          // (3, 3)
    const NbArray2DConst<double>& l_inv_arr,          // (3, 3)
    const NbArray3DConst<double>& d_l_arr,            // (3, 3, p_len) or (0, 0, 0)
    std::int64_t n_pts,
    const NbArray1DConst<std::int32_t>& op_kinds_arr, // (n_ops,)
    const NbArray2DConst<std::int32_t>& op_args_arr,  // (n_ops, 10)
    const NbArray1DConst<std::int32_t>& tgt_idx_arr,  // (M_tgt,)
    const NbArray1DConst<double>& slot_vals_arr,      // (n_slots,)
    const NbArray2DConst<double>& slot_jac_arr,       // (n_slots, p_len) or (0, 0)
    const NbArray1DConst<std::int32_t>& bound_pts_arr,// (n_bound,)
    std::int64_t p_len,
    bool need_jacobian
) {
    constexpr double kPi = 3.1415926535897932384626433832795;
    constexpr double kDeg2Rad = kPi / 180.0;
    if (l_mat_arr.shape(0) != 3 || l_mat_arr.shape(1) != 3
        || l_inv_arr.shape(0) != 3 || l_inv_arr.shape(1) != 3) {
        throw std::invalid_argument("eval_rigid_body_pipeline_native: invalid L/L_inv shape");
    }
    const std::int64_t n_ops = static_cast<std::int64_t>(op_kinds_arr.shape(0));
    const std::int64_t n_slots = static_cast<std::int64_t>(slot_vals_arr.shape(0));
    const std::int64_t n_bound = static_cast<std::int64_t>(bound_pts_arr.shape(0));
    if (static_cast<std::int64_t>(op_args_arr.shape(0)) != n_ops || op_args_arr.shape(1) < 10) {
        throw std::invalid_argument("eval_rigid_body_pipeline_native: invalid op_args shape");
    }
    const bool has_dl = need_jacobian && (d_l_arr.shape(0) == 3 && d_l_arr.shape(1) == 3 && static_cast<std::int64_t>(d_l_arr.shape(2)) == p_len && p_len > 0);
    if (need_jacobian && p_len > 0 && (static_cast<std::int64_t>(slot_jac_arr.shape(0)) != n_slots || static_cast<std::int64_t>(slot_jac_arr.shape(1)) != p_len)) {
        throw std::invalid_argument("eval_rigid_body_pipeline_native: slot_jac shape mismatch");
    }

    const double* L = l_mat_arr.data();
    const double* Linv = l_inv_arr.data();
    const double* dL = has_dl ? d_l_arr.data() : nullptr;
    const std::int32_t* op_kinds = op_kinds_arr.data();
    const std::int32_t* op_args = op_args_arr.data();
    const std::int32_t* tgt_idx = tgt_idx_arr.data();
    const std::int64_t n_tgts_tot = static_cast<std::int64_t>(tgt_idx_arr.shape(0));
    const double* slot_vals = slot_vals_arr.data();
    const double* slot_jac = (need_jacobian && p_len > 0) ? slot_jac_arr.data() : nullptr;
    const std::int32_t* bound_pts = bound_pts_arr.data();

    const std::size_t jac_p = need_jacobian ? static_cast<std::size_t>(p_len) : 0;
    std::vector<double> pts_cart(static_cast<std::size_t>(n_pts * 3), 0.0);
    std::vector<double> pts_jac(static_cast<std::size_t>(n_pts) * 3 * jac_p, 0.0);

    std::vector<double> j_tmp(3 * jac_p, 0.0);
    std::vector<double> j_tmp2(3 * jac_p, 0.0);
    std::vector<double> j_e1(3 * jac_p, 0.0);
    std::vector<double> j_e2(3 * jac_p, 0.0);
    std::vector<double> j_e3(3 * jac_p, 0.0);
    std::vector<double> j_k(3 * jac_p, 0.0);

    auto eval_vec_slots = [&](int eff_in_fc, const std::int32_t c_sl[3], const std::int32_t f_sl[3], double v_out[3], double* j_out) {
        v_out[0] = v_out[1] = v_out[2] = 0.0;
        if (need_jacobian && jac_p > 0) {
            std::fill_n(j_out, 3 * jac_p, 0.0);
        }
        bool has_c = (c_sl[0] >= 0 || c_sl[1] >= 0 || c_sl[2] >= 0);
        if (has_c) {
            double vc[3] = {
                c_sl[0] >= 0 ? slot_vals[c_sl[0]] : 0.0,
                c_sl[1] >= 0 ? slot_vals[c_sl[1]] : 0.0,
                c_sl[2] >= 0 ? slot_vals[c_sl[2]] : 0.0
            };
            if (eff_in_fc == 1) {
                v_out[0] += L[0] * vc[0] + L[1] * vc[1] + L[2] * vc[2];
                v_out[1] += L[3] * vc[0] + L[4] * vc[1] + L[5] * vc[2];
                v_out[2] += L[6] * vc[0] + L[7] * vc[1] + L[8] * vc[2];
                if (need_jacobian && jac_p > 0) {
                    const double* jc0 = c_sl[0] >= 0 ? (slot_jac + c_sl[0] * jac_p) : nullptr;
                    const double* jc1 = c_sl[1] >= 0 ? (slot_jac + c_sl[1] * jac_p) : nullptr;
                    const double* jc2 = c_sl[2] >= 0 ? (slot_jac + c_sl[2] * jac_p) : nullptr;
                    for (std::size_t k = 0; k < jac_p; ++k) {
                        const double g0 = jc0 ? jc0[k] : 0.0;
                        const double g1 = jc1 ? jc1[k] : 0.0;
                        const double g2 = jc2 ? jc2[k] : 0.0;
                        for (int r = 0; r < 3; ++r) {
                            double s = L[r * 3 + 0] * g0 + L[r * 3 + 1] * g1 + L[r * 3 + 2] * g2;
                            if (has_dl) {
                                s += dL[(r * 3 + 0) * jac_p + k] * vc[0]
                                   + dL[(r * 3 + 1) * jac_p + k] * vc[1]
                                   + dL[(r * 3 + 2) * jac_p + k] * vc[2];
                            }
                            j_out[r * jac_p + k] += s;
                        }
                    }
                }
            } else {
                v_out[0] += vc[0];
                v_out[1] += vc[1];
                v_out[2] += vc[2];
                if (need_jacobian && jac_p > 0) {
                    for (int r = 0; r < 3; ++r) {
                        if (c_sl[r] >= 0) {
                            const double* jc = slot_jac + c_sl[r] * jac_p;
                            for (std::size_t k = 0; k < jac_p; ++k) j_out[r * jac_p + k] += jc[k];
                        }
                    }
                }
            }
        }
        bool has_f = (f_sl[0] >= 0 || f_sl[1] >= 0 || f_sl[2] >= 0);
        if (has_f) {
            double vf[3] = {
                f_sl[0] >= 0 ? slot_vals[f_sl[0]] : 0.0,
                f_sl[1] >= 0 ? slot_vals[f_sl[1]] : 0.0,
                f_sl[2] >= 0 ? slot_vals[f_sl[2]] : 0.0
            };
            if (eff_in_fc == 0) {
                v_out[0] += vf[0];
                v_out[1] += vf[1];
                v_out[2] += vf[2];
                if (need_jacobian && jac_p > 0) {
                    for (int r = 0; r < 3; ++r) {
                        if (f_sl[r] >= 0) {
                            const double* jf = slot_jac + f_sl[r] * jac_p;
                            for (std::size_t k = 0; k < jac_p; ++k) j_out[r * jac_p + k] += jf[k];
                        }
                    }
                }
            } else {
                v_out[0] += L[0] * vf[0] + L[1] * vf[1] + L[2] * vf[2];
                v_out[1] += L[3] * vf[0] + L[4] * vf[1] + L[5] * vf[2];
                v_out[2] += L[6] * vf[0] + L[7] * vf[1] + L[8] * vf[2];
                if (need_jacobian && jac_p > 0) {
                    const double* jf0 = f_sl[0] >= 0 ? (slot_jac + f_sl[0] * jac_p) : nullptr;
                    const double* jf1 = f_sl[1] >= 0 ? (slot_jac + f_sl[1] * jac_p) : nullptr;
                    const double* jf2 = f_sl[2] >= 0 ? (slot_jac + f_sl[2] * jac_p) : nullptr;
                    for (std::size_t k = 0; k < jac_p; ++k) {
                        const double g0 = jf0 ? jf0[k] : 0.0;
                        const double g1 = jf1 ? jf1[k] : 0.0;
                        const double g2 = jf2 ? jf2[k] : 0.0;
                        for (int r = 0; r < 3; ++r) {
                            double s = L[r * 3 + 0] * g0 + L[r * 3 + 1] * g1 + L[r * 3 + 2] * g2;
                            if (has_dl) {
                                s += dL[(r * 3 + 0) * jac_p + k] * vf[0]
                                   + dL[(r * 3 + 1) * jac_p + k] * vf[1]
                                   + dL[(r * 3 + 2) * jac_p + k] * vf[2];
                            }
                            j_out[r * jac_p + k] += s;
                        }
                    }
                }
            }
        }
    };

    for (std::int64_t oi = 0; oi < n_ops; ++oi) {
        const std::int32_t kind = op_kinds[oi];
        const std::int32_t* a = op_args + oi * 10;
        if (kind == 0) {
            // Point: out_pt, in_fc, c0, c1, c2, f0, f1, f2
            const std::int32_t out_pt = a[0];
            const std::int32_t c_sl[3] = {a[2], a[3], a[4]};
            const std::int32_t f_sl[3] = {a[5], a[6], a[7]};
            eval_vec_slots(a[1], c_sl, f_sl, pts_cart.data() + out_pt * 3, pts_jac.data() + static_cast<std::size_t>(out_pt) * 3 * jac_p);
        } else if (kind == 1) {
            // ZMatrix0: out_pt
            const std::int32_t out_pt = a[0];
            double* vo = pts_cart.data() + out_pt * 3;
            vo[0] = vo[1] = vo[2] = 0.0;
            if (need_jacobian && jac_p > 0) {
                std::fill_n(pts_jac.data() + static_cast<std::size_t>(out_pt) * 3 * jac_p, 3 * jac_p, 0.0);
            }
        } else if (kind == 2) {
            // ZMatrix1: out_pt, r0, d_slot
            const std::int32_t out_pt = a[0], r0 = a[1], d_sl = a[2];
            const double* vb = pts_cart.data() + r0 * 3;
            double* vo = pts_cart.data() + out_pt * 3;
            vo[0] = vb[0];
            vo[1] = vb[1];
            vo[2] = vb[2] + slot_vals[d_sl];
            if (need_jacobian && jac_p > 0) {
                const double* jb = pts_jac.data() + static_cast<std::size_t>(r0) * 3 * jac_p;
                double* jo = pts_jac.data() + static_cast<std::size_t>(out_pt) * 3 * jac_p;
                std::copy_n(jb, 3 * jac_p, jo);
                const double* dg = slot_jac + d_sl * jac_p;
                for (std::size_t k = 0; k < jac_p; ++k) jo[2 * jac_p + k] += dg[k];
            }
        } else if (kind == 3) {
            // ZMatrix2: out_pt, r0, d_slot, r1, a_slot
            const std::int32_t out_pt = a[0], r0 = a[1], d_sl = a[2], r1 = a[3], a_sl = a[4];
            const double d_val = slot_vals[d_sl];
            const double ang_rad = slot_vals[a_sl] * kDeg2Rad;
            const double* vb = pts_cart.data() + r0 * 3;
            const double* vc = pts_cart.data() + r1 * 3;
            const double u0 = vc[0] - vb[0], u1 = vc[1] - vb[1], u2 = vc[2] - vb[2];
            const double r_u = std::sqrt(u0 * u0 + u1 * u1 + u2 * u2);
            if (r_u < 1e-12) {
                throw std::invalid_argument("RigidBodyCollinearError: Coincident Z-matrix reference points");
            }
            const double inv_ru = 1.0 / r_u;
            const double e10 = u0 * inv_ru, e11 = u1 * inv_ru, e12 = u2 * inv_ru;
            const double ct = std::cos(ang_rad), st = std::sin(ang_rad);
            const double er0 = e10 * ct - e12 * st;
            const double er1 = e11;
            const double er2 = e10 * st + e12 * ct;
            double* vo = pts_cart.data() + out_pt * 3;
            vo[0] = vb[0] + d_val * er0;
            vo[1] = vb[1] + d_val * er1;
            vo[2] = vb[2] + d_val * er2;
            if (need_jacobian && jac_p > 0) {
                const double* jb = pts_jac.data() + static_cast<std::size_t>(r0) * 3 * jac_p;
                const double* jc = pts_jac.data() + static_cast<std::size_t>(r1) * 3 * jac_p;
                double* jo = pts_jac.data() + static_cast<std::size_t>(out_pt) * 3 * jac_p;
                const double* dg = slot_jac + d_sl * jac_p;
                const double* ag = slot_jac + a_sl * jac_p;
                for (std::size_t k = 0; k < jac_p; ++k) {
                    const double ju0 = jc[0 * jac_p + k] - jb[0 * jac_p + k];
                    const double ju1 = jc[1 * jac_p + k] - jb[1 * jac_p + k];
                    const double ju2 = jc[2 * jac_p + k] - jb[2 * jac_p + k];
                    const double e1_ju = e10 * ju0 + e11 * ju1 + e12 * ju2;
                    const double je0 = (ju0 - e10 * e1_ju) * inv_ru;
                    const double je1 = (ju1 - e11 * e1_ju) * inv_ru;
                    const double je2 = (ju2 - e12 * e1_ju) * inv_ru;
                    const double j_th = kDeg2Rad * ag[k];
                    const double j_ct = -st * j_th;
                    const double j_st = ct * j_th;
                    const double jer0 = je0 * ct + e10 * j_ct - je2 * st - e12 * j_st;
                    const double jer1 = je1;
                    const double jer2 = je0 * st + e10 * j_st + je2 * ct + e12 * j_ct;
                    const double dgk = dg[k];
                    jo[0 * jac_p + k] = jb[0 * jac_p + k] + er0 * dgk + d_val * jer0;
                    jo[1 * jac_p + k] = jb[1 * jac_p + k] + er1 * dgk + d_val * jer1;
                    jo[2 * jac_p + k] = jb[2 * jac_p + k] + er2 * dgk + d_val * jer2;
                }
            }
        } else if (kind == 4) {
            // ZMatrix3: out_pt, r0, d_slot, r1, a_slot, r2, phi_slot
            const std::int32_t out_pt = a[0], r0 = a[1], d_sl = a[2], r1 = a[3], a_sl = a[4], r2 = a[5], p_sl = a[6];
            const double d_val = slot_vals[d_sl];
            const double a_rad = slot_vals[a_sl] * kDeg2Rad;
            const double p_rad = slot_vals[p_sl] * kDeg2Rad;
            const double* vb = pts_cart.data() + r0 * 3;
            const double* vc = pts_cart.data() + r1 * 3;
            const double* vd = pts_cart.data() + r2 * 3;
            const double u0 = vc[0] - vb[0], u1 = vc[1] - vb[1], u2 = vc[2] - vb[2];
            const double r_u = std::sqrt(u0 * u0 + u1 * u1 + u2 * u2);
            if (r_u < 1e-12) {
                throw std::invalid_argument("RigidBodyCollinearError: Coincident Z-matrix reference points");
            }
            const double inv_ru = 1.0 / r_u;
            const double e10 = u0 * inv_ru, e11 = u1 * inv_ru, e12 = u2 * inv_ru;
            const double dc0 = vd[0] - vc[0], dc1 = vd[1] - vc[1], dc2 = vd[2] - vc[2];
            const double w0 = e11 * dc2 - e12 * dc1;
            const double w1 = e12 * dc0 - e10 * dc2;
            const double w2 = e10 * dc1 - e11 * dc0;
            const double w_norm = std::sqrt(w0 * w0 + w1 * w1 + w2 * w2);
            if (w_norm < 1e-12) {
                throw std::invalid_argument("RigidBodyCollinearError: Collinear Z-matrix reference points");
            }
            const double inv_wn = 1.0 / w_norm;
            const double e30 = w0 * inv_wn, e31 = w1 * inv_wn, e32 = w2 * inv_wn;
            const double e20 = e31 * e12 - e32 * e11;
            const double e21 = e32 * e10 - e30 * e12;
            const double e22 = e30 * e11 - e31 * e10;
            const double ca = std::cos(a_rad), sa = std::sin(a_rad);
            const double cp = std::cos(p_rad), sp = std::sin(p_rad);
            const double pl0 = cp * e20 - sp * e30;
            const double pl1 = cp * e21 - sp * e31;
            const double pl2 = cp * e22 - sp * e32;
            const double dir0 = ca * e10 + sa * pl0;
            const double dir1 = ca * e11 + sa * pl1;
            const double dir2 = ca * e12 + sa * pl2;
            double* vo = pts_cart.data() + out_pt * 3;
            vo[0] = vb[0] + d_val * dir0;
            vo[1] = vb[1] + d_val * dir1;
            vo[2] = vb[2] + d_val * dir2;
            if (need_jacobian && jac_p > 0) {
                const double* jb = pts_jac.data() + static_cast<std::size_t>(r0) * 3 * jac_p;
                const double* jc = pts_jac.data() + static_cast<std::size_t>(r1) * 3 * jac_p;
                const double* jd = pts_jac.data() + static_cast<std::size_t>(r2) * 3 * jac_p;
                double* jo = pts_jac.data() + static_cast<std::size_t>(out_pt) * 3 * jac_p;
                const double* dg = slot_jac + d_sl * jac_p;
                const double* ag = slot_jac + a_sl * jac_p;
                const double* pg = slot_jac + p_sl * jac_p;
                for (std::size_t k = 0; k < jac_p; ++k) {
                    const double ju0 = jc[0 * jac_p + k] - jb[0 * jac_p + k];
                    const double ju1 = jc[1 * jac_p + k] - jb[1 * jac_p + k];
                    const double ju2 = jc[2 * jac_p + k] - jb[2 * jac_p + k];
                    const double e1_ju = e10 * ju0 + e11 * ju1 + e12 * ju2;
                    const double je10 = (ju0 - e10 * e1_ju) * inv_ru;
                    const double je11 = (ju1 - e11 * e1_ju) * inv_ru;
                    const double je12 = (ju2 - e12 * e1_ju) * inv_ru;
                    const double jdc0 = jd[0 * jac_p + k] - jc[0 * jac_p + k];
                    const double jdc1 = jd[1 * jac_p + k] - jc[1 * jac_p + k];
                    const double jdc2 = jd[2 * jac_p + k] - jc[2 * jac_p + k];
                    const double jw0 = (je11 * dc2 - je12 * dc1) + (e11 * jdc2 - e12 * jdc1);
                    const double jw1 = (je12 * dc0 - je10 * dc2) + (e12 * jdc0 - e10 * jdc2);
                    const double jw2 = (je10 * dc1 - je11 * dc0) + (e10 * jdc1 - e11 * jdc0);
                    const double e3_jw = e30 * jw0 + e31 * jw1 + e32 * jw2;
                    const double je30 = (jw0 - e30 * e3_jw) * inv_wn;
                    const double je31 = (jw1 - e31 * e3_jw) * inv_wn;
                    const double je32 = (jw2 - e32 * e3_jw) * inv_wn;
                    const double je20 = (je31 * e12 - je32 * e11) + (e31 * je12 - e32 * je11);
                    const double je21 = (je32 * e10 - je30 * e12) + (e32 * je10 - e30 * je12);
                    const double je22 = (je30 * e11 - je31 * e10) + (e30 * je11 - e31 * je10);
                    const double j_a = kDeg2Rad * ag[k];
                    const double j_phi = kDeg2Rad * pg[k];
                    const double j_ca = -sa * j_a, j_sa = ca * j_a;
                    const double j_cp = -sp * j_phi, j_sp = cp * j_phi;
                    const double jpl0 = e20 * j_cp + cp * je20 - e30 * j_sp - sp * je30;
                    const double jpl1 = e21 * j_cp + cp * je21 - e31 * j_sp - sp * je31;
                    const double jpl2 = e22 * j_cp + cp * je22 - e32 * j_sp - sp * je32;
                    const double jdir0 = e10 * j_ca + ca * je10 + pl0 * j_sa + sa * jpl0;
                    const double jdir1 = e11 * j_ca + ca * je11 + pl1 * j_sa + sa * jpl1;
                    const double jdir2 = e12 * j_ca + ca * je12 + pl2 * j_sa + sa * jpl2;
                    const double dgk = dg[k];
                    jo[0 * jac_p + k] = jb[0 * jac_p + k] + dir0 * dgk + d_val * jdir0;
                    jo[1 * jac_p + k] = jb[1 * jac_p + k] + dir1 * dgk + d_val * jdir1;
                    jo[2 * jac_p + k] = jb[2 * jac_p + k] + dir2 * dgk + d_val * jdir2;
                }
            }
        } else if (kind == 5) {
            // Rotate: in_fc, ang_slot, qc0..2, qf0..2, tgt_off, tgt_len
            const std::int32_t ang_sl = a[1];
            const std::int32_t qc[3] = {a[2], a[3], a[4]};
            const std::int32_t qf[3] = {a[5], a[6], a[7]};
            const std::int32_t t_off = a[8], t_len = a[9];
            const double ang_deg = slot_vals[ang_sl];
            double q_vec[3];
            eval_vec_slots(a[0], qc, qf, q_vec, j_tmp.data());
            const double q_norm = std::sqrt(q_vec[0] * q_vec[0] + q_vec[1] * q_vec[1] + q_vec[2] * q_vec[2]);
            if (q_norm < 1e-12) {
                if (std::abs(ang_deg) < 1e-15) continue;
                throw std::invalid_argument("RigidBodyError: Zero rotation axis vector in rigid rotate directive");
            }
            const double inv_qn = 1.0 / q_norm;
            const double k0 = q_vec[0] * inv_qn, k1 = q_vec[1] * inv_qn, k2 = q_vec[2] * inv_qn;
            const double th = ang_deg * kDeg2Rad;
            const double ct = std::cos(th), st = std::sin(th), omc = 1.0 - ct;
            if (need_jacobian && jac_p > 0) {
                for (std::size_t col = 0; col < jac_p; ++col) {
                    const double jq0 = j_tmp[0 * jac_p + col];
                    const double jq1 = j_tmp[1 * jac_p + col];
                    const double jq2 = j_tmp[2 * jac_p + col];
                    const double k_jq = k0 * jq0 + k1 * jq1 + k2 * jq2;
                    j_k[0 * jac_p + col] = (jq0 - k0 * k_jq) * inv_qn;
                    j_k[1 * jac_p + col] = (jq1 - k1 * k_jq) * inv_qn;
                    j_k[2 * jac_p + col] = (jq2 - k2 * k_jq) * inv_qn;
                }
            }
            const double* ang_g = (need_jacobian && jac_p > 0) ? (slot_jac + ang_sl * jac_p) : nullptr;
            for (std::int32_t ti = 0; ti < t_len; ++ti) {
                const std::int64_t idx = t_off + ti;
                if (idx < 0 || idx >= n_tgts_tot) throw std::invalid_argument("eval_rigid_body_pipeline_native: tgt out of range");
                const std::int32_t pt = tgt_idx[idx];
                double* vp = pts_cart.data() + pt * 3;
                const double v0 = vp[0], v1 = vp[1], v2 = vp[2];
                const double kxv0 = k1 * v2 - k2 * v1;
                const double kxv1 = k2 * v0 - k0 * v2;
                const double kxv2 = k0 * v1 - k1 * v0;
                const double kd = k0 * v0 + k1 * v1 + k2 * v2;
                vp[0] = v0 * ct + kxv0 * st + k0 * (kd * omc);
                vp[1] = v1 * ct + kxv1 * st + k1 * (kd * omc);
                vp[2] = v2 * ct + kxv2 * st + k2 * (kd * omc);
                if (need_jacobian && jac_p > 0) {
                    double* jp = pts_jac.data() + static_cast<std::size_t>(pt) * 3 * jac_p;
                    for (std::size_t col = 0; col < jac_p; ++col) {
                        const double jv0 = jp[0 * jac_p + col];
                        const double jv1 = jp[1 * jac_p + col];
                        const double jv2 = jp[2 * jac_p + col];
                        const double jk0 = j_k[0 * jac_p + col];
                        const double jk1 = j_k[1 * jac_p + col];
                        const double jk2 = j_k[2 * jac_p + col];
                        const double jkxv0 = (jk1 * v2 - jk2 * v1) + (k1 * jv2 - k2 * jv1);
                        const double jkxv1 = (jk2 * v0 - jk0 * v2) + (k2 * jv0 - k0 * jv2);
                        const double jkxv2 = (jk0 * v1 - jk1 * v0) + (k0 * jv1 - k1 * jv0);
                        const double j_kd = (k0 * jv0 + k1 * jv1 + k2 * jv2) + (v0 * jk0 + v1 * jk1 + v2 * jk2);
                        const double j_th = kDeg2Rad * ang_g[col];
                        const double j_ct = -st * j_th;
                        const double j_st = ct * j_th;
                        const double j_omc = -j_ct;
                        const double t_kd = j_kd * omc + kd * j_omc;
                        jp[0 * jac_p + col] = (jv0 * ct + v0 * j_ct) + (jkxv0 * st + kxv0 * j_st) + (jk0 * (kd * omc) + k0 * t_kd);
                        jp[1 * jac_p + col] = (jv1 * ct + v1 * j_ct) + (jkxv1 * st + kxv1 * j_st) + (jk1 * (kd * omc) + k1 * t_kd);
                        jp[2 * jac_p + col] = (jv2 * ct + v2 * j_ct) + (jkxv2 * st + kxv2 * j_st) + (jk2 * (kd * omc) + k2 * t_kd);
                    }
                }
            }
        } else if (kind == 6) {
            // Translate: in_fc, tc0..2, tf0..2, tgt_off, tgt_len
            const std::int32_t tc[3] = {a[1], a[2], a[3]};
            const std::int32_t tf[3] = {a[4], a[5], a[6]};
            const std::int32_t t_off = a[7], t_len = a[8];
            double dt[3];
            eval_vec_slots(a[0], tc, tf, dt, j_tmp.data());
            for (std::int32_t ti = 0; ti < t_len; ++ti) {
                const std::int64_t idx = t_off + ti;
                if (idx < 0 || idx >= n_tgts_tot) throw std::invalid_argument("eval_rigid_body_pipeline_native: tgt out of range");
                const std::int32_t pt = tgt_idx[idx];
                double* vp = pts_cart.data() + pt * 3;
                vp[0] += dt[0];
                vp[1] += dt[1];
                vp[2] += dt[2];
                if (need_jacobian && jac_p > 0) {
                    double* jp = pts_jac.data() + static_cast<std::size_t>(pt) * 3 * jac_p;
                    for (std::size_t k = 0; k < 3 * jac_p; ++k) jp[k] += j_tmp[k];
                }
            }
        } else {
            throw std::invalid_argument("eval_rigid_body_pipeline_native: unknown op kind");
        }
    }

    auto frac_out = make_numpy_2d<double>(static_cast<std::size_t>(n_bound), 3);
    auto cart_out = make_numpy_2d<double>(static_cast<std::size_t>(n_bound), 3);
    auto jfrac_out = make_numpy_2d<double>(need_jacobian ? static_cast<std::size_t>(3 * n_bound) : 0, jac_p);
    auto jcart_out = make_numpy_2d<double>(need_jacobian ? static_cast<std::size_t>(3 * n_bound) : 0, jac_p);
    double* f_ptr = frac_out.data();
    double* c_ptr = cart_out.data();
    double* jf_ptr = jfrac_out.data();
    double* jc_ptr = jcart_out.data();

    for (std::int64_t bi = 0; bi < n_bound; ++bi) {
        const std::int32_t pt = bound_pts[bi];
        const double* vp = pts_cart.data() + pt * 3;
        c_ptr[bi * 3 + 0] = vp[0];
        c_ptr[bi * 3 + 1] = vp[1];
        c_ptr[bi * 3 + 2] = vp[2];
        const double fx = Linv[0] * vp[0] + Linv[1] * vp[1] + Linv[2] * vp[2];
        const double fy = Linv[3] * vp[0] + Linv[4] * vp[1] + Linv[5] * vp[2];
        const double fz = Linv[6] * vp[0] + Linv[7] * vp[1] + Linv[8] * vp[2];
        f_ptr[bi * 3 + 0] = fx;
        f_ptr[bi * 3 + 1] = fy;
        f_ptr[bi * 3 + 2] = fz;
        if (need_jacobian && jac_p > 0) {
            const double* jp = pts_jac.data() + static_cast<std::size_t>(pt) * 3 * jac_p;
            std::copy_n(jp, 3 * jac_p, jc_ptr + static_cast<std::size_t>(bi) * 3 * jac_p);
            double* jfd = jf_ptr + static_cast<std::size_t>(bi) * 3 * jac_p;
            for (std::size_t k = 0; k < jac_p; ++k) {
                double r0 = jp[0 * jac_p + k];
                double r1 = jp[1 * jac_p + k];
                double r2 = jp[2 * jac_p + k];
                if (has_dl) {
                    r0 -= dL[(0 * 3 + 0) * jac_p + k] * fx + dL[(0 * 3 + 1) * jac_p + k] * fy + dL[(0 * 3 + 2) * jac_p + k] * fz;
                    r1 -= dL[(1 * 3 + 0) * jac_p + k] * fx + dL[(1 * 3 + 1) * jac_p + k] * fy + dL[(1 * 3 + 2) * jac_p + k] * fz;
                    r2 -= dL[(2 * 3 + 0) * jac_p + k] * fx + dL[(2 * 3 + 1) * jac_p + k] * fy + dL[(2 * 3 + 2) * jac_p + k] * fz;
                }
                jfd[0 * jac_p + k] = Linv[0] * r0 + Linv[1] * r1 + Linv[2] * r2;
                jfd[1 * jac_p + k] = Linv[3] * r0 + Linv[4] * r1 + Linv[5] * r2;
                jfd[2 * jac_p + k] = Linv[6] * r0 + Linv[7] * r1 + Linv[8] * r2;
            }
        }
    }

    return std::make_tuple(frac_out, cart_out, jfrac_out, jcart_out);
}

void ai_anti_bump_eval_impl(
    const NbArray2DConst<double>& f1_arr,
    const NbArray1DConst<double>& site_mults,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    std::int64_t n1_lim,
    std::int64_t n2_lim,
    std::int64_t n3_lim,
    bool only_eq_0,
    bool exclude_eq_0,
    bool no_self_interaction,
    bool allow_same_site_diff_cell,
    std::int64_t closest_n,
    double rad_val,
    double ab_wt,
    bool need_forces,
    double& total_out,
    double* g_out,
    double* h_out,
    double* h_full_out
) {
    const std::int64_t n_sites = static_cast<std::int64_t>(f1_arr.shape(0));
    const std::int64_t n_ops = static_cast<std::int64_t>(sg_r.shape(0));
    total_out = 0.0;
    if (n_sites <= 0 || n_ops <= 0 || rad_val <= 0.0) {
        return;
    }

    const double* f_ptr = f1_arr.data();
    const double* mult_ptr = site_mults.data();
    const double* r_ptr = sg_r.data();
    const double* t_ptr = sg_t.data();
    const double* l_ptr = l_mat.data();
    const std::uint8_t* in1_ptr = in_1.data();
    const std::uint8_t* in2_ptr = in_2.data();

    double total = 0.0;
    {
        nb::gil_scoped_release release;
        const double l00 = l_ptr[0], l01 = l_ptr[1], l02 = l_ptr[2];
        const double l10 = l_ptr[3], l11 = l_ptr[4], l12 = l_ptr[5];
        const double l20 = l_ptr[6], l21 = l_ptr[7], l22 = l_ptr[8];
        const double rad_cut2 = (rad_val + 1e-12) * (rad_val + 1e-12);

        const double half_diag_a = std::sqrt(
            (l00*0.5 + l01*0.5 + l02*0.5)*(l00*0.5 + l01*0.5 + l02*0.5)
            + (l10*0.5 + l11*0.5 + l12*0.5)*(l10*0.5 + l11*0.5 + l12*0.5)
            + (l20*0.5 + l21*0.5 + l22*0.5)*(l20*0.5 + l21*0.5 + l22*0.5)
        );
        const double half_diag_b = std::sqrt(
            (-l00*0.5 + l01*0.5 + l02*0.5)*(-l00*0.5 + l01*0.5 + l02*0.5)
            + (-l10*0.5 + l11*0.5 + l12*0.5)*(-l10*0.5 + l11*0.5 + l12*0.5)
            + (-l20*0.5 + l21*0.5 + l22*0.5)*(-l20*0.5 + l21*0.5 + l22*0.5)
        );
        const double half_diag_c = std::sqrt(
            (l00*0.5 - l01*0.5 + l02*0.5)*(l00*0.5 - l01*0.5 + l02*0.5)
            + (l10*0.5 - l11*0.5 + l12*0.5)*(l10*0.5 - l11*0.5 + l12*0.5)
            + (l20*0.5 - l21*0.5 + l22*0.5)*(l20*0.5 - l21*0.5 + l22*0.5)
        );
        const double half_diag_d = std::sqrt(
            (l00*0.5 + l01*0.5 - l02*0.5)*(l00*0.5 + l01*0.5 - l02*0.5)
            + (l10*0.5 + l11*0.5 - l12*0.5)*(l10*0.5 + l11*0.5 - l12*0.5)
            + (l20*0.5 + l21*0.5 - l22*0.5)*(l20*0.5 + l21*0.5 - l22*0.5)
        );
        const double sh_lim_ab = rad_val + std::max({half_diag_a, half_diag_b, half_diag_c, half_diag_d}) + 1e-6;
        const double sh_lim_ab2 = sh_lim_ab * sh_lim_ab;
        struct AiShiftPre {
            std::int64_t s0, s1, s2;
            double sx, sy, sz;
        };
        std::vector<AiShiftPre> valid_ab_shifts;
        valid_ab_shifts.reserve(static_cast<std::size_t>((2 * n1_lim + 1) * (2 * n2_lim + 1) * (2 * n3_lim + 1)));
        for (std::int64_t s0 = -n1_lim; s0 <= n1_lim; ++s0) {
            const double ds0 = static_cast<double>(s0);
            for (std::int64_t s1 = -n2_lim; s1 <= n2_lim; ++s1) {
                const double ds1 = static_cast<double>(s1);
                for (std::int64_t s2 = -n3_lim; s2 <= n3_lim; ++s2) {
                    const double ds2 = static_cast<double>(s2);
                    const double sx = l00 * ds0 + l01 * ds1 + l02 * ds2;
                    const double sy = l10 * ds0 + l11 * ds1 + l12 * ds2;
                    const double sz = l20 * ds0 + l21 * ds1 + l22 * ds2;
                    if (sx * sx + sy * sy + sz * sz <= sh_lim_ab2) {
                        valid_ab_shifts.push_back(AiShiftPre{s0, s1, s2, sx, sy, sz});
                    }
                }
            }
        }

        struct AiNbr {
            double dist;
            std::int64_t j;
            std::int64_t ep;
            std::int64_t sh0;
            std::int64_t sh1;
            std::int64_t sh2;
            double dx;
            double dy;
            double dz;
        };

        const int nthreads = (n_sites >= 4) ? clamp_threads() : 1;
        const std::size_t n_dof = static_cast<std::size_t>(n_sites * 3);
        const bool want_full_hess = (need_forces && h_full_out != nullptr);
        std::vector<double> e_per_site(static_cast<std::size_t>(n_sites), 0.0);
        std::vector<std::vector<double>> g_tls(
            static_cast<std::size_t>(nthreads),
            std::vector<double>(n_dof, 0.0)
        );
        std::vector<std::vector<double>> h_tls(
            static_cast<std::size_t>(nthreads),
            std::vector<double>(n_dof, 0.0)
        );
        std::vector<std::vector<double>> hf_tls;
        if (want_full_hess) {
            hf_tls.assign(static_cast<std::size_t>(nthreads), std::vector<double>(n_dof * n_dof, 0.0));
        }

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
            const int tid = 0;
#endif
            double* gloc = g_tls[static_cast<std::size_t>(tid)].data();
            double* hloc = h_tls[static_cast<std::size_t>(tid)].data();
            double* hfloc = want_full_hess ? hf_tls[static_cast<std::size_t>(tid)].data() : nullptr;
            std::vector<AiNbr> nbrs;
            nbrs.reserve(128);

#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (std::int64_t i = 0; i < n_sites; ++i) {
                if (!in1_ptr[i]) continue;
                const double f10 = f_ptr[i * 3 + 0];
                const double f11 = f_ptr[i * 3 + 1];
                const double f12 = f_ptr[i * 3 + 2];
                nbrs.clear();

                for (std::int64_t j = 0; j < n_sites; ++j) {
                    if (!in2_ptr[j]) continue;
                    if (no_self_interaction && j == i) continue;
                    const double f20 = f_ptr[j * 3 + 0];
                    const double f21 = f_ptr[j * 3 + 1];
                    const double f22 = f_ptr[j * 3 + 2];
                    for (std::int64_t ep = 0; ep < n_ops; ++ep) {
                        if (only_eq_0 && ep != 0) continue;
                        if (exclude_eq_0 && ep == 0) continue;
                        if (j == i && ep == 0 && !allow_same_site_diff_cell) continue;
                        const double* rm = r_ptr + ep * 9;
                        const double* tv = t_ptr + ep * 3;
                        const double f2ep0 = rm[0] * f20 + rm[1] * f21 + rm[2] * f22 + tv[0];
                        const double f2ep1 = rm[3] * f20 + rm[4] * f21 + rm[5] * f22 + tv[1];
                        const double f2ep2 = rm[6] * f20 + rm[7] * f21 + rm[8] * f22 + tv[2];
                        const double b0 = std::round(f10 - f2ep0);
                        const double b1 = std::round(f11 - f2ep1);
                        const double b2 = std::round(f12 - f2ep2);
                        const double base_df0 = f2ep0 + b0 - f10;
                        const double base_df1 = f2ep1 + b1 - f11;
                        const double base_df2 = f2ep2 + b2 - f12;
                        const double base_dx = l00 * base_df0 + l01 * base_df1 + l02 * base_df2;
                        const double base_dy = l10 * base_df0 + l11 * base_df1 + l12 * base_df2;
                        const double base_dz = l20 * base_df0 + l21 * base_df1 + l22 * base_df2;
                        const std::int64_t bi0 = static_cast<std::int64_t>(std::llround(b0));
                        const std::int64_t bi1 = static_cast<std::int64_t>(std::llround(b1));
                        const std::int64_t bi2 = static_cast<std::int64_t>(std::llround(b2));
                        const bool check_zero_sh = (j == i && ep == 0);

                        for (const AiShiftPre& sh_p : valid_ab_shifts) {
                            const std::int64_t sh0 = sh_p.s0 + bi0;
                            const std::int64_t sh1 = sh_p.s1 + bi1;
                            const std::int64_t sh2 = sh_p.s2 + bi2;
                            if (check_zero_sh && sh0 == 0 && sh1 == 0 && sh2 == 0) continue;
                            const double dx = base_dx + sh_p.sx;
                            const double dy = base_dy + sh_p.sy;
                            const double dz = base_dz + sh_p.sz;
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > 0.0 && d2 <= rad_cut2) {
                                nbrs.push_back(AiNbr{std::sqrt(d2), j, ep, sh0, sh1, sh2, dx, dy, dz});
                            }
                        }
                    }
                }
                if (nbrs.empty()) continue;
                std::sort(nbrs.begin(), nbrs.end(), [](const AiNbr& a, const AiNbr& b) {
                    if (a.dist != b.dist) return a.dist < b.dist;
                    if (a.j != b.j) return a.j < b.j;
                    if (a.ep != b.ep) return a.ep < b.ep;
                    if (a.sh0 != b.sh0) return a.sh0 < b.sh0;
                    if (a.sh1 != b.sh1) return a.sh1 < b.sh1;
                    return a.sh2 < b.sh2;
                });
                const std::size_t n_use = (closest_n >= 0)
                    ? std::min<std::size_t>(nbrs.size(), static_cast<std::size_t>(closest_n))
                    : nbrs.size();
                const double mult_i = mult_ptr[i];
                double site_sum = 0.0;
                for (std::size_t k = 0; k < n_use; ++k) {
                    const AiNbr& nb = nbrs[k];
                    if (nb.dist >= rad_val) continue;
                    const double diff = nb.dist - rad_val;
                    site_sum += ab_wt * diff * diff;
                    if (need_forces && nb.dist > 1e-14) {
                        const double scale_g = mult_i * (2.0 * ab_wt * diff) / nb.dist;
                        const double gcx = scale_g * nb.dx;
                        const double gcy = scale_g * nb.dy;
                        const double gcz = scale_g * nb.dz;
                        const double gf0 = l00 * gcx + l10 * gcy + l20 * gcz;
                        const double gf1 = l01 * gcx + l11 * gcy + l21 * gcz;
                        const double gf2 = l02 * gcx + l12 * gcy + l22 * gcz;
                        gloc[i * 3 + 0] -= gf0;
                        gloc[i * 3 + 1] -= gf1;
                        gloc[i * 3 + 2] -= gf2;

                        const double* rm = r_ptr + nb.ep * 9;
                        const double rtf0 = rm[0] * gf0 + rm[3] * gf1 + rm[6] * gf2;
                        const double rtf1 = rm[1] * gf0 + rm[4] * gf1 + rm[7] * gf2;
                        const double rtf2 = rm[2] * gf0 + rm[5] * gf1 + rm[8] * gf2;
                        gloc[nb.j * 3 + 0] += rtf0;
                        gloc[nb.j * 3 + 1] += rtf1;
                        gloc[nb.j * 3 + 2] += rtf2;

                        const double u_x = nb.dx / nb.dist, u_y = nb.dy / nb.dist, u_z = nb.dz / nb.dist;
                        const double ddf0 = l00 * u_x + l10 * u_y + l20 * u_z;
                        const double ddf1 = l01 * u_x + l11 * u_y + l21 * u_z;
                        const double ddf2 = l02 * u_x + l12 * u_y + l22 * u_z;
                        const double h_pref = mult_i * 2.0 * ab_wt;
                        if (nb.j == i) {
                            const double j0 = (rm[0] * ddf0 + rm[3] * ddf1 + rm[6] * ddf2) - ddf0;
                            const double j1 = (rm[1] * ddf0 + rm[4] * ddf1 + rm[7] * ddf2) - ddf1;
                            const double j2 = (rm[2] * ddf0 + rm[5] * ddf1 + rm[8] * ddf2) - ddf2;
                            hloc[i * 3 + 0] += h_pref * j0 * j0;
                            hloc[i * 3 + 1] += h_pref * j1 * j1;
                            hloc[i * 3 + 2] += h_pref * j2 * j2;
                        } else {
                            hloc[i * 3 + 0] += h_pref * ddf0 * ddf0;
                            hloc[i * 3 + 1] += h_pref * ddf1 * ddf1;
                            hloc[i * 3 + 2] += h_pref * ddf2 * ddf2;
                            const double j0 = rm[0] * ddf0 + rm[3] * ddf1 + rm[6] * ddf2;
                            const double j1 = rm[1] * ddf0 + rm[4] * ddf1 + rm[7] * ddf2;
                            const double j2 = rm[2] * ddf0 + rm[5] * ddf1 + rm[8] * ddf2;
                            hloc[nb.j * 3 + 0] += h_pref * j0 * j0;
                            hloc[nb.j * 3 + 1] += h_pref * j1 * j1;
                            hloc[nb.j * 3 + 2] += h_pref * j2 * j2;
                        }
                        if (want_full_hess) {
                            const double c2 = rad_val / nb.dist;
                            const double c1 = 1.0 - c2;
                            const double m00 = c1 + c2 * u_x * u_x, m01 = c2 * u_x * u_y, m02 = c2 * u_x * u_z;
                            const double m11 = c1 + c2 * u_y * u_y, m12 = c2 * u_y * u_z, m22 = c1 + c2 * u_z * u_z;
                            // LR = L * R
                            const double lr[9] = {
                                l00*rm[0] + l01*rm[3] + l02*rm[6], l00*rm[1] + l01*rm[4] + l02*rm[7], l00*rm[2] + l01*rm[5] + l02*rm[8],
                                l10*rm[0] + l11*rm[3] + l12*rm[6], l10*rm[1] + l11*rm[4] + l12*rm[7], l10*rm[2] + l11*rm[5] + l12*rm[8],
                                l20*rm[0] + l21*rm[3] + l22*rm[6], l20*rm[1] + l21*rm[4] + l22*rm[7], l20*rm[2] + l21*rm[5] + l22*rm[8]
                            };
                            if (nb.j == i) {
                                const double jd[9] = {
                                    lr[0] - l00, lr[1] - l01, lr[2] - l02,
                                    lr[3] - l10, lr[4] - l11, lr[5] - l12,
                                    lr[6] - l20, lr[7] - l21, lr[8] - l22
                                };
                                const std::size_t ri = static_cast<std::size_t>(i * 3);
                                for (int a = 0; a < 3; ++a) {
                                    const double ma0 = m00 * jd[a] + m01 * jd[3 + a] + m02 * jd[6 + a];
                                    const double ma1 = m01 * jd[a] + m11 * jd[3 + a] + m12 * jd[6 + a];
                                    const double ma2 = m02 * jd[a] + m12 * jd[3 + a] + m22 * jd[6 + a];
                                    for (int b = 0; b < 3; ++b) {
                                        hfloc[(ri + static_cast<std::size_t>(a)) * n_dof + (ri + static_cast<std::size_t>(b))] +=
                                            h_pref * (jd[b] * ma0 + jd[3 + b] * ma1 + jd[6 + b] * ma2);
                                    }
                                }
                            } else {
                                const std::size_t ri = static_cast<std::size_t>(i * 3);
                                const std::size_t rj = static_cast<std::size_t>(nb.j * 3);
                                const double l_arr[9] = {l00, l01, l02, l10, l11, l12, l20, l21, l22};
                                double m_li[9], m_lr[9];
                                for (int a = 0; a < 3; ++a) {
                                    m_li[a]     = -(m00 * l_arr[a] + m01 * l_arr[3 + a] + m02 * l_arr[6 + a]);
                                    m_li[3 + a] = -(m01 * l_arr[a] + m11 * l_arr[3 + a] + m12 * l_arr[6 + a]);
                                    m_li[6 + a] = -(m02 * l_arr[a] + m12 * l_arr[3 + a] + m22 * l_arr[6 + a]);
                                    m_lr[a]     =  (m00 * lr[a]    + m01 * lr[3 + a]    + m02 * lr[6 + a]);
                                    m_lr[3 + a] =  (m01 * lr[a]    + m11 * lr[3 + a]    + m12 * lr[6 + a]);
                                    m_lr[6 + a] =  (m02 * lr[a]    + m12 * lr[3 + a]    + m22 * lr[6 + a]);
                                }
                                for (int a = 0; a < 3; ++a) {
                                    for (int b = 0; b < 3; ++b) {
                                        const double hii = h_pref * (-l_arr[a] * m_li[b] - l_arr[3 + a] * m_li[3 + b] - l_arr[6 + a] * m_li[6 + b]);
                                        const double hjj = h_pref * (lr[a] * m_lr[b] + lr[3 + a] * m_lr[3 + b] + lr[6 + a] * m_lr[6 + b]);
                                        const double hij = h_pref * (-l_arr[a] * m_lr[b] - l_arr[3 + a] * m_lr[3 + b] - l_arr[6 + a] * m_lr[6 + b]);
                                        hfloc[(ri + static_cast<std::size_t>(a)) * n_dof + (ri + static_cast<std::size_t>(b))] += hii;
                                        hfloc[(rj + static_cast<std::size_t>(a)) * n_dof + (rj + static_cast<std::size_t>(b))] += hjj;
                                        hfloc[(ri + static_cast<std::size_t>(a)) * n_dof + (rj + static_cast<std::size_t>(b))] += hij;
                                        hfloc[(rj + static_cast<std::size_t>(b)) * n_dof + (ri + static_cast<std::size_t>(a))] += hij;
                                    }
                                }
                            }
                        }
                    }
                }
                e_per_site[static_cast<std::size_t>(i)] = mult_i * site_sum;
            }
        }

        for (std::int64_t i = 0; i < n_sites; ++i) {
            total += e_per_site[static_cast<std::size_t>(i)];
        }
        if (need_forces) {
            for (int t = 0; t < nthreads; ++t) {
                const double* gl = g_tls[static_cast<std::size_t>(t)].data();
                const double* hl = h_tls[static_cast<std::size_t>(t)].data();
                for (std::size_t idx = 0; idx < n_dof; ++idx) {
                    g_out[idx] += gl[idx];
                    h_out[idx] += hl[idx];
                }
                if (want_full_hess) {
                    const double* hfl = hf_tls[static_cast<std::size_t>(t)].data();
                    for (std::size_t idx = 0; idx < n_dof * n_dof; ++idx) {
                        h_full_out[idx] += hfl[idx];
                    }
                }
            }
        }
    }
    total_out = total;
}

std::tuple<
    double,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>
> ai_anti_bump_eval_native(
    const NbArray2DConst<double>& f1_arr,
    const NbArray1DConst<double>& site_mults,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    std::int64_t n1_lim,
    std::int64_t n2_lim,
    std::int64_t n3_lim,
    bool only_eq_0,
    bool exclude_eq_0,
    bool no_self_interaction,
    bool allow_same_site_diff_cell,
    std::int64_t closest_n,
    double rad_val,
    double ab_wt,
    bool need_forces
) {
    check_ptr_2d(f1_arr, "f1_arr");
    check_ptr_1d(site_mults, "site_mults");
    check_ptr_3d(sg_r, "sg_r");
    check_ptr_2d(sg_t, "sg_t");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_1d(in_1, "in_1");
    check_ptr_1d(in_2, "in_2");

    const std::int64_t n_sites = static_cast<std::int64_t>(f1_arr.shape(0));
    const std::int64_t n_ops = static_cast<std::int64_t>(sg_r.shape(0));
    if (f1_arr.shape(1) != 3 ||
        static_cast<std::int64_t>(site_mults.shape(0)) != n_sites ||
        sg_r.shape(1) != 3 || sg_r.shape(2) != 3 ||
        static_cast<std::int64_t>(sg_t.shape(0)) != n_ops || sg_t.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        static_cast<std::int64_t>(in_1.shape(0)) != n_sites ||
        static_cast<std::int64_t>(in_2.shape(0)) != n_sites) {
        throw std::invalid_argument("ai_anti_bump_eval_native: shape mismatch");
    }

    auto grad_frac = make_numpy_2d<double>(static_cast<std::size_t>(std::max<std::int64_t>(0, n_sites)), 3);
    auto hess_frac = make_numpy_2d<double>(static_cast<std::size_t>(std::max<std::int64_t>(0, n_sites)), 3);
    double total = 0.0;
    ai_anti_bump_eval_impl(
        f1_arr, site_mults, sg_r, sg_t, l_mat, in_1, in_2,
        n1_lim, n2_lim, n3_lim, only_eq_0, exclude_eq_0, no_self_interaction,
        allow_same_site_diff_cell, closest_n, rad_val, ab_wt, need_forces,
        total, grad_frac.data(), hess_frac.data(), nullptr
    );
    return std::make_tuple(total, grad_frac, hess_frac);
}

std::tuple<
    double,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>,
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>
> ai_anti_bump_eval_hess_native(
    const NbArray2DConst<double>& f1_arr,
    const NbArray1DConst<double>& site_mults,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    std::int64_t n1_lim,
    std::int64_t n2_lim,
    std::int64_t n3_lim,
    bool only_eq_0,
    bool exclude_eq_0,
    bool no_self_interaction,
    bool allow_same_site_diff_cell,
    std::int64_t closest_n,
    double rad_val,
    double ab_wt,
    bool need_forces
) {
    check_ptr_2d(f1_arr, "f1_arr");
    check_ptr_1d(site_mults, "site_mults");
    check_ptr_3d(sg_r, "sg_r");
    check_ptr_2d(sg_t, "sg_t");
    check_ptr_2d(l_mat, "l_mat");
    check_ptr_1d(in_1, "in_1");
    check_ptr_1d(in_2, "in_2");

    const std::int64_t n_sites = static_cast<std::int64_t>(f1_arr.shape(0));
    const std::int64_t n_ops = static_cast<std::int64_t>(sg_r.shape(0));
    if (f1_arr.shape(1) != 3 ||
        static_cast<std::int64_t>(site_mults.shape(0)) != n_sites ||
        sg_r.shape(1) != 3 || sg_r.shape(2) != 3 ||
        static_cast<std::int64_t>(sg_t.shape(0)) != n_ops || sg_t.shape(1) != 3 ||
        l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        static_cast<std::int64_t>(in_1.shape(0)) != n_sites ||
        static_cast<std::int64_t>(in_2.shape(0)) != n_sites) {
        throw std::invalid_argument("ai_anti_bump_eval_hess_native: shape mismatch");
    }

    const std::size_t n_s = static_cast<std::size_t>(std::max<std::int64_t>(0, n_sites));
    auto grad_frac = make_numpy_2d<double>(n_s, 3);
    auto hess_frac = make_numpy_2d<double>(n_s, 3);
    auto hess_full = make_numpy_2d<double>(n_s * 3, n_s * 3);
    double total = 0.0;
    ai_anti_bump_eval_impl(
        f1_arr, site_mults, sg_r, sg_t, l_mat, in_1, in_2,
        n1_lim, n2_lim, n3_lim, only_eq_0, exclude_eq_0, no_self_interaction,
        allow_same_site_diff_cell, closest_n, rad_val, ab_wt, need_forces,
        total, grad_frac.data(), hess_frac.data(), hess_full.data()
    );
    return std::make_tuple(total, grad_frac, hess_frac, hess_full);
}

inline double compute_sites_flatten_pts(const double* pts, std::size_t n, double tol) noexcept {
    if (n < 3) return 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cx += pts[i * 3 + 0]; cy += pts[i * 3 + 1]; cz += pts[i * 3 + 2];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    cx *= inv_n; cy *= inv_n; cz *= inv_n;
    std::array<double, 96> stack_u;
    std::vector<double> heap_u;
    double* u = stack_u.data();
    if (n * 3 > stack_u.size()) {
        heap_u.resize(n * 3);
        u = heap_u.data();
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = pts[i * 3 + 0] - cx;
        const double dy = pts[i * 3 + 1] - cy;
        const double dz = pts[i * 3 + 2] - cz;
        const double nm = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (nm > 1e-14) {
            const double inv_nm = 1.0 / nm;
            u[i * 3 + 0] = dx * inv_nm; u[i * 3 + 1] = dy * inv_nm; u[i * 3 + 2] = dz * inv_nm;
        } else {
            u[i * 3 + 0] = 0.0; u[i * 3 + 1] = 0.0; u[i * 3 + 2] = 0.0;
        }
    }
    const double t_val = (tol > 0.0) ? tol : 0.0;
    double total_ex2 = 0.0;
    for (std::size_t i = 0; i + 2 < n; ++i) {
        const double uix = u[i * 3 + 0], uiy = u[i * 3 + 1], uiz = u[i * 3 + 2];
        for (std::size_t j = i + 1; j + 1 < n; ++j) {
            const double ujx = u[j * 3 + 0], ujy = u[j * 3 + 1], ujz = u[j * 3 + 2];
            const double crx = uiy * ujz - uiz * ujy;
            const double cry = uiz * ujx - uix * ujz;
            const double crz = uix * ujy - uiy * ujx;
            for (std::size_t k = j + 1; k < n; ++k) {
                const double vol = std::abs(crx * u[k * 3 + 0] + cry * u[k * 3 + 1] + crz * u[k * 3 + 2]);
                const double ex = vol - t_val;
                if (ex > 0.0) total_ex2 += ex * ex;
            }
        }
    }
    return (6.0 / static_cast<double>(n * (n - 1) * (n - 2))) * total_ex2;
}

nb::tuple ai_eval_p1_with_fd_native(
    const NbArray2DConst<double>& f1_arr,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<double>& site_mults,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    const NbArray1DConst<std::int64_t>& site_rank,
    bool no_self_interaction,
    std::int64_t closest_n,
    std::int64_t from_n,
    std::int64_t to_n,
    std::int64_t min_needed,
    double rad_val,
    const VmProgram& prog,
    const NbArray1DConst<double>& bp_arr,
    const NbArray1DConst<double>& rs_base_arr,
    std::int32_t r_sl,
    std::int32_t ri_sl,
    std::int32_t rcm_sl,
    const NbArray1DConst<std::int32_t>& cb_codes_arr,
    const NbArray2DConst<std::int64_t>& active_axes_arr,
    double h_fd
) {
    const std::size_t n_sites = f1_arr.shape(0);
    const std::size_t k_axes = active_axes_arr.shape(0);
    if (f1_arr.shape(1) != 3 || l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        site_mults.shape(0) != n_sites || in_1.shape(0) != n_sites || in_2.shape(0) != n_sites ||
        site_rank.shape(0) != n_sites ||
        static_cast<int>(bp_arr.shape(0)) < prog.n_base_prms ||
        static_cast<int>(rs_base_arr.shape(0)) < prog.n_res_scalars ||
        static_cast<int>(cb_codes_arr.shape(0)) < prog.n_cbs ||
        (k_axes > 0 && active_axes_arr.shape(1) != 2)) {
        throw std::invalid_argument("ai_eval_p1_with_fd_native shape mismatch");
    }
    auto g_out = make_numpy_1d<double>(k_axes);
    auto h_out = make_numpy_1d<double>(k_axes);
    if (n_sites == 0) {
        return nb::make_tuple(true, 0.0, g_out, h_out);
    }

    const double* f_ptr = f1_arr.data();
    const double* l_ptr = l_mat.data();
    const double* mult_ptr = site_mults.data();
    const std::uint8_t* in1_ptr = in_1.data();
    const std::uint8_t* in2_ptr = in_2.data();
    const std::int64_t* rank_ptr = site_rank.data();
    const double* bp_ptr = bp_arr.data();
    const double* rs_ptr = rs_base_arr.data();
    const std::int32_t* cb_codes = cb_codes_arr.data();
    const std::int64_t* ax_ptr = active_axes_arr.data();
    double* gp_out = g_out.data();
    double* hp_out = h_out.data();

    const std::size_t n_evals = 1 + 2 * k_axes;
    std::vector<double> eval_vals(n_evals, 0.0);
    std::atomic<int> all_ok{1};

    {
        nb::gil_scoped_release release;
        const double l00 = l_ptr[0], l01 = l_ptr[1], l02 = l_ptr[2];
        const double l10 = l_ptr[3], l11 = l_ptr[4], l12 = l_ptr[5];
        const double l20 = l_ptr[6], l21 = l_ptr[7], l22 = l_ptr[8];
        const std::size_t k_take_base = static_cast<std::size_t>(std::max<std::int64_t>(
            min_needed + 4, (closest_n >= 0 ? closest_n : 0) + 2
        ));
        constexpr double kRadToDeg = 57.2957795130823208768;

        struct P1Nbr {
            double dist;
            std::int64_t rank_j;
            std::int64_t j;
            std::int64_t sh0, sh1, sh2;
            double dx, dy, dz;
            double px, py, pz;
        };

        auto eval_one = [&](const double* fm, VmWorkspace<double>& ws, std::vector<double>& rs_loc,
                            std::vector<P1Nbr>& nbrs, std::vector<double>& pts_buf, double& tot_out) -> bool {
            tot_out = 0.0;
            for (std::size_t i = 0; i < n_sites; ++i) {
                if (!in1_ptr[i]) continue;
                const double f10 = fm[i * 3 + 0], f11 = fm[i * 3 + 1], f12 = fm[i * 3 + 2];
                const double r1x = l00 * f10 + l01 * f11 + l02 * f12;
                const double r1y = l10 * f10 + l11 * f11 + l12 * f12;
                const double r1z = l20 * f10 + l21 * f11 + l22 * f12;
                nbrs.clear();
                for (std::size_t j = 0; j < n_sites; ++j) {
                    if (!in2_ptr[j]) continue;
                    if (no_self_interaction && j == i) continue;
                    const double f20 = fm[j * 3 + 0], f21 = fm[j * 3 + 1], f22 = fm[j * 3 + 2];
                    const double b0 = std::round(f10 - f20);
                    const double b1 = std::round(f11 - f21);
                    const double b2 = std::round(f12 - f22);
                    const std::int64_t bi0 = static_cast<std::int64_t>(std::llround(b0));
                    const std::int64_t bi1 = static_cast<std::int64_t>(std::llround(b1));
                    const std::int64_t bi2 = static_cast<std::int64_t>(std::llround(b2));
                    const double base_df0 = f20 + b0 - f10;
                    const double base_df1 = f21 + b1 - f11;
                    const double base_df2 = f22 + b2 - f12;
                    for (std::int64_t s0 = -1; s0 <= 1; ++s0) {
                        const double df0 = base_df0 + static_cast<double>(s0);
                        for (std::int64_t s1 = -1; s1 <= 1; ++s1) {
                            const double df1 = base_df1 + static_cast<double>(s1);
                            for (std::int64_t s2 = -1; s2 <= 1; ++s2) {
                                const std::int64_t sh0 = bi0 + s0, sh1 = bi1 + s1, sh2 = bi2 + s2;
                                if (j == i && sh0 == 0 && sh1 == 0 && sh2 == 0) continue;
                                const double df2 = base_df2 + static_cast<double>(s2);
                                const double dx = l00 * df0 + l01 * df1 + l02 * df2;
                                const double dy = l10 * df0 + l11 * df1 + l12 * df2;
                                const double dz = l20 * df0 + l21 * df1 + l22 * df2;
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 > 1e-12) {
                                    nbrs.push_back(P1Nbr{
                                        std::sqrt(d2), rank_ptr[j], static_cast<std::int64_t>(j),
                                        sh0, sh1, sh2, dx, dy, dz, r1x + dx, r1y + dy, r1z + dz
                                    });
                                }
                            }
                        }
                    }
                }
                if (static_cast<std::int64_t>(nbrs.size()) < min_needed) return false;
                auto cmp_nbr = [](const P1Nbr& a, const P1Nbr& b) {
                    if (a.dist != b.dist) return a.dist < b.dist;
                    if (a.rank_j != b.rank_j) return a.rank_j < b.rank_j;
                    if (a.sh0 != b.sh0) return a.sh0 < b.sh0;
                    if (a.sh1 != b.sh1) return a.sh1 < b.sh1;
                    return a.sh2 < b.sh2;
                };
                const std::size_t n_pre = std::min(nbrs.size(), k_take_base);
                if (n_pre < nbrs.size()) {
                    std::partial_sort(nbrs.begin(), nbrs.begin() + static_cast<std::ptrdiff_t>(n_pre), nbrs.end(), cmp_nbr);
                    nbrs.resize(n_pre);
                } else {
                    std::sort(nbrs.begin(), nbrs.end(), cmp_nbr);
                }
                std::size_t beg_idx = 0;
                std::size_t end_idx = (closest_n >= 0) ? std::min<std::size_t>(nbrs.size(), static_cast<std::size_t>(closest_n)) : nbrs.size();
                if (from_n >= 0 || to_n >= 0) {
                    const std::size_t i0 = static_cast<std::size_t>(std::max<std::int64_t>(0, from_n >= 0 ? from_n : 0));
                    const std::size_t i1 = (to_n >= 0) ? std::min<std::size_t>(end_idx, static_cast<std::size_t>(to_n + 1)) : end_idx;
                    beg_idx = std::min(i0, end_idx);
                    end_idx = std::max(beg_idx, i1);
                }
                if (end_idx <= beg_idx) continue;
                const std::size_t n_use = end_idx - beg_idx;
                double sx = 0.0, sy = 0.0, sz = 0.0;
                pts_buf.resize((n_use + 1) * 3);
                pts_buf[0] = r1x; pts_buf[1] = r1y; pts_buf[2] = r1z;
                for (std::size_t q = 0; q < n_use; ++q) {
                    const P1Nbr& nb = nbrs[beg_idx + q];
                    sx += nb.dx; sy += nb.dy; sz += nb.dz;
                    pts_buf[(q + 1) * 3 + 0] = nb.px;
                    pts_buf[(q + 1) * 3 + 1] = nb.py;
                    pts_buf[(q + 1) * 3 + 2] = nb.pz;
                }
                const double rcm_v = std::sqrt(sx * sx + sy * sy + sz * sz) / static_cast<double>(n_use + 1);
                if (rcm_sl >= 0) rs_loc[static_cast<std::size_t>(rcm_sl)] = rcm_v;

                const P1Nbr* use_ptr = nbrs.data() + beg_idx;
                auto cb_invoker = [&](int cb_idx, int n_args, const double* args, double& out_cb) -> bool {
                    (void)n_args;
                    const std::int32_t code = cb_codes[cb_idx];
                    if (code == 0) {
                        const std::int64_t ii = static_cast<std::int64_t>(args[0]);
                        out_cb = (ii >= 0 && static_cast<std::size_t>(ii) < n_use) ? use_ptr[static_cast<std::size_t>(ii)].dist : 0.0;
                        return true;
                    } else if (code == 1 || code == 2) {
                        const std::int64_t i1 = static_cast<std::int64_t>(args[0]);
                        const std::int64_t i2 = static_cast<std::int64_t>(args[1]);
                        if (i1 < 0 || i2 < 0 || static_cast<std::size_t>(i1) >= n_use || static_cast<std::size_t>(i2) >= n_use) {
                            out_cb = (code == 1) ? 90.0 : 0.0;
                            return true;
                        }
                        const P1Nbr& v1 = use_ptr[static_cast<std::size_t>(i1)];
                        const P1Nbr& v2 = use_ptr[static_cast<std::size_t>(i2)];
                        const double n1 = std::sqrt(v1.dx*v1.dx + v1.dy*v1.dy + v1.dz*v1.dz);
                        const double n2 = std::sqrt(v2.dx*v2.dx + v2.dy*v2.dy + v2.dz*v2.dz);
                        double ca = 0.0;
                        if (n1 >= 1e-14 && n2 >= 1e-14) {
                            ca = std::clamp((v1.dx*v2.dx + v1.dy*v2.dy + v1.dz*v2.dz) / (n1 * n2), -1.0, 1.0);
                        }
                        out_cb = (code == 1) ? (std::acos(ca) * kRadToDeg) : ca;
                        return true;
                    } else if (code == 3) {
                        out_cb = (n_use + 1 < 4) ? 0.0 : compute_sites_flatten_pts(pts_buf.data(), n_use + 1, args[0]);
                        return true;
                    } else if (code == 4) {
                        out_cb = (rad_val >= 0.0) ? rad_val : 0.0;
                        return true;
                    } else if (code == 5) {
                        out_cb = no_self_interaction ? 1.0 : 0.0;
                        return true;
                    } else if (code == 6) {
                        out_cb = 1.0;
                        return true;
                    }
                    return false;
                };

                double ssum = 0.0;
                for (std::size_t ri = 0; ri < n_use; ++ri) {
                    if (r_sl >= 0) rs_loc[static_cast<std::size_t>(r_sl)] = use_ptr[ri].dist;
                    if (ri_sl >= 0) rs_loc[static_cast<std::size_t>(ri_sl)] = static_cast<double>(ri);
                    double val_e = 0.0;
                    if (!eval_program_single<double>(
                            prog, bp_ptr, -1, rs_loc.data(), nullptr, 0, 0, cb_invoker, ws, val_e
                        ) || !std::isfinite(val_e)) {
                        return false;
                    }
                    ssum += val_e;
                }
                tot_out += mult_ptr[i] * ssum;
            }
            return true;
        };

#ifdef _OPENMP
        const int nthreads = (n_evals >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if (n_evals >= 4 && nthreads > 1)
#endif
        {
            VmWorkspace<double> ws;
            std::vector<double> fm(f_ptr, f_ptr + n_sites * 3);
            std::vector<double> rs_loc(rs_ptr, rs_ptr + rs_base_arr.shape(0));
            std::vector<P1Nbr> nbrs;
            nbrs.reserve(128);
            std::vector<double> pts_buf;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t ev_s = 0; ev_s < static_cast<std::ptrdiff_t>(n_evals); ++ev_s) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                const std::size_t ev = static_cast<std::size_t>(ev_s);
                std::size_t mod_idx = 0;
                double orig_v = 0.0;
                if (ev > 0) {
                    const std::size_t ax_i = (ev - 1) >> 1;
                    const std::int64_t si = ax_ptr[ax_i * 2 + 0];
                    const std::int64_t ax = ax_ptr[ax_i * 2 + 1];
                    mod_idx = static_cast<std::size_t>(si) * 3 + static_cast<std::size_t>(ax);
                    orig_v = fm[mod_idx];
                    fm[mod_idx] = orig_v + (((ev - 1) & 1) == 0 ? h_fd : -h_fd);
                }
                double v_res = 0.0;
                if (!eval_one(fm.data(), ws, rs_loc, nbrs, pts_buf, v_res)) {
                    all_ok.store(0, std::memory_order_relaxed);
                } else {
                    eval_vals[ev] = v_res;
                }
                if (ev > 0) {
                    fm[mod_idx] = orig_v;
                }
            }
        }
    }

    if (!all_ok.load(std::memory_order_relaxed)) {
        return nb::make_tuple(false, 0.0, g_out, h_out);
    }
    const double v0 = eval_vals[0];
    const double inv_2h = 0.5 / h_fd;
    const double inv_h2 = 1.0 / (h_fd * h_fd);
    for (std::size_t k = 0; k < k_axes; ++k) {
        const double vp = eval_vals[1 + 2 * k];
        const double vm = eval_vals[2 + 2 * k];
        gp_out[k] = (vp - vm) * inv_2h;
        const double d2 = (vp - 2.0 * v0 + vm) * inv_h2;
        hp_out[k] = (d2 > 0.0) ? d2 : 0.0;
    }
    return nb::make_tuple(true, v0, g_out, h_out);
}

nb::tuple ai_eval_sg_with_fd_native(
    const NbArray2DConst<double>& f1_arr,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<double>& site_mults,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    const NbArray1DConst<std::int64_t>& site_rank,
    bool only_eq_0,
    bool exclude_eq_0,
    bool no_self_interaction,
    std::int64_t closest_n,
    std::int64_t from_n,
    std::int64_t to_n,
    std::int64_t min_needed,
    double rad_val,
    std::int64_t n1_lim,
    std::int64_t n2_lim,
    std::int64_t n3_lim,
    const VmProgram& prog,
    const NbArray1DConst<double>& bp_arr,
    const NbArray1DConst<double>& rs_base_arr,
    std::int32_t r_sl,
    std::int32_t ri_sl,
    std::int32_t rcm_sl,
    const NbArray1DConst<std::int32_t>& cb_codes_arr,
    const NbArray2DConst<std::int64_t>& active_axes_arr,
    double h_fd
) {
    const std::size_t n_sites = f1_arr.shape(0);
    const std::size_t n_ops = sg_r.shape(0);
    const std::size_t k_axes = active_axes_arr.shape(0);
    if (f1_arr.shape(1) != 3 || l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        sg_r.shape(1) != 3 || sg_r.shape(2) != 3 ||
        sg_t.shape(0) != n_ops || sg_t.shape(1) != 3 ||
        site_mults.shape(0) != n_sites || in_1.shape(0) != n_sites || in_2.shape(0) != n_sites ||
        site_rank.shape(0) != n_sites ||
        static_cast<int>(bp_arr.shape(0)) < prog.n_base_prms ||
        static_cast<int>(rs_base_arr.shape(0)) < prog.n_res_scalars ||
        static_cast<int>(cb_codes_arr.shape(0)) < prog.n_cbs ||
        (k_axes > 0 && active_axes_arr.shape(1) != 2)) {
        throw std::invalid_argument("ai_eval_sg_with_fd_native shape mismatch");
    }
    auto g_out = make_numpy_1d<double>(k_axes);
    auto h_out = make_numpy_1d<double>(k_axes);
    if (n_sites == 0 || n_ops == 0) {
        return nb::make_tuple(true, 0.0, g_out, h_out);
    }

    const double* f_ptr = f1_arr.data();
    const double* l_ptr = l_mat.data();
    const double* mult_ptr = site_mults.data();
    const double* r_ptr = sg_r.data();
    const double* t_ptr = sg_t.data();
    const std::uint8_t* in1_ptr = in_1.data();
    const std::uint8_t* in2_ptr = in_2.data();
    const std::int64_t* rank_ptr = site_rank.data();
    const double* bp_ptr = bp_arr.data();
    const double* rs_ptr = rs_base_arr.data();
    const std::int32_t* cb_codes = cb_codes_arr.data();
    const std::int64_t* ax_ptr = active_axes_arr.data();
    double* gp_out = g_out.data();
    double* hp_out = h_out.data();

    std::vector<std::size_t> active_ops;
    active_ops.reserve(n_ops);
    for (std::size_t ep = 0; ep < n_ops; ++ep) {
        if (only_eq_0 && ep != 0) continue;
        if (exclude_eq_0 && ep == 0) continue;
        active_ops.push_back(ep);
    }
    if (active_ops.empty()) {
        return nb::make_tuple(true, 0.0, g_out, h_out);
    }

    const std::size_t n_evals = 1 + 2 * k_axes;
    std::vector<double> eval_vals(n_evals, 0.0);
    std::atomic<int> all_ok{1};

    {
        nb::gil_scoped_release release;
        const double l00 = l_ptr[0], l01 = l_ptr[1], l02 = l_ptr[2];
        const double l10 = l_ptr[3], l11 = l_ptr[4], l12 = l_ptr[5];
        const double l20 = l_ptr[6], l21 = l_ptr[7], l22 = l_ptr[8];
        const bool has_rad = (rad_val > 0.0);
        const double rad_cut2 = has_rad ? (rad_val + 1e-12) * (rad_val + 1e-12) : 0.0;
        const std::size_t k_take_base = (closest_n >= 0)
            ? static_cast<std::size_t>(std::max<std::int64_t>({min_needed + 4, closest_n + 2, to_n >= 0 ? (to_n + 1) : 0}))
            : std::numeric_limits<std::size_t>::max();
        constexpr double kRadToDeg = 57.2957795130823208768;

        struct SgNbr {
            double dist;
            std::int64_t rank_j;
            std::int64_t ep;
            std::int64_t sh0, sh1, sh2;
            double dx, dy, dz;
            double px, py, pz;
        };

        auto eval_one = [&](const double* fm, VmWorkspace<double>& ws, std::vector<double>& rs_loc,
                            std::vector<SgNbr>& nbrs, std::vector<double>& pts_buf,
                            std::vector<double>& f2_imgs, double& tot_out) -> bool {
            tot_out = 0.0;
            f2_imgs.resize(n_sites * active_ops.size() * 3);
            for (std::size_t j = 0; j < n_sites; ++j) {
                if (!in2_ptr[j]) continue;
                const double fj0 = fm[j * 3 + 0], fj1 = fm[j * 3 + 1], fj2 = fm[j * 3 + 2];
                for (std::size_t oi = 0; oi < active_ops.size(); ++oi) {
                    const std::size_t ep = active_ops[oi];
                    const double* R = r_ptr + ep * 9;
                    const double* t = t_ptr + ep * 3;
                    double* dst = f2_imgs.data() + (j * active_ops.size() + oi) * 3;
                    dst[0] = R[0] * fj0 + R[1] * fj1 + R[2] * fj2 + t[0];
                    dst[1] = R[3] * fj0 + R[4] * fj1 + R[5] * fj2 + t[1];
                    dst[2] = R[6] * fj0 + R[7] * fj1 + R[8] * fj2 + t[2];
                }
            }

            const std::int64_t box_list[5] = {1, 2, 3, 5, 8};
            const int n_passes = has_rad ? 1 : ((min_needed <= 0) ? 1 : 5);
            for (std::size_t i = 0; i < n_sites; ++i) {
                if (!in1_ptr[i]) continue;
                const double f10 = fm[i * 3 + 0], f11 = fm[i * 3 + 1], f12 = fm[i * 3 + 2];
                const double r1x = l00 * f10 + l01 * f11 + l02 * f12;
                const double r1y = l10 * f10 + l11 * f11 + l12 * f12;
                const double r1z = l20 * f10 + l21 * f11 + l22 * f12;
                bool ok_nbrs = false;
                for (int pass = 0; pass < n_passes; ++pass) {
                    const std::int64_t b1 = has_rad ? n1_lim : box_list[pass];
                    const std::int64_t b2 = has_rad ? n2_lim : box_list[pass];
                    const std::int64_t b3 = has_rad ? n3_lim : box_list[pass];
                    nbrs.clear();
                    for (std::size_t j = 0; j < n_sites; ++j) {
                        if (!in2_ptr[j]) continue;
                        if (no_self_interaction && j == i) continue;
                        for (std::size_t oi = 0; oi < active_ops.size(); ++oi) {
                            const std::size_t ep = active_ops[oi];
                            if (j == i && ep == 0) continue;
                            const double* f2e = f2_imgs.data() + (j * active_ops.size() + oi) * 3;
                            const double f20 = f2e[0], f21 = f2e[1], f22 = f2e[2];
                            const double b0 = std::round(f10 - f20);
                            const double b1_r = std::round(f11 - f21);
                            const double b2_r = std::round(f12 - f22);
                            const std::int64_t bi0 = static_cast<std::int64_t>(std::llround(b0));
                            const std::int64_t bi1 = static_cast<std::int64_t>(std::llround(b1_r));
                            const std::int64_t bi2 = static_cast<std::int64_t>(std::llround(b2_r));
                            const double base_df0 = f20 + b0 - f10;
                            const double base_df1 = f21 + b1_r - f11;
                            const double base_df2 = f22 + b2_r - f12;
                            for (std::int64_t s0 = -b1; s0 <= b1; ++s0) {
                                const double df0 = base_df0 + static_cast<double>(s0);
                                for (std::int64_t s1 = -b2; s1 <= b2; ++s1) {
                                    const double df1 = base_df1 + static_cast<double>(s1);
                                    for (std::int64_t s2 = -b3; s2 <= b3; ++s2) {
                                        const std::int64_t sh0 = bi0 + s0, sh1 = bi1 + s1, sh2 = bi2 + s2;
                                        if (j == i && ep == 0 && sh0 == 0 && sh1 == 0 && sh2 == 0) continue;
                                        const double df2 = base_df2 + static_cast<double>(s2);
                                        const double dx = l00 * df0 + l01 * df1 + l02 * df2;
                                        const double dy = l10 * df0 + l11 * df1 + l12 * df2;
                                        const double dz = l20 * df0 + l21 * df1 + l22 * df2;
                                        const double d2 = dx * dx + dy * dy + dz * dz;
                                        if (d2 > 1e-12 && (!has_rad || d2 <= rad_cut2)) {
                                            nbrs.push_back(SgNbr{
                                                std::sqrt(d2), rank_ptr[j], static_cast<std::int64_t>(ep),
                                                sh0, sh1, sh2, dx, dy, dz, r1x + dx, r1y + dy, r1z + dz
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (static_cast<std::int64_t>(nbrs.size()) >= min_needed) {
                        ok_nbrs = true;
                        break;
                    }
                }
                if (!ok_nbrs && min_needed > 0) return false;
                if (nbrs.empty()) continue;

                auto cmp_nbr = [](const SgNbr& a, const SgNbr& b) {
                    if (a.dist != b.dist) return a.dist < b.dist;
                    if (a.rank_j != b.rank_j) return a.rank_j < b.rank_j;
                    if (a.ep != b.ep) return a.ep < b.ep;
                    if (a.sh0 != b.sh0) return a.sh0 < b.sh0;
                    if (a.sh1 != b.sh1) return a.sh1 < b.sh1;
                    return a.sh2 < b.sh2;
                };
                if (closest_n >= 0 && nbrs.size() > k_take_base) {
                    std::partial_sort(nbrs.begin(), nbrs.begin() + static_cast<std::ptrdiff_t>(k_take_base), nbrs.end(), cmp_nbr);
                    nbrs.resize(k_take_base);
                } else {
                    std::sort(nbrs.begin(), nbrs.end(), cmp_nbr);
                }
                std::size_t beg_idx = 0;
                std::size_t end_idx = (closest_n >= 0) ? std::min<std::size_t>(nbrs.size(), static_cast<std::size_t>(closest_n)) : nbrs.size();
                if (from_n >= 0 || to_n >= 0) {
                    const std::size_t i0 = static_cast<std::size_t>(std::max<std::int64_t>(0, from_n >= 0 ? from_n : 0));
                    const std::size_t i1 = (to_n >= 0) ? std::min<std::size_t>(end_idx, static_cast<std::size_t>(to_n + 1)) : end_idx;
                    beg_idx = std::min(i0, end_idx);
                    end_idx = std::max(beg_idx, i1);
                }
                if (end_idx <= beg_idx) continue;
                const std::size_t n_use = end_idx - beg_idx;
                double sx = 0.0, sy = 0.0, sz = 0.0;
                pts_buf.resize((n_use + 1) * 3);
                pts_buf[0] = r1x; pts_buf[1] = r1y; pts_buf[2] = r1z;
                for (std::size_t q = 0; q < n_use; ++q) {
                    const SgNbr& nb = nbrs[beg_idx + q];
                    sx += nb.dx; sy += nb.dy; sz += nb.dz;
                    pts_buf[(q + 1) * 3 + 0] = nb.px;
                    pts_buf[(q + 1) * 3 + 1] = nb.py;
                    pts_buf[(q + 1) * 3 + 2] = nb.pz;
                }
                const double rcm_v = std::sqrt(sx * sx + sy * sy + sz * sz) / static_cast<double>(n_use + 1);
                if (rcm_sl >= 0) rs_loc[static_cast<std::size_t>(rcm_sl)] = rcm_v;

                const SgNbr* use_ptr = nbrs.data() + beg_idx;
                auto cb_invoker = [&](int cb_idx, int n_args, const double* args, double& out_cb) -> bool {
                    (void)n_args;
                    const std::int32_t code = cb_codes[cb_idx];
                    if (code == 0) {
                        const std::int64_t ii = static_cast<std::int64_t>(args[0]);
                        out_cb = (ii >= 0 && static_cast<std::size_t>(ii) < n_use) ? use_ptr[static_cast<std::size_t>(ii)].dist : 0.0;
                        return true;
                    } else if (code == 1 || code == 2) {
                        const std::int64_t i1 = static_cast<std::int64_t>(args[0]);
                        const std::int64_t i2 = static_cast<std::int64_t>(args[1]);
                        if (i1 < 0 || i2 < 0 || static_cast<std::size_t>(i1) >= n_use || static_cast<std::size_t>(i2) >= n_use) {
                            out_cb = (code == 1) ? 90.0 : 0.0;
                            return true;
                        }
                        const SgNbr& v1 = use_ptr[static_cast<std::size_t>(i1)];
                        const SgNbr& v2 = use_ptr[static_cast<std::size_t>(i2)];
                        const double n1 = std::sqrt(v1.dx*v1.dx + v1.dy*v1.dy + v1.dz*v1.dz);
                        const double n2 = std::sqrt(v2.dx*v2.dx + v2.dy*v2.dy + v2.dz*v2.dz);
                        double ca = 0.0;
                        if (n1 >= 1e-14 && n2 >= 1e-14) {
                            ca = std::clamp((v1.dx*v2.dx + v1.dy*v2.dy + v1.dz*v2.dz) / (n1 * n2), -1.0, 1.0);
                        }
                        out_cb = (code == 1) ? (std::acos(ca) * kRadToDeg) : ca;
                        return true;
                    } else if (code == 3) {
                        out_cb = (n_use + 1 < 4) ? 0.0 : compute_sites_flatten_pts(pts_buf.data(), n_use + 1, args[0]);
                        return true;
                    } else if (code == 4) {
                        out_cb = (rad_val >= 0.0) ? rad_val : 0.0;
                        return true;
                    } else if (code == 5) {
                        out_cb = no_self_interaction ? 1.0 : 0.0;
                        return true;
                    } else if (code == 6) {
                        out_cb = 1.0;
                        return true;
                    }
                    return false;
                };

                double ssum = 0.0;
                for (std::size_t ri = 0; ri < n_use; ++ri) {
                    if (r_sl >= 0) rs_loc[static_cast<std::size_t>(r_sl)] = use_ptr[ri].dist;
                    if (ri_sl >= 0) rs_loc[static_cast<std::size_t>(ri_sl)] = static_cast<double>(ri);
                    double val_e = 0.0;
                    if (!eval_program_single<double>(
                            prog, bp_ptr, -1, rs_loc.data(), nullptr, 0, 0, cb_invoker, ws, val_e
                        ) || !std::isfinite(val_e)) {
                        return false;
                    }
                    ssum += val_e;
                }
                tot_out += mult_ptr[i] * ssum;
            }
            return true;
        };

        bool cbs_order_free = true;
        for (int ci = 0; ci < prog.n_cbs; ++ci) {
            if (cb_codes[ci] <= 3) {
                cbs_order_free = false;
                break;
            }
        }
        const bool can_inc_pair = (
            closest_n < 0 && from_n < 0 && to_n < 0 && rcm_sl < 0 && ri_sl < 0
            && min_needed <= 0 && cbs_order_free && (has_rad || min_needed <= 0)
        );
        const std::size_t n_aops = active_ops.size();

        if (can_inc_pair) {
            const std::int64_t b1 = has_rad ? n1_lim : 1;
            const std::int64_t b2 = has_rad ? n2_lim : 1;
            const std::int64_t b3 = has_rad ? n3_lim : 1;
            std::vector<double> f2_base_imgs(n_sites * n_aops * 3, 0.0);
            for (std::size_t j = 0; j < n_sites; ++j) {
                if (!in2_ptr[j]) continue;
                const double fj0 = f_ptr[j * 3 + 0], fj1 = f_ptr[j * 3 + 1], fj2 = f_ptr[j * 3 + 2];
                for (std::size_t oi = 0; oi < n_aops; ++oi) {
                    const std::size_t ep = active_ops[oi];
                    const double* R = r_ptr + ep * 9;
                    const double* t = t_ptr + ep * 3;
                    double* dst = f2_base_imgs.data() + (j * n_aops + oi) * 3;
                    dst[0] = R[0] * fj0 + R[1] * fj1 + R[2] * fj2 + t[0];
                    dst[1] = R[3] * fj0 + R[4] * fj1 + R[5] * fj2 + t[1];
                    dst[2] = R[6] * fj0 + R[7] * fj1 + R[8] * fj2 + t[2];
                }
            }
            auto cb_inc = [&](int cb_idx, int n_args, const double* args, double& out_cb) -> bool {
                (void)n_args; (void)args;
                const std::int32_t code = cb_codes[cb_idx];
                if (code == 4) { out_cb = (rad_val >= 0.0) ? rad_val : 0.0; return true; }
                if (code == 5) { out_cb = no_self_interaction ? 1.0 : 0.0; return true; }
                if (code == 6) { out_cb = 1.0; return true; }
                return false;
            };
            auto eval_site_pair_contrib = [&](
                std::size_t i, std::size_t j,
                const double f10, const double f11, const double f12,
                const double* f2_j_imgs,
                VmWorkspace<double>& ws, std::vector<double>& rs_loc,
                double& out_contrib
            ) -> bool {
                out_contrib = 0.0;
                if (!in1_ptr[i] || !in2_ptr[j]) return true;
                if (no_self_interaction && j == i) return true;
                double ssum = 0.0;
                for (std::size_t oi = 0; oi < n_aops; ++oi) {
                    const std::size_t ep = active_ops[oi];
                    if (j == i && ep == 0) continue;
                    const double* f2e = f2_j_imgs + oi * 3;
                    const double f20 = f2e[0], f21 = f2e[1], f22 = f2e[2];
                    const double b0 = std::round(f10 - f20);
                    const double b1_r = std::round(f11 - f21);
                    const double b2_r = std::round(f12 - f22);
                    const double base_df0 = f20 + b0 - f10;
                    const double base_df1 = f21 + b1_r - f11;
                    const double base_df2 = f22 + b2_r - f12;
                    for (std::int64_t s0 = -b1; s0 <= b1; ++s0) {
                        const double df0 = base_df0 + static_cast<double>(s0);
                        for (std::int64_t s1 = -b2; s1 <= b2; ++s1) {
                            const double df1 = base_df1 + static_cast<double>(s1);
                            for (std::int64_t s2 = -b3; s2 <= b3; ++s2) {
                                const double df2 = base_df2 + static_cast<double>(s2);
                                const double dx = l00 * df0 + l01 * df1 + l02 * df2;
                                const double dy = l10 * df0 + l11 * df1 + l12 * df2;
                                const double dz = l20 * df0 + l21 * df1 + l22 * df2;
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 > 1e-12 && (!has_rad || d2 <= rad_cut2)) {
                                    if (r_sl >= 0) rs_loc[static_cast<std::size_t>(r_sl)] = std::sqrt(d2);
                                    double val_e = 0.0;
                                    if (!eval_program_single<double>(
                                            prog, bp_ptr, -1, rs_loc.data(), nullptr, 0, 0, cb_inc, ws, val_e
                                        ) || !std::isfinite(val_e)) {
                                        return false;
                                    }
                                    ssum += val_e;
                                }
                            }
                        }
                    }
                }
                out_contrib = mult_ptr[i] * ssum;
                return true;
            };

            std::vector<double> pair_base(n_sites * n_sites, 0.0);
            double v0_tot = 0.0;
            {
                VmWorkspace<double> ws0;
                std::vector<double> rs0(rs_ptr, rs_ptr + rs_base_arr.shape(0));
                for (std::size_t i = 0; i < n_sites; ++i) {
                    if (!in1_ptr[i]) continue;
                    const double f10 = f_ptr[i * 3 + 0], f11 = f_ptr[i * 3 + 1], f12 = f_ptr[i * 3 + 2];
                    for (std::size_t j = 0; j < n_sites; ++j) {
                        double c_ij = 0.0;
                        if (!eval_site_pair_contrib(
                                i, j, f10, f11, f12, f2_base_imgs.data() + j * n_aops * 3, ws0, rs0, c_ij)) {
                            all_ok.store(0, std::memory_order_relaxed);
                            break;
                        }
                        pair_base[i * n_sites + j] = c_ij;
                        v0_tot += c_ij;
                    }
                    if (!all_ok.load(std::memory_order_relaxed)) break;
                }
            }
            if (all_ok.load(std::memory_order_relaxed)) {
                eval_vals[0] = v0_tot;
                const std::size_t n_pert = (n_evals > 1) ? (n_evals - 1) : 0;
#ifdef _OPENMP
                const int nthreads_inc = (n_pert >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads_inc) if (nthreads_inc > 1)
#endif
                {
                    VmWorkspace<double> ws;
                    std::vector<double> rs_loc(rs_ptr, rs_ptr + rs_base_arr.shape(0));
                    std::vector<double> f2_mod_imgs(n_aops * 3);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ev_s = 1; ev_s < static_cast<std::ptrdiff_t>(n_evals); ++ev_s) {
                        if (!all_ok.load(std::memory_order_relaxed)) continue;
                        const std::size_t ev = static_cast<std::size_t>(ev_s);
                        const std::size_t ax_i = (ev - 1) >> 1;
                        const std::size_t si_m = static_cast<std::size_t>(ax_ptr[ax_i * 2 + 0]);
                        const std::size_t ax_m = static_cast<std::size_t>(ax_ptr[ax_i * 2 + 1]);
                        double fm_s[3] = {f_ptr[si_m * 3 + 0], f_ptr[si_m * 3 + 1], f_ptr[si_m * 3 + 2]};
                        fm_s[ax_m] += (((ev - 1) & 1) == 0 ? h_fd : -h_fd);
                        if (in2_ptr[si_m]) {
                            for (std::size_t oi = 0; oi < n_aops; ++oi) {
                                const std::size_t ep = active_ops[oi];
                                const double* R = r_ptr + ep * 9;
                                const double* t = t_ptr + ep * 3;
                                double* dst = f2_mod_imgs.data() + oi * 3;
                                dst[0] = R[0] * fm_s[0] + R[1] * fm_s[1] + R[2] * fm_s[2] + t[0];
                                dst[1] = R[3] * fm_s[0] + R[4] * fm_s[1] + R[5] * fm_s[2] + t[1];
                                dst[2] = R[6] * fm_s[0] + R[7] * fm_s[1] + R[8] * fm_s[2] + t[2];
                            }
                        }
                        double v_ev = v0_tot;
                        bool ok_ev = true;
                        if (in1_ptr[si_m]) {
                            for (std::size_t j = 0; j < n_sites; ++j) {
                                const double* f2j = (j == si_m) ? f2_mod_imgs.data() : (f2_base_imgs.data() + j * n_aops * 3);
                                double c_new = 0.0;
                                if (!eval_site_pair_contrib(si_m, j, fm_s[0], fm_s[1], fm_s[2], f2j, ws, rs_loc, c_new)) {
                                    ok_ev = false;
                                    break;
                                }
                                v_ev += (c_new - pair_base[si_m * n_sites + j]);
                            }
                        }
                        if (ok_ev && in2_ptr[si_m]) {
                            for (std::size_t i = 0; i < n_sites; ++i) {
                                if (i == si_m || !in1_ptr[i]) continue;
                                double c_new = 0.0;
                                if (!eval_site_pair_contrib(
                                        i, si_m, f_ptr[i * 3 + 0], f_ptr[i * 3 + 1], f_ptr[i * 3 + 2],
                                        f2_mod_imgs.data(), ws, rs_loc, c_new)) {
                                    ok_ev = false;
                                    break;
                                }
                                v_ev += (c_new - pair_base[i * n_sites + si_m]);
                            }
                        }
                        if (!ok_ev) all_ok.store(0, std::memory_order_relaxed);
                        else eval_vals[ev] = v_ev;
                    }
                }
            }
        } else {
#ifdef _OPENMP
        const int nthreads = (n_evals >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if (n_evals >= 4 && nthreads > 1)
#endif
        {
            VmWorkspace<double> ws;
            std::vector<double> fm(f_ptr, f_ptr + n_sites * 3);
            std::vector<double> rs_loc(rs_ptr, rs_ptr + rs_base_arr.shape(0));
            std::vector<SgNbr> nbrs;
            nbrs.reserve(128);
            std::vector<double> pts_buf;
            std::vector<double> f2_imgs;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t ev_s = 0; ev_s < static_cast<std::ptrdiff_t>(n_evals); ++ev_s) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                const std::size_t ev = static_cast<std::size_t>(ev_s);
                std::size_t mod_idx = 0;
                double orig_v = 0.0;
                if (ev > 0) {
                    const std::size_t ax_i = (ev - 1) >> 1;
                    const std::int64_t si = ax_ptr[ax_i * 2 + 0];
                    const std::int64_t ax = ax_ptr[ax_i * 2 + 1];
                    mod_idx = static_cast<std::size_t>(si) * 3 + static_cast<std::size_t>(ax);
                    orig_v = fm[mod_idx];
                    fm[mod_idx] = orig_v + (((ev - 1) & 1) == 0 ? h_fd : -h_fd);
                }
                double v_res = 0.0;
                if (!eval_one(fm.data(), ws, rs_loc, nbrs, pts_buf, f2_imgs, v_res)) {
                    all_ok.store(0, std::memory_order_relaxed);
                } else {
                    eval_vals[ev] = v_res;
                }
                if (ev > 0) {
                    fm[mod_idx] = orig_v;
                }
            }
        }
        }
    }

    if (!all_ok.load(std::memory_order_relaxed)) {
        return nb::make_tuple(false, 0.0, g_out, h_out);
    }
    const double v0 = eval_vals[0];
    const double inv_2h = 0.5 / h_fd;
    const double inv_h2 = 1.0 / (h_fd * h_fd);
    for (std::size_t k = 0; k < k_axes; ++k) {
        const double vp = eval_vals[1 + 2 * k];
        const double vm = eval_vals[2 + 2 * k];
        gp_out[k] = (vp - vm) * inv_2h;
        const double d2 = (vp - 2.0 * v0 + vm) * inv_h2;
        hp_out[k] = (d2 > 0.0) ? d2 : 0.0;
    }
    return nb::make_tuple(true, v0, g_out, h_out);
}

nb::tuple ai_eval_sg_hess_act_native(
    const NbArray2DConst<double>& f1_arr,
    const NbArray2DConst<double>& l_mat,
    const NbArray1DConst<double>& site_mults,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray1DConst<std::uint8_t>& in_1,
    const NbArray1DConst<std::uint8_t>& in_2,
    const NbArray1DConst<std::int64_t>& site_rank,
    bool only_eq_0,
    bool exclude_eq_0,
    bool no_self_interaction,
    std::int64_t closest_n,
    std::int64_t from_n,
    std::int64_t to_n,
    std::int64_t min_needed,
    double rad_val,
    std::int64_t n1_lim,
    std::int64_t n2_lim,
    std::int64_t n3_lim,
    const VmProgram& prog,
    const NbArray1DConst<double>& bp_arr,
    const NbArray1DConst<double>& rs_base_arr,
    std::int32_t r_sl,
    std::int32_t ri_sl,
    std::int32_t rcm_sl,
    const NbArray1DConst<std::int32_t>& cb_codes_arr,
    const NbArray2DConst<std::int64_t>& active_axes_arr,
    double h_fd,
    const NbArray1DConst<std::int64_t>& pert_sites_arr,
    const NbArray1DConst<std::int64_t>& pert_axes_arr,
    const NbArray1DConst<double>& pert_steps_arr
) {
    const std::size_t n_sites = f1_arr.shape(0);
    const std::size_t n_ops = sg_r.shape(0);
    const std::size_t k_axes = active_axes_arr.shape(0);
    const std::size_t k_lin = pert_sites_arr.shape(0);
    if (f1_arr.shape(1) != 3 || l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        sg_r.shape(1) != 3 || sg_r.shape(2) != 3 ||
        sg_t.shape(0) != n_ops || sg_t.shape(1) != 3 ||
        site_mults.shape(0) != n_sites || in_1.shape(0) != n_sites || in_2.shape(0) != n_sites ||
        site_rank.shape(0) != n_sites ||
        static_cast<int>(bp_arr.shape(0)) < prog.n_base_prms ||
        static_cast<int>(rs_base_arr.shape(0)) < prog.n_res_scalars ||
        static_cast<int>(cb_codes_arr.shape(0)) < prog.n_cbs ||
        (k_axes > 0 && active_axes_arr.shape(1) != 2) ||
        pert_axes_arr.shape(0) != k_lin || pert_steps_arr.shape(0) != k_lin) {
        throw std::invalid_argument("ai_eval_sg_hess_act_native shape mismatch");
    }
    auto dg_out = make_numpy_2d<double>(k_lin, k_axes);
    if (n_sites == 0 || n_ops == 0 || k_axes == 0 || k_lin == 0) {
        return nb::make_tuple(true, dg_out);
    }

    const std::int32_t* cb_codes = cb_codes_arr.data();
    bool cbs_order_free = true;
    for (int ci = 0; ci < prog.n_cbs; ++ci) {
        if (cb_codes[ci] <= 3) {
            cbs_order_free = false;
            break;
        }
    }
    if (!(closest_n < 0 && from_n < 0 && to_n < 0 && rcm_sl < 0 && ri_sl < 0 && min_needed <= 0 && cbs_order_free)) {
        return nb::make_tuple(false, dg_out);
    }

    std::vector<std::size_t> active_ops;
    active_ops.reserve(n_ops);
    for (std::size_t ep = 0; ep < n_ops; ++ep) {
        if (only_eq_0 && ep != 0) continue;
        if (exclude_eq_0 && ep == 0) continue;
        active_ops.push_back(ep);
    }
    if (active_ops.empty()) {
        return nb::make_tuple(true, dg_out);
    }

    const double* f_ptr = f1_arr.data();
    const double* l_ptr = l_mat.data();
    const double* mult_ptr = site_mults.data();
    const double* r_ptr = sg_r.data();
    const double* t_ptr = sg_t.data();
    const std::uint8_t* in1_ptr = in_1.data();
    const std::uint8_t* in2_ptr = in_2.data();
    const double* bp_ptr = bp_arr.data();
    const double* rs_ptr = rs_base_arr.data();
    const std::int64_t* ax_ptr = active_axes_arr.data();
    const std::int64_t* ps_ptr = pert_sites_arr.data();
    const std::int64_t* pa_ptr = pert_axes_arr.data();
    const double* pst_ptr = pert_steps_arr.data();
    double* dg_ptr = dg_out.data();

    std::atomic<int> all_ok{1};
    {
        nb::gil_scoped_release release;
        const double l00 = l_ptr[0], l01 = l_ptr[1], l02 = l_ptr[2];
        const double l10 = l_ptr[3], l11 = l_ptr[4], l12 = l_ptr[5];
        const double l20 = l_ptr[6], l21 = l_ptr[7], l22 = l_ptr[8];
        const bool has_rad = (rad_val > 0.0);
        const double rad_cut2 = has_rad ? (rad_val + 1e-12) * (rad_val + 1e-12) : 0.0;
        const std::size_t n_aops = active_ops.size();
        const std::int64_t b1 = has_rad ? n1_lim : 1;
        const std::int64_t b2 = has_rad ? n2_lim : 1;
        const std::int64_t b3 = has_rad ? n3_lim : 1;
        const double inv_2h = 0.5 / h_fd;

        std::vector<double> f2_base_imgs(n_sites * n_aops * 3, 0.0);
        for (std::size_t j = 0; j < n_sites; ++j) {
            if (!in2_ptr[j]) continue;
            const double fj0 = f_ptr[j * 3 + 0], fj1 = f_ptr[j * 3 + 1], fj2 = f_ptr[j * 3 + 2];
            for (std::size_t oi = 0; oi < n_aops; ++oi) {
                const std::size_t ep = active_ops[oi];
                const double* R = r_ptr + ep * 9;
                const double* t = t_ptr + ep * 3;
                double* dst = f2_base_imgs.data() + (j * n_aops + oi) * 3;
                dst[0] = R[0] * fj0 + R[1] * fj1 + R[2] * fj2 + t[0];
                dst[1] = R[3] * fj0 + R[4] * fj1 + R[5] * fj2 + t[1];
                dst[2] = R[6] * fj0 + R[7] * fj1 + R[8] * fj2 + t[2];
            }
        }

        auto cb_inc = [&](int cb_idx, int n_args, const double* args, double& out_cb) -> bool {
            (void)n_args; (void)args;
            const std::int32_t code = cb_codes[cb_idx];
            if (code == 4) { out_cb = (rad_val >= 0.0) ? rad_val : 0.0; return true; }
            if (code == 5) { out_cb = no_self_interaction ? 1.0 : 0.0; return true; }
            if (code == 6) { out_cb = 1.0; return true; }
            return false;
        };

        auto eval_pair_c = [&](
            std::size_t i, std::size_t j,
            const double f10, const double f11, const double f12,
            const double* f2_j_imgs,
            VmWorkspace<double>& ws, std::vector<double>& rs_loc,
            double& out_contrib
        ) -> bool {
            out_contrib = 0.0;
            if (!in1_ptr[i] || !in2_ptr[j]) return true;
            if (no_self_interaction && j == i) return true;
            double ssum = 0.0;
            for (std::size_t oi = 0; oi < n_aops; ++oi) {
                const std::size_t ep = active_ops[oi];
                if (j == i && ep == 0) continue;
                const double* f2e = f2_j_imgs + oi * 3;
                const double f20 = f2e[0], f21 = f2e[1], f22 = f2e[2];
                const double b0 = std::round(f10 - f20);
                const double b1_r = std::round(f11 - f21);
                const double b2_r = std::round(f12 - f22);
                const double base_df0 = f20 + b0 - f10;
                const double base_df1 = f21 + b1_r - f11;
                const double base_df2 = f22 + b2_r - f12;
                for (std::int64_t s0 = -b1; s0 <= b1; ++s0) {
                    const double df0 = base_df0 + static_cast<double>(s0);
                    for (std::int64_t s1 = -b2; s1 <= b2; ++s1) {
                        const double df1 = base_df1 + static_cast<double>(s1);
                        for (std::int64_t s2 = -b3; s2 <= b3; ++s2) {
                            const double df2 = base_df2 + static_cast<double>(s2);
                            const double dx = l00 * df0 + l01 * df1 + l02 * df2;
                            const double dy = l10 * df0 + l11 * df1 + l12 * df2;
                            const double dz = l20 * df0 + l21 * df1 + l22 * df2;
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > 1e-12 && (!has_rad || d2 <= rad_cut2)) {
                                if (r_sl >= 0) rs_loc[static_cast<std::size_t>(r_sl)] = std::sqrt(d2);
                                double val_e = 0.0;
                                if (!eval_program_single<double>(
                                        prog, bp_ptr, -1, rs_loc.data(), nullptr, 0, 0, cb_inc, ws, val_e
                                    ) || !std::isfinite(val_e)) {
                                    return false;
                                }
                                ssum += val_e;
                            }
                        }
                    }
                }
            }
            out_contrib = mult_ptr[i] * ssum;
            return true;
        };

        auto fill_imgs = [&](const double* fm_s, std::vector<double>& dst_imgs) {
            for (std::size_t oi = 0; oi < n_aops; ++oi) {
                const std::size_t ep = active_ops[oi];
                const double* R = r_ptr + ep * 9;
                const double* t = t_ptr + ep * 3;
                double* dst = dst_imgs.data() + oi * 3;
                dst[0] = R[0] * fm_s[0] + R[1] * fm_s[1] + R[2] * fm_s[2] + t[0];
                dst[1] = R[3] * fm_s[0] + R[4] * fm_s[1] + R[5] * fm_s[2] + t[1];
                dst[2] = R[6] * fm_s[0] + R[7] * fm_s[1] + R[8] * fm_s[2] + t[2];
            }
        };

        // base_mg[m * n_sites + j] = d/d(ax_m) of [contrib(si_m, j) + (j != si_m ? contrib(j, si_m) : 0)]
        // base_g0[m] = sum_j base_mg[m * n_sites + j]
        std::vector<double> base_mg(k_axes * n_sites, 0.0);
        std::vector<double> base_g0(k_axes, 0.0);
        const int n_bthreads = (k_axes >= 4) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_bthreads) if(n_bthreads > 1)
#endif
        {
            VmWorkspace<double> ws;
            std::vector<double> rs_loc(rs_ptr, rs_ptr + rs_base_arr.shape(0));
            std::vector<double> f2_p(n_aops * 3), f2_m(n_aops * 3);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t ms = 0; ms < static_cast<std::ptrdiff_t>(k_axes); ++ms) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                const std::size_t m = static_cast<std::size_t>(ms);
                const std::size_t si_m = static_cast<std::size_t>(ax_ptr[m * 2 + 0]);
                const std::size_t ax_m = static_cast<std::size_t>(ax_ptr[m * 2 + 1]);
                double f_p[3] = {f_ptr[si_m * 3 + 0], f_ptr[si_m * 3 + 1], f_ptr[si_m * 3 + 2]};
                double f_m[3] = {f_p[0], f_p[1], f_p[2]};
                f_p[ax_m] += h_fd;
                f_m[ax_m] -= h_fd;
                if (in2_ptr[si_m]) {
                    fill_imgs(f_p, f2_p);
                    fill_imgs(f_m, f2_m);
                }
                double gsum = 0.0;
                for (std::size_t j = 0; j < n_sites; ++j) {
                    const double* f2j_p = (j == si_m) ? f2_p.data() : (f2_base_imgs.data() + j * n_aops * 3);
                    const double* f2j_m = (j == si_m) ? f2_m.data() : (f2_base_imgs.data() + j * n_aops * 3);
                    double cp1 = 0.0, cm1 = 0.0, cp2 = 0.0, cm2 = 0.0;
                    if (in1_ptr[si_m]) {
                        if (!eval_pair_c(si_m, j, f_p[0], f_p[1], f_p[2], f2j_p, ws, rs_loc, cp1) ||
                            !eval_pair_c(si_m, j, f_m[0], f_m[1], f_m[2], f2j_m, ws, rs_loc, cm1)) {
                            all_ok.store(0, std::memory_order_relaxed);
                            break;
                        }
                    }
                    if (j != si_m && in1_ptr[j] && in2_ptr[si_m]) {
                        const double fj0 = f_ptr[j * 3 + 0], fj1 = f_ptr[j * 3 + 1], fj2 = f_ptr[j * 3 + 2];
                        if (!eval_pair_c(j, si_m, fj0, fj1, fj2, f2_p.data(), ws, rs_loc, cp2) ||
                            !eval_pair_c(j, si_m, fj0, fj1, fj2, f2_m.data(), ws, rs_loc, cm2)) {
                            all_ok.store(0, std::memory_order_relaxed);
                            break;
                        }
                    }
                    const double dv = ((cp1 + cp2) - (cm1 + cm2)) * inv_2h;
                    base_mg[m * n_sites + j] = dv;
                    gsum += dv;
                }
                base_g0[m] = gsum;
            }
        }

        if (all_ok.load(std::memory_order_relaxed)) {
            const int n_hthreads = (k_lin >= 2) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_hthreads) if(n_hthreads > 1)
#endif
            {
                VmWorkspace<double> ws;
                std::vector<double> rs_loc(rs_ptr, rs_ptr + rs_base_arr.shape(0));
                std::vector<double> f2_h(n_aops * 3), f2_p(n_aops * 3), f2_m(n_aops * 3);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (std::ptrdiff_t iis = 0; iis < static_cast<std::ptrdiff_t>(k_lin); ++iis) {
                    if (!all_ok.load(std::memory_order_relaxed)) continue;
                    const std::size_t ii = static_cast<std::size_t>(iis);
                    const std::size_t si_h = static_cast<std::size_t>(ps_ptr[ii]);
                    const std::size_t ax_h = static_cast<std::size_t>(pa_ptr[ii]);
                    const double df_h = pst_ptr[ii];
                    double fh_mod[3] = {f_ptr[si_h * 3 + 0], f_ptr[si_h * 3 + 1], f_ptr[si_h * 3 + 2]};
                    fh_mod[ax_h] += df_h;
                    fill_imgs(fh_mod, f2_h);
                    double* dst_row = dg_ptr + ii * k_axes;

                    for (std::size_t m = 0; m < k_axes; ++m) {
                        const std::size_t si_m = static_cast<std::size_t>(ax_ptr[m * 2 + 0]);
                        const std::size_t ax_m = static_cast<std::size_t>(ax_ptr[m * 2 + 1]);
                        if (si_m == si_h) {
                            double f_p[3] = {fh_mod[0], fh_mod[1], fh_mod[2]};
                            double f_m[3] = {fh_mod[0], fh_mod[1], fh_mod[2]};
                            f_p[ax_m] += h_fd;
                            f_m[ax_m] -= h_fd;
                            if (in2_ptr[si_m]) {
                                fill_imgs(f_p, f2_p);
                                fill_imgs(f_m, f2_m);
                            }
                            double gsum_p = 0.0;
                            for (std::size_t j = 0; j < n_sites; ++j) {
                                const double* f2j_p = (j == si_m) ? f2_p.data() : (f2_base_imgs.data() + j * n_aops * 3);
                                const double* f2j_m = (j == si_m) ? f2_m.data() : (f2_base_imgs.data() + j * n_aops * 3);
                                double cp1 = 0.0, cm1 = 0.0, cp2 = 0.0, cm2 = 0.0;
                                if (in1_ptr[si_m]) {
                                    if (!eval_pair_c(si_m, j, f_p[0], f_p[1], f_p[2], f2j_p, ws, rs_loc, cp1) ||
                                        !eval_pair_c(si_m, j, f_m[0], f_m[1], f_m[2], f2j_m, ws, rs_loc, cm1)) {
                                        all_ok.store(0, std::memory_order_relaxed);
                                        break;
                                    }
                                }
                                if (j != si_m && in1_ptr[j] && in2_ptr[si_m]) {
                                    const double fj0 = f_ptr[j * 3 + 0], fj1 = f_ptr[j * 3 + 1], fj2 = f_ptr[j * 3 + 2];
                                    if (!eval_pair_c(j, si_m, fj0, fj1, fj2, f2_p.data(), ws, rs_loc, cp2) ||
                                        !eval_pair_c(j, si_m, fj0, fj1, fj2, f2_m.data(), ws, rs_loc, cm2)) {
                                        all_ok.store(0, std::memory_order_relaxed);
                                        break;
                                    }
                                }
                                gsum_p += ((cp1 + cp2) - (cm1 + cm2)) * inv_2h;
                            }
                            dst_row[m] = gsum_p - base_g0[m];
                        } else {
                            double f_p[3] = {f_ptr[si_m * 3 + 0], f_ptr[si_m * 3 + 1], f_ptr[si_m * 3 + 2]};
                            double f_m[3] = {f_p[0], f_p[1], f_p[2]};
                            f_p[ax_m] += h_fd;
                            f_m[ax_m] -= h_fd;
                            double cp1 = 0.0, cm1 = 0.0, cp2 = 0.0, cm2 = 0.0;
                            if (in1_ptr[si_m] && in2_ptr[si_h]) {
                                if (!eval_pair_c(si_m, si_h, f_p[0], f_p[1], f_p[2], f2_h.data(), ws, rs_loc, cp1) ||
                                    !eval_pair_c(si_m, si_h, f_m[0], f_m[1], f_m[2], f2_h.data(), ws, rs_loc, cm1)) {
                                    all_ok.store(0, std::memory_order_relaxed);
                                    break;
                                }
                            }
                            if (in1_ptr[si_h] && in2_ptr[si_m]) {
                                fill_imgs(f_p, f2_p);
                                fill_imgs(f_m, f2_m);
                                if (!eval_pair_c(si_h, si_m, fh_mod[0], fh_mod[1], fh_mod[2], f2_p.data(), ws, rs_loc, cp2) ||
                                    !eval_pair_c(si_h, si_m, fh_mod[0], fh_mod[1], fh_mod[2], f2_m.data(), ws, rs_loc, cm2)) {
                                    all_ok.store(0, std::memory_order_relaxed);
                                    break;
                                }
                            }
                            const double g_pair_p = ((cp1 + cp2) - (cm1 + cm2)) * inv_2h;
                            dst_row[m] = g_pair_p - base_mg[m * n_sites + si_h];
                        }
                        if (!all_ok.load(std::memory_order_relaxed)) break;
                    }
                }
            }
        }
    }

    if (!all_ok.load(std::memory_order_relaxed)) {
        return nb::make_tuple(false, dg_out);
    }
    return nb::make_tuple(true, dg_out);
}

// ===========================================================================
// 4. Charge Flipping Kernels (3D PocketFFT + Origin Shift)
// ===========================================================================

void fft3d_c2c_parallel(
    std::complex<double>* grid,
    std::int64_t nh,
    std::int64_t nk,
    std::int64_t nl,
    bool forward,
    double fct
) {
    const int nthreads = (nh * nk * nl >= 2048) ? clamp_threads() : 1;
    // Axis 2 (contiguous)
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (std::int64_t ih = 0; ih < nh; ++ih) {
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            std::complex<double>* row = grid + (ih * nk + ik) * nl;
            pocketfft::fft_1d(row, row, static_cast<std::size_t>(nl), forward, 1.0);
        }
    }

    // Axis 1
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nk));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ih = 0; ih < nh; ++ih) {
            std::complex<double>* plane = grid + ih * nk * nl;
            for (std::int64_t il = 0; il < nl; ++il) {
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    line[static_cast<std::size_t>(ik)] = plane[ik * nl + il];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nk), forward, 1.0);
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    plane[ik * nl + il] = line[static_cast<std::size_t>(ik)];
                }
            }
        }
    }

    // Axis 0
    const std::int64_t stride0 = nk * nl;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nh));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            for (std::int64_t il = 0; il < nl; ++il) {
                const std::int64_t off = ik * nl + il;
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    line[static_cast<std::size_t>(ih)] = grid[ih * stride0 + off];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nh), forward, fct);
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    grid[ih * stride0 + off] = line[static_cast<std::size_t>(ih)];
                }
            }
        }
    }
}

void ifft3d_half_to_real_parallel(
    std::complex<double>* f_half,
    double* rho_out,
    std::int64_t nh,
    std::int64_t nk,
    std::int64_t nl,
    double scale_total
) {
    const std::int64_t nl_h = nl / 2 + 1;
    const int nthreads = (nh * nk * nl >= 2048) ? clamp_threads() : 1;

    // Axis 1 (forward=false, fct=1.0)
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nk));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ih = 0; ih < nh; ++ih) {
            std::complex<double>* plane = f_half + ih * nk * nl_h;
            for (std::int64_t il = 0; il < nl_h; ++il) {
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    line[static_cast<std::size_t>(ik)] = plane[ik * nl_h + il];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nk), false, 1.0);
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    plane[ik * nl_h + il] = line[static_cast<std::size_t>(ik)];
                }
            }
        }
    }

    // Axis 0 (forward=false, fct=1.0)
    const std::int64_t stride0_h = nk * nl_h;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nh));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            for (std::int64_t il = 0; il < nl_h; ++il) {
                const std::int64_t off = ik * nl_h + il;
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    line[static_cast<std::size_t>(ih)] = f_half[ih * stride0_h + off];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nh), false, 1.0);
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    f_half[ih * stride0_h + off] = line[static_cast<std::size_t>(ih)];
                }
            }
        }
    }

    // Axis 2 (irfft_1d divides by nl; scale by nl * scale_total)
    const double eff_scale = static_cast<double>(nl) * scale_total;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (std::int64_t ih = 0; ih < nh; ++ih) {
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            const std::complex<double>* src = f_half + (ih * nk + ik) * nl_h;
            double* dst = rho_out + (ih * nk + ik) * nl;
            pocketfft::irfft_1d(src, static_cast<std::size_t>(nl), dst);
            for (std::int64_t il = 0; il < nl; ++il) {
                dst[il] *= eff_scale;
            }
        }
    }
}

void fft3d_real_to_half_parallel(
    const double* rho_in,
    std::complex<double>* f_half,
    std::int64_t nh,
    std::int64_t nk,
    std::int64_t nl,
    double scale_total
) {
    const std::int64_t nl_h = nl / 2 + 1;
    const int nthreads = (nh * nk * nl >= 2048) ? clamp_threads() : 1;

    // Axis 2 (rfft_1d)
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (std::int64_t ih = 0; ih < nh; ++ih) {
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            const double* src = rho_in + (ih * nk + ik) * nl;
            std::complex<double>* dst = f_half + (ih * nk + ik) * nl_h;
            pocketfft::rfft_1d(src, static_cast<std::size_t>(nl), static_cast<std::size_t>(nl), dst);
        }
    }

    // Axis 1 (forward=true, fct=1.0)
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nk));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ih = 0; ih < nh; ++ih) {
            std::complex<double>* plane = f_half + ih * nk * nl_h;
            for (std::int64_t il = 0; il < nl_h; ++il) {
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    line[static_cast<std::size_t>(ik)] = plane[ik * nl_h + il];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nk), true, 1.0);
                for (std::int64_t ik = 0; ik < nk; ++ik) {
                    plane[ik * nl_h + il] = line[static_cast<std::size_t>(ik)];
                }
            }
        }
    }

    // Axis 0 (forward=true, fct=scale_total)
    const std::int64_t stride0_h = nk * nl_h;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<std::complex<double>> line(static_cast<std::size_t>(nh));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t ik = 0; ik < nk; ++ik) {
            for (std::int64_t il = 0; il < nl_h; ++il) {
                const std::int64_t off = ik * nl_h + il;
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    line[static_cast<std::size_t>(ih)] = f_half[ih * stride0_h + off];
                }
                pocketfft::fft_1d(line.data(), line.data(), static_cast<std::size_t>(nh), true, scale_total);
                for (std::int64_t ih = 0; ih < nh; ++ih) {
                    f_half[ih * stride0_h + off] = line[static_cast<std::size_t>(ih)];
                }
            }
        }
    }
}

std::tuple<double, double, double> find_best_origin_shift_impl(
    const std::complex<double>* f_p1_vals,
    const std::int64_t* p_i0,
    const std::int64_t* p_ij,
    const std::uint8_t* p_conj0,
    const std::uint8_t* p_conjj,
    const std::complex<double>* p_phs_j,
    const std::int64_t* p_dh,
    std::int64_t n_pairs,
    std::int64_t nh,
    std::int64_t nk,
    std::int64_t nl
) {
    const std::size_t n_vox = static_cast<std::size_t>(nh) * static_cast<std::size_t>(nk) * static_cast<std::size_t>(nl);
    thread_local std::vector<std::complex<double>> corr_grid;
    thread_local std::vector<std::int64_t> nz_dh;
    thread_local std::vector<std::complex<double>> nz_c;
    corr_grid.assign(n_vox, std::complex<double>(0.0, 0.0));
    nz_dh.clear();
    nz_c.clear();

    if (n_pairs > 0) {
        nz_dh.reserve(static_cast<std::size_t>(n_pairs) * 3);
        nz_c.reserve(static_cast<std::size_t>(n_pairs));
        for (std::int64_t p = 0; p < n_pairs; ++p) {
            const std::complex<double> v0 = f_p1_vals[p_i0[p]];
            const std::complex<double> vj = f_p1_vals[p_ij[p]];
            const std::complex<double> f0 = p_conj0[p] ? std::conj(v0) : v0;
            const std::complex<double> fj = p_conjj[p] ? std::conj(vj) : vj;
            const std::complex<double> term = std::conj(f0 * p_phs_j[p]) * fj;
            const std::int64_t dh0 = p_dh[p * 3 + 0];
            const std::int64_t dh1 = p_dh[p * 3 + 1];
            const std::int64_t dh2 = p_dh[p * 3 + 2];
            const std::int64_t gx = pos_mod(dh0, nh);
            const std::int64_t gy = pos_mod(dh1, nk);
            const std::int64_t gz = pos_mod(dh2, nl);
            corr_grid[static_cast<std::size_t>((gx * nk + gy) * nl + gz)] += term;
            if (std::abs(term) > 1e-12) {
                nz_dh.push_back(dh0);
                nz_dh.push_back(dh1);
                nz_dh.push_back(dh2);
                nz_c.push_back(term);
            }
        }
    }

    fft3d_c2c_parallel(corr_grid.data(), nh, nk, nl, true, 1.0);

    std::size_t best_flat = 0;
    double best_val = corr_grid[0].real();
    for (std::size_t idx = 1; idx < n_vox; ++idx) {
        const double rv = corr_grid[idx].real();
        if (rv > best_val) {
            best_val = rv;
            best_flat = idx;
        }
    }
    const std::int64_t sx_i = static_cast<std::int64_t>(best_flat / static_cast<std::size_t>(nk * nl));
    const std::int64_t rem = static_cast<std::int64_t>(best_flat % static_cast<std::size_t>(nk * nl));
    const std::int64_t sy_i = rem / nl;
    const std::int64_t sz_i = rem % nl;

    double sh0 = static_cast<double>(sx_i) / static_cast<double>(nh);
    double sh1 = static_cast<double>(sy_i) / static_cast<double>(nk);
    double sh2 = static_cast<double>(sz_i) / static_cast<double>(nl);

    const std::int64_t n_nz = static_cast<std::int64_t>(nz_c.size());
    if (n_nz > 0) {
        Eigen::Matrix3d ata = Eigen::Matrix3d::Zero();
        const double four_pi2 = kTwoPi * kTwoPi;
        for (std::int64_t m = 0; m < n_nz; ++m) {
            const double w2 = std::max(std::abs(nz_c[static_cast<std::size_t>(m)]), 1e-12);
            const double d0 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 0)]);
            const double d1 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 1)]);
            const double d2 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 2)]);
            ata(0, 0) += w2 * d0 * d0;
            ata(0, 1) += w2 * d0 * d1;
            ata(0, 2) += w2 * d0 * d2;
            ata(1, 1) += w2 * d1 * d1;
            ata(1, 2) += w2 * d1 * d2;
            ata(2, 2) += w2 * d2 * d2;
        }
        ata(1, 0) = ata(0, 1);
        ata(2, 0) = ata(0, 2);
        ata(2, 1) = ata(1, 2);
        ata *= four_pi2;

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(ata);
        if (eig.info() == Eigen::Success) {
            const Eigen::Vector3d evals = eig.eigenvalues();
            const Eigen::Matrix3d evecs = eig.eigenvectors();
            const double lam_max = evals.maxCoeff();
            const double lam_thresh = 1e-12 * lam_max;
            const double max_st0 = 0.55 / static_cast<double>(nh);
            const double max_st1 = 0.55 / static_cast<double>(nk);
            const double max_st2 = 0.55 / static_cast<double>(nl);

            if (lam_max > 0.0) {
                for (int step = 0; step < 2; ++step) {
                    Eigen::Vector3d atb = Eigen::Vector3d::Zero();
                    for (std::int64_t m = 0; m < n_nz; ++m) {
                        const double d0 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 0)]);
                        const double d1 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 1)]);
                        const double d2 = static_cast<double>(nz_dh[static_cast<std::size_t>(m * 3 + 2)]);
                        const double ang = -kTwoPi * (d0 * sh0 + d1 * sh1 + d2 * sh2);
                        const std::complex<double> rot(std::cos(ang), std::sin(ang));
                        const std::complex<double> z = nz_c[static_cast<std::size_t>(m)] * rot;
                        const double res_ang = std::atan2(z.imag(), z.real());
                        const double w2 = std::max(std::abs(nz_c[static_cast<std::size_t>(m)]), 1e-12);
                        const double wr = w2 * res_ang;
                        atb(0) += d0 * wr;
                        atb(1) += d1 * wr;
                        atb(2) += d2 * wr;
                    }
                    atb *= kTwoPi;

                    Eigen::Vector3d d_sh = Eigen::Vector3d::Zero();
                    for (int k_e = 0; k_e < 3; ++k_e) {
                        if (evals(k_e) >= lam_thresh) {
                            d_sh += (evecs.col(k_e).dot(atb) / evals(k_e)) * evecs.col(k_e);
                        }
                    }
                    if (std::isfinite(d_sh(0)) && std::isfinite(d_sh(1)) && std::isfinite(d_sh(2))) {
                        sh0 = mod1(sh0 + std::clamp(d_sh(0), -max_st0, max_st0));
                        sh1 = mod1(sh1 + std::clamp(d_sh(1), -max_st1, max_st1));
                        sh2 = mod1(sh2 + std::clamp(d_sh(2), -max_st2, max_st2));
                    }
                }
            }
        }
    }

    return std::make_tuple(sh0, sh1, sh2);
}

std::tuple<double, double, double> find_best_origin_shift_native(
    const NbArray1DConst<std::complex<double>>& f_p1_vals,
    const NbArray1DConst<std::int64_t>& p_i0,
    const NbArray1DConst<std::int64_t>& p_ij,
    const NbArray1DConst<std::uint8_t>& p_conj0,
    const NbArray1DConst<std::uint8_t>& p_conjj,
    const NbArray1DConst<std::complex<double>>& p_phs_j,
    const NbArray2DConst<std::int64_t>& p_dh,
    std::int64_t nh,
    std::int64_t nk,
    std::int64_t nl
) {
    check_ptr_1d(f_p1_vals, "f_p1_vals");
    check_ptr_1d(p_i0, "p_i0");
    check_ptr_1d(p_ij, "p_ij");
    check_ptr_1d(p_conj0, "p_conj0");
    check_ptr_1d(p_conjj, "p_conjj");
    check_ptr_1d(p_phs_j, "p_phs_j");
    check_ptr_2d(p_dh, "p_dh");

    const std::int64_t n_pairs = static_cast<std::int64_t>(p_i0.shape(0));
    if (nh < 1 || nk < 1 || nl < 1 ||
        static_cast<std::int64_t>(p_ij.shape(0)) != n_pairs ||
        static_cast<std::int64_t>(p_conj0.shape(0)) != n_pairs ||
        static_cast<std::int64_t>(p_conjj.shape(0)) != n_pairs ||
        static_cast<std::int64_t>(p_phs_j.shape(0)) != n_pairs ||
        static_cast<std::int64_t>(p_dh.shape(0)) != n_pairs ||
        p_dh.shape(1) != 3) {
        throw std::invalid_argument("find_best_origin_shift_native shape mismatch");
    }

    nb::gil_scoped_release release;
    return find_best_origin_shift_impl(
        f_p1_vals.data(), p_i0.data(), p_ij.data(),
        p_conj0.data(), p_conjj.data(), p_phs_j.data(),
        p_dh.data(), n_pairs, nh, nk, nl
    );
}

std::tuple<
    nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<1>, nb::c_contig>,
    double,
    double
>
cf_step_native(
    const NbArray1DConst<std::complex<double>>& e_work_p1,
    NbArray1DMut<double>& p1_e_obs,
    const NbArray1DConst<std::uint8_t>& active_p1,
    const NbArray1DConst<std::uint8_t>& p1_is_obs,
    const NbArray1DConst<std::uint8_t>& p1_is_weak,
    const NbArray1DConst<std::int64_t>& ih_pos,
    const NbArray1DConst<std::int64_t>& ik_pos,
    const NbArray1DConst<std::int64_t>& il_pos,
    const NbArray1DConst<std::int64_t>& ih_neg,
    const NbArray1DConst<std::int64_t>& ik_neg,
    const NbArray1DConst<std::int64_t>& il_neg,
    const NbArray2DConst<std::int64_t>& p1_hkls,
    NbArray3DMut<double>& rho_out,
    double vol,
    double scale_f000,
    double frac_to_flip,
    double user_threshold,
    bool has_user_threshold,
    bool flip_neutron,
    int flip_regime,
    double flip_regime_w,
    bool has_scalar_sb,
    double scalar_sb,
    bool has_insert,
    double insert_v,
    const NbArray1DConst<double>& hm_ref_norm,
    const NbArray1DConst<std::int64_t>& trip_hp,
    const NbArray1DConst<std::int64_t>& trip_offsets,
    const NbArray1DConst<double>& trip_w,
    const NbArray1DConst<std::int64_t>& trip_k_idx,
    const NbArray1DConst<std::int64_t>& trip_k_sgn,
    const NbArray1DConst<std::int64_t>& trip_m_idx,
    const NbArray1DConst<std::int64_t>& trip_m_sgn,
    double t_scale,
    double weak_phase_add_rad,
    double scale_weak,
    const NbArray1DConst<double>& i_obs_a,
    const NbArray2DConst<double>& a_c_eff,
    const NbArray1DConst<double>& a_denom,
    const NbArray1DConst<double>& norm_to_u,
    const NbArray1DConst<double>& mult_u_obs,
    const NbArray1DConst<std::int64_t>& obs_u_idx,
    const NbArray1DConst<std::int64_t>& p1_to_u,
    bool a_near_diag,
    double w_sym,
    bool find_origin,
    bool has_centro,
    const NbArray1DConst<std::complex<double>>& centro_rot_phs,
    const NbArray1DConst<std::int64_t>& flat_orb_idx,
    const NbArray1DConst<std::complex<double>>& flat_orb_phs,
    const NbArray1DConst<std::uint8_t>& flat_orb_conj,
    const NbArray1DConst<std::int64_t>& flat_orb_u,
    const NbArray1DConst<std::int64_t>& orb_starts,
    const NbArray1DConst<std::int64_t>& orb_lens,
    const NbArray1DConst<double>& inv_orb_len,
    const NbArray1DConst<std::int64_t>& p_i0,
    const NbArray1DConst<std::int64_t>& p_ij,
    const NbArray1DConst<std::uint8_t>& p_conj0,
    const NbArray1DConst<std::uint8_t>& p_conjj,
    const NbArray1DConst<std::complex<double>>& p_phs_j,
    const NbArray2DConst<std::int64_t>& p_dh
) {
    check_ptr_1d(e_work_p1, "e_work_p1");
    check_ptr_1d_mut(p1_e_obs, "p1_e_obs");
    check_ptr_1d(active_p1, "active_p1");
    check_ptr_1d(p1_is_obs, "p1_is_obs");
    check_ptr_1d(p1_is_weak, "p1_is_weak");
    check_ptr_1d(ih_pos, "ih_pos");
    check_ptr_1d(ik_pos, "ik_pos");
    check_ptr_1d(il_pos, "il_pos");
    check_ptr_1d(ih_neg, "ih_neg");
    check_ptr_1d(ik_neg, "ik_neg");
    check_ptr_1d(il_neg, "il_neg");
    check_ptr_2d(p1_hkls, "p1_hkls");
    check_ptr_3d_mut(rho_out, "rho_out");
    check_ptr_1d(hm_ref_norm, "hm_ref_norm");
    check_ptr_1d(trip_hp, "trip_hp");
    check_ptr_1d(trip_offsets, "trip_offsets");
    check_ptr_1d(trip_w, "trip_w");
    check_ptr_1d(trip_k_idx, "trip_k_idx");
    check_ptr_1d(trip_k_sgn, "trip_k_sgn");
    check_ptr_1d(trip_m_idx, "trip_m_idx");
    check_ptr_1d(trip_m_sgn, "trip_m_sgn");
    check_ptr_1d(i_obs_a, "i_obs_a");
    check_ptr_2d(a_c_eff, "a_c_eff");
    check_ptr_1d(a_denom, "a_denom");
    check_ptr_1d(norm_to_u, "norm_to_u");
    check_ptr_1d(mult_u_obs, "mult_u_obs");
    check_ptr_1d(obs_u_idx, "obs_u_idx");
    check_ptr_1d(p1_to_u, "p1_to_u");
    check_ptr_1d(centro_rot_phs, "centro_rot_phs");
    check_ptr_1d(flat_orb_idx, "flat_orb_idx");
    check_ptr_1d(flat_orb_phs, "flat_orb_phs");
    check_ptr_1d(flat_orb_conj, "flat_orb_conj");
    check_ptr_1d(flat_orb_u, "flat_orb_u");
    check_ptr_1d(orb_starts, "orb_starts");
    check_ptr_1d(orb_lens, "orb_lens");
    check_ptr_1d(inv_orb_len, "inv_orb_len");
    check_ptr_1d(p_i0, "p_i0");
    check_ptr_1d(p_ij, "p_ij");
    check_ptr_1d(p_conj0, "p_conj0");
    check_ptr_1d(p_conjj, "p_conjj");
    check_ptr_1d(p_phs_j, "p_phs_j");
    check_ptr_2d(p_dh, "p_dh");

    const std::int64_t n_p1 = static_cast<std::int64_t>(e_work_p1.shape(0));
    const std::int64_t nh = static_cast<std::int64_t>(rho_out.shape(0));
    const std::int64_t nk = static_cast<std::int64_t>(rho_out.shape(1));
    const std::int64_t nl = static_cast<std::int64_t>(rho_out.shape(2));
    if (nh < 1 || nk < 1 || nl < 1 ||
        static_cast<std::int64_t>(p1_e_obs.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(active_p1.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(p1_is_obs.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(p1_is_weak.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(ih_pos.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(ik_pos.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(il_pos.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(ih_neg.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(ik_neg.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(il_neg.shape(0)) != n_p1 ||
        static_cast<std::int64_t>(p1_hkls.shape(0)) != n_p1 ||
        p1_hkls.shape(1) != 3) {
        throw std::invalid_argument("cf_step_native shape mismatch");
    }

    auto e_next_p1 = make_numpy_1d<std::complex<double>>(static_cast<std::size_t>(n_p1));
    double r1_cur = 1.0;
    double delta = 0.0;

    {
        nb::gil_scoped_release release;
        const std::int64_t n_vox = nh * nk * nl;
        const std::int64_t nl_h = nl / 2 + 1;
        const std::size_t half_sz = static_cast<std::size_t>(nh) * static_cast<std::size_t>(nk) * static_cast<std::size_t>(nl_h);
        const std::size_t n_vox_u = static_cast<std::size_t>(n_vox);

        const std::complex<double>* ew_ptr = e_work_p1.data();
        double* eobs_ptr = p1_e_obs.data();
        const std::uint8_t* act_ptr = active_p1.data();
        const std::uint8_t* obs_ptr = p1_is_obs.data();
        const std::uint8_t* wk_ptr = p1_is_weak.data();
        const std::int64_t* ihp = ih_pos.data();
        const std::int64_t* ikp = ik_pos.data();
        const std::int64_t* ilp = il_pos.data();
        const std::int64_t* ihn = ih_neg.data();
        const std::int64_t* ikn = ik_neg.data();
        const std::int64_t* iln = il_neg.data();
        double* rho = rho_out.data();

        // 1. Place E_work on half-complex grid & IFFT to direct space
        thread_local std::vector<std::complex<double>> f_half;
        f_half.assign(half_sz, std::complex<double>(0.0, 0.0));
        f_half[0] = std::complex<double>(scale_f000, 0.0);
        for (std::int64_t p = 0; p < n_p1; ++p) {
            if (!act_ptr[p]) continue;
            const std::complex<double> ew = ew_ptr[p];
            if (ilp[p] <= nl / 2) {
                f_half[static_cast<std::size_t>((ihp[p] * nk + ikp[p]) * nl_h + ilp[p])] = ew;
            }
            if (iln[p] <= nl / 2) {
                f_half[static_cast<std::size_t>((ihn[p] * nk + ikn[p]) * nl_h + iln[p])] = std::conj(ew);
            }
        }
        ifft3d_half_to_real_parallel(f_half.data(), rho, nh, nk, nl, 1.0 / vol);

        // Optional histogram matching
        if (static_cast<std::int64_t>(hm_ref_norm.shape(0)) == n_vox) {
            double sum_r = 0.0;
            for (std::size_t i = 0; i < n_vox_u; ++i) sum_r += rho[i];
            const double rho_mean = sum_r / static_cast<double>(n_vox);
            double var_r = 0.0;
            for (std::size_t i = 0; i < n_vox_u; ++i) {
                const double d = rho[i] - rho_mean;
                var_r += d * d;
            }
            const double rho_std = std::sqrt(var_r / static_cast<double>(n_vox));
            if (rho_std > 1e-12) {
                std::vector<std::size_t> order(n_vox_u);
                for (std::size_t i = 0; i < n_vox_u; ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [rho](std::size_t a, std::size_t b) {
                    return rho[a] < rho[b];
                });
                const double* ref_n = hm_ref_norm.data();
                for (std::size_t r = 0; r < n_vox_u; ++r) {
                    rho[order[r]] = rho_mean + rho_std * ref_n[r];
                }
            }
        }

        // 2. Threshold delta (exact np.quantile linear interpolation via nth_element)
        if (has_user_threshold) {
            delta = user_threshold;
        } else {
            thread_local std::vector<double> qbuf;
            qbuf.resize(n_vox_u);
            if (flip_neutron) {
                for (std::size_t i = 0; i < n_vox_u; ++i) qbuf[i] = std::abs(rho[i]);
            } else {
                std::memcpy(qbuf.data(), rho, n_vox_u * sizeof(double));
            }
            const double v_idx = std::clamp(frac_to_flip, 0.0, 1.0) * static_cast<double>(n_vox_u - 1);
            const std::size_t i_lo = static_cast<std::size_t>(std::floor(v_idx));
            const std::size_t i_hi = static_cast<std::size_t>(std::ceil(v_idx));
            const double gamma = v_idx - static_cast<double>(i_lo);
            std::nth_element(qbuf.begin(), qbuf.begin() + static_cast<std::ptrdiff_t>(i_lo), qbuf.end());
            delta = qbuf[i_lo];
            if (i_hi > i_lo && gamma > 0.0) {
                const double v_hi = *std::min_element(qbuf.begin() + static_cast<std::ptrdiff_t>(i_lo + 1), qbuf.end());
                delta += gamma * (v_hi - delta);
            }
        }

        // Flip & build rho_pos
        double rho_max = 1e-12;
        if (has_insert) {
            for (std::size_t i = 0; i < n_vox_u; ++i) {
                if (rho[i] > rho_max) rho_max = rho[i];
            }
        }
        const double ins_thresh = insert_v * rho_max;
        const double ins_scale = 1.0 + 0.1 * std::min(insert_v, 1.0);
        const double below_mult = (flip_regime == 2)
            ? (flip_regime_w - 1.0)
            : ((flip_regime == 3)
                ? -(1.0 - 0.5 * flip_regime_w)
                : (has_scalar_sb ? scalar_sb : -1.0));
        const double above_mult = (flip_regime == 3) ? (1.0 + 0.25 * flip_regime_w) : 1.0;

        thread_local std::vector<double> rho_flip;
        thread_local std::vector<double> rho_pos;
        rho_flip.resize(n_vox_u);
        rho_pos.resize(n_vox_u);
        double* __restrict rf_ptr = rho_flip.data();
        double* __restrict rp_ptr = rho_pos.data();
        const int vthreads = (n_vox >= 4096) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(vthreads) schedule(static)
#endif
        for (std::int64_t i = 0; i < n_vox; ++i) {
            const double rv = rho[i];
            const bool keep = flip_neutron ? (std::abs(rv) >= delta) : (rv >= delta);
            double rf = keep ? (above_mult * rv) : (below_mult * rv);
            if (has_insert && keep && rv >= ins_thresh) {
                rf *= ins_scale;
            }
            rf_ptr[static_cast<std::size_t>(i)] = rf;
            rp_ptr[static_cast<std::size_t>(i)] = keep ? rv : 0.0;
        }

        // 3. Forward 3D FFT of rho_flip -> e_calc_p1
        const double fwd_scale = vol / static_cast<double>(n_vox);
        fft3d_real_to_half_parallel(rho_flip.data(), f_half.data(), nh, nk, nl, fwd_scale);

        auto read_p1_from_half = [&](std::int64_t p) -> std::complex<double> {
            if (ilp[p] <= nl / 2) {
                return f_half[static_cast<std::size_t>((ihp[p] * nk + ikp[p]) * nl_h + ilp[p])];
            }
            return std::conj(f_half[static_cast<std::size_t>((ihn[p] * nk + ikn[p]) * nl_h + iln[p])]);
        };

        thread_local std::vector<std::complex<double>> e_calc_p1;
        e_calc_p1.resize(static_cast<std::size_t>(n_p1));
        for (std::int64_t p = 0; p < n_p1; ++p) {
            e_calc_p1[static_cast<std::size_t>(p)] = read_p1_from_half(p);
        }

        // 4. Forward 3D FFT of rho_pos -> R1_cur
        fft3d_real_to_half_parallel(rho_pos.data(), f_half.data(), nh, nk, nl, fwd_scale);
        double num_kk = 0.0, den_kk = 0.0, sum_ref = 0.0;
        std::int64_t n_obs_act = 0;
        thread_local std::vector<double> ec_obs_abs;
        ec_obs_abs.resize(static_cast<std::size_t>(n_p1));
        for (std::int64_t p = 0; p < n_p1; ++p) {
            if (obs_ptr[p] && act_ptr[p]) {
                const double ec = std::abs(read_p1_from_half(p));
                const double er = eobs_ptr[p];
                ec_obs_abs[static_cast<std::size_t>(p)] = ec;
                num_kk += er * ec;
                den_kk += ec * ec;
                sum_ref += er;
                ++n_obs_act;
            }
        }
        if (den_kk > 1e-14 && n_obs_act > 0) {
            const double k_sc = num_kk / den_kk;
            double diff_sum = 0.0;
            for (std::int64_t p = 0; p < n_p1; ++p) {
                if (obs_ptr[p] && act_ptr[p]) {
                    diff_sum += std::abs(eobs_ptr[p] - k_sc * ec_obs_abs[static_cast<std::size_t>(p)]);
                }
            }
            r1_cur = diff_sum / std::max(sum_ref, 1e-12);
        } else {
            r1_cur = 1.0;
        }

        // 5. Phase extraction + Tangent + weak shift
        thread_local std::vector<double> phi_new;
        phi_new.resize(static_cast<std::size_t>(n_p1));
        for (std::int64_t p = 0; p < n_p1; ++p) {
            const std::complex<double> ec = e_calc_p1[static_cast<std::size_t>(p)];
            phi_new[static_cast<std::size_t>(p)] = std::atan2(ec.imag(), ec.real());
        }

        const std::int64_t n_trip_h = static_cast<std::int64_t>(trip_hp.shape(0));
        if (n_trip_h > 0 && t_scale > 1e-6) {
            thread_local std::vector<double> cos_phi, sin_phi;
            cos_phi.resize(static_cast<std::size_t>(n_p1));
            sin_phi.resize(static_cast<std::size_t>(n_p1));
            for (std::int64_t p = 0; p < n_p1; ++p) {
                const double ph = phi_new[static_cast<std::size_t>(p)];
                cos_phi[static_cast<std::size_t>(p)] = std::cos(ph);
                sin_phi[static_cast<std::size_t>(p)] = std::sin(ph);
            }
            const std::int64_t* hp_arr = trip_hp.data();
            const std::int64_t* toff = trip_offsets.data();
            const double* tw = trip_w.data();
            const std::int64_t* tk = trip_k_idx.data();
            const std::int64_t* tks = trip_k_sgn.data();
            const std::int64_t* tm = trip_m_idx.data();
            const std::int64_t* tms = trip_m_sgn.data();
            for (std::int64_t ti = 0; ti < n_trip_h; ++ti) {
                const std::int64_t hp_i = hp_arr[ti];
                double sv = 0.0, cv = 0.0;
                for (std::int64_t e = toff[ti]; e < toff[ti + 1]; ++e) {
                    const std::size_t ki = static_cast<std::size_t>(tk[e]);
                    const std::size_t mi = static_cast<std::size_t>(tm[e]);
                    const double sk = static_cast<double>(tks[e]);
                    const double sm = static_cast<double>(tms[e]);
                    const double ck = cos_phi[ki];
                    const double s_k = sk * sin_phi[ki];
                    const double cm = cos_phi[mi];
                    const double s_m = sm * sin_phi[mi];
                    sv += tw[e] * (s_k * cm + ck * s_m);
                    cv += tw[e] * (ck * cm - s_k * s_m);
                }
                if (std::abs(sv) + std::abs(cv) > 1e-12) {
                    const double phi_tan = std::atan2(sv, cv);
                    const double x = phi_tan - phi_new[static_cast<std::size_t>(hp_i)] + kPi;
                    const double d_phi = x - kTwoPi * std::floor(x / kTwoPi) - kPi;
                    const double updated = phi_new[static_cast<std::size_t>(hp_i)] + t_scale * d_phi;
                    phi_new[static_cast<std::size_t>(hp_i)] = updated;
                    cos_phi[static_cast<std::size_t>(hp_i)] = std::cos(updated);
                    sin_phi[static_cast<std::size_t>(hp_i)] = std::sin(updated);
                }
            }
        }

        if (std::abs(weak_phase_add_rad) > 1e-12) {
            for (std::int64_t p = 0; p < n_p1; ++p) {
                if (wk_ptr[p]) {
                    phi_new[static_cast<std::size_t>(p)] += weak_phase_add_rad;
                }
            }
        }

        // 6. Optional powder A-matrix partitioning
        const std::int64_t n_obs_u = static_cast<std::int64_t>(i_obs_a.shape(0));
        if (n_obs_u > 0) {
            const std::int64_t n_total = static_cast<std::int64_t>(norm_to_u.shape(0));
            const double* norm_u = norm_to_u.data();
            const std::int64_t* f_orb_idx = flat_orb_idx.data();
            const std::int64_t* o_starts = orb_starts.data();
            const std::int64_t* o_lens = orb_lens.data();
            const double* inv_ol = inv_orb_len.data();
            const std::int64_t* o_u_idx = obs_u_idx.data();
            const double* m_u_obs = mult_u_obs.data();
            const double* iobs_a_ptr = i_obs_a.data();

            std::vector<double> f_calc_u(static_cast<std::size_t>(n_total), 0.0);
            if (flat_orb_idx.shape(0) > 0) {
                for (std::int64_t u = 0; u < n_total; ++u) {
                    const std::int64_t st = o_starts[u];
                    const std::int64_t ln = o_lens[u];
                    double acc = 0.0;
                    for (std::int64_t j = 0; j < ln; ++j) {
                        acc += std::abs(e_calc_p1[static_cast<std::size_t>(f_orb_idx[st + j])]);
                    }
                    f_calc_u[static_cast<std::size_t>(u)] = acc * inv_ol[u] * norm_u[u];
                }
            }

            std::vector<double> i_part(static_cast<std::size_t>(n_obs_u));
            if (a_near_diag) {
                for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                    i_part[static_cast<std::size_t>(oi)] = iobs_a_ptr[oi];
                }
            } else {
                double sum_calc = 0.0, sum_obs = 0.0;
                std::vector<double> i_calc_obs(static_cast<std::size_t>(n_obs_u));
                for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                    const double fc = f_calc_u[static_cast<std::size_t>(o_u_idx[oi])];
                    const double ic = m_u_obs[oi] * fc * fc;
                    i_calc_obs[static_cast<std::size_t>(oi)] = ic;
                    sum_calc += ic;
                    sum_obs += iobs_a_ptr[oi];
                }
                const double scale_a = (sum_calc > 1e-12) ? (sum_obs / sum_calc) : 1.0;
                for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                    i_part[static_cast<std::size_t>(oi)] = std::max(0.0, i_calc_obs[static_cast<std::size_t>(oi)] * scale_a);
                }
                const double* c_eff = a_c_eff.data();
                const double* aden = a_denom.data();
                std::vector<double> diff(static_cast<std::size_t>(n_obs_u));
                for (int sw = 0; sw < 4; ++sw) {
                    for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                        diff[static_cast<std::size_t>(oi)] = i_part[static_cast<std::size_t>(oi)] - iobs_a_ptr[oi];
                    }
                    for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                        const double* row = c_eff + oi * n_obs_u;
                        double g = 0.0;
                        for (std::int64_t oj = 0; oj < n_obs_u; ++oj) {
                            g += row[oj] * diff[static_cast<std::size_t>(oj)];
                        }
                        i_part[static_cast<std::size_t>(oi)] = std::max(
                            0.0, i_part[static_cast<std::size_t>(oi)] - 0.75 * (g / aden[oi])
                        );
                    }
                }
            }

            std::vector<double> e_obs_u_new(static_cast<std::size_t>(n_total), 0.0);
            for (std::int64_t oi = 0; oi < n_obs_u; ++oi) {
                const std::int64_t u = o_u_idx[oi];
                const double fp_obs = std::sqrt(i_part[static_cast<std::size_t>(oi)] / std::max(1.0, m_u_obs[oi]));
                e_obs_u_new[static_cast<std::size_t>(u)] = fp_obs / norm_u[u];
            }
            const std::int64_t* p1u = p1_to_u.data();
            for (std::int64_t p = 0; p < n_p1; ++p) {
                if (obs_ptr[p]) {
                    eobs_ptr[p] = e_obs_u_new[static_cast<std::size_t>(p1u[p])];
                }
            }
        }

        std::complex<double>* enext = e_next_p1.data();
        for (std::int64_t p = 0; p < n_p1; ++p) {
            double amp = obs_ptr[p] ? eobs_ptr[p] : std::abs(e_calc_p1[static_cast<std::size_t>(p)]);
            if (wk_ptr[p]) {
                amp *= scale_weak;
            }
            const double ph = phi_new[static_cast<std::size_t>(p)];
            enext[p] = amp * std::complex<double>(std::cos(ph), std::sin(ph));
        }

        // 7. Symmetry obey + origin shift + centrosymmetric -I
        if (w_sym > 1e-6 && (flat_orb_idx.shape(0) > 0 || has_centro)) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            if (find_origin && p_i0.shape(0) > 0) {
                std::tie(sx, sy, sz) = find_best_origin_shift_impl(
                    enext, p_i0.data(), p_ij.data(),
                    p_conj0.data(), p_conjj.data(), p_phs_j.data(),
                    p_dh.data(), static_cast<std::int64_t>(p_i0.shape(0)),
                    nh, nk, nl
                );
            }

            const std::int64_t* hkls_ptr = p1_hkls.data();
            std::vector<std::complex<double>> shift_phs(static_cast<std::size_t>(n_p1));
            std::vector<std::complex<double>> e_sym_p1(static_cast<std::size_t>(n_p1));
            for (std::int64_t p = 0; p < n_p1; ++p) {
                const double ang = -kTwoPi * (
                    static_cast<double>(hkls_ptr[p * 3 + 0]) * sx
                    + static_cast<double>(hkls_ptr[p * 3 + 1]) * sy
                    + static_cast<double>(hkls_ptr[p * 3 + 2]) * sz
                );
                const std::complex<double> sp(std::cos(ang), std::sin(ang));
                shift_phs[static_cast<std::size_t>(p)] = sp;
                e_sym_p1[static_cast<std::size_t>(p)] = enext[p] * sp;
            }

            const std::int64_t n_flat = static_cast<std::int64_t>(flat_orb_idx.shape(0));
            if (n_flat > 0) {
                const std::int64_t n_total = static_cast<std::int64_t>(orb_starts.shape(0));
                const std::int64_t* f_orb_idx = flat_orb_idx.data();
                const std::complex<double>* f_orb_phs = flat_orb_phs.data();
                const std::uint8_t* f_orb_conj = flat_orb_conj.data();
                const std::int64_t* o_starts = orb_starts.data();
                const std::int64_t* o_lens = orb_lens.data();
                const double* inv_ol = inv_orb_len.data();

                std::vector<std::complex<double>> e_shifted(e_sym_p1);
                for (std::int64_t u = 0; u < n_total; ++u) {
                    const std::int64_t st = o_starts[u];
                    const std::int64_t ln = o_lens[u];
                    std::complex<double> acc(0.0, 0.0);
                    for (std::int64_t j = 0; j < ln; ++j) {
                        const std::int64_t pidx = f_orb_idx[st + j];
                        const std::complex<double> v = f_orb_conj[st + j]
                            ? std::conj(e_shifted[static_cast<std::size_t>(pidx)])
                            : e_shifted[static_cast<std::size_t>(pidx)];
                        acc += v * std::conj(f_orb_phs[st + j]);
                    }
                    const std::complex<double> fu = acc * inv_ol[u];
                    for (std::int64_t j = 0; j < ln; ++j) {
                        const std::int64_t pidx = f_orb_idx[st + j];
                        const std::complex<double> recon = fu * f_orb_phs[st + j];
                        e_sym_p1[static_cast<std::size_t>(pidx)] = f_orb_conj[st + j] ? std::conj(recon) : recon;
                    }
                }
            }

            if (has_centro && static_cast<std::int64_t>(centro_rot_phs.shape(0)) == n_p1) {
                const std::complex<double>* crp = centro_rot_phs.data();
                for (std::int64_t p = 0; p < n_p1; ++p) {
                    const std::complex<double> wc = e_sym_p1[static_cast<std::size_t>(p)] * crp[p];
                    const double sgn = (wc.real() >= 0.0) ? 1.0 : -1.0;
                    e_sym_p1[static_cast<std::size_t>(p)] = (std::abs(wc) * sgn) * std::conj(crp[p]);
                }
            }

            const double one_m_w = 1.0 - w_sym;
            for (std::int64_t p = 0; p < n_p1; ++p) {
                const std::complex<double> e_sym_back = e_sym_p1[static_cast<std::size_t>(p)] * std::conj(shift_phs[static_cast<std::size_t>(p)]);
                const std::complex<double> blended = one_m_w * enext[p] + w_sym * e_sym_back;
                if (obs_ptr[p]) {
                    const double ang = std::atan2(blended.imag(), blended.real());
                    enext[p] = eobs_ptr[p] * std::complex<double>(std::cos(ang), std::sin(ang));
                } else {
                    enext[p] = blended;
                }
            }
        }
    }

    return std::make_tuple(e_next_p1, r1_cur, delta);
}

nb::tuple lebail_update_sweeps_native(
    const NbArray1DConst<std::int32_t>& r_idx_arr,
    const NbArray1DConst<std::int32_t>& ilo_arr,
    const NbArray1DConst<std::int32_t>& ihi_arr,
    const NbArray1DConst<std::int64_t>& offs_arr,
    const NbArray1DConst<double>& flat_prof_arr,
    const std::optional<NbArray1DConst<double>>& scale_x_opt,
    const NbArray1DConst<double>& orig_i_arr,
    const NbArray1DConst<double>& init_y_p_arr,
    const NbArray1DConst<double>& y_obs_c_arr,
    const NbArray1DConst<double>& y_bkg_c_arr,
    const NbArray1DConst<double>& y_other_c_arr,
    const NbArray1DConst<bool>& fit_mask_c_arr,
    const std::optional<NbArray1DConst<double>>& w_safe_x_opt,
    std::int64_t n_sweeps,
    double phase_scale,
    double min_intensity,
    double max_ratio,
    bool subtract_bkg,
    bool monotone_guard
) {
    const std::size_t n_sl = r_idx_arr.shape(0);
    const std::size_t n_refl = orig_i_arr.shape(0);
    const std::size_t nx = y_obs_c_arr.shape(0);
    if (ilo_arr.shape(0) != n_sl || ihi_arr.shape(0) != n_sl || offs_arr.shape(0) != n_sl + 1
        || init_y_p_arr.shape(0) != nx || y_bkg_c_arr.shape(0) != nx
        || y_other_c_arr.shape(0) != nx || fit_mask_c_arr.shape(0) != nx) {
        throw std::invalid_argument("lebail_update_sweeps_native: shape mismatch");
    }
    const bool has_sx = scale_x_opt.has_value();
    if (has_sx && scale_x_opt->shape(0) != nx) {
        throw std::invalid_argument("lebail_update_sweeps_native: scale_x shape mismatch");
    }

    auto out_best_i = make_numpy_1d<double>(n_refl);
    auto out_best_y_p = make_numpy_1d<double>(nx);
    double* best_i_ptr = out_best_i.data();
    double* best_yp_ptr = out_best_y_p.data();
    if (n_refl > 0) std::memcpy(best_i_ptr, orig_i_arr.data(), n_refl * sizeof(double));
    if (nx > 0) std::memcpy(best_yp_ptr, init_y_p_arr.data(), nx * sizeof(double));

    bool vetoed_phase = false;
    if (n_refl == 0 || nx == 0 || n_sweeps <= 0) {
        return nb::make_tuple(out_best_i, out_best_y_p, vetoed_phase);
    }

    std::size_t fit_count = 0;
    const bool* fmask_ptr = fit_mask_c_arr.data();
    for (std::size_t x = 0; x < nx; ++x) {
        if (fmask_ptr[x]) ++fit_count;
    }
    if (fit_count == 0) {
        return nb::make_tuple(out_best_i, out_best_y_p, vetoed_phase);
    }

    const bool has_w = w_safe_x_opt.has_value() && w_safe_x_opt->shape(0) == fit_count;
    const double* w_ptr = has_w ? w_safe_x_opt->data() : nullptr;

    {
        nb::gil_scoped_release release;

        const std::int32_t* ridx = r_idx_arr.data();
        const std::int32_t* ilo = ilo_arr.data();
        const std::int32_t* ihi = ihi_arr.data();
        const std::int64_t* offs = offs_arr.data();
        const double* flat = flat_prof_arr.data();
        const double* sx_ptr = has_sx ? scale_x_opt->data() : nullptr;
        const double* orig_i = orig_i_arr.data();
        const double* y_obs = y_obs_c_arr.data();
        const double* y_bkg = y_bkg_c_arr.data();
        const double* y_other = y_other_c_arr.data();

        std::vector<std::size_t> fit_idx;
        fit_idx.reserve(fit_count);
        for (std::size_t x = 0; x < nx; ++x) {
            if (fmask_ptr[x]) fit_idx.push_back(x);
        }

        double y_num_max = 0.0;
        for (std::size_t x = 0; x < nx; ++x) {
            const double y_num_x = subtract_bkg
                ? std::max(y_obs[x] - y_bkg[x], 0.0)
                : std::max(y_obs[x], 0.0);
            if (y_num_x > y_num_max) y_num_max = y_num_x;
        }
        const double denom_floor = std::max(1e-12, 1e-6 * y_num_max);

        auto eval_chi2 = [&](const double* yp) -> double {
            if (!has_w) return 0.0;
            double chi2 = 0.0;
            for (std::size_t m = 0; m < fit_count; ++m) {
                const std::size_t x = fit_idx[m];
                const double r = y_obs[x] - (y_bkg[x] + y_other[x] + yp[x]);
                chi2 += w_ptr[m] * r * r;
            }
            return chi2;
        };

        std::vector<double> cur_i(orig_i, orig_i + n_refl);
        std::vector<double> cur_yp(init_y_p_arr.data(), init_y_p_arr.data() + nx);
        std::vector<double> cand_i(n_refl);
        std::vector<double> cand_yp(nx);
        std::vector<double> damp_i(n_refl);
        std::vector<double> damp_yp(nx);
        std::vector<double> weight_ratio(nx, 0.0);
        std::vector<double> numer(n_refl);
        std::vector<double> denom(n_refl);

        double best_chi2 = has_w ? eval_chi2(best_yp_ptr) : std::numeric_limits<double>::infinity();
        const std::size_t flat_nnz = (n_sl > 0) ? static_cast<std::size_t>(offs[n_sl]) : 0;
        const int nth = (flat_nnz >= 32768 && n_sl >= 64) ? clamp_threads() : 1;

        for (std::int64_t sw = 0; sw < n_sweeps; ++sw) {
            for (std::size_t m = 0; m < fit_count; ++m) {
                const std::size_t x = fit_idx[m];
                const double y_num_x = subtract_bkg
                    ? std::max(y_obs[x] - y_bkg[x], 0.0)
                    : std::max(y_obs[x], 0.0);
                const double y_other_pos = std::max(y_other[x], 0.0);
                const double y_tot_p = cur_yp[x] + y_other_pos;
                const double y_calc_safe = subtract_bkg
                    ? std::max(y_tot_p, denom_floor)
                    : std::max(std::max(y_bkg[x], 0.0) + y_tot_p, denom_floor);
                double rr = y_num_x / y_calc_safe;
                if (max_ratio > 0.0 && rr > max_ratio) rr = max_ratio;
                weight_ratio[x] = rr;
            }

            std::fill(numer.begin(), numer.end(), 0.0);
            std::fill(denom.begin(), denom.end(), 0.0);

            if (nth > 1) {
                std::vector<double> num_tls(static_cast<std::size_t>(nth) * n_refl, 0.0);
                std::vector<double> den_tls(static_cast<std::size_t>(nth) * n_refl, 0.0);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    double* n_loc = num_tls.data() + static_cast<std::size_t>(tid) * n_refl;
                    double* d_loc = den_tls.data() + static_cast<std::size_t>(tid) * n_refl;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                    for (std::ptrdiff_t s = 0; s < static_cast<std::ptrdiff_t>(n_sl); ++s) {
                        const std::int32_t k = ridx[s];
                        if (k < 0 || static_cast<std::size_t>(k) >= n_refl) continue;
                        const std::int32_t lo = std::max<std::int32_t>(0, ilo[s]);
                        const std::int32_t hi = std::min<std::int32_t>(static_cast<std::int32_t>(nx), ihi[s]);
                        const double* p_arr = flat + offs[s] + (lo - ilo[s]);
                        double n_acc = 0.0, d_acc = 0.0;
                        for (std::int32_t x = lo; x < hi; ++x) {
                            const double pval = p_arr[x - lo];
                            if (fmask_ptr[x]) {
                                const double pm = phase_scale * pval * (has_sx ? sx_ptr[x] : 1.0);
                                n_acc += pm * weight_ratio[x];
                                d_acc += pm;
                            }
                        }
                        n_loc[k] += n_acc;
                        d_loc[k] += d_acc;
                    }
                }
                for (int t = 0; t < nth; ++t) {
                    const double* n_loc = num_tls.data() + static_cast<std::size_t>(t) * n_refl;
                    const double* d_loc = den_tls.data() + static_cast<std::size_t>(t) * n_refl;
                    for (std::size_t k = 0; k < n_refl; ++k) {
                        numer[k] += n_loc[k];
                        denom[k] += d_loc[k];
                    }
                }
            } else {
                for (std::size_t s = 0; s < n_sl; ++s) {
                    const std::int32_t k = ridx[s];
                    if (k < 0 || static_cast<std::size_t>(k) >= n_refl) continue;
                    const std::int32_t lo = std::max<std::int32_t>(0, ilo[s]);
                    const std::int32_t hi = std::min<std::int32_t>(static_cast<std::int32_t>(nx), ihi[s]);
                    const double* p_arr = flat + offs[s] + (lo - ilo[s]);
                    double n_acc = 0.0, d_acc = 0.0;
                    for (std::int32_t x = lo; x < hi; ++x) {
                        const double pval = p_arr[x - lo];
                        if (fmask_ptr[x]) {
                            const double pm = phase_scale * pval * (has_sx ? sx_ptr[x] : 1.0);
                            n_acc += pm * weight_ratio[x];
                            d_acc += pm;
                        }
                    }
                    numer[k] += n_acc;
                    denom[k] += d_acc;
                }
            }

            for (std::size_t k = 0; k < n_refl; ++k) {
                cand_i[k] = (denom[k] > 1e-30)
                    ? std::max(cur_i[k] * (numer[k] / denom[k]), min_intensity)
                    : cur_i[k];
            }

            std::fill(cand_yp.begin(), cand_yp.end(), 0.0);
            if (nth > 1) {
                std::vector<double> yp_tls(static_cast<std::size_t>(nth) * nx, 0.0);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    double* y_loc = yp_tls.data() + static_cast<std::size_t>(tid) * nx;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                    for (std::ptrdiff_t s = 0; s < static_cast<std::ptrdiff_t>(n_sl); ++s) {
                        const std::int32_t k = ridx[s];
                        if (k < 0 || static_cast<std::size_t>(k) >= n_refl) continue;
                        const double sc = phase_scale * cand_i[k];
                        if (sc == 0.0) continue;
                        const std::int32_t lo = std::max<std::int32_t>(0, ilo[s]);
                        const std::int32_t hi = std::min<std::int32_t>(static_cast<std::int32_t>(nx), ihi[s]);
                        const double* p_arr = flat + offs[s] + (lo - ilo[s]);
                        for (std::int32_t x = lo; x < hi; ++x) {
                            y_loc[x] += sc * p_arr[x - lo];
                        }
                    }
                }
                for (int t = 0; t < nth; ++t) {
                    const double* y_loc = yp_tls.data() + static_cast<std::size_t>(t) * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        cand_yp[x] += y_loc[x];
                    }
                }
            } else {
                for (std::size_t s = 0; s < n_sl; ++s) {
                    const std::int32_t k = ridx[s];
                    if (k < 0 || static_cast<std::size_t>(k) >= n_refl) continue;
                    const double sc = phase_scale * cand_i[k];
                    if (sc == 0.0) continue;
                    const std::int32_t lo = std::max<std::int32_t>(0, ilo[s]);
                    const std::int32_t hi = std::min<std::int32_t>(static_cast<std::int32_t>(nx), ihi[s]);
                    const double* p_arr = flat + offs[s] + (lo - ilo[s]);
                    for (std::int32_t x = lo; x < hi; ++x) {
                        cand_yp[x] += sc * p_arr[x - lo];
                    }
                }
            }
            if (has_sx) {
                for (std::size_t x = 0; x < nx; ++x) cand_yp[x] *= sx_ptr[x];
            }

            if (monotone_guard && has_w) {
                const double cand_chi2 = eval_chi2(cand_yp.data());
                if (cand_chi2 <= best_chi2) {
                    best_chi2 = cand_chi2;
                    std::memcpy(best_i_ptr, cand_i.data(), n_refl * sizeof(double));
                    std::memcpy(best_yp_ptr, cand_yp.data(), nx * sizeof(double));
                    cur_i.swap(cand_i);
                    cur_yp.swap(cand_yp);
                } else {
                    double numer_ls = 0.0, denom_ls = 0.0;
                    for (std::size_t m = 0; m < fit_count; ++m) {
                        const std::size_t x = fit_idx[m];
                        const double cur_y_w = y_bkg[x] + y_other[x] + cur_yp[x];
                        const double dy_w = cand_yp[x] - cur_yp[x];
                        const double r_w = y_obs[x] - cur_y_w;
                        const double ww = w_ptr[m];
                        denom_ls += ww * dy_w * dy_w;
                        numer_ls += ww * r_w * dy_w;
                    }
                    const double alpha_opt = (denom_ls > 1e-30) ? (numer_ls / denom_ls) : 0.0;
                    bool accepted_damped = false;
                    double alpha = 0.0;
                    if (alpha_opt > 1e-6) {
                        alpha = std::min(1.0, alpha_opt);
                        for (std::size_t k = 0; k < n_refl; ++k) damp_i[k] = cur_i[k] + alpha * (cand_i[k] - cur_i[k]);
                        for (std::size_t x = 0; x < nx; ++x) damp_yp[x] = cur_yp[x] + alpha * (cand_yp[x] - cur_yp[x]);
                        const double damp_chi2 = eval_chi2(damp_yp.data());
                        if (damp_chi2 < best_chi2) {
                            best_chi2 = damp_chi2;
                            std::memcpy(best_i_ptr, damp_i.data(), n_refl * sizeof(double));
                            std::memcpy(best_yp_ptr, damp_yp.data(), nx * sizeof(double));
                            cur_i.swap(damp_i);
                            cur_yp.swap(damp_yp);
                            accepted_damped = true;
                        }
                    }
                    if (sw == 0) {
                        double denom_chk = 0.0, diff_raw = 0.0, diff_acc = 0.0;
                        for (std::size_t k = 0; k < n_refl; ++k) {
                            denom_chk += std::abs(orig_i[k]);
                            diff_raw += std::abs(cand_i[k] - orig_i[k]);
                            diff_acc += std::abs(best_i_ptr[k] - orig_i[k]);
                        }
                        const double den_s = std::max(denom_chk, 1e-12);
                        const double raw_rel = diff_raw / den_s;
                        const double acc_rel = diff_acc / den_s;
                        if ((!accepted_damped && raw_rel >= 0.005)
                            || (alpha < 0.1 && raw_rel >= 0.005 && acc_rel < 0.005)) {
                            vetoed_phase = true;
                        }
                    }
                    break;
                }
            } else {
                std::memcpy(best_i_ptr, cand_i.data(), n_refl * sizeof(double));
                std::memcpy(best_yp_ptr, cand_yp.data(), nx * sizeof(double));
                cur_i.swap(cand_i);
                cur_yp.swap(cand_yp);
            }
        }
    }

    return nb::make_tuple(out_best_i, out_best_y_p, vetoed_phase);
}

namespace {

inline double eval_single_gspec_pts(int kind, const double* pts, std::size_t m, double tol) {
    constexpr double kRad2Deg = 57.2957795130823208768;
    if (kind == 0) {
        if (m < 2) return 0.0;
        const double dx = pts[3] - pts[0];
        const double dy = pts[4] - pts[1];
        const double dz = pts[5] - pts[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    if (kind == 1) {
        if (m < 3) return 0.0;
        const double ax = pts[0] - pts[3], ay = pts[1] - pts[4], az = pts[2] - pts[5];
        const double bx = pts[6] - pts[3], by = pts[7] - pts[4], bz = pts[8] - pts[5];
        const double n10_2 = ax * ax + ay * ay + az * az;
        const double n12_2 = bx * bx + by * by + bz * bz;
        if (n10_2 < 1e-28 || n12_2 < 1e-28) return 0.0;
        double cos_a = (ax * bx + ay * by + az * bz) / std::sqrt(n10_2 * n12_2);
        if (cos_a > 1.0) cos_a = 1.0;
        else if (cos_a < -1.0) cos_a = -1.0;
        return std::acos(cos_a) * kRad2Deg;
    }
    if (kind == 2) {
        if (m < 4) return 0.0;
        const double b1x = pts[3] - pts[0], b1y = pts[4] - pts[1], b1z = pts[5] - pts[2];
        const double b2x = pts[6] - pts[3], b2y = pts[7] - pts[4], b2z = pts[8] - pts[5];
        const double b3x = pts[9] - pts[6], b3y = pts[10] - pts[7], b3z = pts[11] - pts[8];
        const double b2n = std::sqrt(b2x * b2x + b2y * b2y + b2z * b2z);
        if (b2n < 1e-14) return 0.0;
        const double n12x = b1y * b2z - b1z * b2y;
        const double n12y = b1z * b2x - b1x * b2z;
        const double n12z = b1x * b2y - b1y * b2x;
        const double n23x = b2y * b3z - b2z * b3y;
        const double n23y = b2z * b3x - b2x * b3z;
        const double n23z = b2x * b3y - b2y * b3x;
        const double y = (n12x * b3x + n12y * b3y + n12z * b3z) * b2n;
        const double x = n12x * n23x + n12y * n23y + n12z * n23z;
        return std::atan2(y, x) * kRad2Deg;
    }
    // kind == 3: flatten
    if (m < 3) return 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        cx += pts[i * 3 + 0];
        cy += pts[i * 3 + 1];
        cz += pts[i * 3 + 2];
    }
    const double inv_m = 1.0 / static_cast<double>(m);
    cx *= inv_m; cy *= inv_m; cz *= inv_m;
    std::array<double, 192> stack_u;
    std::vector<double> heap_u;
    double* u = stack_u.data();
    if (m * 3 > stack_u.size()) {
        heap_u.resize(m * 3);
        u = heap_u.data();
    }
    for (std::size_t i = 0; i < m; ++i) {
        const double dx = pts[i * 3 + 0] - cx;
        const double dy = pts[i * 3 + 1] - cy;
        const double dz = pts[i * 3 + 2] - cz;
        const double nm = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (nm > 1e-14) {
            const double inv_nm = 1.0 / nm;
            u[i * 3 + 0] = dx * inv_nm;
            u[i * 3 + 1] = dy * inv_nm;
            u[i * 3 + 2] = dz * inv_nm;
        } else {
            u[i * 3 + 0] = 0.0;
            u[i * 3 + 1] = 0.0;
            u[i * 3 + 2] = 0.0;
        }
    }
    const double t_val = (tol > 0.0) ? tol : 0.0;
    double total_ex2 = 0.0;
    for (std::size_t i = 0; i + 2 < m; ++i) {
        const double uix = u[i * 3 + 0], uiy = u[i * 3 + 1], uiz = u[i * 3 + 2];
        for (std::size_t j = i + 1; j + 1 < m; ++j) {
            const double ujx = u[j * 3 + 0], ujy = u[j * 3 + 1], ujz = u[j * 3 + 2];
            const double crx = uiy * ujz - uiz * ujy;
            const double cry = uiz * ujx - uix * ujz;
            const double crz = uix * ujy - uiy * ujx;
            for (std::size_t k = j + 1; k < m; ++k) {
                const double vol = std::abs(crx * u[k * 3 + 0] + cry * u[k * 3 + 1] + crz * u[k * 3 + 2]);
                const double ex = vol - t_val;
                if (ex > 0.0) total_ex2 += ex * ex;
            }
        }
    }
    return (6.0 / static_cast<double>(m * (m - 1) * (m - 2))) * total_ex2;
}

}  // namespace

nb::tuple eval_gspec_batch_native(
    const NbArray2DConst<double>& sites_frac,
    const NbArray2DConst<double>& l_mat,
    const NbArray3DConst<double>& sg_r,
    const NbArray2DConst<double>& sg_t,
    const NbArray1DConst<std::int32_t>& term_kinds,
    const NbArray1DConst<double>& term_tols,
    const NbArray1DConst<std::int32_t>& term_offs,
    const NbArray1DConst<std::int32_t>& pt_site_idx,
    const NbArray1DConst<std::int32_t>& pt_op_idx,
    const NbArray2DConst<double>& pt_shifts,
    bool need_derivs,
    const NbArray1DConst<std::uint8_t>& site_has_jac,
    const NbArray3DConst<double>& s_jacs,
    double h_fd
) {
    const std::size_t n_sites = sites_frac.shape(0);
    const std::size_t n_ops = sg_r.shape(0);
    const std::size_t n_terms = term_kinds.shape(0);
    const std::size_t p_cnt = need_derivs ? s_jacs.shape(2) : 0;
    if (sites_frac.shape(1) != 3 || l_mat.shape(0) != 3 || l_mat.shape(1) != 3 ||
        sg_r.shape(1) != 3 || sg_r.shape(2) != 3 || sg_t.shape(0) != n_ops || sg_t.shape(1) != 3 ||
        term_tols.shape(0) != n_terms || term_offs.shape(0) != n_terms + 1 ||
        pt_op_idx.shape(0) != pt_site_idx.shape(0) ||
        pt_shifts.shape(0) != pt_site_idx.shape(0) || pt_shifts.shape(1) != 3) {
        throw std::invalid_argument("eval_gspec_batch_native shape mismatch");
    }
    if (need_derivs && (site_has_jac.shape(0) != n_sites || s_jacs.shape(0) != n_sites || s_jacs.shape(1) != 3)) {
        throw std::invalid_argument("eval_gspec_batch_native s_jacs shape mismatch");
    }

    auto out_vals = make_numpy_1d<double>(n_terms);
    auto out_grads = make_numpy_2d<double>(need_derivs ? n_terms : 0, p_cnt);
    auto out_hdiag = make_numpy_2d<double>(need_derivs ? n_terms : 0, p_cnt);
    if (n_terms == 0) {
        return nb::make_tuple(out_vals, out_grads, out_hdiag);
    }

    {
        nb::gil_scoped_release release;
        const double* sf = sites_frac.data();
        const double* L = l_mat.data();
        const double* R = sg_r.data();
        const double* T = sg_t.data();
        const std::int32_t* kinds = term_kinds.data();
        const double* tols = term_tols.data();
        const std::int32_t* offs = term_offs.data();
        const std::int32_t* p_si = pt_site_idx.data();
        const std::int32_t* p_op = pt_op_idx.data();
        const double* p_sh = pt_shifts.data();
        const std::uint8_t* shj = need_derivs ? site_has_jac.data() : nullptr;
        const double* jptr = need_derivs ? s_jacs.data() : nullptr;

        double* vp_out = out_vals.data();
        double* gp_out = need_derivs ? out_grads.data() : nullptr;
        double* hp_out = need_derivs ? out_hdiag.data() : nullptr;

        // Precompute L * R_op for fast Cartesian deltas: LR_op[op * 9 + row * 3 + ax]
        std::vector<double> lr_ops(n_ops * 9);
        for (std::size_t op = 0; op < n_ops; ++op) {
            const double* rop = R + op * 9;
            double* dst = lr_ops.data() + op * 9;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    dst[r * 3 + c] =
                        L[r * 3 + 0] * rop[0 * 3 + c] +
                        L[r * 3 + 1] * rop[1 * 3 + c] +
                        L[r * 3 + 2] * rop[2 * 3 + c];
                }
            }
        }

        const double inv_2h = 0.5 / h_fd;
        const double inv_h2 = 1.0 / (h_fd * h_fd);

        for (std::size_t t = 0; t < n_terms; ++t) {
            const std::int32_t b = offs[t];
            const std::int32_t e = offs[t + 1];
            const std::size_t m = (e > b) ? static_cast<std::size_t>(e - b) : 0;
            const int kd = kinds[t];
            const double tl = tols[t];
            std::array<double, 192> stack_pts, stack_p, stack_m;
            std::vector<double> heap_pts, heap_p, heap_m;
            double* pts0 = stack_pts.data();
            double* ptsp = stack_p.data();
            double* ptsm = stack_m.data();
            if (m * 3 > stack_pts.size()) {
                heap_pts.resize(m * 3);
                heap_p.resize(m * 3);
                heap_m.resize(m * 3);
                pts0 = heap_pts.data();
                ptsp = heap_p.data();
                ptsm = heap_m.data();
            }
            for (std::size_t k = 0; k < m; ++k) {
                const std::size_t idx = static_cast<std::size_t>(b) + k;
                const std::size_t si = static_cast<std::size_t>(p_si[idx]);
                const std::size_t op = static_cast<std::size_t>(p_op[idx]);
                const double fx = sf[si * 3 + 0], fy = sf[si * 3 + 1], fz = sf[si * 3 + 2];
                const double* rop = R + op * 9;
                const double* top = T + op * 3;
                const double* sop = p_sh + idx * 3;
                const double gx = rop[0] * fx + rop[1] * fy + rop[2] * fz + top[0] + sop[0];
                const double gy = rop[3] * fx + rop[4] * fy + rop[5] * fz + top[1] + sop[1];
                const double gz = rop[6] * fx + rop[7] * fy + rop[8] * fz + top[2] + sop[2];
                pts0[k * 3 + 0] = L[0] * gx + L[1] * gy + L[2] * gz;
                pts0[k * 3 + 1] = L[3] * gx + L[4] * gy + L[5] * gz;
                pts0[k * 3 + 2] = L[6] * gx + L[7] * gy + L[8] * gz;
            }
            const double v0 = eval_single_gspec_pts(kd, pts0, m, tl);
            vp_out[t] = v0;

            if (!need_derivs || p_cnt == 0) continue;

            double* g_row = gp_out + t * p_cnt;
            double* h_row = hp_out + t * p_cnt;
            std::fill_n(g_row, p_cnt, 0.0);
            std::fill_n(h_row, p_cnt, 0.0);

            std::array<std::int32_t, 64> stack_us;
            std::vector<std::int32_t> heap_us;
            std::size_t n_us = 0;
            for (std::size_t k = 0; k < m; ++k) {
                const std::int32_t si = p_si[static_cast<std::size_t>(b) + k];
                if (si < 0 || static_cast<std::size_t>(si) >= n_sites || !shj[si]) continue;
                bool dup = false;
                for (std::size_t q = 0; q < n_us; ++q) {
                    if (stack_us[q] == si) { dup = true; break; }
                }
                if (!dup) {
                    if (n_us < stack_us.size()) {
                        stack_us[n_us++] = si;
                    } else {
                        if (heap_us.empty()) heap_us.assign(stack_us.begin(), stack_us.end());
                        bool dup_h = false;
                        for (auto qv : heap_us) { if (qv == si) { dup_h = true; break; } }
                        if (!dup_h) heap_us.push_back(si);
                        ++n_us;
                    }
                }
            }
            const std::int32_t* us_ptr = heap_us.empty() ? stack_us.data() : heap_us.data();
            const std::size_t us_cnt = heap_us.empty() ? n_us : heap_us.size();

            if (kd == 0 && m >= 2 && v0 > 1e-12) {
                const double inv_v0 = 1.0 / v0;
                const double ux = (pts0[3] - pts0[0]) * inv_v0;
                const double uy = (pts0[4] - pts0[1]) * inv_v0;
                const double uz = (pts0[5] - pts0[2]) * inv_v0;
                for (std::size_t ui = 0; ui < us_cnt; ++ui) {
                    const std::size_t u_si = static_cast<std::size_t>(us_ptr[ui]);
                    for (int ax = 0; ax < 3; ++ax) {
                        const double* jr = jptr + (u_si * 3 + static_cast<std::size_t>(ax)) * p_cnt;
                        bool any_nz = false;
                        for (std::size_t c = 0; c < p_cnt; ++c) {
                            if (jr[c] != 0.0) { any_nz = true; break; }
                        }
                        if (!any_nz) continue;
                        double ddx = 0.0, ddy = 0.0, ddz = 0.0;
                        if (static_cast<std::size_t>(p_si[static_cast<std::size_t>(b) + 1]) == u_si) {
                            const double* lr1 = lr_ops.data() + static_cast<std::size_t>(p_op[static_cast<std::size_t>(b) + 1]) * 9;
                            ddx += lr1[0 * 3 + ax];
                            ddy += lr1[1 * 3 + ax];
                            ddz += lr1[2 * 3 + ax];
                        }
                        if (static_cast<std::size_t>(p_si[static_cast<std::size_t>(b)]) == u_si) {
                            const double* lr0 = lr_ops.data() + static_cast<std::size_t>(p_op[static_cast<std::size_t>(b)]) * 9;
                            ddx -= lr0[0 * 3 + ax];
                            ddy -= lr0[1 * 3 + ax];
                            ddz -= lr0[2 * 3 + ax];
                        }
                        const double df = ux * ddx + uy * ddy + uz * ddz;
                        const double d2 = std::max(0.0, ((ddx * ddx + ddy * ddy + ddz * ddz) - df * df) * inv_v0);
                        for (std::size_t c = 0; c < p_cnt; ++c) {
                            const double jv = jr[c];
                            g_row[c] += df * jv;
                            h_row[c] += d2 * jv * jv;
                        }
                    }
                }
                continue;
            }

            for (std::size_t ui = 0; ui < us_cnt; ++ui) {
                const std::size_t u_si = static_cast<std::size_t>(us_ptr[ui]);
                for (int ax = 0; ax < 3; ++ax) {
                    const double* jr = jptr + (u_si * 3 + static_cast<std::size_t>(ax)) * p_cnt;
                    bool any_nz = false;
                    for (std::size_t c = 0; c < p_cnt; ++c) {
                        if (jr[c] != 0.0) { any_nz = true; break; }
                    }
                    if (!any_nz) continue;

                    std::memcpy(ptsp, pts0, m * 3 * sizeof(double));
                    std::memcpy(ptsm, pts0, m * 3 * sizeof(double));
                    for (std::size_t k = 0; k < m; ++k) {
                        const std::size_t idx = static_cast<std::size_t>(b) + k;
                        if (static_cast<std::size_t>(p_si[idx]) != u_si) continue;
                        const std::size_t op = static_cast<std::size_t>(p_op[idx]);
                        const double* lr = lr_ops.data() + op * 9;
                        const double dx = lr[0 * 3 + ax] * h_fd;
                        const double dy = lr[1 * 3 + ax] * h_fd;
                        const double dz = lr[2 * 3 + ax] * h_fd;
                        ptsp[k * 3 + 0] += dx; ptsp[k * 3 + 1] += dy; ptsp[k * 3 + 2] += dz;
                        ptsm[k * 3 + 0] -= dx; ptsm[k * 3 + 1] -= dy; ptsm[k * 3 + 2] -= dz;
                    }
                    const double vp = eval_single_gspec_pts(kd, ptsp, m, tl);
                    const double vm = eval_single_gspec_pts(kd, ptsm, m, tl);
                    const double df = (vp - vm) * inv_2h;
                    const double d2 = std::max(0.0, (vp - 2.0 * v0 + vm) * inv_h2);
                    for (std::size_t c = 0; c < p_cnt; ++c) {
                        const double jv = jr[c];
                        g_row[c] += df * jv;
                        h_row[c] += d2 * jv * jv;
                    }
                }
            }
        }
    }

    return nb::make_tuple(out_vals, out_grads, out_hdiag);
}

double compute_sites_flatten_native(
    const NbArray2DConst<double>& pts_arr,
    double tol
) {
    const std::size_t n = pts_arr.shape(0);
    if (n < 3 || pts_arr.shape(1) != 3) {
        throw std::invalid_argument("compute_sites_flatten_native requires (N >= 3, 3)");
    }
    const double* pts = pts_arr.data();
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cx += pts[i * 3 + 0];
        cy += pts[i * 3 + 1];
        cz += pts[i * 3 + 2];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    cx *= inv_n; cy *= inv_n; cz *= inv_n;

    std::array<double, 96> stack_u;
    std::vector<double> heap_u;
    double* u = stack_u.data();
    if (n * 3 > stack_u.size()) {
        heap_u.resize(n * 3);
        u = heap_u.data();
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = pts[i * 3 + 0] - cx;
        const double dy = pts[i * 3 + 1] - cy;
        const double dz = pts[i * 3 + 2] - cz;
        const double nm = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (nm > 1e-14) {
            const double inv_nm = 1.0 / nm;
            u[i * 3 + 0] = dx * inv_nm;
            u[i * 3 + 1] = dy * inv_nm;
            u[i * 3 + 2] = dz * inv_nm;
        } else {
            u[i * 3 + 0] = 0.0;
            u[i * 3 + 1] = 0.0;
            u[i * 3 + 2] = 0.0;
        }
    }
    const double t_val = (tol > 0.0) ? tol : 0.0;
    double total_ex2 = 0.0;
    for (std::size_t i = 0; i + 2 < n; ++i) {
        const double uix = u[i * 3 + 0], uiy = u[i * 3 + 1], uiz = u[i * 3 + 2];
        for (std::size_t j = i + 1; j + 1 < n; ++j) {
            const double ujx = u[j * 3 + 0], ujy = u[j * 3 + 1], ujz = u[j * 3 + 2];
            const double crx = uiy * ujz - uiz * ujy;
            const double cry = uiz * ujx - uix * ujz;
            const double crz = uix * ujy - uiy * ujx;
            for (std::size_t k = j + 1; k < n; ++k) {
                const double vol = std::abs(crx * u[k * 3 + 0] + cry * u[k * 3 + 1] + crz * u[k * 3 + 2]);
                const double ex = vol - t_val;
                if (ex > 0.0) total_ex2 += ex * ex;
            }
        }
    }
    return (6.0 / static_cast<double>(n * (n - 1) * (n - 2))) * total_ex2;
}

}  // namespace

void register_domain_kernels(nb::module_& m_domain) {
    // Stacking faults
    m_domain.def(
        "draw_ensemble_native",
        &draw_ensemble_native,
        nb::arg("init_states").noconvert(),
        nb::arg("u_steps").noconvert(),
        nb::arg("edge_deg").noconvert(),
        nb::arg("edge_cdfs_2d").noconvert(),
        nb::arg("edge_j_2d").noconvert(),
        nb::arg("edge_da_2d").noconvert(),
        nb::arg("edge_db_2d").noconvert(),
        nb::arg("edge_dz_2d").noconvert(),
        nb::arg("edge_cid_2d").noconvert(),
        nb::arg("heights").noconvert(),
        nb::arg("k"),
        nb::arg("n_cnames")
    );
    m_domain.def(
        "compute_sf_corr_native",
        &compute_sf_corr_native,
        nb::arg("l_unique").noconvert(),
        nb::arg("seq_sz").noconvert(),
        nb::arg("u_grid").noconvert(),
        nb::arg("u_count"),
        nb::arg("is_uniform_sz")
    );
    m_domain.def(
        "draw_ensemble_and_sf_corr_native",
        &draw_ensemble_and_sf_corr_native,
        nb::arg("init_states").noconvert(),
        nb::arg("u_steps").noconvert(),
        nb::arg("edge_deg").noconvert(),
        nb::arg("edge_cdfs_2d").noconvert(),
        nb::arg("edge_j_2d").noconvert(),
        nb::arg("edge_da_2d").noconvert(),
        nb::arg("edge_db_2d").noconvert(),
        nb::arg("edge_dz_2d").noconvert(),
        nb::arg("edge_cid_2d").noconvert(),
        nb::arg("heights").noconvert(),
        nb::arg("k"),
        nb::arg("n_cnames"),
        nb::arg("tol"),
        nb::arg("mod_n"),
        nb::arg("l_unique").noconvert()
    );
    m_domain.def(
        "compute_stacking_f2_native",
        &compute_stacking_f2_native,
        nb::arg("h_arr").noconvert(),
        nb::arg("k_arr").noconvert(),
        nb::arg("l_arr").noconvert(),
        nb::arg("f_states_p").noconvert(),
        nb::arg("f_states_m") = nb::none(),
        nb::arg("pi_arr").noconvert(),
        nb::arg("heights").noconvert(),
        nb::arg("gen_c"),
        nb::arg("n_v"),
        nb::arg("edge_offsets").noconvert(),
        nb::arg("edge_dst").noconvert(),
        nb::arg("edge_p").noconvert(),
        nb::arg("edge_da").noconvert(),
        nb::arg("edge_db").noconvert(),
        nb::arg("edge_dz").noconvert()
    );
    m_domain.def(
        "compute_stacking_smat_native",
        &compute_stacking_smat_native,
        nb::arg("h_arr").noconvert(),
        nb::arg("k_arr").noconvert(),
        nb::arg("l_arr").noconvert(),
        nb::arg("heights").noconvert(),
        nb::arg("gen_c"),
        nb::arg("n_v"),
        nb::arg("edge_offsets").noconvert(),
        nb::arg("edge_dst").noconvert(),
        nb::arg("edge_p").noconvert(),
        nb::arg("edge_da").noconvert(),
        nb::arg("edge_db").noconvert(),
        nb::arg("edge_dz").noconvert()
    );
    m_domain.def(
        "contract_stacking_f2_native",
        &contract_stacking_f2_native,
        nb::arg("s_mat").noconvert(),
        nb::arg("f_states_p").noconvert(),
        nb::arg("f_states_m") = nb::none(),
        nb::arg("pi_arr").noconvert(),
        nb::arg("n_v")
    );
    m_domain.def(
        "contract_sf_mc_f2_native",
        &contract_sf_mc_f2_native,
        nb::arg("h_arr").noconvert(),
        nb::arg("k_arr").noconvert(),
        nb::arg("l_inv").noconvert(),
        nb::arg("f_tr_p").noconvert(),
        nb::arg("f_tr_m") = nb::none(),
        nb::arg("u_layer_idx").noconvert(),
        nb::arg("u_vx").noconvert(),
        nb::arg("u_vy").noconvert(),
        nb::arg("c_mat").noconvert(),
        nb::arg("n_v")
    );

    // PDF
    m_domain.def(
        "build_pairs_native",
        &build_pairs_native,
        nb::arg("cart_flat").noconvert(),
        nb::arg("bb_flat").noconvert(),
        nb::arg("si_flat").noconvert(),
        nb::arg("sj_flat").noconvert(),
        nb::arg("same_atom_flat").noconvert(),
        nb::arg("same_op_flat").noconvert(),
        nb::arg("all_sh").noconvert(),
        nb::arg("is_zero_sh").noconvert(),
        nb::arg("r2_max")
    );
    m_domain.def(
        "build_pairs_and_hist_native",
        &build_pairs_and_hist_native,
        nb::arg("cart_flat").noconvert(),
        nb::arg("bb_flat").noconvert(),
        nb::arg("pair_type").noconvert(),
        nb::arg("pair_keep_flat").noconvert(),
        nb::arg("all_sh").noconvert(),
        nb::arg("is_zero_sh").noconvert(),
        nb::arg("r2_split"),
        nb::arg("r2_max"),
        nb::arg("r_lut_0"),
        nb::arg("inv_dr_lut"),
        nb::arg("pair_sigma_lut").noconvert(),
        nb::arg("dr_fine"),
        nb::arg("sig_min"),
        nb::arg("inv_dsig"),
        nb::arg("sig_nodes").noconvert(),
        nb::arg("n_fine"),
        nb::arg("cut_factor"),
        nb::arg("denom_bb")
    );
    m_domain.def(
        "bin_raw_pairs_and_convolve_native",
        &bin_raw_pairs_and_convolve_native,
        nb::arg("r_pairs").noconvert(),
        nb::arg("sig_pairs").noconvert(),
        nb::arg("w_pairs").noconvert(),
        nb::arg("r_sorted").noconvert(),
        nb::arg("denom_bb"),
        nb::arg("sig_min_e"),
        nb::arg("sig_max_e"),
        nb::arg("dr_f_e"),
        nb::arg("n_sb_e"),
        nb::arg("n_f_e")
    );
    m_domain.def(
        "compute_pdf_sigma_native",
        &compute_pdf_sigma_native,
        nb::arg("r_ij").noconvert(),
        nb::arg("si").noconvert(),
        nb::arg("sj").noconvert(),
        nb::arg("eq0").noconvert(),
        nb::arg("v_mat").noconvert(),
        nb::arg("r_lo"),
        nb::arg("inv_du"),
        nb::arg("eight_pi2"),
        nb::arg("two_sqrt_2ln2"),
        nb::arg("min_beq"),
        nb::arg("rule_m1").noconvert(),
        nb::arg("rule_m2").noconvert(),
        nb::arg("rule_only_eq0").noconvert(),
        nb::arg("rule_is_x").noconvert(),
        nb::arg("rule_const").noconvert(),
        nb::arg("rule_luts").noconvert(),
        nb::arg("rule_r_lo").noconvert(),
        nb::arg("rule_inv_du").noconvert()
    );
    m_domain.def(
        "eval_pdf_site_fd_cols_native",
        &eval_pdf_site_fd_cols_native,
        nb::arg("xyz_base").noconvert(),
        nb::arg("L_chol").noconvert(),
        nb::arg("b_vec").noconvert(),
        nb::arg("sidx_vec").noconvert(),
        nb::arg("op_vec").noconvert(),
        nb::arg("all_sh").noconvert(),
        nb::arg("is_zero_sh").noconvert(),
        nb::arg("r2_max"),
        nb::arg("r_ij_m").noconvert(),
        nb::arg("sigma_ij_m").noconvert(),
        nb::arg("w_bb_m").noconvert(),
        nb::arg("si_m").noconvert(),
        nb::arg("sj_m").noconvert(),
        nb::arg("partial_mode"),
        nb::arg("p_m1").noconvert(),
        nb::arg("p_m2").noconvert(),
        nb::arg("v_mat").noconvert(),
        nb::arg("r_lo"),
        nb::arg("inv_du"),
        nb::arg("eight_pi2"),
        nb::arg("two_sqrt_2ln2"),
        nb::arg("min_beq"),
        nb::arg("rule_m1").noconvert(),
        nb::arg("rule_m2").noconvert(),
        nb::arg("rule_only_eq0").noconvert(),
        nb::arg("rule_is_x").noconvert(),
        nb::arg("rule_const").noconvert(),
        nb::arg("rule_luts").noconvert(),
        nb::arg("rule_r_lo").noconvert(),
        nb::arg("rule_inv_du").noconvert(),
        nb::arg("r_sorted").noconvert(),
        nb::arg("denom_bb"),
        nb::arg("sig_min_e"),
        nb::arg("sig_max_e"),
        nb::arg("dr_f_e"),
        nb::arg("n_sb_e"),
        nb::arg("n_f_e"),
        nb::arg("col_mod_offs").noconvert(),
        nb::arg("col_mod_atoms").noconvert(),
        nb::arg("col_mod_xyz").noconvert(),
        nb::arg("col_site_offs").noconvert(),
        nb::arg("col_site_ids").noconvert(),
        nb::arg("col_b_vec") = nb::none()
    );
    m_domain.def(
        "eval_pdf_occ_fd_cols_native",
        &eval_pdf_occ_fd_cols_native,
        nb::arg("r_ij_m").noconvert(),
        nb::arg("sigma_ij_m").noconvert(),
        nb::arg("w_bb_m").noconvert(),
        nb::arg("si_m").noconvert(),
        nb::arg("sj_m").noconvert(),
        nb::arg("n_sites"),
        nb::arg("r_sorted").noconvert(),
        nb::arg("sig_min_e"),
        nb::arg("sig_max_e"),
        nb::arg("dr_f_e"),
        nb::arg("n_sb_e"),
        nb::arg("n_f_e"),
        nb::arg("col_site_idx").noconvert(),
        nb::arg("col_ratio").noconvert(),
        nb::arg("col_denom_p").noconvert()
    );
    m_domain.def(
        "eval_pdf_beq_fd_cols_native",
        &eval_pdf_beq_fd_cols_native,
        nb::arg("r_ij_m").noconvert(),
        nb::arg("sigma_ij_m").noconvert(),
        nb::arg("w_bb_m").noconvert(),
        nb::arg("si_m").noconvert(),
        nb::arg("sj_m").noconvert(),
        nb::arg("eq0_m").noconvert(),
        nb::arg("v_mat").noconvert(),
        nb::arg("r_lo"),
        nb::arg("inv_du"),
        nb::arg("eight_pi2"),
        nb::arg("two_sqrt_2ln2"),
        nb::arg("min_beq"),
        nb::arg("rule_m1").noconvert(),
        nb::arg("rule_m2").noconvert(),
        nb::arg("rule_only_eq0").noconvert(),
        nb::arg("rule_is_x").noconvert(),
        nb::arg("rule_const").noconvert(),
        nb::arg("rule_luts").noconvert(),
        nb::arg("rule_r_lo").noconvert(),
        nb::arg("rule_inv_du").noconvert(),
        nb::arg("r_sorted").noconvert(),
        nb::arg("denom_bb"),
        nb::arg("sig_min_e"),
        nb::arg("sig_max_e"),
        nb::arg("dr_f_e"),
        nb::arg("n_sb_e"),
        nb::arg("n_f_e"),
        nb::arg("col_site_idx").noconvert(),
        nb::arg("col_beq_new").noconvert()
    );
    m_domain.def(
        "eval_pdf_streaming_site_fd_cols_native",
        &eval_pdf_streaming_site_fd_cols_native,
        nb::arg("st_xyz0").noconvert(),
        nb::arg("L_st").noconvert(),
        nb::arg("st_b0").noconvert(),
        nb::arg("st_si").noconvert(),
        nb::arg("pk_st").noconvert(),
        nb::arg("all_sh_st").noconvert(),
        nb::arg("is_z_st").noconvert(),
        nb::arg("r2_split"),
        nb::arg("r2_max"),
        nb::arg("r_lut_0"),
        nb::arg("inv_dr_lut"),
        nb::arg("pair_sigma_lut").noconvert(),
        nb::arg("n_sites"),
        nb::arg("dr_fine"),
        nb::arg("sig_min"),
        nb::arg("inv_dsig"),
        nb::arg("sig_nodes").noconvert(),
        nb::arg("n_fine"),
        nb::arg("cut_factor"),
        nb::arg("denom_bb"),
        nb::arg("col_mod_offs").noconvert(),
        nb::arg("col_mod_atoms").noconvert(),
        nb::arg("col_mod_xyz").noconvert(),
        nb::arg("col_st_b") = nb::none()
    );
    m_domain.def(
        "eval_pdf_streaming_occ_fd_cols_native",
        &eval_pdf_streaming_occ_fd_cols_native,
        nb::arg("st_xyz0").noconvert(),
        nb::arg("L_st").noconvert(),
        nb::arg("st_b0").noconvert(),
        nb::arg("st_si").noconvert(),
        nb::arg("pk_st").noconvert(),
        nb::arg("all_sh_st").noconvert(),
        nb::arg("is_z_st").noconvert(),
        nb::arg("r2_split"),
        nb::arg("r2_max"),
        nb::arg("r_lut_0"),
        nb::arg("inv_dr_lut"),
        nb::arg("pair_sigma_lut").noconvert(),
        nb::arg("n_sites"),
        nb::arg("dr_fine"),
        nb::arg("sig_min"),
        nb::arg("inv_dsig"),
        nb::arg("sig_nodes").noconvert(),
        nb::arg("n_fine"),
        nb::arg("cut_factor"),
        nb::arg("col_site_idx").noconvert(),
        nb::arg("col_ratio").noconvert(),
        nb::arg("col_denom_p").noconvert()
    );
    m_domain.def(
        "group_shells_native",
        &group_shells_native,
        nb::arg("r_ij").noconvert(),
        nb::arg("sigma_ij").noconvert(),
        nb::arg("w_bb").noconvert(),
        nb::arg("denom_bb"),
        nb::arg("cut_factor")
    );
    m_domain.def(
        "lebail_update_sweeps_native",
        &lebail_update_sweeps_native,
        nb::arg("r_idx").noconvert(),
        nb::arg("ilo").noconvert(),
        nb::arg("ihi").noconvert(),
        nb::arg("offs").noconvert(),
        nb::arg("flat").noconvert(),
        nb::arg("scale_x") = nb::none(),
        nb::arg("orig_i").noconvert(),
        nb::arg("init_y_p").noconvert(),
        nb::arg("y_obs_c").noconvert(),
        nb::arg("y_bkg_c").noconvert(),
        nb::arg("y_other_c").noconvert(),
        nb::arg("fit_mask_c").noconvert(),
        nb::arg("w_safe_x") = nb::none(),
        nb::arg("n_sweeps"),
        nb::arg("phase_scale"),
        nb::arg("min_intensity"),
        nb::arg("max_ratio"),
        nb::arg("subtract_bkg"),
        nb::arg("monotone_guard")
    );
    m_domain.def(
        "bin_raw_pairs_site_const_native",
        &bin_raw_pairs_site_const_native,
        nb::arg("r_pairs").noconvert(),
        nb::arg("si_pairs").noconvert(),
        nb::arg("sj_pairs").noconvert(),
        nb::arg("w_pairs").noconvert(),
        nb::arg("r_sorted").noconvert(),
        nb::arg("sig_lut").noconvert(),
        nb::arg("denom_bb"),
        nb::arg("sig_min_e"),
        nb::arg("sig_max_e"),
        nb::arg("dr_f_e"),
        nb::arg("n_sb_e"),
        nb::arg("n_f_e")
    );
    m_domain.def(
        "eval_pdf_peaks_exact_native",
        &eval_pdf_peaks_exact_native,
        nb::arg("r_sorted").noconvert(),
        nb::arg("shell_rk").noconvert(),
        nb::arg("shell_r").noconvert(),
        nb::arg("shell_sig").noconvert(),
        nb::arg("shell_cut").noconvert(),
        nb::arg("shell_amp").noconvert(),
        nb::arg("max_cut")
    );

    // GRS/MD
    m_domain.def(
        "ewald_coulomb_native",
        &ewald_coulomb_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("b_mat").noconvert(),
        nb::arg("qa").noconvert(),
        nb::arg("qb").noconvert(),
        nb::arg("in_a").noconvert(),
        nb::arg("in_b").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("n_groups"),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("m1_lim"),
        nb::arg("m2_lim"),
        nb::arg("m3_lim"),
        nb::arg("vol"),
        nb::arg("eta_eff"),
        nb::arg("r_cut"),
        nb::arg("k_cut"),
        nb::arg("dedup_tol"),
        nb::arg("no_self_interaction"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "siv_coulomb_native",
        &siv_coulomb_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("qa").noconvert(),
        nb::arg("qb").noconvert(),
        nb::arg("in_a").noconvert(),
        nb::arg("in_b").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("l_max"),
        nb::arg("s1"),
        nb::arg("s2"),
        nb::arg("r_cut"),
        nb::arg("dedup_tol"),
        nb::arg("r0_smooth"),
        nb::arg("no_self_interaction"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "siv_coulomb_batch_native",
        &siv_coulomb_batch_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("qa_terms").noconvert(),
        nb::arg("qb_terms").noconvert(),
        nb::arg("in_a_terms").noconvert(),
        nb::arg("in_b_terms").noconvert(),
        nb::arg("r_cut_terms").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("l_max"),
        nb::arg("s1"),
        nb::arg("s2"),
        nb::arg("r_cut_max"),
        nb::arg("dedup_tol"),
        nb::arg("r0_smooth"),
        nb::arg("no_self_interaction"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "siv_coulomb_batch_term_forces_native",
        &siv_coulomb_batch_term_forces_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("qa_terms").noconvert(),
        nb::arg("qb_terms").noconvert(),
        nb::arg("in_a_terms").noconvert(),
        nb::arg("in_b_terms").noconvert(),
        nb::arg("r_cut_terms").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("l_max"),
        nb::arg("s1"),
        nb::arg("s2"),
        nb::arg("r_cut_max"),
        nb::arg("dedup_tol"),
        nb::arg("r0_smooth"),
        nb::arg("no_self_interaction"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "eval_repulsion_pairs_native",
        &eval_repulsion_pairs_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("in_a").noconvert(),
        nb::arg("in_b").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("r_cut2"),
        nb::arg("is_siv_mode"),
        nb::arg("no_self_interaction"),
        nb::arg("from_n"),
        nb::arg("to_n"),
        nb::arg("pair_wt"),
        nb::arg("need_forces"),
        nb::arg("opcodes").noconvert(),
        nb::arg("consts").noconvert()
    );
    m_domain.def(
        "eval_repulsion_pairs_batch_native",
        &eval_repulsion_pairs_batch_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("in_a_terms").noconvert(),
        nb::arg("in_b_terms").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("r_cut2_terms").noconvert(),
        nb::arg("no_self_terms").noconvert(),
        nb::arg("pair_wt_terms").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("r_cut2_max"),
        nb::arg("is_siv_mode"),
        nb::arg("need_forces"),
        nb::arg("term_op_offs").noconvert(),
        nb::arg("flat_opcodes").noconvert(),
        nb::arg("term_cnst_offs").noconvert(),
        nb::arg("flat_consts").noconvert()
    );
    m_domain.def(
        "eval_repulsion_pairs_batch_term_forces_native",
        &eval_repulsion_pairs_batch_term_forces_native,
        nb::arg("fracs").noconvert(),
        nb::arg("carts").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("in_a_terms").noconvert(),
        nb::arg("in_b_terms").noconvert(),
        nb::arg("group_ids").noconvert(),
        nb::arg("r_cut2_terms").noconvert(),
        nb::arg("no_self_terms").noconvert(),
        nb::arg("pair_wt_terms").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("r_cut2_max"),
        nb::arg("is_siv_mode"),
        nb::arg("need_forces"),
        nb::arg("term_op_offs").noconvert(),
        nb::arg("flat_opcodes").noconvert(),
        nb::arg("term_cnst_offs").noconvert(),
        nb::arg("flat_consts").noconvert()
    );
    m_domain.def(
        "ai_anti_bump_eval_native",
        &ai_anti_bump_eval_native,
        nb::arg("f1_arr").noconvert(),
        nb::arg("site_mults").noconvert(),
        nb::arg("sg_r").noconvert(),
        nb::arg("sg_t").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("in_1").noconvert(),
        nb::arg("in_2").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("only_eq_0"),
        nb::arg("exclude_eq_0"),
        nb::arg("no_self_interaction"),
        nb::arg("allow_same_site_diff_cell"),
        nb::arg("closest_n"),
        nb::arg("rad_val"),
        nb::arg("ab_wt"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "ai_anti_bump_eval_hess_native",
        &ai_anti_bump_eval_hess_native,
        nb::arg("f1_arr").noconvert(),
        nb::arg("site_mults").noconvert(),
        nb::arg("sg_r").noconvert(),
        nb::arg("sg_t").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("in_1").noconvert(),
        nb::arg("in_2").noconvert(),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("only_eq_0"),
        nb::arg("exclude_eq_0"),
        nb::arg("no_self_interaction"),
        nb::arg("allow_same_site_diff_cell"),
        nb::arg("closest_n"),
        nb::arg("rad_val"),
        nb::arg("ab_wt"),
        nb::arg("need_forces")
    );
    m_domain.def(
        "ai_eval_p1_with_fd_native",
        &ai_eval_p1_with_fd_native,
        nb::arg("f1_arr").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("site_mults").noconvert(),
        nb::arg("in_1").noconvert(),
        nb::arg("in_2").noconvert(),
        nb::arg("site_rank").noconvert(),
        nb::arg("no_self_interaction"),
        nb::arg("closest_n"),
        nb::arg("from_n"),
        nb::arg("to_n"),
        nb::arg("min_needed"),
        nb::arg("rad_val"),
        nb::arg("prog"),
        nb::arg("bp_arr").noconvert(),
        nb::arg("rs_base_arr").noconvert(),
        nb::arg("r_sl"),
        nb::arg("ri_sl"),
        nb::arg("rcm_sl"),
        nb::arg("cb_codes_arr").noconvert(),
        nb::arg("active_axes_arr").noconvert(),
        nb::arg("h_fd")
    );
    m_domain.def(
        "ai_eval_sg_with_fd_native",
        &ai_eval_sg_with_fd_native,
        nb::arg("f1_arr").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("site_mults").noconvert(),
        nb::arg("sg_r").noconvert(),
        nb::arg("sg_t").noconvert(),
        nb::arg("in_1").noconvert(),
        nb::arg("in_2").noconvert(),
        nb::arg("site_rank").noconvert(),
        nb::arg("only_eq_0"),
        nb::arg("exclude_eq_0"),
        nb::arg("no_self_interaction"),
        nb::arg("closest_n"),
        nb::arg("from_n"),
        nb::arg("to_n"),
        nb::arg("min_needed"),
        nb::arg("rad_val"),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("prog"),
        nb::arg("bp_arr").noconvert(),
        nb::arg("rs_base_arr").noconvert(),
        nb::arg("r_sl"),
        nb::arg("ri_sl"),
        nb::arg("rcm_sl"),
        nb::arg("cb_codes_arr").noconvert(),
        nb::arg("active_axes_arr").noconvert(),
        nb::arg("h_fd")
    );
    m_domain.def(
        "ai_eval_sg_hess_act_native",
        &ai_eval_sg_hess_act_native,
        nb::arg("f1_arr").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("site_mults").noconvert(),
        nb::arg("sg_r").noconvert(),
        nb::arg("sg_t").noconvert(),
        nb::arg("in_1").noconvert(),
        nb::arg("in_2").noconvert(),
        nb::arg("site_rank").noconvert(),
        nb::arg("only_eq_0"),
        nb::arg("exclude_eq_0"),
        nb::arg("no_self_interaction"),
        nb::arg("closest_n"),
        nb::arg("from_n"),
        nb::arg("to_n"),
        nb::arg("min_needed"),
        nb::arg("rad_val"),
        nb::arg("n1_lim"),
        nb::arg("n2_lim"),
        nb::arg("n3_lim"),
        nb::arg("prog"),
        nb::arg("bp_arr").noconvert(),
        nb::arg("rs_base_arr").noconvert(),
        nb::arg("r_sl"),
        nb::arg("ri_sl"),
        nb::arg("rcm_sl"),
        nb::arg("cb_codes_arr").noconvert(),
        nb::arg("active_axes_arr").noconvert(),
        nb::arg("h_fd"),
        nb::arg("pert_sites_arr").noconvert(),
        nb::arg("pert_axes_arr").noconvert(),
        nb::arg("pert_steps_arr").noconvert()
    );
    m_domain.def(
        "site_multiplicities_batch_native",
        &site_multiplicities_batch_native,
        nb::arg("r_all").noconvert(),
        nb::arg("t_all").noconvert(),
        nb::arg("id_g_idx"),
        nb::arg("coords").noconvert(),
        nb::arg("tol") = 1e-4
    );
    m_domain.def(
        "compute_occ_merge_native",
        &compute_occ_merge_native,
        nb::arg("l_mat").noconvert(),
        nb::arg("rec_abc").noconvert(),
        nb::arg("r_all").noconvert(),
        nb::arg("t_all").noconvert(),
        nb::arg("id_g_idx"),
        nb::arg("coords").noconvert(),
        nb::arg("radii").noconvert(),
        nb::arg("grp_flat").noconvert(),
        nb::arg("grp_offs").noconvert(),
        nb::arg("need_grads")
    );
    m_domain.def(
        "eval_rigid_body_pipeline_native",
        &eval_rigid_body_pipeline_native,
        nb::arg("l_mat").noconvert(),
        nb::arg("l_inv").noconvert(),
        nb::arg("d_l").noconvert(),
        nb::arg("n_pts"),
        nb::arg("op_kinds").noconvert(),
        nb::arg("op_args").noconvert(),
        nb::arg("tgt_idx").noconvert(),
        nb::arg("slot_vals").noconvert(),
        nb::arg("slot_jac").noconvert(),
        nb::arg("bound_pts").noconvert(),
        nb::arg("p_len"),
        nb::arg("need_jacobian")
    );

    // Charge Flipping
    m_domain.def(
        "cf_step_native",
        &cf_step_native,
        nb::arg("e_work_p1").noconvert(),
        nb::arg("p1_e_obs").noconvert(),
        nb::arg("active_p1").noconvert(),
        nb::arg("p1_is_obs").noconvert(),
        nb::arg("p1_is_weak").noconvert(),
        nb::arg("ih_pos").noconvert(),
        nb::arg("ik_pos").noconvert(),
        nb::arg("il_pos").noconvert(),
        nb::arg("ih_neg").noconvert(),
        nb::arg("ik_neg").noconvert(),
        nb::arg("il_neg").noconvert(),
        nb::arg("p1_hkls").noconvert(),
        nb::arg("rho_out").noconvert(),
        nb::arg("vol"),
        nb::arg("scale_f000"),
        nb::arg("frac_to_flip"),
        nb::arg("user_threshold"),
        nb::arg("has_user_threshold"),
        nb::arg("flip_neutron"),
        nb::arg("flip_regime"),
        nb::arg("flip_regime_w"),
        nb::arg("has_scalar_sb"),
        nb::arg("scalar_sb"),
        nb::arg("has_insert"),
        nb::arg("insert_v"),
        nb::arg("hm_ref_norm").noconvert(),
        nb::arg("trip_hp").noconvert(),
        nb::arg("trip_offsets").noconvert(),
        nb::arg("trip_w").noconvert(),
        nb::arg("trip_k_idx").noconvert(),
        nb::arg("trip_k_sgn").noconvert(),
        nb::arg("trip_m_idx").noconvert(),
        nb::arg("trip_m_sgn").noconvert(),
        nb::arg("t_scale"),
        nb::arg("weak_phase_add_rad"),
        nb::arg("scale_weak"),
        nb::arg("i_obs_a").noconvert(),
        nb::arg("a_c_eff").noconvert(),
        nb::arg("a_denom").noconvert(),
        nb::arg("norm_to_u").noconvert(),
        nb::arg("mult_u_obs").noconvert(),
        nb::arg("obs_u_idx").noconvert(),
        nb::arg("p1_to_u").noconvert(),
        nb::arg("a_near_diag"),
        nb::arg("w_sym"),
        nb::arg("find_origin"),
        nb::arg("has_centro"),
        nb::arg("centro_rot_phs").noconvert(),
        nb::arg("flat_orb_idx").noconvert(),
        nb::arg("flat_orb_phs").noconvert(),
        nb::arg("flat_orb_conj").noconvert(),
        nb::arg("flat_orb_u").noconvert(),
        nb::arg("orb_starts").noconvert(),
        nb::arg("orb_lens").noconvert(),
        nb::arg("inv_orb_len").noconvert(),
        nb::arg("p_i0").noconvert(),
        nb::arg("p_ij").noconvert(),
        nb::arg("p_conj0").noconvert(),
        nb::arg("p_conjj").noconvert(),
        nb::arg("p_phs_j").noconvert(),
        nb::arg("p_dh").noconvert()
    );
    m_domain.def(
        "find_best_origin_shift_native",
        &find_best_origin_shift_native,
        nb::arg("f_p1_vals").noconvert(),
        nb::arg("p_i0").noconvert(),
        nb::arg("p_ij").noconvert(),
        nb::arg("p_conj0").noconvert(),
        nb::arg("p_conjj").noconvert(),
        nb::arg("p_phs_j").noconvert(),
        nb::arg("p_dh").noconvert(),
        nb::arg("nh"),
        nb::arg("nk"),
        nb::arg("nl")
    );
    m_domain.def(
        "compute_sites_flatten_native",
        &compute_sites_flatten_native,
        nb::arg("pts_arr").noconvert(),
        nb::arg("tol") = 0.0
    );
    m_domain.def(
        "eval_gspec_batch_native",
        &eval_gspec_batch_native,
        nb::arg("sites_frac").noconvert(),
        nb::arg("l_mat").noconvert(),
        nb::arg("sg_r").noconvert(),
        nb::arg("sg_t").noconvert(),
        nb::arg("term_kinds").noconvert(),
        nb::arg("term_tols").noconvert(),
        nb::arg("term_offs").noconvert(),
        nb::arg("pt_site_idx").noconvert(),
        nb::arg("pt_op_idx").noconvert(),
        nb::arg("pt_shifts").noconvert(),
        nb::arg("need_derivs"),
        nb::arg("site_has_jac").noconvert(),
        nb::arg("s_jacs").noconvert(),
        nb::arg("h_fd") = 1e-6
    );
    m_domain.def(
        "format_saved_sequences_native",
        [](
            const NbArray2DConst<std::int64_t>& seq_layers,
            const NbArray2DConst<double>& seq_vx,
            const NbArray2DConst<double>& seq_vy,
            const NbArray2DConst<double>& seq_sz,
            const std::vector<std::string>& layer_names
        ) -> std::string {
            const std::size_t n_rows = seq_layers.shape(0);
            const std::size_t n_cols = seq_layers.shape(1);
            const std::size_t tot = n_rows * n_cols;
            if (seq_vx.shape(0) != n_rows || seq_vx.shape(1) != n_cols
                || seq_vy.shape(0) != n_rows || seq_vy.shape(1) != n_cols
                || seq_sz.shape(0) != n_rows || seq_sz.shape(1) != n_cols) {
                throw std::invalid_argument("format_saved_sequences_native shape mismatch");
            }
            const std::int64_t* sl_p = seq_layers.data();
            const double* vx_p = seq_vx.data();
            const double* vy_p = seq_vy.data();
            const double* sz_p = seq_sz.data();
            const std::size_t n_names = layer_names.size();
            nb::gil_scoped_release release;
            std::string out;
            out.resize(tot * 48 + 32);
            char* dst = out.data();
            char* const dst_end = dst + out.size();
            const char hdr[] = "load stack sx sy sz {\n";
            std::memcpy(dst, hdr, sizeof(hdr) - 1);
            dst += sizeof(hdr) - 1;
            auto ensure_cap = [&](std::size_t need) {
                if (static_cast<std::size_t>(dst_end - dst) < need) {
                    const std::size_t cur_len = static_cast<std::size_t>(dst - out.data());
                    out.resize(std::max(out.size() * 2, cur_len + need + 4096));
                    dst = out.data() + cur_len;
                }
            };
            for (std::size_t i = 0; i < tot; ++i) {
                const std::int64_t li = sl_p[i];
                const char* nm = "";
                std::size_t nm_len = 0;
                if (li >= 0 && static_cast<std::size_t>(li) < n_names) {
                    nm = layer_names[static_cast<std::size_t>(li)].data();
                    nm_len = layer_names[static_cast<std::size_t>(li)].size();
                }
                const std::size_t need_line = nm_len + 128;
                if (static_cast<std::size_t>((out.data() + out.size()) - dst) < need_line) {
                    const std::size_t cur_len = static_cast<std::size_t>(dst - out.data());
                    out.resize(std::max(out.size() * 2, cur_len + need_line + 4096));
                    dst = out.data() + cur_len;
                }
                dst[0] = ' '; dst[1] = ' '; dst[2] = ' ';
                dst += 3;
                if (nm_len > 0) {
                    std::memcpy(dst, nm, nm_len);
                    dst += nm_len;
                }
                *dst++ = ' ';
                auto r1 = std::to_chars(dst, out.data() + out.size(), vx_p[i], std::chars_format::fixed, 8);
                dst = r1.ptr;
                *dst++ = ' ';
                auto r2 = std::to_chars(dst, out.data() + out.size(), vy_p[i], std::chars_format::fixed, 8);
                dst = r2.ptr;
                *dst++ = ' ';
                auto r3 = std::to_chars(dst, out.data() + out.size(), sz_p[i], std::chars_format::fixed, 8);
                dst = r3.ptr;
                *dst++ = '\n';
            }
            if (static_cast<std::size_t>((out.data() + out.size()) - dst) < 3) {
                const std::size_t cur_len = static_cast<std::size_t>(dst - out.data());
                out.resize(cur_len + 4);
                dst = out.data() + cur_len;
            }
            *dst++ = '}';
            *dst++ = '\n';
            out.resize(static_cast<std::size_t>(dst - out.data()));
            (void)ensure_cap;
            return out;
        },
        nb::arg("seq_layers").noconvert(),
        nb::arg("seq_vx").noconvert(),
        nb::arg("seq_vy").noconvert(),
        nb::arg("seq_sz").noconvert(),
        nb::arg("layer_names")
    );
    m_domain.def(
        "compute_hkl_I_d2Th_dL_native",
        [](
            const NbArray1DConst<std::int64_t>& h_arr,
            const NbArray1DConst<std::int64_t>& k_arr,
            const NbArray1DConst<std::int64_t>& l_arr,
            const NbArray1DConst<double>& i_arr,
            const NbArray1DConst<double>& i_minus,
            const NbArray1DConst<double>& i_plus,
            double g00,
            double g11,
            double g22,
            double g01,
            double g02,
            double g12,
            double lam_a
        ) -> std::tuple<
            nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>,
            nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>
        > {
            const std::size_t n = h_arr.shape(0);
            if (k_arr.shape(0) != n || l_arr.shape(0) != n ||
                i_arr.shape(0) != n || i_minus.shape(0) != n || i_plus.shape(0) != n) {
                throw std::invalid_argument("compute_hkl_I_d2Th_dL_native array length mismatch");
            }
            auto idl_out = newtopas_native::make_numpy_1d<double>(n);
            auto off_out = newtopas_native::make_numpy_1d<double>(n);
            if (n == 0) return std::make_tuple(std::move(idl_out), std::move(off_out));
            const std::int64_t* hp = h_arr.data();
            const std::int64_t* kp = k_arr.data();
            const std::int64_t* lp = l_arr.data();
            const double* ip = i_arr.data();
            const double* imp = i_minus.data();
            const double* ipp = i_plus.data();
            double* idlp = idl_out.data();
            double* offp = off_out.data();
            const double half_lam = 0.5 * lam_a;
            const double q22_quarter = 0.25 * g22;
            const double rad_to_2deg = 360.0 / kPi;

            nb::gil_scoped_release release;
            double i_max = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (ip[i] > i_max) i_max = ip[i];
            }
            const double i_floor = 1e-12 * i_max;
            const int nthreads = (n >= 512) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) if(nthreads > 1) schedule(static)
#endif
            for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(n); ++idx) {
                const std::size_t i = static_cast<std::size_t>(idx);
                const double hf = static_cast<double>(hp[i]);
                const double kf = static_cast<double>(kp[i]);
                const double lf = static_cast<double>(lp[i]);
                const double q0 = g00 * hf * hf + g11 * kf * kf + g22 * lf * lf + g01 * hf * kf + g02 * hf * lf + g12 * kf * lf;
                const double ql = 0.5 * g02 * hf + 0.5 * g12 * kf + g22 * lf;
                const double xm_q = q0 - ql + q22_quarter;
                const double xp_q = q0 + ql + q22_quarter;
                auto q_to_2th = [&](double qv) -> double {
                    double s = half_lam * std::sqrt(qv > 0.0 ? qv : 0.0);
                    if (s < -1.0) s = -1.0;
                    else if (s > 1.0) s = 1.0;
                    return rad_to_2deg * std::asin(s);
                };
                const double x0 = q_to_2th(q0);
                const double xm = q_to_2th(xm_q);
                const double xp = q_to_2th(xp_q);
                const double i0v = (i_floor > 0.0 && ip[i] <= i_floor) ? 0.0 : ip[i];
                const double imv = (i_floor > 0.0 && imp[i] <= i_floor) ? 0.0 : imp[i];
                const double ipv = (i_floor > 0.0 && ipp[i] <= i_floor) ? 0.0 : ipp[i];
                const double denom = imv + i0v + ipv;
                if (denom > 0.0) {
                    const double hi = std::max(std::max(xm, x0), xp);
                    const double lo = std::min(std::min(xm, x0), xp);
                    const double span = hi - lo;
                    idlp[i] = ((imv + ipv) / denom) * span;
                    offp[i] = 2.0 * (imv * (xm - x0) + ipv * (xp - x0)) / denom;
                } else {
                    idlp[i] = 0.0;
                    offp[i] = 0.0;
                }
            }
            return std::make_tuple(std::move(idl_out), std::move(off_out));
        },
        nb::arg("h_arr").noconvert(),
        nb::arg("k_arr").noconvert(),
        nb::arg("l_arr").noconvert(),
        nb::arg("i_arr").noconvert(),
        nb::arg("i_minus").noconvert(),
        nb::arg("i_plus").noconvert(),
        nb::arg("g00"), nb::arg("g11"), nb::arg("g22"),
        nb::arg("g01"), nb::arg("g02"), nb::arg("g12"),
        nb::arg("lam_a")
    );
}

double compute_sites_flatten_native(
    const NbArray2DConst<double>& pts_arr,
    double tol
) {
    const std::size_t n = pts_arr.shape(0);
    if (n < 3 || pts_arr.shape(1) != 3) {
        throw std::invalid_argument("compute_sites_flatten_native requires (N >= 3, 3)");
    }
    const double* pts = pts_arr.data();
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cx += pts[i * 3 + 0];
        cy += pts[i * 3 + 1];
        cz += pts[i * 3 + 2];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    cx *= inv_n; cy *= inv_n; cz *= inv_n;

    std::array<double, 96> stack_u;
    std::vector<double> heap_u;
    double* u = stack_u.data();
    if (n * 3 > stack_u.size()) {
        heap_u.resize(n * 3);
        u = heap_u.data();
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = pts[i * 3 + 0] - cx;
        const double dy = pts[i * 3 + 1] - cy;
        const double dz = pts[i * 3 + 2] - cz;
        const double nm = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (nm > 1e-14) {
            const double inv_nm = 1.0 / nm;
            u[i * 3 + 0] = dx * inv_nm;
            u[i * 3 + 1] = dy * inv_nm;
            u[i * 3 + 2] = dz * inv_nm;
        } else {
            u[i * 3 + 0] = 0.0;
            u[i * 3 + 1] = 0.0;
            u[i * 3 + 2] = 0.0;
        }
    }
    const double t_val = (tol > 0.0) ? tol : 0.0;
    double total_ex2 = 0.0;
    for (std::size_t i = 0; i + 2 < n; ++i) {
        const double uix = u[i * 3 + 0], uiy = u[i * 3 + 1], uiz = u[i * 3 + 2];
        for (std::size_t j = i + 1; j + 1 < n; ++j) {
            const double ujx = u[j * 3 + 0], ujy = u[j * 3 + 1], ujz = u[j * 3 + 2];
            const double crx = uiy * ujz - uiz * ujy;
            const double cry = uiz * ujx - uix * ujz;
            const double crz = uix * ujy - uiy * ujx;
            for (std::size_t k = j + 1; k < n; ++k) {
                const double vol = std::abs(crx * u[k * 3 + 0] + cry * u[k * 3 + 1] + crz * u[k * 3 + 2]);
                const double ex = vol - t_val;
                if (ex > 0.0) total_ex2 += ex * ex;
            }
        }
    }
    return (6.0 / static_cast<double>(n * (n - 1) * (n - 2))) * total_ex2;
}

}  // namespace newtopas_native
