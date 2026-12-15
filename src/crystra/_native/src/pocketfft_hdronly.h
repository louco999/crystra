/*
 * Self-contained header-only C++20 FFT library (BSD-3-Clause).
 *
 * Provides:
 *   - Fast iterative radix-2/4 Cooley-Tukey 1D FFT for powers of 2
 *   - Mixed-radix (2, 3, 4, 5) + Bluestein chirp-Z transform for arbitrary N
 *   - Even-N real-packed N/2 complex r2c / c2r (1D & multidimensional)
 *   - Thread-local twiddle caches (OpenMP safe, zero shared mutable state)
 *   - Exact NumPy normalization (forward = 1.0, backward = 1.0 / N)
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pocketfft {

using shape_t = std::vector<std::size_t>;
using stride_t = std::vector<std::ptrdiff_t>;

namespace detail {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;

inline bool is_pow2(std::size_t n) noexcept {
    return n > 0 && (n & (n - 1)) == 0;
}

inline std::size_t next_pow2(std::size_t n) noexcept {
    if (n <= 1) {
        return 1;
    }
    std::size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

struct TwiddleTable {
    std::vector<std::complex<double>> fwd;  // exp(-i * 2*pi*k/n) for k=0..n-1
    std::vector<std::complex<double>> bwd;  // conj(fwd)
};

inline const TwiddleTable& get_twiddles(std::size_t n) {
    thread_local std::unordered_map<std::size_t, TwiddleTable> cache;
    auto it = cache.find(n);
    if (it != cache.end()) {
        return it->second;
    }
    TwiddleTable tbl;
    tbl.fwd.resize(n);
    tbl.bwd.resize(n);
    const double ang_step = -kTwoPi / static_cast<double>(n);
    for (std::size_t k = 0; k < n; ++k) {
        const double ang = ang_step * static_cast<double>(k);
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        tbl.fwd[k] = std::complex<double>(c, s);
        tbl.bwd[k] = std::complex<double>(c, -s);
    }
    auto [inserted, _] = cache.emplace(n, std::move(tbl));
    return inserted->second;
}

struct BluesteinPlan {
    std::size_t n = 0;
    std::size_t m = 0;
    std::vector<std::complex<double>> chirp;      // exp(-i * pi * k^2 / n)
    std::vector<std::complex<double>> b_fft_fwd;  // FFT_m(conj(chirp_padded))
    std::vector<std::complex<double>> b_fft_bwd;  // FFT_m(chirp_padded)
};

struct StockhamPow2Plan {
    std::size_t n = 0;
    struct Stage {
        int radix = 2;
        std::size_t m = 1;
        std::size_t q = 1;
        std::vector<double> tw1_re;
        std::vector<double> tw1_im_fwd;
        std::vector<double> tw2_re;
        std::vector<double> tw2_im_fwd;
        std::vector<double> tw3_re;
        std::vector<double> tw3_im_fwd;
    };
    std::vector<Stage> stages;
};

inline const StockhamPow2Plan& get_stockham_pow2_plan(std::size_t n) {
    thread_local std::unordered_map<std::size_t, StockhamPow2Plan> cache;
    auto it = cache.find(n);
    if (it != cache.end()) {
        return it->second;
    }
    StockhamPow2Plan plan;
    plan.n = n;
    std::size_t m = 1;
    while (m < n) {
        StockhamPow2Plan::Stage st;
        if (m * 4 <= n) {
            st.radix = 4;
            st.m = m;
            st.q = n / (m * 4);
            st.tw1_re.resize(m);
            st.tw1_im_fwd.resize(m);
            st.tw2_re.resize(m);
            st.tw2_im_fwd.resize(m);
            st.tw3_re.resize(m);
            st.tw3_im_fwd.resize(m);
            const double ang1 = -kTwoPi / static_cast<double>(m * 4);
            for (std::size_t p = 0; p < m; ++p) {
                const double a1 = ang1 * static_cast<double>(p);
                const double a2 = 2.0 * a1;
                const double a3 = 3.0 * a1;
                st.tw1_re[p] = std::cos(a1);
                st.tw1_im_fwd[p] = std::sin(a1);
                st.tw2_re[p] = std::cos(a2);
                st.tw2_im_fwd[p] = std::sin(a2);
                st.tw3_re[p] = std::cos(a3);
                st.tw3_im_fwd[p] = std::sin(a3);
            }
            m *= 4;
        } else {
            st.radix = 2;
            st.m = m;
            st.q = n / (m * 2);
            st.tw1_re.resize(m);
            st.tw1_im_fwd.resize(m);
            const double ang1 = -kTwoPi / static_cast<double>(m * 2);
            for (std::size_t p = 0; p < m; ++p) {
                const double a1 = ang1 * static_cast<double>(p);
                st.tw1_re[p] = std::cos(a1);
                st.tw1_im_fwd[p] = std::sin(a1);
            }
            m *= 2;
        }
        plan.stages.push_back(std::move(st));
    }
    auto [ins, _] = cache.emplace(n, std::move(plan));
    return ins->second;
}

inline void fft_pow2_inplace(std::complex<double>* data, std::size_t n, bool forward) {
    if (n <= 1) {
        return;
    }
    if (n == 2) {
        const auto u = data[0];
        const auto v = data[1];
        data[0] = u + v;
        data[1] = u - v;
        return;
    }

    thread_local std::vector<double> a_re, a_im, b_re, b_im;
    if (a_re.size() < n) {
        a_re.resize(n);
        a_im.resize(n);
        b_re.resize(n);
        b_im.resize(n);
    }

    double* __restrict in_re = a_re.data();
    double* __restrict in_im = a_im.data();
    double* __restrict out_re = b_re.data();
    double* __restrict out_im = b_im.data();

    const double* __restrict src_d = reinterpret_cast<const double*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        in_re[i] = src_d[2 * i];
        in_im[i] = src_d[2 * i + 1];
    }

    const auto& plan = get_stockham_pow2_plan(n);
    const double sgn = forward ? 1.0 : -1.0;

    for (const auto& st : plan.stages) {
        const std::size_t m = st.m;
        const std::size_t q = st.q;
        if (st.radix == 4) {
            const double* __restrict w1r_p = st.tw1_re.data();
            const double* __restrict w1i_p = st.tw1_im_fwd.data();
            const double* __restrict w2r_p = st.tw2_re.data();
            const double* __restrict w2i_p = st.tw2_im_fwd.data();
            const double* __restrict w3r_p = st.tw3_re.data();
            const double* __restrict w3i_p = st.tw3_im_fwd.data();
            if (m == 1) {
                // w1 = w2 = w3 = 1, pure real adds + j_rot swap!
                const double* __restrict xr0 = in_re;
                const double* __restrict xi0 = in_im;
                const double* __restrict xr1 = in_re + q;
                const double* __restrict xi1 = in_im + q;
                const double* __restrict xr2 = in_re + 2 * q;
                const double* __restrict xi2 = in_im + 2 * q;
                const double* __restrict xr3 = in_re + 3 * q;
                const double* __restrict xi3 = in_im + 3 * q;
                double* __restrict yr0 = out_re;
                double* __restrict yi0 = out_im;
                double* __restrict yr1 = out_re + q;
                double* __restrict yi1 = out_im + q;
                double* __restrict yr2 = out_re + 2 * q;
                double* __restrict yi2 = out_im + 2 * q;
                double* __restrict yr3 = out_re + 3 * q;
                double* __restrict yi3 = out_im + 3 * q;
                for (std::size_t j = 0; j < q; ++j) {
                    const double a0r = xr0[j], a0i = xi0[j];
                    const double a1r = xr1[j], a1i = xi1[j];
                    const double a2r = xr2[j], a2i = xi2[j];
                    const double a3r = xr3[j], a3i = xi3[j];
                    const double t0r = a0r + a2r, t0i = a0i + a2i;
                    const double t1r = a0r - a2r, t1i = a0i - a2i;
                    const double t2r = a1r + a3r, t2i = a1i + a3i;
                    const double d3r = a1r - a3r, d3i = a1i - a3i;
                    // j_rot: forward=(0,-1) => (d3i, -d3r), bwd=(0,+1) => (-d3i, d3r)
                    const double t3r = sgn * d3i;
                    const double t3i = -sgn * d3r;
                    yr0[j] = t0r + t2r; yi0[j] = t0i + t2i;
                    yr1[j] = t1r + t3r; yi1[j] = t1i + t3i;
                    yr2[j] = t0r - t2r; yi2[j] = t0i - t2i;
                    yr3[j] = t1r - t3r; yi3[j] = t1i - t3i;
                }
            } else {
                const std::size_t q4 = 4 * q;
                const std::size_t m2q = 2 * m * q;
                const std::size_t m3q = 3 * m * q;
                const std::size_t mq = m * q;
                for (std::size_t p = 0; p < m; ++p) {
                    const double w1r = w1r_p[p], w1i = sgn * w1i_p[p];
                    const double w2r = w2r_p[p], w2i = sgn * w2i_p[p];
                    const double w3r = w3r_p[p], w3i = sgn * w3i_p[p];
                    const double* __restrict xr0 = in_re + p * q4;
                    const double* __restrict xi0 = in_im + p * q4;
                    const double* __restrict xr1 = xr0 + q;
                    const double* __restrict xi1 = xi0 + q;
                    const double* __restrict xr2 = xr0 + 2 * q;
                    const double* __restrict xi2 = xi0 + 2 * q;
                    const double* __restrict xr3 = xr0 + 3 * q;
                    const double* __restrict xi3 = xi0 + 3 * q;
                    double* __restrict yr0 = out_re + p * q;
                    double* __restrict yi0 = out_im + p * q;
                    double* __restrict yr1 = yr0 + mq;
                    double* __restrict yi1 = yi0 + mq;
                    double* __restrict yr2 = yr0 + m2q;
                    double* __restrict yi2 = yi0 + m2q;
                    double* __restrict yr3 = yr0 + m3q;
                    double* __restrict yi3 = yi0 + m3q;
                    for (std::size_t j = 0; j < q; ++j) {
                        const double a0r = xr0[j], a0i = xi0[j];
                        const double b1r = xr1[j], b1i = xi1[j];
                        const double b2r = xr2[j], b2i = xi2[j];
                        const double b3r = xr3[j], b3i = xi3[j];
                        const double a1r = b1r * w1r - b1i * w1i;
                        const double a1i = b1r * w1i + b1i * w1r;
                        const double a2r = b2r * w2r - b2i * w2i;
                        const double a2i = b2r * w2i + b2i * w2r;
                        const double a3r = b3r * w3r - b3i * w3i;
                        const double a3i = b3r * w3i + b3i * w3r;
                        const double t0r = a0r + a2r, t0i = a0i + a2i;
                        const double t1r = a0r - a2r, t1i = a0i - a2i;
                        const double t2r = a1r + a3r, t2i = a1i + a3i;
                        const double d3r = a1r - a3r, d3i = a1i - a3i;
                        const double t3r = sgn * d3i;
                        const double t3i = -sgn * d3r;
                        yr0[j] = t0r + t2r; yi0[j] = t0i + t2i;
                        yr1[j] = t1r + t3r; yi1[j] = t1i + t3i;
                        yr2[j] = t0r - t2r; yi2[j] = t0i - t2i;
                        yr3[j] = t1r - t3r; yi3[j] = t1i - t3i;
                    }
                }
            }
        } else if (st.radix == 2 && q == 1) {
            const double* __restrict w1r_p = st.tw1_re.data();
            const double* __restrict w1i_p = st.tw1_im_fwd.data();
            for (std::size_t p = 0; p < m; ++p) {
                const double wr = w1r_p[p], wi = sgn * w1i_p[p];
                const std::size_t p2 = 2 * p;
                const double ur = in_re[p2],     ui = in_im[p2];
                const double b1r = in_re[p2 + 1], b1i = in_im[p2 + 1];
                const double vr = b1r * wr - b1i * wi;
                const double vi = b1r * wi + b1i * wr;
                out_re[p]     = ur + vr; out_im[p]     = ui + vi;
                out_re[p + m] = ur - vr; out_im[p + m] = ui - vi;
            }
        } else {
            const double* __restrict w1r_p = st.tw1_re.data();
            const double* __restrict w1i_p = st.tw1_im_fwd.data();
            const std::size_t q2 = 2 * q;
            const std::size_t mq = m * q;
            for (std::size_t p = 0; p < m; ++p) {
                const double wr = w1r_p[p], wi = sgn * w1i_p[p];
                const double* __restrict xr0 = in_re + p * q2;
                const double* __restrict xi0 = in_im + p * q2;
                const double* __restrict xr1 = xr0 + q;
                const double* __restrict xi1 = xi0 + q;
                double* __restrict yr0 = out_re + p * q;
                double* __restrict yi0 = out_im + p * q;
                double* __restrict yr1 = yr0 + mq;
                double* __restrict yi1 = yi0 + mq;
                for (std::size_t j = 0; j < q; ++j) {
                    const double ur = xr0[j], ui = xi0[j];
                    const double b1r = xr1[j], b1i = xi1[j];
                    const double vr = b1r * wr - b1i * wi;
                    const double vi = b1r * wi + b1i * wr;
                    yr0[j] = ur + vr; yi0[j] = ui + vi;
                    yr1[j] = ur - vr; yi1[j] = ui - vi;
                }
            }
        }
        std::swap(in_re, out_re);
        std::swap(in_im, out_im);
    }

    double* __restrict dst_d = reinterpret_cast<double*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        dst_d[2 * i] = in_re[i];
        dst_d[2 * i + 1] = in_im[i];
    }
}

inline const BluesteinPlan& get_bluestein_plan(std::size_t n) {
    thread_local std::unordered_map<std::size_t, BluesteinPlan> cache;
    auto it = cache.find(n);
    if (it != cache.end()) {
        return it->second;
    }
    BluesteinPlan plan;
    plan.n = n;
    plan.m = next_pow2(2 * n - 1);
    plan.chirp.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t kk = (k * k) % (2 * n);
        const double ang = -kPi * static_cast<double>(kk) / static_cast<double>(n);
        plan.chirp[k] = std::complex<double>(std::cos(ang), std::sin(ang));
    }

    plan.b_fft_fwd.assign(plan.m, std::complex<double>(0.0, 0.0));
    plan.b_fft_bwd.assign(plan.m, std::complex<double>(0.0, 0.0));
    plan.b_fft_fwd[0] = std::conj(plan.chirp[0]);
    plan.b_fft_bwd[0] = plan.chirp[0];
    for (std::size_t k = 1; k < n; ++k) {
        const auto c_conj = std::conj(plan.chirp[k]);
        plan.b_fft_fwd[k] = c_conj;
        plan.b_fft_fwd[plan.m - k] = c_conj;
        plan.b_fft_bwd[k] = plan.chirp[k];
        plan.b_fft_bwd[plan.m - k] = plan.chirp[k];
    }
    fft_pow2_inplace(plan.b_fft_fwd.data(), plan.m, true);
    fft_pow2_inplace(plan.b_fft_bwd.data(), plan.m, true);

    auto [inserted, _] = cache.emplace(n, std::move(plan));
    return inserted->second;
}

struct Stockham5SmoothPlan {
    struct Stage {
        std::size_t radix = 2;
        std::size_t m = 1;
        std::size_t q = 1;
        // Up to (radix - 1) twiddle vectors stored packed as [r * m + p] for r = 1 .. radix-1
        std::vector<double> tw_re;
        std::vector<double> tw_im_fwd;
    };
    std::size_t n = 0;
    std::vector<Stage> stages;
};

inline const Stockham5SmoothPlan& get_stockham_5smooth_plan(std::size_t n) {
    thread_local std::unordered_map<std::size_t, Stockham5SmoothPlan> cache;
    auto it = cache.find(n);
    if (it != cache.end()) {
        return it->second;
    }
    Stockham5SmoothPlan plan;
    plan.n = n;
    std::size_t rem = n;
    std::size_t m = 1;
    // Match exact radix selection order of recursive decomposition: 4, 3, 5, 2
    std::vector<std::size_t> radices;
    while (rem > 1) {
        std::size_t r = 2;
        if (rem % 4 == 0) {
            r = 4;
        } else if (rem % 3 == 0) {
            r = 3;
        } else if (rem % 5 == 0) {
            r = 5;
        } else {
            r = 2;
        }
        radices.push_back(r);
        rem /= r;
    }
    // Reverse so Stockham executes bottom-up from m=1 (innermost leaf) up to m=n/r0
    for (std::size_t idx = radices.size(); idx-- > 0;) {
        const std::size_t radix = radices[idx];
        Stockham5SmoothPlan::Stage st;
        st.radix = radix;
        st.m = m;
        st.q = n / (m * radix);
        if (m > 1) {
            st.tw_re.resize((radix - 1) * m);
            st.tw_im_fwd.resize((radix - 1) * m);
            const double ang_base = -kTwoPi / static_cast<double>(m * radix);
            for (std::size_t r = 1; r < radix; ++r) {
                const double ang_r = ang_base * static_cast<double>(r);
                double* re_p = st.tw_re.data() + (r - 1) * m;
                double* im_p = st.tw_im_fwd.data() + (r - 1) * m;
                for (std::size_t p = 0; p < m; ++p) {
                    const double a = ang_r * static_cast<double>(p);
                    re_p[p] = std::cos(a);
                    im_p[p] = std::sin(a);
                }
            }
        }
        plan.stages.push_back(std::move(st));
        m *= radix;
    }
    auto [ins, _] = cache.emplace(n, std::move(plan));
    return ins->second;
}

inline void fft_5smooth_flat(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n,
    bool forward
) {
    thread_local std::vector<double> a_re, a_im, b_re, b_im;
    if (a_re.size() < n) {
        a_re.resize(n);
        a_im.resize(n);
        b_re.resize(n);
        b_im.resize(n);
    }

    double* __restrict in_re = a_re.data();
    double* __restrict in_im = a_im.data();
    double* __restrict out_re = b_re.data();
    double* __restrict out_im = b_im.data();

    const double* __restrict src_d = reinterpret_cast<const double*>(in);
    for (std::size_t i = 0; i < n; ++i) {
        in_re[i] = src_d[2 * i];
        in_im[i] = src_d[2 * i + 1];
    }

    const auto& plan = get_stockham_5smooth_plan(n);
    const double sgn = forward ? 1.0 : -1.0;
    constexpr double kSqrt3Half = 0.86602540378443864676372317075294;
    constexpr double kCos2Pi5 = 0.30901699437494742410229341718282;
    constexpr double kCos4Pi5 = -0.80901699437494742410229341718282;
    constexpr double kSin2Pi5 = 0.95105651629515357211643933337938;
    constexpr double kSin4Pi5 = 0.58778525229247312916870595463907;

    for (const auto& st : plan.stages) {
        const std::size_t radix = st.radix;
        const std::size_t m = st.m;
        const std::size_t q = st.q;
        if (radix == 2) {
            const std::size_t q2 = 2 * q;
            const std::size_t mq = m * q;
            const double* __restrict w1r_p = (m > 1) ? st.tw_re.data() : nullptr;
            const double* __restrict w1i_p = (m > 1) ? st.tw_im_fwd.data() : nullptr;
            for (std::size_t p = 0; p < m; ++p) {
                const double wr = (m > 1) ? w1r_p[p] : 1.0;
                const double wi = (m > 1) ? (sgn * w1i_p[p]) : 0.0;
                const double* __restrict xr0 = in_re + p * q2;
                const double* __restrict xi0 = in_im + p * q2;
                const double* __restrict xr1 = xr0 + q;
                const double* __restrict xi1 = xi0 + q;
                double* __restrict yr0 = out_re + p * q;
                double* __restrict yi0 = out_im + p * q;
                double* __restrict yr1 = yr0 + mq;
                double* __restrict yi1 = yi0 + mq;
                for (std::size_t j = 0; j < q; ++j) {
                    const double ur = xr0[j], ui = xi0[j];
                    const double b1r = xr1[j], b1i = xi1[j];
                    const double vr = b1r * wr - b1i * wi;
                    const double vi = b1r * wi + b1i * wr;
                    yr0[j] = ur + vr; yi0[j] = ui + vi;
                    yr1[j] = ur - vr; yi1[j] = ui - vi;
                }
            }
        } else if (radix == 4) {
            const std::size_t q4 = 4 * q;
            const std::size_t mq = m * q;
            const std::size_t m2q = 2 * mq;
            const std::size_t m3q = 3 * mq;
            const double* __restrict w1r_p = (m > 1) ? st.tw_re.data() : nullptr;
            const double* __restrict w1i_p = (m > 1) ? st.tw_im_fwd.data() : nullptr;
            const double* __restrict w2r_p = (m > 1) ? (w1r_p + m) : nullptr;
            const double* __restrict w2i_p = (m > 1) ? (w1i_p + m) : nullptr;
            const double* __restrict w3r_p = (m > 1) ? (w1r_p + 2 * m) : nullptr;
            const double* __restrict w3i_p = (m > 1) ? (w1i_p + 2 * m) : nullptr;
            for (std::size_t p = 0; p < m; ++p) {
                const double w1r = (m > 1) ? w1r_p[p] : 1.0, w1i = (m > 1) ? (sgn * w1i_p[p]) : 0.0;
                const double w2r = (m > 1) ? w2r_p[p] : 1.0, w2i = (m > 1) ? (sgn * w2i_p[p]) : 0.0;
                const double w3r = (m > 1) ? w3r_p[p] : 1.0, w3i = (m > 1) ? (sgn * w3i_p[p]) : 0.0;
                const double* __restrict xr0 = in_re + p * q4;
                const double* __restrict xi0 = in_im + p * q4;
                const double* __restrict xr1 = xr0 + q, * __restrict xi1 = xi0 + q;
                const double* __restrict xr2 = xr0 + 2 * q, * __restrict xi2 = xi0 + 2 * q;
                const double* __restrict xr3 = xr0 + 3 * q, * __restrict xi3 = xi0 + 3 * q;
                double* __restrict yr0 = out_re + p * q, * __restrict yi0 = out_im + p * q;
                double* __restrict yr1 = yr0 + mq, * __restrict yi1 = yi0 + mq;
                double* __restrict yr2 = yr0 + m2q, * __restrict yi2 = yi0 + m2q;
                double* __restrict yr3 = yr0 + m3q, * __restrict yi3 = yi0 + m3q;
                for (std::size_t j = 0; j < q; ++j) {
                    const double a0r = xr0[j], a0i = xi0[j];
                    const double b1r = xr1[j], b1i = xi1[j];
                    const double b2r = xr2[j], b2i = xi2[j];
                    const double b3r = xr3[j], b3i = xi3[j];
                    const double a1r = b1r * w1r - b1i * w1i, a1i = b1r * w1i + b1i * w1r;
                    const double a2r = b2r * w2r - b2i * w2i, a2i = b2r * w2i + b2i * w2r;
                    const double a3r = b3r * w3r - b3i * w3i, a3i = b3r * w3i + b3i * w3r;
                    const double t0r = a0r + a2r, t0i = a0i + a2i;
                    const double t1r = a0r - a2r, t1i = a0i - a2i;
                    const double t2r = a1r + a3r, t2i = a1i + a3i;
                    const double d3r = a1r - a3r, d3i = a1i - a3i;
                    const double t3r = sgn * d3i, t3i = -sgn * d3r;
                    yr0[j] = t0r + t2r; yi0[j] = t0i + t2i;
                    yr1[j] = t1r + t3r; yi1[j] = t1i + t3i;
                    yr2[j] = t0r - t2r; yi2[j] = t0i - t2i;
                    yr3[j] = t1r - t3r; yi3[j] = t1i - t3i;
                }
            }
        } else if (radix == 3) {
            const std::size_t q3 = 3 * q;
            const std::size_t mq = m * q;
            const std::size_t m2q = 2 * mq;
            const double s3 = sgn * kSqrt3Half;
            const double* __restrict w1r_p = (m > 1) ? st.tw_re.data() : nullptr;
            const double* __restrict w1i_p = (m > 1) ? st.tw_im_fwd.data() : nullptr;
            const double* __restrict w2r_p = (m > 1) ? (w1r_p + m) : nullptr;
            const double* __restrict w2i_p = (m > 1) ? (w1i_p + m) : nullptr;
            for (std::size_t p = 0; p < m; ++p) {
                const double w1r = (m > 1) ? w1r_p[p] : 1.0, w1i = (m > 1) ? (sgn * w1i_p[p]) : 0.0;
                const double w2r = (m > 1) ? w2r_p[p] : 1.0, w2i = (m > 1) ? (sgn * w2i_p[p]) : 0.0;
                const double* __restrict xr0 = in_re + p * q3;
                const double* __restrict xi0 = in_im + p * q3;
                const double* __restrict xr1 = xr0 + q, * __restrict xi1 = xi0 + q;
                const double* __restrict xr2 = xr0 + 2 * q, * __restrict xi2 = xi0 + 2 * q;
                double* __restrict yr0 = out_re + p * q, * __restrict yi0 = out_im + p * q;
                double* __restrict yr1 = yr0 + mq, * __restrict yi1 = yi0 + mq;
                double* __restrict yr2 = yr0 + m2q, * __restrict yi2 = yi0 + m2q;
                for (std::size_t j = 0; j < q; ++j) {
                    const double a0r = xr0[j], a0i = xi0[j];
                    const double b1r = xr1[j], b1i = xi1[j];
                    const double b2r = xr2[j], b2i = xi2[j];
                    const double a1r = b1r * w1r - b1i * w1i, a1i = b1r * w1i + b1i * w1r;
                    const double a2r = b2r * w2r - b2i * w2i, a2i = b2r * w2i + b2i * w2r;
                    const double tr = a1r + a2r, ti = a1i + a2i;
                    const double dr = a1r - a2r, di = a1i - a2i;
                    const double mr = a0r - 0.5 * tr, mi = a0i - 0.5 * ti;
                    const double sr = s3 * di, si = -s3 * dr;
                    yr0[j] = a0r + tr; yi0[j] = a0i + ti;
                    yr1[j] = mr + sr;  yi1[j] = mi + si;
                    yr2[j] = mr - sr;  yi2[j] = mi - si;
                }
            }
        } else {  // radix == 5
            const std::size_t q5 = 5 * q;
            const std::size_t mq = m * q;
            const std::size_t m2q = 2 * mq, m3q = 3 * mq, m4q = 4 * mq;
            const double s1 = -sgn * kSin2Pi5;
            const double s2 = -sgn * kSin4Pi5;
            const double* __restrict w1r_p = (m > 1) ? st.tw_re.data() : nullptr;
            const double* __restrict w1i_p = (m > 1) ? st.tw_im_fwd.data() : nullptr;
            const double* __restrict w2r_p = (m > 1) ? (w1r_p + m) : nullptr;
            const double* __restrict w2i_p = (m > 1) ? (w1i_p + m) : nullptr;
            const double* __restrict w3r_p = (m > 1) ? (w1r_p + 2 * m) : nullptr;
            const double* __restrict w3i_p = (m > 1) ? (w1i_p + 2 * m) : nullptr;
            const double* __restrict w4r_p = (m > 1) ? (w1r_p + 3 * m) : nullptr;
            const double* __restrict w4i_p = (m > 1) ? (w1i_p + 3 * m) : nullptr;
            for (std::size_t p = 0; p < m; ++p) {
                const double w1r = (m > 1) ? w1r_p[p] : 1.0, w1i = (m > 1) ? (sgn * w1i_p[p]) : 0.0;
                const double w2r = (m > 1) ? w2r_p[p] : 1.0, w2i = (m > 1) ? (sgn * w2i_p[p]) : 0.0;
                const double w3r = (m > 1) ? w3r_p[p] : 1.0, w3i = (m > 1) ? (sgn * w3i_p[p]) : 0.0;
                const double w4r = (m > 1) ? w4r_p[p] : 1.0, w4i = (m > 1) ? (sgn * w4i_p[p]) : 0.0;
                const double* __restrict xr0 = in_re + p * q5;
                const double* __restrict xi0 = in_im + p * q5;
                const double* __restrict xr1 = xr0 + q, * __restrict xi1 = xi0 + q;
                const double* __restrict xr2 = xr0 + 2 * q, * __restrict xi2 = xi0 + 2 * q;
                const double* __restrict xr3 = xr0 + 3 * q, * __restrict xi3 = xi0 + 3 * q;
                const double* __restrict xr4 = xr0 + 4 * q, * __restrict xi4 = xi0 + 4 * q;
                double* __restrict yr0 = out_re + p * q, * __restrict yi0 = out_im + p * q;
                double* __restrict yr1 = yr0 + mq, * __restrict yi1 = yi0 + mq;
                double* __restrict yr2 = yr0 + m2q, * __restrict yi2 = yi0 + m2q;
                double* __restrict yr3 = yr0 + m3q, * __restrict yi3 = yi0 + m3q;
                double* __restrict yr4 = yr0 + m4q, * __restrict yi4 = yi0 + m4q;
                for (std::size_t j = 0; j < q; ++j) {
                    const double a0r = xr0[j], a0i = xi0[j];
                    const double b1r = xr1[j], b1i = xi1[j];
                    const double b2r = xr2[j], b2i = xi2[j];
                    const double b3r = xr3[j], b3i = xi3[j];
                    const double b4r = xr4[j], b4i = xi4[j];
                    const double a1r = b1r * w1r - b1i * w1i, a1i = b1r * w1i + b1i * w1r;
                    const double a2r = b2r * w2r - b2i * w2i, a2i = b2r * w2i + b2i * w2r;
                    const double a3r = b3r * w3r - b3i * w3i, a3i = b3r * w3i + b3i * w3r;
                    const double a4r = b4r * w4r - b4i * w4i, a4i = b4r * w4i + b4i * w4r;
                    const double t1r = a1r + a4r, t1i = a1i + a4i;
                    const double t2r = a2r + a3r, t2i = a2i + a3i;
                    const double d1r = a1r - a4r, d1i = a1i - a4i;
                    const double d2r = a2r - a3r, d2i = a2i - a3i;
                    yr0[j] = a0r + t1r + t2r;
                    yi0[j] = a0i + t1i + t2i;
                    const double y14er = a0r + kCos2Pi5 * t1r + kCos4Pi5 * t2r;
                    const double y14ei = a0i + kCos2Pi5 * t1i + kCos4Pi5 * t2i;
                    const double y23er = a0r + kCos4Pi5 * t1r + kCos2Pi5 * t2r;
                    const double y23ei = a0i + kCos4Pi5 * t1i + kCos2Pi5 * t2i;
                    const double y14or = -(s1 * d1i + s2 * d2i);
                    const double y14oi = (s1 * d1r + s2 * d2r);
                    const double y23or = -(s2 * d1i - s1 * d2i);
                    const double y23oi = (s2 * d1r - s1 * d2r);
                    yr1[j] = y14er + y14or; yi1[j] = y14ei + y14oi;
                    yr4[j] = y14er - y14or; yi4[j] = y14ei - y14oi;
                    yr2[j] = y23er + y23or; yi2[j] = y23ei + y23oi;
                    yr3[j] = y23er - y23or; yi3[j] = y23ei - y23oi;
                }
            }
        }
        std::swap(in_re, out_re);
        std::swap(in_im, out_im);
    }

    double* __restrict dst_d = reinterpret_cast<double*>(out);
    for (std::size_t i = 0; i < n; ++i) {
        dst_d[2 * i] = in_re[i];
        dst_d[2 * i + 1] = in_im[i];
    }
}

inline void fft_arbitrary_1d(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n,
    bool forward,
    std::vector<std::complex<double>>& scratch
) {
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    if (is_pow2(n)) {
        if (in != out) {
            std::copy(in, in + n, out);
        }
        fft_pow2_inplace(out, n, forward);
        return;
    }
    std::size_t tmp_n = n;
    while (tmp_n % 2 == 0) tmp_n /= 2;
    while (tmp_n % 3 == 0) tmp_n /= 3;
    while (tmp_n % 5 == 0) tmp_n /= 5;
    if (tmp_n == 1) {
        fft_5smooth_flat(in, out, n, forward);
        return;
    }

    // Bluestein chirp-Z transform
    const auto& plan = get_bluestein_plan(n);
    const std::size_t m = plan.m;
    scratch.assign(m, std::complex<double>(0.0, 0.0));
    std::complex<double>* a = scratch.data();

    if (forward) {
        for (std::size_t k = 0; k < n; ++k) {
            a[k] = in[k] * plan.chirp[k];
        }
        fft_pow2_inplace(a, m, true);
        for (std::size_t k = 0; k < m; ++k) {
            a[k] *= plan.b_fft_fwd[k];
        }
        fft_pow2_inplace(a, m, false);
        const double inv_m = 1.0 / static_cast<double>(m);
        for (std::size_t k = 0; k < n; ++k) {
            out[k] = (a[k] * inv_m) * plan.chirp[k];
        }
    } else {
        for (std::size_t k = 0; k < n; ++k) {
            a[k] = in[k] * std::conj(plan.chirp[k]);
        }
        fft_pow2_inplace(a, m, true);
        for (std::size_t k = 0; k < m; ++k) {
            a[k] *= plan.b_fft_bwd[k];
        }
        fft_pow2_inplace(a, m, false);
        const double inv_m = 1.0 / static_cast<double>(m);
        for (std::size_t k = 0; k < n; ++k) {
            out[k] = (a[k] * inv_m) * std::conj(plan.chirp[k]);
        }
    }
}

inline void rfft_even_1d(
    const double* in,
    std::size_t n_fft,
    std::complex<double>* out,  // size n_fft/2 + 1
    std::vector<std::complex<double>>& buf,
    std::vector<std::complex<double>>& scratch
) {
    const std::size_t m = n_fft >> 1;
    buf.resize(m);
    for (std::size_t k = 0; k < m; ++k) {
        buf[k] = std::complex<double>(in[2 * k], in[2 * k + 1]);
    }
    fft_arbitrary_1d(buf.data(), buf.data(), m, true, scratch);

    out[0] = std::complex<double>(buf[0].real() + buf[0].imag(), 0.0);
    out[m] = std::complex<double>(buf[0].real() - buf[0].imag(), 0.0);
    if (m <= 1) {
        return;
    }

    const auto& tbl = get_twiddles(n_fft);
    const std::complex<double>* tw = tbl.fwd.data();
    for (std::size_t k = 1; k < m; ++k) {
        const auto zk = buf[k];
        const auto zmk = std::conj(buf[m - k]);
        const auto z_even = 0.5 * (zk + zmk);
        const auto diff = zk - zmk;
        // -0.5i * (a + ib) = 0.5 * (b - ia)
        const std::complex<double> z_odd(0.5 * diff.imag(), -0.5 * diff.real());
        out[k] = z_even + tw[k] * z_odd;
    }
}

inline void irfft_even_1d(
    const std::complex<double>* in,  // size n_fft/2 + 1
    std::size_t n_fft,
    double* out,                     // size n_fft (scaled by 1/n_fft)
    std::vector<std::complex<double>>& buf,
    std::vector<std::complex<double>>& scratch
) {
    const std::size_t m = n_fft >> 1;
    buf.resize(m);

    const double e0 = 0.5 * (in[0].real() + in[m].real());
    const double o0 = 0.5 * (in[0].real() - in[m].real());
    buf[0] = std::complex<double>(e0, o0);

    if (m > 1) {
        const auto& tbl = get_twiddles(n_fft);
        const std::complex<double>* tw_bwd = tbl.bwd.data();
        for (std::size_t k = 1; k < m; ++k) {
            const auto xk = in[k];
            const auto xmk = std::conj(in[m - k]);
            const auto x_even = 0.5 * (xk + xmk);
            const auto x_odd = 0.5 * tw_bwd[k] * (xk - xmk);
            // x_even + i * x_odd
            buf[k] = std::complex<double>(x_even.real() - x_odd.imag(), x_even.imag() + x_odd.real());
        }
    }

    fft_arbitrary_1d(buf.data(), buf.data(), m, false, scratch);
    const double inv_m = 1.0 / static_cast<double>(m);
    for (std::size_t k = 0; k < m; ++k) {
        out[2 * k] = buf[k].real() * inv_m;
        out[2 * k + 1] = buf[k].imag() * inv_m;
    }
}

template <typename Fn>
inline void iterate_axis_lines(
    const shape_t& shape,
    const stride_t& stride_in,
    const stride_t& stride_out,
    std::size_t axis,
    Fn&& fn
) {
    const std::size_t ndim = shape.size();
    std::size_t outer_count = 1;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (d != axis) {
            outer_count *= shape[d];
        }
    }
    shape_t idx(ndim, 0);
    for (std::size_t outer = 0; outer < outer_count; ++outer) {
        std::ptrdiff_t off_in = 0;
        std::ptrdiff_t off_out = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            off_in += static_cast<std::ptrdiff_t>(idx[d]) * stride_in[d];
            off_out += static_cast<std::ptrdiff_t>(idx[d]) * stride_out[d];
        }
        fn(off_in, off_out);
        for (std::size_t d = ndim; d-- > 0;) {
            if (d == axis) {
                continue;
            }
            idx[d] += 1;
            if (idx[d] < shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}

}  // namespace detail

// Convenient 1D helpers (matching np.fft.rfft / np.fft.irfft)
inline void rfft_1d(
    const double* in,
    std::size_t n_in,
    std::size_t n_fft,
    std::complex<double>* out
) {
    if (n_fft == 0) {
        return;
    }
    if (n_fft == 1) {
        out[0] = std::complex<double>(n_in > 0 ? in[0] : 0.0, 0.0);
        return;
    }
    thread_local std::vector<double> pad_buf;
    thread_local std::vector<std::complex<double>> c_buf;
    thread_local std::vector<std::complex<double>> scratch;

    const double* src = in;
    if (n_in != n_fft) {
        pad_buf.assign(n_fft, 0.0);
        const std::size_t copy_n = std::min(n_in, n_fft);
        if (copy_n > 0) {
            std::copy(in, in + copy_n, pad_buf.data());
        }
        src = pad_buf.data();
    }

    if ((n_fft & 1U) == 0U) {
        detail::rfft_even_1d(src, n_fft, out, c_buf, scratch);
    } else {
        c_buf.resize(n_fft);
        for (std::size_t i = 0; i < n_fft; ++i) {
            c_buf[i] = std::complex<double>(src[i], 0.0);
        }
        detail::fft_arbitrary_1d(c_buf.data(), c_buf.data(), n_fft, true, scratch);
        const std::size_t n_half = n_fft / 2 + 1;
        std::copy(c_buf.data(), c_buf.data() + n_half, out);
    }
}

inline void irfft_1d(
    const std::complex<double>* in,
    std::size_t n_fft,
    double* out
) {
    if (n_fft == 0) {
        return;
    }
    if (n_fft == 1) {
        out[0] = in[0].real();
        return;
    }
    thread_local std::vector<std::complex<double>> c_buf;
    thread_local std::vector<std::complex<double>> scratch;

    if ((n_fft & 1U) == 0U) {
        detail::irfft_even_1d(in, n_fft, out, c_buf, scratch);
    } else {
        c_buf.resize(n_fft);
        c_buf[0] = std::complex<double>(in[0].real(), 0.0);
        const std::size_t n_half = n_fft / 2;
        for (std::size_t k = 1; k <= n_half; ++k) {
            c_buf[k] = in[k];
            c_buf[n_fft - k] = std::conj(in[k]);
        }
        detail::fft_arbitrary_1d(c_buf.data(), c_buf.data(), n_fft, false, scratch);
        const double inv_n = 1.0 / static_cast<double>(n_fft);
        for (std::size_t i = 0; i < n_fft; ++i) {
            out[i] = c_buf[i].real() * inv_n;
        }
    }
}

inline void fft_1d(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n,
    bool forward,
    double fct = 1.0
) {
    thread_local std::vector<std::complex<double>> scratch;
    detail::fft_arbitrary_1d(in, out, n, forward, scratch);
    if (fct != 1.0) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] *= fct;
        }
    }
}

// Multi-dimensional pocketfft-compatible interface (for M8.2b 3D charge_flipping & PDF)
template <typename T>
inline void c2c(
    const shape_t& shape,
    const stride_t& stride_in,
    const stride_t& stride_out,
    const shape_t& axes,
    bool forward,
    const std::complex<T>* data_in,
    std::complex<T>* data_out,
    T fct,
    std::size_t nthreads = 1
) {
    (void)nthreads;
    const std::size_t ndim = shape.size();
    if (ndim == 0 || axes.empty()) {
        return;
    }
    if (stride_in.size() != ndim || stride_out.size() != ndim) {
        throw std::invalid_argument("c2c: stride rank mismatch");
    }

    // Copy input to output if distinct buffers
    if (reinterpret_cast<const void*>(data_in) != reinterpret_cast<const void*>(data_out)) {
        shape_t idx(ndim, 0);
        std::size_t total = 1;
        for (std::size_t d = 0; d < ndim; ++d) total *= shape[d];
        for (std::size_t elem = 0; elem < total; ++elem) {
            std::ptrdiff_t off_in = 0;
            std::ptrdiff_t off_out = 0;
            for (std::size_t d = 0; d < ndim; ++d) {
                off_in += static_cast<std::ptrdiff_t>(idx[d]) * stride_in[d];
                off_out += static_cast<std::ptrdiff_t>(idx[d]) * stride_out[d];
            }
            const auto* pin = reinterpret_cast<const std::complex<T>*>(
                reinterpret_cast<const char*>(data_in) + off_in);
            auto* pout = reinterpret_cast<std::complex<T>*>(
                reinterpret_cast<char*>(data_out) + off_out);
            *pout = *pin;
            for (std::size_t d = ndim; d-- > 0;) {
                idx[d] += 1;
                if (idx[d] < shape[d]) break;
                idx[d] = 0;
            }
        }
    }

    thread_local std::vector<std::complex<double>> line_buf;
    thread_local std::vector<std::complex<double>> scratch;

    for (std::size_t ax_idx = 0; ax_idx < axes.size(); ++ax_idx) {
        const std::size_t axis = axes[ax_idx];
        const std::size_t n = shape[axis];
        const std::ptrdiff_t s_out = stride_out[axis];
        const double scale = (ax_idx + 1 == axes.size()) ? static_cast<double>(fct) : 1.0;
        line_buf.resize(n);

        detail::iterate_axis_lines(shape, stride_out, stride_out, axis, [&](std::ptrdiff_t, std::ptrdiff_t off_out) {
            char* base = reinterpret_cast<char*>(data_out) + off_out;
            for (std::size_t k = 0; k < n; ++k) {
                const auto* p = reinterpret_cast<const std::complex<T>*>(base + static_cast<std::ptrdiff_t>(k) * s_out);
                line_buf[k] = std::complex<double>(static_cast<double>(p->real()), static_cast<double>(p->imag()));
            }
            detail::fft_arbitrary_1d(line_buf.data(), line_buf.data(), n, forward, scratch);
            for (std::size_t k = 0; k < n; ++k) {
                auto* p = reinterpret_cast<std::complex<T>*>(base + static_cast<std::ptrdiff_t>(k) * s_out);
                *p = std::complex<T>(static_cast<T>(line_buf[k].real() * scale), static_cast<T>(line_buf[k].imag() * scale));
            }
        });
    }
}

template <typename T>
inline void r2c(
    const shape_t& shape,
    const stride_t& stride_in,
    const stride_t& stride_out,
    std::size_t axis,
    bool forward,
    const T* data_in,
    std::complex<T>* data_out,
    T fct,
    std::size_t nthreads = 1
) {
    (void)nthreads;
    const std::size_t n = shape[axis];
    const std::size_t n_out = n / 2 + 1;
    const std::ptrdiff_t s_in = stride_in[axis];
    const std::ptrdiff_t s_out = stride_out[axis];
    thread_local std::vector<double> line_in;
    thread_local std::vector<std::complex<double>> line_out;
    line_in.resize(n);
    line_out.resize(n_out);

    detail::iterate_axis_lines(shape, stride_in, stride_out, axis, [&](std::ptrdiff_t off_in, std::ptrdiff_t off_out) {
        const char* pin_base = reinterpret_cast<const char*>(data_in) + off_in;
        char* pout_base = reinterpret_cast<char*>(data_out) + off_out;
        for (std::size_t k = 0; k < n; ++k) {
            line_in[k] = static_cast<double>(*reinterpret_cast<const T*>(pin_base + static_cast<std::ptrdiff_t>(k) * s_in));
        }
        rfft_1d(line_in.data(), n, n, line_out.data());
        for (std::size_t k = 0; k < n_out; ++k) {
            auto v = line_out[k];
            if (!forward) {
                v = std::conj(v);
            }
            v *= static_cast<double>(fct);
            *reinterpret_cast<std::complex<T>*>(pout_base + static_cast<std::ptrdiff_t>(k) * s_out) =
                std::complex<T>(static_cast<T>(v.real()), static_cast<T>(v.imag()));
        }
    });
}

template <typename T>
inline void c2r(
    const shape_t& shape,
    const stride_t& stride_in,
    const stride_t& stride_out,
    std::size_t axis,
    bool forward,
    const std::complex<T>* data_in,
    T* data_out,
    T fct,
    std::size_t nthreads = 1
) {
    (void)nthreads;
    const std::size_t n = shape[axis];
    const std::size_t n_in = n / 2 + 1;
    const std::ptrdiff_t s_in = stride_in[axis];
    const std::ptrdiff_t s_out = stride_out[axis];
    thread_local std::vector<std::complex<double>> line_in;
    thread_local std::vector<double> line_out;
    line_in.resize(n_in);
    line_out.resize(n);

    // irfft_1d scales by 1/n, whereas pocketfft::c2r takes explicit fct
    const double eff_scale = static_cast<double>(n) * static_cast<double>(fct);

    detail::iterate_axis_lines(shape, stride_in, stride_out, axis, [&](std::ptrdiff_t off_in, std::ptrdiff_t off_out) {
        const char* pin_base = reinterpret_cast<const char*>(data_in) + off_in;
        char* pout_base = reinterpret_cast<char*>(data_out) + off_out;
        for (std::size_t k = 0; k < n_in; ++k) {
            const auto* p = reinterpret_cast<const std::complex<T>*>(pin_base + static_cast<std::ptrdiff_t>(k) * s_in);
            auto v = std::complex<double>(static_cast<double>(p->real()), static_cast<double>(p->imag()));
            if (forward) {
                v = std::conj(v);
            }
            line_in[k] = v;
        }
        irfft_1d(line_in.data(), n, line_out.data());
        for (std::size_t k = 0; k < n; ++k) {
            *reinterpret_cast<T*>(pout_base + static_cast<std::ptrdiff_t>(k) * s_out) =
                static_cast<T>(line_out[k] * eff_scale);
        }
    });
}

}  // namespace pocketfft
