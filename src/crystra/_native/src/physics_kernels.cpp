#include "physics_kernels.hpp"
#include "physics_internal.hpp"
#include "pocketfft_hdronly.h"

#include <Eigen/Core>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace newtopas_native {

namespace {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;
inline constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
inline constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
inline constexpr double kSqrt2Pi = 2.506628274631000502415765284811045253;
inline constexpr double kTwoSqrt2Ln2 = 2.354820045030949382023138652919399275;
inline constexpr double kG1 = 0.939437278699651333772340328410190910;  // 2*sqrt(ln2/pi)
inline constexpr double kG2 = 2.772588722239781237668928485832706272;  // 4*ln2
inline constexpr double kL1 = 0.636619772367581343075535053490057448;  // 2/pi
inline constexpr double kL2 = 4.0;
inline constexpr double kRadToDeg = 180.0 / kPi;
inline constexpr double kDegToRad = kPi / 180.0;
inline constexpr double kTwoRadToDeg = 360.0 / kPi;
inline constexpr double kLn0001 = -6.907755278982137052053974364053092623;  // ln(0.001)
inline constexpr double kMaToA = 1e-3;
inline constexpr double kMinusTwoPiSq = -19.739208802178716207512650932328562;

// ---------------------------------------------------------------------------
// NumPy array allocation helpers (must be called with GIL held)
// ---------------------------------------------------------------------------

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
    auto* heap_v = new std::vector<T>(std::move(v));
    T* raw = heap_v->data();
    nb::capsule owner(heap_v, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig>(raw, 1, shape, owner);
}

// ---------------------------------------------------------------------------
// Faddeeva w(z) real part (Re(wofz(x + i*y)) for y >= 0, full double precision)
// ---------------------------------------------------------------------------

inline double faddeeva_w_re_scalar(double x, double y_in) noexcept {
    const double ax = std::abs(x);
    const double y = std::abs(y_in);

    if (y == 0.0) {
        return std::exp(-ax * ax);
    }

    // Far-field Laplace continued fraction for |z| > 6.5 (y > 0)
    if (ax > 6.5 || y > 6.5) {
        if (ax < 1e140 && y < 1e140) {
            double cf_r = 0.0;
            double cf_i = 0.0;
            for (int n = 12; n >= 1; --n) {
                const double dr = ax - cf_r;
                const double di = y - cf_i;
                const double inv_nrm = (0.5 * static_cast<double>(n)) / (dr * dr + di * di);
                cf_r = dr * inv_nrm;
                cf_i = -di * inv_nrm;
            }
            const double dr = ax - cf_r;
            const double di = y - cf_i;
            // Re((i / sqrt(pi)) / (dr + i*di)) = di / (sqrt(pi) * (dr^2 + di^2))
            return di / (kSqrtPi * (dr * dr + di * di));
        }
        const std::complex<double> z(ax, y);
        std::complex<double> cf(0.0, 0.0);
        // 12-level continued fraction: i/sqrt(pi) / (z - 0.5/(z - 1/(z - ...)))
        for (int n = 12; n >= 1; --n) {
            cf = (0.5 * static_cast<double>(n)) / (z - cf);
        }
        const std::complex<double> w = std::complex<double>(0.0, 1.0 / kSqrtPi) / (z - cf);
        return w.real();
    }

    // Poisson-summed trapezoidal rule with h = 0.5 (exp(-4*pi^2) ~ 7.15e-18)
    // Choose unshifted or half-shifted grid so poles stay far from grid nodes
    static constexpr double kH = 0.5;
    static constexpr double kTwoPiOverH = 4.0 * kPi;
    static constexpr int kN = 13;

    static const std::array<double, kN + 1> exp_unshifted = [] {
        std::array<double, kN + 1> a{};
        for (int k = 0; k <= kN; ++k) {
            const double t = static_cast<double>(k) * kH;
            a[static_cast<std::size_t>(k)] = std::exp(-t * t);
        }
        return a;
    }();
    static const std::array<double, kN + 1> exp_shifted = [] {
        std::array<double, kN + 1> a{};
        for (int k = 0; k <= kN; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * kH;
            a[static_cast<std::size_t>(k)] = std::exp(-t * t);
        }
        return a;
    }();

    const double z2_r = ax * ax - y * y;
    const double z2_i = 2.0 * ax * y;
    const bool use_shifted = std::abs(std::sin((kPi / kH) * ax)) < 0.5;

    double sum_r = 0.0;
    double sum_i = 0.0;
    if (use_shifted) {
        double acc_r = 0.0;
        double acc_i = 0.0;
        for (int k = 0; k <= kN; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * kH;
            const double dr = z2_r - t * t;
            const double di = z2_i;
            const double w_k = exp_shifted[static_cast<std::size_t>(k)] / (dr * dr + di * di);
            acc_r += dr * w_k;
            acc_i -= di * w_k;
        }
        // (2*h) * z * acc
        sum_r = (2.0 * kH) * (ax * acc_r - y * acc_i);
        sum_i = (2.0 * kH) * (ax * acc_i + y * acc_r);
    } else {
        const double inv_z = 1.0 / (ax * ax + y * y);
        const double zr_inv = ax * inv_z;
        const double zi_inv = -y * inv_z;
        double tail_r = 0.0;
        double tail_i = 0.0;
        for (int k = 1; k <= kN; ++k) {
            const double t = static_cast<double>(k) * kH;
            const double dr = z2_r - t * t;
            const double di = z2_i;
            const double w_k = exp_unshifted[static_cast<std::size_t>(k)] / (dr * dr + di * di);
            tail_r += dr * w_k;
            tail_i -= di * w_k;
        }
        sum_r = kH * (zr_inv + 2.0 * (ax * tail_r - y * tail_i));
        sum_i = kH * (zi_inv + 2.0 * (ax * tail_i + y * tail_r));
    }

    // base_w = (i / pi) * (sum_r + i*sum_i) = (-sum_i / pi) + i*(sum_r / pi)
    const double base_r = -sum_i * (1.0 / kPi);
    const double base_i = sum_r * (1.0 / kPi);

    // Pole correction: -/+ 2 * exp(-z^2) / (exp(-2*pi*i*z/h) -/+ 1)
    const double exp_mz2_mag = std::exp(y * y - ax * ax);
    const double ang_mz2 = -2.0 * ax * y;
    const double emz_r = exp_mz2_mag * std::cos(ang_mz2);
    const double emz_i = exp_mz2_mag * std::sin(ang_mz2);

    const double p_mag = std::exp(kTwoPiOverH * y);
    const double p_ang = -kTwoPiOverH * ax;
    const double pr = p_mag * std::cos(p_ang);
    const double pi_v = p_mag * std::sin(p_ang);

    double pole_r = 0.0;
    double pole_i = 0.0;
    if (use_shifted) {
        const double den_r = pr + 1.0;
        const double inv_den = 2.0 / (den_r * den_r + pi_v * pi_v);
        pole_r = (emz_r * den_r + emz_i * pi_v) * inv_den;
        pole_i = (emz_i * den_r - emz_r * pi_v) * inv_den;
    } else {
        const double den_r = pr - 1.0;
        const double inv_den = -2.0 / (den_r * den_r + pi_v * pi_v);
        pole_r = (emz_r * den_r + emz_i * pi_v) * inv_den;
        pole_i = (emz_i * den_r - emz_r * pi_v) * inv_den;
    }

    double w_r = base_r + pole_r;
    if (y_in < 0.0) {
        // Re(2*exp(-z^2) - conj(w)) = 2*emz_r - w_r
        (void)base_i;
        (void)pole_i;
        w_r = 2.0 * emz_r - w_r;
    }
    return w_r;
}

// ---------------------------------------------------------------------------
// 47-node Voigt natural cubic spline (exact match to peak_types.py:27-259)
// ---------------------------------------------------------------------------

struct VoigtSplineTables {
    static constexpr int kN = 47;
    std::array<double, kN> t{};
    std::array<std::array<double, kN - 1>, 4> fh_c{};
    std::array<std::array<double, kN - 1>, 4> feta_c{};

    static void build_natural_spline(
        const std::array<double, kN>& x,
        const std::array<double, kN>& y,
        std::array<std::array<double, kN - 1>, 4>& coeffs
    ) {
        std::array<double, kN - 1> h{};
        std::array<double, kN - 1> dy{};
        for (int i = 0; i < kN - 1; ++i) {
            h[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i + 1)] - x[static_cast<std::size_t>(i)];
            dy[static_cast<std::size_t>(i)] =
                (y[static_cast<std::size_t>(i + 1)] - y[static_cast<std::size_t>(i)]) / h[static_cast<std::size_t>(i)];
        }
        constexpr int kInt = kN - 2;
        std::array<double, kInt> a_diag{};
        std::array<double, kInt> b_diag{};
        std::array<double, kInt> c_diag{};
        std::array<double, kInt> d_vec{};
        for (int i = 0; i < kInt; ++i) {
            b_diag[static_cast<std::size_t>(i)] =
                2.0 * (h[static_cast<std::size_t>(i)] + h[static_cast<std::size_t>(i + 1)]);
            d_vec[static_cast<std::size_t>(i)] =
                6.0 * (dy[static_cast<std::size_t>(i + 1)] - dy[static_cast<std::size_t>(i)]);
            if (i + 1 < kInt) {
                a_diag[static_cast<std::size_t>(i)] = h[static_cast<std::size_t>(i + 1)];
                c_diag[static_cast<std::size_t>(i)] = h[static_cast<std::size_t>(i + 1)];
            }
        }
        for (int i = 1; i < kInt; ++i) {
            const double w = a_diag[static_cast<std::size_t>(i - 1)] / b_diag[static_cast<std::size_t>(i - 1)];
            b_diag[static_cast<std::size_t>(i)] -= w * c_diag[static_cast<std::size_t>(i - 1)];
            d_vec[static_cast<std::size_t>(i)] -= w * d_vec[static_cast<std::size_t>(i - 1)];
        }
        std::array<double, kN> m{};
        m[static_cast<std::size_t>(kInt)] = d_vec[static_cast<std::size_t>(kInt - 1)] / b_diag[static_cast<std::size_t>(kInt - 1)];
        for (int i = kInt - 2; i >= 0; --i) {
            m[static_cast<std::size_t>(i + 1)] =
                (d_vec[static_cast<std::size_t>(i)] -
                 c_diag[static_cast<std::size_t>(i)] * m[static_cast<std::size_t>(i + 2)]) /
                b_diag[static_cast<std::size_t>(i)];
        }
        for (int i = 0; i < kN - 1; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            coeffs[0][ui] = (m[ui + 1] - m[ui]) / (6.0 * h[ui]);
            coeffs[1][ui] = 0.5 * m[ui];
            coeffs[2][ui] = dy[ui] - h[ui] * (2.0 * m[ui] + m[ui + 1]) / 6.0;
            coeffs[3][ui] = y[ui];
        }
    }

    VoigtSplineTables() {
        t = {
            0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03,
            0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35,
            0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
            0.875, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.975,
            0.98, 0.985, 0.99, 0.995, 0.997, 0.9985, 0.9995,
        };
        const std::array<double, kN> fh = {
            1.0000000000, 0.9997901350, 0.9995885186, 0.9991821382, 0.9979387920,
            0.9957927186, 0.9935663017, 0.9912726471, 0.9889240699, 0.9865320595,
            0.9816594248, 0.9767294005, 0.9645185607, 0.9528879371, 0.9420130205,
            0.9317965895, 0.9124882547, 0.8937420221, 0.8756935894, 0.8591074235,
            0.8443258828, 0.8312900897, 0.8202904938, 0.8122964191, 0.8084592190,
            0.8095326460, 0.8160346028, 0.8288687554, 0.8492381207, 0.8774012301,
            0.8939591369, 0.9117907970, 0.9192389552, 0.9268688380, 0.9346968549,
            0.9427539784, 0.9510882074, 0.9597668292, 0.9688783702, 0.9736303441,
            0.9785341251, 0.9836073468, 0.9888691577, 0.9943402159, 0.9965921407,
            0.9983062616, 0.9994610616,
        };
        const std::array<double, kN> feta = {
            0.0000000000, 0.0007294534, 0.0013629580, 0.0026438701, 0.0065923976,
            0.0134862605, 0.0207047889, 0.0281783891, 0.0358451240, 0.0436503110,
            0.0594910756, 0.0753922855, 0.1141496277, 0.1504676196, 0.1844169260,
            0.2168131126, 0.2803223688, 0.3448615301, 0.4104015232, 0.4760813213,
            0.5416104828, 0.6065900934, 0.6700298904, 0.7308549137, 0.7882257609,
            0.8409418486, 0.8870356527, 0.9248249516, 0.9543734239, 0.9766669716,
            0.9848704606, 0.9906034528, 0.9921240590, 0.9931995970, 0.9938605793,
            0.9941738261, 0.9942534442, 0.9942727515, 0.9944768911, 0.9947477141,
            0.9951958182, 0.9958778316, 0.9968572868, 0.9982049968, 0.9988645007,
            0.9994091989, 0.9997973689,
        };
        build_natural_spline(t, fh, fh_c);
        build_natural_spline(t, feta, feta_c);
    }

    double eval_fh(double t_val) const noexcept {
        return eval_impl(t_val, fh_c);
    }

    double eval_feta(double t_val) const noexcept {
        return eval_impl(t_val, feta_c);
    }

    static double last_fh() noexcept { return 0.9994610616; }
    static double last_feta() noexcept { return 0.9997973689; }
    static constexpr double t_max() noexcept { return 0.9995; }

private:
    double eval_impl(double t_val, const std::array<std::array<double, kN - 1>, 4>& c) const noexcept {
        constexpr int n_seg = kN - 1;
        int idx = 0;
        if (t_val <= t[0]) {
            idx = 0;
        } else if (t_val >= t[kN - 1]) {
            idx = n_seg - 1;
        } else {
            auto it = std::upper_bound(t.begin(), t.end(), t_val);
            idx = static_cast<int>(it - t.begin()) - 1;
            idx = std::clamp(idx, 0, n_seg - 1);
        }
        const auto ui = static_cast<std::size_t>(idx);
        const double dt = t_val - t[ui];
        return ((c[0][ui] * dt + c[1][ui]) * dt + c[2][ui]) * dt + c[3][ui];
    }
};

inline const VoigtSplineTables& voigt_tables() {
    static const VoigtSplineTables tbl;
    return tbl;
}

// ---------------------------------------------------------------------------
// Analytical peak profile evaluations
// ---------------------------------------------------------------------------

// PeakTypeData moved to physics_internal.hpp

inline void normalize_numerical_area(const double* x, double* y, std::size_t n) {
    if (n < 2) {
        return;
    }
    const double d0 = x[1] - x[0];
    bool unif = true;
    const double tol = 1e-12 + 1e-6 * std::abs(d0);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        if (std::abs((x[i + 1] - x[i]) - d0) > tol) {
            unif = false;
            break;
        }
    }
    double area = 0.0;
    if (unif) {
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) s += y[i];
        area = s * std::abs(d0);
    } else {
        double tr = 0.0;
        for (std::size_t i = 0; i + 1 < n; ++i) {
            tr += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
        }
        area = std::abs(tr);
    }
    if (area > 0.0) {
        const double inv = 1.0 / area;
        for (std::size_t i = 0; i < n; ++i) y[i] *= inv;
    }
}

inline double validate_width(double w, bool force_pos, bool allow_zero = false) {
    if (force_pos) {
        w = std::abs(w);
    }
    if (allow_zero) {
        if (w < 0.0) throw std::invalid_argument("Negative FWHM encountered");
        return w;
    }
    if (w <= 0.0) throw std::invalid_argument("FWHM must be > 0");
    return w;
}

inline void eval_gaussian(
    const double* x, std::size_t n, double x0, double fwhm,
    bool force_pos, bool num_area, double* out
) {
    const double h = validate_width(fwhm, force_pos);
    const double a = kG1 / h;
    const double inv_h = 1.0 / h;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = (x[i] - x0) * inv_h;
        const double g_arg = kG2 * u * u;
        out[i] = (g_arg < 50.0) ? (a * std::exp(-g_arg)) : 0.0;
    }
    if (num_area) normalize_numerical_area(x, out, n);
}

inline void eval_lorentzian(
    const double* x, std::size_t n, double x0, double fwhm,
    bool force_pos, bool num_area, double* out
) {
    const double h = validate_width(fwhm, force_pos);
    const double a = kL1 / h;
    const double inv_h = 1.0 / h;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = (x[i] - x0) * inv_h;
        out[i] = a / (1.0 + kL2 * u * u);
    }
    if (num_area) normalize_numerical_area(x, out, n);
}

inline void eval_pv(
    const double* x, std::size_t n, double x0, double pv_fwhm, double pv_lor,
    bool force_pos, bool num_area, double* out
) {
    const double h = validate_width(pv_fwhm, force_pos);
    const double eta = std::clamp(pv_lor, 0.0, 1.0);
    const double one_m_eta = 1.0 - eta;
    const double inv_h = 1.0 / h;
    const double gau_c = one_m_eta * (kG1 * inv_h);
    if (eta == 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            const double sdx = (x[i] - x0) * inv_h;
            const double g_arg = kG2 * sdx * sdx;
            out[i] = (g_arg < 50.0) ? (gau_c * std::exp(-g_arg)) : 0.0;
        }
    } else {
        const double lor_c = eta * (kL1 * inv_h);
        for (std::size_t i = 0; i < n; ++i) {
            const double sdx = (x[i] - x0) * inv_h;
            const double dx2 = sdx * sdx;
            const double g_arg = kG2 * dx2;
            out[i] = lor_c / (1.0 + kL2 * dx2) + ((g_arg < 50.0) ? (gau_c * std::exp(-g_arg)) : 0.0);
        }
    }
    if (num_area) normalize_numerical_area(x, out, n);
}

inline void eval_voigt(
    const double* x, std::size_t n, double x0, double g_fwhm, double l_fwhm,
    bool more_acc, bool num_lg_conv, bool force_pos, bool num_area, double* out
) {
    double g = g_fwhm;
    double l = l_fwhm;
    if (force_pos) {
        g = std::abs(g);
        l = std::abs(l);
    } else if (g < 0.0 || l < 0.0) {
        throw std::invalid_argument("Negative FWHM encountered in voigt");
    }
    if (g == 0.0 && l == 0.0) {
        throw std::invalid_argument("At least one of g_fwhm or l_fwhm must be > 0");
    }
    if (g == 0.0) {
        eval_lorentzian(x, n, x0, l, force_pos, num_area, out);
        return;
    }
    if (l == 0.0) {
        eval_gaussian(x, n, x0, g, force_pos, num_area, out);
        return;
    }
    if (more_acc || num_lg_conv) {
        const double sigma = g / kTwoSqrt2Ln2;
        const double gamma = 0.5 * l;
        const double inv_s_sqrt2 = 1.0 / (sigma * kSqrt2);
        const double norm = 1.0 / (sigma * kSqrt2Pi);
        const double y_im = gamma * inv_s_sqrt2;
        for (std::size_t i = 0; i < n; ++i) {
            const double x_re = (x[i] - x0) * inv_s_sqrt2;
            out[i] = faddeeva_w_re_scalar(x_re, y_im) * norm;
        }
        if (num_area) normalize_numerical_area(x, out, n);
        return;
    }
    const double total = g + l;
    const double t = std::min(l / total, VoigtSplineTables::t_max());
    const auto& tbl = voigt_tables();
    const double hv = total * tbl.eval_fh(t);
    const double eta = std::clamp(tbl.eval_feta(t), 0.0, 1.0);
    eval_pv(x, n, x0, hv, eta, force_pos, num_area, out);
}

inline void eval_spv(
    const double* x, std::size_t n, double x0,
    double spv_h1, double spv_h2, double spv_l1, double spv_l2,
    bool force_pos, bool num_area, double* out
) {
    const double h1 = validate_width(spv_h1, force_pos);
    const double h2 = validate_width(spv_h2, force_pos);
    const double l1 = std::clamp(spv_l1, 0.0, 1.0);
    const double l2 = std::clamp(spv_l2, 0.0, 1.0);
    const double fw1 = 2.0 * h1;
    const double fw2 = 2.0 * h2;
    const double p_l0 = (l1 * kL1 + (1.0 - l1) * kG1) / fw1;
    const double p_r0 = (l2 * kL1 + (1.0 - l2) * kG1) / fw2;
    const double a = p_l0 / p_r0;
    const double s_l = 2.0 / (1.0 + a);
    const double s_r = 2.0 * a / (1.0 + a);
    const double inv_fw1 = 1.0 / fw1;
    const double inv_fw2 = 1.0 / fw2;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - x0;
        if (dx < 0.0) {
            const double u = dx * inv_fw1;
            const double u2 = u * u;
            const double pl = l1 * (kL1 * inv_fw1) / (1.0 + kL2 * u2) +
                              (1.0 - l1) * (kG1 * inv_fw1) * std::exp(-kG2 * u2);
            out[i] = s_l * pl;
        } else {
            const double u = dx * inv_fw2;
            const double u2 = u * u;
            const double pr = l2 * (kL1 * inv_fw2) / (1.0 + kL2 * u2) +
                              (1.0 - l2) * (kG1 * inv_fw2) * std::exp(-kG2 * u2);
            out[i] = s_r * pr;
        }
    }
    if (num_area) normalize_numerical_area(x, out, n);
}

inline void eval_spvii(
    const double* x, std::size_t n, double x0,
    double h1, double h2, double m1, double m2,
    bool force_pos, bool num_area, double* out
) {
    if (m1 <= 0.5 || m2 <= 0.5) {
        std::fill(out, out + n, 0.0);
        return;
    }
    const double h1v = validate_width(h1, force_pos);
    const double h2v = validate_width(h2, force_pos);
    const double b1 = (std::pow(2.0, 1.0 / m1) - 1.0) / (h1v * h1v);
    const double b2 = (std::pow(2.0, 1.0 / m2) - 1.0) / (h2v * h2v);
    const double gr1 = std::exp(std::lgamma(m1 - 0.5) - std::lgamma(m1));
    const double gr2 = std::exp(std::lgamma(m2 - 0.5) - std::lgamma(m2));
    const double norm_a = 0.5 * kSqrtPi * (gr1 / std::sqrt(b1) + gr2 / std::sqrt(b2));
    const double inv_norm = 1.0 / norm_a;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - x0;
        const double dx2 = dx * dx;
        if (dx < 0.0) {
            out[i] = std::exp(-m1 * std::log1p(b1 * dx2)) * inv_norm;
        } else {
            out[i] = std::exp(-m2 * std::log1p(b2 * dx2)) * inv_norm;
        }
    }
    if (num_area) normalize_numerical_area(x, out, n);
}

inline void eval_peak_type_exact(
    const PeakTypeData& pt,
    const double* x,
    std::size_t n,
    double x0,
    double comp_lor,
    double comp_gauss,
    double lh_ratio,
    double* out,
    std::vector<double>& tmp_buf
) {
    double lor_conv = pt.lor_fwhm;
    double gauss_conv = pt.gauss_fwhm;
    if (pt.force_positive_fwhm) {
        lor_conv = std::abs(lor_conv);
        gauss_conv = std::abs(gauss_conv);
    } else if (lor_conv < 0.0 || gauss_conv < 0.0) {
        throw std::invalid_argument("Negative FWHM encountered in PeakType");
    }

    if (pt.kind == PeakKind::FP) {
        const double l_tot = comp_lor + lor_conv;
        const double g_tot = std::hypot(comp_gauss, gauss_conv);
        eval_voigt(x, n, x0, g_tot, l_tot, pt.more_accurate_voigt, pt.numerical_lor_gauss_conv,
                   pt.force_positive_fwhm, pt.numerical_area, out);
        return;
    }
    if (pt.kind == PeakKind::PV) {
        const double pv_fwhm_raw = pt.p[0] * lh_ratio;
        const bool allow_zero_pv = (lor_conv + gauss_conv) > 0.0;
        const double h_base = validate_width(pv_fwhm_raw, pt.force_positive_fwhm && !allow_zero_pv, allow_zero_pv);
        const double eta = std::clamp(pt.p[1], 0.0, 1.0);
        if (lor_conv == 0.0 && gauss_conv == 0.0) {
            eval_pv(x, n, x0, h_base, eta, pt.force_positive_fwhm, pt.numerical_area, out);
            return;
        }
        std::fill(out, out + n, 0.0);
        tmp_buf.resize(n);
        if (eta > 0.0) {
            eval_voigt(x, n, x0, gauss_conv, h_base + lor_conv, pt.more_accurate_voigt,
                       pt.numerical_lor_gauss_conv, pt.force_positive_fwhm, false, tmp_buf.data());
            for (std::size_t i = 0; i < n; ++i) out[i] += eta * tmp_buf[i];
        }
        if (eta < 1.0) {
            eval_voigt(x, n, x0, std::hypot(h_base, gauss_conv), lor_conv, pt.more_accurate_voigt,
                       pt.numerical_lor_gauss_conv, pt.force_positive_fwhm, false, tmp_buf.data());
            const double w2 = 1.0 - eta;
            for (std::size_t i = 0; i < n; ++i) out[i] += w2 * tmp_buf[i];
        }
        if (pt.numerical_area) normalize_numerical_area(x, out, n);
        return;
    }
    if (pt.kind == PeakKind::SPV) {
        eval_spv(x, n, x0, pt.p[0] * lh_ratio, pt.p[1] * lh_ratio, pt.p[2], pt.p[3],
                 pt.force_positive_fwhm, pt.numerical_area, out);
        return;
    }
    // PVII and SPVII
    eval_spvii(x, n, x0, pt.p[0] * lh_ratio, pt.p[1] * lh_ratio, pt.p[2], pt.p[3],
               pt.force_positive_fwhm, pt.numerical_area, out);
}

inline void eval_peak_type(
    const PeakTypeData& pt,
    const double* x,
    std::size_t n,
    double x0,
    double comp_lor,
    double comp_gauss,
    double lh_ratio,
    double* out,
    std::vector<double>& tmp_buf,
    bool allow_fast_tail = false
) {
    if (
        allow_fast_tail
        && (pt.kind == PeakKind::FP || pt.kind == PeakKind::PV)
        && !pt.numerical_area
        && !pt.more_accurate_voigt
        && !pt.numerical_lor_gauss_conv
        && n >= 512
        && x[1] > x[0]
    ) {
        const double dx = x[1] - x[0];
        const double tol = 1e-10 + 1e-7 * dx;
        bool is_unif = true;
        for (std::size_t i = 1; i + 1 < n; ++i) {
            if (std::abs((x[i + 1] - x[i]) - dx) > tol) {
                is_unif = false;
                break;
            }
        }
        if (is_unif) {
            constexpr std::int64_t S = 8;
            const double h_eff = (pt.kind == PeakKind::FP)
                ? (std::abs(comp_lor + pt.lor_fwhm) + std::hypot(comp_gauss, pt.gauss_fwhm))
                : (std::abs(pt.p[0] * lh_ratio) + std::abs(pt.lor_fwhm) + std::abs(pt.gauss_fwhm));
            const double core_hw = std::max(1.0, 9.0 * h_eff);
            const std::int64_t n_i = static_cast<std::int64_t>(n);
            const std::int64_t i_c = static_cast<std::int64_t>(std::llround((x0 - x[0]) / dx));
            const std::int64_t i_rad = static_cast<std::int64_t>(std::ceil(core_hw / dx));
            std::int64_t i_lo = std::max<std::int64_t>(0, i_c - i_rad);
            std::int64_t i_hi = std::min<std::int64_t>(n_i - 1, i_c + i_rad);
            const bool do_left = (i_lo >= 2 * S && i_lo < i_hi);
            const bool do_right = (i_hi >= 0 && (n_i - 1 - i_hi) >= 2 * S && i_lo < i_hi);
            if (do_left) {
                i_lo = (i_lo / S) * S;
            } else {
                i_lo = 0;
            }
            if (do_right) {
                i_hi = (n_i - 1) - (((n_i - 1 - i_hi) / S) * S);
            } else {
                i_hi = n_i - 1;
            }
            if ((do_left || do_right) && i_hi - i_lo >= S) {
                eval_peak_type_exact(
                    pt, x + i_lo, static_cast<std::size_t>(i_hi - i_lo + 1),
                    x0, comp_lor, comp_gauss, lh_ratio, out + i_lo, tmp_buf
                );
                struct CubicWeights {
                    double wm1[S], w0[S], w1[S], w2[S];
                    double f0[S], f1[S], f2[S], f3[S];
                    CubicWeights() {
                        for (std::int64_t r = 0; r < S; ++r) {
                            const double t = static_cast<double>(r) / static_cast<double>(S);
                            wm1[r] = t * (t - 1.0) * (t - 2.0) / (-6.0);
                            w0[r] = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
                            w1[r] = (t + 1.0) * t * (t - 2.0) / (-2.0);
                            w2[r] = (t + 1.0) * t * (t - 1.0) / 6.0;
                            f0[r] = (t - 1.0) * (t - 2.0) * (t - 3.0) / (-6.0);
                            f1[r] = t * (t - 2.0) * (t - 3.0) / 2.0;
                            f2[r] = t * (t - 1.0) * (t - 3.0) / (-2.0);
                            f3[r] = t * (t - 1.0) * (t - 2.0) / 6.0;
                        }
                    }
                };
                static const CubicWeights cw;
                thread_local std::vector<double> kx_buf, ky_buf;

                if (do_left) {
                    const std::int64_t K_L = i_lo / S;
                    kx_buf.resize(static_cast<std::size_t>(K_L));
                    ky_buf.resize(static_cast<std::size_t>(K_L));
                    for (std::int64_t m = 0; m < K_L; ++m) kx_buf[static_cast<std::size_t>(m)] = x[m * S];
                    eval_peak_type_exact(
                        pt, kx_buf.data(), static_cast<std::size_t>(K_L),
                        x0, comp_lor, comp_gauss, lh_ratio, ky_buf.data(), tmp_buf
                    );
                    for (std::int64_t m = 0; m < K_L; ++m) out[m * S] = ky_buf[static_cast<std::size_t>(m)];
                    // m = 0 uses knots 0, S, 2S, 3S
                    {
                        const double y0 = out[0], y1 = out[S], y2 = out[2 * S], y3 = out[3 * S];
                        for (std::int64_t r = 1; r < S; ++r) {
                            const double v = cw.f0[r] * y0 + cw.f1[r] * y1 + cw.f2[r] * y2 + cw.f3[r] * y3;
                            out[r] = v > 0.0 ? v : 0.0;
                        }
                    }
                    for (std::int64_t m = 1; m < K_L; ++m) {
                        const std::int64_t base = m * S;
                        const double ym1 = out[base - S], y0 = out[base], y1 = out[base + S], y2 = out[base + 2 * S];
                        for (std::int64_t r = 1; r < S; ++r) {
                            const double v = cw.wm1[r] * ym1 + cw.w0[r] * y0 + cw.w1[r] * y1 + cw.w2[r] * y2;
                            out[base + r] = v > 0.0 ? v : 0.0;
                        }
                    }
                }
                if (do_right) {
                    const std::int64_t K_R = (n_i - 1 - i_hi) / S;
                    kx_buf.resize(static_cast<std::size_t>(K_R));
                    ky_buf.resize(static_cast<std::size_t>(K_R));
                    for (std::int64_t m = 0; m < K_R; ++m) kx_buf[static_cast<std::size_t>(m)] = x[i_hi + (m + 1) * S];
                    eval_peak_type_exact(
                        pt, kx_buf.data(), static_cast<std::size_t>(K_R),
                        x0, comp_lor, comp_gauss, lh_ratio, ky_buf.data(), tmp_buf
                    );
                    for (std::int64_t m = 0; m < K_R; ++m) out[i_hi + (m + 1) * S] = ky_buf[static_cast<std::size_t>(m)];
                    for (std::int64_t m = 0; m < K_R - 1; ++m) {
                        const std::int64_t base = i_hi + m * S;
                        const double ym1 = out[base - S], y0 = out[base], y1 = out[base + S], y2 = out[base + 2 * S];
                        for (std::int64_t r = 1; r < S; ++r) {
                            const double v = cw.wm1[r] * ym1 + cw.w0[r] * y0 + cw.w1[r] * y1 + cw.w2[r] * y2;
                            out[base + r] = v > 0.0 ? v : 0.0;
                        }
                    }
                    // last interval m = K_R - 1 uses knots at K_R-3, K_R-2, K_R-1, K_R relative to i_hi
                    {
                        const std::int64_t base0 = i_hi + (K_R - 3) * S;
                        const std::int64_t base = i_hi + (K_R - 1) * S;
                        const double y0 = out[base0], y1 = out[base0 + S], y2 = out[base0 + 2 * S], y3 = out[base0 + 3 * S];
                        for (std::int64_t r = 1; r < S; ++r) {
                            // t = 2 + r / S on (0, 1, 2, 3): evaluate cubic Lagrange
                            const double t = 2.0 + static_cast<double>(r) / static_cast<double>(S);
                            const double c0 = (t - 1.0) * (t - 2.0) * (t - 3.0) / (-6.0);
                            const double c1 = t * (t - 2.0) * (t - 3.0) / 2.0;
                            const double c2 = t * (t - 1.0) * (t - 3.0) / (-2.0);
                            const double c3 = t * (t - 1.0) * (t - 2.0) / 6.0;
                            const double v = c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3;
                            out[base + r] = v > 0.0 ? v : 0.0;
                        }
                    }
                }
                return;
            }
        }
    }
    eval_peak_type_exact(pt, x, n, x0, comp_lor, comp_gauss, lh_ratio, out, tmp_buf);
}

// ---------------------------------------------------------------------------
// Convolution Kernels (exact match to fpa_conv.py)
// ---------------------------------------------------------------------------

// ConvOpDesc moved to physics_internal.hpp

struct ConvKernel {
    std::vector<double> weights;  // samples * dx
    std::int64_t origin_idx = 0;
    double area = 1.0;
    double attenuation = 1.0;
    double raw_weight_sum = 1.0;
    mutable std::size_t cached_fft_n = 0;
    mutable std::vector<std::complex<double>> cached_fft_w;
};

inline ConvKernel make_delta_kernel(
    double dx, double area = 1.0, double attenuation = 1.0, double raw_weight_sum = 1.0
) {
    (void)dx;
    ConvKernel k;
    k.weights = {area};
    k.origin_idx = 0;
    k.area = area;
    k.attenuation = attenuation;
    k.raw_weight_sum = raw_weight_sum;
    return k;
}

inline void kernel_from_binned_weights_into(
    ConvKernel& out,
    std::vector<double>& w,
    double dx,
    std::int64_t origin_idx,
    double target_area = 1.0,
    double attenuation = 1.0,
    double raw_weight_sum = std::numeric_limits<double>::quiet_NaN(),
    double trim_tol = 1e-15
) {
    (void)dx;
    const double eff_raw = std::isnan(raw_weight_sum) ? target_area : raw_weight_sum;
    const std::size_t n = w.size();
    double w_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) w_sum += w[i];
    if (w_sum <= 0.0 || !std::isfinite(w_sum)) {
        out.weights.assign(1, target_area);
        out.origin_idx = 0;
        out.area = target_area;
        out.attenuation = attenuation;
        out.raw_weight_sum = eff_raw;
        out.cached_fft_n = 0;
        return;
    }
    const double scale1 = target_area / w_sum;
    for (std::size_t i = 0; i < n; ++i) w[i] *= scale1;

    if (trim_tol > 0.0 && n > 1) {
        const double thresh = trim_tol * target_area;
        std::int64_t lo = origin_idx;
        std::int64_t hi = origin_idx;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(w[i]) > thresh) {
                if (static_cast<std::int64_t>(i) < lo) lo = static_cast<std::int64_t>(i);
                break;
            }
        }
        for (std::size_t i = n; i-- > 0;) {
            if (std::abs(w[i]) > thresh) {
                if (static_cast<std::int64_t>(i) > hi) hi = static_cast<std::int64_t>(i);
                break;
            }
        }
        lo = std::max<std::int64_t>(0, lo);
        hi = std::min<std::int64_t>(static_cast<std::int64_t>(n) - 1, hi);
        if (lo > 0 || hi < static_cast<std::int64_t>(n) - 1) {
            const std::size_t new_n = static_cast<std::size_t>(hi - lo + 1);
            if (lo > 0) {
                std::memmove(w.data(), w.data() + lo, new_n * sizeof(double));
            }
            w.resize(new_n);
            origin_idx -= lo;
        }
        double s2 = 0.0;
        for (double v : w) s2 += v;
        if (s2 > 0.0) {
            const double scale2 = target_area / s2;
            for (double& v : w) v *= scale2;
        }
    }

    out.weights.swap(w);
    out.origin_idx = origin_idx;
    out.area = target_area;
    out.attenuation = attenuation;
    out.raw_weight_sum = eff_raw;
    out.cached_fft_n = 0;
}

inline ConvKernel kernel_from_binned_weights(
    std::vector<double>& w,
    double dx,
    std::int64_t origin_idx,
    double target_area = 1.0,
    double attenuation = 1.0,
    double raw_weight_sum = std::numeric_limits<double>::quiet_NaN(),
    double trim_tol = 1e-15
) {
    ConvKernel out;
    kernel_from_binned_weights_into(out, w, dx, origin_idx, target_area, attenuation, raw_weight_sum, trim_tol);
    return out;
}

inline std::size_t next_fast_even_235(std::size_t n_full) noexcept {
    if (n_full <= 256) return pocketfft::detail::next_pow2(n_full);
    std::size_t m = (n_full + 1) >> 1;
    while (true) {
        std::size_t t = m;
        while ((t & 1U) == 0U) t >>= 1U;
        while ((t % 3U) == 0U) t /= 3U;
        while ((t % 5U) == 0U) t /= 5U;
        if (t == 1U) return m << 1U;
        ++m;
    }
}

inline void linear_convolve_full(
    const double* a, std::size_t na,
    const double* b, std::size_t nb,
    std::vector<double>& out,
    bool allow_wide_direct = false
) {
    if (na == 0 || nb == 0) {
        out.clear();
        return;
    }
    const std::size_t n_full = na + nb - 1;
    if (na * nb <= 8192 || (allow_wide_direct && std::min(na, nb) <= 256 && na * nb <= 524288)) {
        out.assign(n_full, 0.0);
        double* __restrict__ op = out.data();
        const double* __restrict__ ap = a;
        const double* __restrict__ bp = b;
        std::size_t i = 0;
        if (nb >= 4) {
            for (; i + 3 < na; i += 4) {
                const double a0 = ap[i], a1 = ap[i + 1], a2 = ap[i + 2], a3 = ap[i + 3];
                if (a0 == 0.0 && a1 == 0.0 && a2 == 0.0 && a3 == 0.0) continue;
                double* __restrict__ dst = op + i;
                dst[0] += a0 * bp[0];
                dst[1] += a0 * bp[1] + a1 * bp[0];
                dst[2] += a0 * bp[2] + a1 * bp[1] + a2 * bp[0];
                for (std::size_t j = 3; j < nb; ++j) {
                    dst[j] += a0 * bp[j] + a1 * bp[j - 1] + a2 * bp[j - 2] + a3 * bp[j - 3];
                }
                dst[nb] += a1 * bp[nb - 1] + a2 * bp[nb - 2] + a3 * bp[nb - 3];
                dst[nb + 1] += a2 * bp[nb - 1] + a3 * bp[nb - 2];
                dst[nb + 2] += a3 * bp[nb - 1];
            }
        }
        for (; i < na; ++i) {
            const double ai = ap[i];
            if (ai == 0.0) continue;
            double* __restrict__ dst = op + i;
            for (std::size_t j = 0; j < nb; ++j) {
                dst[j] += ai * bp[j];
            }
        }
        return;
    }
    const std::size_t n_fft = next_fast_even_235(n_full);
    const std::size_t n_half = n_fft / 2 + 1;
    thread_local std::vector<std::complex<double>> tls_fa, tls_fb;
    if (tls_fa.size() < n_half) tls_fa.resize(n_half);
    if (tls_fb.size() < n_half) tls_fb.resize(n_half);
    pocketfft::rfft_1d(a, na, n_fft, tls_fa.data());
    pocketfft::rfft_1d(b, nb, n_fft, tls_fb.data());
    for (std::size_t k = 0; k < n_half; ++k) {
        tls_fa[k] *= tls_fb[k];
    }
    out.resize(n_fft);
    pocketfft::irfft_1d(tls_fa.data(), n_fft, out.data());
    out.resize(n_full);
}

inline void convolve_with_kernel_raw(
    const std::vector<double>& y,
    const double* w_ptr,
    std::size_t nw,
    std::int64_t origin_idx,
    double area,
    bool apply_area,
    std::vector<double>& out,
    std::uint64_t pre_uid = 0,
    std::uint32_t pre_pk_id = 0,
    std::size_t* cached_fft_n_ptr = nullptr,
    std::vector<std::complex<double>>* cached_fft_w_ptr = nullptr
) {
    const std::size_t ny = y.size();
    if (ny == 0) {
        out.clear();
        return;
    }
    if (nw == 0) {
        out.assign(ny, 0.0);
        return;
    }
    const double area_inv = (!apply_area && std::abs(area) > 0.0) ? (1.0 / area) : 1.0;

    if (nw == 1 && origin_idx == 0) {
        const double w0 = w_ptr[0] * area_inv;
        out.resize(ny);
        for (std::size_t i = 0; i < ny; ++i) out[i] = y[i] * w0;
        return;
    }

    const std::int64_t ny_i = static_cast<std::int64_t>(ny);
    const std::int64_t nw_i = static_cast<std::int64_t>(nw);
    const double* y_ptr = y.data();
    std::int64_t y_nz_lo = 0;
    while (y_nz_lo < ny_i && y_ptr[y_nz_lo] == 0.0) ++y_nz_lo;
    if (y_nz_lo >= ny_i) {
        out.assign(ny, 0.0);
        return;
    }
    std::int64_t y_nz_hi = ny_i;
    while (y_nz_hi > y_nz_lo && y_ptr[y_nz_hi - 1] == 0.0) --y_nz_hi;
    const std::size_t y_nz_len = static_cast<std::size_t>(y_nz_hi - y_nz_lo);

    if (nw <= 96 || (nw <= 160 && y_nz_len * nw <= 262144)) {
        const std::int64_t orig = origin_idx;

        out.resize(ny);
        double* out_ptr = out.data();
        const std::int64_t out_lo = std::clamp<std::int64_t>(y_nz_lo - orig, 0, ny_i);
        const std::int64_t out_hi = std::clamp<std::int64_t>(y_nz_hi + nw_i - 1 - orig, out_lo, ny_i);
        if (out_lo > 0) std::fill(out_ptr, out_ptr + out_lo, 0.0);
        if (out_hi < ny_i) std::fill(out_ptr + out_hi, out_ptr + ny_i, 0.0);

        thread_local std::vector<double> w_rev;
        w_rev.resize(nw);
        for (std::int64_t q = 0; q < nw_i; ++q) {
            w_rev[static_cast<std::size_t>(q)] = w_ptr[nw_i - 1 - q] * area_inv;
        }
        const double* wr = w_rev.data();

        const std::int64_t int_lo = std::clamp<std::int64_t>(nw_i - 1 - orig, out_lo, out_hi);
        const std::int64_t int_hi = std::clamp<std::int64_t>(ny_i - orig, int_lo, out_hi);
        for (std::int64_t i = out_lo; i < int_lo; ++i) {
            const std::int64_t base_j = i + orig;
            const std::int64_t k_lo = std::max<std::int64_t>(0, base_j - ny_i + 1);
            const std::int64_t k_hi = std::min<std::int64_t>(nw_i, base_j + 1);
            double acc = 0.0;
            for (std::int64_t k = k_lo; k < k_hi; ++k) {
                acc += y_ptr[base_j - k] * w_ptr[k];
            }
            out_ptr[i] = acc * area_inv;
        }
        const std::int64_t shift = orig - (nw_i - 1);
        for (std::int64_t i = int_lo; i < int_hi; ++i) {
            const double* yp = y_ptr + i + shift;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            std::int64_t q = 0;
            for (; q + 3 < nw_i; q += 4) {
                a0 += yp[q] * wr[q];
                a1 += yp[q + 1] * wr[q + 1];
                a2 += yp[q + 2] * wr[q + 2];
                a3 += yp[q + 3] * wr[q + 3];
            }
            double acc = (a0 + a1) + (a2 + a3);
            for (; q < nw_i; ++q) {
                acc += yp[q] * wr[q];
            }
            out_ptr[i] = acc;
        }
        for (std::int64_t i = int_hi; i < out_hi; ++i) {
            const std::int64_t base_j = i + orig;
            const std::int64_t k_lo = std::max<std::int64_t>(0, base_j - ny_i + 1);
            const std::int64_t k_hi = std::min<std::int64_t>(nw_i, base_j + 1);
            double acc = 0.0;
            for (std::int64_t k = k_lo; k < k_hi; ++k) {
                acc += y_ptr[base_j - k] * w_ptr[k];
            }
            out_ptr[i] = acc * area_inv;
        }
        return;
    }

    if (y_nz_len * nw <= 524288) {
        const std::int64_t orig = origin_idx;
        out.assign(ny, 0.0);
        double* __restrict__ out_ptr = out.data();
        std::int64_t j = y_nz_lo;
        const std::int64_t j_int_lo = std::max<std::int64_t>(y_nz_lo, orig);
        const std::int64_t j_int_hi = std::min<std::int64_t>(y_nz_hi, ny_i + orig - nw_i);
        for (; j < std::min(y_nz_hi, j_int_lo); ++j) {
            const double yv = y_ptr[j] * area_inv;
            if (yv == 0.0) continue;
            const std::int64_t k_lo = std::max<std::int64_t>(0, orig - j);
            const std::int64_t k_hi = std::min<std::int64_t>(nw_i, ny_i + orig - j);
            if (k_hi <= k_lo) continue;
            double* __restrict__ dst = out_ptr + (j - orig);
            for (std::int64_t k = k_lo; k < k_hi; ++k) {
                dst[k] += yv * w_ptr[k];
            }
        }
        if (nw_i >= 4 && j < j_int_hi) {
            for (; j + 3 < j_int_hi; j += 4) {
                const double y0 = y_ptr[j] * area_inv;
                const double y1 = y_ptr[j + 1] * area_inv;
                const double y2 = y_ptr[j + 2] * area_inv;
                const double y3 = y_ptr[j + 3] * area_inv;
                if (y0 == 0.0 && y1 == 0.0 && y2 == 0.0 && y3 == 0.0) continue;
                double* __restrict__ dst = out_ptr + (j - orig);
                dst[0] += y0 * w_ptr[0];
                dst[1] += y0 * w_ptr[1] + y1 * w_ptr[0];
                dst[2] += y0 * w_ptr[2] + y1 * w_ptr[1] + y2 * w_ptr[0];
                for (std::int64_t k = 3; k < nw_i; ++k) {
                    dst[k] += y0 * w_ptr[k] + y1 * w_ptr[k - 1] + y2 * w_ptr[k - 2] + y3 * w_ptr[k - 3];
                }
                dst[nw_i] += y1 * w_ptr[nw_i - 1] + y2 * w_ptr[nw_i - 2] + y3 * w_ptr[nw_i - 3];
                dst[nw_i + 1] += y2 * w_ptr[nw_i - 1] + y3 * w_ptr[nw_i - 2];
                dst[nw_i + 2] += y3 * w_ptr[nw_i - 1];
            }
            for (; j < j_int_hi; ++j) {
                const double yv = y_ptr[j] * area_inv;
                if (yv == 0.0) continue;
                double* __restrict__ dst = out_ptr + (j - orig);
                for (std::int64_t k = 0; k < nw_i; ++k) {
                    dst[k] += yv * w_ptr[k];
                }
            }
        }
        for (; j < y_nz_hi; ++j) {
            const double yv = y_ptr[j] * area_inv;
            if (yv == 0.0) continue;
            const std::int64_t k_lo = std::max<std::int64_t>(0, orig - j);
            const std::int64_t k_hi = std::min<std::int64_t>(nw_i, ny_i + orig - j);
            if (k_hi <= k_lo) continue;
            double* __restrict__ dst = out_ptr + (j - orig);
            for (std::int64_t k = k_lo; k < k_hi; ++k) {
                dst[k] += yv * w_ptr[k];
            }
        }
        return;
    }

    const std::size_t n_full = y_nz_len + nw - 1;
    thread_local std::vector<double> tls_full;
    thread_local std::vector<std::complex<double>> tls_fy;
    if (n_full <= 1) {
        tls_full.resize(1);
        tls_full[0] = y_ptr[y_nz_lo] * w_ptr[0];
    } else {
        const std::size_t n_fft = next_fast_even_235(n_full);
        const std::size_t n_half = n_fft / 2 + 1;
        if (tls_fy.size() < n_half) tls_fy.resize(n_half);
        pocketfft::rfft_1d(y_ptr + y_nz_lo, y_nz_len, n_fft, tls_fy.data());

        const std::complex<double>* fw_ptr = nullptr;
        if (pre_uid != 0) {
            struct PreKernFftSlot {
                std::uint64_t uid = 0;
                std::uint32_t pk_id = 0;
                std::size_t n_fft = 0;
                std::vector<std::complex<double>> fft_w;
            };
            thread_local PreKernFftSlot pre_fft_mru[16];
            thread_local std::size_t pre_fft_next = 0;
            PreKernFftSlot* hit_slot = nullptr;
            for (std::size_t si = 0; si < 16; ++si) {
                if (pre_fft_mru[si].uid == pre_uid && pre_fft_mru[si].pk_id == pre_pk_id && pre_fft_mru[si].n_fft == n_fft && pre_fft_mru[si].fft_w.size() >= n_half) {
                    hit_slot = &pre_fft_mru[si];
                    break;
                }
            }
            if (hit_slot == nullptr) {
                hit_slot = &pre_fft_mru[pre_fft_next & 15U];
                pre_fft_next = (pre_fft_next + 1) & 15U;
                hit_slot->fft_w.resize(n_half);
                pocketfft::rfft_1d(w_ptr, nw, n_fft, hit_slot->fft_w.data());
                hit_slot->uid = pre_uid;
                hit_slot->pk_id = pre_pk_id;
                hit_slot->n_fft = n_fft;
            }
            fw_ptr = hit_slot->fft_w.data();
        } else if (cached_fft_n_ptr != nullptr && cached_fft_w_ptr != nullptr) {
            if (*cached_fft_n_ptr != n_fft || cached_fft_w_ptr->size() < n_half) {
                cached_fft_w_ptr->resize(n_half);
                pocketfft::rfft_1d(w_ptr, nw, n_fft, cached_fft_w_ptr->data());
                *cached_fft_n_ptr = n_fft;
            }
            fw_ptr = cached_fft_w_ptr->data();
        } else {
            thread_local std::vector<std::complex<double>> tls_fw;
            if (tls_fw.size() < n_half) tls_fw.resize(n_half);
            pocketfft::rfft_1d(w_ptr, nw, n_fft, tls_fw.data());
            fw_ptr = tls_fw.data();
        }
        for (std::size_t k = 0; k < n_half; ++k) tls_fy[k] *= fw_ptr[k];
        if (tls_full.size() < n_fft) tls_full.resize(n_fft);
        pocketfft::irfft_1d(tls_fy.data(), n_fft, tls_full.data());
    }

    const std::int64_t start = origin_idx;
    out.assign(ny, 0.0);
    const std::int64_t q_lo = std::max<std::int64_t>(0, start - y_nz_lo);
    const std::int64_t q_hi = std::min<std::int64_t>(static_cast<std::int64_t>(n_full), ny_i - y_nz_lo + start);
    if (q_hi > q_lo) {
        const std::int64_t dst_lo = q_lo - start + y_nz_lo;
        const std::int64_t cnt = q_hi - q_lo;
        for (std::int64_t q = 0; q < cnt; ++q) {
            out[static_cast<std::size_t>(dst_lo + q)] = tls_full[static_cast<std::size_t>(q_lo + q)] * area_inv;
        }
    }
}

inline void convolve_with_kernel_vec(
    const std::vector<double>& y,
    const ConvKernel& kern,
    bool apply_area,
    std::vector<double>& out
) {
    convolve_with_kernel_raw(
        y, kern.weights.data(), kern.weights.size(), kern.origin_idx, kern.area,
        apply_area, out, 0, 0, &kern.cached_fft_n, &kern.cached_fft_w);
}

inline ConvKernel hat_kernel_impl(double width, double dx, int num_hats) {
    if (width < 0.0) throw std::invalid_argument("hat width must be >= 0");
    if (num_hats < 1) throw std::invalid_argument("num_hats must be >= 1");
    if (width == 0.0) return make_delta_kernel(dx);

    if (width < 2.0 * dx) {
        const double a = (width * width) / (24.0 * dx * dx);
        std::vector<double> base_w = {a, 1.0 - 2.0 * a, a};
        std::vector<double> cur_w = base_w;
        std::int64_t cur_origin = 1;
        std::vector<double> tmp;
        for (int h = 1; h < num_hats; ++h) {
            linear_convolve_full(cur_w.data(), cur_w.size(), base_w.data(), base_w.size(), tmp);
            cur_w = std::move(tmp);
            cur_origin += 1;
        }
        const double raw_sum = std::pow(width / dx, num_hats);
        return kernel_from_binned_weights(cur_w, dx, cur_origin, 1.0, 1.0, raw_sum);
    }

    const double half_w = 0.5 * width;
    const std::int64_t half_idx = static_cast<std::int64_t>(std::ceil((half_w + 0.5 * dx) / dx));
    const std::size_t nb = static_cast<std::size_t>(2 * half_idx + 1);
    std::vector<double> base_w(nb);
    double s0 = 0.0;
    for (std::int64_t k = -half_idx; k <= half_idx; ++k) {
        const double u = static_cast<double>(k) * dx;
        const double ov = std::max(0.0, std::min(u + 0.5 * dx, half_w) - std::max(u - 0.5 * dx, -half_w));
        const double val = ov / width;
        base_w[static_cast<std::size_t>(k + half_idx)] = val;
        s0 += val;
    }
    if (s0 <= 0.0) return make_delta_kernel(dx);
    for (double& v : base_w) v /= s0;

    std::vector<double> cur_w = base_w;
    std::int64_t cur_origin = half_idx;
    std::vector<double> tmp;
    for (int h = 1; h < num_hats; ++h) {
        linear_convolve_full(cur_w.data(), cur_w.size(), base_w.data(), base_w.size(), tmp);
        cur_w = std::move(tmp);
        cur_origin += half_idx;
    }
    const double raw_sum = std::pow(width / dx, num_hats);
    return kernel_from_binned_weights(cur_w, dx, cur_origin, 1.0, 1.0, raw_sum);
}

inline ConvKernel stacked_hats_kernel_impl(
    const double* shat_data,
    std::int32_t offset,
    std::int32_t count,
    double dx
) {
    if (count <= 0) return make_delta_kernel(dx);
    double u_min = std::numeric_limits<double>::infinity();
    double u_max = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (std::int32_t j = 0; j < count; ++j) {
        const double a = shat_data[(offset + j) * 3 + 0];
        const double b = shat_data[(offset + j) * 3 + 1];
        const double h = shat_data[(offset + j) * 3 + 2];
        if (b > a && h > 0.0) {
            u_min = std::min(u_min, a);
            u_max = std::max(u_max, b);
            any = true;
        }
    }
    if (!any) return make_delta_kernel(dx);

    const std::int64_t i_min = std::min<std::int64_t>(0, static_cast<std::int64_t>(std::floor((u_min - 0.5 * dx) / dx)));
    const std::int64_t i_max = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::ceil((u_max + 0.5 * dx) / dx)));
    const std::size_t n = static_cast<std::size_t>(i_max - i_min + 1);
    std::vector<double> weights(n, 0.0);
    double raw_area_deg = 0.0;
    for (std::int32_t j = 0; j < count; ++j) {
        const double a = shat_data[(offset + j) * 3 + 0];
        const double b = shat_data[(offset + j) * 3 + 1];
        const double h = shat_data[(offset + j) * 3 + 2];
        if (b <= a || h <= 0.0) continue;
        raw_area_deg += (b - a) * h;
        for (std::int64_t i = i_min; i <= i_max; ++i) {
            const double u = static_cast<double>(i) * dx;
            const double ov = std::max(0.0, std::min(u + 0.5 * dx, b) - std::max(u - 0.5 * dx, a));
            weights[static_cast<std::size_t>(i - i_min)] += h * ov;
        }
    }
    const double rsum = raw_area_deg > 0.0 ? (raw_area_deg / dx) : 1.0;
    return kernel_from_binned_weights(weights, dx, -i_min, 1.0, 1.0, rsum);
}

inline void exp_conv_const_kernel_into(double val, bool has_lim, double exp_lim, double dx, ConvKernel& out) {
    if (val == 0.0) {
        out.weights.assign(1, 1.0);
        out.origin_idx = 0;
        out.area = 1.0;
        out.attenuation = 1.0;
        out.raw_weight_sum = 1.0;
        out.cached_fft_n = 0;
        return;
    }
    const double lim = has_lim ? std::abs(exp_lim) : std::abs(val);
    if (lim <= 0.0) {
        out.weights.assign(1, 1.0);
        out.origin_idx = 0;
        out.area = 1.0;
        out.attenuation = 1.0;
        out.raw_weight_sum = 1.0;
        out.cached_fft_n = 0;
        return;
    }

    const double lam_rate = std::abs(kLn0001) / std::abs(val);
    const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((lim + 0.5 * dx) / dx)));
    const std::size_t n = static_cast<std::size_t>(n_side + 1);
    const bool is_neg = (val < 0.0);
    const std::int64_t orig_idx = is_neg ? n_side : 0;
    thread_local std::vector<double> tls_bin_int;
    tls_bin_int.assign(n, 0.0);
    double raw_sum = 0.0;

    {
        const double t1 = std::min(lim, 0.5 * dx);
        if (t1 > 0.0) {
            const double bi = (-std::expm1(-lam_rate * t1)) / lam_rate;
            tls_bin_int[is_neg ? static_cast<std::size_t>(n_side) : 0] = bi;
            raw_sum += bi;
        }
    }
    const std::int64_t i_full_hi = std::min<std::int64_t>(
        n_side, static_cast<std::int64_t>(std::floor(lim / dx - 0.5))
    );
    if (i_full_hi >= 1) {
        const double inv_lam = 1.0 / lam_rate;
        const double c_dx = (-std::expm1(-lam_rate * dx)) * inv_lam;
        const double decay = std::exp(-lam_rate * dx);
        double cur = std::exp(-lam_rate * (0.5 * dx)) * c_dx;
        if (is_neg) {
            for (std::int64_t ia = 1; ia <= i_full_hi; ++ia) {
                tls_bin_int[static_cast<std::size_t>(n_side - ia)] = cur;
                raw_sum += cur;
                cur *= decay;
            }
        } else {
            for (std::int64_t ia = 1; ia <= i_full_hi; ++ia) {
                tls_bin_int[static_cast<std::size_t>(ia)] = cur;
                raw_sum += cur;
                cur *= decay;
            }
        }
    }
    for (std::int64_t ia = std::max<std::int64_t>(1, i_full_hi + 1); ia <= n_side; ++ia) {
        const double t0 = (static_cast<double>(ia) - 0.5) * dx;
        const double t1 = std::min(lim, (static_cast<double>(ia) + 0.5) * dx);
        const double dt = t1 - t0;
        if (dt > 0.0) {
            const double bi = std::exp(-lam_rate * t0) * (-std::expm1(-lam_rate * dt)) / lam_rate;
            tls_bin_int[static_cast<std::size_t>(is_neg ? (n_side - ia) : ia)] = bi;
            raw_sum += bi;
        }
    }
    raw_sum /= dx;
    kernel_from_binned_weights_into(out, tls_bin_int, dx, orig_idx, 1.0, 1.0, raw_sum > 0.0 ? raw_sum : 1.0);
}

inline ConvKernel exp_conv_const_kernel_impl(double val, bool has_lim, double exp_lim, double dx) {
    ConvKernel out;
    exp_conv_const_kernel_into(val, has_lim, exp_lim, dx, out);
    return out;
}

inline ConvKernel one_on_x_kernel_impl(double val, double dx) {
    if (val == 0.0) return make_delta_kernel(dx);
    const double span = std::abs(val);
    const std::int64_t n_max = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(span / dx)));
    std::vector<double> wts(static_cast<std::size_t>(n_max + 1), 0.0);
    const double inv_sqrt_l = 1.0 / std::sqrt(span);
    for (std::int64_t k = 0; k < n_max; ++k) {
        const double a = static_cast<double>(k) * dx;
        const double b = std::min(static_cast<double>(k + 1) * dx, span);
        if (b <= a) break;
        const double i0 = (std::sqrt(b) - std::sqrt(a)) * inv_sqrt_l;
        const double i1 = ((std::pow(b, 1.5) - std::pow(a, 1.5)) / (3.0 * dx)) * inv_sqrt_l;
        wts[static_cast<std::size_t>(k)] += static_cast<double>(k + 1) * i0 - i1;
        wts[static_cast<std::size_t>(k + 1)] += i1 - static_cast<double>(k) * i0;
    }
    std::int64_t origin_idx = 0;
    if (val < 0.0) {
        std::reverse(wts.begin(), wts.end());
        origin_idx = n_max;
    }
    const double raw_sum = 2.0 * std::sqrt(span / dx);
    return kernel_from_binned_weights(wts, dx, origin_idx, 1.0, 1.0, raw_sum > 0.0 ? raw_sum : 1.0);
}

inline ConvKernel circles_conv_kernel_impl(double val, double dx) {
    if (val == 0.0) return make_delta_kernel(dx);
    const double span = std::abs(val);
    const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((span + 0.5 * dx) / dx)));
    const std::int64_t i_min = val < 0.0 ? -n_side : 0;
    const std::int64_t i_max = val < 0.0 ? 0 : n_side;
    const std::size_t n = static_cast<std::size_t>(i_max - i_min + 1);
    std::vector<double> weights(n, 0.0);
    const double inv_sqrt_l = 1.0 / std::sqrt(span);
    const double inv_l = 1.0 / span;
    for (std::int64_t i = i_min; i <= i_max; ++i) {
        const double u = static_cast<double>(i) * dx;
        const double b_lo = u - 0.5 * dx;
        const double b_hi = u + 0.5 * dx;
        const double t0 = val < 0.0 ? std::max(0.0, -b_hi) : std::max(0.0, b_lo);
        const double t1 = val < 0.0 ? std::min(span, -b_lo) : std::min(span, b_hi);
        if (t1 > t0) {
            weights[static_cast<std::size_t>(i - i_min)] =
                2.0 * (std::sqrt(t1) - std::sqrt(t0)) * inv_sqrt_l - (t1 - t0) * inv_l;
        }
    }
    return kernel_from_binned_weights(weights, dx, -i_min, 1.0, 1.0, span > 0.0 ? (span / dx) : 1.0);
}

inline void axial_slice_accumulate(
    const double* betas, std::size_t n_betas, double db,
    double lf, double ls, double lr, double rp, double rs,
    double a1_half, double a2_half, bool has_a1, bool has_a2, bool zero_psol,
    double cot_2th, double inv_sin_2th, int n_u, double eps_min, double dx,
    double* out, std::size_t n_out
) {
    const double inv_dx = 1.0 / dx;
    const double half_lf = 0.5 * lf;
    const double half_ls = 0.5 * ls;
    const double half_lr = 0.5 * lr;
    const std::int64_t n_out_i = static_cast<std::int64_t>(n_out);

    for (std::size_t ib = 0; ib < n_betas; ++ib) {
        const double beta = betas[ib];
        double t2 = 1.0;
        if (has_a2) {
            t2 = 1.0 - std::abs(beta) / a2_half;
            if (t2 <= 0.0) continue;
        }
        double z0_min = -half_ls;
        const double cand_min = -half_lr - rs * beta;
        if (cand_min > z0_min) z0_min = cand_min;
        double z0_max = half_ls;
        const double cand_max = half_lr - rs * beta;
        if (cand_max < z0_max) z0_max = cand_max;
        if (z0_max < z0_min - 1e-14) continue;
        double w0 = z0_max - z0_min;
        if (w0 < 0.0) w0 = 0.0;

        if (zero_psol) {
            double ov = 0.0;
            if (lf == 0.0) {
                ov = (z0_min <= 0.0 && 0.0 <= z0_max) ? 1.0 : 0.0;
            } else if (w0 == 0.0) {
                ov = (-half_lf <= z0_min && z0_min <= half_lf) ? 1.0 : 0.0;
            } else {
                const double ov_lo = (-half_lf > z0_min) ? -half_lf : z0_min;
                const double ov_hi = (half_lf < z0_max) ? half_lf : z0_max;
                ov = ov_hi - ov_lo;
            }
            if (ov <= 0.0) continue;
            const double wt = t2 * ov * db;
            const double eps_deg = kRadToDeg * (-0.5 * beta * beta * cot_2th);
            const double pos = (eps_deg - eps_min) * inv_dx;
            const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
            const double frac = pos - static_cast<double>(i0);
            if (i0 >= 0 && i0 < n_out_i) out[i0] += wt * (1.0 - frac);
            if (i0 + 1 >= 0 && i0 + 1 < n_out_i) out[i0 + 1] += wt * frac;
            continue;
        }

        double u_lo = z0_min - half_lf;
        double u_hi = z0_max + half_lf;
        if (has_a1) {
            const double lim = rp * a1_half;
            if (-lim > u_lo) u_lo = -lim;
            if (lim < u_hi) u_hi = lim;
        }
        if (u_hi <= u_lo + 1e-15) {
            const double u_pt = 0.5 * (u_lo + u_hi);
            const double g1 = u_pt / rp;
            double t1 = 1.0;
            if (has_a1) t1 = 1.0 - std::abs(g1) / a1_half;
            if (t1 > 0.0) {
                const double wt = t2 * t1 * db;
                const double eps_deg = kRadToDeg * (-0.5 * (g1 * g1 + beta * beta) * cot_2th + (g1 * beta) * inv_sin_2th);
                const double pos = (eps_deg - eps_min) * inv_dx;
                const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
                const double frac = pos - static_cast<double>(i0);
                if (i0 >= 0 && i0 < n_out_i) out[i0] += wt * (1.0 - frac);
                if (i0 + 1 >= 0 && i0 + 1 < n_out_i) out[i0 + 1] += wt * frac;
            }
            continue;
        }

        const double du = (u_hi - u_lo) / static_cast<double>(n_u);
        for (int iu = 0; iu < n_u; ++iu) {
            const double u_pt = u_lo + (static_cast<double>(iu) + 0.5) * du;
            double pu = 1.0;
            if (lf != 0.0 && w0 != 0.0) {
                const double ov_lo = std::max(z0_min, u_pt - half_lf);
                const double ov_hi = std::min(z0_max, u_pt + half_lf);
                pu = ov_hi - ov_lo;
                if (pu <= 0.0) continue;
            }
            const double g1 = u_pt / rp;
            double t1 = 1.0;
            if (has_a1) {
                t1 = 1.0 - std::abs(g1) / a1_half;
                if (t1 <= 0.0) continue;
            }
            const double wt = t2 * pu * t1 * du * db;
            const double eps_deg = kRadToDeg * (-0.5 * (g1 * g1 + beta * beta) * cot_2th + (g1 * beta) * inv_sin_2th);
            const double pos = (eps_deg - eps_min) * inv_dx;
            const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
            const double frac = pos - static_cast<double>(i0);
            if (i0 >= 0 && i0 < n_out_i) out[i0] += wt * (1.0 - frac);
            if (i0 + 1 >= 0 && i0 + 1 < n_out_i) out[i0 + 1] += wt * frac;
        }
    }
}

inline ConvKernel axial_conv_kernel_uncached(
    double two_theta_deg, double lf, double ls, double lr, double dx,
    bool has_psol, double psol, bool has_ssol, double ssol,
    double rs, double rp, int n_beta, bool need_raw_weight_sum
) {
    if (rs <= 0.0 || rp <= 0.0) throw std::invalid_argument("Goniometer radii must be > 0");
    if (lf < 0.0 || ls < 0.0 || lr < 0.0) throw std::invalid_argument("Axial lengths must be >= 0");
    if (has_psol && psol < 0.0) throw std::invalid_argument("primary_soller_angle must be >= 0");
    if (has_ssol && ssol < 0.0) throw std::invalid_argument("secondary_soller_angle must be >= 0");
    if (n_beta < 1) throw std::invalid_argument("axial_n_beta must be >= 1");

    const bool zero_psol = has_psol && psol == 0.0;
    const bool zero_ssol = has_ssol && ssol == 0.0;
    if ((lf == 0.0 && ls == 0.0 && lr == 0.0) || (zero_psol && zero_ssol)) {
        return make_delta_kernel(dx, 1.0, 1.0, 0.0);
    }

    const double th2_rad = two_theta_deg * kDegToRad;
    const double sin_2th = std::sin(th2_rad);
    if (std::abs(sin_2th) <= 1e-6) return make_delta_kernel(dx);
    double cos_2th = std::cos(th2_rad);
    if (std::abs(cos_2th) <= 1e-14) cos_2th = 0.0;
    const double cot_2th = cos_2th / sin_2th;
    const double inv_sin_2th = 1.0 / sin_2th;

    const bool has_a1 = has_psol && psol > 0.0;
    const bool has_a2 = has_ssol && ssol > 0.0;
    const double a1_half = has_a1 ? (0.5 * psol * kDegToRad) : std::numeric_limits<double>::infinity();
    const double a2_half = has_a2 ? (0.5 * ssol * kDegToRad) : std::numeric_limits<double>::infinity();

    double b_max = 0.5 * (ls + lr) / rs;
    if (has_a2) b_max = std::min(b_max, a2_half);
    double g1_max = zero_psol ? 0.0 : (0.5 * (lf + ls) / rp);
    if (!zero_psol && has_a1) g1_max = std::min(g1_max, a1_half);
    const double g2_max = zero_ssol ? 0.0 : b_max;
    if (g1_max == 0.0 && g2_max == 0.0) return make_delta_kernel(dx, 1.0, 1.0, 0.0);

    auto compute_bounds = [&](double g1m, double g2m, std::int64_t& i_min_out, std::int64_t& i_max_out) {
        const double corners[5][2] = {{-g1m, -g2m}, {-g1m, g2m}, {g1m, -g2m}, {g1m, g2m}, {0.0, 0.0}};
        double lo_e = std::numeric_limits<double>::infinity();
        double hi_e = -std::numeric_limits<double>::infinity();
        for (const auto& c : corners) {
            const double ev = kRadToDeg * (-0.5 * (c[0] * c[0] + c[1] * c[1]) * cot_2th + (c[0] * c[1]) * inv_sin_2th);
            lo_e = std::min(lo_e, ev);
            hi_e = std::max(hi_e, ev);
        }
        if (std::abs(cos_2th) > 1e-9) {
            const double tan_2th = sin_2th / cos_2th;
            if (g1m > 0.0 && std::abs(g2m / cos_2th) <= g1m) {
                const double ev = kRadToDeg * (0.5 * g2m * g2m * tan_2th);
                lo_e = std::min(lo_e, ev);
                hi_e = std::max(hi_e, ev);
            }
            if (g2m > 0.0 && std::abs(g1m / cos_2th) <= g2m) {
                const double ev = kRadToDeg * (0.5 * g1m * g1m * tan_2th);
                lo_e = std::min(lo_e, ev);
                hi_e = std::max(hi_e, ev);
            }
        }
        const double eps_lo = std::max(-180.0, lo_e - 2.0 * dx);
        const double eps_hi = std::min(180.0, hi_e + 2.0 * dx);
        i_min_out = std::min<std::int64_t>(0, static_cast<std::int64_t>(std::floor(eps_lo / dx)));
        i_max_out = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::ceil(eps_hi / dx)));
    };

    std::int64_t i_min = 0, i_max = 0;
    compute_bounds(g1_max, g2_max, i_min, i_max);
    const std::int64_t n_out_i = i_max - i_min + 1;
    if (n_out_i > 2000000) throw std::invalid_argument("axial_conv_kernel grid size exceeds cap");
    const std::size_t n_out = static_cast<std::size_t>(n_out_i);
    std::vector<double> out(n_out, 0.0);

    std::vector<double> betas;
    double db = 1.0;
    int eff_nb = 1;
    if (zero_ssol || b_max <= 0.0) {
        betas = {0.0};
        db = 1.0;
        eff_nb = 1;
    } else if (zero_psol) {
        eff_nb = std::max(n_beta * 32, 1024);
        db = 2.0 * b_max / static_cast<double>(eff_nb);
        betas.resize(static_cast<std::size_t>(eff_nb));
        for (int ib = 0; ib < eff_nb; ++ib) {
            betas[static_cast<std::size_t>(ib)] = -b_max + (static_cast<double>(ib) + 0.5) * db;
        }
    } else if (n_beta >= 2) {
        db = b_max / static_cast<double>(n_beta - 1);
        betas.resize(static_cast<std::size_t>(2 * n_beta));
        for (int ib = 0; ib < n_beta; ++ib) {
            const double val = (ib == n_beta - 1) ? b_max : (b_max * static_cast<double>(ib) / static_cast<double>(n_beta - 1));
            betas[static_cast<std::size_t>(n_beta - 1 - ib)] = -val;
            betas[static_cast<std::size_t>(n_beta + ib)] = val;
        }
    } else {
        db = 2.0 * b_max;
        betas = {0.0};
    }

    constexpr int n_u = 160;
    axial_slice_accumulate(
        betas.data(), betas.size(), db, lf, ls, lr, rp, rs,
        std::isfinite(a1_half) ? a1_half : 1.0,
        std::isfinite(a2_half) ? a2_half : 1.0,
        has_a1, has_a2, zero_psol, cot_2th, inv_sin_2th, n_u,
        static_cast<double>(i_min) * dx, dx, out.data(), n_out);

    double raw_sum = 1.0;
    if (zero_ssol || b_max <= 0.0) {
        raw_sum = 0.0;
    } else if (need_raw_weight_sum) {
        if (zero_psol) {
            double s_out = 0.0;
            for (double v : out) s_out += v;
            if (s_out > 0.0) raw_sum = s_out / static_cast<double>(eff_nb);
        } else {
            const bool is_sym = (lf == lr) && (has_psol == has_ssol) && (!has_psol || psol == ssol) && (rp == rs);
            double sw_db_raw = 1.0;
            double s_sw = 0.0;
            if (is_sym) {
                sw_db_raw = (n_beta >= 2) ? (2.0 * b_max / static_cast<double>(n_beta - 1)) : (2.0 * b_max);
                for (double v : out) s_sw += v;
            } else {
                const double sw_lf = lr, sw_lr = lf;
                const double sw_rp = rs, sw_rs = rp;
                const bool sw_has_a1 = has_a2, sw_has_a2 = has_a1;
                const double sw_a1_half = a2_half, sw_a2_half = a1_half;
                const bool sw_zero_psol = zero_psol, sw_zero_ssol = zero_ssol;
                double sw_b_max = 0.5 * (ls + sw_lr) / sw_rs;
                if (sw_has_a2) sw_b_max = std::min(sw_b_max, sw_a2_half);
                double sw_g1_max = sw_zero_psol ? 0.0 : (0.5 * (sw_lf + ls) / sw_rp);
                if (!sw_zero_psol && sw_has_a1) sw_g1_max = std::min(sw_g1_max, sw_a1_half);
                const double sw_g2_max = sw_zero_ssol ? 0.0 : sw_b_max;

                std::vector<double> sw_betas;
                double sw_db = 1.0;
                if (sw_zero_ssol || sw_b_max <= 0.0) {
                    sw_betas = {0.0};
                    sw_db = 1.0;
                    sw_db_raw = 1.0;
                } else if (n_beta >= 2) {
                    sw_db = sw_b_max / static_cast<double>(n_beta - 1);
                    sw_db_raw = 2.0 * sw_b_max / static_cast<double>(n_beta - 1);
                    sw_betas.resize(static_cast<std::size_t>(2 * n_beta));
                    for (int ib = 0; ib < n_beta; ++ib) {
                        const double val = (ib == n_beta - 1) ? sw_b_max : (sw_b_max * static_cast<double>(ib) / static_cast<double>(n_beta - 1));
                        sw_betas[static_cast<std::size_t>(n_beta - 1 - ib)] = -val;
                        sw_betas[static_cast<std::size_t>(n_beta + ib)] = val;
                    }
                } else {
                    sw_db = 2.0 * sw_b_max;
                    sw_db_raw = 2.0 * sw_b_max;
                    sw_betas = {0.0};
                }

                std::int64_t sw_i_min = 0, sw_i_max = 0;
                compute_bounds(sw_g1_max, sw_g2_max, sw_i_min, sw_i_max);
                const std::int64_t sw_n_out_i = sw_i_max - sw_i_min + 1;
                if (sw_n_out_i > 2000000) throw std::invalid_argument("axial_conv_kernel swapped grid size exceeds cap");
                std::vector<double> out_sw(static_cast<std::size_t>(sw_n_out_i), 0.0);
                axial_slice_accumulate(
                    sw_betas.data(), sw_betas.size(), sw_db, sw_lf, ls, sw_lr, sw_rp, sw_rs,
                    std::isfinite(sw_a1_half) ? sw_a1_half : 1.0,
                    std::isfinite(sw_a2_half) ? sw_a2_half : 1.0,
                    sw_has_a1, sw_has_a2, sw_zero_psol, cot_2th, inv_sin_2th, n_u,
                    static_cast<double>(sw_i_min) * dx, dx, out_sw.data(), out_sw.size());
                for (double v : out_sw) s_sw += v;
            }
            if (s_sw > 0.0 && sw_db_raw > 0.0) {
                raw_sum = (s_sw / sw_db_raw) * (has_a1 ? a1_half : 1.0) * (has_a2 ? a2_half : 1.0);
            }
        }
    }

    return kernel_from_binned_weights(out, dx, -i_min, 1.0, 1.0, raw_sum);
}

struct AxialKernelCacheKey {
    std::uint64_t two_theta_bits;
    std::uint64_t lf_bits;
    std::uint64_t ls_bits;
    std::uint64_t lr_bits;
    std::uint64_t dx_bits;
    std::uint64_t psol_bits;
    std::uint64_t ssol_bits;
    std::uint64_t rs_bits;
    std::uint64_t rp_bits;
    int n_beta;
    bool has_psol;
    bool has_ssol;
    bool need_raw_weight_sum;

    bool operator==(const AxialKernelCacheKey& o) const noexcept {
        return two_theta_bits == o.two_theta_bits && lf_bits == o.lf_bits && ls_bits == o.ls_bits &&
               lr_bits == o.lr_bits && dx_bits == o.dx_bits && psol_bits == o.psol_bits &&
               ssol_bits == o.ssol_bits && rs_bits == o.rs_bits && rp_bits == o.rp_bits &&
               n_beta == o.n_beta && has_psol == o.has_psol && has_ssol == o.has_ssol &&
               need_raw_weight_sum == o.need_raw_weight_sum;
    }
};

struct AxialKernelCacheHash {
    std::size_t operator()(const AxialKernelCacheKey& k) const noexcept {
        std::size_t h = std::hash<std::uint64_t>{}(k.two_theta_bits);
        auto mix = [&](std::uint64_t v) {
            h ^= std::hash<std::uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.lf_bits);
        mix(k.ls_bits);
        mix(k.lr_bits);
        mix(k.dx_bits);
        mix(k.psol_bits);
        mix(k.ssol_bits);
        mix(k.rs_bits);
        mix(k.rp_bits);
        mix(static_cast<std::uint64_t>(k.n_beta));
        mix(static_cast<std::uint64_t>((k.has_psol ? 1 : 0) | (k.has_ssol ? 2 : 0) | (k.need_raw_weight_sum ? 4 : 0)));
        return h;
    }
};

inline std::uint64_t dbl_to_key_bits(double v) noexcept {
    if (v == 0.0) v = 0.0;
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

struct AxialKernelShard {
    std::mutex mu;
    std::unordered_map<AxialKernelCacheKey, ConvKernel, AxialKernelCacheHash> map;
    std::array<AxialKernelCacheKey, 64> ring{};
    std::size_t count = 0;
    std::size_t pos = 0;
};
struct AxialKernelCacheStore {
    static constexpr std::size_t kNumShards = 64;
    std::array<AxialKernelShard, kNumShards> shards;
    static AxialKernelCacheStore& instance() {
        static AxialKernelCacheStore store;
        return store;
    }
    void clear() {
        for (auto& sh : shards) {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.map.clear();
            sh.count = 0;
            sh.pos = 0;
        }
    }
};

inline std::atomic<std::uint64_t> g_physics_cache_gen{1};

void clear_physics_caches() {
    AxialKernelCacheStore::instance().clear();
    g_physics_cache_gen.fetch_add(1, std::memory_order_relaxed);
}

inline ConvKernel axial_conv_kernel_impl(
    double two_theta_deg, double lf, double ls, double lr, double dx,
    bool has_psol, double psol, bool has_ssol, double ssol,
    double rs, double rp, int n_beta, bool need_raw_weight_sum
) {
    if (!std::isfinite(two_theta_deg) || !std::isfinite(lf) || !std::isfinite(ls) ||
        !std::isfinite(lr) || !std::isfinite(dx) || !std::isfinite(rs) || !std::isfinite(rp) ||
        (has_psol && !std::isfinite(psol)) || (has_ssol && !std::isfinite(ssol))) {
        return axial_conv_kernel_uncached(
            two_theta_deg, lf, ls, lr, dx, has_psol, psol, has_ssol, ssol, rs, rp, n_beta, need_raw_weight_sum);
    }

    const AxialKernelCacheKey key{
        dbl_to_key_bits(two_theta_deg),
        dbl_to_key_bits(lf),
        dbl_to_key_bits(ls),
        dbl_to_key_bits(lr),
        dbl_to_key_bits(dx),
        dbl_to_key_bits(has_psol ? psol : -1.0),
        dbl_to_key_bits(has_ssol ? ssol : -1.0),
        dbl_to_key_bits(rs),
        dbl_to_key_bits(rp),
        n_beta,
        has_psol,
        has_ssol,
        need_raw_weight_sum,
    };

    const std::size_t key_hash = AxialKernelCacheHash{}(key);
    auto& shard = AxialKernelCacheStore::instance().shards[key_hash & (AxialKernelCacheStore::kNumShards - 1)];

    {
        std::lock_guard<std::mutex> lk(shard.mu);
        auto it = shard.map.find(key);
        if (it != shard.map.end()) {
            return it->second;
        }
    }

    ConvKernel built = axial_conv_kernel_uncached(
        two_theta_deg, lf, ls, lr, dx, has_psol, psol, has_ssol, ssol, rs, rp, n_beta, need_raw_weight_sum);

    if (built.weights.size() <= 16384) {
        std::lock_guard<std::mutex> lk(shard.mu);
        if (shard.map.find(key) == shard.map.end()) {
            if (shard.count >= shard.ring.size()) {
                shard.map.erase(shard.ring[shard.pos]);
            } else {
                ++shard.count;
            }
            shard.ring[shard.pos] = key;
            shard.pos = (shard.pos + 1) & (shard.ring.size() - 1);
            shard.map.emplace(key, built);
        }
    }
    return built;
}

inline double taylor_z_over_1_minus_exp_neg_z(double z) noexcept {
    if (std::abs(z) < 1e-6) {
        return 1.0 + 0.5 * z + (z * z) / 12.0 - (z * z * z * z) / 720.0;
    }
    return z / (-std::expm1(-z));
}

inline void bin_scatter_linear(
    const double* eps, const double* wts, std::size_t n_pts,
    double eps_min, double dx, double* out, std::size_t n_out
) {
    const double inv_dx = 1.0 / dx;
    const std::int64_t n_out_i = static_cast<std::int64_t>(n_out);
    for (std::size_t k = 0; k < n_pts; ++k) {
        const double wt = wts[k];
        if (wt == 0.0) continue;
        const double pos = (eps[k] - eps_min) * inv_dx;
        const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
        const double frac = pos - static_cast<double>(i0);
        if (i0 >= 0 && i0 < n_out_i) out[i0] += wt * (1.0 - frac);
        if (i0 + 1 >= 0 && i0 + 1 < n_out_i) out[i0 + 1] += wt * frac;
    }
}

inline ConvKernel capillary_kernel_impl(
    double two_theta_deg, double d_mm, double u_cm_inv, double dx,
    double rs, BeamMode beam_mode, bool normalize, bool apply_attenuation, bool discrete_step_scaling
) {
    if (rs <= 0.0) throw std::invalid_argument("rs must be > 0");
    if (d_mm < 0.0) throw std::invalid_argument("diameter_mm must be >= 0");
    if (u_cm_inv < 0.0) throw std::invalid_argument("u_cm_inv must be >= 0");
    if (d_mm == 0.0) return make_delta_kernel(dx);

    const double r_mm = 0.5 * d_mm;
    const double mu_mm = u_cm_inv * 0.1;
    const double z = mu_mm * d_mm;
    const double th2_rad = two_theta_deg * kDegToRad;
    const double th_rad = 0.5 * th2_rad;
    const double cos_2th = std::cos(th2_rad);
    const double sin_2th = std::sin(th2_rad);
    const double sin_th = std::sin(th_rad);
    const double cos_th = std::cos(th_rad);
    const double rad_over_rs = kRadToDeg / rs;

    std::vector<double> eps_arr, path_arr, area_weights;
    double raw_atten = 1.0;
    if (z > 8.0 && mu_mm > 0.0) {
        constexpr int n_ang = 512;
        constexpr int n_rad = 64;
        const double depth_max = std::min(r_mm, 16.0 / mu_mm);
        eps_arr.resize(n_ang * n_rad);
        path_arr.resize(n_ang * n_rad);
        area_weights.resize(n_ang * n_rad);
        std::array<double, n_ang> cos_a{}, sin_a{};
        for (int ia = 0; ia < n_ang; ++ia) {
            const double ang = kTwoPi * static_cast<double>(ia) / static_cast<double>(n_ang);
            cos_a[static_cast<std::size_t>(ia)] = std::cos(ang);
            sin_a[static_cast<std::size_t>(ia)] = std::sin(ang);
        }
        double mean_acc = 0.0;
        for (int ir = 0; ir < n_rad; ++ir) {
            const double u = (static_cast<double>(ir) + 0.5) / static_cast<double>(n_rad);
            const double depth = depth_max * u * u;
            const double rr = r_mm - depth;
            const double aw = rr * 2.0 * u;
            for (int ia = 0; ia < n_ang; ++ia) {
                const std::size_t idx = static_cast<std::size_t>(ir * n_ang + ia);
                const double xm = rr * cos_a[static_cast<std::size_t>(ia)];
                const double ym = rr * sin_a[static_cast<std::size_t>(ia)];
                const double l_in = xm + std::sqrt(std::max(0.0, r_mm * r_mm - ym * ym));
                const double p_rim = -xm * sin_2th + ym * cos_2th;
                const double l_out = -(xm * cos_2th + ym * sin_2th) + std::sqrt(std::max(0.0, r_mm * r_mm - p_rim * p_rim));
                const double tot_l = std::max(0.0, l_in + l_out);
                double eps = 0.0;
                if (beam_mode == BeamMode::PARALLEL) {
                    eps = rad_over_rs * p_rim;
                } else if (beam_mode == BeamMode::DIVERGENT) {
                    eps = rad_over_rs * 2.0 * cos_th * (-xm * sin_th + ym * cos_th);
                } else {
                    eps = rad_over_rs * (p_rim - ym);
                }
                eps_arr[idx] = eps;
                path_arr[idx] = tot_l;
                area_weights[idx] = aw;
                mean_acc += std::exp(-mu_mm * tot_l) * aw;
            }
        }
        raw_atten = (2.0 / (r_mm * r_mm)) * depth_max * (mean_acc / static_cast<double>(n_ang * n_rad));
    } else {
        constexpr int n_grid = 104;
        eps_arr.reserve(n_grid * n_grid);
        path_arr.reserve(n_grid * n_grid);
        const double r2 = r_mm * r_mm;
        const double c_start = -1.0 + 1.0 / static_cast<double>(n_grid);
        const double c_step = (2.0 - 2.0 / static_cast<double>(n_grid)) / static_cast<double>(n_grid - 1);
        double att_sum = 0.0;
        for (int ix = 0; ix < n_grid; ++ix) {
            const double xn = c_start + static_cast<double>(ix) * c_step;
            const double xn2 = xn * xn;
            for (int iy = 0; iy < n_grid; ++iy) {
                const double yn = c_start + static_cast<double>(iy) * c_step;
                if (xn2 + yn * yn > 1.0) continue;
                const double xm = r_mm * xn;
                const double ym = r_mm * yn;
                const double l_in = xm + std::sqrt(std::max(0.0, r2 - ym * ym));
                const double p_mm = -xm * sin_2th + ym * cos_2th;
                const double l_out = -(xm * cos_2th + ym * sin_2th) + std::sqrt(std::max(0.0, r2 - p_mm * p_mm));
                const double tot_l = std::max(0.0, l_in + l_out);
                double eps = 0.0;
                if (beam_mode == BeamMode::PARALLEL) {
                    eps = rad_over_rs * p_mm;
                } else if (beam_mode == BeamMode::DIVERGENT) {
                    eps = rad_over_rs * 2.0 * cos_th * (-xm * sin_th + ym * cos_th);
                } else {
                    eps = rad_over_rs * (p_mm - ym);
                }
                eps_arr.push_back(eps);
                path_arr.push_back(tot_l);
                if (mu_mm > 0.0) att_sum += std::exp(-mu_mm * tot_l);
            }
        }
        if (path_arr.empty()) return make_delta_kernel(dx);
        area_weights.assign(path_arr.size(), 1.0);
        raw_atten = (mu_mm == 0.0) ? 1.0 : (att_sum / static_cast<double>(path_arr.size()));
    }

    const double attenuation = raw_atten * taylor_z_over_1_minus_exp_neg_z(z);
    std::vector<double> raw_weights(eps_arr.size());
    if (mu_mm == 0.0) {
        raw_weights = area_weights;
    } else {
        double min_path = path_arr[0];
        for (double p : path_arr) min_path = std::min(min_path, p);
        for (std::size_t i = 0; i < path_arr.size(); ++i) {
            raw_weights[i] = std::exp(-mu_mm * (path_arr[i] - min_path)) * area_weights[i];
        }
    }

    double eps_max_abs = 0.5 * dx;
    for (double e : eps_arr) eps_max_abs = std::max(eps_max_abs, std::abs(e));
    const std::int64_t i_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((eps_max_abs + dx) / dx)));
    const std::int64_t i_min = -i_side;
    const std::size_t n_out = static_cast<std::size_t>(2 * i_side + 1);
    std::vector<double> out(n_out, 0.0);
    bin_scatter_linear(eps_arr.data(), raw_weights.data(), eps_arr.size(), static_cast<double>(i_min) * dx, dx, out.data(), n_out);

    double target_area = 1.0;
    if (discrete_step_scaling) {
        double geom_scale = (kPi / 4.0) * (kRadToDeg * (d_mm / rs));
        if (beam_mode == BeamMode::DIVERGENT) geom_scale *= std::abs(cos_th);
        target_area = attenuation * geom_scale / dx;
    } else if (apply_attenuation || !normalize) {
        target_area = attenuation;
    }
    return kernel_from_binned_weights(out, dx, -i_min, target_area, attenuation);
}

inline double lpsd_beam_spill_factor(
    double two_theta_deg, double alpha_deg, double gamma_deg, double ls, double rs
) noexcept {
    if (gamma_deg == 0.0) return 1.0;
    if (ls == 0.0) return 0.0;
    const double gam_rad = gamma_deg * kDegToRad;
    const double psi0 = two_theta_deg * kDegToRad;
    if (alpha_deg == 0.0) {
        return std::clamp(ls * std::sin(0.5 * psi0) / (gam_rad * rs), 0.0, 1.0);
    }
    constexpr int n_pts = 257;
    double acc = 0.0;
    const double d_start = -0.5 * alpha_deg * kDegToRad;
    const double d_step = (alpha_deg * kDegToRad) / static_cast<double>(n_pts - 1);
    for (int i = 0; i < n_pts; ++i) {
        const double delta = d_start + static_cast<double>(i) * d_step;
        acc += std::clamp(ls * std::sin(0.5 * (psi0 + delta)) / (gam_rad * rs), 0.0, 1.0);
    }
    return acc / static_cast<double>(n_pts);
}

inline ConvKernel lpsd_kernel_impl(
    double two_theta_deg, double alpha_deg, double gamma_deg, double ls, double dx,
    double rs, bool beam_spill_correct_intensity
) {
    if (rs <= 0.0) throw std::invalid_argument("rs must be > 0");
    if (alpha_deg < 0.0 || gamma_deg < 0.0 || ls < 0.0) throw std::invalid_argument("LPSD dimensions must be >= 0");

    // Thread-local 256-slot direct-mapped exact cache (avoids redundant 9409-ray integrations
    // between compute_single_line_ymin_ref_peak_max and convolve_peak_pipeline_impl, and repeated calls).
    struct LpsdCacheEntry {
        bool valid = false;
        double two_theta_deg = 0.0;
        double alpha_deg = 0.0;
        double gamma_deg = 0.0;
        double ls = 0.0;
        double dx = 0.0;
        double rs = 0.0;
        bool spill = false;
        ConvKernel kern;
    };
    constexpr std::size_t kLpsdCacheSize = 256;
    thread_local std::vector<LpsdCacheEntry> lpsd_cache(kLpsdCacheSize);
    thread_local std::uint64_t tls_lpsd_gen = 0;
    const std::uint64_t cur_phys_gen = g_physics_cache_gen.load(std::memory_order_relaxed);
    if (tls_lpsd_gen != cur_phys_gen) {
        std::fill(lpsd_cache.begin(), lpsd_cache.end(), LpsdCacheEntry{});
        tls_lpsd_gen = cur_phys_gen;
    }
    auto d_bits = [](double v) noexcept -> std::uint64_t {
        std::uint64_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    };
    std::uint64_t h = d_bits(two_theta_deg) * 0x9e3779b97f4a7c15ULL;
    h ^= d_bits(alpha_deg) * 0xbf58476d1ce4e5b9ULL;
    h ^= d_bits(gamma_deg) * 0x94d049bb133111ebULL;
    h ^= d_bits(ls) * 0x517cc1b727220a95ULL;
    h ^= d_bits(dx) * 0x2545f4914f6cdd1dULL;
    h ^= d_bits(rs) * 0x100000001b3ULL;
    if (beam_spill_correct_intensity) h ^= 0x5555555555555555ULL;
    h ^= (h >> 33);
    LpsdCacheEntry& slot = lpsd_cache[static_cast<std::size_t>(h) & (kLpsdCacheSize - 1)];
    if (slot.valid
        && slot.two_theta_deg == two_theta_deg
        && slot.alpha_deg == alpha_deg
        && slot.gamma_deg == gamma_deg
        && slot.ls == ls
        && slot.dx == dx
        && slot.rs == rs
        && slot.spill == beam_spill_correct_intensity) {
        return slot.kern;
    }

    auto store_lpsd_cache = [&](ConvKernel&& k_res) -> ConvKernel {
        slot.valid = true;
        slot.two_theta_deg = two_theta_deg;
        slot.alpha_deg = alpha_deg;
        slot.gamma_deg = gamma_deg;
        slot.ls = ls;
        slot.dx = dx;
        slot.rs = rs;
        slot.spill = beam_spill_correct_intensity;
        slot.kern = k_res;
        return std::move(k_res);
    };

    const double spill_factor = beam_spill_correct_intensity
        ? lpsd_beam_spill_factor(two_theta_deg, alpha_deg, gamma_deg, ls, rs)
        : 1.0;

    if (alpha_deg == 0.0 || gamma_deg == 0.0 || ls == 0.0) {
        return store_lpsd_cache(
            make_delta_kernel(dx, beam_spill_correct_intensity ? spill_factor : 1.0, spill_factor, 1.0));
    }

    const double tth0 = two_theta_deg * kDegToRad;
    const double th0 = 0.5 * tth0;
    const double alpha_rad = alpha_deg * kDegToRad;
    const double gamma_rad = gamma_deg * kDegToRad;

    constexpr int n_delta = 97;
    constexpr int n_div = 97;
    const double sin_th0 = std::max(std::sin(th0), 1e-4);
    const double s_est = std::min(0.5 * ls, 0.5 * gamma_rad * rs / sin_th0);
    const double est_rad = 2.0 * (s_est / rs) * std::sin(0.25 * alpha_rad) +
                           0.6 * (s_est / rs) * (s_est / rs) / std::max(std::tan(th0), 0.05);
    const double est_deg = std::max(est_rad * kRadToDeg, 0.2) + 4.0 * dx;

    const std::int64_t i_side = std::max<std::int64_t>(2, static_cast<std::int64_t>(std::ceil(est_deg / dx)));
    const std::int64_t i_min = -i_side;
    const std::size_t n_out = static_cast<std::size_t>(2 * i_side + 1);
    const std::int64_t n_out_i = static_cast<std::int64_t>(n_out);
    thread_local std::vector<double> out;
    out.assign(n_out, 0.0);

    const double eps_min = static_cast<double>(i_min) * dx;
    const double inv_dx = 1.0 / dx;
    const double half_ls = 0.5 * ls;
    double kept_total = 0.0;
    const double total_rays = static_cast<double>(n_delta * n_div);
    const double d_step = alpha_rad / static_cast<double>(n_delta);
    const double a_step = gamma_rad / static_cast<double>(n_div);

    std::array<double, n_div> sin_da{};
    std::array<double, n_div> cos_da{};
    std::array<double, n_div> cos_p_arr{};
    std::array<double, n_div> sin_p_arr{};
    for (int ida = 0; ida < n_div; ++ida) {
        const double da = -0.5 * gamma_rad + (static_cast<double>(ida) + 0.5) * a_step;
        const std::size_t u_ida = static_cast<std::size_t>(ida);
        sin_da[u_ida] = std::sin(da);
        cos_da[u_ida] = std::cos(da);
        const double phi_out = tth0 + da;
        cos_p_arr[u_ida] = std::cos(phi_out);
        sin_p_arr[u_ida] = std::sin(phi_out);
    }

    for (int idel = 0; idel < n_delta; ++idel) {
        const double delta = -0.5 * alpha_rad + (static_cast<double>(idel) + 0.5) * d_step;
        const double omega = th0 + 0.5 * delta;
        const double cos_w = std::cos(omega);
        const double sin_w = std::sin(omega);
        if (sin_w <= 1e-12) continue;
        for (int ida = 0; ida < n_div; ++ida) {
            const std::size_t u_ida = static_cast<std::size_t>(ida);
            const double s_da = sin_da[u_ida];
            const double c_da = cos_da[u_ida];
            const double denom = sin_w * c_da - cos_w * s_da;
            if (std::abs(denom) <= 1e-12) continue;
            const double s = rs * s_da / denom;
            if (std::abs(s) > half_ls) continue;
            kept_total += 1.0;
            const double px = s * cos_w;
            const double py = s * sin_w;
            const double cos_p = cos_p_arr[u_ida];
            const double sin_p = sin_p_arr[u_ida];
            const double b = px * cos_p + py * sin_p;
            const double c = px * px + py * py - rs * rs;
            const double disc = std::max(0.0, b * b - c);
            const double r = -b + std::sqrt(disc);
            const double xd = px + r * cos_p;
            const double yd = py + r * sin_p;
            const double psi_hit = std::atan2(yd, xd);
            const double eps_deg = kRadToDeg * (psi_hit - tth0);
            const double pos = (eps_deg - eps_min) * inv_dx;
            const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
            const double frac = pos - static_cast<double>(i0);
            if (i0 >= 0 && i0 < n_out_i) out[i0] += 1.0 - frac;
            if (i0 + 1 >= 0 && i0 + 1 < n_out_i) out[i0 + 1] += frac;
        }
    }

    double sum_out = 0.0;
    for (double v : out) sum_out += v;
    if (sum_out <= 0.0) {
        return store_lpsd_cache(
            make_delta_kernel(dx, beam_spill_correct_intensity ? spill_factor : 1.0, spill_factor, 1.0));
    }
    const double kept_frac = kept_total / total_rays;
    const double eff_atten = beam_spill_correct_intensity ? spill_factor : kept_frac;
    const double target_area = beam_spill_correct_intensity ? spill_factor : 1.0;
    return store_lpsd_cache(kernel_from_binned_weights(out, dx, -i_min, target_area, eff_atten));
}

inline ConvKernel gauss_kernel_impl(double fwhm, double dx, bool force_positive_fwhm) {
    double h = fwhm;
    if (force_positive_fwhm) {
        h = std::abs(h);
    } else if (h < 0.0) {
        throw std::invalid_argument("Negative FWHM encountered in gauss_fwhm");
    }
    if (h <= 1e-12 * dx) return make_delta_kernel(dx);

    const double sigma = h / kTwoSqrt2Ln2;
    const double half_width = std::max(6.5 * sigma, 4.0 * dx);
    const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((half_width + 0.5 * dx) / dx)));
    const double inv_s2 = 1.0 / (sigma * kSqrt2);
    const std::size_t n = static_cast<std::size_t>(2 * n_side + 1);
    std::vector<double> weights(n);
    for (std::int64_t k = -n_side; k <= n_side; ++k) {
        const double u = static_cast<double>(k) * dx;
        const double cdf_hi = 0.5 * (1.0 + std::erf((u + 0.5 * dx) * inv_s2));
        const double cdf_lo = 0.5 * (1.0 + std::erf((u - 0.5 * dx) * inv_s2));
        weights[static_cast<std::size_t>(k + n_side)] = std::max(0.0, cdf_hi - cdf_lo);
    }
    return kernel_from_binned_weights(weights, dx, n_side);
}

inline ConvKernel lor_kernel_impl(
    double fwhm, double dx, bool has_ymin, double ymin_on_ymax, bool force_positive_fwhm, double max_half_width = 15.0
) {
    double h = fwhm;
    if (force_positive_fwhm) {
        h = std::abs(h);
    } else if (h < 0.0) {
        throw std::invalid_argument("Negative FWHM encountered in lor_fwhm");
    }
    if (h <= 1e-12 * dx) return make_delta_kernel(dx);

    double half_width = (has_ymin && ymin_on_ymax > 0.0 && ymin_on_ymax < 1.0)
        ? (0.5 * h * std::sqrt(1.0 / ymin_on_ymax - 1.0))
        : std::max(35.0 * h, 10.0 * dx);
    half_width = std::min(half_width, max_half_width);
    half_width = std::max(half_width, 4.0 * dx);

    const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((half_width + 0.5 * dx) / dx)));
    const double inv_half_h = 2.0 / h;
    const std::size_t n = static_cast<std::size_t>(2 * n_side + 1);
    std::vector<double> weights(n);
    for (std::int64_t k = -n_side; k <= n_side; ++k) {
        const double u = static_cast<double>(k) * dx;
        const double w = (std::atan((u + 0.5 * dx) * inv_half_h) - std::atan((u - 0.5 * dx) * inv_half_h)) / kPi;
        weights[static_cast<std::size_t>(k + n_side)] = std::max(0.0, w);
    }
    return kernel_from_binned_weights(weights, dx, n_side);
}

// PrecomputedKernelView moved to physics_internal.hpp

inline ConvKernel build_kernel_for_op(
    const ConvOpDesc& op,
    double x0,
    double dx,
    double rs,
    double rp,
    bool need_raw_weight_sum,
    const double* shat_data,
    const PrecomputedKernelView* pre_kerns
) {
    switch (op.kind) {
        case ConvOpKind::AXIAL_CONV: {
            const double eff_rs = (op.f64[5] > 0.0) ? op.f64[5] : rs;
            const double eff_rp = (op.f64[6] > 0.0) ? op.f64[6] : (rp > 0.0 ? rp : eff_rs);
            return axial_conv_kernel_impl(
                x0, op.f64[0], op.f64[1], op.f64[2], dx,
                op.i32[1] != 0, op.f64[3], op.i32[2] != 0, op.f64[4],
                eff_rs, eff_rp, std::max<int>(1, op.i32[0]), need_raw_weight_sum);
        }
        case ConvOpKind::CIRCLES_CONV:
            return circles_conv_kernel_impl(op.f64[0], dx);
        case ConvOpKind::HAT:
            return hat_kernel_impl(op.f64[0], dx, std::max<int>(1, op.i32[0]));
        case ConvOpKind::STACKED_HATS:
            return stacked_hats_kernel_impl(shat_data, op.i32[0], op.i32[1], dx);
        case ConvOpKind::ONE_ON_X:
            return one_on_x_kernel_impl(op.f64[0], dx);
        case ConvOpKind::EXP_CONV_CONST:
            return exp_conv_const_kernel_impl(op.f64[0], op.i32[0] != 0, op.f64[1], dx);
        case ConvOpKind::CAPILLARY: {
            const double eff_rs = (op.f64[2] > 0.0) ? op.f64[2] : rs;
            return capillary_kernel_impl(
                x0, op.f64[0], op.f64[1], dx, eff_rs,
                static_cast<BeamMode>(op.i32[0]),
                op.i32[1] == 0, op.i32[1] != 0, op.i32[2] != 0);
        }
        case ConvOpKind::LPSD: {
            const double eff_rs = (op.f64[3] > 0.0) ? op.f64[3] : rs;
            return lpsd_kernel_impl(
                x0, op.f64[0], op.f64[1], op.f64[2], dx, eff_rs, op.i32[0] != 0);
        }
        case ConvOpKind::GAUSS:
            return gauss_kernel_impl(op.f64[0], dx, op.i32[0] != 0);
        case ConvOpKind::LOR:
            return lor_kernel_impl(op.f64[0], dx, op.i32[0] != 0, op.f64[1], op.i32[1] != 0);
        case ConvOpKind::PRECOMPUTED_KERNEL: {
            const std::size_t idx = static_cast<std::size_t>(op.i32[0]);
            if (pre_kerns == nullptr || idx >= pre_kerns->n_pre) {
                return make_delta_kernel(dx);
            }
            const std::int64_t s0 = pre_kerns->offsets[idx];
            const std::int64_t s1 = pre_kerns->offsets[idx + 1];
            ConvKernel k;
            k.weights.assign(pre_kerns->weights + s0, pre_kerns->weights + s1);
            k.origin_idx = static_cast<std::int64_t>(std::llround(pre_kerns->meta[idx * 3 + 0]));
            k.area = pre_kerns->meta[idx * 3 + 1];
            k.raw_weight_sum = pre_kerns->meta[idx * 3 + 2];
            k.attenuation = 1.0;
            return k;
        }
        case ConvOpKind::STACK_PUSH:
        case ConvOpKind::STACK_BRING_2ND:
        case ConvOpKind::STACK_ADD_POP:
        case ConvOpKind::STACK_SCALE_TOP:
        case ConvOpKind::STACK_SET_AREA:
            return make_delta_kernel(dx);
    }
    return make_delta_kernel(dx);
}

inline double estimate_op_half_width(const ConvOpDesc& op, double x0, double rs, double dx = 0.0) noexcept {
    switch (op.kind) {
        case ConvOpKind::HAT:
            return 0.5 * std::abs(op.f64[0]) * static_cast<double>(std::max(1, op.i32[0]));
        case ConvOpKind::STACKED_HATS:
            return std::abs(op.f64[0]);  // precomputed max span stored in op.f64[0]
        case ConvOpKind::EXP_CONV_CONST:
            if (op.i32[0] == 0 && dx > 0.0 && std::abs(op.f64[0]) <= 0.5 * dx) {
                return 0.0;
            }
            return (op.i32[0] != 0) ? std::abs(op.f64[1]) : std::abs(op.f64[0]);
        case ConvOpKind::ONE_ON_X:
        case ConvOpKind::CIRCLES_CONV:
            return std::abs(op.f64[0]);
        case ConvOpKind::AXIAL_CONV: {
            const double th2 = x0 * kDegToRad;
            const double sin_2th = std::max(std::abs(std::sin(th2)), 1e-3);
            const double tan_2th = std::tan(th2);
            const double eff_rs = (op.f64[5] > 0.0) ? op.f64[5] : rs;
            const double eff_rp = (op.f64[6] > 0.0) ? op.f64[6] : eff_rs;
            const bool zero_p = op.i32[1] != 0 && op.f64[3] == 0.0;
            const bool zero_s = op.i32[2] != 0 && op.f64[4] == 0.0;
            double g1 = zero_p ? 0.0 : (0.5 * (op.f64[0] + op.f64[1]) / eff_rp);
            if (op.i32[1] != 0 && op.f64[3] > 0.0) g1 = std::min(g1, 0.5 * op.f64[3] * kDegToRad);
            double g2 = zero_s ? 0.0 : (0.5 * (op.f64[1] + op.f64[2]) / eff_rs);
            if (op.i32[2] != 0 && op.f64[4] > 0.0) g2 = std::min(g2, 0.5 * op.f64[4] * kDegToRad);
            const double denom_tan = (std::abs(tan_2th) > 1e-4) ? std::abs(tan_2th) : 1e4;
            return kRadToDeg * (0.5 * (g1 * g1 + g2 * g2) / denom_tan + g1 * g2 / sin_2th) + 0.1;
        }
        case ConvOpKind::CAPILLARY: {
            const double eff_rs = (op.f64[2] > 0.0) ? op.f64[2] : rs;
            double half_deg = 0.5 * (op.f64[0] / eff_rs) * kRadToDeg;
            if (op.i32[0] == static_cast<int>(BeamMode::DIVERGENT)) {
                half_deg *= 2.0 * std::abs(std::cos(0.5 * x0 * kDegToRad));
            } else if (op.i32[0] == static_cast<int>(BeamMode::CONVERGENT)) {
                half_deg *= 2.0 * std::abs(std::sin(0.5 * x0 * kDegToRad));
            }
            return half_deg + 0.05;
        }
        case ConvOpKind::LPSD: {
            if (op.f64[0] <= 0.0 || op.f64[1] <= 0.0 || op.f64[2] <= 0.0) return 0.0;
            const double eff_rs = (op.f64[3] > 0.0) ? op.f64[3] : rs;
            const double th0 = 0.5 * x0 * kDegToRad;
            const double sin_th0 = std::max(std::abs(std::sin(th0)), 1e-4);
            const double alpha_rad = op.f64[0] * kDegToRad;
            const double gamma_rad = op.f64[1] * kDegToRad;
            const double s_est = std::min(0.5 * op.f64[2], 0.5 * gamma_rad * eff_rs / sin_th0);
            const double est_rad = 2.0 * (s_est / eff_rs) * std::sin(0.25 * alpha_rad) +
                                   0.6 * (s_est / eff_rs) * (s_est / eff_rs) / std::max(std::abs(std::tan(th0)), 0.05);
            return est_rad * kRadToDeg + 0.05;
        }
        case ConvOpKind::GAUSS:
            return 4.0 * std::abs(op.f64[0]);
        case ConvOpKind::LOR:
            return 15.0 * std::abs(op.f64[0]);
        case ConvOpKind::PRECOMPUTED_KERNEL:
            return std::abs(op.f64[0]);  // x_axis_range or max(lo, hi) stored in f64[0]
        case ConvOpKind::STACK_PUSH:
        case ConvOpKind::STACK_BRING_2ND:
        case ConvOpKind::STACK_ADD_POP:
        case ConvOpKind::STACK_SCALE_TOP:
        case ConvOpKind::STACK_SET_AREA:
            return 0.0;
    }
    return 0.0;
}

inline ConvKernel compose_linear_kernels(const std::vector<ConvKernel>& kernels, double dx, bool allow_wide_direct = false) {
    if (kernels.size() == 1) return kernels[0];
    std::vector<double> w_tot = kernels[0].weights;
    std::int64_t origin_tot = kernels[0].origin_idx;
    double area_tot = kernels[0].area;
    std::vector<double> tmp;
    for (std::size_t i = 1; i < kernels.size(); ++i) {
        linear_convolve_full(w_tot.data(), w_tot.size(),
                             kernels[i].weights.data(), kernels[i].weights.size(), tmp, allow_wide_direct);
        w_tot = std::move(tmp);
        origin_tot += kernels[i].origin_idx;
        area_tot *= kernels[i].area;
    }
    return kernel_from_binned_weights(w_tot, dx, origin_tot, area_tot, 1.0, std::numeric_limits<double>::quiet_NaN(), 1e-15);
}

// ---------------------------------------------------------------------------
// Pipeline synthesis (exact match to fpa_conv.py:2453-3036 + sub_circle opt)
// ---------------------------------------------------------------------------

struct EmLineInput {
    double weight = 1.0;
    double x0 = 0.0;
    double comp_lor = 0.0;
    double comp_gauss = 0.0;
    double lh_ratio = 1.0;
};

inline void eval_base_peak_grid_impl(
    const double* u_grid, std::size_t n_u, double dx, double x0_val,
    const PeakTypeData& pt_in, double comp_lor, double comp_gauss, double lh_ratio,
    bool force_analytical_area,
    const std::vector<ConvOpDesc>& ops_for_extra,
    std::vector<double>& out_u,
    bool& use_delta_out,
    std::vector<ConvOpDesc>& extra_sample_ops,
    std::vector<double>& tmp_buf,
    bool allow_fast_tail = false
) {
    double eff_comp_g = comp_gauss;
    double eff_comp_l = comp_lor;
    PeakTypeData pt = pt_in;
    use_delta_out = false;
    extra_sample_ops.clear();

    const double l_scale = std::max(1.0, std::abs(eff_comp_l) + std::abs(pt.lor_fwhm));
    const double g_scale = std::max(1.0, std::abs(eff_comp_g) + std::abs(pt.gauss_fwhm));
    if (std::abs(eff_comp_g) > 0.0 && std::abs(eff_comp_g) <= 1e-12 * l_scale) eff_comp_g = 0.0;
    if (std::abs(eff_comp_l) > 0.0 && std::abs(eff_comp_l) <= 1e-12 * g_scale) eff_comp_l = 0.0;
    if (std::abs(pt.gauss_fwhm) > 0.0 && std::abs(pt.gauss_fwhm) <= 1e-12 * l_scale) pt.gauss_fwhm = 0.0;
    if (std::abs(pt.lor_fwhm) > 0.0 && std::abs(pt.lor_fwhm) <= 1e-12 * g_scale) pt.lor_fwhm = 0.0;
    if (force_analytical_area && (pt.kind == PeakKind::FP || pt.kind == PeakKind::PV)) {
        pt.numerical_area = false;
    }

    if (pt.kind == PeakKind::FP) {
        if (eff_comp_l + pt.lor_fwhm == 0.0 && eff_comp_g == 0.0 && pt.gauss_fwhm == 0.0) {
            use_delta_out = true;
        }
    } else if (pt.kind == PeakKind::PV) {
        if (pt.p[0] == 0.0 && pt.lor_fwhm == 0.0 && pt.gauss_fwhm == 0.0) {
            use_delta_out = true;
        }
    }

    out_u.resize(n_u);
    if (!use_delta_out) {
        bool handled_fp_tail = false;
        if (pt.kind == PeakKind::FP && !pt.more_accurate_voigt && !pt.numerical_lor_gauss_conv) {
            const double raw_pt_l = pt.lor_fwhm;
            const double raw_pt_g = pt.gauss_fwhm;
            if (pt.force_positive_fwhm || (eff_comp_g >= 0.0 && raw_pt_g >= 0.0 && eff_comp_l >= 0.0 && raw_pt_l >= 0.0)) {
                const double l_eff = pt.force_positive_fwhm ? std::abs(eff_comp_l + raw_pt_l) : (eff_comp_l + raw_pt_l);
                const double g_pt = pt.force_positive_fwhm ? std::abs(raw_pt_g) : raw_pt_g;
                const double g_eff = std::hypot(eff_comp_g, g_pt);
                if (l_eff > 0.0 && g_eff > 0.0 && g_eff < (0.0005 / 0.9995) * l_eff) {
                    const double t_v = l_eff / (g_eff + l_eff);
                    const double u_v = std::clamp((t_v - 0.9995) / 0.0005, 0.0, 1.0);
                    const double fh_v = VoigtSplineTables::last_fh() * (1.0 - u_v) + u_v;
                    const double eta_v = VoigtSplineTables::last_feta() * (1.0 - u_v) + u_v;
                    eval_pv(u_grid, n_u, x0_val, (g_eff + l_eff) * fh_v, eta_v,
                            pt.force_positive_fwhm, pt.numerical_area, out_u.data());
                    handled_fp_tail = true;
                }
            }
        }
        if (!handled_fp_tail) {
            eval_peak_type(pt, u_grid, n_u, x0_val, eff_comp_l, eff_comp_g, lh_ratio, out_u.data(), tmp_buf, allow_fast_tail);
        }
        if (pt.kind == PeakKind::SPV || pt.kind == PeakKind::SPVII || pt.kind == PeakKind::PVII) {
            bool has_g = false, has_l = false;
            for (const auto& op : ops_for_extra) {
                if (op.kind == ConvOpKind::GAUSS) has_g = true;
                else if (op.kind == ConvOpKind::LOR) has_l = true;
            }
            if (!has_g && pt.gauss_fwhm != 0.0) {
                ConvOpDesc gop;
                gop.kind = ConvOpKind::GAUSS;
                gop.f64[0] = pt.gauss_fwhm;
                gop.i32[0] = pt.force_positive_fwhm ? 1 : 0;
                extra_sample_ops.push_back(gop);
            }
            if (!has_l && pt.lor_fwhm != 0.0) {
                ConvOpDesc lop;
                lop.kind = ConvOpKind::LOR;
                lop.f64[0] = pt.lor_fwhm;
                lop.i32[0] = 0;
                lop.i32[1] = pt.force_positive_fwhm ? 1 : 0;
                extra_sample_ops.push_back(lop);
            }
        }
    } else {
        std::fill(out_u.begin(), out_u.end(), 0.0);
        const double pos = (x0_val - u_grid[0]) / dx;
        const std::int64_t i0 = static_cast<std::int64_t>(std::floor(pos));
        const double frac = pos - static_cast<double>(i0);
        const std::int64_t nu_i = static_cast<std::int64_t>(n_u);
        if (i0 >= 0 && i0 < nu_i) out_u[static_cast<std::size_t>(i0)] += (1.0 - frac) / dx;
        if (i0 + 1 >= 0 && i0 + 1 < nu_i) out_u[static_cast<std::size_t>(i0 + 1)] += frac / dx;
    }
}

inline void smooth_ymin_clip(std::vector<double>& arr, double thresh, double eps = 0.05) {
    if (thresh <= 0.0) return;
    const double lo = (1.0 - eps) * thresh;
    const double span = (1.0 + eps) * thresh - lo;
    if (span <= 0.0) {
        for (double& v : arr) {
            if (v < thresh) v = 0.0;
        }
        return;
    }
    const double inv_span = 1.0 / span;
    for (double& v : arr) {
        const double t = std::clamp((v - lo) * inv_span, 0.0, 1.0);
        v *= t * t * (3.0 - 2.0 * t);
    }
}

inline void linear_interp_grid(
    const double* x_out, std::size_t n_out,
    const double* u_grid, const double* y_u, std::size_t n_u,
    double* res_out, double shift_x = 0.0
) {
    if (n_u == 0) {
        std::fill(res_out, res_out + n_out, 0.0);
        return;
    }
    const double u_min = u_grid[0];
    const double u_max = u_grid[n_u - 1];
    if (n_u == 1) {
        for (std::size_t i = 0; i < n_out; ++i) {
            const double xq = x_out[i] - shift_x;
            res_out[i] = (xq == u_min) ? y_u[0] : 0.0;
        }
        return;
    }
    // Check if u_grid is uniform (always true for internally generated u_grid)
    const double du = u_grid[1] - u_grid[0];
    const bool is_unif = du > 0.0 && std::abs((u_max - u_min) - static_cast<double>(n_u - 1) * du) <= 1e-9 * std::max(1.0, std::abs(u_max));
    const double inv_du = is_unif ? (1.0 / du) : 0.0;
    const std::size_t m_last = n_u - 1;

    for (std::size_t i = 0; i < n_out; ++i) {
        const double xq = x_out[i] - shift_x;
        if (xq < u_min || xq > u_max) {
            res_out[i] = 0.0;
            continue;
        }
        if (is_unif) {
            const double pos = (xq - u_min) * inv_du;
            if (pos <= 0.0) {
                res_out[i] = y_u[0];
            } else if (pos >= static_cast<double>(m_last)) {
                res_out[i] = y_u[m_last];
            } else {
                std::size_t idx = static_cast<std::size_t>(pos);
                if (idx >= m_last) idx = m_last - 1;
                while (idx + 1 < m_last && u_grid[idx + 1] <= xq) ++idx;
                while (idx > 0 && u_grid[idx] > xq) --idx;
                if (xq >= u_grid[m_last]) {
                    res_out[i] = y_u[m_last];
                } else {
                    const double frac = std::clamp((xq - u_grid[idx]) * inv_du, 0.0, 1.0);
                    res_out[i] = y_u[idx] * (1.0 - frac) + y_u[idx + 1] * frac;
                }
            }
        } else {
            auto it = std::upper_bound(u_grid, u_grid + n_u, xq);
            std::size_t idx = static_cast<std::size_t>(it - u_grid);
            if (idx == 0) {
                res_out[i] = y_u[0];
            } else if (idx >= n_u) {
                res_out[i] = y_u[m_last];
            } else {
                const double t = (xq - u_grid[idx - 1]) / (u_grid[idx] - u_grid[idx - 1]);
                res_out[i] = y_u[idx - 1] * (1.0 - t) + y_u[idx] * t;
            }
        }
    }
}

inline void convolve_strided_fir(
    const std::vector<double>& y_sub,
    const ConvKernel& kern,
    std::size_t n_u,
    std::size_t sub_off,
    std::size_t sub,
    std::vector<double>& out_u
) {
    const std::size_t nw = kern.weights.size();
    const std::int64_t orig = kern.origin_idx;
    const std::int64_t ny_i = static_cast<std::int64_t>(y_sub.size());
    const double* y_ptr = y_sub.data();
    const double* w_ptr = kern.weights.data();
    out_u.resize(n_u);
    if (nw == 1 && orig == 0) {
        const double w0 = w_ptr[0];
        for (std::size_t j = 0; j < n_u; ++j) {
            out_u[j] = y_ptr[sub_off + j * sub] * w0;
        }
        return;
    }
    const double* w_eff = w_ptr;
    thread_local std::vector<double> w_rev;
    if (nw >= 16) {
        w_rev.resize(nw);
        for (std::size_t k = 0; k < nw; ++k) {
            w_rev[k] = w_ptr[nw - 1 - k];
        }
        w_eff = w_rev.data();
    }
    const std::int64_t nw_i = static_cast<std::int64_t>(nw);
    for (std::size_t j = 0; j < n_u; ++j) {
        const std::int64_t i = static_cast<std::int64_t>(sub_off + j * sub);
        const std::int64_t s0 = i + orig;
        const std::int64_t k_lo = std::max<std::int64_t>(0, s0 - (ny_i - 1));
        const std::int64_t k_hi = std::min<std::int64_t>(nw_i, s0 + 1);
        double acc = 0.0;
        if (k_lo < k_hi) {
            const std::size_t len = static_cast<std::size_t>(k_hi - k_lo);
            const double* yp_base = y_ptr + (s0 - k_hi + 1);
            if (nw >= 16) {
                const double* wr_base = w_eff + (nw_i - k_hi);
                for (std::size_t q = 0; q < len; ++q) {
                    acc += yp_base[q] * wr_base[q];
                }
            } else {
                const double* wp_end = w_ptr + (k_hi - 1);
                for (std::size_t q = 0; q < len; ++q) {
                    acc += yp_base[q] * wp_end[-static_cast<std::ptrdiff_t>(q)];
                }
            }
        }
        out_u[j] = acc;
    }
}

inline bool try_compose_rpn_linear_kernel(
    const std::vector<ConvOpDesc>& ops,
    double x0_val,
    double dx,
    double rs,
    double rp,
    const double* shat_data,
    const PrecomputedKernelView* pre_kerns,
    ConvKernel& k_out,
    const ConvKernel*& k_ptr_out,
    double& scale_out,
    bool& zero_out
) {
    zero_out = false;
    scale_out = 1.0;
    k_ptr_out = nullptr;
    bool uses_x0 = false;
    bool uses_geom = false;
    for (const auto& op : ops) {
        if (
            op.kind != ConvOpKind::HAT
            && op.kind != ConvOpKind::STACKED_HATS
            && op.kind != ConvOpKind::EXP_CONV_CONST
            && op.kind != ConvOpKind::ONE_ON_X
            && op.kind != ConvOpKind::CIRCLES_CONV
            && op.kind != ConvOpKind::AXIAL_CONV
            && op.kind != ConvOpKind::GAUSS
            && op.kind != ConvOpKind::LOR
            && op.kind != ConvOpKind::STACK_PUSH
            && op.kind != ConvOpKind::STACK_BRING_2ND
            && op.kind != ConvOpKind::STACK_ADD_POP
            && op.kind != ConvOpKind::STACK_SCALE_TOP
        ) {
            return false;
        }
        if (op.kind == ConvOpKind::AXIAL_CONV || op.kind == ConvOpKind::STACKED_HATS) uses_x0 = true;
        if (op.kind == ConvOpKind::AXIAL_CONV) uses_geom = true;
    }

    struct RpnCacheEntry {
        bool valid = false;
        std::uint64_t hash = 0;
        double dx_v = 0.0, x0_v = 0.0, rs_v = 0.0, rp_v = 0.0;
        std::vector<ConvOpDesc> ops_v;
        ConvKernel kern{};
        double scale = 1.0;
        bool zero = false;
    };
    thread_local std::array<RpnCacheEntry, 4096> rpn_cache;
    std::uint64_t cache_h = 0;
    std::size_t cache_slot = 0;
    const bool can_use_cache = (shat_data == nullptr && pre_kerns == nullptr && ops.size() <= 64);
    const double key_x0 = uses_x0 ? x0_val : 0.0;
    const double key_rs = uses_geom ? rs : 0.0;
    const double key_rp = uses_geom ? rp : 0.0;
    auto ops_eq_rpn = [](const ConvOpDesc& a, const ConvOpDesc& b) noexcept -> bool {
        if (a.kind != b.kind) return false;
        for (int c = 0; c < 8; ++c) if (a.f64[c] != b.f64[c]) return false;
        for (int c = 0; c < 4; ++c) if (a.i32[c] != b.i32[c]) return false;
        return true;
    };
    if (can_use_cache) {
        auto bit_k = [](double v) noexcept -> std::uint64_t {
            std::uint64_t b = 0;
            std::memcpy(&b, &v, sizeof(b));
            return b;
        };
        cache_h = bit_k(dx) * 0x9e3779b97f4a7c15ULL ^ bit_k(key_x0) ^ (bit_k(key_rs) * 0xbf58476d1ce4e5b9ULL);
        for (const auto& op : ops) {
            cache_h ^= static_cast<std::uint64_t>(op.kind) * 0x517cc1b727220a95ULL;
            for (int c = 0; c < 8; ++c) cache_h = (cache_h << 7) ^ (cache_h >> 57) ^ bit_k(op.f64[c]);
            for (int c = 0; c < 4; ++c) cache_h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(op.i32[c]));
        }
        cache_slot = static_cast<std::size_t>(cache_h & 4095ULL);
        const RpnCacheEntry& ce = rpn_cache[cache_slot];
        if (ce.valid && ce.hash == cache_h && ce.dx_v == dx && ce.x0_v == key_x0 && ce.rs_v == key_rs && ce.rp_v == key_rp && ce.ops_v.size() == ops.size()) {
            bool eq = true;
            for (std::size_t idx = 0; idx < ops.size(); ++idx) {
                if (!ops_eq_rpn(ce.ops_v[idx], ops[idx])) { eq = false; break; }
            }
            if (eq) {
                zero_out = ce.zero;
                scale_out = ce.scale;
                if (!zero_out) k_ptr_out = &ce.kern;
                return true;
            }
        }
    }
    struct RpnLinItem {
        bool is_delta = true;
        bool is_zero = false;
        double scale = 1.0;
        ConvKernel kern{};
    };
    std::vector<RpnLinItem> kstack;
    kstack.reserve(8);
    kstack.push_back(RpnLinItem{});
    const std::size_t n_ops_rpn = ops.size();
    for (std::size_t oi = 0; oi < n_ops_rpn; ++oi) {
        const auto& op = ops[oi];
        if (
            op.kind == ConvOpKind::STACK_PUSH
            && oi + 2 < n_ops_rpn
            && ops[oi + 1].kind == ConvOpKind::STACK_BRING_2ND
            && ops[oi + 2].kind == ConvOpKind::STACK_ADD_POP
        ) {
            if (kstack.empty()) return false;
            kstack.back().scale *= 2.0;
            oi += 2;
            continue;
        }
        if (op.kind == ConvOpKind::STACK_PUSH) {
            if (kstack.empty()) throw std::invalid_argument("RPN peak stack underflow on push");
            kstack.push_back(kstack.back());
            continue;
        }
        if (op.kind == ConvOpKind::STACK_BRING_2ND) {
            if (kstack.size() < 2) throw std::invalid_argument("RPN peak stack underflow on bring_2nd_to_top");
            std::swap(kstack[kstack.size() - 1], kstack[kstack.size() - 2]);
            continue;
        }
        if (op.kind == ConvOpKind::STACK_SCALE_TOP) {
            if (kstack.empty()) throw std::invalid_argument("RPN peak stack underflow on scale_top");
            kstack.back().scale *= op.f64[0];
            if (kstack.back().scale == 0.0) kstack.back().is_zero = true;
            continue;
        }
        if (op.kind == ConvOpKind::STACK_ADD_POP) {
            if (kstack.size() < 2) throw std::invalid_argument("RPN peak stack underflow on add_pop");
            RpnLinItem b = std::move(kstack.back());
            kstack.pop_back();
            RpnLinItem& a = kstack.back();
            if (b.is_zero || b.scale == 0.0) continue;
            if (a.is_zero || a.scale == 0.0) {
                a = std::move(b);
                continue;
            }
            if (a.is_delta && b.is_delta) {
                a.scale += b.scale;
                if (a.scale == 0.0) a.is_zero = true;
                continue;
            }
            if (a.is_delta) {
                a.kern = make_delta_kernel(dx);
                a.is_delta = false;
            }
            if (b.is_delta) {
                b.kern = make_delta_kernel(dx);
                b.is_delta = false;
            }
            const std::int64_t l_max = std::max(a.kern.origin_idx, b.kern.origin_idx);
            const std::int64_t a_r = static_cast<std::int64_t>(a.kern.weights.size()) - 1 - a.kern.origin_idx;
            const std::int64_t b_r = static_cast<std::int64_t>(b.kern.weights.size()) - 1 - b.kern.origin_idx;
            const std::int64_t r_max = std::max(a_r, b_r);
            const std::int64_t span_tot = l_max + r_max + 1;
            if (span_tot <= 0 || span_tot > 65536) return false;
            std::vector<double> w_sum(static_cast<std::size_t>(span_tot), 0.0);
            const std::size_t a_off = static_cast<std::size_t>(l_max - a.kern.origin_idx);
            for (std::size_t q = 0; q < a.kern.weights.size(); ++q) {
                w_sum[a_off + q] += a.scale * a.kern.weights[q];
            }
            const std::size_t b_off = static_cast<std::size_t>(l_max - b.kern.origin_idx);
            for (std::size_t q = 0; q < b.kern.weights.size(); ++q) {
                w_sum[b_off + q] += b.scale * b.kern.weights[q];
            }
            double tot_w = 0.0;
            bool all_nonneg = true;
            for (double v : w_sum) {
                tot_w += v;
                if (v < 0.0) all_nonneg = false;
            }
            if (!all_nonneg || !std::isfinite(tot_w) || tot_w <= 1e-30) return false;
            const double inv_tw = 1.0 / tot_w;
            for (double& v : w_sum) v *= inv_tw;
            a.kern = ConvKernel{};
            a.kern.weights = std::move(w_sum);
            a.kern.origin_idx = l_max;
            a.kern.area = 1.0;
            a.kern.raw_weight_sum = tot_w;
            a.kern.attenuation = 1.0;
            a.scale = tot_w;
            a.is_delta = false;
            a.is_zero = false;
            continue;
        }
        if (kstack.empty()) throw std::invalid_argument("RPN peak stack empty during convolution");
        ConvKernel k = build_kernel_for_op(op, x0_val, dx, rs, rp, true, shat_data, pre_kerns);
        if (std::abs(k.area - 1.0) > 1e-12) return false;
        RpnLinItem& top_it = kstack.back();
        if (k.raw_weight_sum == 0.0) {
            top_it.is_zero = true;
            top_it.scale = 0.0;
        } else if (!top_it.is_zero) {
            top_it.scale *= k.raw_weight_sum;
            if (top_it.is_delta) {
                top_it.kern = std::move(k);
                top_it.is_delta = false;
            } else {
                top_it.kern = compose_linear_kernels({top_it.kern, k}, dx);
            }
        }
    }
    if (kstack.size() != 1) return false;
    RpnLinItem& out_it = kstack.back();
    if (out_it.is_zero || out_it.scale == 0.0) {
        zero_out = true;
        scale_out = 0.0;
        if (can_use_cache) {
            RpnCacheEntry& ce = rpn_cache[cache_slot];
            ce.valid = true; ce.hash = cache_h; ce.dx_v = dx; ce.x0_v = key_x0; ce.rs_v = key_rs; ce.rp_v = key_rp;
            ce.ops_v = ops; ce.zero = true; ce.scale = 0.0; ce.kern = {};
        }
        return true;
    }
    if (out_it.is_delta) {
        k_out = make_delta_kernel(dx);
    } else {
        k_out = std::move(out_it.kern);
    }
    scale_out = out_it.scale;
    if (can_use_cache && k_out.weights.size() <= 16384) {
        RpnCacheEntry& ce = rpn_cache[cache_slot];
        ce.valid = true; ce.hash = cache_h; ce.dx_v = dx; ce.x0_v = key_x0; ce.rs_v = key_rs; ce.rp_v = key_rp;
        ce.ops_v = ops; ce.zero = false; ce.scale = scale_out; ce.kern = std::move(k_out);
        k_ptr_out = &ce.kern;
    } else {
        k_ptr_out = &k_out;
    }
    return true;
}

inline void exp_conv_finite_geom_vec(
    const double* src,
    std::size_t n_tot,
    double val,
    bool has_lim,
    double exp_lim,
    double dx,
    double* dst
) {
    if (val == 0.0) {
        std::copy(src, src + n_tot, dst);
        return;
    }
    const double lim = has_lim ? std::abs(exp_lim) : std::abs(val);
    if (lim <= 0.0 || dx <= 0.0) {
        std::copy(src, src + n_tot, dst);
        return;
    }
    const double lam_rate = std::abs(kLn0001) / std::abs(val);
    const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((lim + 0.5 * dx) / dx)));
    const double inv_lam_dx = 1.0 / (lam_rate * dx);
    const double t1_0 = std::min(lim, 0.5 * dx);
    const double w0 = (t1_0 > 0.0) ? ((-std::expm1(-lam_rate * t1_0)) * inv_lam_dx) : 0.0;
    const std::int64_t m_full = std::max<std::int64_t>(
        0,
        std::min<std::int64_t>(n_side, static_cast<std::int64_t>(std::floor((lim - 0.5 * dx) / dx)) - 1)
    );
    const double r = std::exp(-lam_rate * dx);
    const double c1 = std::exp(-lam_rate * (0.5 * dx)) * (-std::expm1(-lam_rate * dx)) * inv_lam_dx;
    const double r_m = (m_full >= 1) ? std::pow(r, static_cast<double>(m_full)) : 0.0;
    double w_tail[4] = {0.0, 0.0, 0.0, 0.0};
    const std::int64_t m_tail_cnt = std::min<std::int64_t>(4, std::max<std::int64_t>(0, n_side - m_full));
    for (std::int64_t ti = 0; ti < m_tail_cnt; ++ti) {
        const std::int64_t m = m_full + 1 + ti;
        const double u = static_cast<double>(m) * dx;
        const double t0 = std::max(0.0, u - 0.5 * dx);
        const double t1 = std::min(lim, u + 0.5 * dx);
        const double dt = t1 - t0;
        if (dt > 0.0) {
            w_tail[ti] = std::exp(-lam_rate * t0) * (-std::expm1(-lam_rate * dt)) * inv_lam_dx;
        }
    }
    if (m_full == 0 && w_tail[0] == 0.0 && w_tail[1] == 0.0 && w_tail[2] == 0.0 && w_tail[3] == 0.0) {
        for (std::size_t q = 0; q < n_tot; ++q) {
            dst[q] = w0 * src[q];
        }
        return;
    }
    const std::size_t max_tail_m = (m_tail_cnt > 0) ? static_cast<std::size_t>(m_full + m_tail_cnt) : static_cast<std::size_t>(m_full + 1);
    const std::size_t mf_u = static_cast<std::size_t>(m_full);
    if (val > 0.0) {
        double S = 0.0;
        const std::size_t q_b0 = std::min(n_tot, max_tail_m + 1);
        for (std::size_t q = 0; q < q_b0; ++q) {
            double acc = w0 * src[q];
            if (m_full >= 1) {
                const double s_prev = (q >= 1) ? src[q - 1] : 0.0;
                const double s_drop = (q > mf_u) ? (r_m * src[q - 1 - mf_u]) : 0.0;
                S = r * S + s_prev - s_drop;
                acc += c1 * S;
            }
            for (std::int64_t ti = 0; ti < m_tail_cnt; ++ti) {
                if (w_tail[ti] != 0.0) {
                    const std::size_t m = static_cast<std::size_t>(m_full + 1 + ti);
                    if (q >= m) acc += w_tail[ti] * src[q - m];
                }
            }
            dst[q] = acc;
        }
        if (m_full >= 1) {
            const double wt0 = w_tail[0], wt1 = w_tail[1], wt2 = w_tail[2], wt3 = w_tail[3];
            for (std::size_t q = q_b0; q < n_tot; ++q) {
                S = r * S + src[q - 1] - r_m * src[q - 1 - mf_u];
                double acc = w0 * src[q] + c1 * S;
                if (wt0 != 0.0) acc += wt0 * src[q - (mf_u + 1)];
                if (wt1 != 0.0) acc += wt1 * src[q - (mf_u + 2)];
                if (wt2 != 0.0) acc += wt2 * src[q - (mf_u + 3)];
                if (wt3 != 0.0) acc += wt3 * src[q - (mf_u + 4)];
                dst[q] = acc;
            }
        } else {
            const double wt0 = w_tail[0], wt1 = w_tail[1], wt2 = w_tail[2], wt3 = w_tail[3];
            for (std::size_t q = q_b0; q < n_tot; ++q) {
                double acc = w0 * src[q];
                if (wt0 != 0.0) acc += wt0 * src[q - 1];
                if (wt1 != 0.0) acc += wt1 * src[q - 2];
                if (wt2 != 0.0) acc += wt2 * src[q - 3];
                if (wt3 != 0.0) acc += wt3 * src[q - 4];
                dst[q] = acc;
            }
        }
    } else {
        double S = 0.0;
        const std::size_t q_hi_start = (n_tot > max_tail_m + 1) ? (n_tot - (max_tail_m + 1)) : 0;
        for (std::size_t q = n_tot; q-- > q_hi_start;) {
            double acc = w0 * src[q];
            if (m_full >= 1) {
                const double s_prev = (q + 1 < n_tot) ? src[q + 1] : 0.0;
                const double s_drop = (q + 1 + mf_u < n_tot) ? (r_m * src[q + 1 + mf_u]) : 0.0;
                S = r * S + s_prev - s_drop;
                acc += c1 * S;
            }
            for (std::int64_t ti = 0; ti < m_tail_cnt; ++ti) {
                if (w_tail[ti] != 0.0) {
                    const std::size_t m = static_cast<std::size_t>(m_full + 1 + ti);
                    if (q + m < n_tot) acc += w_tail[ti] * src[q + m];
                }
            }
            dst[q] = acc;
        }
        if (m_full >= 1) {
            const double wt0 = w_tail[0], wt1 = w_tail[1], wt2 = w_tail[2], wt3 = w_tail[3];
            for (std::size_t q = q_hi_start; q-- > 0;) {
                S = r * S + src[q + 1] - r_m * src[q + 1 + mf_u];
                double acc = w0 * src[q] + c1 * S;
                if (wt0 != 0.0) acc += wt0 * src[q + (mf_u + 1)];
                if (wt1 != 0.0) acc += wt1 * src[q + (mf_u + 2)];
                if (wt2 != 0.0) acc += wt2 * src[q + (mf_u + 3)];
                if (wt3 != 0.0) acc += wt3 * src[q + (mf_u + 4)];
                dst[q] = acc;
            }
        } else {
            const double wt0 = w_tail[0], wt1 = w_tail[1], wt2 = w_tail[2], wt3 = w_tail[3];
            for (std::size_t q = q_hi_start; q-- > 0;) {
                double acc = w0 * src[q];
                if (wt0 != 0.0) acc += wt0 * src[q + 1];
                if (wt1 != 0.0) acc += wt1 * src[q + 2];
                if (wt2 != 0.0) acc += wt2 * src[q + 3];
                if (wt3 != 0.0) acc += wt3 * src[q + 4];
                dst[q] = acc;
            }
        }
    }
}

inline bool try_exp_geom_rpn_meta(
    const std::vector<ConvOpDesc>& ops,
    double dx,
    double& scale_out,
    double& mean_out,
    double& sd_out,
    double& hw_out,
    double& hw_lo_out,
    double& hw_hi_out,
    std::size_t& pad_l_out,
    std::size_t& pad_r_out,
    bool& zero_out
) {
    zero_out = false;
    scale_out = 1.0;
    mean_out = 0.0;
    sd_out = 0.0;
    hw_out = 0.0;
    hw_lo_out = 0.0;
    hw_hi_out = 0.0;
    pad_l_out = 0;
    pad_r_out = 0;
    if (dx <= 0.0 || ops.empty()) return false;

    struct MomItem {
        double wsum = 1.0;
        double mean = 0.0;
        double var = 0.0;
        std::int64_t lo = 0;
        std::int64_t hi = 0;
    };
    MomItem st[32];
    std::size_t sp = 1;
    st[0] = MomItem{};
    std::size_t p_l = 0, p_r = 0;

    for (const auto& op : ops) {
        switch (op.kind) {
            case ConvOpKind::EXP_CONV_CONST: {
                const double val = op.f64[0];
                const bool has_lim = (op.i32[0] != 0);
                const double lim = has_lim ? std::abs(op.f64[1]) : std::abs(val);
                if (val == 0.0 || lim <= 0.0) continue;
                const double lam = std::abs(kLn0001) / std::abs(val);
                const std::int64_t n_side = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil((lim + 0.5 * dx) / dx)));
                const double rws = (-std::expm1(-lam * lim)) / (lam * dx);
                if (rws <= 0.0 || !std::isfinite(rws)) {
                    st[sp - 1].wsum = 0.0;
                    continue;
                }
                const double el = std::exp(-lam * lim);
                const double denom = 1.0 - el;
                const double mu_abs = (1.0 / lam) - (lim * el) / std::max(denom, 1e-30);
                const double ex2_abs = (2.0 / (lam * lam)) - ((lim * lim + 2.0 * lim / lam) * el) / std::max(denom, 1e-30);
                const double v_abs = std::max(0.0, ex2_abs - mu_abs * mu_abs);
                auto& top = st[sp - 1];
                top.wsum *= rws;
                if (val > 0.0) {
                    top.mean += mu_abs;
                    top.hi += n_side;
                    p_r += static_cast<std::size_t>(n_side);
                } else {
                    top.mean -= mu_abs;
                    top.lo -= n_side;
                    p_l += static_cast<std::size_t>(n_side);
                }
                top.var += v_abs;
                break;
            }
            case ConvOpKind::STACK_PUSH:
                if (sp == 0 || sp >= 32) return false;
                st[sp] = st[sp - 1];
                ++sp;
                break;
            case ConvOpKind::STACK_BRING_2ND:
                if (sp < 2) return false;
                std::swap(st[sp - 1], st[sp - 2]);
                break;
            case ConvOpKind::STACK_SCALE_TOP:
                if (sp == 0) return false;
                st[sp - 1].wsum *= op.f64[0];
                break;
            case ConvOpKind::STACK_ADD_POP: {
                if (sp < 2) return false;
                const MomItem b = st[sp - 1];
                --sp;
                MomItem& a = st[sp - 1];
                const double tot = a.wsum + b.wsum;
                if (std::abs(tot) > 1e-30) {
                    const double nm = (a.wsum * a.mean + b.wsum * b.mean) / tot;
                    const double e2 = (a.wsum * (a.var + a.mean * a.mean) + b.wsum * (b.var + b.mean * b.mean)) / tot;
                    a.mean = nm;
                    a.var = std::max(0.0, e2 - nm * nm);
                } else {
                    a.mean = 0.0;
                    a.var = 0.0;
                }
                a.wsum = tot;
                a.lo = std::min(a.lo, b.lo);
                a.hi = std::max(a.hi, b.hi);
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    const MomItem& res = st[0];
    scale_out = res.wsum;
    if (res.wsum == 0.0 || !std::isfinite(res.wsum)) {
        zero_out = true;
        return true;
    }
    mean_out = res.mean;
    sd_out = std::sqrt(std::max(0.0, res.var));
    hw_lo_out = static_cast<double>(std::max<std::int64_t>(0, -res.lo)) * dx;
    hw_hi_out = static_cast<double>(std::max<std::int64_t>(0, res.hi)) * dx;
    hw_out = std::max(hw_lo_out, hw_hi_out);
    pad_l_out = p_l;
    pad_r_out = p_r;
    return true;
}

inline void apply_exp_geom_rpn_exact(
    const std::vector<double>& in_arr,
    const std::vector<ConvOpDesc>& ops,
    double dx,
    double total_wsum,
    std::size_t pad_l,
    std::size_t pad_r,
    std::vector<double>& out_u
) {
    const std::size_t n_u = in_arr.size();
    const std::size_t n_tot = n_u + pad_l + pad_r;
    thread_local std::vector<std::vector<double>> tls_st;
    thread_local std::vector<double> tls_tmp;
    tls_tmp.resize(n_tot);

    if (tls_st.empty()) tls_st.emplace_back();
    std::size_t sp = 1;
    auto& base_v = tls_st[0];
    base_v.assign(n_tot, 0.0);
    std::copy(in_arr.begin(), in_arr.end(), base_v.begin() + static_cast<std::ptrdiff_t>(pad_l));

    double skipped_pow2 = 1.0;
    const std::size_t n_ops_eg = ops.size();
    for (std::size_t oi = 0; oi < n_ops_eg; ++oi) {
        if (
            sp == 1
            && oi + 2 < n_ops_eg
            && ops[oi].kind == ConvOpKind::STACK_PUSH
            && ops[oi + 1].kind == ConvOpKind::STACK_BRING_2ND
            && ops[oi + 2].kind == ConvOpKind::STACK_ADD_POP
        ) {
            skipped_pow2 *= 2.0;
            oi += 2;
            continue;
        }
        const auto& op = ops[oi];
        switch (op.kind) {
            case ConvOpKind::EXP_CONV_CONST: {
                exp_conv_finite_geom_vec(tls_st[sp - 1].data(), n_tot, op.f64[0], op.i32[0] != 0, op.f64[1], dx, tls_tmp.data());
                tls_st[sp - 1].swap(tls_tmp);
                break;
            }
            case ConvOpKind::STACK_PUSH:
                if (sp >= tls_st.size()) tls_st.emplace_back();
                tls_st[sp] = tls_st[sp - 1];
                ++sp;
                break;
            case ConvOpKind::STACK_BRING_2ND:
                tls_st[sp - 1].swap(tls_st[sp - 2]);
                break;
            case ConvOpKind::STACK_SCALE_TOP: {
                const double fac = op.f64[0];
                double* p = tls_st[sp - 1].data();
                for (std::size_t q = 0; q < n_tot; ++q) p[q] *= fac;
                break;
            }
            case ConvOpKind::STACK_ADD_POP: {
                const double* b = tls_st[sp - 1].data();
                double* a = tls_st[sp - 2].data();
                for (std::size_t q = 0; q < n_tot; ++q) a[q] += b[q];
                --sp;
                break;
            }
            default:
                break;
        }
    }
    out_u.resize(n_u);
    const double eff_wsum = total_wsum / skipped_pow2;
    const double inv_w = (std::abs(eff_wsum) > 1e-30) ? (1.0 / eff_wsum) : 1.0;
    const double* res_p = tls_st[sp - 1].data() + pad_l;
    for (std::size_t q = 0; q < n_u; ++q) {
        out_u[q] = res_p[q] * inv_w;
    }
}

inline void convolve_peak_pipeline_impl(
    const double* x_out, std::size_t n_out,
    const double* y_init_opt,
    const std::vector<ConvOpDesc>& ops_in,
    double x0_val,
    double peak_calc_step,
    double rs,
    double rp,
    const PeakTypeData& pt,
    double comp_lor_fwhm,
    double comp_gauss_fwhm,
    double lh_ratio,
    bool normalize_output,
    double target_area,
    bool has_ymin,
    double ymin_on_ymax,
    bool has_ymin_ref,
    double ymin_ref_peak_max,
    const std::vector<EmLineInput>& em_lines,
    const double* shat_data,
    const PrecomputedKernelView* pre_kerns,
    bool enable_sub_circle_opt,
    std::vector<double>& out_res,
    bool allow_core_tail = false,
    const CoreTailBounds* cb_in = nullptr,
    CoreTailBounds* cb_out = nullptr
) {
    out_res.assign(n_out, 0.0);
    if (n_out == 0) return;

    double dx = 0.01;
    if (peak_calc_step > 0.0) {
        dx = peak_calc_step;
    } else if (n_out >= 2) {
        dx = std::abs(x_out[1] - x_out[0]);
    }

    bool has_stack_ops = false;
    for (const auto& op : ops_in) {
        if (op.kind >= ConvOpKind::STACK_PUSH && op.kind <= ConvOpKind::STACK_SET_AREA) {
            has_stack_ops = true;
            break;
        }
    }

    struct PipeTLS {
        std::vector<double> tmp_buf;
        std::vector<double> result_u;
        std::vector<double> u_grid;
        std::vector<double> raw_sum;
        std::vector<double> pu_sub_buf;
        std::vector<double> conv_sub_buf;
        std::vector<double> res_u;
        std::vector<double> cbuf;
        std::vector<double> tail_pts;
        std::vector<double> tail_vals;
        std::vector<double> tail_panel_vals;
        std::vector<double> tail_panel_wts;
        std::vector<double> raw_sub;
        std::vector<double> conv_sum;
        std::vector<double> clipped;
        std::vector<double> w_pu;
        std::vector<double> part_wts;
        std::vector<std::vector<double>> part_bufs;
        std::vector<ConvOpDesc> ops;
        std::vector<ConvOpDesc> hat_ops;
        std::vector<ConvOpDesc> other_ops;
        std::vector<ConvOpDesc> instr_ops;
        std::vector<ConvOpDesc> pref_ops;
        std::vector<ConvOpDesc> sample_ops_base;
        std::vector<ConvKernel> kerns;
        std::vector<ConvKernel> pref_kerns;
        std::vector<ConvKernel> pair_k;
    };
    thread_local PipeTLS tls;

    // Sub-grid CirclesConvOp shift optimization (simulator.py:6191-6230)
    // and sub-resolution HatConvOp skip (|span| <= 1e-6 * dx)
    double sub_circle_shift = 0.0;
    std::vector<ConvOpDesc>& ops = tls.ops;
    ops.clear();
    if (y_init_opt == nullptr && !has_stack_ops) {
        ops.reserve(ops_in.size());
        for (const auto& op : ops_in) {
            if (op.kind == ConvOpKind::HAT && std::abs(op.f64[0]) <= 1e-6 * dx) {
                continue;
            }
            if (enable_sub_circle_opt && op.kind == ConvOpKind::CIRCLES_CONV) {
                const double v = op.f64[0];
                if (std::abs(v) > 0.0 && std::abs(v) <= 0.55 * dx) {
                    sub_circle_shift += v / 3.0;
                    continue;
                }
            }
            ops.push_back(op);
        }
    } else {
        ops.assign(ops_in.begin(), ops_in.end());
    }

    bool has_rpn_pre = false;
    bool has_rpn_exp_iir = false;
    bool has_rpn_exp_geom = false;
    ConvKernel rpn_pre_k;
    const ConvKernel* rpn_pre_k_ptr = nullptr;
    double rpn_pre_scale = 1.0;
    double eg_m1 = 0.0, eg_sd = 0.0, eg_hw = 0.0, eg_hw_lo = 0.0, eg_hw_hi = 0.0;
    std::size_t eg_pad_l = 0, eg_pad_r = 0;
    if (has_stack_ops && y_init_opt == nullptr && !ops.empty() && !(has_ymin && ymin_on_ymax > 0.0)) {
        bool rpn_zero = false;
        if (try_exp_geom_rpn_meta(ops, dx, rpn_pre_scale, eg_m1, eg_sd, eg_hw, eg_hw_lo, eg_hw_hi, eg_pad_l, eg_pad_r, rpn_zero)) {
            if (rpn_zero || rpn_pre_scale == 0.0) return;
            has_rpn_exp_geom = true;
            has_stack_ops = false;
        } else if (try_compose_rpn_linear_kernel(ops, x0_val, dx, rs, rp, shat_data, pre_kerns, rpn_pre_k, rpn_pre_k_ptr, rpn_pre_scale, rpn_zero)) {
            if (rpn_zero || rpn_pre_scale == 0.0) return;
            if (rpn_pre_k_ptr != nullptr && rpn_pre_k_ptr != &rpn_pre_k) {
                rpn_pre_k = *rpn_pre_k_ptr;
                rpn_pre_k_ptr = &rpn_pre_k;
            }
            has_rpn_pre = true;
            has_stack_ops = false;
        }
    }

    bool all_linear = (y_init_opt == nullptr) && (!ops.empty() || !pt.numerical_area) && !has_stack_ops;
    if (!has_rpn_pre && !has_rpn_exp_iir && !has_rpn_exp_geom && pre_kerns != nullptr) {
        for (const auto& op : ops) {
            if (op.kind == ConvOpKind::PRECOMPUTED_KERNEL) {
                const std::size_t idx = static_cast<std::size_t>(op.i32[0]);
                if (idx < pre_kerns->n_pre && (pre_kerns->offsets[idx + 1] - pre_kerns->offsets[idx]) > 16384) {
                    all_linear = false;
                    break;
                }
            }
        }
    }

    double x_out_min = x_out[0], x_out_max = x_out[0];
    for (std::size_t i = 1; i < n_out; ++i) {
        x_out_min = std::min(x_out_min, x_out[i]);
        x_out_max = std::max(x_out_max, x_out[i]);
    }

    std::vector<double>& tmp_buf = tls.tmp_buf;
    std::vector<double>& result_u = tls.result_u;
    std::vector<double>& u_grid = tls.u_grid;
    tmp_buf.clear();
    result_u.clear();
    u_grid.clear();

    if (all_linear) {
        bool need_sub_hat = false;
        std::vector<ConvOpDesc>& hat_ops = tls.hat_ops;
        std::vector<ConvOpDesc>& other_ops = tls.other_ops;
        std::vector<ConvOpDesc>& instr_ops = tls.instr_ops;
        std::vector<ConvOpDesc>& sample_ops_base = tls.sample_ops_base;
        hat_ops.clear();
        other_ops.clear();
        instr_ops.clear();
        sample_ops_base.clear();
        const std::vector<ConvOpDesc>* ops_for_extra_ptr = &ops;
        if (has_rpn_pre || has_rpn_exp_iir || has_rpn_exp_geom) {
            ops_for_extra_ptr = &hat_ops;  // empty: all RPN ops are already composed into rpn_pre_k / exp_geom
        } else {
            if (dx > 0.005) {
                for (const auto& op : ops) {
                    if (op.kind == ConvOpKind::HAT && std::abs(op.f64[0]) > 0.0) {
                        need_sub_hat = true;
                        break;
                    }
                }
            }
            if (need_sub_hat) {
                for (const auto& op : ops) {
                    if (op.kind == ConvOpKind::HAT) hat_ops.push_back(op);
                    else other_ops.push_back(op);
                }
                for (const auto& op : other_ops) {
                    if (op.kind == ConvOpKind::GAUSS || op.kind == ConvOpKind::LOR) sample_ops_base.push_back(op);
                    else instr_ops.push_back(op);
                }
                ops_for_extra_ptr = &other_ops;
            } else {
                for (const auto& op : ops) {
                    if (op.kind == ConvOpKind::GAUSS || op.kind == ConvOpKind::LOR) sample_ops_base.push_back(op);
                    else instr_ops.push_back(op);
                }
            }
        }

        auto compose_ops_ptr = [&](const std::vector<ConvOpDesc>& kops, double step_dx, bool& zero_sig, ConvKernel& owned_out) -> const ConvKernel* {
            zero_sig = false;
            if (kops.empty()) return nullptr;
            auto ops_equal = [](const ConvOpDesc& a, const ConvOpDesc& b) noexcept -> bool {
                if (a.kind != b.kind) return false;
                for (int c = 0; c < 8; ++c) {
                    if (a.f64[c] != b.f64[c]) return false;
                }
                for (int c = 0; c < 4; ++c) {
                    if (a.i32[c] != b.i32[c]) return false;
                }
                return true;
            };
            bool x0_indep = true;
            for (const auto& op : kops) {
                if (op.kind == ConvOpKind::AXIAL_CONV || op.kind == ConvOpKind::CAPILLARY
                    || op.kind == ConvOpKind::LPSD || op.kind == ConvOpKind::PRECOMPUTED_KERNEL
                    || op.kind == ConvOpKind::STACKED_HATS) {
                    x0_indep = false;
                    break;
                }
            }
            auto hash_ops_with_indep = [&](std::size_t count, bool is_indep) noexcept -> std::uint64_t {
                std::uint64_t h = is_indep ? 0x123456789abcdef0ULL : dbl_to_key_bits(x0_val);
                const std::uint64_t sdx_b = dbl_to_key_bits(step_dx);
                h ^= (sdx_b * 0x9e3779b97f4a7c15ULL) ^ (sdx_b >> 32);
                h ^= dbl_to_key_bits(rs) * 0xbf58476d1ce4e5b9ULL;
                h ^= dbl_to_key_bits(rp) * 0x94d049bb133111ebULL;
                for (std::size_t idx = 0; idx < count; ++idx) {
                    h ^= static_cast<std::uint64_t>(kops[idx].kind) * 0x517cc1b727220a95ULL;
                    for (int c = 0; c < 8; ++c) h = (h << 7) ^ (h >> 57) ^ dbl_to_key_bits(kops[idx].f64[c]);
                    for (int c = 0; c < 4; ++c) h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(kops[idx].i32[c]));
                }
                return h;
            };
            auto hash_ops = [&](std::size_t count) noexcept -> std::uint64_t {
                return hash_ops_with_indep(count, x0_indep);
            };

            bool can_cache_full = !(kops.size() == 1 && kops[0].kind == ConvOpKind::PRECOMPUTED_KERNEL);
            int pre_op_pos = -1;
            int pre_count = 0;
            for (std::size_t idx = 0; idx < kops.size(); ++idx) {
                if (kops[idx].kind == ConvOpKind::STACKED_HATS) {
                    can_cache_full = false;
                    break;
                }
                if (kops[idx].kind == ConvOpKind::PRECOMPUTED_KERNEL) {
                    pre_op_pos = static_cast<int>(idx);
                    ++pre_count;
                    if (pre_count > 1 || pre_kerns == nullptr) {
                        can_cache_full = false;
                        break;
                    }
                }
            }
            const double* cur_pk_w = nullptr;
            std::size_t cur_pk_len = 0;
            double cur_pk_orig = 0.0, cur_pk_rsum = 0.0, cur_pk_att = 0.0;
            std::uint64_t cur_pk_hash = 0;
            if (can_cache_full && pre_op_pos >= 0) {
                const std::int32_t pk_id = kops[static_cast<std::size_t>(pre_op_pos)].i32[0];
                if (pk_id < 0 || static_cast<std::size_t>(pk_id) >= pre_kerns->n_pre) {
                    can_cache_full = false;
                } else {
                    const std::int64_t s0 = pre_kerns->offsets[pk_id];
                    const std::int64_t s1 = pre_kerns->offsets[pk_id + 1];
                    if (s0 < 0 || s1 <= s0) {
                        can_cache_full = false;
                    } else {
                        cur_pk_len = static_cast<std::size_t>(s1 - s0);
                        if (cur_pk_len > 16384) {
                            can_cache_full = false;
                        } else {
                            cur_pk_w = pre_kerns->weights + s0;
                            const double* mp = pre_kerns->meta + static_cast<std::size_t>(pk_id) * 3;
                            cur_pk_orig = mp[0];
                            cur_pk_rsum = mp[1];
                            cur_pk_att = mp[2];
                            cur_pk_hash = static_cast<std::uint64_t>(cur_pk_len) * 0x9e3779b97f4a7c15ULL;
                            cur_pk_hash ^= dbl_to_key_bits(cur_pk_orig) * 0xbf58476d1ce4e5b9ULL;
                            cur_pk_hash ^= dbl_to_key_bits(cur_pk_rsum) * 0x94d049bb133111ebULL;
                            cur_pk_hash ^= dbl_to_key_bits(cur_pk_att) * 0x517cc1b727220a95ULL;
                            const std::size_t pk_step = std::max<std::size_t>(1, cur_pk_len / 16);
                            for (std::size_t wi = 0; wi < cur_pk_len; wi += pk_step) {
                                cur_pk_hash = (cur_pk_hash << 7) ^ (cur_pk_hash >> 57) ^ dbl_to_key_bits(cur_pk_w[wi]);
                            }
                            cur_pk_hash ^= dbl_to_key_bits(cur_pk_w[cur_pk_len - 1]);
                        }
                    }
                }
            }
            struct FullEntry {
                bool valid = false;
                std::uint64_t hash = 0;
                double x0_v = 0.0;
                double dx_v = 0.0;
                double rs_v = 0.0;
                double rp_v = 0.0;
                std::vector<ConvOpDesc> ops;
                bool has_pk = false;
                double pk_orig = 0.0;
                double pk_rsum = 0.0;
                double pk_att = 0.0;
                std::vector<double> pk_weights;
                bool zero_sig = false;
                ConvKernel kern;
            };
            thread_local std::vector<FullEntry> full_ring(2048);
            thread_local std::uint64_t tls_full_gen = 0;
            const std::uint64_t cur_full_gen = g_physics_cache_gen.load(std::memory_order_relaxed);
            if (tls_full_gen != cur_full_gen) {
                std::fill(full_ring.begin(), full_ring.end(), FullEntry{});
                tls_full_gen = cur_full_gen;
            }

            std::uint64_t h_full = 0;
            if (can_cache_full) {
                h_full = hash_ops(kops.size());
                if (pre_op_pos >= 0) {
                    // Undo pk_id in hash and mix actual kernel hash so identical kernels share slots
                    h_full ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(kops[static_cast<std::size_t>(pre_op_pos)].i32[0]));
                    h_full ^= cur_pk_hash;
                }
                const std::size_t slot = static_cast<std::size_t>(h_full) & 2047;
                const FullEntry& fe = full_ring[slot];
                if (fe.valid && fe.hash == h_full && (x0_indep || fe.x0_v == x0_val) && fe.dx_v == step_dx
                    && fe.rs_v == rs && fe.rp_v == rp && fe.ops.size() == kops.size()
                    && fe.has_pk == (pre_op_pos >= 0)) {
                    bool eq = true;
                    for (std::size_t idx = 0; idx < kops.size(); ++idx) {
                        if (static_cast<int>(idx) == pre_op_pos) {
                            if (fe.ops[idx].kind != kops[idx].kind) { eq = false; break; }
                            continue;
                        }
                        if (!ops_equal(fe.ops[idx], kops[idx])) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq && pre_op_pos >= 0) {
                        eq = (fe.pk_weights.size() == cur_pk_len && fe.pk_orig == cur_pk_orig
                            && fe.pk_rsum == cur_pk_rsum && fe.pk_att == cur_pk_att
                            && std::equal(cur_pk_w, cur_pk_w + cur_pk_len, fe.pk_weights.data()));
                    }
                    if (eq) {
                        if (fe.zero_sig) {
                            zero_sig = true;
                            return nullptr;
                        }
                        return &fe.kern;
                    }
                }
            }

            auto store_full = [&](bool z_flag, ConvKernel&& k_out) -> const ConvKernel* {
                if (!can_cache_full || (!z_flag && k_out.weights.size() > 16384)) {
                    if (z_flag) return nullptr;
                    owned_out = std::move(k_out);
                    return &owned_out;
                }
                FullEntry& dst = full_ring[static_cast<std::size_t>(h_full) & 2047];
                dst.valid = true;
                dst.hash = h_full;
                dst.x0_v = x0_val;
                dst.dx_v = step_dx;
                dst.rs_v = rs;
                dst.rp_v = rp;
                dst.ops = kops;
                dst.has_pk = (pre_op_pos >= 0);
                if (pre_op_pos >= 0) {
                    dst.pk_orig = cur_pk_orig;
                    dst.pk_rsum = cur_pk_rsum;
                    dst.pk_att = cur_pk_att;
                    dst.pk_weights.assign(cur_pk_w, cur_pk_w + cur_pk_len);
                } else {
                    dst.pk_weights.clear();
                }
                dst.zero_sig = z_flag;
                if (z_flag) {
                    dst.kern = ConvKernel{};
                    return nullptr;
                }
                dst.kern = std::move(k_out);
                return &dst.kern;
            };

            if (kops.size() >= 2) {
                bool can_cache_pref = true;
                for (std::size_t idx = 0; idx + 1 < kops.size(); ++idx) {
                    if (kops[idx].kind == ConvOpKind::PRECOMPUTED_KERNEL || kops[idx].kind == ConvOpKind::STACKED_HATS) {
                        can_cache_pref = false;
                        break;
                    }
                }
                if (can_cache_pref) {
                    struct PrefEntry {
                        bool valid = false;
                        std::uint64_t hash = 0;
                        double x0_v = 0.0;
                        double dx_v = 0.0;
                        double rs_v = 0.0;
                        double rp_v = 0.0;
                        std::vector<ConvOpDesc> ops_pref;
                        bool zero_pref = false;
                        ConvKernel kern;
                    };
                    thread_local std::vector<PrefEntry> pref_table;
                    if (pref_table.empty()) pref_table.resize(2048);
                    const std::size_t npref = kops.size() - 1;
                    bool pref_x0_indep = true;
                    for (std::size_t idx = 0; idx < npref; ++idx) {
                        if (kops[idx].kind == ConvOpKind::AXIAL_CONV || kops[idx].kind == ConvOpKind::CAPILLARY
                            || kops[idx].kind == ConvOpKind::LPSD || kops[idx].kind == ConvOpKind::PRECOMPUTED_KERNEL
                            || kops[idx].kind == ConvOpKind::STACKED_HATS) {
                            pref_x0_indep = false;
                            break;
                        }
                    }
                    const std::uint64_t h = hash_ops_with_indep(npref, pref_x0_indep);
                    PrefEntry& pe = pref_table[h & 2047];
                    bool found = false;
                    bool zero_pref = false;
                    ConvKernel k_pref;
                    if (pe.valid && pe.hash == h && (pref_x0_indep || pe.x0_v == x0_val) && pe.dx_v == step_dx
                        && pe.rs_v == rs && pe.rp_v == rp && pe.ops_pref.size() == npref) {
                        bool eq = true;
                        for (std::size_t idx = 0; idx < npref; ++idx) {
                            if (!ops_equal(pe.ops_pref[idx], kops[idx])) {
                                eq = false;
                                break;
                            }
                        }
                        if (eq) {
                            found = true;
                            zero_pref = pe.zero_pref;
                            k_pref = pe.kern;
                        }
                    }
                    if (!found) {
                        bool allow_wide_pref = true;
                        for (std::size_t idx = 0; idx < npref; ++idx) {
                            if (kops[idx].kind == ConvOpKind::LPSD || kops[idx].kind == ConvOpKind::CAPILLARY) {
                                allow_wide_pref = false;
                                break;
                            }
                        }
                        std::vector<ConvKernel>& pref_kerns = tls.pref_kerns;
                        pref_kerns.clear();
                        pref_kerns.reserve(npref);
                        for (std::size_t idx = 0; idx < npref; ++idx) {
                            ConvKernel kp = build_kernel_for_op(kops[idx], x0_val, step_dx, rs, rp, false, shat_data, pre_kerns);
                            if (kp.raw_weight_sum == 0.0) {
                                zero_pref = true;
                                break;
                            }
                            pref_kerns.push_back(std::move(kp));
                        }
                        if (!zero_pref) {
                            k_pref = compose_linear_kernels(pref_kerns, step_dx, allow_wide_pref);
                        }
                        if (zero_pref || k_pref.weights.size() <= 16384) {
                            pe.valid = true;
                            pe.hash = h;
                            pe.x0_v = x0_val;
                            pe.dx_v = step_dx;
                            pe.rs_v = rs;
                            pe.rp_v = rp;
                            pe.ops_pref.assign(kops.begin(), kops.begin() + static_cast<std::ptrdiff_t>(npref));
                            pe.zero_pref = zero_pref;
                            pe.kern = k_pref;
                        }
                    }
                    if (zero_pref) {
                        zero_sig = true;
                        return store_full(true, {});
                    }
                    const ConvOpDesc& last_op = kops.back();
                    if (last_op.kind == ConvOpKind::EXP_CONV_CONST && last_op.i32[0] == 0
                        && std::abs(last_op.f64[0]) <= 0.5 * step_dx) {
                        return store_full(false, std::move(k_pref));
                    }
                    ConvKernel k_last = build_kernel_for_op(last_op, x0_val, step_dx, rs, rp, false, shat_data, pre_kerns);
                    if (k_last.raw_weight_sum == 0.0) {
                        zero_sig = true;
                        return store_full(true, {});
                    }
                    if (k_last.weights.size() == 1 && k_last.origin_idx == 0 && k_last.weights[0] == 1.0 && std::abs(k_last.area - 1.0) <= 1e-15) {
                        return store_full(false, std::move(k_pref));
                    }
                    bool allow_wide_all = true;
                    for (const auto& op_w : kops) {
                        if (op_w.kind == ConvOpKind::LPSD || op_w.kind == ConvOpKind::CAPILLARY) {
                            allow_wide_all = false;
                            break;
                        }
                    }
                    std::vector<ConvKernel>& pair_k = tls.pair_k;
                    pair_k.clear();
                    pair_k.reserve(2);
                    pair_k.push_back(std::move(k_pref));
                    pair_k.push_back(std::move(k_last));
                    ConvKernel k_res = compose_linear_kernels(pair_k, step_dx, allow_wide_all);
                    return store_full(false, std::move(k_res));
                }
            }
            bool allow_wide_full = true;
            for (const auto& op_w : kops) {
                if (op_w.kind == ConvOpKind::LPSD || op_w.kind == ConvOpKind::CAPILLARY) {
                    allow_wide_full = false;
                    break;
                }
            }
            std::vector<ConvKernel>& kerns = tls.kerns;
            kerns.clear();
            kerns.reserve(kops.size());
            for (const auto& op : kops) {
                ConvKernel k = build_kernel_for_op(op, x0_val, step_dx, rs, rp, false, shat_data, pre_kerns);
                if (k.raw_weight_sum == 0.0) {
                    zero_sig = true;
                    return store_full(true, {});
                }
                kerns.push_back(std::move(k));
            }
            ConvKernel k_res = compose_linear_kernels(kerns, step_dx, allow_wide_full);
            return store_full(false, std::move(k_res));
        };
        auto compose_ops = [&](const std::vector<ConvOpDesc>& kops, double step_dx, bool& zero_sig) -> std::pair<bool, ConvKernel> {
            ConvKernel tmp_k;
            const ConvKernel* kp = compose_ops_ptr(kops, step_dx, zero_sig, tmp_k);
            if (kp == nullptr) return {false, {}};
            if (kp == &tmp_k) return {true, std::move(tmp_k)};
            return {true, *kp};
        };

        bool zero_sig = false;
        bool has_k_instr = has_rpn_pre;
        ConvKernel k_instr_owned;
        const ConvKernel* k_instr_ptr = has_rpn_pre ? rpn_pre_k_ptr : nullptr;
        bool split_pre_kern = false;
        const ConvKernel* k_pref_split_ptr = nullptr;
        ConvKernel k_pref_split_owned;
        const double* split_pre_w = nullptr;
        std::size_t split_pre_nw = 0;
        std::int64_t split_pre_orig = 0;
        double split_pre_area = 1.0;
        std::uint32_t split_pre_id = 0;
        if (!has_rpn_pre && !has_rpn_exp_iir && !has_rpn_exp_geom) {
            if (
                !allow_core_tail
                && instr_ops.size() >= 2
                && instr_ops.back().kind == ConvOpKind::PRECOMPUTED_KERNEL
                && pre_kerns != nullptr
            ) {
                const std::int32_t pk_id_i = instr_ops.back().i32[0];
                const std::size_t pk_id_u = static_cast<std::size_t>(pk_id_i);
                if (pk_id_i >= 0 && pk_id_u < pre_kerns->n_pre) {
                    const std::int64_t s0 = pre_kerns->offsets[pk_id_u];
                    const std::int64_t s1 = pre_kerns->offsets[pk_id_u + 1];
                    const double* mp = pre_kerns->meta + pk_id_u * 3;
                    if (s0 >= 0 && s1 > s0) {
                        if (mp[2] == 0.0) return;
                        bool pref_zero = false;
                        std::vector<ConvOpDesc>& pref_ops = tls.pref_ops;
                        pref_ops.assign(instr_ops.begin(), instr_ops.end() - 1);
                        k_pref_split_ptr = compose_ops_ptr(pref_ops, dx, pref_zero, k_pref_split_owned);
                        if (pref_zero) return;
                        if (k_pref_split_ptr != nullptr) {
                            split_pre_kern = true;
                            has_k_instr = true;
                            split_pre_w = pre_kerns->weights + s0;
                            split_pre_nw = static_cast<std::size_t>(s1 - s0);
                            split_pre_orig = static_cast<std::int64_t>(std::llround(mp[0]));
                            split_pre_area = mp[1];
                            split_pre_id = static_cast<std::uint32_t>(pk_id_i);
                        }
                    }
                }
            }
            if (!split_pre_kern) {
                k_instr_ptr = compose_ops_ptr(instr_ops, dx, zero_sig, k_instr_owned);
                has_k_instr = (k_instr_ptr != nullptr);
                if (zero_sig) return;
            }
        }

        double op_hw = 0.0;
        for (const auto& op : ops) op_hw += estimate_op_half_width(op, x0_val, rs, dx);
        double pad_deg = op_hw;
        if ((normalize_output || (has_ymin && ymin_on_ymax > 0.0)) && (pt.kind == PeakKind::FP || pt.kind == PeakKind::PV)) {
            const double lor_w = (pt.kind == PeakKind::FP)
                ? std::abs(comp_lor_fwhm + pt.lor_fwhm)
                : (std::abs(pt.lor_fwhm) + std::abs(pt.p[0]));
            if (lor_w > 0.0) {
                pad_deg = std::max(pad_deg, (x0_val > 180.0 || lor_w > 5.0) ? std::min(25.0 * lor_w, 5000.0 * dx) : std::min(25.0 * lor_w, 20.0));
            }
        }
        double span_lo = std::min(x_out_min, x0_val - 2.0);
        double span_hi = std::max(x_out_max, x0_val + 2.0);
        for (const auto& el : em_lines) {
            span_lo = std::min(span_lo, el.x0 - 2.0);
            span_hi = std::max(span_hi, el.x0 + 2.0);
        }
        span_lo -= pad_deg;
        span_hi += pad_deg;
        const std::int64_t n_lo_full = static_cast<std::int64_t>(std::ceil((x0_val - span_lo) / dx));
        const std::int64_t n_hi_full = static_cast<std::int64_t>(std::ceil((span_hi - x0_val) / dx));
        std::int64_t n_lo = n_lo_full;
        std::int64_t n_hi = n_hi_full;
        if (pt.kind == PeakKind::SPV || pt.kind == PeakKind::SPVII || pt.kind == PeakKind::PVII) {
            op_hw += 6.0 * (std::abs(pt.gauss_fwhm) + std::abs(pt.lor_fwhm));
        }
        const bool no_conv_ops = (
            ops.empty()
            && !need_sub_hat
            && !has_rpn_pre
            && !has_rpn_exp_iir
            && !has_rpn_exp_geom
            && !has_k_instr
            && sample_ops_base.empty()
        );
        const bool can_trim_tail = (
            !need_sub_hat
            && !has_rpn_pre
            && !pt.numerical_area
            && !(normalize_output && has_ymin && ymin_on_ymax > 0.0)
        );
        double k_instr_m1 = 0.0, k_instr_sd = 0.0, k_instr_hw = 0.0;
        if (has_rpn_exp_geom) {
            k_instr_m1 = eg_m1;
            k_instr_sd = eg_sd;
            k_instr_hw = eg_hw;
        } else if (allow_core_tail && has_k_instr && k_instr_ptr != nullptr && !k_instr_ptr->weights.empty()) {
            const ConvKernel& k_instr = *k_instr_ptr;
            double k_wsum = 0.0;
            for (double w : k_instr.weights) k_wsum += w;
            const double inv_ks = (std::abs(k_wsum) > 1e-30) ? (1.0 / k_wsum) : 0.0;
            for (std::size_t q = 0; q < k_instr.weights.size(); ++q) {
                const double u = static_cast<double>(static_cast<std::int64_t>(q) - k_instr.origin_idx) * dx;
                k_instr_m1 += u * k_instr.weights[q] * inv_ks;
                k_instr_hw = std::max(k_instr_hw, std::abs(u));
            }
            double m2_c = 0.0;
            for (std::size_t q = 0; q < k_instr.weights.size(); ++q) {
                const double u = static_cast<double>(static_cast<std::int64_t>(q) - k_instr.origin_idx) * dx - k_instr_m1;
                m2_c += u * u * k_instr.weights[q] * inv_ks;
            }
            k_instr_sd = std::sqrt(std::max(0.0, m2_c));
        }
        const double h_eff_c = (pt.kind == PeakKind::FP)
            ? (std::abs(comp_lor_fwhm + pt.lor_fwhm) + std::hypot(comp_gauss_fwhm, pt.gauss_fwhm))
            : (std::abs(pt.p[0] * lh_ratio) + std::abs(pt.lor_fwhm) + std::abs(pt.gauss_fwhm));
        double em_span_c = 0.0;
        for (const auto& el : em_lines) em_span_c = std::max(em_span_c, std::abs(el.x0 - x0_val));
        const double k_span_c = (has_k_instr && k_instr_ptr != nullptr) ? (static_cast<double>(k_instr_ptr->weights.size()) * dx) : 0.0;
        const double core_hw_c = std::max({0.85, 7.5 * h_eff_c, 2.25 * k_span_c}) + em_span_c;
        bool has_circles_instr = has_rpn_pre;
        bool has_pre_op = split_pre_kern;
        for (const auto& op : instr_ops) {
            if (op.kind == ConvOpKind::PRECOMPUTED_KERNEL) {
                has_pre_op = true;
            } else if (op.kind == ConvOpKind::CIRCLES_CONV || op.kind == ConvOpKind::AXIAL_CONV) {
                has_circles_instr = true;
            }
        }
        const double core_lo_c = has_rpn_exp_geom
            ? std::max({0.85, 10.0 * h_eff_c + em_span_c, eg_hw_lo + 8.0 * h_eff_c + em_span_c})
            : core_hw_c;
        const double core_hi_c = has_rpn_exp_geom
            ? std::max({0.85, 10.0 * h_eff_c + em_span_c, eg_hw_hi + 8.0 * h_eff_c + em_span_c})
            : core_hw_c;
        bool core_tail_active = (
            allow_core_tail
            && !has_pre_op
            && can_trim_tail
            && !has_rpn_exp_geom
            && x0_val <= 180.0
            && has_circles_instr
            && has_k_instr
            && sample_ops_base.empty()
            && sub_circle_shift == 0.0
            && n_out >= 32
            && x_out[n_out - 1] >= x_out[0]
            && (n_lo_full + n_hi_full + 1) >= 900
            && (pt.kind == PeakKind::PV || pt.kind == PeakKind::FP)
            && (pt.kind == PeakKind::FP || !(has_ymin && ymin_on_ymax > 0.0))
            && k_span_c <= 0.45 * core_hw_c
        );
        if (core_tail_active) {
            for (const auto& op : *ops_for_extra_ptr) {
                if (op.kind == ConvOpKind::CAPILLARY || op.kind == ConvOpKind::LPSD) {
                    core_tail_active = false;
                    break;
                }
            }
        }
        double trim_tail_area = 0.0;
        bool trimmed_outer = false;
        bool used_locked_bounds = false;
        tls.tail_panel_vals.clear();
        tls.tail_panel_wts.clear();
        if (cb_in != nullptr && !cb_in->active) {
            core_tail_active = false;
        }
        if (can_trim_tail) {
            if (cb_in != nullptr && cb_in->active && core_tail_active && cb_in->n_lo_in >= 0 && cb_in->n_hi_in >= 0) {
                const std::int64_t n_lo_in = std::min(n_lo_full, cb_in->n_lo_in);
                const std::int64_t n_hi_in = std::min(n_hi_full, cb_in->n_hi_in);
                if ((n_lo_full - n_lo_in) > 32 || (n_hi_full - n_hi_in) > 32) {
                    n_lo = n_lo_in;
                    n_hi = n_hi_in;
                    trimmed_outer = true;
                    used_locked_bounds = true;
                } else {
                    core_tail_active = false;
                }
            } else {
                double op_hw_lo = (has_rpn_pre || has_rpn_exp_iir || has_rpn_exp_geom)
                    ? (has_rpn_exp_geom ? static_cast<double>(eg_pad_r) * dx : 0.0)
                    : op_hw;
                double op_hw_hi = (has_rpn_pre || has_rpn_exp_iir || has_rpn_exp_geom)
                    ? (has_rpn_exp_geom ? static_cast<double>(eg_pad_l) * dx : 0.0)
                    : op_hw;
                if (split_pre_kern && k_pref_split_ptr != nullptr && !k_pref_split_ptr->weights.empty()) {
                    const double kl = static_cast<double>(std::max<std::int64_t>(0, k_pref_split_ptr->origin_idx) + std::max<std::int64_t>(0, split_pre_orig)) * dx;
                    const double kr = static_cast<double>(
                        std::max<std::int64_t>(0, static_cast<std::int64_t>(k_pref_split_ptr->weights.size()) - 1 - k_pref_split_ptr->origin_idx)
                        + std::max<std::int64_t>(0, static_cast<std::int64_t>(split_pre_nw) - 1 - split_pre_orig)
                    ) * dx;
                    op_hw_lo = std::max(op_hw_lo, kl);
                    op_hw_hi = std::max(op_hw_hi, kr);
                } else if (has_k_instr && k_instr_ptr != nullptr && !k_instr_ptr->weights.empty()) {
                    const double kl = static_cast<double>(std::max<std::int64_t>(0, k_instr_ptr->origin_idx)) * dx;
                    const double kr = static_cast<double>(std::max<std::int64_t>(0, static_cast<std::int64_t>(k_instr_ptr->weights.size()) - 1 - k_instr_ptr->origin_idx)) * dx;
                    op_hw_lo = std::max(op_hw_lo, kl);
                    op_hw_hi = std::max(op_hw_hi, kr);
                }
                for (const auto& sop : sample_ops_base) {
                    const double shw = estimate_op_half_width(sop, x0_val, rs, dx);
                    op_hw_lo += shw;
                    op_hw_hi += shw;
                }
                double x_pk_min = x0_val, x_pk_max = x0_val;
                for (const auto& el : em_lines) {
                    x_pk_min = std::min(x_pk_min, el.x0);
                    x_pk_max = std::max(x_pk_max, el.x0);
                }
                const bool tight_no_conv = (no_conv_ops && !pt.numerical_area);
                const double tight_pad = normalize_output ? (4.0 * dx) : (1.5 * dx);
                double inner_lo = tight_no_conv
                    ? std::max(span_lo, ((has_ymin || normalize_output) ? std::min(x_out_min, x_pk_min - 2.0 * dx) : x_out_min) - tight_pad)
                    : std::max(span_lo, std::min(x_out_min, x_pk_min - 2.0) - op_hw_lo - 4.0 * dx);
                double inner_hi = tight_no_conv
                    ? std::min(span_hi, ((has_ymin || normalize_output) ? std::max(x_out_max, x_pk_max + 2.0 * dx) : x_out_max) + tight_pad)
                    : std::min(span_hi, std::max(x_out_max, x_pk_max + 2.0) + op_hw_hi + 4.0 * dx);
                if (core_tail_active) {
                    inner_lo = std::max(inner_lo, x0_val - core_lo_c - k_instr_hw - 8.0 * dx);
                    inner_hi = std::min(inner_hi, x0_val + core_hi_c + k_instr_hw + 8.0 * dx);
                }
                if (inner_hi > inner_lo) {
                    const std::int64_t n_lo_in = std::min(n_lo_full, static_cast<std::int64_t>(std::ceil((x0_val - inner_lo) / dx)));
                    const std::int64_t n_hi_in = std::min(n_hi_full, static_cast<std::int64_t>(std::ceil((inner_hi - x0_val) / dx)));
                    if ((n_lo_full - n_lo_in) > 32 || (n_hi_full - n_hi_in) > 32) {
                        n_lo = n_lo_in;
                        n_hi = n_hi_in;
                        trimmed_outer = true;
                    } else {
                        core_tail_active = false;
                    }
                } else {
                    core_tail_active = false;
                }
            }
        }
        const std::size_t n_u = static_cast<std::size_t>(n_lo + n_hi + 1);
        u_grid.resize(n_u);
        for (std::int64_t i = -n_lo; i <= n_hi; ++i) {
            u_grid[static_cast<std::size_t>(i + n_lo)] = x0_val + static_cast<double>(i) * dx;
        }
        if (trimmed_outer && normalize_output) {
            const bool store_tail_panels = (has_ymin && ymin_on_ymax > 0.0);
            static constexpr double gl_x[4] = {
                -0.86113631159405257522,
                -0.33998104358485626480,
                 0.33998104358485626480,
                 0.86113631159405257522
            };
            static constexpr double gl_w[4] = {
                0.34785484513745385737,
                0.65214515486254614263,
                0.65214515486254614263,
                0.34785484513745385737
            };
            auto accum_tail_interval = [&](double a, double b) {
                if (b <= a) return;
                if (
                    !store_tail_panels
                    && em_lines.empty()
                    && ops_for_extra_ptr->empty()
                    && pt.kind == PeakKind::PV
                    && !pt.numerical_area
                    && pt.p[0] != 0.0
                    && pt.lor_fwhm == 0.0
                    && pt.gauss_fwhm == 0.0
                ) {
                    const double h_base = validate_width(pt.p[0] * lh_ratio, pt.force_positive_fwhm, false);
                    const double eta = std::clamp(pt.p[1], 0.0, 1.0);
                    const double ua = (a - x0_val) / h_base;
                    const double ub = (b - x0_val) / h_base;
                    double s_t = 0.0;
                    if (eta > 0.0) {
                        s_t += (eta / kPi) * (std::atan(2.0 * ub) - std::atan(2.0 * ua));
                    }
                    if (eta < 1.0) {
                        static const double kSqrtG2 = std::sqrt(kG2);
                        s_t += 0.5 * (1.0 - eta) * (std::erf(kSqrtG2 * ub) - std::erf(kSqrtG2 * ua));
                    }
                    trim_tail_area += s_t;
                    return;
                }
                const std::size_t n_pan = no_conv_ops
                    ? static_cast<std::size_t>(4)
                    : static_cast<std::size_t>(
                        std::clamp<int>(static_cast<int>(std::ceil((b - a) / std::max(1.5, 8.0 * dx))), 4, 10)
                    );
                const std::size_t n_pts_t = n_pan * 4;
                const double h_t = (b - a) / static_cast<double>(n_pan);
                const double hw_t = 0.5 * h_t;
                tls.tail_pts.resize(n_pts_t);
                for (std::size_t q = 0; q < n_pan; ++q) {
                    const double mid = a + (static_cast<double>(q) + 0.5) * h_t;
                    for (std::size_t g = 0; g < 4; ++g) {
                        tls.tail_pts[q * 4 + g] = mid + hw_t * gl_x[g];
                    }
                }
                if (em_lines.empty()) {
                    bool dt_out = false;
                    thread_local std::vector<ConvOpDesc> ex_t;
                    ex_t.clear();
                    eval_base_peak_grid_impl(
                        tls.tail_pts.data(), n_pts_t, dx, x0_val, pt,
                        comp_lor_fwhm, comp_gauss_fwhm, lh_ratio,
                        true, *ops_for_extra_ptr, tls.tail_vals, dt_out, ex_t, tmp_buf
                    );
                    if (!dt_out) {
                        double s_t = 0.0;
                        for (std::size_t q = 0; q < n_pan; ++q) {
                            for (std::size_t g = 0; g < 4; ++g) {
                                const double v = tls.tail_vals[q * 4 + g];
                                const double wt = hw_t * gl_w[g];
                                s_t += v * wt;
                                if (store_tail_panels) {
                                    tls.tail_panel_vals.push_back(v);
                                    tls.tail_panel_wts.push_back(wt);
                                }
                            }
                        }
                        trim_tail_area += s_t;
                    }
                } else {
                    thread_local std::vector<ConvOpDesc> ex_t;
                    for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                        const double wk = em_lines[ie].weight;
                        if (wk == 0.0) continue;
                        bool dt_out = false;
                        ex_t.clear();
                        eval_base_peak_grid_impl(
                            tls.tail_pts.data(), n_pts_t, dx, em_lines[ie].x0, pt,
                            em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio,
                            true, *ops_for_extra_ptr, tls.tail_vals, dt_out, ex_t, tmp_buf
                        );
                        if (!dt_out) {
                            double s_t = 0.0;
                            for (std::size_t q = 0; q < n_pan; ++q) {
                                for (std::size_t g = 0; g < 4; ++g) {
                                    const double v = tls.tail_vals[q * 4 + g];
                                    const double wt = hw_t * gl_w[g];
                                    s_t += v * wt;
                                    if (store_tail_panels) {
                                        tls.tail_panel_vals.push_back(wk * v);
                                        tls.tail_panel_wts.push_back(wt);
                                    }
                                }
                            }
                            trim_tail_area += wk * s_t;
                        }
                    }
                }
            };
            if (n_lo_full > n_lo) {
                accum_tail_interval(
                    x0_val - (static_cast<double>(n_lo_full) + 0.5) * dx,
                    x0_val - (static_cast<double>(n_lo) + 0.5) * dx
                );
            }
            if (n_hi_full > n_hi) {
                accum_tail_interval(
                    x0_val + (static_cast<double>(n_hi) + 0.5) * dx,
                    x0_val + (static_cast<double>(n_hi_full) + 0.5) * dx
                );
            }
        }

        std::size_t sub = 1;
        double dx_s = dx;
        std::vector<double> u_sub;
        bool has_k_hat = false;
        ConvKernel k_hat;
        std::size_t sub_off = 0;
        if (need_sub_hat) {
            if (k_pref_split_ptr != nullptr && k_pref_split_ptr != &k_pref_split_owned) {
                k_pref_split_owned = *k_pref_split_ptr;
                k_pref_split_ptr = &k_pref_split_owned;
            }
            if (k_instr_ptr != nullptr && k_instr_ptr != &k_instr_owned) {
                k_instr_owned = *k_instr_ptr;
                k_instr_ptr = &k_instr_owned;
            }
            sub = static_cast<std::size_t>(std::max<int>(1, static_cast<int>(std::ceil(dx / 0.005))));
            dx_s = dx / static_cast<double>(sub);
            double hat_hw = 0.0;
            for (const auto& op : hat_ops) hat_hw += estimate_op_half_width(op, x0_val, rs);
            const std::int64_t pad_hat_steps = std::max<std::int64_t>(4, static_cast<std::int64_t>(std::ceil(hat_hw / dx)) + 2);
            const std::int64_t s_lo = -n_lo * static_cast<std::int64_t>(sub) - pad_hat_steps * static_cast<std::int64_t>(sub);
            const std::int64_t s_hi = n_hi * static_cast<std::int64_t>(sub) + pad_hat_steps * static_cast<std::int64_t>(sub);
            u_sub.resize(static_cast<std::size_t>(s_hi - s_lo + 1));
            for (std::int64_t i = s_lo; i <= s_hi; ++i) {
                u_sub[static_cast<std::size_t>(i - s_lo)] = x0_val + static_cast<double>(i) * dx_s;
            }
            bool zero_hat = false;
            auto kh_pair = compose_ops(hat_ops, dx_s, zero_hat);
            if (zero_hat) return;
            has_k_hat = kh_pair.first;
            k_hat = std::move(kh_pair.second);
            sub_off = static_cast<std::size_t>(pad_hat_steps) * sub;
        }

        const std::vector<double>& eval_grid = need_sub_hat ? u_sub : u_grid;
        std::vector<double>& pu_sub_buf = tls.pu_sub_buf;
        std::vector<double>& conv_sub_buf = tls.conv_sub_buf;
        auto eval_line = [&](double x0_l, double cl_l, double cg_l, double lh_l, bool force_an,
                             std::vector<double>& pu_out, bool& d_out, std::vector<ConvOpDesc>& ex_out) {
            eval_base_peak_grid_impl(eval_grid.data(), eval_grid.size(), dx_s, x0_l, pt, cl_l, cg_l, lh_l,
                                    force_an, *ops_for_extra_ptr, pu_sub_buf, d_out, ex_out, tmp_buf, allow_core_tail);
            if (sub > 1) {
                if (has_k_hat) {
                    if (k_hat.weights.size() <= 256) {
                        convolve_strided_fir(pu_sub_buf, k_hat, n_u, sub_off, sub, pu_out);
                        return;
                    }
                    convolve_with_kernel_vec(pu_sub_buf, k_hat, true, conv_sub_buf);
                    pu_out.resize(n_u);
                    for (std::size_t j = 0; j < n_u; ++j) {
                        pu_out[j] = conv_sub_buf[sub_off + j * sub];
                    }
                } else {
                    pu_out.resize(n_u);
                    for (std::size_t j = 0; j < n_u; ++j) {
                        pu_out[j] = pu_sub_buf[sub_off + j * sub];
                    }
                }
            } else {
                pu_out.assign(pu_sub_buf.begin(), pu_sub_buf.end());
            }
        };

        std::size_t parts_cnt = 0;
        std::vector<ConvOpDesc> extra_sample_ops;
        bool use_delta = false;
        std::vector<double>& raw_sum = tls.raw_sum;
        const bool can_sum_before_hat = (
            sub > 1
            && has_k_hat
            && em_lines.size() > 1
            && !(has_ymin && ymin_on_ymax > 0.0)
            && pt.kind != PeakKind::SPV
            && pt.kind != PeakKind::SPVII
            && pt.kind != PeakKind::PVII
        );
        if (can_sum_before_hat) {
            const std::size_t n_sub = eval_grid.size();
            std::vector<double>& raw_sub = tls.raw_sub;
            raw_sub.assign(n_sub, 0.0);
            bool any_nz = false;
            for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                const double wk = em_lines[ie].weight;
                if (wk == 0.0) continue;
                any_nz = true;
                bool dk = false;
                std::vector<ConvOpDesc> exk;
                eval_base_peak_grid_impl(
                    eval_grid.data(), n_sub, dx_s, em_lines[ie].x0, pt,
                    em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio,
                    true, *ops_for_extra_ptr, pu_sub_buf, dk, exk, tmp_buf, allow_core_tail);
                if (dk) use_delta = true;
                if (ie == 0 || extra_sample_ops.empty()) extra_sample_ops = std::move(exk);
                for (std::size_t s = 0; s < n_sub; ++s) {
                    raw_sub[s] += wk * pu_sub_buf[s];
                }
            }
            if (!any_nz) return;
            if (k_hat.weights.size() <= 256) {
                convolve_strided_fir(raw_sub, k_hat, n_u, sub_off, sub, raw_sum);
            } else {
                convolve_with_kernel_vec(raw_sub, k_hat, true, conv_sub_buf);
                raw_sum.resize(n_u);
                for (std::size_t j = 0; j < n_u; ++j) {
                    raw_sum[j] = conv_sub_buf[sub_off + j * sub];
                }
            }
        } else if (sub == 1 && !has_ymin && !em_lines.empty()) {
            raw_sum.assign(n_u, 0.0);
            bool any_em_nz = false;
            for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                const double wk = em_lines[ie].weight;
                if (wk == 0.0) continue;
                any_em_nz = true;
                bool dk = false;
                std::vector<ConvOpDesc> exk;
                eval_base_peak_grid_impl(
                    eval_grid.data(), n_u, dx_s, em_lines[ie].x0, pt,
                    em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio,
                    true, *ops_for_extra_ptr, pu_sub_buf, dk, exk, tmp_buf, allow_core_tail);
                if (dk) use_delta = true;
                if (ie == 0 || extra_sample_ops.empty()) extra_sample_ops = std::move(exk);
                const double* pu_p = pu_sub_buf.data();
                double* rs_p = raw_sum.data();
                if (wk == 1.0) {
                    for (std::size_t s = 0; s < n_u; ++s) rs_p[s] += pu_p[s];
                } else {
                    for (std::size_t s = 0; s < n_u; ++s) rs_p[s] += wk * pu_p[s];
                }
            }
            if (!any_em_nz) return;
        } else if (
            sub == 1
            && !need_sub_hat
            && em_lines.size() <= 1
            && no_conv_ops
            && !normalize_output
            && !core_tail_active
            && has_ymin
            && ymin_on_ymax > 0.0
            && !pt.more_accurate_voigt
            && !pt.numerical_lor_gauss_conv
            && !pt.numerical_area
            && (pt.kind == PeakKind::FP || (pt.kind == PeakKind::PV && pt.lor_fwhm == 0.0 && pt.gauss_fwhm == 0.0))
        ) {
            if (em_lines.size() == 1 && em_lines[0].weight == 0.0) return;
            parts_cnt = 1;
            const double x0_l = em_lines.empty() ? x0_val : em_lines[0].x0;
            const double cl_l = em_lines.empty() ? comp_lor_fwhm : em_lines[0].comp_lor;
            const double cg_l = em_lines.empty() ? comp_gauss_fwhm : em_lines[0].comp_gauss;
            const double lh_l = em_lines.empty() ? lh_ratio : em_lines[0].lh_ratio;
            const double w0_l = em_lines.empty() ? 1.0 : em_lines[0].weight;

            bool fast_pv_ok = false;
            double hv_fast = 0.0;
            double eta_fast = 0.0;
            if (pt.kind == PeakKind::PV) {
                if (pt.p[0] == 0.0) {
                    use_delta = true;
                } else {
                    hv_fast = validate_width(pt.p[0] * lh_l, pt.force_positive_fwhm);
                    eta_fast = std::clamp(pt.p[1], 0.0, 1.0);
                    fast_pv_ok = true;
                }
            } else {
                double eff_g = cg_l;
                double eff_l = cl_l;
                double pt_g = pt.gauss_fwhm;
                double pt_l = pt.lor_fwhm;
                const double l_scale = std::max(1.0, std::abs(eff_l) + std::abs(pt_l));
                const double g_scale = std::max(1.0, std::abs(eff_g) + std::abs(pt_g));
                if (std::abs(eff_g) > 0.0 && std::abs(eff_g) <= 1e-12 * l_scale) eff_g = 0.0;
                if (std::abs(eff_l) > 0.0 && std::abs(eff_l) <= 1e-12 * g_scale) eff_l = 0.0;
                if (std::abs(pt_g) > 0.0 && std::abs(pt_g) <= 1e-12 * l_scale) pt_g = 0.0;
                if (std::abs(pt_l) > 0.0 && std::abs(pt_l) <= 1e-12 * g_scale) pt_l = 0.0;
                if (eff_l + pt_l == 0.0 && eff_g == 0.0 && pt_g == 0.0) {
                    use_delta = true;
                } else if (pt.force_positive_fwhm || (eff_g >= 0.0 && pt_g >= 0.0 && eff_l >= 0.0 && pt_l >= 0.0)) {
                    const double l_eff = pt.force_positive_fwhm ? std::abs(eff_l + pt_l) : (eff_l + pt_l);
                    const double g_pt_v = pt.force_positive_fwhm ? std::abs(pt_g) : pt_g;
                    const double g_eff = std::hypot(eff_g, g_pt_v);
                    if (g_eff == 0.0) {
                        hv_fast = validate_width(l_eff, pt.force_positive_fwhm);
                        eta_fast = 1.0;
                        fast_pv_ok = true;
                    } else if (l_eff == 0.0) {
                        hv_fast = validate_width(g_eff, pt.force_positive_fwhm);
                        eta_fast = 0.0;
                        fast_pv_ok = true;
                    } else if (g_eff < (0.0005 / 0.9995) * l_eff) {
                        const double t_v = l_eff / (g_eff + l_eff);
                        const double u_v = std::clamp((t_v - 0.9995) / 0.0005, 0.0, 1.0);
                        const double fh_v = VoigtSplineTables::last_fh() * (1.0 - u_v) + u_v;
                        const double eta_v = VoigtSplineTables::last_feta() * (1.0 - u_v) + u_v;
                        hv_fast = validate_width((g_eff + l_eff) * fh_v, pt.force_positive_fwhm);
                        eta_fast = std::clamp(eta_v, 0.0, 1.0);
                        fast_pv_ok = true;
                    } else {
                        const double total = g_eff + l_eff;
                        const double t_v = std::min(l_eff / total, VoigtSplineTables::t_max());
                        const auto& tbl = voigt_tables();
                        hv_fast = validate_width(total * tbl.eval_fh(t_v), pt.force_positive_fwhm);
                        eta_fast = std::clamp(tbl.eval_feta(t_v), 0.0, 1.0);
                        fast_pv_ok = true;
                    }
                }
            }
            if (fast_pv_ok && !use_delta && n_u > 0) {
                raw_sum.assign(n_u, 0.0);
                const double inv_h = 1.0 / hv_fast;
                const double gau_c = (1.0 - eta_fast) * (kG1 * inv_h);
                const double lor_c = eta_fast * (kL1 * inv_h);
                auto eval_pv_pt = [&](double xv) -> double {
                    const double sdx = (xv - x0_l) * inv_h;
                    const double dx2 = sdx * sdx;
                    const double g_arg = kG2 * dx2;
                    if (eta_fast == 0.0) {
                        return (g_arg < 50.0) ? (w0_l * gau_c * std::exp(-g_arg)) : 0.0;
                    }
                    return w0_l * (lor_c / (1.0 + kL2 * dx2) + ((g_arg < 50.0) ? (gau_c * std::exp(-g_arg)) : 0.0));
                };
                const double ug0 = eval_grid[0];
                std::int64_t ic = static_cast<std::int64_t>(std::llround((x0_l - ug0) / dx_s));
                const std::int64_t nu_s = static_cast<std::int64_t>(n_u);
                ic = std::clamp<std::int64_t>(ic, 0, nu_s - 1);
                double ref_max_est = (has_ymin_ref && ymin_ref_peak_max > 0.0) ? ymin_ref_peak_max : 0.0;
                const std::int64_t i_p0 = std::max<std::int64_t>(0, ic - 1);
                const std::int64_t i_p1 = std::min<std::int64_t>(nu_s - 1, ic + 1);
                for (std::int64_t i = i_p0; i <= i_p1; ++i) {
                    const double pv = eval_pv_pt(eval_grid[static_cast<std::size_t>(i)]);
                    raw_sum[static_cast<std::size_t>(i)] = pv;
                    if (!(has_ymin_ref && ymin_ref_peak_max > 0.0)) {
                        ref_max_est = std::max(ref_max_est, pv);
                    }
                }
                const double thresh_est = ymin_on_ymax * ref_max_est;
                const double stop_v = (dx <= 0.005) ? (0.949999 * thresh_est) : thresh_est;
                const bool can_early_stop = (w0_l > 0.0 && thresh_est > 0.0);
                for (std::int64_t i = i_p1 + 1; i < nu_s; ++i) {
                    const double pv = eval_pv_pt(eval_grid[static_cast<std::size_t>(i)]);
                    raw_sum[static_cast<std::size_t>(i)] = pv;
                    if (can_early_stop && pv < stop_v) break;
                }
                for (std::int64_t i = i_p0 - 1; i >= 0; --i) {
                    const double pv = eval_pv_pt(eval_grid[static_cast<std::size_t>(i)]);
                    raw_sum[static_cast<std::size_t>(i)] = pv;
                    if (can_early_stop && pv < stop_v) break;
                }
            } else {
                use_delta = false;
                eval_base_peak_grid_impl(
                    eval_grid.data(), n_u, dx_s, x0_l, pt,
                    cl_l, cg_l, lh_l,
                    false, *ops_for_extra_ptr, raw_sum, use_delta, extra_sample_ops, tmp_buf, allow_core_tail);
                if (w0_l != 1.0) {
                    for (double& v : raw_sum) v *= w0_l;
                }
            }
        } else if (sub == 1 && !need_sub_hat && em_lines.empty()) {
            parts_cnt = 1;
            eval_base_peak_grid_impl(
                eval_grid.data(), n_u, dx_s, x0_val, pt, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio,
                false, *ops_for_extra_ptr, raw_sum, use_delta, extra_sample_ops, tmp_buf, allow_core_tail);
        } else if (sub == 1 && !need_sub_hat && em_lines.size() == 1) {
            if (em_lines[0].weight == 0.0) return;
            parts_cnt = 1;
            eval_base_peak_grid_impl(
                eval_grid.data(), n_u, dx_s, em_lines[0].x0, pt,
                em_lines[0].comp_lor, em_lines[0].comp_gauss, em_lines[0].lh_ratio,
                false, *ops_for_extra_ptr, raw_sum, use_delta, extra_sample_ops, tmp_buf, allow_core_tail);
            if (em_lines[0].weight != 1.0) {
                const double w0 = em_lines[0].weight;
                for (double& v : raw_sum) v *= w0;
            }
        } else {
            auto push_part = [&](double w_p) -> std::vector<double>& {
                if (tls.part_bufs.size() <= parts_cnt) {
                    tls.part_bufs.emplace_back();
                    tls.part_wts.resize(parts_cnt + 1);
                }
                tls.part_wts[parts_cnt] = w_p;
                std::vector<double>& buf = tls.part_bufs[parts_cnt];
                buf.clear();
                ++parts_cnt;
                return buf;
            };
            if (!em_lines.empty()) {
                if (em_lines.size() == 1) {
                    std::vector<double>& pu0 = push_part(em_lines[0].weight);
                    eval_line(em_lines[0].x0, em_lines[0].comp_lor, em_lines[0].comp_gauss, em_lines[0].lh_ratio,
                              false, pu0, use_delta, extra_sample_ops);
                } else {
                    for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                        if (em_lines[ie].weight == 0.0) continue;
                        std::vector<double>& puk = push_part(em_lines[ie].weight);
                        bool dk = false;
                        std::vector<ConvOpDesc> exk;
                        eval_line(em_lines[ie].x0, em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio,
                                  true, puk, dk, exk);
                        if (dk) use_delta = true;
                        if (ie == 0 || extra_sample_ops.empty()) extra_sample_ops = std::move(exk);
                    }
                }
            } else {
                std::vector<double>& pu0 = push_part(1.0);
                eval_line(x0_val, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio, false, pu0, use_delta, extra_sample_ops);
            }
            if (parts_cnt == 0) return;
            raw_sum.assign(n_u, 0.0);
            if (parts_cnt == 1) {
                const double w0 = tls.part_wts[0];
                const std::vector<double>& p0v = tls.part_bufs[0];
                if (w0 == 1.0) raw_sum.assign(p0v.begin(), p0v.end());
                else for (std::size_t i = 0; i < n_u; ++i) raw_sum[i] = w0 * p0v[i];
            } else {
                for (std::size_t pk = 0; pk < parts_cnt; ++pk) {
                    const double wk = tls.part_wts[pk];
                    const std::vector<double>& pkv = tls.part_bufs[pk];
                    for (std::size_t i = 0; i < n_u; ++i) raw_sum[i] += wk * pkv[i];
                }
            }
        }

        auto get_cached_or_build_op = [&](const ConvOpDesc& sop, ConvKernel& tmp_sk) -> const ConvKernel& {
            const bool x0_indep = (
                sop.kind == ConvOpKind::CIRCLES_CONV
                || sop.kind == ConvOpKind::HAT
                || sop.kind == ConvOpKind::ONE_ON_X
                || sop.kind == ConvOpKind::EXP_CONV_CONST
                || sop.kind == ConvOpKind::GAUSS
                || sop.kind == ConvOpKind::LOR
            );
            if (!x0_indep) {
                tmp_sk = build_kernel_for_op(sop, x0_val, dx, rs, rp, false, shat_data, pre_kerns);
                return tmp_sk;
            }
            struct OpKernEntry {
                bool valid = false;
                ConvOpKind kind{};
                double f0 = 0.0, f1 = 0.0, dx = 0.0;
                std::int32_t i0 = 0, i1 = 0;
                ConvKernel kern;
            };
            thread_local std::array<OpKernEntry, 8> op_cache;
            thread_local std::size_t op_cache_next = 0;
            for (const auto& ent : op_cache) {
                if (
                    ent.valid
                    && ent.kind == sop.kind
                    && ent.f0 == sop.f64[0]
                    && ent.f1 == sop.f64[1]
                    && ent.i0 == sop.i32[0]
                    && ent.i1 == sop.i32[1]
                    && ent.dx == dx
                ) {
                    return ent.kern;
                }
            }
            OpKernEntry& dst = op_cache[op_cache_next];
            op_cache_next = (op_cache_next + 1) & 7U;
            dst.valid = true;
            dst.kind = sop.kind;
            dst.f0 = sop.f64[0];
            dst.f1 = sop.f64[1];
            dst.i0 = sop.i32[0];
            dst.i1 = sop.i32[1];
            dst.dx = dx;
            dst.kern = build_kernel_for_op(sop, x0_val, dx, rs, rp, false, shat_data, pre_kerns);
            return dst.kern;
        };

        auto apply_rest = [&](const std::vector<double>& arr, std::vector<double>& res_u, double& ascale) {
            ascale = 1.0;
            res_u.assign(arr.begin(), arr.end());
            std::vector<double>& cbuf = tls.cbuf;
            ConvKernel tmp_sk;
            for (const auto& sop : extra_sample_ops) {
                const ConvKernel& sk = get_cached_or_build_op(sop, tmp_sk);
                convolve_with_kernel_vec(res_u, sk, true, cbuf);
                res_u.swap(cbuf);
                if (std::abs(sk.area - 1.0) > 1e-12) ascale *= sk.area;
            }
            if (has_rpn_exp_geom) {
                bool can_knet_rpn = (eg_pad_l >= 0 && eg_pad_r >= 0);
                if (can_knet_rpn) {
                    for (const auto& rop : ops) {
                        const auto rk = rop.kind;
                        if (
                            rk != ConvOpKind::EXP_CONV_CONST
                            && rk != ConvOpKind::ONE_ON_X
                            && rk != ConvOpKind::HAT
                            && rk != ConvOpKind::GAUSS
                            && rk != ConvOpKind::LOR
                            && rk != ConvOpKind::CIRCLES_CONV
                            && rk != ConvOpKind::STACK_PUSH
                            && rk != ConvOpKind::STACK_BRING_2ND
                            && rk != ConvOpKind::STACK_ADD_POP
                            && rk != ConvOpKind::STACK_SCALE_TOP
                        ) {
                            can_knet_rpn = false;
                            break;
                        }
                    }
                }
                const std::size_t knet_len = can_knet_rpn
                    ? (static_cast<std::size_t>(eg_pad_l) + static_cast<std::size_t>(eg_pad_r) + 1U)
                    : 0U;
                if (can_knet_rpn && knet_len > 0 && knet_len <= 512 && knet_len <= res_u.size()) {
                    thread_local std::vector<double> tls_delta;
                    thread_local std::vector<double> tls_knet;
                    tls_delta.assign(knet_len, 0.0);
                    tls_delta[static_cast<std::size_t>(eg_pad_l)] = 1.0;
                    apply_exp_geom_rpn_exact(tls_delta, ops, dx, rpn_pre_scale, 0, 0, tls_knet);
                    if (tls_knet.size() == knet_len) {
                        convolve_with_kernel_raw(
                            res_u, tls_knet.data(), knet_len,
                            static_cast<std::int64_t>(eg_pad_l), 1.0, false, cbuf);
                        res_u.swap(cbuf);
                    } else {
                        apply_exp_geom_rpn_exact(res_u, ops, dx, rpn_pre_scale, eg_pad_l, eg_pad_r, cbuf);
                        res_u.swap(cbuf);
                    }
                } else {
                    apply_exp_geom_rpn_exact(res_u, ops, dx, rpn_pre_scale, eg_pad_l, eg_pad_r, cbuf);
                    res_u.swap(cbuf);
                }
            } else if (split_pre_kern && k_pref_split_ptr != nullptr) {
                if (!(k_pref_split_ptr->weights.size() == 1 && k_pref_split_ptr->origin_idx == 0 && k_pref_split_ptr->weights[0] == 1.0 && std::abs(k_pref_split_ptr->area - 1.0) <= 1e-15)) {
                    convolve_with_kernel_vec(res_u, *k_pref_split_ptr, true, cbuf);
                    res_u.swap(cbuf);
                    if (std::abs(k_pref_split_ptr->area - 1.0) > 1e-12) ascale *= k_pref_split_ptr->area;
                }
                convolve_with_kernel_raw(
                    res_u, split_pre_w, split_pre_nw, split_pre_orig, split_pre_area, true, cbuf,
                    pre_kerns->uid, split_pre_id);
                res_u.swap(cbuf);
                if (std::abs(split_pre_area - 1.0) > 1e-12) ascale *= split_pre_area;
            } else if (has_k_instr && k_instr_ptr != nullptr) {
                convolve_with_kernel_vec(res_u, *k_instr_ptr, true, cbuf);
                res_u.swap(cbuf);
                if (std::abs(k_instr_ptr->area - 1.0) > 1e-12) ascale *= k_instr_ptr->area;
            }
            for (const auto& sop : sample_ops_base) {
                const ConvKernel& sk = get_cached_or_build_op(sop, tmp_sk);
                convolve_with_kernel_vec(res_u, sk, true, cbuf);
                res_u.swap(cbuf);
                if (std::abs(sk.area - 1.0) > 1e-12) ascale *= sk.area;
            }
        };

        const bool no_rest_ops = (
            extra_sample_ops.empty()
            && !has_rpn_pre
            && !has_rpn_exp_iir
            && !has_rpn_exp_geom
            && !(has_k_instr && (k_instr_ptr != nullptr || split_pre_kern))
            && sample_ops_base.empty()
        );
        double retained_ratio = 1.0;
        double trim_tail_post_area = trim_tail_area;
        bool reused_conv_sum = false;
        double dummy_as = 1.0;
        double tail_thresh = 0.0;
        if (has_ymin && ymin_on_ymax > 0.0 && !use_delta && !raw_sum.empty()) {
            if (!normalize_output && parts_cnt == 1 && no_rest_ops && !core_tail_active) {
                double ref_max = ymin_ref_peak_max;
                if (!(has_ymin_ref && ymin_ref_peak_max > 0.0)) {
                    ref_max = 0.0;
                    for (double v : raw_sum) ref_max = std::max(ref_max, v);
                }
                const double thresh = ymin_on_ymax * ref_max;
                tail_thresh = thresh;
                if (thresh > 0.0) {
                    if (dx <= 0.005) {
                        smooth_ymin_clip(raw_sum, thresh);
                    } else {
                        for (double& v : raw_sum) {
                            if (v < thresh) v = 0.0;
                        }
                    }
                    bool any_nz = false;
                    for (double v : raw_sum) {
                        if (v > 0.0) {
                            any_nz = true;
                            break;
                        }
                    }
                    if (!any_nz) return;
                }
            } else {
            double pre_sum = 0.0;
            for (double v : raw_sum) pre_sum += v;
            const double pre_clip_area = pre_sum * dx + trim_tail_area;
            if (pre_clip_area > 1e-30) {
                double ref_max = 0.0;
                bool did_conv_sum = false;
                if (has_ymin_ref && ymin_ref_peak_max > 0.0) {
                    ref_max = ymin_ref_peak_max;
                } else if (parts_cnt > 1) {
                    double m1 = 0.0, min_v = raw_sum[0];
                    for (double v : raw_sum) {
                        if (v > m1) m1 = v;
                        if (v < min_v) min_v = v;
                    }
                    if (min_v >= 0.45 * ymin_on_ymax * m1) {
                        std::vector<double>& conv_sum = tls.conv_sum;
                        apply_rest(raw_sum, conv_sum, dummy_as);
                        did_conv_sum = true;
                        double m2 = 0.0;
                        for (double v : conv_sum) m2 = std::max(m2, v);
                        ref_max = 0.5 * m1 + 0.5 * m2;
                    } else {
                        std::int64_t pk_lo = static_cast<std::int64_t>(n_u);
                        std::int64_t pk_hi = -1;
                        const double cut = 0.3 * m1;
                        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n_u); ++i) {
                            if (raw_sum[static_cast<std::size_t>(i)] >= cut) {
                                if (pk_lo > i) pk_lo = i;
                                pk_hi = i;
                            }
                        }
                        if (pk_hi < pk_lo) {
                            pk_lo = 0;
                            pk_hi = static_cast<std::int64_t>(n_u) - 1;
                        }
                        double rest_hw = 0.0;
                        for (const auto& sop : extra_sample_ops) rest_hw += estimate_op_half_width(sop, x0_val, rs, dx);
                        for (const auto& sop : instr_ops) rest_hw += estimate_op_half_width(sop, x0_val, rs, dx);
                        for (const auto& sop : sample_ops_base) rest_hw += estimate_op_half_width(sop, x0_val, rs, dx);
                        const std::int64_t k_pad = std::max<std::int64_t>(64, static_cast<std::int64_t>(std::ceil(rest_hw / dx)) + 16);
                        const std::int64_t s_lo = std::max<std::int64_t>(0, pk_lo - k_pad);
                        const std::int64_t s_hi = std::min<std::int64_t>(static_cast<std::int64_t>(n_u), pk_hi + 1 + k_pad);
                        thread_local std::vector<double> pk_slice;
                        pk_slice.assign(raw_sum.begin() + s_lo, raw_sum.begin() + s_hi);
                        std::vector<double>& conv_sum = tls.conv_sum;
                        apply_rest(pk_slice, conv_sum, dummy_as);
                        double m2 = 0.0;
                        for (double v : conv_sum) m2 = std::max(m2, v);
                        ref_max = 0.5 * m1 + 0.5 * m2;
                    }
                } else {
                    for (double v : raw_sum) ref_max = std::max(ref_max, v);
                }
                const double thresh = ymin_on_ymax * ref_max;
                tail_thresh = thresh;
                if (thresh > 0.0) {
                    std::vector<double>& clipped = tls.clipped;
                    clipped.assign(n_u, 0.0);
                    if (parts_cnt > 1) {
                        std::vector<double>& w_pu = tls.w_pu;
                        w_pu.resize(n_u);
                        for (std::size_t pk = 0; pk < parts_cnt; ++pk) {
                            const double wk = tls.part_wts[pk];
                            const std::vector<double>& pkv = tls.part_bufs[pk];
                            for (std::size_t i = 0; i < n_u; ++i) w_pu[i] = wk * pkv[i];
                            if (dx <= 0.005) {
                                smooth_ymin_clip(w_pu, thresh);
                            } else {
                                for (double& v : w_pu) {
                                    if (v < thresh) v = 0.0;
                                }
                            }
                            for (std::size_t i = 0; i < n_u; ++i) clipped[i] += w_pu[i];
                        }
                    } else {
                        clipped.assign(raw_sum.begin(), raw_sum.end());
                        if (dx <= 0.005) {
                            smooth_ymin_clip(clipped, thresh);
                        } else {
                            for (double& v : clipped) {
                                if (v < thresh) v = 0.0;
                            }
                        }
                    }
                    double post_sum = 0.0;
                    bool same_as_raw = did_conv_sum;
                    for (std::size_t i = 0; i < n_u; ++i) {
                        const double cv = clipped[i];
                        post_sum += cv;
                        if (same_as_raw && cv != raw_sum[i]) {
                            same_as_raw = false;
                        }
                    }
                    trim_tail_post_area = 0.0;
                    if (core_tail_active || (no_conv_ops && dx <= 0.005)) {
                        const double tt_lo = 0.5 * thresh;
                        const double tt_inv = 1.0 / (thresh - tt_lo);
                        for (std::size_t q = 0; q < tls.tail_panel_vals.size(); ++q) {
                            const double v = tls.tail_panel_vals[q];
                            if (v > tt_lo) {
                                const double t = std::clamp((v - tt_lo) * tt_inv, 0.0, 1.0);
                                trim_tail_post_area += v * (t * t * (3.0 - 2.0 * t)) * tls.tail_panel_wts[q];
                            }
                        }
                    } else {
                        for (std::size_t q = 0; q < tls.tail_panel_vals.size(); ++q) {
                            if (tls.tail_panel_vals[q] >= thresh) {
                                trim_tail_post_area += tls.tail_panel_vals[q] * tls.tail_panel_wts[q];
                            }
                        }
                    }
                    if (normalize_output) {
                        retained_ratio = (post_sum * dx + trim_tail_post_area) / pre_clip_area;
                        if (retained_ratio <= 0.0) return;
                    } else if (post_sum <= 0.0 && trim_tail_post_area <= 0.0) {
                        return;
                    }
                    if (same_as_raw) {
                        reused_conv_sum = true;
                    } else {
                        raw_sum.swap(clipped);
                    }
                } else if (did_conv_sum) {
                    reused_conv_sum = true;
                }
            }
            }
        }

        double area_scale_multiplier = 1.0;
        if (reused_conv_sum) {
            result_u.swap(tls.conv_sum);
            area_scale_multiplier = dummy_as;
        } else if (no_rest_ops) {
            result_u.swap(raw_sum);
        } else {
            apply_rest(raw_sum, result_u, area_scale_multiplier);
        }

        double tail_norm_scale = area_scale_multiplier;
        if (normalize_output) {
            const double desired_area = target_area * retained_ratio * area_scale_multiplier;
            double cur_area = 0.0;
            if (core_tail_active || trimmed_outer) {
                double pre_rest_sum = 0.0;
                for (double v : raw_sum) pre_rest_sum += v;
                cur_area = (pre_rest_sum * dx + trim_tail_post_area) * area_scale_multiplier;
            } else {
                double cur_sum = 0.0;
                for (double v : result_u) cur_sum += v;
                cur_area = cur_sum * dx + trim_tail_post_area * area_scale_multiplier;
            }
            if (std::abs(desired_area) > 0.0 && std::abs(cur_area) > 0.0) {
                const double sc = desired_area / cur_area;
                tail_norm_scale *= sc;
                for (double& v : result_u) v *= sc;
            }
        } else if ((has_rpn_pre || has_rpn_exp_iir || has_rpn_exp_geom) && rpn_pre_scale != 1.0) {
            tail_norm_scale *= rpn_pre_scale;
            for (double& v : result_u) v *= rpn_pre_scale;
        }
        if (cb_out != nullptr) {
            cb_out->active = false;
        }
        if (core_tail_active && !use_delta && extra_sample_ops.empty() && !u_grid.empty()) {
            std::size_t j_c0 = 0;
            std::size_t j_c1 = 0;
            if (
                used_locked_bounds
                && cb_in != nullptr
                && cb_in->j_c1 <= n_out
                && cb_in->j_c0 <= cb_in->j_c1
                && (cb_in->j_c1 == cb_in->j_c0 || (x_out[cb_in->j_c0] >= u_grid.front() && x_out[cb_in->j_c1 - 1] <= u_grid.back()))
            ) {
                j_c0 = cb_in->j_c0;
                j_c1 = cb_in->j_c1;
            } else {
                const double u_valid_lo = (n_lo < n_lo_full) ? (u_grid.front() + k_instr_hw + 2.0 * dx) : (x_out[0] - 1.0);
                const double u_valid_hi = (n_hi < n_hi_full) ? (u_grid.back() - k_instr_hw - 2.0 * dx) : (x_out[n_out - 1] + 1.0);
                j_c0 = static_cast<std::size_t>(std::lower_bound(x_out, x_out + n_out, u_valid_lo) - x_out);
                j_c1 = static_cast<std::size_t>(std::upper_bound(x_out + j_c0, x_out + n_out, u_valid_hi) - x_out);
            }
            if (cb_out != nullptr) {
                cb_out->n_lo_in = n_lo;
                cb_out->n_hi_in = n_hi;
                cb_out->j_c0 = j_c0;
                cb_out->j_c1 = j_c1;
                cb_out->active = true;
            }
            if (j_c1 > j_c0) {
                linear_interp_grid(
                    x_out + j_c0, j_c1 - j_c0,
                    u_grid.data(), result_u.data(), result_u.size(),
                    out_res.data() + j_c0, 0.0
                );
            }
            auto eval_tail_2pt = [&](const double* tx, std::size_t nt, double* ty) {
                if (nt == 0) return;
                thread_local std::vector<double> tx_m, tx_p, tv_m, tv_p, t_tmp;
                tx_m.resize(nt);
                tx_p.resize(nt);
                tv_m.resize(nt);
                tv_p.resize(nt);
                const double off_m = -k_instr_m1 - k_instr_sd;
                const double off_p = -k_instr_m1 + k_instr_sd;
                for (std::size_t q = 0; q < nt; ++q) {
                    tx_m[q] = tx[q] + off_m;
                    tx_p[q] = tx[q] + off_p;
                }
                std::fill(ty, ty + nt, 0.0);
                auto accum_line = [&](double wk, double x0_l, double cl_l, double cg_l, double lh_l) {
                    if (wk == 0.0) return;
                    bool dt1 = false, dt2 = false;
                    thread_local std::vector<ConvOpDesc> ex1, ex2;
                    ex1.clear();
                    ex2.clear();
                    eval_base_peak_grid_impl(tx_m.data(), nt, dx, x0_l, pt, cl_l, cg_l, lh_l, true, *ops_for_extra_ptr, tv_m, dt1, ex1, t_tmp);
                    eval_base_peak_grid_impl(tx_p.data(), nt, dx, x0_l, pt, cl_l, cg_l, lh_l, true, *ops_for_extra_ptr, tv_p, dt2, ex2, t_tmp);
                    if (tail_thresh > 0.0) {
                        const double tt_lo = 0.5 * tail_thresh;
                        const double tt_inv = 1.0 / (tail_thresh - tt_lo);
                        for (std::size_t q = 0; q < nt; ++q) {
                            const double vm = wk * tv_m[q];
                            const double vp = wk * tv_p[q];
                            double wm = 0.0, wp = 0.0;
                            if (vm > tt_lo) {
                                const double tm = std::clamp((vm - tt_lo) * tt_inv, 0.0, 1.0);
                                wm = vm * (tm * tm * (3.0 - 2.0 * tm));
                            }
                            if (vp > tt_lo) {
                                const double tp = std::clamp((vp - tt_lo) * tt_inv, 0.0, 1.0);
                                wp = vp * (tp * tp * (3.0 - 2.0 * tp));
                            }
                            ty[q] += 0.5 * (wm + wp);
                        }
                    } else {
                        for (std::size_t q = 0; q < nt; ++q) {
                            ty[q] += 0.5 * wk * (tv_m[q] + tv_p[q]);
                        }
                    }
                };
                if (em_lines.empty()) {
                    accum_line(1.0, x0_val, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio);
                } else {
                    for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                        accum_line(em_lines[ie].weight, em_lines[ie].x0, em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio);
                    }
                }
                if (tail_norm_scale != 1.0) {
                    for (std::size_t q = 0; q < nt; ++q) ty[q] *= tail_norm_scale;
                }
            };
            auto fill_tail_seg = [&](std::size_t seg_lo, std::size_t seg_hi) {
                if (seg_hi <= seg_lo) return;
                const std::size_t nt = seg_hi - seg_lo;
                if (nt <= 24) {
                    eval_tail_2pt(x_out + seg_lo, nt, out_res.data() + seg_lo);
                    return;
                }
                constexpr std::size_t TS = 16;
                const double dx_o = x_out[seg_lo + 1] - x_out[seg_lo];
                bool unif_o = (dx_o > 0.0);
                if (unif_o) {
                    const double tol_o = 1e-10 + 1e-7 * dx_o;
                    for (std::size_t q = seg_lo + 1; q + 1 < seg_hi; ++q) {
                        if (std::abs((x_out[q + 1] - x_out[q]) - dx_o) > tol_o) {
                            unif_o = false;
                            break;
                        }
                    }
                }
                if (!unif_o) {
                    bool strict_inc = true;
                    for (std::size_t q = seg_lo; q + 1 < seg_hi; ++q) {
                        if (!(x_out[q + 1] > x_out[q])) {
                            strict_inc = false;
                            break;
                        }
                    }
                    if (!strict_inc || nt < 4 * TS) {
                        eval_tail_2pt(x_out + seg_lo, nt, out_res.data() + seg_lo);
                        return;
                    }
                    const std::size_t n_knots_nu = (nt - 1) / TS + 1;
                    const std::size_t rem_nu = (nt - 1) - (n_knots_nu - 1) * TS;
                    thread_local std::vector<double> kx_nu, ky_nu;
                    kx_nu.resize(n_knots_nu);
                    ky_nu.resize(n_knots_nu);
                    for (std::size_t m = 0; m < n_knots_nu; ++m) {
                        kx_nu[m] = x_out[seg_lo + m * TS];
                    }
                    eval_tail_2pt(kx_nu.data(), n_knots_nu, ky_nu.data());
                    for (std::size_t m = 0; m < n_knots_nu; ++m) {
                        out_res[seg_lo + m * TS] = ky_nu[m];
                    }
                    double* dst = out_res.data() + seg_lo;
                    auto interp_lagrange4 = [&](std::size_t k0, std::size_t base_r) {
                        const double x0 = kx_nu[k0], x1 = kx_nu[k0 + 1], x2 = kx_nu[k0 + 2], x3 = kx_nu[k0 + 3];
                        const double y0 = ky_nu[k0], y1 = ky_nu[k0 + 1], y2 = ky_nu[k0 + 2], y3 = ky_nu[k0 + 3];
                        if (y0 == 0.0 && y1 == 0.0 && y2 == 0.0 && y3 == 0.0) {
                            for (std::size_t r = 1; r < TS; ++r) dst[base_r + r] = 0.0;
                            return;
                        }
                        if (y0 == 0.0 || y1 == 0.0 || y2 == 0.0 || y3 == 0.0) {
                            eval_tail_2pt(x_out + seg_lo + base_r + 1, TS - 1, dst + base_r + 1);
                            return;
                        }
                        const double c0 = y0 / ((x0 - x1) * (x0 - x2) * (x0 - x3));
                        const double c1 = y1 / ((x1 - x0) * (x1 - x2) * (x1 - x3));
                        const double c2 = y2 / ((x2 - x0) * (x2 - x1) * (x2 - x3));
                        const double c3 = y3 / ((x3 - x0) * (x3 - x1) * (x3 - x2));
                        for (std::size_t r = 1; r < TS; ++r) {
                            const double xq = x_out[seg_lo + base_r + r];
                            const double d0 = xq - x0, d1 = xq - x1, d2 = xq - x2, d3 = xq - x3;
                            const double v = c0 * (d1 * d2 * d3) + c1 * (d0 * d2 * d3) + c2 * (d0 * d1 * d3) + c3 * (d0 * d1 * d2);
                            dst[base_r + r] = v > 0.0 ? v : 0.0;
                        }
                    };
                    if (n_knots_nu >= 4) {
                        interp_lagrange4(0, 0);
                        for (std::size_t m = 1; m + 2 < n_knots_nu; ++m) {
                            interp_lagrange4(m - 1, m * TS);
                        }
                        interp_lagrange4(n_knots_nu - 4, (n_knots_nu - 2) * TS);
                        if (rem_nu > 0) {
                            const std::size_t rem_start = (n_knots_nu - 1) * TS + 1;
                            eval_tail_2pt(x_out + seg_lo + rem_start, rem_nu, dst + rem_start);
                        }
                    } else {
                        eval_tail_2pt(x_out + seg_lo, nt, dst);
                    }
                    return;
                }
                const std::size_t n_knots = (nt - 1) / TS + 1;
                const std::size_t rem_tail = (nt - 1) - (n_knots - 1) * TS;
                thread_local std::vector<double> kx_t, ky_t;
                kx_t.resize(n_knots);
                ky_t.resize(n_knots);
                for (std::size_t m = 0; m < n_knots; ++m) {
                    kx_t[m] = x_out[seg_lo + m * TS];
                }
                eval_tail_2pt(kx_t.data(), n_knots, ky_t.data());
                for (std::size_t m = 0; m < n_knots; ++m) {
                    out_res[seg_lo + m * TS] = ky_t[m];
                }
                if (n_knots >= 4) {
                    struct TailCubic {
                        double wm1[TS], w0[TS], w1[TS], w2[TS];
                        double f0[TS], f1[TS], f2[TS], f3[TS];
                        TailCubic() {
                            for (std::size_t r = 0; r < TS; ++r) {
                                const double t = static_cast<double>(r) / static_cast<double>(TS);
                                wm1[r] = t * (t - 1.0) * (t - 2.0) / (-6.0);
                                w0[r] = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
                                w1[r] = (t + 1.0) * t * (t - 2.0) / (-2.0);
                                w2[r] = (t + 1.0) * t * (t - 1.0) / 6.0;
                                f0[r] = (t - 1.0) * (t - 2.0) * (t - 3.0) / (-6.0);
                                f1[r] = t * (t - 2.0) * (t - 3.0) / 2.0;
                                f2[r] = t * (t - 1.0) * (t - 3.0) / (-2.0);
                                f3[r] = t * (t - 1.0) * (t - 2.0) / 6.0;
                            }
                        }
                    };
                    static const TailCubic tcw;
                    double* dst = out_res.data() + seg_lo;
                    // Panel m = 0
                    {
                        const double y0 = ky_t[0], y1 = ky_t[1], y2 = ky_t[2], y3 = ky_t[3];
                        const bool has_z = (y0 == 0.0 || y1 == 0.0 || y2 == 0.0 || y3 == 0.0) && (y0 > 0.0 || y1 > 0.0 || y2 > 0.0 || y3 > 0.0);
                        if (has_z) {
                            eval_tail_2pt(x_out + seg_lo + 1, TS - 1, dst + 1);
                        } else {
                            for (std::size_t r = 1; r < TS; ++r) {
                                const double v = tcw.f0[r] * y0 + tcw.f1[r] * y1 + tcw.f2[r] * y2 + tcw.f3[r] * y3;
                                dst[r] = v > 0.0 ? v : 0.0;
                            }
                        }
                    }
                    for (std::size_t m = 1; m + 2 < n_knots; ++m) {
                        const double ym1 = ky_t[m - 1], y0 = ky_t[m], y1 = ky_t[m + 1], y2 = ky_t[m + 2];
                        const std::size_t base = m * TS;
                        if (ym1 == 0.0 && y0 == 0.0 && y1 == 0.0 && y2 == 0.0) {
                            for (std::size_t r = 1; r < TS; ++r) dst[base + r] = 0.0;
                        } else if (ym1 == 0.0 || y0 == 0.0 || y1 == 0.0 || y2 == 0.0) {
                            eval_tail_2pt(x_out + seg_lo + base + 1, TS - 1, dst + base + 1);
                        } else {
                            for (std::size_t r = 1; r < TS; ++r) {
                                const double v = tcw.wm1[r] * ym1 + tcw.w0[r] * y0 + tcw.w1[r] * y1 + tcw.w2[r] * y2;
                                dst[base + r] = v > 0.0 ? v : 0.0;
                            }
                        }
                    }
                    // Panel m = n_knots - 2
                    {
                        const std::size_t m = n_knots - 2;
                        const double y0 = ky_t[m - 2], y1 = ky_t[m - 1], y2 = ky_t[m], y3 = ky_t[m + 1];
                        const std::size_t base = m * TS;
                        if (y0 == 0.0 && y1 == 0.0 && y2 == 0.0 && y3 == 0.0) {
                            for (std::size_t r = 1; r < TS; ++r) dst[base + r] = 0.0;
                        } else if (y0 == 0.0 || y1 == 0.0 || y2 == 0.0 || y3 == 0.0) {
                            eval_tail_2pt(x_out + seg_lo + base + 1, TS - 1, dst + base + 1);
                        } else {
                            for (std::size_t r = 1; r < TS; ++r) {
                                const double t = 2.0 + static_cast<double>(r) / static_cast<double>(TS);
                                const double c0 = (t - 1.0) * (t - 2.0) * (t - 3.0) / (-6.0);
                                const double c1 = t * (t - 2.0) * (t - 3.0) / 2.0;
                                const double c2 = t * (t - 1.0) * (t - 3.0) / (-2.0);
                                const double c3 = t * (t - 1.0) * (t - 2.0) / 6.0;
                                const double v = c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3;
                                dst[base + r] = v > 0.0 ? v : 0.0;
                            }
                        }
                    }
                    if (rem_tail > 0) {
                        const std::size_t rem_start = (n_knots - 1) * TS + 1;
                        eval_tail_2pt(x_out + seg_lo + rem_start, rem_tail, dst + rem_start);
                    }
                } else {
                    eval_tail_2pt(x_out + seg_lo, nt, out_res.data() + seg_lo);
                }
            };
            fill_tail_seg(0, j_c0);
            fill_tail_seg(j_c1, n_out);
            return;
        }
    } else {
        // General path (y_init != nullptr OR ops empty OR PRECOMPUTED_KERNEL present)
        double in_area = 0.0;
        std::vector<double> u_init;
        if (y_init_opt != nullptr) {
            bool is_unif = n_out >= 2;
            const double d0 = (n_out >= 2) ? (x_out[1] - x_out[0]) : 0.0;
            if (is_unif) {
                const double tol = 1e-10 + 1e-5 * std::abs(d0);
                for (std::size_t i = 1; i + 1 < n_out; ++i) {
                    if (std::abs((x_out[i + 1] - x_out[i]) - d0) > tol) {
                        is_unif = false;
                        break;
                    }
                }
            }
            if (is_unif && std::abs(std::abs(d0) - dx) <= 1e-9) {
                double pad_deg = 0.0;
                for (const auto& op : ops) pad_deg += estimate_op_half_width(op, x0_val, rs, dx);
                const std::size_t n_pad = (pad_deg > 0.0) ? std::min<std::size_t>(static_cast<std::size_t>(std::ceil(pad_deg / dx)) + 4, 4096) : 0;
                const bool asc = x_out[n_out - 1] >= x_out[0];
                const double x_first = asc ? x_out[0] : x_out[n_out - 1];
                const double x_last = asc ? x_out[n_out - 1] : x_out[0];
                u_grid.resize(n_out + 2 * n_pad);
                u_init.assign(n_out + 2 * n_pad, 0.0);
                for (std::size_t p = 0; p < n_pad; ++p) {
                    u_grid[p] = x_first - static_cast<double>(n_pad - p) * dx;
                }
                for (std::size_t i = 0; i < n_out; ++i) {
                    const std::size_t src_i = asc ? i : (n_out - 1 - i);
                    u_grid[n_pad + i] = x_out[src_i];
                    u_init[n_pad + i] = y_init_opt[src_i];
                }
                for (std::size_t p = 0; p < n_pad; ++p) {
                    u_grid[n_pad + n_out + p] = x_last + static_cast<double>(p + 1) * dx;
                }
            } else {
                const std::size_t nu = static_cast<std::size_t>(std::floor((x_out_max + 0.5 * dx - x_out_min) / dx)) + 1;
                u_grid.resize(nu);
                for (std::size_t i = 0; i < nu; ++i) u_grid[i] = x_out_min + static_cast<double>(i) * dx;
                u_init.resize(nu);
                // x_out is assumed ascending at simulator call sites; handle general sort just in case
                linear_interp_grid(u_grid.data(), nu, x_out, y_init_opt, n_out, u_init.data());
            }
            double s = 0.0;
            for (double v : u_init) s += v;
            in_area = s * dx;
        } else {
            double pad_deg = 0.0;
            for (const auto& op : ops) pad_deg += estimate_op_half_width(op, x0_val, rs, dx);
            if (pt.kind == PeakKind::FP || pt.kind == PeakKind::PV) {
                const double lor_w = (pt.kind == PeakKind::FP)
                    ? std::abs(comp_lor_fwhm + pt.lor_fwhm)
                    : (std::abs(pt.lor_fwhm) + (pt.p[1] > 0.0 ? std::abs(pt.p[0]) : 0.0));
                if (lor_w > 0.0) {
                    pad_deg = std::max(pad_deg, (x0_val > 180.0 || lor_w > 5.0) ? std::min(25.0 * lor_w, 5000.0 * dx) : std::min(25.0 * lor_w, 20.0));
                } else if (pt.kind == PeakKind::PV && pt.p[0] != 0.0) {
                    pad_deg = std::max(pad_deg, 5.0 * std::abs(pt.p[0]));
                }
            }
            double span_lo = std::min(x_out_min, x0_val - 2.0);
            double span_hi = std::max(x_out_max, x0_val + 2.0);
            for (const auto& el : em_lines) {
                span_lo = std::min(span_lo, el.x0 - 2.0);
                span_hi = std::max(span_hi, el.x0 + 2.0);
            }
            span_lo -= pad_deg;
            span_hi += pad_deg;
            const std::int64_t n_lo = static_cast<std::int64_t>(std::ceil((x0_val - span_lo) / dx));
            const std::int64_t n_hi = static_cast<std::int64_t>(std::ceil((span_hi - x0_val) / dx));
            const std::size_t n_u = static_cast<std::size_t>(n_lo + n_hi + 1);
            u_grid.resize(n_u);
            for (std::int64_t i = -n_lo; i <= n_hi; ++i) {
                u_grid[static_cast<std::size_t>(i + n_lo)] = x0_val + static_cast<double>(i) * dx;
            }

            bool use_delta = false;
            std::vector<ConvOpDesc> extra_ops;
            if (!em_lines.empty()) {
                if (em_lines.size() == 1) {
                    eval_base_peak_grid_impl(u_grid.data(), n_u, dx, em_lines[0].x0, pt,
                                            em_lines[0].comp_lor, em_lines[0].comp_gauss, em_lines[0].lh_ratio,
                                            false, ops, u_init, use_delta, extra_ops, tmp_buf);
                    if (em_lines[0].weight != 1.0) {
                        for (double& v : u_init) v *= em_lines[0].weight;
                    }
                } else {
                    u_init.assign(n_u, 0.0);
                    std::vector<double> part_u;
                    for (std::size_t ie = 0; ie < em_lines.size(); ++ie) {
                        if (em_lines[ie].weight == 0.0) continue;
                        bool dk = false;
                        std::vector<ConvOpDesc> exk;
                        eval_base_peak_grid_impl(u_grid.data(), n_u, dx, em_lines[ie].x0, pt,
                                                em_lines[ie].comp_lor, em_lines[ie].comp_gauss, em_lines[ie].lh_ratio,
                                                true, ops, part_u, dk, exk, tmp_buf);
                        const double wk = em_lines[ie].weight;
                        for (std::size_t i = 0; i < n_u; ++i) u_init[i] += wk * part_u[i];
                        if (dk) use_delta = true;
                        if (ie == 0 || extra_ops.empty()) extra_ops = std::move(exk);
                    }
                }
            } else {
                eval_base_peak_grid_impl(u_grid.data(), n_u, dx, x0_val, pt, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio,
                                        false, ops, u_init, use_delta, extra_ops, tmp_buf);
            }
            if (!extra_ops.empty()) {
                extra_ops.insert(extra_ops.end(), ops.begin(), ops.end());
                ops = std::move(extra_ops);
            }
            double retained_ratio_gen = 1.0;
            if (has_ymin && ymin_on_ymax > 0.0 && !use_delta && !u_init.empty()) {
                double pre_s = 0.0, max_u = 0.0;
                for (double v : u_init) {
                    pre_s += v;
                    max_u = std::max(max_u, v);
                }
                const double pre_area = pre_s * dx;
                const double ref_max_g = (has_ymin_ref && ymin_ref_peak_max > 0.0) ? ymin_ref_peak_max : max_u;
                const double thresh_g = ymin_on_ymax * ref_max_g;
                if (thresh_g > 0.0 && pre_area > 1e-30) {
                    if (dx <= 0.005) {
                        smooth_ymin_clip(u_init, thresh_g);
                    } else {
                        for (double& v : u_init) {
                            if (v < thresh_g) v = 0.0;
                        }
                    }
                    double post_s = 0.0;
                    for (double v : u_init) post_s += v;
                    retained_ratio_gen = (post_s * dx) / pre_area;
                    if (retained_ratio_gen <= 0.0) return;
                }
            }
            in_area = target_area * retained_ratio_gen;
        }

        double area_scale_multiplier = 1.0;
        if (has_stack_ops) {
            thread_local std::vector<std::vector<double>> tls_rpn_stack;
            std::size_t sp = 1;
            if (tls_rpn_stack.empty()) tls_rpn_stack.resize(1);
            tls_rpn_stack[0] = std::move(u_init);
            std::vector<double>& cbuf = tls.cbuf;
            const std::size_t nu_s = tls_rpn_stack[0].size();
            for (const auto& op : ops) {
                if (op.kind == ConvOpKind::STACK_PUSH) {
                    if (sp == 0) {
                        throw std::invalid_argument("RPN peak stack underflow on push");
                    }
                    if (sp >= tls_rpn_stack.size()) tls_rpn_stack.resize(sp + 1);
                    tls_rpn_stack[sp] = tls_rpn_stack[sp - 1];
                    ++sp;
                    continue;
                }
                if (op.kind == ConvOpKind::STACK_BRING_2ND) {
                    if (sp < 2) {
                        throw std::invalid_argument("RPN peak stack underflow on bring_2nd_to_top");
                    }
                    std::swap(tls_rpn_stack[sp - 1], tls_rpn_stack[sp - 2]);
                    continue;
                }
                if (op.kind == ConvOpKind::STACK_ADD_POP) {
                    if (sp < 2) {
                        throw std::invalid_argument("RPN peak stack underflow on add_pop");
                    }
                    const double* src_v = tls_rpn_stack[sp - 1].data();
                    double* dst_v = tls_rpn_stack[sp - 2].data();
                    for (std::size_t q = 0; q < nu_s; ++q) dst_v[q] += src_v[q];
                    --sp;
                    continue;
                }
                if (op.kind == ConvOpKind::STACK_SCALE_TOP) {
                    if (sp == 0) {
                        throw std::invalid_argument("RPN peak stack underflow on scale_top");
                    }
                    const double fac = op.f64[0];
                    double* top_p = tls_rpn_stack[sp - 1].data();
                    for (std::size_t q = 0; q < nu_s; ++q) top_p[q] *= fac;
                    continue;
                }
                if (op.kind == ConvOpKind::STACK_SET_AREA) {
                    if (sp == 0) {
                        throw std::invalid_argument("RPN peak stack underflow on set_area");
                    }
                    double* top_p = tls_rpn_stack[sp - 1].data();
                    double cur_a = 0.0;
                    for (std::size_t q = 0; q < nu_s; ++q) cur_a += top_p[q];
                    cur_a *= dx;
                    if (std::abs(cur_a) > 1e-30) {
                        const double fac = op.f64[0] / cur_a;
                        for (std::size_t q = 0; q < nu_s; ++q) top_p[q] *= fac;
                    }
                    continue;
                }
                if (sp == 0) {
                    throw std::invalid_argument("RPN peak stack empty during convolution");
                }
                if (op.kind == ConvOpKind::EXP_CONV_CONST) {
                    thread_local ConvKernel tls_exp_k;
                    exp_conv_const_kernel_into(op.f64[0], op.i32[0] != 0, op.f64[1], dx, tls_exp_k);
                    if (tls_exp_k.raw_weight_sum == 0.0) {
                        std::fill(tls_rpn_stack[sp - 1].begin(), tls_rpn_stack[sp - 1].end(), 0.0);
                    } else {
                        convolve_with_kernel_vec(tls_rpn_stack[sp - 1], tls_exp_k, true, cbuf);
                        const double rws = tls_exp_k.raw_weight_sum;
                        if (rws != 1.0) {
                            double* cb_p = cbuf.data();
                            for (std::size_t q = 0; q < cbuf.size(); ++q) cb_p[q] *= rws;
                        }
                        std::swap(tls_rpn_stack[sp - 1], cbuf);
                    }
                    if (std::abs(tls_exp_k.area - 1.0) > 1e-12) area_scale_multiplier *= tls_exp_k.area;
                    continue;
                }
                ConvKernel k = build_kernel_for_op(op, x0_val, dx, rs, rp, true, shat_data, pre_kerns);
                if (k.raw_weight_sum == 0.0) {
                    std::fill(tls_rpn_stack[sp - 1].begin(), tls_rpn_stack[sp - 1].end(), 0.0);
                } else {
                    convolve_with_kernel_vec(tls_rpn_stack[sp - 1], k, true, cbuf);
                    if (op.kind != ConvOpKind::CAPILLARY && op.kind != ConvOpKind::LPSD) {
                        const double rws = k.raw_weight_sum;
                        double* cb_p = cbuf.data();
                        for (std::size_t q = 0; q < cbuf.size(); ++q) cb_p[q] *= rws;
                    }
                    std::swap(tls_rpn_stack[sp - 1], cbuf);
                }
                if (std::abs(k.area - 1.0) > 1e-12) area_scale_multiplier *= k.area;
            }
            if (sp == 0) {
                throw std::invalid_argument("RPN peak stack empty after convolution");
            }
            result_u = std::move(tls_rpn_stack[sp - 1]);
            tls_rpn_stack[sp - 1].clear();
        } else {
            result_u = std::move(u_init);
            std::vector<double>& cbuf = tls.cbuf;
            for (const auto& op : ops) {
                if (op.kind == ConvOpKind::PRECOMPUTED_KERNEL && pre_kerns != nullptr) {
                    const std::size_t pk_idx = static_cast<std::size_t>(op.i32[0]);
                    if (pk_idx < pre_kerns->n_pre) {
                        const std::int64_t s0 = pre_kerns->offsets[pk_idx];
                        const std::int64_t s1 = pre_kerns->offsets[pk_idx + 1];
                        const std::int64_t k_orig = static_cast<std::int64_t>(std::llround(pre_kerns->meta[pk_idx * 3 + 0]));
                        const double k_area = pre_kerns->meta[pk_idx * 3 + 1];
                        const double k_rsum = pre_kerns->meta[pk_idx * 3 + 2];
                        if (k_rsum == 0.0) {
                            std::fill(result_u.begin(), result_u.end(), 0.0);
                        } else if (s1 > s0) {
                            convolve_with_kernel_raw(
                                result_u,
                                pre_kerns->weights + s0,
                                static_cast<std::size_t>(s1 - s0),
                                k_orig,
                                k_area,
                                true,
                                cbuf,
                                pre_kerns->uid,
                                static_cast<std::uint32_t>(pk_idx)
                            );
                            result_u = std::move(cbuf);
                        }
                        if (std::abs(k_area - 1.0) > 1e-12) area_scale_multiplier *= k_area;
                        continue;
                    }
                }
                ConvKernel k = build_kernel_for_op(op, x0_val, dx, rs, rp, false, shat_data, pre_kerns);
                if (k.raw_weight_sum == 0.0) {
                    std::fill(result_u.begin(), result_u.end(), 0.0);
                } else {
                    convolve_with_kernel_vec(result_u, k, true, cbuf);
                    result_u = std::move(cbuf);
                }
                if (std::abs(k.area - 1.0) > 1e-12) area_scale_multiplier *= k.area;
            }
        }

        if (normalize_output) {
            const double desired_area = in_area * area_scale_multiplier;
            double cur_s = 0.0;
            for (double v : result_u) cur_s += v;
            const double cur_area = cur_s * dx;
            if (std::abs(desired_area) > 0.0 && std::abs(cur_area) > 0.0) {
                const double sc = desired_area / cur_area;
                for (double& v : result_u) v *= sc;
            }
        }
    }

    // Resample onto x_out (and apply sub_circle_shift if active!)
    if (sub_circle_shift != 0.0 && n_out >= 2) {
        std::vector<double> res_tmp;
        if (u_grid.size() == n_out) {
            bool match = true;
            for (std::size_t i = 0; i < n_out; ++i) {
                if (std::abs(u_grid[i] - x_out[i]) > 1e-12 + 1e-10 * std::abs(x_out[i])) {
                    match = false;
                    break;
                }
            }
            if (match) {
                res_tmp.assign(result_u.begin(), result_u.end());
            } else {
                res_tmp.resize(n_out);
                linear_interp_grid(x_out, n_out, u_grid.data(), result_u.data(), result_u.size(), res_tmp.data(), 0.0);
            }
        } else {
            res_tmp.resize(n_out);
            linear_interp_grid(x_out, n_out, u_grid.data(), result_u.data(), result_u.size(), res_tmp.data(), 0.0);
        }
        linear_interp_grid(x_out, n_out, x_out, res_tmp.data(), n_out, out_res.data(), sub_circle_shift);
        return;
    }

    if (u_grid.size() == n_out) {
        bool match = true;
        for (std::size_t i = 0; i < n_out; ++i) {
            if (std::abs(u_grid[i] - x_out[i]) > 1e-12 + 1e-10 * std::abs(x_out[i])) {
                match = false;
                break;
            }
        }
        if (match) {
            out_res.assign(result_u.begin(), result_u.end());
            return;
        }
    }
    linear_interp_grid(x_out, n_out, u_grid.data(), result_u.data(), result_u.size(), out_res.data(), 0.0);
}

// ---------------------------------------------------------------------------
// ymin_ref_peak_max helpers (exact match to simulator.py:5982, 6369)
// ---------------------------------------------------------------------------

inline std::pair<bool, double> compute_single_line_ymin_ref_peak_max(
    const double* x_local, std::size_t n_loc,
    double x0, double eff_pk_step, double rs_mm, double rp_mm,
    const PeakTypeData& pt_r, const std::vector<ConvOpDesc>& ops_r,
    double comp_lor, double comp_gauss, double lh_ratio,
    double ymin_on_ymax, const double* shat_data, const PrecomputedKernelView* pre_kerns
) {
    if (ymin_on_ymax <= 0.0 || ops_r.empty() || n_loc == 0) {
        return {false, 0.0};
    }
    thread_local std::vector<double> ref_grid_buf;
    const double step_r = std::max(eff_pk_step, 1e-4);
    const double hw_r = std::min(1.5, std::max(0.25, 0.5 * (x_local[n_loc - 1] - x_local[0])));
    const int n_r = std::min(static_cast<int>(std::ceil(hw_r / step_r)), 200);
    const std::size_t n_ref = static_cast<std::size_t>(2 * n_r + 1);
    ref_grid_buf.resize(n_ref);
    for (int i = -n_r; i <= n_r; ++i) {
        ref_grid_buf[static_cast<std::size_t>(i + n_r)] = x0 + static_cast<double>(i) * step_r;
    }
    const double* ref_grid = ref_grid_buf.data();

    thread_local std::vector<ConvOpDesc> hat_ops;
    hat_ops.clear();
    for (const auto& op : ops_r) {
        if (op.kind == ConvOpKind::HAT) hat_ops.push_back(op);
    }
    thread_local std::vector<double> raw_prof, conv_prof, tmp_buf;
    raw_prof.clear();
    conv_prof.clear();
    bool can_reuse_raw = false;
    if (!hat_ops.empty()) {
        convolve_peak_pipeline_impl(
            ref_grid, n_ref, nullptr, hat_ops, x0, eff_pk_step, rs_mm, rp_mm, pt_r,
            comp_lor, comp_gauss, lh_ratio, false, 1.0, false, 0.0, false, 0.0,
            {}, shat_data, pre_kerns, false, raw_prof);
    } else {
        const double tot_w = std::abs(comp_lor + pt_r.lor_fwhm) +
                             std::abs(comp_gauss + pt_r.gauss_fwhm) +
                             std::abs(pt_r.p[0]);
        if ((pt_r.kind == PeakKind::FP || pt_r.kind == PeakKind::PV) && tot_w >= 0.9 * eff_pk_step) {
            raw_prof.resize(n_ref);
            eval_peak_type(pt_r, ref_grid, n_ref, x0, comp_lor, comp_gauss, lh_ratio, raw_prof.data(), tmp_buf);
            can_reuse_raw = (tot_w <= 0.25 && !pt_r.numerical_area && hw_r >= 1.49);
        } else {
            convolve_peak_pipeline_impl(
                ref_grid, n_ref, nullptr, {}, x0, eff_pk_step, rs_mm, rp_mm, pt_r,
                comp_lor, comp_gauss, lh_ratio, false, 1.0, false, 0.0, false, 0.0,
                {}, shat_data, pre_kerns, false, raw_prof);
        }
    }
    convolve_peak_pipeline_impl(
        ref_grid, n_ref, can_reuse_raw ? raw_prof.data() : nullptr, ops_r, x0, eff_pk_step, rs_mm, rp_mm, pt_r,
        comp_lor, comp_gauss, lh_ratio, false, 1.0, false, 0.0, false, 0.0,
        {}, shat_data, pre_kerns, true, conv_prof);

    double max_raw = 0.0, max_conv = 0.0;
    for (double v : raw_prof) max_raw = std::max(max_raw, v);
    for (double v : conv_prof) max_conv = std::max(max_conv, v);
    const double ref_val = 0.5 * max_raw + 0.5 * max_conv;
    return {ref_val > 0.0, ref_val};
}

inline std::pair<bool, double> compute_cluster_ymin_ref_peak_max(
    std::size_t k_line, std::size_t n_em_lines,
    const double* em_lo, const double* em_w, const double* comp_lors, const double* comp_gausss,
    const double* lh_ratios, double lam_ref, double ymin_on_ymax,
    const PeakTypeData& pt_r, double th2_deg
) {
    if (ymin_on_ymax <= 0.0 || n_em_lines <= 1) return {false, 0.0};
    const double lo_k = em_lo[k_line];
    const double lam_scale = std::max(std::abs(lam_ref), 1e-9);
    int cluster_cnt = 0;
    for (std::size_t j = 0; j < n_em_lines; ++j) {
        if (std::abs(em_lo[j] - lo_k) / lam_scale <= 0.02) ++cluster_cnt;
    }
    if (cluster_cnt <= 1) return {false, 0.0};
    const double w_k = std::abs(em_w[k_line]);
    if (w_k <= 1e-30) return {false, 0.0};

    double m_cluster = 0.0;
    std::vector<double> tmp_buf;
    for (std::size_t j = 0; j < n_em_lines; ++j) {
        if (std::abs(em_lo[j] - lo_k) / lam_scale > 0.02) continue;
        const double w_j = std::abs(em_w[j]);
        if (w_j <= 0.0) continue;
        const double c_l = comp_lors[j];
        const double c_g = comp_gausss[j];
        if (pt_r.kind == PeakKind::FP &&
            c_l + std::abs(pt_r.lor_fwhm) <= 1e-12 &&
            c_g + std::abs(pt_r.gauss_fwhm) <= 1e-12) {
            continue;
        }
        double h_j = 0.0;
        eval_peak_type(pt_r, &th2_deg, 1, th2_deg, c_l, c_g, lh_ratios[j], &h_j, tmp_buf);
        m_cluster = std::max(m_cluster, w_j * h_j);
    }
    if (m_cluster <= 0.0) return {false, 0.0};
    return {true, m_cluster / w_k};
}

// ---------------------------------------------------------------------------
// Local half-window & grid bounds (exact match to simulator.py:5942, 6048)
// ---------------------------------------------------------------------------

inline double estimate_local_half_window(
    const PeakTypeData& pt_r,
    const std::vector<ConvOpDesc>& ops_r,
    double max_wppm_th2_range,
    double comp_lor,
    double comp_gauss,
    double lh_ratio,
    double tth_k,
    double rs_mm,
    double ymin_on_ymax,
    bool unbounded_x,
    double min_step,
    double pk_step_dx = 0.0,
    bool has_real_ymin = false
) noexcept {
    double lor_w = std::abs(comp_lor) + std::abs(pt_r.lor_fwhm);
    double gauss_w = std::hypot(comp_gauss, pt_r.gauss_fwhm);
    if (pt_r.kind == PeakKind::PV) {
        const double pv_w = std::abs(pt_r.p[0]) * std::abs(lh_ratio);
        if (pt_r.p[1] > 0.0) {
            lor_w += pv_w;
        } else {
            gauss_w = std::hypot(gauss_w, pv_w);
        }
    } else if (pt_r.kind == PeakKind::SPV || pt_r.kind == PeakKind::PVII || pt_r.kind == PeakKind::SPVII) {
        lor_w += std::max(std::abs(pt_r.p[0]), std::abs(pt_r.p[1])) * std::abs(lh_ratio);
    }
    const double lor_wing = (lor_w > 0.0) ? (0.5 * lor_w * std::sqrt(std::max(1.0 / std::max(ymin_on_ymax, 1e-6) - 1.0, 1.0))) : 0.0;
    const bool tight_ymin_gauss = (
        has_real_ymin
        && ymin_on_ymax > 0.0
        && ops_r.empty()
        && max_wppm_th2_range <= 0.0
        && !pt_r.numerical_area
        && !unbounded_x
    );
    const double gauss_wing = tight_ymin_gauss
        ? (gauss_w * std::sqrt(std::max(1.0, -std::log(std::max(ymin_on_ymax * 0.2, 1e-12)) / kG2)))
        : (5.0 * gauss_w);
    const double eff_dx = (pk_step_dx > 0.0) ? pk_step_dx : min_step;
    double fpa_pad = 0.0;
    for (const auto& op : ops_r) fpa_pad += estimate_op_half_width(op, tth_k, rs_mm, eff_dx);
    const bool tight_gauss_win = (
        ops_r.empty()
        && max_wppm_th2_range <= 0.0
        && !pt_r.numerical_area
        && lor_w <= 1e-4
        && !unbounded_x
    );
    const double pad_hw = (tight_gauss_win && tight_ymin_gauss) ? 0.02 : (tight_gauss_win ? 0.15 : 0.5);
    const double raw_span = std::max(lor_wing, gauss_wing) + fpa_pad + pad_hw;
    const double non_fp_cap = (
        lor_w > 1.0
        || (
            ops_r.empty() && max_wppm_th2_range <= 0.0 && !pt_r.numerical_area
            && (pt_r.kind == PeakKind::PV || pt_r.kind == PeakKind::SPV || pt_r.kind == PeakKind::PVII || pt_r.kind == PeakKind::SPVII)
        )
    ) ? 60.0 : 18.0;
    const double min_hw = (tight_gauss_win && tight_ymin_gauss) ? 0.15 : (tight_gauss_win ? 0.35 : 1.5);
    double half_win = (unbounded_x || fpa_pad > 18.0)
        ? std::max({1.5, 2.0 * min_step, raw_span})
        : std::max(min_hw, std::min(raw_span, non_fp_cap));
    if (max_wppm_th2_range > 0.0) {
        half_win = std::max(half_win, raw_span + max_wppm_th2_range);
    }
    return half_win;
}

inline void grid_uniform_params(const double* x_eval, std::size_t n_x, bool& is_unif, double& x0_g, double& inv_dx) noexcept {
    if (n_x < 2) {
        is_unif = false;
        x0_g = 0.0;
        inv_dx = 0.0;
        return;
    }
    const double dx0 = x_eval[1] - x_eval[0];
    if (dx0 <= 0.0) {
        is_unif = false;
        x0_g = 0.0;
        inv_dx = 0.0;
        return;
    }
    const double tol = 1e-10 + 1e-7 * std::abs(dx0);
    for (std::size_t i = 1; i + 1 < n_x; ++i) {
        if (std::abs((x_eval[i + 1] - x_eval[i]) - dx0) > tol) {
            is_unif = false;
            x0_g = 0.0;
            inv_dx = 0.0;
            return;
        }
    }
    is_unif = true;
    x0_g = x_eval[0];
    inv_dx = 1.0 / dx0;
}

inline std::pair<std::int64_t, std::int64_t> fast_bounds(
    const double* x_eval, std::size_t n_x, double lo_val, double hi_val,
    bool is_unif, double x0_g, double inv_dx
) noexcept {
    const std::int64_t nx_i = static_cast<std::int64_t>(n_x);
    if (!is_unif) {
        const auto i_lo = static_cast<std::int64_t>(std::lower_bound(x_eval, x_eval + n_x, lo_val) - x_eval);
        const auto i_hi = static_cast<std::int64_t>(std::upper_bound(x_eval, x_eval + n_x, hi_val) - x_eval);
        return {i_lo, i_hi};
    }
    std::int64_t i_lo = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::ceil((lo_val - x0_g) * inv_dx)), 0, nx_i);
    while (i_lo > 0 && x_eval[i_lo - 1] >= lo_val) --i_lo;
    while (i_lo < nx_i && x_eval[i_lo] < lo_val) ++i_lo;

    std::int64_t i_hi = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((hi_val - x0_g) * inv_dx)) + 1, 0, nx_i);
    while (i_hi > 0 && x_eval[i_hi - 1] > hi_val) --i_hi;
    while (i_hi < nx_i && x_eval[i_hi] <= hi_val) ++i_hi;
    return {i_lo, i_hi};
}

// ---------------------------------------------------------------------------
// WPPM analytical ln-normal & s-space FFT convolution
// ---------------------------------------------------------------------------

inline std::uint64_t wppm_hash_mix(std::uint64_t h, std::uint64_t x) noexcept {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline std::uint64_t wppm_hash_dbl(std::uint64_t h, double d) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(double));
    return wppm_hash_mix(h, bits);
}

struct WppmSGridSetup {
    bool early_exit = false;
    bool return_zeros = false;
    double out_lo = 0.0;
    double out_hi = 0.0;
    double dx = 0.0;
    double area_in = 0.0;
    std::size_t n_fft = 0;
    std::size_t n_act = 0;
    std::vector<double> s_grid;
    std::vector<std::complex<double>> y_s_rfft;
    std::vector<double> l_act;
};

struct WppmShapeOutEntry {
    bool valid = false;
    std::size_t n_l = 0;
    double dl = 0.0, l_last = 0.0;
    double mu = 0.0, sigma = 0.0, kc = 0.0;
    double h0 = 0.0, h1 = 0.0, h2 = 0.0, h3 = 0.0, l_max = 0.0, break_on_small = 0.0;
    std::vector<double> out;
};

struct WppmLnCacheEntry {
    bool valid = false;
    std::size_t n_l = 0;
    double dl = 0.0, l_last = 0.0, kc = 0.0, l_max = 0.0;
    std::size_t i_hi = 0;
    std::vector<double> ln_kcl;
};

struct WppmGridCacheEntry {
    bool valid = false;
    std::uint64_t y_hash = 0;
    std::size_t n_x = 0;
    double x0_g = 0.0, x1_g = 0.0, x_end = 0.0;
    double x0_f = 0.0, lam_a = 0.0, l_max_f = 0.0, th2_rng_f = 0.0, min_th2 = 0.0;
    bool min_th2_nan = true;
    std::vector<double> y_copy;
    std::shared_ptr<const WppmSGridSetup> setup;
};

struct WppmXCosEntry {
    bool valid = false;
    std::size_t n_x = 0;
    double x0_g = 0.0, x1_g = 0.0, x_end = 0.0;
    double out_lo = 0.0, out_hi = 0.0, dx = 0.0, lam_a = 0.0;
    bool has_cos = false, has_full = false;
    std::vector<std::size_t> m_idx;
    std::vector<double> s_mask, cos_mask;
    std::vector<double> s_full, cos_full;
};

struct WppmTlsCache {
    static constexpr std::size_t kSlots = 256;
    std::array<WppmShapeOutEntry, kSlots> out_ring;
    std::array<WppmLnCacheEntry, kSlots> ln_ring;
    std::array<WppmGridCacheEntry, kSlots> grid_ring;
    std::array<WppmXCosEntry, kSlots> xc_ring;
    std::size_t out_evict = 0;
    std::size_t ln_evict = 0;
    std::size_t grid_evict = 0;
    std::size_t xc_evict = 0;
};

inline WppmTlsCache& get_wppm_tls() {
    static thread_local std::unique_ptr<WppmTlsCache> tl_wppm;
    if (!tl_wppm) tl_wppm = std::make_unique<WppmTlsCache>();
    return *tl_wppm;
}

inline void eval_wppm_ln_normal_shape_ft(
    const double* l_nm, std::size_t n_l,
    double mu, double sigma, double kc,
    double h0, double h1, double h2, double h3, double l_max,
    double* out,
    double break_on_small = 0.0
) {
    if (sigma <= 0.0 || !std::isfinite(sigma)) throw std::invalid_argument("WPPM sigma must be finite and > 0");
    if (l_max <= 0.0 || !std::isfinite(l_max)) throw std::invalid_argument("WPPM l_max must be finite and > 0");
    if (kc <= 0.0 || !std::isfinite(kc)) throw std::invalid_argument("WPPM Kc must be finite and > 0");

    if (n_l == 0) return;

    WppmTlsCache& w_tls = get_wppm_tls();
    const double dl_key = (n_l >= 2) ? l_nm[1] : l_nm[0];
    std::uint64_t out_h = static_cast<std::uint64_t>(n_l);
    out_h = wppm_hash_dbl(out_h, dl_key);
    out_h = wppm_hash_dbl(out_h, l_nm[n_l - 1]);
    out_h = wppm_hash_dbl(out_h, mu);
    out_h = wppm_hash_dbl(out_h, sigma);
    out_h = wppm_hash_dbl(out_h, kc);
    out_h = wppm_hash_dbl(out_h, h0);
    out_h = wppm_hash_dbl(out_h, h1);
    out_h = wppm_hash_dbl(out_h, h2);
    out_h = wppm_hash_dbl(out_h, h3);
    out_h = wppm_hash_dbl(out_h, l_max);
    out_h = wppm_hash_dbl(out_h, break_on_small);
    const std::size_t out_slot0 = static_cast<std::size_t>(out_h) & (WppmTlsCache::kSlots - 1U);
    const std::size_t out_slot1 = (out_slot0 + 1U) & (WppmTlsCache::kSlots - 1U);
    for (std::size_t si : {out_slot0, out_slot1}) {
        const auto& ce = w_tls.out_ring[si];
        if (ce.valid && ce.n_l == n_l && ce.dl == dl_key && ce.l_last == l_nm[n_l - 1]
            && ce.mu == mu && ce.sigma == sigma && ce.kc == kc
            && ce.h0 == h0 && ce.h1 == h1 && ce.h2 == h2 && ce.h3 == h3 && ce.l_max == l_max
            && ce.break_on_small == break_on_small
            && ce.out.size() == n_l) {
            std::memcpy(out, ce.out.data(), n_l * sizeof(double));
            return;
        }
    }

    auto m_mom = [&](int n) noexcept -> double {
        return std::exp(std::min(static_cast<double>(n) * mu + 0.5 * static_cast<double>(n * n) * sigma, 600.0));
    };
    const double m0 = m_mom(0), m1 = m_mom(1), m2 = m_mom(2), m3 = m_mom(3);
    const double norm_a0 = 2.0 * h0 * m3;
    std::fill(out, out + n_l, 0.0);
    if (std::abs(norm_a0) <= 1e-30) return;

    std::uint64_t ln_h = static_cast<std::uint64_t>(n_l);
    ln_h = wppm_hash_dbl(ln_h, dl_key);
    ln_h = wppm_hash_dbl(ln_h, l_nm[n_l - 1]);
    ln_h = wppm_hash_dbl(ln_h, kc);
    ln_h = wppm_hash_dbl(ln_h, l_max);
    const std::size_t ln_slot0 = static_cast<std::size_t>(ln_h) & (WppmTlsCache::kSlots - 1U);
    const std::size_t ln_slot1 = (ln_slot0 + 1U) & (WppmTlsCache::kSlots - 1U);
    const WppmLnCacheEntry* ln_hit = nullptr;
    for (std::size_t si : {ln_slot0, ln_slot1}) {
        const auto& le = w_tls.ln_ring[si];
        if (le.valid && le.n_l == n_l && le.dl == dl_key && le.l_last == l_nm[n_l - 1] && le.kc == kc && le.l_max == l_max) {
            ln_hit = &le;
            break;
        }
    }
    if (ln_hit == nullptr) {
        std::size_t dst_slot = !w_tls.ln_ring[ln_slot0].valid ? ln_slot0
            : (!w_tls.ln_ring[ln_slot1].valid ? ln_slot1 : ((w_tls.ln_evict++ & 1U) ? ln_slot1 : ln_slot0));
        WppmLnCacheEntry& dst = w_tls.ln_ring[dst_slot];
        dst.valid = true;
        dst.n_l = n_l;
        dst.dl = dl_key;
        dst.l_last = l_nm[n_l - 1];
        dst.kc = kc;
        dst.l_max = l_max;
        dst.ln_kcl.resize(n_l);
        std::size_t i_hi = 0;
        for (std::size_t i = 0; i < n_l; ++i) {
            const double lv = l_nm[i];
            if (lv > 0.0 && lv <= l_max) {
                dst.ln_kcl[i] = std::log(kc * lv);
                i_hi = i + 1;
            } else {
                dst.ln_kcl[i] = 0.0;
            }
        }
        dst.i_hi = i_hi;
        ln_hit = &dst;
    }

    const double inv_den = 1.0 / (sigma * kSqrt2);
    const double sig2 = sigma * sigma;
    const double s3 = mu + 3.0 * sig2;
    const double s2 = mu + 2.0 * sig2;
    const double s1 = mu + 1.0 * sig2;
    const double inv_norm = 1.0 / norm_a0;
    const double* ln_p = ln_hit->ln_kcl.data();
    const std::size_t i_hi = ln_hit->i_hi;
    double break_thresh = 0.0;
    const bool use_early_break = (break_on_small > 0.0);
    for (std::size_t i = 0; i < i_hi; ++i) {
        const double lv = l_nm[i];
        if (lv == 0.0) {
            out[i] = 1.0;
        } else if (lv > 0.0 && lv <= l_max) {
            const double ln_kcl = ln_p[i];
            const double q0 = h0 * std::erfc((ln_kcl - s3) * inv_den) * m3;
            const double q1 = h1 * std::erfc((ln_kcl - s2) * inv_den) * lv * m2;
            const double q2 = h2 * std::erfc((ln_kcl - s1) * inv_den) * (lv * lv) * m1;
            const double q3 = h3 * std::erfc((ln_kcl - mu) * inv_den) * (lv * lv * lv) * m0;
            const double ov = (q0 + q1 + q2 + q3) * inv_norm;
            out[i] = ov;
            if (use_early_break && i >= 1 && ov < break_thresh) {
                break;
            }
        }
        if (i == 0 && use_early_break) {
            if (std::abs(out[0]) <= 1e-30) {
                break;
            }
            break_thresh = out[0] * break_on_small;
        }
    }

    if (n_l <= 32768) {
        std::size_t dst_slot = !w_tls.out_ring[out_slot0].valid ? out_slot0
            : (!w_tls.out_ring[out_slot1].valid ? out_slot1 : ((w_tls.out_evict++ & 1U) ? out_slot1 : out_slot0));
        WppmShapeOutEntry& dst = w_tls.out_ring[dst_slot];
        dst.valid = true;
        dst.n_l = n_l;
        dst.dl = dl_key;
        dst.l_last = l_nm[n_l - 1];
        dst.mu = mu; dst.sigma = sigma; dst.kc = kc;
        dst.h0 = h0; dst.h1 = h1; dst.h2 = h2; dst.h3 = h3; dst.l_max = l_max;
        dst.break_on_small = break_on_small;
        dst.out.assign(out, out + n_l);
    }
}

inline std::shared_ptr<const WppmSGridSetup> wppm_setup_s_grid(
    const double* x, const double* y, std::size_t n_x,
    double x0_f, double lam_a, double l_max_f, double th2_rng_f, double min_th2_or_nan
) {
    const double lam_nm = 0.1 * lam_a;
    if (!std::isfinite(lam_nm) || lam_nm <= 0.0) throw std::invalid_argument("lam_a must be finite and > 0");
    if (!std::isfinite(l_max_f) || l_max_f <= 0.0) throw std::invalid_argument("WPPM_L_max must be finite and > 0");
    if (!std::isfinite(th2_rng_f) || th2_rng_f <= 0.0) throw std::invalid_argument("WPPM_th2_range must be finite and > 0");

    if (n_x < 2 || (!std::isnan(min_th2_or_nan) && x0_f < min_th2_or_nan)) {
        auto st = std::make_shared<WppmSGridSetup>();
        st->early_exit = true;
        st->return_zeros = false;
        return st;
    }

    const double dx = std::abs(x[1] - x[0]);
    if (dx <= 0.0) throw std::invalid_argument("x grid spacing must be positive");

    WppmTlsCache& w_tls = get_wppm_tls();
    const bool min_nan = std::isnan(min_th2_or_nan);
    std::uint64_t sg_h = static_cast<std::uint64_t>(n_x);
    sg_h = wppm_hash_dbl(sg_h, x[0]);
    sg_h = wppm_hash_dbl(sg_h, x[1]);
    sg_h = wppm_hash_dbl(sg_h, x[n_x - 1]);
    sg_h = wppm_hash_dbl(sg_h, x0_f);
    sg_h = wppm_hash_dbl(sg_h, lam_a);
    sg_h = wppm_hash_dbl(sg_h, l_max_f);
    sg_h = wppm_hash_dbl(sg_h, th2_rng_f);
    if (!min_nan) sg_h = wppm_hash_dbl(sg_h, min_th2_or_nan);
    const std::size_t y_stride = std::max<std::size_t>(1, n_x / 32);
    for (std::size_t yi = 0; yi < n_x; yi += y_stride) {
        if (y[yi] != 0.0) sg_h = wppm_hash_dbl(sg_h ^ static_cast<std::uint64_t>(yi), y[yi]);
    }
    const std::size_t sg_slot0 = static_cast<std::size_t>(sg_h) & (WppmTlsCache::kSlots - 1U);
    const std::size_t sg_slot1 = (sg_slot0 + 1U) & (WppmTlsCache::kSlots - 1U);
    for (std::size_t si : {sg_slot0, sg_slot1}) {
        const auto& ce = w_tls.grid_ring[si];
        if (ce.valid && ce.y_hash == sg_h && ce.n_x == n_x && ce.x0_g == x[0] && ce.x1_g == x[1] && ce.x_end == x[n_x - 1]
            && ce.x0_f == x0_f && ce.lam_a == lam_a && ce.l_max_f == l_max_f
            && ce.th2_rng_f == th2_rng_f && ce.min_th2_nan == min_nan
            && (min_nan || ce.min_th2 == min_th2_or_nan)
            && ce.y_copy.size() == n_x
            && std::equal(y, y + n_x, ce.y_copy.data())) {
            return ce.setup;
        }
    }

    auto st_ptr = std::make_shared<WppmSGridSetup>();
    WppmSGridSetup& st = *st_ptr;
    st.dx = dx;

    double y_supp_lo = std::numeric_limits<double>::infinity();
    double y_supp_hi = -std::numeric_limits<double>::infinity();
    double y_sum = 0.0;
    bool any_nz = false;
    for (std::size_t i = 0; i < n_x; ++i) {
        const double yv = y[i];
        y_sum += yv;
        if (yv != 0.0) {
            any_nz = true;
            y_supp_lo = std::min(y_supp_lo, x[i]);
            y_supp_hi = std::max(y_supp_hi, x[i]);
        }
    }
    if (!any_nz) {
        st.early_exit = true;
        st.return_zeros = true;
        return st_ptr;
    }
    st.area_in = y_sum * dx;

    double out_lo = std::max(0.01, y_supp_lo - th2_rng_f - 1e-12);
    if (!std::isnan(min_th2_or_nan)) out_lo = std::max(out_lo, min_th2_or_nan);
    const double out_hi = std::min(179.99, y_supp_hi + th2_rng_f + 1e-12);
    if (out_hi <= out_lo) {
        st.early_exit = true;
        st.return_zeros = false;
        return st_ptr;
    }
    st.out_lo = out_lo;
    st.out_hi = out_hi;

    const double th0 = 0.5 * x0_f * kDegToRad;
    const double s0 = 2.0 * std::sin(th0) / lam_nm;
    const double s_lo = 2.0 * std::sin(0.5 * out_lo * kDegToRad) / lam_nm;
    const double s_hi = 2.0 * std::sin(0.5 * out_hi * kDegToRad) / lam_nm;
    const double s_half = std::max({s0 - s_lo, s_hi - s0, 1e-4});

    const double dx_ds = std::min(dx, 0.005);
    const double ds_nom = dx_ds * kDegToRad * std::max(std::abs(std::cos(th0)), 0.05) / lam_nm;
    const double ds = std::min(ds_nom, 0.002);
    const std::size_t m_pts = std::max<std::size_t>(64, static_cast<std::size_t>(std::ceil(2.0 * s_half / ds)) + 5);
    const std::size_t n_fft = std::max<std::size_t>(256, pocketfft::detail::next_pow2(2 * m_pts));
    st.n_fft = n_fft;

    st.s_grid.resize(n_fft);
    const std::int64_t half_nfft = static_cast<std::int64_t>(n_fft / 2);
    std::vector<double> y_s(n_fft, 0.0);
    std::vector<double> x_from_s;
    std::vector<std::size_t> valid_idx;
    std::vector<double> cos_s_vec;
    x_from_s.reserve(n_fft);
    valid_idx.reserve(n_fft);
    cos_s_vec.reserve(n_fft);

    for (std::size_t i = 0; i < n_fft; ++i) {
        const double sg = s0 + static_cast<double>(static_cast<std::int64_t>(i) - half_nfft) * ds;
        st.s_grid[i] = sg;
        const double sin_th_s = 0.5 * lam_nm * sg;
        if (sin_th_s > 0.0 && sin_th_s < 1.0) {
            const double th_s = std::asin(sin_th_s);
            x_from_s.push_back(2.0 * th_s * kRadToDeg);
            valid_idx.push_back(i);
            cos_s_vec.push_back(std::max(std::cos(th_s), 1e-6));
        }
    }
    if (!valid_idx.empty()) {
        std::vector<double> y_interp(valid_idx.size());
        linear_interp_grid(x_from_s.data(), x_from_s.size(), x, y, n_x, y_interp.data(), 0.0);
        const double num = kRadToDeg * lam_nm;
        for (std::size_t q = 0; q < valid_idx.size(); ++q) {
            y_s[valid_idx[q]] = y_interp[q] * (num / cos_s_vec[q]);
        }
    }

    const std::size_t n_rfft = n_fft / 2 + 1;
    st.y_s_rfft.resize(n_rfft);
    pocketfft::rfft_1d(y_s.data(), n_fft, n_fft, st.y_s_rfft.data());

    const double dl = 1.0 / (static_cast<double>(n_fft) * ds);
    const std::size_t max_k = static_cast<std::size_t>(std::floor(l_max_f / dl));
    const std::size_t n_act = std::min(n_rfft, max_k + 1);
    st.n_act = n_act;
    st.l_act.resize(n_act);
    for (std::size_t k = 0; k < n_act; ++k) {
        st.l_act[k] = static_cast<double>(k) * dl;
    }
    if (n_x <= 65536) {
        const std::size_t dst_slot = !w_tls.grid_ring[sg_slot0].valid ? sg_slot0
            : (!w_tls.grid_ring[sg_slot1].valid ? sg_slot1 : ((w_tls.grid_evict++ & 1U) ? sg_slot1 : sg_slot0));
        WppmGridCacheEntry& entry = w_tls.grid_ring[dst_slot];
        entry.valid = true;
        entry.y_hash = sg_h;
        entry.n_x = n_x;
        entry.x0_g = x[0];
        entry.x1_g = x[1];
        entry.x_end = x[n_x - 1];
        entry.x0_f = x0_f;
        entry.lam_a = lam_a;
        entry.l_max_f = l_max_f;
        entry.th2_rng_f = th2_rng_f;
        entry.min_th2 = min_th2_or_nan;
        entry.min_th2_nan = min_nan;
        entry.y_copy.assign(y, y + n_x);
        entry.setup = st_ptr;
    }
    return st_ptr;
}

inline void wppm_finish_conv_impl(
    const double* x, std::size_t n_x,
    double dx, double lam_a, double out_lo, double out_hi,
    std::size_t n_fft, const double* s_grid,
    const std::complex<double>* y_s_rfft,
    const double* h_re, const double* h_im_opt, std::size_t n_act,
    double break_on_small, bool correct_is, double ft_min, bool normalize, double area_in,
    double* y_out
) {
    const double lam_nm = 0.1 * lam_a;
    const std::size_t n_rfft = n_fft / 2 + 1;
    thread_local std::vector<std::complex<double>> prod;
    thread_local std::vector<std::complex<double>> vals;
    thread_local std::vector<double> y_s_conv;
    thread_local std::vector<double> s_mask, p_mask;
    thread_local std::vector<std::size_t> m_idx;
    thread_local std::vector<double> s_full, cos_full, p_full;

    prod.assign(n_rfft, std::complex<double>(0.0, 0.0));

    if (n_act > 0) {
        vals.resize(n_act);
        for (std::size_t k = 0; k < n_act; ++k) {
            vals[k] = std::complex<double>(h_re[k], h_im_opt ? h_im_opt[k] : 0.0);
        }
        const double dc = vals[0].real();
        if (std::abs(dc) > 1e-30) {
            const double inv_dc = 1.0 / dc;
            for (auto& v : vals) v *= inv_dc;
        }
        if (break_on_small > 0.0 && n_act > 1) {
            std::size_t cut = n_act;
            for (std::size_t k = 1; k < n_act; ++k) {
                const bool small = (h_im_opt == nullptr)
                    ? (vals[k].real() < break_on_small)
                    : (std::abs(vals[k]) < break_on_small);
                if (small) {
                    cut = k;
                    break;
                }
            }
            for (std::size_t k = cut; k < n_act; ++k) {
                vals[k] = std::complex<double>(0.0, 0.0);
            }
        }
        if (ft_min > 0.0) {
            for (std::size_t k = 0; k < n_act; ++k) {
                const bool keep = (h_im_opt == nullptr)
                    ? (vals[k].real() >= ft_min)
                    : (std::abs(vals[k]) >= ft_min);
                if (!keep) vals[k] = std::complex<double>(0.0, 0.0);
            }
        }
        for (std::size_t k = 0; k < n_act; ++k) {
            prod[k] = y_s_rfft[k] * vals[k];
        }
    }

    y_s_conv.resize(n_fft);
    pocketfft::irfft_1d(prod.data(), n_fft, y_s_conv.data());

    std::fill(y_out, y_out + n_x, 0.0);
    const double x_g0 = (n_x > 0) ? x[0] : 0.0;
    const double x_g1 = (n_x > 1) ? x[1] : x_g0;
    const double x_gend = (n_x > 0) ? x[n_x - 1] : 0.0;
    WppmTlsCache& w_tls = get_wppm_tls();
    const bool need_full = (normalize && std::abs(area_in) > 0.0);
    std::uint64_t xc_h = static_cast<std::uint64_t>(n_x);
    xc_h = wppm_hash_dbl(xc_h, x_g0);
    xc_h = wppm_hash_dbl(xc_h, x_g1);
    xc_h = wppm_hash_dbl(xc_h, x_gend);
    xc_h = wppm_hash_dbl(xc_h, out_lo);
    xc_h = wppm_hash_dbl(xc_h, out_hi);
    xc_h = wppm_hash_dbl(xc_h, dx);
    xc_h = wppm_hash_dbl(xc_h, lam_a);
    const std::size_t xc_slot0 = static_cast<std::size_t>(xc_h) & (WppmTlsCache::kSlots - 1U);
    const std::size_t xc_slot1 = (xc_slot0 + 1U) & (WppmTlsCache::kSlots - 1U);
    const WppmXCosEntry* xc_hit = nullptr;
    for (std::size_t si : {xc_slot0, xc_slot1}) {
        const auto& ce = w_tls.xc_ring[si];
        if (ce.valid && ce.n_x == n_x && ce.x0_g == x_g0 && ce.x1_g == x_g1 && ce.x_end == x_gend
            && ce.out_lo == out_lo && ce.out_hi == out_hi && ce.dx == dx && ce.lam_a == lam_a
            && (!correct_is || ce.has_cos) && (!need_full || ce.has_full)) {
            xc_hit = &ce;
            break;
        }
    }
    if (xc_hit == nullptr) {
        const std::size_t dst_slot = !w_tls.xc_ring[xc_slot0].valid ? xc_slot0
            : (!w_tls.xc_ring[xc_slot1].valid ? xc_slot1 : ((w_tls.xc_evict++ & 1U) ? xc_slot1 : xc_slot0));
        WppmXCosEntry& dst = w_tls.xc_ring[dst_slot];
        dst.valid = true;
        dst.n_x = n_x;
        dst.x0_g = x_g0; dst.x1_g = x_g1; dst.x_end = x_gend;
        dst.out_lo = out_lo; dst.out_hi = out_hi; dst.dx = dx; dst.lam_a = lam_a;
        dst.has_cos = correct_is;
        dst.has_full = need_full;
        dst.m_idx.clear();
        dst.s_mask.clear();
        dst.cos_mask.clear();
        for (std::size_t i = 0; i < n_x; ++i) {
            if (x[i] >= out_lo && x[i] <= out_hi) {
                const double th_x = 0.5 * x[i] * kDegToRad;
                dst.s_mask.push_back(2.0 * std::sin(th_x) / lam_nm);
                if (correct_is) dst.cos_mask.push_back(std::cos(th_x));
                dst.m_idx.push_back(i);
            }
        }
        dst.s_full.clear();
        dst.cos_full.clear();
        if (need_full) {
            const double span_full = out_hi + 0.5 * dx - out_lo;
            const std::size_t n_full = (span_full > 0.0) ? static_cast<std::size_t>(std::ceil(span_full / dx)) : 0;
            dst.s_full.reserve(n_full);
            if (correct_is) dst.cos_full.reserve(n_full);
            for (std::size_t m = 0; m < n_full; ++m) {
                const double xf = out_lo + static_cast<double>(m) * dx;
                const double th_f = 0.5 * xf * kDegToRad;
                dst.s_full.push_back(2.0 * std::sin(th_f) / lam_nm);
                if (correct_is) dst.cos_full.push_back(std::cos(th_f));
            }
        }
        xc_hit = &dst;
    }

    if (!xc_hit->m_idx.empty()) {
        p_mask.resize(xc_hit->m_idx.size());
        linear_interp_grid(xc_hit->s_mask.data(), xc_hit->s_mask.size(), s_grid, y_s_conv.data(), n_fft, p_mask.data(), 0.0);
        const std::size_t nm = xc_hit->m_idx.size();
        const std::size_t* mi = xc_hit->m_idx.data();
        if (correct_is) {
            const double* cm = xc_hit->cos_mask.data();
            for (std::size_t q = 0; q < nm; ++q) y_out[mi[q]] = p_mask[q] * cm[q];
        } else {
            for (std::size_t q = 0; q < nm; ++q) y_out[mi[q]] = p_mask[q];
        }
    }

    if (need_full && !xc_hit->s_full.empty()) {
        p_full.resize(xc_hit->s_full.size());
        linear_interp_grid(xc_hit->s_full.data(), xc_hit->s_full.size(), s_grid, y_s_conv.data(), n_fft, p_full.data(), 0.0);
        double area_sum = 0.0;
        const std::size_t nf = p_full.size();
        if (correct_is) {
            const double* cf = xc_hit->cos_full.data();
            for (std::size_t q = 0; q < nf; ++q) area_sum += p_full[q] * cf[q];
        } else {
            for (std::size_t q = 0; q < nf; ++q) area_sum += p_full[q];
        }
        const double area_full = area_sum * dx;
        if (std::abs(area_full) > 1e-30) {
            const double sc = area_in / area_full;
            for (std::size_t i = 0; i < n_x; ++i) y_out[i] *= sc;
        }
    }
}

inline void wppm_ft_conv_analytical_impl(
    const double* x, const double* y, std::size_t n_x,
    double x0_f, double lam_a, double l_max_f, double th2_rng_f, double min_th2_or_nan,
    double break_on_small, bool correct_is, double ft_min, bool normalize,
    WppmShapeKind shape_kind, const double* sp,
    const double* custom_re, const double* custom_im, std::size_t n_custom,
    double* y_out
) {
    auto st_ptr = wppm_setup_s_grid(x, y, n_x, x0_f, lam_a, l_max_f, th2_rng_f, min_th2_or_nan);
    const WppmSGridSetup& st = *st_ptr;
    if (st.early_exit) {
        if (st.return_zeros) std::fill(y_out, y_out + n_x, 0.0);
        else std::copy(y, y + n_x, y_out);
        return;
    }
    thread_local std::vector<double> h_re_buf;
    const double* h_re_ptr = nullptr;
    const double* h_im_ptr = nullptr;
    if (shape_kind != WppmShapeKind::CUSTOM) {
        h_re_buf.resize(st.n_act);
        eval_wppm_ln_normal_shape_ft(
            st.l_act.data(), st.n_act,
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6], l_max_f, h_re_buf.data(),
            (ft_min <= 0.0 && break_on_small > 0.0) ? break_on_small : 0.0);
        h_re_ptr = h_re_buf.data();
    } else {
        if (n_custom < st.n_act) {
            throw std::invalid_argument("custom_re length smaller than active L bins");
        }
        h_re_ptr = custom_re;
        h_im_ptr = custom_im;
    }
    wppm_finish_conv_impl(
        x, n_x, st.dx, lam_a, st.out_lo, st.out_hi, st.n_fft, st.s_grid.data(),
        st.y_s_rfft.data(), h_re_ptr, h_im_ptr, st.n_act,
        break_on_small, correct_is, ft_min, normalize, st.area_in, y_out);
}

// ---------------------------------------------------------------------------
// Kernel 1: batch_pb_synthesize & batch_pb_synthesize_slices
// ---------------------------------------------------------------------------

void batch_pb_synthesize(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& th2_src_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& weights_arr,
    const NbArray1DConst<std::int64_t>& i_lo_arr,
    const NbArray1DConst<std::int64_t>& i_hi_arr,
    const NbArray1DConst<std::int64_t>& lo_row_arr,
    const NbArray1DConst<std::int64_t>& hi_row_arr,
    const NbArray1DConst<double>& t_arr_in,
    const NbArray2DConst<double>& prof_mat_arr,
    double u0,
    double u_max,
    double inv_dx,
    NbArray1DMut<double>& y_calc_arr
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_lines = th2_src_arr.shape(0);
    const std::size_t n_ent = prof_mat_arr.shape(0);
    const std::size_t m_cols = prof_mat_arr.shape(1);
    if (y_calc_arr.shape(0) != n_x) throw std::invalid_argument("y_calc shape mismatch");
    if (th2_off_arr.shape(0) != n_lines || weights_arr.shape(0) != n_lines ||
        i_lo_arr.shape(0) != n_lines || i_hi_arr.shape(0) != n_lines ||
        lo_row_arr.shape(0) != n_lines || hi_row_arr.shape(0) != n_lines ||
        t_arr_in.shape(0) != n_lines) {
        throw std::invalid_argument("batch_pb_synthesize line array length mismatch");
    }
    if (n_lines == 0 || n_x == 0 || m_cols == 0 || n_ent == 0) return;

    const double* x_eval = x_eval_arr.data();
    const double* th2_src = th2_src_arr.data();
    const double* th2_off = th2_off_arr.data();
    const double* weights = weights_arr.data();
    const std::int64_t* i_lo_p = i_lo_arr.data();
    const std::int64_t* i_hi_p = i_hi_arr.data();
    const std::int64_t* lo_row_p = lo_row_arr.data();
    const std::int64_t* hi_row_p = hi_row_arr.data();
    const double* t_p = t_arr_in.data();
    const double* prof_mat = prof_mat_arr.data();
    double* y_calc = y_calc_arr.data();

    nb::gil_scoped_release release;
    batch_pb_synthesize_impl(
        x_eval, n_x, th2_src, th2_off, weights,
        i_lo_p, i_hi_p, lo_row_p, hi_row_p, t_p, prof_mat,
        n_lines, n_ent, m_cols, u0, u_max, inv_dx, y_calc, true);
}

void batch_pb_synthesize_slices(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& th2_src_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& weights_arr,
    const NbArray1DConst<std::int64_t>& i_lo_arr,
    const NbArray1DConst<std::int64_t>& i_hi_arr,
    const NbArray1DConst<std::int64_t>& lo_row_arr,
    const NbArray1DConst<std::int64_t>& hi_row_arr,
    const NbArray1DConst<double>& t_arr_in,
    const NbArray2DConst<double>& prof_mat_arr,
    double u0,
    double u_max,
    double inv_dx,
    const NbArray1DConst<std::int64_t>& dst_off_arr,
    NbArray1DMut<double>& flat_bufs_arr
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_chunks = th2_src_arr.shape(0);
    const std::size_t n_ent = prof_mat_arr.shape(0);
    const std::size_t m_cols = prof_mat_arr.shape(1);
    const std::size_t n_buf = flat_bufs_arr.shape(0);
    if (th2_off_arr.shape(0) != n_chunks || weights_arr.shape(0) != n_chunks ||
        i_lo_arr.shape(0) != n_chunks || i_hi_arr.shape(0) != n_chunks ||
        lo_row_arr.shape(0) != n_chunks || hi_row_arr.shape(0) != n_chunks ||
        t_arr_in.shape(0) != n_chunks || dst_off_arr.shape(0) != n_chunks) {
        throw std::invalid_argument("batch_pb_synthesize_slices array length mismatch");
    }
    if (n_chunks == 0 || n_x == 0 || m_cols == 0 || n_ent == 0) return;

    const double* x_eval = x_eval_arr.data();
    const double* th2_src = th2_src_arr.data();
    const double* th2_off = th2_off_arr.data();
    const double* weights = weights_arr.data();
    const std::int64_t* i_lo_p = i_lo_arr.data();
    const std::int64_t* i_hi_p = i_hi_arr.data();
    const std::int64_t* lo_row_p = lo_row_arr.data();
    const std::int64_t* hi_row_p = hi_row_arr.data();
    const double* t_p = t_arr_in.data();
    const double* prof_mat = prof_mat_arr.data();
    const std::int64_t* dst_off_p = dst_off_arr.data();
    double* flat_bufs = flat_bufs_arr.data();

    const std::int64_t m_last = static_cast<std::int64_t>(m_cols) - 1;
    const double m_last_d = static_cast<double>(m_last);
    const std::int64_t nx_i = static_cast<std::int64_t>(n_x);
    const std::int64_t nent_i = static_cast<std::int64_t>(n_ent);
    const std::int64_t nbuf_i = static_cast<std::int64_t>(n_buf);

    nb::gil_scoped_release release;

    // Group or sequential: note multiple emission-line chunks can write to overlapping slices of the same reflection!
    // We can parallelize across reflections or chunks safely ONLY when slices are disjoint.
    // Since chunks of the SAME reflection share slice base, sequential per-chunk or grouping by slice is super fast,
    // OR we can check: typical slice evaluation takes microseconds per 1000 chunks; let's parallelize over chunks
    // only if we want, OR simple tight C++ loop (already 50-100x faster than Python pb_k.evaluate_into)!
    // Even better: if n_chunks >= 32, parallelize across chunks ONLY when adjacent chunks don't overlap,
    // or simply run in OpenMP across unique destination intervals? Actually, let's check:
    // If chunks are sorted by dst_off (which they are, per reflection!), we can partition by contiguous slice ranges,
    // or just run a fast C++ loop! Wait: in C++, 1000 chunks x 200 points = 200,000 flops = 0.05 ms!
    // Still, let's partition into reflection-blocks if needed; or since dst_off[c] is monotonic per reflection,
    // a single tight SIMD-friendly C++ loop has zero OpenMP overhead and zero race conditions!
    for (std::size_t r = 0; r < n_chunks; ++r) {
        const double w = weights[r];
        if (w == 0.0) continue;
        const std::int64_t r_lo = lo_row_p[r];
        const std::int64_t r_hi = hi_row_p[r];
        if (r_lo < 0 || r_lo >= nent_i || r_hi < 0 || r_hi >= nent_i) continue;
        const double* p_lo = prof_mat + static_cast<std::size_t>(r_lo) * m_cols;
        const double* p_hi = prof_mat + static_cast<std::size_t>(r_hi) * m_cols;
        const double th2 = th2_src[r];
        const double off = th2_off[r];
        const std::int64_t ilo = std::max<std::int64_t>(0, i_lo_p[r]);
        const std::int64_t ihi = std::min<std::int64_t>(nx_i, i_hi_p[r]);
        const std::int64_t dbase = dst_off_p[r];
        const double t = t_p[r];
        const double one_m_t = 1.0 - t;
        const bool has_blend = (t != 0.0);
        for (std::int64_t i = ilo; i < ihi; ++i) {
            const std::int64_t d_idx = dbase + (i - ilo);
            if (d_idx < 0 || d_idx >= nbuf_i) continue;
            const double u_rel = (x_eval[i] - off) - th2;
            if (u_rel < u0 || u_rel > u_max) continue;
            const double pos = (u_rel - u0) * inv_dx;
            double val;
            if (pos <= 0.0) {
                val = has_blend ? (one_m_t * p_lo[0] + t * p_hi[0]) : p_lo[0];
            } else if (pos >= m_last_d) {
                val = has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
            } else {
                const std::int64_t idx = static_cast<std::int64_t>(pos);
                if (idx >= m_last) {
                    val = has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
                } else {
                    const double frac = pos - static_cast<double>(idx);
                    const double v_lo = p_lo[idx] * (1.0 - frac) + p_lo[idx + 1] * frac;
                    if (has_blend) {
                        const double v_hi = p_hi[idx] * (1.0 - frac) + p_hi[idx + 1] * frac;
                        val = one_m_t * v_lo + t * v_hi;
                    } else {
                        val = v_lo;
                    }
                }
            }
            flat_bufs[d_idx] += w * val;
        }
    }
}

void batch_pb_synthesize_slices_multi(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& th2_src_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& weights_arr,
    const NbArray1DConst<std::int64_t>& i_lo_arr,
    const NbArray1DConst<std::int64_t>& i_hi_arr,
    const NbArray1DConst<std::int64_t>& lo_row_arr,
    const NbArray1DConst<std::int64_t>& hi_row_arr,
    const NbArray1DConst<double>& t_arr_in,
    const NbArray1DConst<std::int64_t>& job_idx_arr,
    const NbArray1DConst<std::int64_t>& out_idx_arr,
    const NbArray1DConst<std::int64_t>& dst_off_arr,
    const std::vector<NbArray2DConst<double>>& prof_mats,
    const NbArray1DConst<double>& job_u0_arr,
    const NbArray1DConst<double>& job_umax_arr,
    const NbArray1DConst<double>& job_invdx_arr,
    std::int64_t n_out,
    NbArray1DMut<double>& flat_bufs_arr
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_chunks = th2_src_arr.shape(0);
    const std::size_t n_jobs = prof_mats.size();
    const std::size_t n_buf = flat_bufs_arr.shape(0);
    if (n_chunks == 0 || n_x == 0 || n_jobs == 0 || n_out <= 0) return;

    std::vector<const double*> pm_ptrs(n_jobs);
    std::vector<std::int64_t> pm_nents(n_jobs);
    std::vector<std::size_t> pm_mcols(n_jobs);
    for (std::size_t j = 0; j < n_jobs; ++j) {
        pm_ptrs[j] = prof_mats[j].data();
        pm_nents[j] = static_cast<std::int64_t>(prof_mats[j].shape(0));
        pm_mcols[j] = prof_mats[j].shape(1);
    }

    const double* x_eval = x_eval_arr.data();
    const double* th2_src = th2_src_arr.data();
    const double* th2_off = th2_off_arr.data();
    const double* weights = weights_arr.data();
    const std::int64_t* i_lo_p = i_lo_arr.data();
    const std::int64_t* i_hi_p = i_hi_arr.data();
    const std::int64_t* lo_row_p = lo_row_arr.data();
    const std::int64_t* hi_row_p = hi_row_arr.data();
    const double* t_p = t_arr_in.data();
    const std::int64_t* job_p = job_idx_arr.data();
    const std::int64_t* out_p = out_idx_arr.data();
    const std::int64_t* dst_off_p = dst_off_arr.data();
    const double* ju0_p = job_u0_arr.data();
    const double* jumax_p = job_umax_arr.data();
    const double* jinvdx_p = job_invdx_arr.data();
    double* flat_bufs = flat_bufs_arr.data();
    const std::int64_t nx_i = static_cast<std::int64_t>(n_x);
    const std::int64_t nbuf_i = static_cast<std::int64_t>(n_buf);
    const std::size_t n_out_sz = static_cast<std::size_t>(n_out);

    nb::gil_scoped_release release;

    std::vector<std::size_t> out_offs(n_out_sz + 1, 0);
    for (std::size_t r = 0; r < n_chunks; ++r) {
        const std::int64_t oi = out_p[r];
        if (oi >= 0 && static_cast<std::size_t>(oi) < n_out_sz) {
            out_offs[static_cast<std::size_t>(oi) + 1] += 1;
        }
    }
    for (std::size_t oi = 0; oi < n_out_sz; ++oi) {
        out_offs[oi + 1] += out_offs[oi];
    }
    std::vector<std::size_t> out_chunks(out_offs[n_out_sz]);
    {
        std::vector<std::size_t> cur(out_offs.begin(), out_offs.begin() + static_cast<std::ptrdiff_t>(n_out_sz));
        for (std::size_t r = 0; r < n_chunks; ++r) {
            const std::int64_t oi = out_p[r];
            if (oi >= 0 && static_cast<std::size_t>(oi) < n_out_sz) {
                out_chunks[cur[static_cast<std::size_t>(oi)]++] = r;
            }
        }
    }

    const int nthreads = (n_chunks >= 32 && n_out_sz >= 4) ? clamp_threads() : 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) if(nthreads > 1) schedule(dynamic, 32)
#endif
    for (std::ptrdiff_t oi_s = 0; oi_s < static_cast<std::ptrdiff_t>(n_out_sz); ++oi_s) {
        const std::size_t c_beg = out_offs[static_cast<std::size_t>(oi_s)];
        const std::size_t c_end = out_offs[static_cast<std::size_t>(oi_s) + 1];
        for (std::size_t ci = c_beg; ci < c_end; ++ci) {
            const std::size_t r = out_chunks[ci];
            const double w = weights[r];
            if (w == 0.0) continue;
            const std::size_t jb = static_cast<std::size_t>(job_p[r]);
            if (jb >= n_jobs) continue;
            const std::size_t m_cols = pm_mcols[jb];
            const std::int64_t nent_i = pm_nents[jb];
            if (m_cols == 0 || nent_i == 0) continue;
            const std::int64_t r_lo = lo_row_p[r];
            const std::int64_t r_hi = hi_row_p[r];
            if (r_lo < 0 || r_lo >= nent_i || r_hi < 0 || r_hi >= nent_i) continue;
            const double* prof_mat = pm_ptrs[jb];
            const double* p_lo = prof_mat + static_cast<std::size_t>(r_lo) * m_cols;
            const double* p_hi = prof_mat + static_cast<std::size_t>(r_hi) * m_cols;
            const std::int64_t m_last = static_cast<std::int64_t>(m_cols) - 1;
            const double m_last_d = static_cast<double>(m_last);
            const double u0 = ju0_p[jb];
            const double u_max = jumax_p[jb];
            const double inv_dx = jinvdx_p[jb];
            const double th2 = th2_src[r];
            const double off = th2_off[r];
            const std::int64_t ilo = std::max<std::int64_t>(0, i_lo_p[r]);
            const std::int64_t ihi = std::min<std::int64_t>(nx_i, i_hi_p[r]);
            const std::int64_t dbase = dst_off_p[r];
            const double t = t_p[r];
            const double one_m_t = 1.0 - t;
            const bool has_blend = (t != 0.0);
            for (std::int64_t i = ilo; i < ihi; ++i) {
                const std::int64_t d_idx = dbase + (i - ilo);
                if (d_idx < 0 || d_idx >= nbuf_i) continue;
                const double u_rel = (x_eval[i] - off) - th2;
                if (u_rel < u0 || u_rel > u_max) continue;
                const double pos = (u_rel - u0) * inv_dx;
                double val;
                if (pos <= 0.0) {
                    val = has_blend ? (one_m_t * p_lo[0] + t * p_hi[0]) : p_lo[0];
                } else if (pos >= m_last_d) {
                    val = has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
                } else {
                    const std::int64_t idx = static_cast<std::int64_t>(pos);
                    if (idx >= m_last) {
                        val = has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
                    } else {
                        const double frac = pos - static_cast<double>(idx);
                        const double v_lo = p_lo[idx] * (1.0 - frac) + p_lo[idx + 1] * frac;
                        if (has_blend) {
                            const double v_hi = p_hi[idx] * (1.0 - frac) + p_hi[idx + 1] * frac;
                            val = one_m_t * v_lo + t * v_hi;
                        } else {
                            val = v_lo;
                        }
                    }
                }
                flat_bufs[d_idx] += w * val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: build_peak_buffer_entries
// ---------------------------------------------------------------------------

inline double approx_peak_fwhm_cpp(
    const PeakTypeData& pt_r,
    double comp_lor,
    double comp_gauss,
    double lh_ratio
) noexcept {
    double l_tot = std::abs(comp_lor) + std::abs(pt_r.lor_fwhm);
    const double g_tot = std::hypot(comp_gauss, pt_r.gauss_fwhm);
    if (pt_r.kind == PeakKind::PV) {
        l_tot += std::abs(pt_r.p[0]) * std::abs(lh_ratio);
    } else if (pt_r.kind == PeakKind::SPV || pt_r.kind == PeakKind::PVII || pt_r.kind == PeakKind::SPVII) {
        l_tot += 0.5 * (std::abs(pt_r.p[0]) + std::abs(pt_r.p[1])) * std::abs(lh_ratio);
    }
    return 0.5346 * l_tot + std::sqrt(0.2166 * l_tot * l_tot + g_tot * g_tot);
}

static bool should_normalize_peak_output(
    const PeakTypeData& pt,
    const std::vector<ConvOpDesc>& ops,
    double /*comp_lor*/,
    double /*target_area*/ = 1.0
) noexcept {
    if (pt.kind == PeakKind::FP && !pt.numerical_area) {
        if (ops.empty()) return false;
        for (const auto& op : ops) {
            switch (op.kind) {
                case ConvOpKind::HAT:
                case ConvOpKind::STACKED_HATS:
                case ConvOpKind::EXP_CONV_CONST:
                case ConvOpKind::ONE_ON_X:
                case ConvOpKind::CIRCLES_CONV:
                case ConvOpKind::AXIAL_CONV:
                case ConvOpKind::GAUSS:
                case ConvOpKind::LOR:
                    break;
                default:
                    return true;
            }
        }
        return false;
    }
    return true;
}

static bool try_eval_pb_row_analytical(
    const PeakTypeData& pt,
    std::size_t n_ops_eff,
    double th2_deg,
    const double* rel_u,
    std::size_t m_cols,
    double peak_calc_step,
    double lam_ref,
    double em_lh_anchor,
    double em_lg_anchor,
    double lh_r_single,
    double ymin_on_ymax,
    bool is_composite,
    std::size_t k_all,
    double* dst
) {
    if (
        is_composite
        || k_all != 1
        || n_ops_eff != 0
        || (pt.kind != PeakKind::PV && pt.kind != PeakKind::FP)
        || pt.numerical_area
        || pt.more_accurate_voigt
        || pt.numerical_lor_gauss_conv
        || peak_calc_step <= 0.0
        || m_cols < 3
        || (m_cols % 2 == 0)
        || std::abs(rel_u[m_cols / 2]) > 1e-12
        || std::abs((rel_u[m_cols - 1] - rel_u[0]) - static_cast<double>(m_cols - 1) * peak_calc_step)
            > 1e-8 * std::max(1.0, std::abs(rel_u[m_cols - 1]))
    ) {
        return false;
    }

    const double th_r = 0.5 * th2_deg * kDegToRad;
    double eff_comp_l = 0.0;
    double eff_comp_g = 0.0;
    if (lam_ref != 0.0) {
        const double sc_em = (kMaToA / lam_ref) * std::tan(th_r) * kTwoRadToDeg;
        eff_comp_l = em_lh_anchor * sc_em;
        eff_comp_g = em_lg_anchor * sc_em;
    }
    const double l_scale = std::max(1.0, std::abs(eff_comp_l) + std::abs(pt.lor_fwhm));
    const double g_scale = std::max(1.0, std::abs(eff_comp_g) + std::abs(pt.gauss_fwhm));
    if (std::abs(eff_comp_g) > 0.0 && std::abs(eff_comp_g) <= 1e-12 * l_scale) eff_comp_g = 0.0;
    if (std::abs(eff_comp_l) > 0.0 && std::abs(eff_comp_l) <= 1e-12 * g_scale) eff_comp_l = 0.0;
    double pt_l = (std::abs(pt.lor_fwhm) > 0.0 && std::abs(pt.lor_fwhm) <= 1e-12 * g_scale) ? 0.0 : pt.lor_fwhm;
    double pt_g = (std::abs(pt.gauss_fwhm) > 0.0 && std::abs(pt.gauss_fwhm) <= 1e-12 * l_scale) ? 0.0 : pt.gauss_fwhm;
    if (pt.force_positive_fwhm) {
        eff_comp_l = std::abs(eff_comp_l);
        eff_comp_g = std::abs(eff_comp_g);
        pt_l = std::abs(pt_l);
        pt_g = std::abs(pt_g);
    } else if (eff_comp_l < 0.0 || eff_comp_g < 0.0 || pt_l < 0.0 || pt_g < 0.0) {
        return false;
    }

    const std::size_t half = m_cols / 2;
    struct PvTerm { double lor_c; double gau_c; double inv_h2_l; double inv_h2_g; };
    PvTerm terms[2];
    int n_terms = 0;
    auto add_voigt_term = [&](double w_t, double g_in, double l_in) {
        if (w_t <= 0.0) return;
        double g_v = pt.force_positive_fwhm ? std::abs(g_in) : g_in;
        double l_v = pt.force_positive_fwhm ? std::abs(l_in) : l_in;
        if (g_v < 0.0 || l_v < 0.0 || (g_v == 0.0 && l_v == 0.0)) return;
        double hv = 0.0, et = 0.0;
        if (g_v == 0.0) {
            hv = validate_width(l_v, pt.force_positive_fwhm);
            et = 1.0;
        } else if (l_v == 0.0) {
            hv = validate_width(g_v, pt.force_positive_fwhm);
            et = 0.0;
        } else if (g_v < (0.0005 / 0.9995) * l_v) {
            const double t_v = l_v / (g_v + l_v);
            const double u_v = std::clamp((t_v - 0.9995) / 0.0005, 0.0, 1.0);
            const double fh_v = VoigtSplineTables::last_fh() * (1.0 - u_v) + u_v;
            const double eta_v = VoigtSplineTables::last_feta() * (1.0 - u_v) + u_v;
            hv = validate_width((g_v + l_v) * fh_v, pt.force_positive_fwhm);
            et = std::clamp(eta_v, 0.0, 1.0);
        } else {
            const double tot = g_v + l_v;
            const double t = std::min(l_v / tot, VoigtSplineTables::t_max());
            const auto& tbl = voigt_tables();
            hv = validate_width(tot * tbl.eval_fh(t), pt.force_positive_fwhm);
            et = std::clamp(tbl.eval_feta(t), 0.0, 1.0);
        }
        const double inv_h = 1.0 / hv;
        const double inv_h2 = inv_h * inv_h;
        terms[n_terms++] = {
            w_t * et * (kL1 * inv_h),
            w_t * (1.0 - et) * (kG1 * inv_h),
            kL2 * inv_h2,
            kG2 * inv_h2
        };
    };

    const bool normalize_output = (pt.kind == PeakKind::PV);
    if (pt.kind == PeakKind::PV) {
        if (pt.p[0] == 0.0 && pt_l == 0.0 && pt_g == 0.0) {
            std::fill_n(dst, m_cols, 0.0);
            dst[half] = 1.0 / peak_calc_step;
            return true;
        }
        const double pv_fwhm_raw = pt.p[0] * lh_r_single;
        const bool allow_zero_pv = (pt_l + pt_g) > 0.0;
        const double h_base = validate_width(pv_fwhm_raw, pt.force_positive_fwhm && !allow_zero_pv, allow_zero_pv);
        const double eta = std::clamp(pt.p[1], 0.0, 1.0);
        if (pt_l == 0.0 && pt_g == 0.0) {
            const double inv_h = 1.0 / h_base;
            const double inv_h2 = inv_h * inv_h;
            terms[n_terms++] = {
                eta * (kL1 * inv_h),
                (1.0 - eta) * (kG1 * inv_h),
                kL2 * inv_h2,
                kG2 * inv_h2
            };
        } else {
            if (eta > 0.0) add_voigt_term(eta, pt_g, h_base + pt_l);
            if (eta < 1.0) add_voigt_term(1.0 - eta, std::hypot(h_base, pt_g), pt_l);
        }
    } else {
        // PeakKind::FP
        if (eff_comp_l + pt_l == 0.0 && eff_comp_g == 0.0 && pt_g == 0.0) {
            std::fill_n(dst, m_cols, 0.0);
            dst[half] = 1.0 / peak_calc_step;
            return true;
        }
        add_voigt_term(1.0, std::hypot(eff_comp_g, pt_g), eff_comp_l + pt_l);
    }

    if (n_terms == 0) {
        std::fill_n(dst, m_cols, 0.0);
        return true;
    }

    double f0 = 0.0;
    for (int ti = 0; ti < n_terms; ++ti) f0 += terms[ti].lor_c + terms[ti].gau_c;
    const bool has_ymin = (ymin_on_ymax > 0.0);
    const double thresh = has_ymin ? (ymin_on_ymax * f0) : 0.0;
    const bool use_smooth_clip = (has_ymin && thresh > 0.0 && peak_calc_step <= 0.005);
    const double clip_lo = use_smooth_clip ? (0.95 * thresh) : thresh;
    const double clip_hi = use_smooth_clip ? (1.05 * thresh) : thresh;
    const double clip_inv_span = (use_smooth_clip && (clip_hi > clip_lo)) ? (1.0 / (clip_hi - clip_lo)) : 0.0;

    std::int64_t half_u = static_cast<std::int64_t>(half);
    if (normalize_output) {
        const double lor_w = (pt.kind == PeakKind::FP)
            ? std::abs(eff_comp_l + pt_l)
            : (std::abs(pt_l) + std::abs(pt.p[0]));
        double pad_deg = 0.0;
        if (lor_w > 0.0) {
            pad_deg = (th2_deg > 180.0 || lor_w > 5.0)
                ? std::min(25.0 * lor_w, 5000.0 * peak_calc_step)
                : std::min(25.0 * lor_w, 20.0);
        }
        const double half_span = std::max(0.5 * static_cast<double>(m_cols - 1) * peak_calc_step, 2.0) + pad_deg;
        half_u = static_cast<std::int64_t>(std::ceil(half_span / peak_calc_step));
    }

    double pre_s = f0;
    const std::size_t n_store_max = std::min<std::size_t>(half, static_cast<std::size_t>(half_u));
    double max_u2_g = 0.0;
    bool has_lor = false;
    for (int ti = 0; ti < n_terms; ++ti) {
        if (terms[ti].lor_c > 0.0) has_lor = true;
        if (terms[ti].gau_c > 0.0 && terms[ti].inv_h2_g > 0.0) {
            max_u2_g = std::max(max_u2_g, 50.0 / terms[ti].inv_h2_g);
        }
    }
    const std::int64_t k_gauss_max = (max_u2_g > 0.0)
        ? static_cast<std::int64_t>(std::floor(std::sqrt(max_u2_g) / peak_calc_step))
        : 0;
    bool clipped = false;
    std::size_t k_stored = 0;
    std::int64_t k = 1;
    const std::int64_t n_store_i64 = static_cast<std::int64_t>(n_store_max);
    for (; k <= half_u; ++k) {
        if (!normalize_output && (clipped || (!has_lor && k > k_gauss_max))) break;
        if (normalize_output && (clipped || k > n_store_i64) && k > k_gauss_max) break;
        const double u = static_cast<double>(k) * peak_calc_step;
        const double u2 = u * u;
        double val = 0.0;
        for (int ti = 0; ti < n_terms; ++ti) {
            val += terms[ti].lor_c / (1.0 + terms[ti].inv_h2_l * u2);
            const double garg = terms[ti].inv_h2_g * u2;
            if (garg < 50.0) val += terms[ti].gau_c * std::exp(-garg);
        }
        pre_s += 2.0 * val;
        if (!clipped && k <= n_store_i64) {
            if (has_ymin && thresh > 0.0 && val <= clip_lo && (!use_smooth_clip || val <= clip_lo)) {
                if (!use_smooth_clip && val < thresh) {
                    clipped = true;
                } else if (use_smooth_clip) {
                    clipped = true;
                } else {
                    dst[half + static_cast<std::size_t>(k)] = val;
                    k_stored = static_cast<std::size_t>(k);
                }
            } else {
                double store_v = val;
                if (use_smooth_clip && store_v < clip_hi) {
                    const double t_sm = std::clamp((store_v - clip_lo) * clip_inv_span, 0.0, 1.0);
                    store_v *= t_sm * t_sm * (3.0 - 2.0 * t_sm);
                }
                dst[half + static_cast<std::size_t>(k)] = store_v;
                k_stored = static_cast<std::size_t>(k);
            }
        }
    }
    if (normalize_output && has_lor && k <= half_u) {
        double tail0 = 0.0, tail1 = 0.0, tail2 = 0.0, tail3 = 0.0;
        if (n_terms == 1) {
            const double lc0 = terms[0].lor_c;
            const double c0 = terms[0].inv_h2_l;
            const double step2 = peak_calc_step * peak_calc_step;
            for (; k + 3 <= half_u; k += 4) {
                const double kd = static_cast<double>(k);
                const double u0 = kd * kd * step2;
                const double u1 = (kd + 1.0) * (kd + 1.0) * step2;
                const double u2 = (kd + 2.0) * (kd + 2.0) * step2;
                const double u3 = (kd + 3.0) * (kd + 3.0) * step2;
                tail0 += lc0 / (1.0 + c0 * u0);
                tail1 += lc0 / (1.0 + c0 * u1);
                tail2 += lc0 / (1.0 + c0 * u2);
                tail3 += lc0 / (1.0 + c0 * u3);
            }
            for (; k <= half_u; ++k) {
                const double u = static_cast<double>(k) * peak_calc_step;
                tail0 += lc0 / (1.0 + c0 * (u * u));
            }
        } else {
            const double lc0 = terms[0].lor_c, c0 = terms[0].inv_h2_l;
            const double lc1 = terms[1].lor_c, c1 = terms[1].inv_h2_l;
            const double step2 = peak_calc_step * peak_calc_step;
            for (; k + 3 <= half_u; k += 4) {
                const double kd = static_cast<double>(k);
                const double u0 = kd * kd * step2;
                const double u1 = (kd + 1.0) * (kd + 1.0) * step2;
                const double u2 = (kd + 2.0) * (kd + 2.0) * step2;
                const double u3 = (kd + 3.0) * (kd + 3.0) * step2;
                tail0 += lc0 / (1.0 + c0 * u0) + lc1 / (1.0 + c1 * u0);
                tail1 += lc0 / (1.0 + c0 * u1) + lc1 / (1.0 + c1 * u1);
                tail2 += lc0 / (1.0 + c0 * u2) + lc1 / (1.0 + c1 * u2);
                tail3 += lc0 / (1.0 + c0 * u3) + lc1 / (1.0 + c1 * u3);
            }
            for (; k <= half_u; ++k) {
                const double u = static_cast<double>(k) * peak_calc_step;
                const double u2 = u * u;
                tail0 += lc0 / (1.0 + c0 * u2) + lc1 / (1.0 + c1 * u2);
            }
        }
        pre_s += 2.0 * ((tail0 + tail2) + (tail1 + tail3));
    }

    double f0_out = f0;
    if (has_ymin && thresh > 0.0) {
        if (use_smooth_clip && f0_out < clip_hi) {
            const double t_sm = std::clamp((f0_out - clip_lo) * clip_inv_span, 0.0, 1.0);
            f0_out *= t_sm * t_sm * (3.0 - 2.0 * t_sm);
        } else if (!use_smooth_clip && f0_out < thresh) {
            f0_out = 0.0;
        }
    }
    const double inv_scale = normalize_output ? (1.0 / std::max(pre_s * peak_calc_step, 1e-30)) : 1.0;
    dst[half] = f0_out * inv_scale;
    for (std::size_t ks = 1; ks <= k_stored; ++ks) {
        const double vs = dst[half + ks] * inv_scale;
        dst[half + ks] = vs;
        dst[half - ks] = vs;
    }
    if (half > k_stored) {
        std::fill_n(dst, half - k_stored, 0.0);
    }
    const std::size_t tail_start = half + k_stored + 1;
    if (tail_start < m_cols) {
        std::fill_n(dst + tail_start, m_cols - tail_start, 0.0);
    }
    return true;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> build_peak_buffer_entries(
    const NbArray1DConst<double>& th2_anchors_arr,
    const NbArray1DConst<double>& rel_u_arr,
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
    const NbArray2DConst<double>& pt_params_arr,
    const NbArray1DConst<double>& pt_lor_fwhm_arr,
    const NbArray1DConst<double>& pt_gauss_fwhm_arr,
    const NbArray1DConst<double>& em_lo_arr,
    const NbArray1DConst<double>& em_la_arr,
    const NbArray1DConst<double>& em_lh_arr,
    const NbArray1DConst<double>& em_lg_arr,
    const NbArray1DConst<std::int32_t>& cluster_idx_arr,
    std::int32_t anchor_em_idx,
    bool no_th_dependence,
    const NbArray1DConst<std::int32_t>& op_offsets_arr,
    const NbArray1DConst<std::int32_t>& op_kinds_arr,
    const NbArray2DConst<double>& op_f64_arr,
    const NbArray2DConst<std::int32_t>& op_i32_arr,
    const NbArray2DConst<double>& shat_intervals_arr,
    std::optional<NbArray2DConst<double>> em_lo_anchors_opt = std::nullopt
) {
    const std::size_t n_a = th2_anchors_arr.shape(0);
    const std::size_t m_cols = rel_u_arr.shape(0);
    const std::size_t k_all = em_lo_arr.shape(0);
    const std::size_t k_c = cluster_idx_arr.shape(0);
    if (pt_params_arr.shape(0) != n_a || pt_params_arr.shape(1) != 4 ||
        pt_lor_fwhm_arr.shape(0) != n_a || pt_gauss_fwhm_arr.shape(0) != n_a ||
        op_offsets_arr.shape(0) != n_a + 1) {
        throw std::invalid_argument("build_peak_buffer_entries anchor array shape mismatch");
    }
    if (k_all == 0 || k_c == 0) {
        throw std::invalid_argument("build_peak_buffer_entries requires non-empty emission arrays");
    }
    const double* em_lo_anchors = nullptr;
    if (em_lo_anchors_opt) {
        if (em_lo_anchors_opt->shape(0) != n_a || em_lo_anchors_opt->shape(1) != k_all) {
            throw std::invalid_argument("build_peak_buffer_entries em_lo_anchors shape mismatch");
        }
        em_lo_anchors = em_lo_anchors_opt->data();
    }

    auto out_mat = make_numpy_2d<double>(n_a, m_cols);
    if (n_a == 0 || m_cols == 0) return out_mat;

    const double* th2_anchors = th2_anchors_arr.data();
    const double* rel_u = rel_u_arr.data();
    const double* pt_params = pt_params_arr.data();
    const double* pt_lor = pt_lor_fwhm_arr.data();
    const double* pt_gauss = pt_gauss_fwhm_arr.data();
    const double* em_lo = em_lo_arr.data();
    const double* em_la = em_la_arr.data();
    const double* em_lh = em_lh_arr.data();
    const double* em_lg = em_lg_arr.data();
    const std::int32_t* cl_idx = cluster_idx_arr.data();
    const std::int32_t* op_offs = op_offsets_arr.data();
    const std::int32_t* op_kinds = op_kinds_arr.data();
    const double* op_f64 = op_f64_arr.data();
    const std::int32_t* op_i32 = op_i32_arr.data();
    const double* shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;
    double* out_ptr = out_mat.data();

    // Compute reference line lh (matching EmissionProfile.reference_line(): max la, tie-break first)
    double best_la = -std::numeric_limits<double>::infinity();
    double ref_lh = 0.0;
    for (std::size_t j = 0; j < k_all; ++j) {
        if (em_la[j] > best_la) {
            best_la = em_la[j];
            ref_lh = em_lh[j];
        }
    }
    const double w_anchor = em_la[anchor_em_idx];
    double w_total_c = 0.0;
    for (std::size_t q = 0; q < k_c; ++q) {
        w_total_c += em_la[cl_idx[q]];
    }
    const bool is_composite = (k_c > 1 && std::abs(w_anchor) > 1e-30);
    const double lh_r_single = (ref_lh > 0.0) ? (em_lh[anchor_em_idx] / ref_lh) : 1.0;

    std::vector<double> lh_ratios_all(k_all);
    for (std::size_t j = 0; j < k_all; ++j) {
        lh_ratios_all[j] = (ref_lh > 0.0) ? (em_lh[j] / ref_lh) : 1.0;
    }

    nb::gil_scoped_release release;

    auto eval_anchor = [&](std::size_t a) {
        const double th2_deg = th2_anchors[a];
        const double th_r = 0.5 * th2_deg * kDegToRad;
        PeakTypeData pt;
        pt.kind = static_cast<PeakKind>(peak_kind_i);
        for (int p = 0; p < 4; ++p) pt.p[p] = pt_params[a * 4 + static_cast<std::size_t>(p)];
        pt.lor_fwhm = pt_lor[a];
        pt.gauss_fwhm = pt_gauss[a];
        pt.more_accurate_voigt = more_accurate_voigt;
        pt.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
        pt.force_positive_fwhm = force_positive_fwhm;
        pt.numerical_area = numerical_area;

        const std::int32_t o0 = op_offs[a];
        const std::int32_t o1 = op_offs[a + 1];

        thread_local std::vector<ConvOpDesc> ops_a;
        ops_a.clear();
        ops_a.reserve(static_cast<std::size_t>(o1 - o0));
        for (std::int32_t oi = o0; oi < o1; ++oi) {
            ConvOpDesc d;
            d.kind = static_cast<ConvOpKind>(op_kinds[oi]);
            for (int c = 0; c < 8; ++c) d.f64[c] = op_f64[oi * 8 + c];
            for (int c = 0; c < 4; ++c) d.i32[c] = op_i32[oi * 4 + c];
            if (d.kind == ConvOpKind::HAT && std::abs(d.f64[0]) <= 1e-6 * peak_calc_step) {
                continue;
            }
            ops_a.push_back(d);
        }

        if (try_eval_pb_row_analytical(
                pt, ops_a.size(), th2_deg, rel_u, m_cols, peak_calc_step,
                lam_ref, em_lh[0], em_lg[0], lh_r_single, ymin_on_ymax,
                is_composite, k_all, out_ptr + a * m_cols)) {
            return;
        }

        thread_local std::vector<double> x_local;
        x_local.resize(m_cols);
        for (std::size_t j = 0; j < m_cols; ++j) x_local[j] = th2_deg + rel_u[j];
        thread_local std::vector<double> row_out;
        row_out.clear();

        if (is_composite) {
            const double* em_lo_a = (em_lo_anchors != nullptr) ? (em_lo_anchors + a * k_all) : em_lo;
            const double lo_anchor_a = em_lo_a[anchor_em_idx];
            const double sin_c = std::sin(th_r);
            if (std::abs(sin_c) <= 1e-12) {
                std::fill_n(out_ptr + a * m_cols, m_cols, 0.0);
                return;
            }
            const double d_c = lo_anchor_a / (2.0 * sin_c);
            const double ratio_ref = (lam_ref != 0.0) ? (lam_ref / (2.0 * d_c)) : 0.0;
            const bool ref_ok = (lam_ref != 0.0 && std::abs(ratio_ref) <= 1.0);
            const double th_ref = ref_ok ? std::asin(ratio_ref) : 0.0;
            const double scale_ref = ref_ok ? ((kMaToA / lam_ref) * std::tan(th_ref) * kTwoRadToDeg) : 0.0;
            const double denom_lam = (lam_ref != 0.0) ? lam_ref : 1.0;

            std::vector<EmLineInput> em_arg;
            em_arg.reserve(k_c);
            for (std::size_t q = 0; q < k_c; ++q) {
                const std::size_t j_m = static_cast<std::size_t>(cl_idx[q]);
                const double r_j = em_lo_a[j_m] / (2.0 * d_c);
                if (std::abs(r_j) > 1.0) continue;
                const double tth_j = 2.0 * std::asin(r_j) * kRadToDeg;
                double fw_l, fw_g;
                if (ref_ok) {
                    fw_l = scale_ref * em_lh[j_m];
                    fw_g = scale_ref * em_lg[j_m];
                } else {
                    const double th_line = 0.5 * tth_j * kDegToRad;
                    const double sc_line = (kMaToA / denom_lam) * std::tan(th_line) * kTwoRadToDeg;
                    fw_l = sc_line * em_lh[j_m];
                    fw_g = sc_line * em_lg[j_m];
                }
                em_arg.push_back({em_la[j_m] / w_anchor, tth_j, fw_l, fw_g, lh_ratios_all[j_m]});
            }
            if (em_arg.empty()) {
                std::fill_n(out_ptr + a * m_cols, m_cols, 0.0);
                return;
            }
            convolve_peak_pipeline_impl(
                x_local.data(), m_cols, nullptr, ops_a, th2_deg, peak_calc_step, rs_mm, rp_mm, pt,
                0.0, 0.0, 1.0, should_normalize_peak_output(pt, ops_a, 0.0, w_total_c / w_anchor), w_total_c / w_anchor,
                ymin_on_ymax > 0.0, ymin_on_ymax, false, 0.0,
                em_arg, shat_data, nullptr, true, row_out);
            std::copy(row_out.begin(), row_out.end(), out_ptr + a * m_cols);
            return;
        }

        // Single-line anchor
        const double* em_lo_a = (em_lo_anchors != nullptr) ? (em_lo_anchors + a * k_all) : em_lo;
        thread_local std::vector<double> comp_lors;
        thread_local std::vector<double> comp_gausss;
        comp_lors.assign(k_all, 0.0);
        comp_gausss.assign(k_all, 0.0);
        if (lam_ref != 0.0) {
            const double sc = (kMaToA / lam_ref) * std::tan(th_r) * kTwoRadToDeg;
            for (std::size_t j = 0; j < k_all; ++j) {
                comp_lors[j] = em_lh[j] * sc;
                comp_gausss[j] = em_lg[j] * sc;
            }
        }
        const double comp_lor = comp_lors[static_cast<std::size_t>(anchor_em_idx)];
        const double comp_gauss = comp_gausss[static_cast<std::size_t>(anchor_em_idx)];
        (void)no_th_dependence;

        bool has_yref = false;
        double yref = 0.0;
        if (ymin_on_ymax > 0.0) {
            if (k_all == 1) {
                std::tie(has_yref, yref) = compute_single_line_ymin_ref_peak_max(
                    x_local.data(), m_cols, th2_deg, peak_calc_step, rs_mm, rp_mm, pt, ops_a,
                    comp_lor, comp_gauss, lh_r_single, ymin_on_ymax, shat_data, nullptr);
            } else {
                std::tie(has_yref, yref) = compute_cluster_ymin_ref_peak_max(
                    static_cast<std::size_t>(anchor_em_idx), k_all,
                    em_lo_a, em_la, comp_lors.data(), comp_gausss.data(), lh_ratios_all.data(),
                    lam_ref, ymin_on_ymax, pt, th2_deg);
            }
        }
        convolve_peak_pipeline_impl(
            x_local.data(), m_cols, nullptr, ops_a, th2_deg, peak_calc_step, rs_mm, rp_mm, pt,
            comp_lor, comp_gauss, lh_r_single, should_normalize_peak_output(pt, ops_a, comp_lor, 1.0), 1.0,
            ymin_on_ymax > 0.0, ymin_on_ymax, has_yref, yref,
            {}, shat_data, nullptr, true, row_out);
        std::copy(row_out.begin(), row_out.end(), out_ptr + a * m_cols);
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_a >= 2 && nthreads > 1) {
        std::exception_ptr omp_exc;
        std::mutex omp_exc_mtx;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (std::ptrdiff_t a = 0; a < static_cast<std::ptrdiff_t>(n_a); ++a) {
            try {
                eval_anchor(static_cast<std::size_t>(a));
            } catch (...) {
                std::lock_guard<std::mutex> lk(omp_exc_mtx);
                if (!omp_exc) omp_exc = std::current_exception();
            }
        }
        if (omp_exc) std::rethrow_exception(omp_exc);
        return out_mat;
    }
#endif
    for (std::size_t a = 0; a < n_a; ++a) {
        eval_anchor(a);
    }
    return out_mat;
}

}  // namespace

void build_peak_buffer_entries_batch_impl(
    std::size_t n_evals,
    const double* th2_anchors,
    std::size_t n_a,
    const double* rel_u,
    std::size_t m_cols,
    double peak_calc_step,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    PeakKind peak_kind,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const double* ev_pt_params,
    const double* ev_pt_lor,
    const double* ev_pt_gauss,
    const double* em_lo,
    const double* em_la,
    const double* em_lh,
    const double* em_lg,
    std::size_t k_all,
    const std::int32_t* cl_idx,
    std::size_t k_c,
    std::int32_t anchor_em_idx,
    const std::int32_t* ev_op_offs,
    const std::int32_t* ev_op_kinds,
    const double* ev_op_f64,
    const std::int32_t* ev_op_i32,
    const double* shat_data,
    double* out_prof_mats,
    std::size_t row_off_ak,
    std::size_t tot_ent
) {
    if (n_evals == 0 || n_a == 0 || m_cols == 0 || k_all == 0 || k_c == 0) return;

    double best_la = -std::numeric_limits<double>::infinity();
    double ref_lh = 0.0;
    for (std::size_t j = 0; j < k_all; ++j) {
        if (em_la[j] > best_la) {
            best_la = em_la[j];
            ref_lh = em_lh[j];
        }
    }
    const double lo_anchor = em_lo[anchor_em_idx];
    const double w_anchor = em_la[anchor_em_idx];
    double w_total_c = 0.0;
    for (std::size_t q = 0; q < k_c; ++q) {
        w_total_c += em_la[cl_idx[q]];
    }
    const bool is_composite = (k_c > 1 && std::abs(w_anchor) > 1e-30);
    const double lh_r_single = (ref_lh > 0.0) ? (em_lh[anchor_em_idx] / ref_lh) : 1.0;

    std::vector<double> lh_ratios_all(k_all);
    for (std::size_t j = 0; j < k_all; ++j) {
        lh_ratios_all[j] = (ref_lh > 0.0) ? (em_lh[j] / ref_lh) : 1.0;
    }

    auto same_op = [](const ConvOpDesc& a, const ConvOpDesc& b) noexcept -> bool {
        if (a.kind != b.kind) return false;
        for (int i = 0; i < 8; ++i) {
            if (a.f64[i] != b.f64[i]) return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (a.i32[i] != b.i32[i]) return false;
        }
        return true;
    };
    auto same_pt = [](const PeakTypeData& a, const PeakTypeData& b) noexcept -> bool {
        if (a.kind != b.kind || a.lor_fwhm != b.lor_fwhm || a.gauss_fwhm != b.gauss_fwhm) return false;
        for (int i = 0; i < 4; ++i) {
            if (a.p[i] != b.p[i]) return false;
        }
        return a.more_accurate_voigt == b.more_accurate_voigt
            && a.numerical_lor_gauss_conv == b.numerical_lor_gauss_conv
            && a.force_positive_fwhm == b.force_positive_fwhm
            && a.numerical_area == b.numerical_area;
    };
    auto same_ops_vec = [&](const std::vector<ConvOpDesc>& a, const std::vector<ConvOpDesc>& b) noexcept -> bool {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!same_op(a[i], b[i])) return false;
        }
        return true;
    };

    auto eval_anchor = [&](std::size_t a) {
        const double th2_deg = th2_anchors[a];
        const double th_r = 0.5 * th2_deg * kDegToRad;
        thread_local std::vector<double> x_local;
        bool x_local_ready = false;

        // Precompute anchor emission lines
        std::vector<EmLineInput> em_arg;
        std::vector<double> comp_lors, comp_gausss;
        double comp_lor = 0.0, comp_gauss = 0.0;
        if (is_composite) {
            const double sin_c = std::sin(th_r);
            if (std::abs(sin_c) <= 1e-12) {
                for (std::size_t e = 0; e < n_evals; ++e) {
                    double* dst = out_prof_mats + (e * tot_ent + row_off_ak + a) * m_cols;
                    std::fill_n(dst, m_cols, 0.0);
                }
                return;
            }
            const double d_c = lo_anchor / (2.0 * sin_c);
            const double ratio_ref = (lam_ref != 0.0) ? (lam_ref / (2.0 * d_c)) : 0.0;
            const bool ref_ok = (lam_ref != 0.0 && std::abs(ratio_ref) <= 1.0);
            const double th_ref = ref_ok ? std::asin(ratio_ref) : 0.0;
            const double scale_ref = ref_ok ? ((kMaToA / lam_ref) * std::tan(th_ref) * kTwoRadToDeg) : 0.0;
            const double denom_lam = (lam_ref != 0.0) ? lam_ref : 1.0;

            em_arg.reserve(k_c);
            for (std::size_t q = 0; q < k_c; ++q) {
                const std::size_t j_m = static_cast<std::size_t>(cl_idx[q]);
                const double r_j = em_lo[j_m] / (2.0 * d_c);
                if (std::abs(r_j) > 1.0) continue;
                const double tth_j = 2.0 * std::asin(r_j) * kRadToDeg;
                double fw_l, fw_g;
                if (ref_ok) {
                    fw_l = scale_ref * em_lh[j_m];
                    fw_g = scale_ref * em_lg[j_m];
                } else {
                    const double th_line = 0.5 * tth_j * kDegToRad;
                    const double sc_line = (kMaToA / denom_lam) * std::tan(th_line) * kTwoRadToDeg;
                    fw_l = sc_line * em_lh[j_m];
                    fw_g = sc_line * em_lg[j_m];
                }
                em_arg.push_back({em_la[j_m] / w_anchor, tth_j, fw_l, fw_g, lh_ratios_all[j_m]});
            }
            if (em_arg.empty()) {
                for (std::size_t e = 0; e < n_evals; ++e) {
                    double* dst = out_prof_mats + (e * tot_ent + row_off_ak + a) * m_cols;
                    std::fill_n(dst, m_cols, 0.0);
                }
                return;
            }
        } else {
            comp_lors.assign(k_all, 0.0);
            comp_gausss.assign(k_all, 0.0);
            if (lam_ref != 0.0) {
                const double sc = (kMaToA / lam_ref) * std::tan(th_r) * kTwoRadToDeg;
                for (std::size_t j = 0; j < k_all; ++j) {
                    comp_lors[j] = em_lh[j] * sc;
                    comp_gausss[j] = em_lg[j] * sc;
                }
            }
            comp_lor = comp_lors[static_cast<std::size_t>(anchor_em_idx)];
            comp_gauss = comp_gausss[static_cast<std::size_t>(anchor_em_idx)];
        }

        // Unpack ops across evals for anchor a and skip sub-resolution HatConvOps
        struct EvalPrep {
            PeakTypeData pt;
            std::vector<ConvOpDesc> ops;
        };
        std::vector<EvalPrep> preps(n_evals);
        for (std::size_t e = 0; e < n_evals; ++e) {
            EvalPrep& ep = preps[e];
            const std::size_t slot = e * tot_ent + row_off_ak + a;
            ep.pt.kind = peak_kind;
            const std::size_t p_off = slot * 4;
            for (int p = 0; p < 4; ++p) ep.pt.p[p] = ev_pt_params[p_off + static_cast<std::size_t>(p)];
            ep.pt.lor_fwhm = ev_pt_lor[slot];
            ep.pt.gauss_fwhm = ev_pt_gauss[slot];
            ep.pt.more_accurate_voigt = more_accurate_voigt;
            ep.pt.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
            ep.pt.force_positive_fwhm = force_positive_fwhm;
            ep.pt.numerical_area = numerical_area;

            const std::int32_t o0 = ev_op_offs[slot];
            const std::int32_t o1 = ev_op_offs[slot + 1];
            ep.ops.reserve(static_cast<std::size_t>(o1 - o0));
            for (std::int32_t oi = o0; oi < o1; ++oi) {
                ConvOpDesc d;
                d.kind = static_cast<ConvOpKind>(ev_op_kinds[oi]);
                for (int c = 0; c < 8; ++c) d.f64[c] = ev_op_f64[oi * 8 + c];
                for (int c = 0; c < 4; ++c) d.i32[c] = ev_op_i32[oi * 4 + c];
                if (d.kind == ConvOpKind::HAT && std::abs(d.f64[0]) <= 1e-6 * peak_calc_step) {
                    continue;
                }
                ep.ops.push_back(d);
            }
        }

        thread_local std::vector<double> row_out;
        const bool has_ymin = (ymin_on_ymax > 0.0);
        const double target_area = is_composite ? (w_total_c / w_anchor) : 1.0;
        const std::vector<EmLineInput> empty_em;
        const std::vector<EmLineInput>& em_lines = is_composite ? em_arg : empty_em;

        for (std::size_t e = 0; e < n_evals; ++e) {
            const EvalPrep& ep = preps[e];
            double* dst = out_prof_mats + (e * tot_ent + row_off_ak + a) * m_cols;
            bool reused = false;
            for (std::size_t prev_e = 0; prev_e < e; ++prev_e) {
                if (same_pt(ep.pt, preps[prev_e].pt) && same_ops_vec(ep.ops, preps[prev_e].ops)) {
                    const double* src = out_prof_mats + (prev_e * tot_ent + row_off_ak + a) * m_cols;
                    std::copy_n(src, m_cols, dst);
                    reused = true;
                    break;
                }
            }
            if (reused) continue;

            if (try_eval_pb_row_analytical(
                    ep.pt, ep.ops.size(), th2_deg, rel_u, m_cols, peak_calc_step,
                    lam_ref, em_lh[0], em_lg[0], lh_r_single, ymin_on_ymax,
                    is_composite, k_all, dst)) {
                continue;
            }

            if (!x_local_ready) {
                x_local.resize(m_cols);
                for (std::size_t j = 0; j < m_cols; ++j) {
                    x_local[j] = th2_deg + rel_u[j];
                }
                x_local_ready = true;
            }

            bool has_yref = false;
            double yref = 0.0;
            if (!is_composite && has_ymin) {
                if (k_all == 1) {
                    std::tie(has_yref, yref) = compute_single_line_ymin_ref_peak_max(
                        x_local.data(), m_cols, th2_deg, peak_calc_step, rs_mm, rp_mm, ep.pt, ep.ops,
                        comp_lor, comp_gauss, lh_r_single, ymin_on_ymax, shat_data, nullptr);
                } else {
                    std::tie(has_yref, yref) = compute_cluster_ymin_ref_peak_max(
                        static_cast<std::size_t>(anchor_em_idx), k_all,
                        em_lo, em_la, comp_lors.data(), comp_gausss.data(), lh_ratios_all.data(),
                        lam_ref, ymin_on_ymax, ep.pt, th2_deg);
                }
            }
            row_out.clear();
            convolve_peak_pipeline_impl(
                x_local.data(), m_cols, nullptr, ep.ops, th2_deg, peak_calc_step, rs_mm, rp_mm, ep.pt,
                is_composite ? 0.0 : comp_lor, is_composite ? 0.0 : comp_gauss, is_composite ? 1.0 : lh_r_single,
                should_normalize_peak_output(ep.pt, ep.ops, is_composite ? 0.0 : comp_lor, target_area), target_area, has_ymin, ymin_on_ymax, has_yref, yref,
                em_lines, shat_data, nullptr, true, row_out);
            std::copy(row_out.begin(), row_out.end(), dst);
        }
    };

#ifdef _OPENMP
    const int nthreads = clamp_threads();
    if (n_a >= 2 && nthreads > 1) {
        std::exception_ptr omp_exc;
        std::mutex omp_exc_mtx;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (std::ptrdiff_t a = 0; a < static_cast<std::ptrdiff_t>(n_a); ++a) {
            try {
                eval_anchor(static_cast<std::size_t>(a));
            } catch (...) {
                std::lock_guard<std::mutex> lk(omp_exc_mtx);
                if (!omp_exc) omp_exc = std::current_exception();
            }
        }
        if (omp_exc) std::rethrow_exception(omp_exc);
        return;
    }
#endif
    for (std::size_t a = 0; a < n_a; ++a) {
        eval_anchor(a);
    }
}

namespace {

// ---------------------------------------------------------------------------
// Kernel 3 & 4: Unbuffered Phase Synthesis & Reflection Basis Synthesis
// ---------------------------------------------------------------------------

// UnbufferedInputs moved to physics_internal.hpp

inline double compute_wppm_fft_scale(double x0_deg, double dx, double lam_a, double th2_range, double min_th2_or_nan) noexcept {
    const double lam_nm = 0.1 * lam_a;
    if (lam_nm <= 0.0 || dx <= 0.0) return 1.0;
    const double th0 = 0.5 * x0_deg * kDegToRad;
    const double s0 = 2.0 * std::sin(th0) / lam_nm;
    double x_win_lo = std::max(0.01, x0_deg - th2_range);
    if (!std::isnan(min_th2_or_nan)) x_win_lo = std::max(x_win_lo, min_th2_or_nan);
    const double x_win_hi = std::min(179.99, x0_deg + th2_range);
    if (x_win_hi <= x_win_lo) return 1.0;
    const double s_lo = 2.0 * std::sin(0.5 * x_win_lo * kDegToRad) / lam_nm;
    const double s_hi = 2.0 * std::sin(0.5 * x_win_hi * kDegToRad) / lam_nm;
    const double s_half = std::max({s0 - s_lo, s_hi - s0, 1e-4});
    const double ds_nom = dx * kDegToRad * std::max(std::abs(std::cos(th0)), 0.05) / lam_nm;
    const double ds = std::min(ds_nom, 0.002);
    const std::size_t m_pts = std::max<std::size_t>(64, static_cast<std::size_t>(std::ceil(2.0 * s_half / ds)) + 5);
    return static_cast<double>(std::max<std::size_t>(256, pocketfft::detail::next_pow2(m_pts)));
}

struct WppmBaseProfEntry {
    bool valid = false;
    std::uint64_t hash = 0;
    std::size_t n_u = 0;
    double lo_u = 0.0, dx_u = 0.0, tth_k = 0.0, eff_pk_step = 0.0;
    double rs_mm = 0.0, rp_mm = 0.0;
    PeakTypeData pt_r{};
    double comp_lor = 0.0, comp_gauss = 0.0, lh_ratio = 0.0;
    bool has_ymin_eff = false;
    double ymin_eff = 0.0;
    bool has_yref = false;
    double yref = 0.0;
    std::vector<ConvOpDesc> ops_r;
    std::vector<double> u_grid;
    std::vector<double> prof_u;
};

inline bool conv_ops_equal(const std::vector<ConvOpDesc>& a, const std::vector<ConvOpDesc>& b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind) return false;
        for (int j = 0; j < 8; ++j) {
            if (a[i].f64[j] != b[i].f64[j]) return false;
        }
        for (int j = 0; j < 4; ++j) {
            if (a[i].i32[j] != b[i].i32[j]) return false;
        }
    }
    return true;
}

inline bool peak_type_equal(const PeakTypeData& a, const PeakTypeData& b) noexcept {
    return a.kind == b.kind
        && a.force_positive_fwhm == b.force_positive_fwhm
        && a.more_accurate_voigt == b.more_accurate_voigt
        && a.numerical_lor_gauss_conv == b.numerical_lor_gauss_conv
        && a.numerical_area == b.numerical_area
        && a.lor_fwhm == b.lor_fwhm
        && a.gauss_fwhm == b.gauss_fwhm
        && a.p[0] == b.p[0] && a.p[1] == b.p[1] && a.p[2] == b.p[2] && a.p[3] == b.p[3];
}

inline void eval_line_with_wppm(
    const double* x_loc, std::size_t n_loc,
    double tth_k, double th2_off, double th_r,
    const PeakTypeData& pt_r, const std::vector<ConvOpDesc>& ops_r,
    const UnbufferedInputs& in, std::int32_t w0, std::int32_t w1,
    double comp_lor, double comp_gauss, double lh_ratio,
    double eff_pk_step, double half_win,
    bool has_ymin_eff, double ymin_eff, bool has_yref, double yref,
    std::vector<double>& prof_out
) {
    const double dx_u = std::min(eff_pk_step, 0.005);
    const double lo_u = std::max(0.01, tth_k - half_win);
    const double hi_u = std::min(179.99, tth_k + half_win);
    const std::size_t n_u = std::max<std::size_t>(16, static_cast<std::size_t>(std::ceil((hi_u - lo_u) / dx_u)) + 1);

    const bool can_cache_base = (in.shat_data == nullptr && in.pre_kerns.n_pre == 0 && n_u <= 65536);
    static thread_local std::array<WppmBaseProfEntry, 64> bp_ring;
    static thread_local std::size_t bp_evict = 0;
    const WppmBaseProfEntry* bp_hit = nullptr;
    std::uint64_t bh = 0;
    if (can_cache_base) {
        bh = static_cast<std::uint64_t>(n_u);
        bh = wppm_hash_dbl(bh, lo_u);
        bh = wppm_hash_dbl(bh, dx_u);
        bh = wppm_hash_dbl(bh, tth_k);
        bh = wppm_hash_dbl(bh, eff_pk_step);
        bh = wppm_hash_dbl(bh, in.rs_mm);
        bh = wppm_hash_dbl(bh, in.rp_mm);
        bh = wppm_hash_mix(bh, static_cast<std::uint64_t>(pt_r.kind));
        bh = wppm_hash_dbl(bh, pt_r.lor_fwhm);
        bh = wppm_hash_dbl(bh, pt_r.gauss_fwhm);
        bh = wppm_hash_dbl(bh, pt_r.p[0]);
        bh = wppm_hash_dbl(bh, pt_r.p[1]);
        bh = wppm_hash_dbl(bh, comp_lor);
        bh = wppm_hash_dbl(bh, comp_gauss);
        bh = wppm_hash_dbl(bh, lh_ratio);
        bh = wppm_hash_dbl(bh, ymin_eff);
        bh = wppm_hash_dbl(bh, yref);
        bh = wppm_hash_mix(bh, static_cast<std::uint64_t>(ops_r.size()));
        for (const auto& op : ops_r) {
            bh = wppm_hash_mix(bh, static_cast<std::uint64_t>(op.kind));
            bh = wppm_hash_dbl(bh, op.f64[0]);
            bh = wppm_hash_dbl(bh, op.f64[1]);
            bh = wppm_hash_dbl(bh, op.f64[2]);
            bh = wppm_hash_mix(bh, static_cast<std::uint64_t>(op.i32[0]));
        }
        const std::size_t s0 = static_cast<std::size_t>(bh) & 63U;
        const std::size_t s1 = (s0 + 1U) & 63U;
        for (std::size_t si : {s0, s1}) {
            const auto& e = bp_ring[si];
            if (e.valid && e.hash == bh && e.n_u == n_u && e.lo_u == lo_u && e.dx_u == dx_u
                && e.tth_k == tth_k && e.eff_pk_step == eff_pk_step
                && e.rs_mm == in.rs_mm && e.rp_mm == in.rp_mm
                && e.comp_lor == comp_lor && e.comp_gauss == comp_gauss && e.lh_ratio == lh_ratio
                && e.has_ymin_eff == has_ymin_eff && e.ymin_eff == ymin_eff
                && e.has_yref == has_yref && e.yref == yref
                && peak_type_equal(e.pt_r, pt_r) && conv_ops_equal(e.ops_r, ops_r)) {
                bp_hit = &e;
                break;
            }
        }
    }

    static thread_local std::vector<double> tls_u_grid, tls_prof_u, tls_next_u, tls_x_loc_sh;
    const double* u_ptr = nullptr;
    const double* base_prof_ptr = nullptr;
    if (bp_hit != nullptr) {
        u_ptr = bp_hit->u_grid.data();
        base_prof_ptr = bp_hit->prof_u.data();
    } else {
        tls_u_grid.resize(n_u);
        for (std::size_t i = 0; i < n_u; ++i) tls_u_grid[i] = lo_u + static_cast<double>(i) * dx_u;
        tls_prof_u.clear();
        convolve_peak_pipeline_impl(
            tls_u_grid.data(), n_u, nullptr, ops_r, tth_k, eff_pk_step, in.rs_mm, in.rp_mm, pt_r,
            comp_lor, comp_gauss, lh_ratio, true, 1.0,
            has_ymin_eff, ymin_eff, has_yref, yref,
            {}, in.shat_data, &in.pre_kerns, true, tls_prof_u);
        if (can_cache_base) {
            const std::size_t s0 = static_cast<std::size_t>(bh) & 63U;
            const std::size_t s1 = (s0 + 1U) & 63U;
            const std::size_t dst_s = !bp_ring[s0].valid ? s0 : (!bp_ring[s1].valid ? s1 : ((bp_evict++ & 1U) ? s1 : s0));
            WppmBaseProfEntry& dst = bp_ring[dst_s];
            dst.valid = true;
            dst.hash = bh;
            dst.n_u = n_u; dst.lo_u = lo_u; dst.dx_u = dx_u;
            dst.tth_k = tth_k; dst.eff_pk_step = eff_pk_step;
            dst.rs_mm = in.rs_mm; dst.rp_mm = in.rp_mm;
            dst.pt_r = pt_r;
            dst.comp_lor = comp_lor; dst.comp_gauss = comp_gauss; dst.lh_ratio = lh_ratio;
            dst.has_ymin_eff = has_ymin_eff; dst.ymin_eff = ymin_eff;
            dst.has_yref = has_yref; dst.yref = yref;
            dst.ops_r = ops_r;
            dst.u_grid = tls_u_grid;
            dst.prof_u = tls_prof_u;
            u_ptr = dst.u_grid.data();
            base_prof_ptr = dst.prof_u.data();
        } else {
            u_ptr = tls_u_grid.data();
            base_prof_ptr = tls_prof_u.data();
        }
    }

    tls_next_u.resize(n_u);
    const double* final_prof_ptr = base_prof_ptr;
    for (std::int32_t wi = w0; wi < w1; ++wi) {
        const double* wp = in.wppm_params + static_cast<std::size_t>(wi) * 12;
        const auto skind = static_cast<WppmShapeKind>(in.wppm_kinds[wi]);
        // wp = [mu, sigma, kc, h0, h1, h2, h3, l_max, th2_range, min_th2_or_NaN, break_on_small, ft_min]
        const double* src_wi = (wi == w0) ? base_prof_ptr : tls_prof_u.data();
        wppm_ft_conv_analytical_impl(
            u_ptr, src_wi, n_u,
            tth_k, in.lam_ref, wp[7], wp[8], wp[9], wp[10],
            in.wppm_correct_is[wi] != 0, wp[11], true,
            skind, wp, nullptr, nullptr, 0, tls_next_u.data());
        if (wi + 1 < w1) {
            tls_prof_u.assign(tls_next_u.begin(), tls_next_u.end());
        } else {
            final_prof_ptr = tls_next_u.data();
        }
    }

    // x_loc passed here is x_eval[i_lo:i_hi] - th2_off
    tls_x_loc_sh.resize(n_loc);
    for (std::size_t i = 0; i < n_loc; ++i) tls_x_loc_sh[i] = x_loc[i] - th2_off;
    prof_out.resize(n_loc);
    linear_interp_grid(tls_x_loc_sh.data(), n_loc, u_ptr, final_prof_ptr, n_u, prof_out.data(), 0.0);
}

inline void bin_avg_lorentzian_cpp(
    const double* e_lo,
    const double* e_hi,
    const double* bw,
    std::size_t n,
    double x0,
    double fwhm,
    double* out
) noexcept {
    if (fwhm <= 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = (e_lo[i] <= x0 && x0 < e_hi[i]) ? (1.0 / bw[i]) : 0.0;
        }
        return;
    }
    const double gamma = 0.5 * fwhm;
    const double inv_g = 1.0 / gamma;
    const double inv_pi = 1.0 / kPi;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (std::atan((e_hi[i] - x0) * inv_g) - std::atan((e_lo[i] - x0) * inv_g)) * inv_pi / bw[i];
    }
}

inline void bin_avg_gaussian_cpp(
    const double* e_lo,
    const double* e_hi,
    const double* bw,
    std::size_t n,
    double x0,
    double fwhm,
    double* out
) noexcept {
    if (fwhm <= 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = (e_lo[i] <= x0 && x0 < e_hi[i]) ? (1.0 / bw[i]) : 0.0;
        }
        return;
    }
    const double scale = 1.66510922231539551271 / fwhm;  // 2*sqrt(ln2)
    for (std::size_t i = 0; i < n; ++i) {
        const double a = (e_lo[i] - x0) * scale;
        const double b = (e_hi[i] - x0) * scale;
        if ((a <= -8.0 && b <= -8.0) || (a >= 8.0 && b >= 8.0)) {
            out[i] = 0.0;
        } else {
            out[i] = 0.5 * (std::erf(b) - std::erf(a)) / bw[i];
        }
    }
}

inline void eval_unconvolved_peak_profile(
    const double* x_shifted,
    std::size_t n,
    double x0,
    const PeakTypeData& pt_r,
    double comp_lor,
    double comp_gauss,
    double lh_ratio,
    double loc_dx,
    double pk_step,
    bool has_ymin_eff,
    double ymin_on_ymax,
    bool has_yref,
    double yref,
    std::vector<double>& prof_out
) {
    prof_out.resize(n);
    if (n == 0) return;

    thread_local std::vector<double> tmp_buf;
    tmp_buf.clear();
    if (pt_r.kind == PeakKind::FP) {
        const double l_conv = pt_r.force_positive_fwhm ? std::abs(pt_r.lor_fwhm) : pt_r.lor_fwhm;
        const double g_conv = pt_r.force_positive_fwhm ? std::abs(pt_r.gauss_fwhm) : pt_r.gauss_fwhm;
        const double c_lor = pt_r.force_positive_fwhm ? std::abs(comp_lor) : comp_lor;
        const double c_gauss = pt_r.force_positive_fwhm ? std::abs(comp_gauss) : comp_gauss;
        const double l_tot = l_conv + c_lor;
        const double g_tot = std::hypot(g_conv, c_gauss);

        std::vector<double> e_lo(n), e_hi(n), bw(n);
        if (n == 1) {
            const double dx0 = (loc_dx > 0.0) ? loc_dx : ((pk_step > 0.0) ? pk_step : 0.01);
            e_lo[0] = x_shifted[0] - 0.5 * dx0;
            e_hi[0] = x_shifted[0] + 0.5 * dx0;
            bw[0] = dx0;
        } else {
            e_lo[0] = x_shifted[0] - 0.5 * (x_shifted[1] - x_shifted[0]);
            for (std::size_t i = 1; i < n; ++i) {
                e_lo[i] = x_shifted[i] - 0.5 * (x_shifted[i] - x_shifted[i - 1]);
            }
            for (std::size_t i = 0; i + 1 < n; ++i) {
                e_hi[i] = e_lo[i + 1];
            }
            e_hi[n - 1] = x_shifted[n - 1] + 0.5 * (x_shifted[n - 1] - x_shifted[n - 2]);
            for (std::size_t i = 0; i < n; ++i) {
                const double w = std::abs(e_hi[i] - e_lo[i]);
                bw[i] = (w > 0.0) ? w : 1e-12;
            }
        }
        if (g_tot <= 0.0) {
            bin_avg_lorentzian_cpp(e_lo.data(), e_hi.data(), bw.data(), n, x0, l_tot, prof_out.data());
        } else if (l_tot <= 0.0) {
            bin_avg_gaussian_cpp(e_lo.data(), e_hi.data(), bw.data(), n, x0, g_tot, prof_out.data());
        } else {
            static constexpr double gl16_x[16] = {
                -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
                -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
                0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
                0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499
            };
            static constexpr double gl16_w[16] = {
                0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
                0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
                0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
                0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541
            };
            std::vector<double> x_gl(n * 16), y_gl(n * 16);
            for (std::size_t i = 0; i < n; ++i) {
                const double half_bw = 0.5 * (e_hi[i] - e_lo[i]);
                const double mid = 0.5 * (e_lo[i] + e_hi[i]);
                for (int q = 0; q < 16; ++q) {
                    x_gl[i * 16 + static_cast<std::size_t>(q)] = mid + half_bw * gl16_x[q];
                }
            }
            eval_peak_type(pt_r, x_gl.data(), n * 16, x0, comp_lor, comp_gauss, lh_ratio, y_gl.data(), tmp_buf);
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (int q = 0; q < 16; ++q) {
                    acc += gl16_w[q] * y_gl[i * 16 + static_cast<std::size_t>(q)];
                }
                prof_out[i] = 0.5 * acc * (std::abs(e_hi[i] - e_lo[i]) / bw[i]);
            }
        }
    } else if (
        has_ymin_eff && ymin_on_ymax > 0.0 && !pt_r.numerical_area
        && pt_r.kind == PeakKind::PV && pt_r.p[0] == 0.0 && pt_r.lor_fwhm == 0.0
        && n >= 16 && x_shifted[n - 1] > x_shifted[0]
    ) {
        const double g_val = pt_r.force_positive_fwhm ? std::abs(pt_r.gauss_fwhm) : pt_r.gauss_fwhm;
        if (g_val > 0.0) {
            const double pk_top = kG1 / g_val;
            const double ref_max = has_yref ? yref : pk_top;
            const double thresh = ymin_on_ymax * ref_max;
            const double ratio = (pk_top > 0.0 && thresh > 0.0) ? (thresh / pk_top) : 0.0;
            if (ratio >= 1.0) {
                std::fill(prof_out.begin(), prof_out.end(), 0.0);
                return;
            } else if (ratio > 0.0) {
                const double half_cut = g_val * std::sqrt(-std::log(ratio) / kG2) + 1e-9;
                const std::size_t j_lo = static_cast<std::size_t>(std::lower_bound(x_shifted, x_shifted + n, x0 - half_cut) - x_shifted);
                const std::size_t j_hi = static_cast<std::size_t>(std::upper_bound(x_shifted, x_shifted + n, x0 + half_cut) - x_shifted);
                std::fill(prof_out.begin(), prof_out.begin() + static_cast<std::ptrdiff_t>(j_lo), 0.0);
                if (j_hi > j_lo) {
                    eval_gaussian(x_shifted + j_lo, j_hi - j_lo, x0, g_val, pt_r.force_positive_fwhm, false, prof_out.data() + j_lo);
                    for (std::size_t i = j_lo; i < j_hi; ++i) {
                        if (prof_out[i] < thresh) prof_out[i] = 0.0;
                    }
                }
                std::fill(prof_out.begin() + static_cast<std::ptrdiff_t>(j_hi), prof_out.end(), 0.0);
                return;
            }
        }
        eval_peak_type(pt_r, x_shifted, n, x0, comp_lor, comp_gauss, lh_ratio, prof_out.data(), tmp_buf);
    } else {
        eval_peak_type(pt_r, x_shifted, n, x0, comp_lor, comp_gauss, lh_ratio, prof_out.data(), tmp_buf);
    }
    if (has_ymin_eff && ymin_on_ymax > 0.0 && pt_r.kind != PeakKind::FP) {
        double ref_max = yref;
        if (pt_r.kind == PeakKind::FP) {
            ref_max = 0.0;
            for (double v : prof_out) ref_max = std::max(ref_max, v);
        } else if (!has_yref) {
            eval_peak_type(pt_r, &x0, 1, x0, comp_lor, comp_gauss, lh_ratio, &ref_max, tmp_buf);
        }
        if (ref_max > 0.0) {
            const double thresh = ymin_on_ymax * ref_max;
            for (std::size_t i = 0; i < n; ++i) {
                if (prof_out[i] < thresh) prof_out[i] = 0.0;
            }
        }
    }
}

inline void synthesize_single_reflection_lines(
    std::size_t b,
    const UnbufferedInputs& in,
    bool is_unif,
    double x0_g,
    double inv_dx,
    std::int64_t& r_i_lo_out,
    std::int64_t& r_i_hi_out,
    std::vector<double>& r_buf_out,
    bool accumulate_directly,
    double* y_calc_direct
) {
    r_i_lo_out = static_cast<std::int64_t>(in.n_x);
    r_i_hi_out = 0;
    const double intensity = (in.intensities != nullptr) ? in.intensities[b] : 1.0;
    if (intensity == 0.0) return;

    const double th2_0 = in.th2_0[b];
    const double th2_off = in.th2_off[b];
    const double th_r = 0.5 * th2_0 * kDegToRad;
    const double eff_pk_step = in.pk_steps[b];
    const double loc_dx = in.loc_dxs[b];
    const bool unbounded_base = (in.unbounded_x[b] != 0);

    PeakTypeData pt_r;
    pt_r.kind = in.peak_kind;
    for (int p = 0; p < 4; ++p) pt_r.p[p] = in.pt_params[b * 4 + static_cast<std::size_t>(p)];
    pt_r.lor_fwhm = in.pt_lor[b];
    pt_r.gauss_fwhm = in.pt_gauss[b];
    pt_r.more_accurate_voigt = in.more_accurate_voigt;
    pt_r.numerical_lor_gauss_conv = in.numerical_lor_gauss_conv;
    pt_r.force_positive_fwhm = in.force_positive_fwhm;
    pt_r.numerical_area = in.numerical_area;

    const std::int32_t o0 = in.op_offs[b];
    const std::int32_t o1 = in.op_offs[b + 1];
    thread_local std::vector<ConvOpDesc> tls_ops_r;
    std::vector<ConvOpDesc>& ops_r = tls_ops_r;
    ops_r.clear();
    ops_r.reserve(static_cast<std::size_t>(o1 - o0));
    for (std::int32_t oi = o0; oi < o1; ++oi) {
        ConvOpDesc d;
        d.kind = static_cast<ConvOpKind>(in.op_kinds[oi]);
        for (int c = 0; c < 8; ++c) d.f64[c] = in.op_f64[oi * 8 + c];
        for (int c = 0; c < 4; ++c) d.i32[c] = in.op_i32[oi * 4 + c];
        ops_r.push_back(d);
    }

    std::int32_t w0 = 0, w1 = 0;
    double max_wppm_range = 0.0;
    if (in.has_wppm) {
        w0 = in.wppm_offs[b];
        w1 = in.wppm_offs[b + 1];
        for (std::int32_t wi = w0; wi < w1; ++wi) {
            max_wppm_range = std::max(max_wppm_range, in.wppm_params[static_cast<std::size_t>(wi) * 12 + 8]);
        }
    }

    const double x_min = in.x_eval[0];
    const double x_max = in.x_eval[in.n_x - 1];
    const double* comp_th2_row = in.em_th2_0 + b * in.k_em;
    const double* comp_l_row = in.em_lor + b * in.k_em;
    const double* comp_g_row = in.em_gauss + b * in.k_em;

    // Analytical AbsorptionEdgeSpec path (simulator.py:6930-7168)
    if (in.has_abs_edge) {
        const double edge_v = in.abs_edge_params[0];
        const double a_white = in.abs_edge_params[1];
        const double b_white = in.abs_edge_params[2];
        const double a_erf = in.abs_edge_params[3];
        const double edge_extra = in.abs_edge_params[4];
        const double min_lam = in.abs_edge_params[5];
        const double max_lam = in.abs_edge_params[6];
        const double tth_center = th2_0 + th2_off;
        const double sin_th_r = std::max(std::abs(std::sin(th_r)), 1e-12);
        const double d_ref = in.lam_ref / (2.0 * sin_th_r);

        bool has_lor_op = false, has_gauss_op = false;
        for (const auto& op : ops_r) {
            if (op.kind == ConvOpKind::LOR) has_lor_op = true;
            else if (op.kind == ConvOpKind::GAUSS) has_gauss_op = true;
        }
        PeakTypeData pt_comb = pt_r;
        if (has_lor_op) pt_comb.lor_fwhm = 0.0;
        if (has_gauss_op) pt_comb.gauss_fwhm = 0.0;
        const bool has_sample_w = (pt_comb.lor_fwhm != 0.0) || (pt_comb.gauss_fwhm != 0.0);

        double u_lo = 179.99, u_hi = 0.01;
        if (ops_r.empty() && w0 == w1 && !has_sample_w) {
            double y_peak_max = 0.0;
            for (std::size_t k = 0; k < in.k_em; ++k) {
                const double l_k = std::max(comp_l_row[k], 1e-6);
                y_peak_max = std::max(y_peak_max, std::abs(in.em_w[k]) / l_k);
            }
            if (y_peak_max <= 0.0) y_peak_max = 1.0;
            const double ymin_v = std::max(in.ymin_on_ymax > 0.0 ? in.ymin_on_ymax : 0.001, 1e-6);
            for (std::size_t k = 0; k < in.k_em; ++k) {
                const double th2_l0 = comp_th2_row[k];
                if (!std::isfinite(th2_l0) || in.em_w[k] == 0.0) continue;
                const double tth_k = th2_l0 + th2_off;
                const double l_k = comp_l_row[k];
                const double g_k = comp_g_row[k];
                const double pk_h = std::abs(in.em_w[k]) / std::max(l_k, 1e-6);
                const double ratio = pk_h / std::max(ymin_v * y_peak_max, 1e-12);
                double half_k = (l_k > 0.0) ? (0.5 * l_k * std::sqrt(std::max(ratio - 1.0, 1.0))) : 0.0;
                half_k = std::max({half_k, 5.0 * g_k, 0.25});
                u_lo = std::min(u_lo, tth_k - half_k);
                u_hi = std::max(u_hi, tth_k + half_k);
            }
            u_lo = std::max(0.01, std::min(u_lo, tth_center - 6.0));
            u_hi = std::min(179.99, std::max(u_hi, tth_center + 0.25));
        } else {
            double cl_max = 0.0, cg_max = 0.0;
            for (std::size_t k = 0; k < in.k_em; ++k) {
                cl_max = std::max(cl_max, comp_l_row[k]);
                cg_max = std::max(cg_max, comp_g_row[k]);
            }
            double hw = estimate_local_half_window(pt_r, ops_r, max_wppm_range, cl_max, cg_max, 1.0,
                                                   tth_center, in.rs_mm, in.ymin_on_ymax > 0.0 ? in.ymin_on_ymax : 0.001, false, 0.0, eff_pk_step);
            hw = std::max(hw, 6.0);
            u_lo = std::max(0.01, tth_center - hw);
            u_hi = std::min(179.99, tth_center + hw);
        }
        if (!std::isnan(max_lam) && d_ref > 0.0) {
            const double s_hi = max_lam / (2.0 * d_ref);
            if (std::abs(s_hi) < 0.9999) u_hi = std::min(179.99, std::max(u_hi, 2.0 * std::asin(s_hi) * kRadToDeg + th2_off));
        }
        if (!std::isnan(min_lam) && d_ref > 0.0) {
            const double s_lo = min_lam / (2.0 * d_ref);
            if (std::abs(s_lo) < 0.9999) u_lo = std::max(0.01, std::min(u_lo, 2.0 * std::asin(s_lo) * kRadToDeg + th2_off));
        }
        if (u_hi < x_min || u_lo > x_max) return;
        auto [i_lo, i_hi] = fast_bounds(in.x_eval, in.n_x, u_lo, u_hi, is_unif, x0_g, inv_dx);
        if (i_hi <= i_lo) return;

        const double dx_u = (eff_pk_step > 0.0) ? eff_pk_step : 0.01;
        const std::int64_t n_lo = std::max<std::int64_t>(4, static_cast<std::int64_t>(std::ceil((tth_center - u_lo) / dx_u)));
        const std::int64_t n_hi = std::max<std::int64_t>(4, static_cast<std::int64_t>(std::ceil((u_hi - tth_center) / dx_u)));
        const std::size_t n_u = static_cast<std::size_t>(n_lo + n_hi + 1);
        std::vector<double> u_grid(n_u);
        for (std::int64_t i = -n_lo; i <= n_hi; ++i) u_grid[static_cast<std::size_t>(i + n_lo)] = tth_center + static_cast<double>(i) * dx_u;

        std::vector<double> y_comb(n_u, 0.0), line_buf(n_u), tmp_buf;
        bool used_subgrid_pt_eval = false;
        for (std::size_t k = 0; k < in.k_em; ++k) {
            const double th2_l0 = comp_th2_row[k];
            if (!std::isfinite(th2_l0)) continue;
            const double tth_k = th2_l0 + th2_off;
            const double w_k = in.em_w[k];
            if (w_k == 0.0) continue;
            const double c_lor = comp_l_row[k];
            const double c_gauss = comp_g_row[k];
            const double lh_r = in.lh_ratios[k];
            const double tot_w = std::abs(c_lor + pt_comb.lor_fwhm) + std::abs(c_gauss + pt_comb.gauss_fwhm) + std::abs(pt_comb.p[0]);
            const bool subgrid_pt = ops_r.empty() && (tot_w > 0.0) && (tot_w < 0.9 * dx_u);
            if ((pt_comb.kind == PeakKind::FP || pt_comb.kind == PeakKind::PV) && (tot_w >= 0.9 * dx_u || subgrid_pt) && tot_w > 0.0) {
                if (subgrid_pt) used_subgrid_pt_eval = true;
                eval_peak_type(pt_comb, u_grid.data(), n_u, tth_k, c_lor, c_gauss, lh_r, line_buf.data(), tmp_buf, in.allow_core_tail);
                for (std::size_t i = 0; i < n_u; ++i) y_comb[i] += w_k * line_buf[i];
            } else {
                convolve_peak_pipeline_impl(
                    u_grid.data(), n_u, nullptr, {}, tth_k, dx_u, in.rs_mm, in.rp_mm, pt_comb,
                    c_lor, c_gauss, lh_r, true, w_k, false, 0.0, false, 0.0,
                    {}, in.shat_data, &in.pre_kerns, false, line_buf, in.allow_core_tail);
                for (std::size_t i = 0; i < n_u; ++i) y_comb[i] += line_buf[i];
            }
        }
        if (!ops_r.empty()) {
            std::vector<double> conv_comb;
            convolve_peak_pipeline_impl(
                u_grid.data(), n_u, y_comb.data(), ops_r, tth_center, dx_u, in.rs_mm, in.rp_mm, pt_comb,
                0.0, 0.0, 1.0, true, 1.0, false, 0.0, false, 0.0,
                {}, in.shat_data, &in.pre_kerns, true, conv_comb, in.allow_core_tail);
            double scale_raw = 1.0;
            for (const auto& op : ops_r) {
                if (op.kind == ConvOpKind::LPSD && op.i32[0] == 0) {
                    ConvKernel k = build_kernel_for_op(op, tth_center, dx_u, in.rs_mm, in.rp_mm, true, in.shat_data, &in.pre_kerns);
                    scale_raw *= k.attenuation;
                }
            }
            for (std::size_t i = 0; i < n_u; ++i) y_comb[i] = conv_comb[i] * scale_raw;
        }
        double area_comb_sum = 0.0;
        for (double v : y_comb) area_comb_sum += v;
        const double area_comb = area_comb_sum * dx_u;
        if (w0 < w1) {
            std::vector<double> next_u(n_u);
            for (std::int32_t wi = w0; wi < w1; ++wi) {
                const double* wp = in.wppm_params + static_cast<std::size_t>(wi) * 12;
                const auto skind = static_cast<WppmShapeKind>(in.wppm_kinds[wi]);
                wppm_ft_conv_analytical_impl(
                    u_grid.data(), y_comb.data(), n_u,
                    tth_center, in.lam_ref, wp[7], wp[8], wp[9], wp[10],
                    in.wppm_correct_is[wi] != 0, wp[11], true,
                    skind, wp, nullptr, nullptr, 0, next_u.data());
                const double w_sc = compute_wppm_fft_scale(tth_center, dx_u, in.lam_ref, wp[8], wp[9]);
                for (std::size_t i = 0; i < n_u; ++i) y_comb[i] = next_u[i] * w_sc;
            }
        }
        double raw_edge_scale = 1.0;
        for (const auto& op : ops_r) {
            if (op.kind == ConvOpKind::HAT || op.kind == ConvOpKind::ONE_ON_X
                || op.kind == ConvOpKind::EXP_CONV_CONST || op.kind == ConvOpKind::AXIAL_CONV) {
                ConvKernel k = build_kernel_for_op(op, tth_center, dx_u, in.rs_mm, in.rp_mm, true, in.shat_data, &in.pre_kerns);
                raw_edge_scale *= k.raw_weight_sum;
            } else if (op.kind == ConvOpKind::LPSD && op.f64[0] > 0.0 && op.f64[1] > 0.0) {
                const double eq_rad = op.f64[1] * kDegToRad;
                const double th2_rad = op.f64[0] * kDegToRad;
                const double denom = std::max(dx_u * std::abs(std::sin(th_r)), 1e-8);
                raw_edge_scale *= (8.0 / 3.14159265358979323846) * eq_rad * th2_rad / denom;
            }
        }
        double sum_em_w = 0.0;
        for (std::size_t k = 0; k < in.k_em; ++k) {
            if (std::isfinite(comp_th2_row[k])) sum_em_w += in.em_w[k];
        }
        const double area_target = used_subgrid_pt_eval ? sum_em_w : area_comb;
        const double tan_th = std::tan(th_r);
        const double safe_tan = (std::abs(tan_th) > 1e-12) ? tan_th : 1e-12;
        std::vector<double> y_edge(n_u);
        double area_edge_sum = 0.0;
        for (std::size_t i = 0; i < n_u; ++i) {
            const double lam_u = 2.0 * d_ref * std::sin(0.5 * (u_grid[i] - th2_off) * kDegToRad);
            const double dl = lam_u - edge_v;
            const double step_v = edge_extra + 0.5 * (1.0 + std::erf(a_erf * dl));
            const double white_v = (a_white != 0.0) ? (a_white * std::exp(-b_white * dl * dl) / safe_tan) : 0.0;
            const double ve = (y_comb[i] * raw_edge_scale + white_v) * step_v;
            y_edge[i] = ve;
            area_edge_sum += ve;
        }
        const double area_edge = area_edge_sum * dx_u;
        if (area_target > 0.0 && area_edge > 0.0) {
            const double sc_ae = area_target / area_edge;
            for (double& v : y_edge) v *= sc_ae;
        } else if (area_edge > 0.0) {
            const double inv_ae = 1.0 / area_edge;
            for (double& v : y_edge) v *= inv_ae;
        }
        const std::size_t n_loc = static_cast<std::size_t>(i_hi - i_lo);
        std::vector<double> loc_out(n_loc);
        linear_interp_grid(in.x_eval + i_lo, n_loc, u_grid.data(), y_edge.data(), n_u, loc_out.data(), 0.0);
        if (accumulate_directly) {
            for (std::size_t q = 0; q < n_loc; ++q) {
                y_calc_direct[static_cast<std::size_t>(i_lo) + q] += intensity * loc_out[q];
            }
        } else {
            r_i_lo_out = i_lo;
            r_i_hi_out = i_hi;
            r_buf_out.resize(n_loc);
            for (std::size_t q = 0; q < n_loc; ++q) r_buf_out[q] = intensity * loc_out[q];
        }
        return;
    }

    // Ultra-fast exact symmetric path for single-line unconvolved FP Voigt/PV peaks
    // on uniform grids (avoids x_loc_shifted, u_grid, prof_loc, and halves exp/div calls).
    if (
        in.k_em == 1
        && ops_r.empty()
        && w0 == w1
        && is_unif
        && inv_dx > 0.0
        && eff_pk_step > 0.0
        && in.ymin_on_ymax > 0.0
        && !pt_r.numerical_area
        && !pt_r.more_accurate_voigt
        && !pt_r.numerical_lor_gauss_conv
        && pt_r.kind == PeakKind::FP
        && std::isfinite(comp_th2_row[0])
        && in.em_w[0] > 0.0
    ) {
        const double th2_l0 = comp_th2_row[0];
        const double w_k = in.em_w[0];
        const double comp_lor = comp_l_row[0];
        const double comp_gauss = comp_g_row[0];
        const double lh_ratio = in.lh_ratios[0];
        const double dx_line = 1.0 / inv_dx;
        const double tth_k = th2_l0 + th2_off;
        if (!(approx_peak_fwhm_cpp(pt_r, comp_lor, comp_gauss, lh_ratio) < 1.0 * dx_line)) {
            double eff_g = comp_gauss;
            double eff_l = comp_lor;
            double pt_g = pt_r.gauss_fwhm;
            double pt_l = pt_r.lor_fwhm;
            const double l_scale = std::max(1.0, std::abs(eff_l) + std::abs(pt_l));
            const double g_scale = std::max(1.0, std::abs(eff_g) + std::abs(pt_g));
            if (std::abs(eff_g) > 0.0 && std::abs(eff_g) <= 1e-12 * l_scale) eff_g = 0.0;
            if (std::abs(eff_l) > 0.0 && std::abs(eff_l) <= 1e-12 * g_scale) eff_l = 0.0;
            if (std::abs(pt_g) > 0.0 && std::abs(pt_g) <= 1e-12 * l_scale) pt_g = 0.0;
            if (std::abs(pt_l) > 0.0 && std::abs(pt_l) <= 1e-12 * g_scale) pt_l = 0.0;
            if (
                (eff_l + pt_l != 0.0 || eff_g != 0.0 || pt_g != 0.0)
                && (pt_r.force_positive_fwhm || (eff_g >= 0.0 && pt_g >= 0.0 && eff_l >= 0.0 && pt_l >= 0.0))
            ) {
                const double l_eff = pt_r.force_positive_fwhm ? std::abs(eff_l + pt_l) : (eff_l + pt_l);
                const double g_pt_v = pt_r.force_positive_fwhm ? std::abs(pt_g) : pt_g;
                const double g_eff = std::hypot(eff_g, g_pt_v);
                double hv_fast = 0.0;
                double eta_fast = 0.0;
                if (g_eff == 0.0) {
                    hv_fast = validate_width(l_eff, pt_r.force_positive_fwhm);
                    eta_fast = 1.0;
                } else if (l_eff == 0.0) {
                    hv_fast = validate_width(g_eff, pt_r.force_positive_fwhm);
                    eta_fast = 0.0;
                } else if (g_eff < (0.0005 / 0.9995) * l_eff) {
                    const double t_v = l_eff / (g_eff + l_eff);
                    const double u_v = std::clamp((t_v - 0.9995) / 0.0005, 0.0, 1.0);
                    const double fh_v = VoigtSplineTables::last_fh() * (1.0 - u_v) + u_v;
                    const double eta_v = VoigtSplineTables::last_feta() * (1.0 - u_v) + u_v;
                    hv_fast = validate_width((g_eff + l_eff) * fh_v, pt_r.force_positive_fwhm);
                    eta_fast = std::clamp(eta_v, 0.0, 1.0);
                } else {
                    const double total = g_eff + l_eff;
                    const double t_v = std::min(l_eff / total, VoigtSplineTables::t_max());
                    const auto& tbl = voigt_tables();
                    hv_fast = validate_width(total * tbl.eval_fh(t_v), pt_r.force_positive_fwhm);
                    eta_fast = std::clamp(tbl.eval_feta(t_v), 0.0, 1.0);
                }
                const double inv_h = 1.0 / hv_fast;
                const double gau_c = (1.0 - eta_fast) * (kG1 * inv_h);
                const double lor_c = eta_fast * (kL1 * inv_h);
                const double val0 = w_k * (lor_c + gau_c);
                const double thresh = in.ymin_on_ymax * val0;
                const double stop_v = (eff_pk_step <= 0.005) ? (0.949999 * thresh) : thresh;
                const double quick_hw = std::min(25.0, 6.0 * hv_fast + 8.0 * eff_pk_step + ((eta_fast > 1e-4) ? 5.0 * hv_fast : 0.0));
                if (tth_k + quick_hw >= x_min && tth_k - quick_hw <= x_max) {
                    thread_local std::vector<double> tls_half;
                    tls_half.clear();
                    tls_half.push_back(val0);
                    bool closed_fast = false;
                    const double step_inv_h = eff_pk_step * inv_h;
                    for (std::int64_t j = 1; j <= 4096; ++j) {
                        const double sdx = static_cast<double>(j) * step_inv_h;
                        const double dx2 = sdx * sdx;
                        const double g_arg = kG2 * dx2;
                        const double pv = (eta_fast == 0.0)
                            ? ((g_arg < 50.0) ? (w_k * gau_c * std::exp(-g_arg)) : 0.0)
                            : (w_k * (lor_c / (1.0 + kL2 * dx2) + ((g_arg < 50.0) ? (gau_c * std::exp(-g_arg)) : 0.0)));
                        if (pv < stop_v) {
                            tls_half.push_back(0.0);
                            closed_fast = true;
                            break;
                        }
                        tls_half.push_back(pv);
                    }
                    if (closed_fast) {
                        if (eff_pk_step <= 0.005 && thresh > 0.0) {
                            smooth_ymin_clip(tls_half, thresh);
                        }
                        const std::int64_t j_max = static_cast<std::int64_t>(tls_half.size()) - 1;
                        const double half_span = static_cast<double>(j_max) * eff_pk_step;
                        const std::int64_t q_lo = std::max<std::int64_t>(
                            0, static_cast<std::int64_t>(std::ceil(((tth_k - half_span) - x0_g) * inv_dx)));
                        const std::int64_t q_hi = std::min<std::int64_t>(
                            static_cast<std::int64_t>(in.n_x),
                            static_cast<std::int64_t>(std::floor(((tth_k + half_span) - x0_g) * inv_dx)) + 1);
                        if (q_hi > q_lo) {
                            const double inv_pk_step = 1.0 / eff_pk_step;
                            const double* h_ptr = tls_half.data();
                            const std::int64_t h_sz = static_cast<std::int64_t>(tls_half.size());
                            if (!accumulate_directly) {
                                r_i_lo_out = q_lo;
                                r_i_hi_out = q_hi;
                                r_buf_out.resize(static_cast<std::size_t>(q_hi - q_lo));
                            }
                            if (std::abs(dx_line - eff_pk_step) <= 1e-12 * eff_pk_step) {
                                const double xq0 = (x0_g + static_cast<double>(q_lo) * dx_line) - th2_off;
                                const double pos0 = (xq0 - th2_l0) * inv_pk_step;
                                std::int64_t k = static_cast<std::int64_t>(std::floor(pos0));
                                const double frac = pos0 - static_cast<double>(k);
                                const double w_a = intensity * (1.0 - frac);
                                const double w_b = intensity * frac;
                                if (accumulate_directly) {
                                    for (std::int64_t q = q_lo; q < q_hi; ++q, ++k) {
                                        const std::int64_t ak = (k >= 0) ? k : -k;
                                        const std::int64_t ak1 = (k + 1 >= 0) ? (k + 1) : -(k + 1);
                                        const double y0 = (ak < h_sz) ? h_ptr[ak] : 0.0;
                                        const double y1 = (ak1 < h_sz) ? h_ptr[ak1] : 0.0;
                                        y_calc_direct[static_cast<std::size_t>(q)] += w_a * y0 + w_b * y1;
                                    }
                                } else {
                                    double* dst = r_buf_out.data();
                                    for (std::int64_t q = q_lo; q < q_hi; ++q, ++k) {
                                        const std::int64_t ak = (k >= 0) ? k : -k;
                                        const std::int64_t ak1 = (k + 1 >= 0) ? (k + 1) : -(k + 1);
                                        const double y0 = (ak < h_sz) ? h_ptr[ak] : 0.0;
                                        const double y1 = (ak1 < h_sz) ? h_ptr[ak1] : 0.0;
                                        dst[static_cast<std::size_t>(q - q_lo)] = w_a * y0 + w_b * y1;
                                    }
                                }
                            } else {
                                if (accumulate_directly) {
                                    for (std::int64_t q = q_lo; q < q_hi; ++q) {
                                        const double xq = (x0_g + static_cast<double>(q) * dx_line) - th2_off;
                                        const double pos = (xq - th2_l0) * inv_pk_step;
                                        const std::int64_t k = static_cast<std::int64_t>(std::floor(pos));
                                        const double frac = pos - static_cast<double>(k);
                                        const std::int64_t ak = (k >= 0) ? k : -k;
                                        const std::int64_t ak1 = (k + 1 >= 0) ? (k + 1) : -(k + 1);
                                        const double y0 = (ak < h_sz) ? h_ptr[ak] : 0.0;
                                        const double y1 = (ak1 < h_sz) ? h_ptr[ak1] : 0.0;
                                        y_calc_direct[static_cast<std::size_t>(q)] += intensity * (y0 * (1.0 - frac) + y1 * frac);
                                    }
                                } else {
                                    double* dst = r_buf_out.data();
                                    for (std::int64_t q = q_lo; q < q_hi; ++q) {
                                        const double xq = (x0_g + static_cast<double>(q) * dx_line) - th2_off;
                                        const double pos = (xq - th2_l0) * inv_pk_step;
                                        const std::int64_t k = static_cast<std::int64_t>(std::floor(pos));
                                        const double frac = pos - static_cast<double>(k);
                                        const std::int64_t ak = (k >= 0) ? k : -k;
                                        const std::int64_t ak1 = (k + 1 >= 0) ? (k + 1) : -(k + 1);
                                        const double y0 = (ak < h_sz) ? h_ptr[ak] : 0.0;
                                        const double y1 = (ak1 < h_sz) ? h_ptr[ak1] : 0.0;
                                        dst[static_cast<std::size_t>(q - q_lo)] = intensity * (y0 * (1.0 - frac) + y1 * frac);
                                    }
                                }
                            }
                        }
                        return;
                    }
                } else {
                    // Quick check only if eta is non-trivial: verify edge value < stop_v before skipping
                    const double sdx_q = quick_hw * inv_h;
                    const double dx2_q = sdx_q * sdx_q;
                    const double g_arg_q = kG2 * dx2_q;
                    const double pv_q = (eta_fast == 0.0)
                        ? ((g_arg_q < 50.0) ? (w_k * gau_c * std::exp(-g_arg_q)) : 0.0)
                        : (w_k * (lor_c / (1.0 + kL2 * dx2_q) + ((g_arg_q < 50.0) ? (gau_c * std::exp(-g_arg_q)) : 0.0)));
                    if (pv_q < stop_v) return;
                }
            }
        }
    }

    // Standard per-emission-line accumulation on localized window
    struct Chunk {
        std::int64_t i_lo;
        std::int64_t i_hi;
        std::vector<double> vals;
    };
    std::vector<Chunk> chunks;
    if (!accumulate_directly && in.k_em > 1) chunks.reserve(in.k_em);
    thread_local std::vector<double> tls_x_loc_shifted;
    thread_local std::vector<double> tls_prof_loc;

    for (std::size_t k_line = 0; k_line < in.k_em; ++k_line) {
        const double th2_l0 = comp_th2_row[k_line];
        if (!std::isfinite(th2_l0)) continue;
        const double tth_k = th2_l0 + th2_off;
        const double w_k = in.em_w[k_line];
        if (w_k == 0.0) continue;
        const double comp_lor = comp_l_row[k_line];
        const double comp_gauss = comp_g_row[k_line];
        const double lh_ratio = in.lh_ratios[k_line];
        const bool unb = unbounded_base || (tth_k > 180.0);
        const double eff_ymin = (in.ymin_on_ymax > 0.0) ? in.ymin_on_ymax : 0.001;
        const double half_win = estimate_local_half_window(
            pt_r, ops_r, max_wppm_range, comp_lor, comp_gauss, lh_ratio,
            tth_k, in.rs_mm, eff_ymin, unb, loc_dx, eff_pk_step, in.ymin_on_ymax > 0.0);
        if (tth_k + half_win < x_min || tth_k - half_win > x_max) continue;

        const CoreTailBounds* cb_in = (in.core_bounds_in != nullptr) ? (in.core_bounds_in + b * in.k_em + k_line) : nullptr;
        CoreTailBounds* cb_out = (in.core_bounds_out != nullptr) ? (in.core_bounds_out + b * in.k_em + k_line) : nullptr;
        std::int64_t i_lo = 0, i_hi = 0;
        if (cb_in != nullptr && cb_in->active && cb_in->i_lo >= 0 && cb_in->i_hi <= static_cast<std::int64_t>(in.n_x) && cb_in->i_hi > cb_in->i_lo) {
            i_lo = cb_in->i_lo;
            i_hi = cb_in->i_hi;
        } else {
            std::tie(i_lo, i_hi) = fast_bounds(in.x_eval, in.n_x, tth_k - half_win, tth_k + half_win, is_unif, x0_g, inv_dx);
        }
        if (cb_out != nullptr) {
            cb_out->i_lo = i_lo;
            cb_out->i_hi = i_hi;
        }
        if (i_hi <= i_lo) continue;
        const std::size_t n_loc = static_cast<std::size_t>(i_hi - i_lo);
        tls_x_loc_shifted.resize(n_loc);
        std::vector<double>& x_loc_shifted = tls_x_loc_shifted;
        for (std::size_t q = 0; q < n_loc; ++q) {
            x_loc_shifted[q] = in.x_eval[static_cast<std::size_t>(i_lo) + q] - th2_off;
        }

        const bool has_ymin_eff = (in.ymin_on_ymax > 0.0);
        bool has_yref = false;
        double yref = 0.0;
        if (has_ymin_eff) {
            if (in.k_em == 1) {
                std::tie(has_yref, yref) = compute_single_line_ymin_ref_peak_max(
                    x_loc_shifted.data(), n_loc, th2_l0, eff_pk_step, in.rs_mm, in.rp_mm, pt_r, ops_r,
                    comp_lor, comp_gauss, lh_ratio, in.ymin_on_ymax, in.shat_data, &in.pre_kerns);
            } else {
                std::tie(has_yref, yref) = compute_cluster_ymin_ref_peak_max(
                    k_line, in.k_em, in.em_lo, in.em_w, comp_l_row, comp_g_row, in.lh_ratios,
                    in.lam_ref, in.ymin_on_ymax, pt_r, th2_l0);
            }
        }

        tls_prof_loc.clear();
        std::vector<double>& prof_loc = tls_prof_loc;
        const double dx_line = (n_loc >= 2) ? std::abs(x_loc_shifted[1] - x_loc_shifted[0]) : ((loc_dx > 0.0) ? loc_dx : eff_pk_step);
        const bool ops_pure_lg = false;
        const PeakTypeData pt_eff_line = pt_r;
        (void)dx_line;
        if (w0 < w1) {
            eval_line_with_wppm(
                in.x_eval + i_lo, n_loc, th2_l0, th2_off, th_r, pt_r, ops_r, in, w0, w1,
                comp_lor, comp_gauss, lh_ratio, eff_pk_step, half_win,
                has_ymin_eff, in.ymin_on_ymax, has_yref, yref, prof_loc);
        } else if (ops_pure_lg && !pt_r.numerical_area) {
            eval_unconvolved_peak_profile(
                x_loc_shifted.data(), n_loc, th2_l0, pt_eff_line,
                comp_lor, comp_gauss, lh_ratio, loc_dx, eff_pk_step,
                has_ymin_eff, in.ymin_on_ymax, has_yref, yref, prof_loc);
        } else if (
            ops_r.empty() && !pt_r.numerical_area
            && (
                (pt_r.kind == PeakKind::PV && std::abs(comp_lor) <= 1e-6 && std::abs(comp_gauss) <= 1e-6)
                || (pt_r.kind == PeakKind::FP && approx_peak_fwhm_cpp(pt_r, comp_lor, comp_gauss, lh_ratio) < 1.0 * dx_line)
                || (
                    (pt_r.kind == PeakKind::SPV || pt_r.kind == PeakKind::PVII || pt_r.kind == PeakKind::SPVII)
                    && approx_peak_fwhm_cpp(pt_r, comp_lor, comp_gauss, lh_ratio) >= 2.0 * dx_line
                )
            )
        ) {
            eval_unconvolved_peak_profile(
                x_loc_shifted.data(), n_loc, th2_l0, pt_r,
                comp_lor, comp_gauss, lh_ratio, loc_dx, eff_pk_step,
                has_ymin_eff, in.ymin_on_ymax, has_yref, yref, prof_loc);
        } else {
            convolve_peak_pipeline_impl(
                x_loc_shifted.data(), n_loc, nullptr, ops_r, th2_l0, eff_pk_step, in.rs_mm, in.rp_mm, pt_r,
                comp_lor, comp_gauss, lh_ratio, should_normalize_peak_output(pt_r, ops_r, comp_lor, 1.0), 1.0,
                has_ymin_eff, in.ymin_on_ymax, has_yref, yref,
                {}, in.shat_data, &in.pre_kerns, true, prof_loc, in.allow_core_tail, cb_in, cb_out);
        }

        const double scale_wt = intensity * w_k;
        if (accumulate_directly) {
            for (std::size_t q = 0; q < n_loc; ++q) {
                y_calc_direct[static_cast<std::size_t>(i_lo) + q] += scale_wt * prof_loc[q];
            }
        } else if (in.k_em == 1) {
            r_i_lo_out = i_lo;
            r_i_hi_out = i_hi;
            r_buf_out.resize(prof_loc.size());
            for (std::size_t q = 0; q < prof_loc.size(); ++q) {
                r_buf_out[q] = prof_loc[q] * scale_wt;
            }
        } else {
            r_i_lo_out = std::min(r_i_lo_out, i_lo);
            r_i_hi_out = std::max(r_i_hi_out, i_hi);
            std::vector<double> chunk_v(prof_loc.size());
            for (std::size_t q = 0; q < prof_loc.size(); ++q) chunk_v[q] = prof_loc[q] * scale_wt;
            chunks.push_back({i_lo, i_hi, std::move(chunk_v)});
        }
    }

    if (!accumulate_directly && in.k_em > 1 && !chunks.empty() && r_i_hi_out > r_i_lo_out) {
        r_buf_out.assign(static_cast<std::size_t>(r_i_hi_out - r_i_lo_out), 0.0);
        for (const auto& ch : chunks) {
            const std::size_t off = static_cast<std::size_t>(ch.i_lo - r_i_lo_out);
            for (std::size_t q = 0; q < ch.vals.size(); ++q) {
                r_buf_out[off + q] += ch.vals[q];
            }
        }
    }
}

void synthesize_phase_unbuffered(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<double>& th2_0_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& intensities_arr,
    const NbArray1DConst<double>& pk_steps_arr,
    const NbArray1DConst<double>& loc_dxs_arr,
    const NbArray1DConst<std::int8_t>& unbounded_x_arr,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    const NbArray2DConst<double>& em_th2_0_arr,
    const NbArray1DConst<double>& em_w_arr,
    const NbArray2DConst<double>& em_lor_arr,
    const NbArray2DConst<double>& em_gauss_arr,
    const NbArray1DConst<double>& lh_ratios_arr,
    const NbArray1DConst<double>& em_lo_arr,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray2DConst<double>& pt_params_arr,
    const NbArray1DConst<double>& pt_lor_arr,
    const NbArray1DConst<double>& pt_gauss_arr,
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
    NbArray1DMut<double>& y_calc_arr,
    std::optional<NbArray1DConst<std::int64_t>> pre_kern_offs_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> pre_kern_weights_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> pre_kern_meta_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_r = th2_0_arr.shape(0);
    const std::size_t k_em = em_w_arr.shape(0);
    if (y_calc_arr.shape(0) != n_x) throw std::invalid_argument("y_calc length mismatch");
    if (n_r == 0 || n_x == 0 || k_em == 0) return;

    UnbufferedInputs in{};
    in.x_eval = x_eval_arr.data();
    in.n_x = n_x;
    in.th2_0 = th2_0_arr.data();
    in.th2_off = th2_off_arr.data();
    in.intensities = intensities_arr.data();
    in.pk_steps = pk_steps_arr.data();
    in.loc_dxs = loc_dxs_arr.data();
    in.unbounded_x = unbounded_x_arr.data();
    in.n_r = n_r;
    in.rs_mm = rs_mm;
    in.rp_mm = rp_mm;
    in.lam_ref = lam_ref;
    in.ymin_on_ymax = ymin_on_ymax;
    in.em_th2_0 = em_th2_0_arr.data();
    in.em_w = em_w_arr.data();
    in.em_lor = em_lor_arr.data();
    in.em_gauss = em_gauss_arr.data();
    in.lh_ratios = lh_ratios_arr.data();
    in.em_lo = em_lo_arr.data();
    in.k_em = k_em;
    in.peak_kind = static_cast<PeakKind>(peak_kind_i);
    in.force_positive_fwhm = force_positive_fwhm;
    in.more_accurate_voigt = more_accurate_voigt;
    in.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
    in.numerical_area = numerical_area;
    in.pt_params = pt_params_arr.data();
    in.pt_lor = pt_lor_arr.data();
    in.pt_gauss = pt_gauss_arr.data();
    in.op_offs = op_offs_arr.data();
    in.op_kinds = op_kinds_arr.data();
    in.op_f64 = op_f64_arr.data();
    in.op_i32 = op_i32_arr.data();
    in.shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;
    if (pre_kern_offs_opt && pre_kern_weights_opt && pre_kern_meta_opt && pre_kern_meta_opt->shape(0) > 0) {
        in.pre_kerns.offsets = pre_kern_offs_opt->data();
        in.pre_kerns.weights = pre_kern_weights_opt->data();
        in.pre_kerns.meta = pre_kern_meta_opt->data();
        in.pre_kerns.n_pre = pre_kern_meta_opt->shape(0);
        in.pre_kerns.uid = next_prekern_uid();
    }
    in.has_abs_edge = has_abs_edge;
    in.abs_edge_params = has_abs_edge ? abs_edge_params_arr.data() : nullptr;
    in.has_wppm = (wppm_offs_arr.shape(0) == n_r + 1 && wppm_kinds_arr.shape(0) > 0);
    in.wppm_offs = in.has_wppm ? wppm_offs_arr.data() : nullptr;
    in.wppm_kinds = in.has_wppm ? wppm_kinds_arr.data() : nullptr;
    in.wppm_params = in.has_wppm ? wppm_params_arr.data() : nullptr;
    in.wppm_correct_is = in.has_wppm ? wppm_correct_is_arr.data() : nullptr;
    double* y_calc = y_calc_arr.data();

    nb::gil_scoped_release release;
    synthesize_phase_unbuffered_impl(in, y_calc, true);
}

nb::tuple evaluate_reflection_basis_native(
    const NbArray1DConst<double>& x_eval_arr,
    const NbArray1DConst<std::int64_t>& refl_indices_in_arr,
    const NbArray1DConst<double>& th2_0_arr,
    const NbArray1DConst<double>& th2_off_arr,
    const NbArray1DConst<double>& spks_arr,
    const NbArray1DConst<double>& pk_steps_arr,
    const NbArray1DConst<double>& loc_dxs_arr,
    const NbArray1DConst<std::int8_t>& unbounded_x_arr,
    double rs_mm,
    double rp_mm,
    double lam_ref,
    double ymin_on_ymax,
    const NbArray2DConst<double>& em_th2_0_arr,
    const NbArray1DConst<double>& em_w_arr,
    const NbArray2DConst<double>& em_lor_arr,
    const NbArray2DConst<double>& em_gauss_arr,
    const NbArray1DConst<double>& lh_ratios_arr,
    const NbArray1DConst<double>& em_lo_arr,
    std::int32_t peak_kind_i,
    bool force_positive_fwhm,
    bool more_accurate_voigt,
    bool numerical_lor_gauss_conv,
    bool numerical_area,
    const NbArray2DConst<double>& pt_params_arr,
    const NbArray1DConst<double>& pt_lor_arr,
    const NbArray1DConst<double>& pt_gauss_arr,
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
    std::optional<NbArray1DConst<std::int64_t>> pre_kern_offs_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> pre_kern_weights_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> pre_kern_meta_opt = std::nullopt
) {
    const std::size_t n_x = x_eval_arr.shape(0);
    const std::size_t n_r = th2_0_arr.shape(0);
    const std::size_t k_em = em_w_arr.shape(0);
    if (refl_indices_in_arr.shape(0) != n_r) throw std::invalid_argument("refl_indices_in length mismatch");
    if (n_r == 0 || n_x == 0 || k_em == 0) {
        auto s0 = make_numpy_1d<std::int64_t>(0);
        auto s1 = make_numpy_1d<std::int64_t>(0);
        auto s2 = make_numpy_1d<std::int64_t>(0);
        auto s3 = make_numpy_1d<double>(0);
        auto s4 = make_numpy_1d<std::int64_t>(1);
        s4.data()[0] = 0;
        return nb::make_tuple(s0, s1, s2, s3, s4);
    }

    UnbufferedInputs in{};
    in.x_eval = x_eval_arr.data();
    in.n_x = n_x;
    in.th2_0 = th2_0_arr.data();
    in.th2_off = th2_off_arr.data();
    in.intensities = spks_arr.data();
    in.pk_steps = pk_steps_arr.data();
    in.loc_dxs = loc_dxs_arr.data();
    in.unbounded_x = unbounded_x_arr.data();
    in.n_r = n_r;
    in.rs_mm = rs_mm;
    in.rp_mm = rp_mm;
    in.lam_ref = lam_ref;
    in.ymin_on_ymax = ymin_on_ymax;
    in.em_th2_0 = em_th2_0_arr.data();
    in.em_w = em_w_arr.data();
    in.em_lor = em_lor_arr.data();
    in.em_gauss = em_gauss_arr.data();
    in.lh_ratios = lh_ratios_arr.data();
    in.em_lo = em_lo_arr.data();
    in.k_em = k_em;
    in.peak_kind = static_cast<PeakKind>(peak_kind_i);
    in.force_positive_fwhm = force_positive_fwhm;
    in.more_accurate_voigt = more_accurate_voigt;
    in.numerical_lor_gauss_conv = numerical_lor_gauss_conv;
    in.numerical_area = numerical_area;
    in.pt_params = pt_params_arr.data();
    in.pt_lor = pt_lor_arr.data();
    in.pt_gauss = pt_gauss_arr.data();
    in.op_offs = op_offs_arr.data();
    in.op_kinds = op_kinds_arr.data();
    in.op_f64 = op_f64_arr.data();
    in.op_i32 = op_i32_arr.data();
    in.shat_data = shat_intervals_arr.shape(0) > 0 ? shat_intervals_arr.data() : nullptr;
    if (pre_kern_offs_opt && pre_kern_weights_opt && pre_kern_meta_opt && pre_kern_meta_opt->shape(0) > 0) {
        in.pre_kerns.offsets = pre_kern_offs_opt->data();
        in.pre_kerns.weights = pre_kern_weights_opt->data();
        in.pre_kerns.meta = pre_kern_meta_opt->data();
        in.pre_kerns.n_pre = pre_kern_meta_opt->shape(0);
        in.pre_kerns.uid = next_prekern_uid();
    }
    in.has_abs_edge = has_abs_edge;
    in.abs_edge_params = has_abs_edge ? abs_edge_params_arr.data() : nullptr;
    in.has_wppm = (wppm_offs_arr.shape(0) == n_r + 1 && wppm_kinds_arr.shape(0) > 0);
    in.wppm_offs = in.has_wppm ? wppm_offs_arr.data() : nullptr;
    in.wppm_kinds = in.has_wppm ? wppm_kinds_arr.data() : nullptr;
    in.wppm_params = in.has_wppm ? wppm_params_arr.data() : nullptr;
    in.wppm_correct_is = in.has_wppm ? wppm_correct_is_arr.data() : nullptr;
    if (n_x >= 900 && (n_r >= 100 || (n_x >= 2000 && n_r >= 8)) && (in.peak_kind == PeakKind::FP || in.peak_kind == PeakKind::PV)) {
        const std::size_t n_ops_tot = static_cast<std::size_t>(op_offs_arr.data()[n_r]);
        bool has_stack_op = false, has_exp_op = false, has_other_instr = false;
        for (std::size_t oi = 0; oi < n_ops_tot; ++oi) {
            const auto k = static_cast<ConvOpKind>(in.op_kinds[oi]);
            if (k == ConvOpKind::EXP_CONV_CONST) has_exp_op = true;
            else if (k == ConvOpKind::STACK_PUSH || k == ConvOpKind::STACK_BRING_2ND
                     || k == ConvOpKind::STACK_ADD_POP || k == ConvOpKind::STACK_SCALE_TOP
                     || k == ConvOpKind::STACK_SET_AREA) has_stack_op = true;
            else if (k != ConvOpKind::GAUSS && k != ConvOpKind::LOR && k != ConvOpKind::HAT) has_other_instr = true;
        }
        in.allow_core_tail = (has_stack_op && has_exp_op && !has_other_instr);
    }
    const std::int64_t* refl_idx_in = refl_indices_in_arr.data();

    std::vector<std::int64_t> out_refl_idx;
    std::vector<std::int64_t> out_ilo;
    std::vector<std::int64_t> out_ihi;
    std::vector<double> out_flat;
    std::vector<std::int64_t> out_offs;

    {
        nb::gil_scoped_release release;
        bool is_unif = false;
        double x0_g = 0.0, inv_dx = 0.0;
        grid_uniform_params(in.x_eval, in.n_x, is_unif, x0_g, inv_dx);

        struct BasisChunkOut {
            std::vector<std::int64_t> refl_idx;
            std::vector<std::int64_t> ilo;
            std::vector<std::int64_t> ihi;
            std::vector<double> flat;
        };
#ifdef _OPENMP
        const int nthreads = clamp_threads();
#else
        const int nthreads = 1;
#endif
        const std::size_t target_chunks = static_cast<std::size_t>(std::max(1, nthreads)) * 8;
        const std::size_t basis_chunk = std::max<std::size_t>(
            1, std::min<std::size_t>(32, n_r / target_chunks)
        );
        const std::size_t n_chunks = (n_r + basis_chunk - 1) / basis_chunk;
        std::vector<BasisChunkOut> chunks(n_chunks);

        auto run_basis_chunk = [&](std::size_t ci) {
            const std::size_t b0 = ci * basis_chunk;
            const std::size_t b1 = std::min(n_r, b0 + basis_chunk);
            auto& ch = chunks[ci];
            thread_local std::vector<double> tls_rbuf;
            for (std::size_t b = b0; b < b1; ++b) {
                std::int64_t ilo_b = 0, ihi_b = 0;
                tls_rbuf.clear();
                synthesize_single_reflection_lines(
                    b, in, is_unif, x0_g, inv_dx,
                    ilo_b, ihi_b, tls_rbuf, false, nullptr);
                if (!tls_rbuf.empty() && ihi_b > ilo_b) {
                    std::size_t nz_lo = 0;
                    const std::size_t len_b = tls_rbuf.size();
                    std::size_t nz_hi = len_b;
                    while (nz_lo < len_b && tls_rbuf[nz_lo] == 0.0) ++nz_lo;
                    if (nz_lo >= len_b) continue;
                    while (nz_hi > nz_lo && tls_rbuf[nz_hi - 1] == 0.0) --nz_hi;
                    ch.refl_idx.push_back(refl_idx_in[b]);
                    ch.ilo.push_back(ilo_b + static_cast<std::int64_t>(nz_lo));
                    ch.ihi.push_back(ilo_b + static_cast<std::int64_t>(nz_hi));
                    ch.flat.insert(ch.flat.end(), tls_rbuf.begin() + nz_lo, tls_rbuf.begin() + nz_hi);
                }
            }
        };

#ifdef _OPENMP
        if (n_chunks >= 2 && nthreads > 1) {
            std::exception_ptr omp_exc;
            std::mutex omp_exc_mtx;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
            for (std::ptrdiff_t ci = 0; ci < static_cast<std::ptrdiff_t>(n_chunks); ++ci) {
                try {
                    run_basis_chunk(static_cast<std::size_t>(ci));
                } catch (...) {
                    std::lock_guard<std::mutex> lk(omp_exc_mtx);
                    if (!omp_exc) omp_exc = std::current_exception();
                }
            }
            if (omp_exc) std::rethrow_exception(omp_exc);
        } else
#endif
        {
            for (std::size_t ci = 0; ci < n_chunks; ++ci) {
                run_basis_chunk(ci);
            }
        }

        std::size_t n_valid = 0;
        std::size_t total_len = 0;
        for (const auto& ch : chunks) {
            n_valid += ch.refl_idx.size();
            total_len += ch.flat.size();
        }
        out_refl_idx.reserve(n_valid);
        out_ilo.reserve(n_valid);
        out_ihi.reserve(n_valid);
        out_flat.reserve(total_len);
        out_offs.reserve(n_valid + 1);
        out_offs.push_back(0);
        std::size_t cur_off = 0;
        for (const auto& ch : chunks) {
            const std::size_t m = ch.refl_idx.size();
            out_refl_idx.insert(out_refl_idx.end(), ch.refl_idx.begin(), ch.refl_idx.end());
            out_ilo.insert(out_ilo.end(), ch.ilo.begin(), ch.ilo.end());
            out_ihi.insert(out_ihi.end(), ch.ihi.begin(), ch.ihi.end());
            out_flat.insert(out_flat.end(), ch.flat.begin(), ch.flat.end());
            for (std::size_t k = 0; k < m; ++k) {
                cur_off += static_cast<std::size_t>(ch.ihi[k] - ch.ilo[k]);
                out_offs.push_back(static_cast<std::int64_t>(cur_off));
            }
        }
    }

    return nb::make_tuple(
        vec_to_numpy_1d(std::move(out_refl_idx)),
        vec_to_numpy_1d(std::move(out_ilo)),
        vec_to_numpy_1d(std::move(out_ihi)),
        vec_to_numpy_1d(std::move(out_flat)),
        vec_to_numpy_1d(std::move(out_offs)));
}

// ---------------------------------------------------------------------------
// Kernel 5: Supporting Modular Physics Entry Points
// ---------------------------------------------------------------------------

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> faddeeva_re_batch(
    const NbArray1DConst<double>& z_re_arr,
    const NbArray1DConst<double>& z_im_arr
) {
    const std::size_t n = z_re_arr.shape(0);
    if (z_im_arr.shape(0) != n) throw std::invalid_argument("z_re and z_im length mismatch");
    auto out = make_numpy_1d<double>(n);
    if (n == 0) return out;
    const double* zr = z_re_arr.data();
    const double* zi = z_im_arr.data();
    double* dst = out.data();
    nb::gil_scoped_release release;
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = faddeeva_w_re_scalar(zr[i], zi[i]);
    }
    return out;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> voigt_profile_batch(
    const NbArray1DConst<double>& x_arr,
    double x0,
    double g_fwhm,
    double l_fwhm,
    bool more_accurate_voigt,
    bool force_positive_fwhm,
    bool numerical_area
) {
    const std::size_t n = x_arr.shape(0);
    auto out = make_numpy_1d<double>(n);
    if (n == 0) return out;
    const double* x = x_arr.data();
    double* dst = out.data();
    nb::gil_scoped_release release;
#ifdef _OPENMP
    const int nthreads_v = clamp_threads();
    if (more_accurate_voigt && !numerical_area && n >= 2048 && nthreads_v > 1 && g_fwhm != 0.0 && l_fwhm != 0.0) {
        const std::size_t nt = static_cast<std::size_t>(nthreads_v);
#pragma omp parallel for num_threads(nthreads_v) schedule(static)
        for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nt); ++t) {
            const std::size_t tu = static_cast<std::size_t>(t);
            const std::size_t i0 = (tu * n) / nt;
            const std::size_t i1 = ((tu + 1) * n) / nt;
            if (i1 > i0) {
                eval_voigt(x + i0, i1 - i0, x0, g_fwhm, l_fwhm, true, false, force_positive_fwhm, false, dst + i0);
            }
        }
        return out;
    }
#endif
    eval_voigt(x, n, x0, g_fwhm, l_fwhm, more_accurate_voigt, false, force_positive_fwhm, numerical_area, dst);
    return out;
}

nb::tuple axial_conv_kernel_native(
    double two_theta_deg, double lf, double ls, double lr, double dx,
    double psol, bool has_psol, double ssol, bool has_ssol,
    double rs, double rp, std::int32_t axial_n_beta, bool need_raw_weight_sum
) {
    ConvKernel k;
    {
        nb::gil_scoped_release release;
        k = axial_conv_kernel_impl(
            two_theta_deg, lf, ls, lr, dx, has_psol, psol, has_ssol, ssol,
            rs, rp > 0.0 ? rp : rs, axial_n_beta, need_raw_weight_sum);
    }
    return nb::make_tuple(vec_to_numpy_1d(std::move(k.weights)), k.origin_idx, k.area, k.raw_weight_sum);
}

nb::tuple capillary_kernel_native(
    double two_theta_deg, double diameter_mm, double u_cm_inv, double dx,
    double rs, std::int32_t beam_mode_i, bool normalize, bool apply_attenuation, bool discrete_step_scaling
) {
    ConvKernel k;
    {
        nb::gil_scoped_release release;
        k = capillary_kernel_impl(
            two_theta_deg, diameter_mm, u_cm_inv, dx, rs,
            static_cast<BeamMode>(beam_mode_i), normalize, apply_attenuation, discrete_step_scaling);
    }
    return nb::make_tuple(vec_to_numpy_1d(std::move(k.weights)), k.origin_idx, k.area, k.attenuation, k.raw_weight_sum);
}

nb::tuple lpsd_kernel_native(
    double two_theta_deg, double th2_range_deg, double eq_div_deg, double eq_sample_len_mm,
    double dx, double rs, bool beam_spill_correct_intensity
) {
    ConvKernel k;
    {
        nb::gil_scoped_release release;
        k = lpsd_kernel_impl(
            two_theta_deg, th2_range_deg, eq_div_deg, eq_sample_len_mm, dx, rs, beam_spill_correct_intensity);
    }
    return nb::make_tuple(vec_to_numpy_1d(std::move(k.weights)), k.origin_idx, k.area, k.attenuation, k.raw_weight_sum);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> bin_ud_kernel_trapezoids_native(
    const NbArray1DConst<double>& x0_arr,
    const NbArray1DConst<double>& x1_arr,
    const NbArray1DConst<double>& sl_arr,
    const NbArray1DConst<double>& f0_arr,
    const NbArray1DConst<double>& f1_arr,
    double dx_f,
    std::int64_t j_min,
    std::int64_t n_vals
) {
    const std::size_t n_seg = x0_arr.shape(0);
    if (x1_arr.shape(0) != n_seg || sl_arr.shape(0) != n_seg ||
        f0_arr.shape(0) != n_seg || f1_arr.shape(0) != n_seg) {
        throw std::invalid_argument("bin_ud_kernel_trapezoids_native length mismatch");
    }
    if (n_vals < 0) throw std::invalid_argument("n_vals must be >= 0");
    auto vals_arr = make_numpy_1d<double>(static_cast<std::size_t>(n_vals));
    if (n_seg == 0 || n_vals == 0) return vals_arr;

    const double* x0_v = x0_arr.data();
    const double* x1_v = x1_arr.data();
    const double* sl_v = sl_arr.data();
    const double* f0_v = f0_arr.data();
    const double* f1_v = f1_arr.data();
    double* vals = vals_arr.data();

    nb::gil_scoped_release release;
    const double inv_dx = 1.0 / dx_f;
    for (std::size_t i = 0; i < n_seg; ++i) {
        const double x0_i = x0_v[i];
        const double x1_i = x1_v[i];
        const double sl_i = sl_v[i];
        const double f0_i = f0_v[i];
        const double f1_i = f1_v[i];
        const std::int64_t m = static_cast<std::int64_t>(std::floor(0.5 * (x0_i + x1_i) * inv_dx));
        const double s0 = (x0_i - static_cast<double>(m) * dx_f) * inv_dx;
        const double s1 = (x1_i - static_cast<double>(m) * dx_f) * inv_dx;
        const double ir = (sl_i * inv_dx) * ((f0_i * (2.0 * s0 + s1) + f1_i * (s0 + 2.0 * s1)) / 6.0);
        const double il = (sl_i * inv_dx) * (0.5 * (f0_i + f1_i)) - ir;
        const std::int64_t idx_l = m - j_min;
        if (idx_l >= 0 && idx_l < n_vals) vals[idx_l] += il;
        const std::int64_t idx_r = idx_l + 1;
        if (idx_r >= 0 && idx_r < n_vals) vals[idx_r] += ir;
    }
    return vals_arr;
}

inline constexpr std::array<double, 16> kGl16Nodes = {
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
    0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
    0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
};
inline constexpr std::array<double, 16> kGl16Weights = {
    0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
    0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
    0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
};

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> ab_cyl_corr_batch(
    const NbArray1DConst<double>& mu_r_arr
) {
    const std::size_t n = mu_r_arr.shape(0);
    auto out = make_numpy_1d<double>(n);
    if (n == 0) return out;
    const double* ur = mu_r_arr.data();
    double* dst = out.data();
    nb::gil_scoped_release release;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = ur[i];
        if (v <= 1e-12) {
            dst[i] = 1.0;
            continue;
        }
        double total = 0.0;
        for (std::size_t k = 0; k < 16; ++k) {
            const double y = kGl16Nodes[k];
            const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
            total += kGl16Weights[k] * (-std::expm1(-4.0 * v * chord)) / (2.0 * v);
        }
        dst[i] = total / kPi;
    }
    return out;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> al_cyl_corr_batch(
    const NbArray1DConst<double>& mu_r_arr
) {
    const std::size_t n = mu_r_arr.shape(0);
    auto out = make_numpy_1d<double>(n);
    if (n == 0) return out;
    const double* ur = mu_r_arr.data();
    double* dst = out.data();
    nb::gil_scoped_release release;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = ur[i];
        if (v <= 0.0) {
            dst[i] = 1.0;
            continue;
        }
        double total = 0.0;
        for (std::size_t k = 0; k < 16; ++k) {
            const double y = kGl16Nodes[k];
            const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
            total += kGl16Weights[k] * (2.0 * chord) * std::exp(-2.0 * v * chord);
        }
        dst[i] = total / kPi;
    }
    return out;
}

nb::tuple project_emission_d_spacings(
    const NbArray1DConst<double>& d_arr,
    const NbArray1DConst<double>& lo_arr,
    const NbArray1DConst<double>& lh_arr,
    const NbArray1DConst<double>& lg_arr,
    double lam_ref,
    bool no_th_dependence
) {
    const std::size_t n = d_arr.shape(0);
    const std::size_t k = lo_arr.shape(0);
    auto two_th = make_numpy_2d<double>(n, k);
    auto fw_l = make_numpy_2d<double>(n, k);
    auto fw_g = make_numpy_2d<double>(n, k);
    if (n == 0 || k == 0) return nb::make_tuple(two_th, fw_l, fw_g);

    const double* d_p = d_arr.data();
    const double* lo_p = lo_arr.data();
    const double* lh_p = lh_arr.data();
    const double* lg_p = lg_arr.data();
    double* tt_p = two_th.data();
    double* fl_p = fw_l.data();
    double* fg_p = fw_g.data();

    {
        nb::gil_scoped_release release;
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const double denom = (lam_ref != 0.0) ? lam_ref : 1.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double dv = d_p[i];
            if (no_th_dependence) {
                double two_th_ref = 0.0;
                double sc = 0.0;
                if (lam_ref != 0.0) {
                    const double r_ref = lam_ref / (2.0 * dv);
                    if (std::abs(r_ref) <= 1.0) {
                        const double th_ref = std::asin(r_ref);
                        two_th_ref = 2.0 * th_ref * kRadToDeg;
                        sc = (kMaToA / lam_ref) * std::tan(th_ref) * kTwoRadToDeg;
                    } else {
                        two_th_ref = nan_v;
                        sc = 0.0;
                    }
                }
                for (std::size_t j = 0; j < k; ++j) {
                    tt_p[i * k + j] = two_th_ref + lo_p[j];
                    fl_p[i * k + j] = sc * lh_p[j];
                    fg_p[i * k + j] = sc * lg_p[j];
                }
                continue;
            }
            const double r_ref = (lam_ref != 0.0) ? (lam_ref / (2.0 * dv)) : 0.0;
            const bool ref_ok = (lam_ref != 0.0) && (std::abs(r_ref) <= 1.0);
            const double sc_ref = ref_ok ? ((kMaToA / lam_ref) * std::tan(std::asin(r_ref)) * kTwoRadToDeg) : nan_v;
            for (std::size_t j = 0; j < k; ++j) {
                const double rat = lo_p[j] / (2.0 * dv);
                if (std::abs(rat) <= 1.0) {
                    const double th2_j = 2.0 * std::asin(rat) * kRadToDeg;
                    tt_p[i * k + j] = th2_j;
                    const double eff_sc = ref_ok ? sc_ref : ((kMaToA / denom) * std::tan(0.5 * th2_j * kDegToRad) * kTwoRadToDeg);
                    fl_p[i * k + j] = eff_sc * lh_p[j];
                    fg_p[i * k + j] = eff_sc * lg_p[j];
                } else {
                    tt_p[i * k + j] = nan_v;
                    fl_p[i * k + j] = ref_ok ? (sc_ref * lh_p[j]) : nan_v;
                    fg_p[i * k + j] = ref_ok ? (sc_ref * lg_p[j]) : nan_v;
                }
            }
        }
    }
    return nb::make_tuple(two_th, fw_l, fw_g);
}

nb::tuple project_emission_two_thetas(
    const NbArray1DConst<double>& th2_arr,
    const NbArray1DConst<double>& lo_arr,
    const NbArray1DConst<double>& lh_arr,
    const NbArray1DConst<double>& lg_arr,
    double lam_ref,
    bool no_th_dependence
) {
    const std::size_t n = th2_arr.shape(0);
    const std::size_t k = lo_arr.shape(0);
    auto two_th = make_numpy_2d<double>(n, k);
    auto fw_l = make_numpy_2d<double>(n, k);
    auto fw_g = make_numpy_2d<double>(n, k);
    if (n == 0 || k == 0) return nb::make_tuple(two_th, fw_l, fw_g);

    if (!no_th_dependence && lam_ref == 0.0) {
        throw std::invalid_argument("Reference wavelength Lam cannot be zero in Bragg dispersion mode");
    }

    const double* th2_p = th2_arr.data();
    const double* lo_p = lo_arr.data();
    const double* lh_p = lh_arr.data();
    const double* lg_p = lg_arr.data();
    double* tt_p = two_th.data();
    double* fl_p = fw_l.data();
    double* fg_p = fw_g.data();

    {
        nb::gil_scoped_release release;
        const double nan_v = std::numeric_limits<double>::quiet_NaN();

        for (std::size_t i = 0; i < n; ++i) {
            const double th2_v = th2_p[i];
            const double th_rad = 0.5 * th2_v * kDegToRad;
            const double sc = (lam_ref != 0.0) ? ((kMaToA / lam_ref) * std::tan(th_rad) * kTwoRadToDeg) : 0.0;
            if (no_th_dependence) {
                for (std::size_t j = 0; j < k; ++j) {
                    tt_p[i * k + j] = th2_v + lo_p[j];
                    fl_p[i * k + j] = sc * lh_p[j];
                    fg_p[i * k + j] = sc * lg_p[j];
                }
                continue;
            }
            const double sin_th = std::sin(th_rad);
            for (std::size_t j = 0; j < k; ++j) {
                const double rat = (lo_p[j] / lam_ref) * sin_th;
                tt_p[i * k + j] = (std::abs(rat) <= 1.0) ? (2.0 * std::asin(rat) * kRadToDeg) : nan_v;
                fl_p[i * k + j] = sc * lh_p[j];
                fg_p[i * k + j] = sc * lg_p[j];
            }
        }
    }
    return nb::make_tuple(two_th, fw_l, fw_g);
}

nb::tuple ft_conv_kernel_from_spec(
    const NbArray1DConst<double>& h_spec_re_arr,
    std::optional<NbArray1DConst<double>> h_spec_im_opt,
    std::int64_t n_fft_i,
    std::int64_t crop_half_i,
    double dx_f
) {
    (void)dx_f;
    if (n_fft_i <= 0 || (n_fft_i & (n_fft_i - 1)) != 0) {
        throw std::invalid_argument("ft_conv_kernel_from_spec requires power-of-2 n_fft > 0");
    }
    const std::size_t n_fft = static_cast<std::size_t>(n_fft_i);
    const std::size_t n_half = n_fft / 2 + 1;
    if (h_spec_re_arr.shape(0) != n_half) {
        throw std::invalid_argument("h_spec_re length != n_fft/2 + 1");
    }
    if (h_spec_im_opt && h_spec_im_opt->shape(0) != n_half) {
        throw std::invalid_argument("h_spec_im length != n_fft/2 + 1");
    }
    const double* re_p = h_spec_re_arr.data();
    const double* im_p = h_spec_im_opt ? h_spec_im_opt->data() : nullptr;

    std::vector<double> crop;
    std::int64_t origin_idx = 0;
    {
        nb::gil_scoped_release release;
        std::vector<std::complex<double>> spec(n_half);
        for (std::size_t k = 0; k + 1 < n_half; ++k) {
            spec[k] = std::complex<double>(re_p[k], im_p ? im_p[k] : 0.0);
        }
        spec[n_half - 1] = std::complex<double>(0.0, 0.0);  // Nyquist zeroed

        std::vector<double> k_raw(n_fft);
        pocketfft::irfft_1d(spec.data(), n_fft, k_raw.data());

        const std::size_t out_n = static_cast<std::size_t>(2 * crop_half_i + 1);
        crop.resize(out_n);
        const std::size_t mask = n_fft - 1;
        double c_sum = 0.0;
        for (std::int64_t j = -crop_half_i; j <= crop_half_i; ++j) {
            const std::size_t idx = static_cast<std::size_t>(2 * j) & mask;
            const double val = k_raw[idx];
            crop[static_cast<std::size_t>(j + crop_half_i)] = val;
            c_sum += val;
        }
        if (std::abs(c_sum) > 1e-30) {
            const double inv = 1.0 / c_sum;
            for (double& v : crop) v *= inv;
            origin_idx = crop_half_i;
        } else {
            crop = {1.0};
            origin_idx = 0;
        }
    }
    return nb::make_tuple(vec_to_numpy_1d(std::move(crop)), origin_idx);
}

nb::tuple ft_conv_kernels_batch_from_spec(
    const NbArray2DConst<double>& h_spec_re_mat,
    std::int64_t n_fft_i,
    std::int64_t crop_half_i,
    double dx_f,
    double ft_min,
    bool normalize_dc,
    std::optional<NbArray1DConst<std::int64_t>> crop_half_arr_opt = std::nullopt
) {
    (void)dx_f;
    if (n_fft_i <= 0 || (n_fft_i & (n_fft_i - 1)) != 0 || crop_half_i < 0) {
        throw std::invalid_argument("ft_conv_kernels_batch_from_spec invalid arguments");
    }
    const std::size_t n_rows = h_spec_re_mat.shape(0);
    const std::size_t n_fft = static_cast<std::size_t>(n_fft_i);
    const std::size_t n_half = n_fft / 2 + 1;
    if (h_spec_re_mat.shape(1) != n_half) {
        throw std::invalid_argument("h_spec_re_mat cols != n_fft/2 + 1");
    }
    if (crop_half_arr_opt && crop_half_arr_opt->shape(0) != n_rows) {
        throw std::invalid_argument("crop_half_arr length mismatch");
    }
    const std::int64_t* crop_p = crop_half_arr_opt ? crop_half_arr_opt->data() : nullptr;
    const std::size_t out_n = static_cast<std::size_t>(2 * crop_half_i + 1);
    auto weights_out = make_numpy_2d<double>(n_rows, out_n);
    auto origins_out = make_numpy_1d<std::int64_t>(n_rows);
    auto w_lens_out = make_numpy_1d<std::int64_t>(n_rows);
    if (n_rows == 0) {
        return nb::make_tuple(weights_out, origins_out, w_lens_out);
    }

    const double* re_mat_p = h_spec_re_mat.data();
    double* w_dst_base = weights_out.data();
    std::int64_t* orig_dst = origins_out.data();
    std::int64_t* len_dst = w_lens_out.data();

    {
        nb::gil_scoped_release release;
        const std::size_t mask = n_fft - 1;
#ifdef _OPENMP
        const int nthreads = (n_rows >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
        {
            std::vector<std::complex<double>> spec(n_half);
            std::vector<double> k_raw(n_fft);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
                const std::size_t ru = static_cast<std::size_t>(r);
                const std::int64_t ch_r = crop_p ? std::max<std::int64_t>(0, std::min(crop_p[ru], crop_half_i)) : crop_half_i;
                const std::size_t out_n_r = static_cast<std::size_t>(2 * ch_r + 1);
                const double* re_p = re_mat_p + ru * n_half;
                const double dc_r = re_p[0];
                const double inv_dc = (normalize_dc && std::abs(dc_r) > 1e-30) ? (1.0 / dc_r) : 1.0;
                for (std::size_t k = 0; k + 1 < n_half; ++k) {
                    double v = re_p[k] * inv_dc;
                    if (ft_min > 0.0 && v < ft_min) v = 0.0;
                    spec[k] = std::complex<double>(v, 0.0);
                }
                spec[n_half - 1] = std::complex<double>(0.0, 0.0);

                pocketfft::irfft_1d(spec.data(), n_fft, k_raw.data());

                double* w_dst = w_dst_base + ru * out_n;
                double c_sum = 0.0;
                for (std::int64_t j = -ch_r; j <= ch_r; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(2 * j) & mask;
                    const double val = k_raw[idx];
                    w_dst[static_cast<std::size_t>(j + ch_r)] = val;
                    c_sum += val;
                }
                if (std::abs(c_sum) > 1e-30) {
                    const double inv = 1.0 / c_sum;
                    for (std::size_t q = 0; q < out_n_r; ++q) w_dst[q] *= inv;
                    orig_dst[ru] = ch_r;
                    len_dst[ru] = static_cast<std::int64_t>(out_n_r);
                } else {
                    w_dst[0] = 1.0;
                    for (std::size_t q = 1; q < out_n_r; ++q) w_dst[q] = 0.0;
                    orig_dst[ru] = 0;
                    len_dst[ru] = 1;
                }
            }
        }
    }
    return nb::make_tuple(weights_out, origins_out, w_lens_out);
}

nb::tuple ft_conv_kernels_packed_from_spec(
    const NbArray2DConst<double>& h_spec_re_mat,
    std::int64_t n_fft_i,
    const NbArray1DConst<std::int64_t>& crop_half_arr,
    double dx_f,
    double ft_min,
    bool normalize_dc
) {
    (void)dx_f;
    if (n_fft_i <= 0 || (n_fft_i & (n_fft_i - 1)) != 0) {
        throw std::invalid_argument("ft_conv_kernels_packed_from_spec invalid n_fft");
    }
    const std::size_t n_rows = h_spec_re_mat.shape(0);
    const std::size_t n_fft = static_cast<std::size_t>(n_fft_i);
    const std::size_t n_half = n_fft / 2 + 1;
    if (h_spec_re_mat.shape(1) != n_half || crop_half_arr.shape(0) != n_rows) {
        throw std::invalid_argument("ft_conv_kernels_packed_from_spec shape mismatch");
    }
    const std::int64_t* crop_p = crop_half_arr.data();
    auto offs_out = make_numpy_1d<std::int64_t>(n_rows + 1);
    auto meta_out = make_numpy_2d<double>(n_rows, 3);
    std::int64_t* offs_p = offs_out.data();
    offs_p[0] = 0;
    std::vector<std::int64_t> row_ch(n_rows, 0);
    for (std::size_t r = 0; r < n_rows; ++r) {
        const std::int64_t ch = std::max<std::int64_t>(0, crop_p[r]);
        row_ch[r] = ch;
        offs_p[r + 1] = offs_p[r] + (2 * ch + 1);
    }
    const std::size_t total_w = static_cast<std::size_t>(offs_p[n_rows]);
    auto weights_out = make_numpy_1d<double>(total_w);
    if (n_rows == 0) {
        return nb::make_tuple(offs_out, weights_out, meta_out);
    }
    const double* re_mat_p = h_spec_re_mat.data();
    double* w_dst_base = weights_out.data();
    double* meta_p = meta_out.data();
    {
        nb::gil_scoped_release release;
        const std::size_t mask = n_fft - 1;
#ifdef _OPENMP
        const int nthreads = (n_rows >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
        {
            const std::size_t n_half_fft = n_fft / 2;
            const std::size_t n_quarter = n_fft / 4;
            const std::size_t mask_half = n_half_fft - 1;
            std::vector<std::complex<double>> spec(n_half);
            std::vector<double> k_raw(n_fft);
            std::vector<std::complex<double>> spec_half(n_quarter + 1);
            std::vector<double> k_raw_half(n_half_fft > 0 ? n_half_fft : 1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
                const std::size_t ru = static_cast<std::size_t>(r);
                const std::int64_t ch_r = row_ch[ru];
                const std::size_t out_n_r = static_cast<std::size_t>(2 * ch_r + 1);
                const double* re_p = re_mat_p + ru * n_half;
                const double dc_r = re_p[0];
                const double inv_dc = (normalize_dc && std::abs(dc_r) > 1e-30) ? (1.0 / dc_r) : 1.0;
                double* w_dst = w_dst_base + offs_p[ru];
                double c_sum = 0.0;
                if (n_fft >= 4) {
                    double v0 = re_p[0] * inv_dc;
                    if (ft_min > 0.0 && v0 < ft_min) v0 = 0.0;
                    spec_half[0] = std::complex<double>(0.5 * v0, 0.0);
                    for (std::size_t k = 1; k < n_quarter; ++k) {
                        double va = re_p[k] * inv_dc;
                        if (ft_min > 0.0 && va < ft_min) va = 0.0;
                        double vb = re_p[n_half_fft - k] * inv_dc;
                        if (ft_min > 0.0 && vb < ft_min) vb = 0.0;
                        spec_half[k] = std::complex<double>(0.5 * (va + vb), 0.0);
                    }
                    double vm = re_p[n_quarter] * inv_dc;
                    if (ft_min > 0.0 && vm < ft_min) vm = 0.0;
                    spec_half[n_quarter] = std::complex<double>(vm, 0.0);
                    pocketfft::irfft_1d(spec_half.data(), n_half_fft, k_raw_half.data());
                    for (std::int64_t j = -ch_r; j <= ch_r; ++j) {
                        const std::size_t idx = static_cast<std::size_t>(j) & mask_half;
                        const double val = k_raw_half[idx];
                        w_dst[static_cast<std::size_t>(j + ch_r)] = val;
                        c_sum += val;
                    }
                } else {
                    for (std::size_t k = 0; k + 1 < n_half; ++k) {
                        double v = re_p[k] * inv_dc;
                        if (ft_min > 0.0 && v < ft_min) v = 0.0;
                        spec[k] = std::complex<double>(v, 0.0);
                    }
                    spec[n_half - 1] = std::complex<double>(0.0, 0.0);
                    pocketfft::irfft_1d(spec.data(), n_fft, k_raw.data());
                    for (std::int64_t j = -ch_r; j <= ch_r; ++j) {
                        const std::size_t idx = static_cast<std::size_t>(2 * j) & mask;
                        const double val = k_raw[idx];
                        w_dst[static_cast<std::size_t>(j + ch_r)] = val;
                        c_sum += val;
                    }
                }
                if (std::abs(c_sum) > 1e-30) {
                    const double inv = 1.0 / c_sum;
                    for (std::size_t q = 0; q < out_n_r; ++q) w_dst[q] *= inv;
                    meta_p[ru * 3 + 0] = static_cast<double>(ch_r);
                } else {
                    w_dst[0] = 1.0;
                    for (std::size_t q = 1; q < out_n_r; ++q) w_dst[q] = 0.0;
                    meta_p[ru * 3 + 0] = 0.0;
                }
                meta_p[ru * 3 + 1] = 1.0;
                meta_p[ru * 3 + 2] = 1.0;
            }
        }
    }
    return nb::make_tuple(offs_out, weights_out, meta_out);
}

nb::tuple ft_conv_kernels_packed_from_spec_multi(
    const NbArray2DConst<double>& h_spec_re_mat,
    std::int64_t n_fft_i,
    const NbArray1DConst<std::int64_t>& crop_half_arr,
    double dx_f,
    const NbArray1DConst<double>& ft_min_arr,
    bool normalize_dc
) {
    (void)dx_f;
    if (n_fft_i <= 0 || (n_fft_i & (n_fft_i - 1)) != 0) {
        throw std::invalid_argument("ft_conv_kernels_packed_from_spec_multi invalid n_fft");
    }
    const std::size_t n_rows = h_spec_re_mat.shape(0);
    const std::size_t n_fft = static_cast<std::size_t>(n_fft_i);
    const std::size_t n_half = n_fft / 2 + 1;
    if (h_spec_re_mat.shape(1) != n_half || crop_half_arr.shape(0) != n_rows || ft_min_arr.shape(0) != n_rows) {
        throw std::invalid_argument("ft_conv_kernels_packed_from_spec_multi shape mismatch");
    }
    const std::int64_t* crop_p = crop_half_arr.data();
    const double* ft_min_p = ft_min_arr.data();
    auto offs_out = make_numpy_1d<std::int64_t>(n_rows + 1);
    auto meta_out = make_numpy_2d<double>(n_rows, 3);
    std::int64_t* offs_p = offs_out.data();
    offs_p[0] = 0;
    std::vector<std::int64_t> row_ch(n_rows, 0);
    for (std::size_t r = 0; r < n_rows; ++r) {
        const std::int64_t ch = std::max<std::int64_t>(0, crop_p[r]);
        row_ch[r] = ch;
        offs_p[r + 1] = offs_p[r] + (2 * ch + 1);
    }
    const std::size_t total_w = static_cast<std::size_t>(offs_p[n_rows]);
    auto weights_out = make_numpy_1d<double>(total_w);
    if (n_rows == 0) {
        return nb::make_tuple(offs_out, weights_out, meta_out);
    }
    const double* re_mat_p = h_spec_re_mat.data();
    double* w_dst_base = weights_out.data();
    double* meta_p = meta_out.data();
    {
        nb::gil_scoped_release release;
        const std::size_t m_fft = n_fft >> 1;
        const std::size_t m_half = (m_fft >> 1) + 1;
        const std::size_t m_mask = m_fft - 1;
#ifdef _OPENMP
        const int nthreads = (n_rows >= 4) ? clamp_threads() : 1;
#pragma omp parallel num_threads(nthreads) if(n_rows >= 4 && nthreads > 1)
#endif
        {
            std::vector<std::complex<double>> spec_half(m_half);
            std::vector<double> k_even(m_fft);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(n_rows); ++r) {
                const std::size_t ru = static_cast<std::size_t>(r);
                const std::int64_t ch_r = row_ch[ru];
                const std::size_t out_n_r = static_cast<std::size_t>(2 * ch_r + 1);
                const double* re_p = re_mat_p + ru * n_half;
                const double dc_r = re_p[0];
                const double inv_dc = (normalize_dc && std::abs(dc_r) > 1e-30) ? (1.0 / dc_r) : 1.0;
                const double ft_min_r = ft_min_p[ru];
                auto eval_s = [&](std::size_t k) -> double {
                    double v = re_p[k] * inv_dc;
                    if (ft_min_r > 0.0 && v < ft_min_r) v = 0.0;
                    return v;
                };
                spec_half[0] = std::complex<double>(0.5 * eval_s(0), 0.0);
                for (std::size_t k = 1; k + 1 < m_half; ++k) {
                    const double vk = eval_s(k);
                    const double vmk = eval_s(m_fft - k);
                    spec_half[k] = std::complex<double>(0.5 * (vk + vmk), 0.0);
                }
                if (m_half > 1) {
                    const std::size_t k_mid = m_half - 1;
                    spec_half[k_mid] = std::complex<double>(eval_s(k_mid), 0.0);
                }
                pocketfft::irfft_1d(spec_half.data(), m_fft, k_even.data());
                double* w_dst = w_dst_base + offs_p[ru];
                double c_sum = 0.0;
                for (std::int64_t j = -ch_r; j <= ch_r; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(j) & m_mask;
                    const double val = k_even[idx];
                    w_dst[static_cast<std::size_t>(j + ch_r)] = val;
                    c_sum += val;
                }
                if (std::abs(c_sum) > 1e-30) {
                    const double inv = 1.0 / c_sum;
                    for (std::size_t q = 0; q < out_n_r; ++q) w_dst[q] *= inv;
                    meta_p[ru * 3 + 0] = static_cast<double>(ch_r);
                } else {
                    w_dst[0] = 1.0;
                    for (std::size_t q = 1; q < out_n_r; ++q) w_dst[q] = 0.0;
                    meta_p[ru * 3 + 0] = 0.0;
                }
                meta_p[ru * 3 + 1] = 1.0;
                meta_p[ru * 3 + 2] = 1.0;
            }
        }
    }
    return nb::make_tuple(offs_out, weights_out, meta_out);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> convolve_with_kernel_native(
    const NbArray1DConst<double>& y_arr,
    const NbArray1DConst<double>& weights_arr,
    std::int64_t origin_idx
) {
    const std::size_t ny = y_arr.shape(0);
    const std::size_t nw = weights_arr.shape(0);
    auto out = make_numpy_1d<double>(ny);
    if (ny == 0 || nw == 0) return out;
    std::vector<double> y_v(y_arr.data(), y_arr.data() + ny);
    ConvKernel k;
    k.weights.assign(weights_arr.data(), weights_arr.data() + nw);
    k.origin_idx = origin_idx;
    k.area = 1.0;
    std::vector<double> res;
    {
        nb::gil_scoped_release release;
        convolve_with_kernel_vec(y_v, k, true, res);
    }
    std::copy(res.begin(), res.end(), out.data());
    return out;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> wppm_ln_normal_shape_ft(
    const NbArray1DConst<double>& l_nm_arr,
    double mu, double sigma, double kc,
    double h0, double h1, double h2, double h3, double l_max
) {
    const std::size_t n = l_nm_arr.shape(0);
    auto out = make_numpy_1d<double>(n);
    if (n == 0) return out;
    const double* lp = l_nm_arr.data();
    double* dst = out.data();
    nb::gil_scoped_release release;
    eval_wppm_ln_normal_shape_ft(lp, n, mu, sigma, kc, h0, h1, h2, h3, l_max, dst);
    return out;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> wppm_ft_conv_re_im_native(
    const NbArray1DConst<double>& x_arr,
    const NbArray1DConst<double>& y_arr,
    double x0,
    double lam_a,
    double l_max,
    double th2_range,
    double min_th2_or_nan,
    double break_on_small,
    bool correct_is,
    double ft_min,
    bool normalize,
    std::int32_t shape_kind_i,
    const NbArray1DConst<double>& shape_params_arr,
    std::optional<NbArray1DConst<double>> custom_re_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> custom_im_opt = std::nullopt
) {
    const std::size_t n_x = x_arr.shape(0);
    if (y_arr.shape(0) != n_x) throw std::invalid_argument("x and y must have identical shape");
    auto out = make_numpy_1d<double>(n_x);
    if (n_x == 0) return out;

    const double* xp = x_arr.data();
    const double* yp = y_arr.data();
    const double* sp = shape_params_arr.shape(0) > 0 ? shape_params_arr.data() : nullptr;
    const auto skind = static_cast<WppmShapeKind>(shape_kind_i);
    if (skind != WppmShapeKind::CUSTOM && shape_params_arr.shape(0) < 7) {
        throw std::invalid_argument("analytical WPPM requires 7 shape_params [mu, sigma, kc, h0, h1, h2, h3]");
    }
    const double* cre = custom_re_opt ? custom_re_opt->data() : nullptr;
    const double* cim = custom_im_opt ? custom_im_opt->data() : nullptr;
    const std::size_t n_cust = custom_re_opt ? custom_re_opt->shape(0) : 0;
    double* dst = out.data();

    nb::gil_scoped_release release;
    wppm_ft_conv_analytical_impl(
        xp, yp, n_x, x0, lam_a, l_max, th2_range, min_th2_or_nan,
        break_on_small, correct_is, ft_min, normalize,
        skind, sp, cre, cim, n_cust, dst);
    return out;
}

nb::dict wppm_prepare_s_grid(
    const NbArray1DConst<double>& x_arr,
    const NbArray1DConst<double>& y_arr,
    double x0,
    double lam_a,
    double l_max,
    double th2_range,
    double min_th2_or_nan
) {
    const std::size_t n_x = x_arr.shape(0);
    if (y_arr.shape(0) != n_x) throw std::invalid_argument("x and y must have identical shape");
    const double* xp = x_arr.data();
    const double* yp = y_arr.data();
    std::shared_ptr<const WppmSGridSetup> st_ptr;
    {
        nb::gil_scoped_release release;
        st_ptr = wppm_setup_s_grid(xp, yp, n_x, x0, lam_a, l_max, th2_range, min_th2_or_nan);
    }
    const WppmSGridSetup& st = *st_ptr;

    nb::dict res;
    res["early_exit"] = st.early_exit;
    res["return_zeros"] = st.return_zeros;
    if (st.early_exit) return res;

    const std::size_t n_rfft = st.y_s_rfft.size();
    std::vector<double> rfft_re(n_rfft), rfft_im(n_rfft);
    for (std::size_t k = 0; k < n_rfft; ++k) {
        rfft_re[k] = st.y_s_rfft[k].real();
        rfft_im[k] = st.y_s_rfft[k].imag();
    }
    res["out_lo"] = st.out_lo;
    res["out_hi"] = st.out_hi;
    res["dx"] = st.dx;
    res["area_in"] = st.area_in;
    res["n_fft"] = static_cast<std::int64_t>(st.n_fft);
    res["n_act"] = static_cast<std::int64_t>(st.n_act);
    res["s_grid"] = vec_to_numpy_1d(std::vector<double>(st.s_grid));
    res["y_s_rfft_re"] = vec_to_numpy_1d(std::move(rfft_re));
    res["y_s_rfft_im"] = vec_to_numpy_1d(std::move(rfft_im));
    res["l_act"] = vec_to_numpy_1d(std::vector<double>(st.l_act));
    return res;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> wppm_finish_s_conv(
    const NbArray1DConst<double>& x_arr,
    double dx,
    double lam_a,
    double out_lo,
    double out_hi,
    std::int64_t n_fft_i,
    const NbArray1DConst<double>& s_grid_arr,
    const NbArray1DConst<double>& y_s_rfft_re_arr,
    const NbArray1DConst<double>& y_s_rfft_im_arr,
    const NbArray1DConst<double>& h_re_arr,
    std::optional<NbArray1DConst<double>> h_im_opt,
    double break_on_small,
    bool correct_is,
    double ft_min,
    bool normalize,
    double area_in
) {
    const std::size_t n_x = x_arr.shape(0);
    const std::size_t n_fft = static_cast<std::size_t>(n_fft_i);
    const std::size_t n_act = h_re_arr.shape(0);
    auto out = make_numpy_1d<double>(n_x);
    if (n_x == 0) return out;

    const std::size_t n_rfft = y_s_rfft_re_arr.shape(0);
    const double* xp = x_arr.data();
    const double* sg = s_grid_arr.data();
    const double* yr_re = y_s_rfft_re_arr.data();
    const double* yr_im = y_s_rfft_im_arr.data();
    const double* hr = h_re_arr.data();
    const double* hi = h_im_opt ? h_im_opt->data() : nullptr;
    double* dst = out.data();

    nb::gil_scoped_release release;
    std::vector<std::complex<double>> y_s_rfft(n_rfft);
    for (std::size_t k = 0; k < n_rfft; ++k) y_s_rfft[k] = std::complex<double>(yr_re[k], yr_im[k]);
    wppm_finish_conv_impl(
        xp, n_x, dx, lam_a, out_lo, out_hi, n_fft, sg, y_s_rfft.data(),
        hr, hi, n_act, break_on_small, correct_is, ft_min, normalize, area_in, dst);
    return out;
}

// ---------------------------------------------------------------------------
// Kernel 6: compute_structure_factors_batch (with analytical gradients for M8.3)
// ---------------------------------------------------------------------------

nb::dict compute_structure_factors_batch(
    const NbArray2DConst<double>& hkl_mat_arr,
    const NbArray1DConst<double>& s2_vals_arr,
    const NbArray2DConst<double>& q_cart_arr,
    const NbArray2DConst<double>& all_orbits_arr,
    const NbArray1DConst<std::int64_t>& site_orbit_offs_arr,
    const NbArray1DConst<std::int8_t>& site_is_aniso_arr,
    const NbArray1DConst<double>& site_beq_arr,
    const NbArray2DConst<double>& all_u_stack_arr,
    const NbArray2DConst<double>& site_f_re_arr,
    const NbArray2DConst<double>& site_f_im_arr,
    double flack,
    bool merge_friedel,
    std::int32_t ignore_friedel_mode,
    bool compute_grad = false,
    std::optional<NbArray2DConst<double>> all_rot_stack_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> site_p_xyz_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> site_p_adp_opt = std::nullopt,
    bool compute_u6 = true,
    std::optional<NbArray2DConst<double>> in_base_cache_opt = std::nullopt,
    bool return_base_cache = false,
    std::optional<NbArray2DConst<double>> in_stack_cache_opt = std::nullopt,
    bool return_stack_cache = false,
    bool compute_site_grad = true
) {
    const std::size_t n_refl = hkl_mat_arr.shape(0);
    const std::size_t n_sites = site_is_aniso_arr.shape(0);
    const std::size_t m_tot = all_orbits_arr.shape(0);

    if (hkl_mat_arr.shape(1) != 3 || s2_vals_arr.shape(0) != n_refl ||
        q_cart_arr.shape(0) != n_refl || q_cart_arr.shape(1) != 3 ||
        site_orbit_offs_arr.shape(0) != n_sites + 1 ||
        site_beq_arr.shape(0) != n_sites ||
        site_f_re_arr.shape(0) != n_sites || site_f_re_arr.shape(1) != n_refl ||
        site_f_im_arr.shape(0) != n_sites || site_f_im_arr.shape(1) != n_refl ||
        (m_tot > 0 && (all_orbits_arr.shape(1) != 3 || all_u_stack_arr.shape(0) != m_tot || all_u_stack_arr.shape(1) != 9))) {
        throw std::invalid_argument("compute_structure_factors_batch array shape mismatch");
    }

    if (compute_grad) {
        if (!all_rot_stack_opt || (m_tot > 0 && (all_rot_stack_opt->shape(0) != m_tot || all_rot_stack_opt->shape(1) != 9))) {
            throw std::invalid_argument("compute_grad=True requires all_rot_stack (M_tot, 9)");
        }
        if (site_p_xyz_opt && (site_p_xyz_opt->shape(0) != n_sites || site_p_xyz_opt->shape(1) != 9)) {
            throw std::invalid_argument("site_p_xyz must have shape (S, 9)");
        }
        if (site_p_adp_opt && (site_p_adp_opt->shape(0) != n_sites || site_p_adp_opt->shape(1) != 36)) {
            throw std::invalid_argument("site_p_adp must have shape (S, 36)");
        }
    }

    auto A01_arr = make_numpy_1d<double>(n_refl);
    auto A11_arr = make_numpy_1d<double>(n_refl);
    auto B01_arr = make_numpy_1d<double>(n_refl);
    auto B11_arr = make_numpy_1d<double>(n_refl);
    auto F_real_arr = make_numpy_1d<double>(n_refl);
    auto F_imag_arr = make_numpy_1d<double>(n_refl);
    auto F2_arr = make_numpy_1d<double>(n_refl);
    auto F2_plus_arr = make_numpy_1d<double>(n_refl);
    auto F2_minus_arr = make_numpy_1d<double>(n_refl);
    auto F2_merged_arr = make_numpy_1d<double>(n_refl);
    auto Q1_arr = make_numpy_1d<double>(n_refl);
    auto Q2_arr = make_numpy_1d<double>(n_refl);
    auto phase_arr = make_numpy_1d<double>(n_refl);
    const bool has_flack = !std::isnan(flack);
    auto F2_flack_arr = has_flack ? make_numpy_1d<double>(n_refl) : make_numpy_1d<double>(0);

    bool any_aniso_u6 = false;
    if (compute_grad && compute_u6) {
        const std::int8_t* ia_chk = site_is_aniso_arr.data();
        for (std::size_t s = 0; s < n_sites; ++s) {
            if (ia_chk[s] != 0) {
                any_aniso_u6 = true;
                break;
            }
        }
    }
    auto A_sites_arr = compute_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto B_sites_arr = compute_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto dF2_dxyz_arr = compute_grad ? make_numpy_3d<double>(n_sites, 3, n_refl) : make_numpy_3d<double>(0, 0, 0);
    auto dF2_dbeq_arr = compute_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto dF2_du6_arr = any_aniso_u6 ? make_numpy_3d<double>(n_sites, 6, n_refl) : make_numpy_3d<double>(0, 0, 0);
    auto dF2_dflack_arr = compute_grad ? make_numpy_1d<double>(n_refl) : make_numpy_1d<double>(0);

    if (n_refl > 0) {
        const double* hkl = hkl_mat_arr.data();
        const double* s2 = s2_vals_arr.data();
        const double* qc = q_cart_arr.data();
        const double* orbs = all_orbits_arr.data();
        const std::int64_t* o_offs = site_orbit_offs_arr.data();
        const std::int8_t* is_aniso = site_is_aniso_arr.data();
        const double* beq = site_beq_arr.data();
        const double* u_st = all_u_stack_arr.data();
        const double* f_re = site_f_re_arr.data();
        const double* f_im = site_f_im_arr.data();
        const double* rot_st = (compute_grad && all_rot_stack_opt) ? all_rot_stack_opt->data() : nullptr;
        const double* p_xyz = (compute_grad && site_p_xyz_opt) ? site_p_xyz_opt->data() : nullptr;
        const double* p_adp = (compute_grad && site_p_adp_opt) ? site_p_adp_opt->data() : nullptr;

        double* A01 = A01_arr.data();
        double* A11 = A11_arr.data();
        double* B01 = B01_arr.data();
        double* B11 = B11_arr.data();
        double* F_re = F_real_arr.data();
        double* F_im = F_imag_arr.data();
        double* F2 = F2_arr.data();
        double* F2_p = F2_plus_arr.data();
        double* F2_m = F2_minus_arr.data();
        double* F2_mrg = F2_merged_arr.data();
        double* F2_flk = has_flack ? F2_flack_arr.data() : nullptr;
        double* Q1 = Q1_arr.data();
        double* Q2 = Q2_arr.data();
        double* phase = phase_arr.data();

        double* A_sites = compute_grad ? A_sites_arr.data() : nullptr;
        double* B_sites = compute_grad ? B_sites_arr.data() : nullptr;
        double* dF2_dxyz = compute_grad ? dF2_dxyz_arr.data() : nullptr;
        double* dF2_dbeq = compute_grad ? dF2_dbeq_arr.data() : nullptr;
        double* dF2_du6 = any_aniso_u6 ? dF2_du6_arr.data() : nullptr;
        double* dF2_dflk = compute_grad ? dF2_dflack_arr.data() : nullptr;

        const bool ignore_friedel = (ignore_friedel_mode < 0) ? merge_friedel : (ignore_friedel_mode != 0);

        nb::gil_scoped_release release;

        compute_sf_batch_impl(
            n_refl, n_sites, m_tot,
            hkl, s2, qc, orbs, o_offs, is_aniso, beq, u_st, f_re, f_im,
            flack, has_flack, ignore_friedel, compute_grad, rot_st, p_xyz, p_adp,
            A01, A11, B01, B11, F_re, F_im, F2, F2_p, F2_m, F2_mrg, F2_flk, Q1, Q2, phase,
            A_sites, B_sites, dF2_dxyz, dF2_dbeq, dF2_du6, dF2_dflk, true);
    }

    nb::dict out;
    out["A01"] = A01_arr;
    out["A11"] = A11_arr;
    out["B01"] = B01_arr;
    out["B11"] = B11_arr;
    out["F_real"] = F_real_arr;
    out["F_imag"] = F_imag_arr;
    out["F2"] = F2_arr;
    out["F2_plus"] = F2_plus_arr;
    out["F2_minus"] = F2_minus_arr;
    out["F2_merged"] = F2_merged_arr;
    if (has_flack) {
        out["F2_flack"] = F2_flack_arr;
    } else {
        out["F2_flack"] = nb::none();
    }
    out["Q1"] = Q1_arr;
    out["Q2"] = Q2_arr;
    out["phase_angles"] = phase_arr;
    if (compute_grad) {
        out["A_sites"] = A_sites_arr;
        out["B_sites"] = B_sites_arr;
        out["dF2_dxyz"] = dF2_dxyz_arr;
        out["dF2_dbeq"] = dF2_dbeq_arr;
        out["dF2_du6"] = dF2_du6_arr;
        out["dF2_dflack"] = dF2_dflack_arr;
    }
    return out;
}

void compute_factored_stack_sf_impl(
    std::size_t n_refl,
    std::size_t n_sites,
    std::size_t m_tot,
    std::size_t n_groups,
    std::size_t n_stacks,
    const double* hkl,
    const double* s2,
    const double* qc,
    const double* orbs,
    const std::int64_t* o_offs,
    const std::int8_t* is_aniso,
    const double* beq,
    const double* u_st,
    const double* f_re,
    const double* f_im,
    const std::int32_t* site_group,
    const double* stack_xyz,
    const std::int32_t* stack_group,
    double flack,
    bool has_flack,
    bool ignore_friedel,
    bool compute_grad,
    const double* rot_st,
    const double* p_xyz,
    const double* p_adp,
    double* A01,
    double* A11,
    double* B01,
    double* B11,
    double* F_re,
    double* F_im,
    double* F2,
    double* F2_p,
    double* F2_m,
    double* F2_mrg,
    double* F2_flk,
    double* Q1,
    double* Q2,
    double* phase,
    double* A_sites,
    double* B_sites,
    double* dF2_dxyz,
    double* dF2_dbeq,
    double* dF2_du6,
    double* dF2_dflk,
    double* dF2_dstack,
    bool allow_omp,
    const double* in_base_cache = nullptr,
    double* out_base_cache = nullptr,
    const double* in_stack_cache = nullptr,
    double* out_stack_cache = nullptr,
    bool compute_site_grad = true
) {
    if (n_refl == 0) return;

    std::vector<std::uint8_t> site_rot_ident(n_sites, 0);
    if (compute_grad && compute_site_grad) {
        for (std::size_t s = 0; s < n_sites; ++s) {
            if (is_aniso[s] == 0) {
                if (rot_st == nullptr) {
                    site_rot_ident[s] = 1;
                } else {
                    const std::int64_t e0 = o_offs[s];
                    const std::int64_t e1 = o_offs[s + 1];
                    bool all_id = true;
                    for (std::int64_t e = e0; e < e1; ++e) {
                        const double* re = rot_st + static_cast<std::size_t>(e) * 9;
                        if (re[0] != 1.0 || re[4] != 1.0 || re[8] != 1.0 ||
                            re[1] != 0.0 || re[2] != 0.0 || re[3] != 0.0 ||
                            re[5] != 0.0 || re[6] != 0.0 || re[7] != 0.0) {
                            all_id = false;
                            break;
                        }
                    }
                    site_rot_ident[s] = all_id ? 1 : 0;
                }
            }
        }
    }

    constexpr std::size_t kTile = 128;
    const std::size_t g_stride = std::max<std::size_t>(1, n_groups);
    const std::size_t s_stride = std::max<std::size_t>(1, n_stacks);
    const bool use_in_base = (in_base_cache != nullptr && (!compute_grad || !compute_site_grad));
    const bool use_in_stack = (in_stack_cache != nullptr && (!compute_grad || !compute_site_grad));

    auto eval_tile = [&](std::size_t n0, std::size_t n1,
                         std::vector<double>& g_ws,
                         std::vector<double>& stk_ws,
                         std::vector<double>& site_ab_ws) {
        const std::size_t len = n1 - n0;
        double hi_b[kTile], ki_b[kTile], li_b[kTile], s2_b[kTile];
        double qx_b[kTile], qy_b[kTile], qz_b[kTile];
        double a01_b[kTile] = {}, a11_b[kTile] = {}, b01_b[kTile] = {}, b11_b[kTile] = {};

        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t n = n0 + k;
            hi_b[k] = hkl[n * 3 + 0];
            ki_b[k] = hkl[n * 3 + 1];
            li_b[k] = hkl[n * 3 + 2];
            s2_b[k] = s2[n];
            qx_b[k] = qc[n * 3 + 0];
            qy_b[k] = qc[n * 3 + 1];
            qz_b[k] = qc[n * 3 + 2];
        }

        if (g_ws.size() < g_stride * 6 * kTile) {
            g_ws.resize(g_stride * 6 * kTile);
        }
        double* Ag01 = g_ws.data() + 0 * g_stride * kTile;
        double* Bg01 = g_ws.data() + 1 * g_stride * kTile;
        double* Ag11 = g_ws.data() + 2 * g_stride * kTile;
        double* Bg11 = g_ws.data() + 3 * g_stride * kTile;
        double* SA   = g_ws.data() + 4 * g_stride * kTile;
        double* SB   = g_ws.data() + 5 * g_stride * kTile;

        if (compute_grad) {
            stk_ws.resize(s_stride * 2 * kTile);
            if (compute_site_grad) {
                site_ab_ws.resize(std::max<std::size_t>(1, n_sites) * 2 * kTile);
            }
        }

        if (use_in_base) {
            std::fill_n(SA, g_stride * 2 * kTile, 0.0);
            for (std::size_t g = 0; g < n_groups; ++g) {
                const double* src_ag01 = in_base_cache + (0 * g_stride + g) * n_refl + n0;
                const double* src_bg01 = in_base_cache + (1 * g_stride + g) * n_refl + n0;
                const double* src_ag11 = in_base_cache + (2 * g_stride + g) * n_refl + n0;
                const double* src_bg11 = in_base_cache + (3 * g_stride + g) * n_refl + n0;
                double* dst_ag01 = Ag01 + g * kTile;
                double* dst_bg01 = Bg01 + g * kTile;
                double* dst_ag11 = Ag11 + g * kTile;
                double* dst_bg11 = Bg11 + g * kTile;
                for (std::size_t k = 0; k < len; ++k) {
                    dst_ag01[k] = src_ag01[k];
                    dst_bg01[k] = src_bg01[k];
                    dst_ag11[k] = src_ag11[k];
                    dst_bg11[k] = src_bg11[k];
                }
            }
            const double* src_a01 = in_base_cache + (4 * g_stride + 0) * n_refl + n0;
            const double* src_a11 = in_base_cache + (4 * g_stride + 1) * n_refl + n0;
            const double* src_b01 = in_base_cache + (4 * g_stride + 2) * n_refl + n0;
            const double* src_b11 = in_base_cache + (4 * g_stride + 3) * n_refl + n0;
            for (std::size_t k = 0; k < len; ++k) {
                a01_b[k] = src_a01[k];
                a11_b[k] = src_a11[k];
                b01_b[k] = src_b01[k];
                b11_b[k] = src_b11[k];
            }
        } else {
        std::fill_n(g_ws.data(), g_stride * 6 * kTile, 0.0);

        // 1. Evaluate base template & unstacked sites
        for (std::size_t s = 0; s < n_sites; ++s) {
            const std::int64_t e0 = o_offs[s];
            const std::int64_t e1 = o_offs[s + 1];
            double sa_b[kTile] = {}, sb_b[kTile] = {};

            if (is_aniso[s] != 0) {
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                    const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                    const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                    const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        const double ph = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                        const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                        const double q_u_q =
                            qx * (u00 * qx + u01 * qy + u02 * qz) +
                            qy * (u10 * qx + u11 * qy + u12 * qz) +
                            qz * (u20 * qx + u21 * qy + u22 * qz);
                        const double te = std::exp(std::clamp(kMinusTwoPiSq * q_u_q, -700.0, 700.0));
                        sa_b[k] += te * std::cos(ph);
                        sb_b[k] += te * std::sin(ph);
                    }
                }
            } else {
                const double beq_s = beq[s];
                double t_iso_b[kTile];
                double csum_b[kTile] = {}, ssum_b[kTile] = {};
                for (std::size_t k = 0; k < len; ++k) {
                    t_iso_b[k] = std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                double ph_b[kTile];
                double c_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    for (std::size_t k = 0; k < len; ++k) {
                        ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                    Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                    for (std::size_t k = 0; k < len; ++k) {
                        csum_b[k] += c_b[k];
                        ssum_b[k] += s_b[k];
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    sa_b[k] = t_iso_b[k] * csum_b[k];
                    sb_b[k] = t_iso_b[k] * ssum_b[k];
                }
            }

            if (compute_grad && compute_site_grad) {
                double* ab_dst_a = site_ab_ws.data() + (s * 2 + 0) * kTile;
                double* ab_dst_b = site_ab_ws.data() + (s * 2 + 1) * kTile;
                for (std::size_t k = 0; k < len; ++k) {
                    ab_dst_a[k] = sa_b[k];
                    ab_dst_b[k] = sb_b[k];
                }
            }

            const std::int32_t g = site_group[s];
            const double* fr_row = f_re + s * n_refl + n0;
            const double* fi_row = f_im + s * n_refl + n0;
            if (g < 0) {
                for (std::size_t k = 0; k < len; ++k) {
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double sa = sa_b[k], sb = sb_b[k];
                    a01_b[k] += fr * sa;
                    a11_b[k] += fi * sa;
                    b01_b[k] += fr * sb;
                    b11_b[k] += fi * sb;
                }
            } else {
                const std::size_t gu = static_cast<std::size_t>(g);
                double* ag01 = Ag01 + gu * kTile;
                double* bg01 = Bg01 + gu * kTile;
                double* ag11 = Ag11 + gu * kTile;
                double* bg11 = Bg11 + gu * kTile;
                for (std::size_t k = 0; k < len; ++k) {
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double sa = sa_b[k], sb = sb_b[k];
                    ag01[k] += fr * sa;
                    ag11[k] += fi * sa;
                    bg01[k] += fr * sb;
                    bg11[k] += fi * sb;
                }
            }
        }

        if (out_base_cache != nullptr) {
            for (std::size_t g = 0; g < n_groups; ++g) {
                const double* src_ag01 = Ag01 + g * kTile;
                const double* src_bg01 = Bg01 + g * kTile;
                const double* src_ag11 = Ag11 + g * kTile;
                const double* src_bg11 = Bg11 + g * kTile;
                double* dst_ag01 = out_base_cache + (0 * g_stride + g) * n_refl + n0;
                double* dst_bg01 = out_base_cache + (1 * g_stride + g) * n_refl + n0;
                double* dst_ag11 = out_base_cache + (2 * g_stride + g) * n_refl + n0;
                double* dst_bg11 = out_base_cache + (3 * g_stride + g) * n_refl + n0;
                for (std::size_t k = 0; k < len; ++k) {
                    dst_ag01[k] = src_ag01[k];
                    dst_bg01[k] = src_bg01[k];
                    dst_ag11[k] = src_ag11[k];
                    dst_bg11[k] = src_bg11[k];
                }
            }
            double* dst_a01 = out_base_cache + (4 * g_stride + 0) * n_refl + n0;
            double* dst_a11 = out_base_cache + (4 * g_stride + 1) * n_refl + n0;
            double* dst_b01 = out_base_cache + (4 * g_stride + 2) * n_refl + n0;
            double* dst_b11 = out_base_cache + (4 * g_stride + 3) * n_refl + n0;
            for (std::size_t k = 0; k < len; ++k) {
                dst_a01[k] = a01_b[k];
                dst_a11[k] = a11_b[k];
                dst_b01[k] = b01_b[k];
                dst_b11[k] = b11_b[k];
            }
        }
        } // !use_in_base

        // 2. Evaluate stack shift sums S_A[g] + i S_B[g]
        if (use_in_stack) {
            for (std::size_t g = 0; g < n_groups; ++g) {
                const double* src_sa = in_stack_cache + (0 * g_stride + g) * n_refl + n0;
                const double* src_sb = in_stack_cache + (1 * g_stride + g) * n_refl + n0;
                double* sa_g = SA + g * kTile;
                double* sb_g = SB + g * kTile;
                for (std::size_t k = 0; k < len; ++k) {
                    sa_g[k] = src_sa[k];
                    sb_g[k] = src_sb[k];
                }
            }
            if (compute_grad) {
                const double* stk_cache_base = in_stack_cache + 2 * g_stride * n_refl;
                for (std::size_t st = 0; st < n_stacks; ++st) {
                    const double* src_cs = stk_cache_base + (st * 2 + 0) * n_refl + n0;
                    const double* src_sn = stk_cache_base + (st * 2 + 1) * n_refl + n0;
                    double* cs_dst = stk_ws.data() + (st * 2 + 0) * kTile;
                    double* sn_dst = stk_ws.data() + (st * 2 + 1) * kTile;
                    for (std::size_t k = 0; k < len; ++k) {
                        cs_dst[k] = src_cs[k];
                        sn_dst[k] = src_sn[k];
                    }
                }
            }
        } else {
            double ph_b[kTile], c_b[kTile], s_b[kTile];
            const Eigen::Index elen = static_cast<Eigen::Index>(len);
            double* out_stk_base = (out_stack_cache != nullptr) ? (out_stack_cache + 2 * g_stride * n_refl) : nullptr;
            for (std::size_t st = 0; st < n_stacks; ++st) {
                const std::size_t gu = static_cast<std::size_t>(stack_group[st]);
                const double sx = stack_xyz[st * 3 + 0];
                const double sy = stack_xyz[st * 3 + 1];
                const double sz = stack_xyz[st * 3 + 2];
                double* sa_g = SA + gu * kTile;
                double* sb_g = SB + gu * kTile;
                for (std::size_t k = 0; k < len; ++k) {
                    ph_b[k] = kTwoPi * (hi_b[k] * sx + ki_b[k] * sy + li_b[k] * sz);
                }
                Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                if (compute_grad) {
                    double* cs_dst = stk_ws.data() + (st * 2 + 0) * kTile;
                    double* sn_dst = stk_ws.data() + (st * 2 + 1) * kTile;
                    for (std::size_t k = 0; k < len; ++k) {
                        const double cs = c_b[k], sn = s_b[k];
                        cs_dst[k] = cs;
                        sn_dst[k] = sn;
                        sa_g[k] += cs;
                        sb_g[k] += sn;
                    }
                } else {
                    for (std::size_t k = 0; k < len; ++k) {
                        sa_g[k] += c_b[k];
                        sb_g[k] += s_b[k];
                    }
                }
                if (out_stk_base != nullptr) {
                    double* dst_cs = out_stk_base + (st * 2 + 0) * n_refl + n0;
                    double* dst_sn = out_stk_base + (st * 2 + 1) * n_refl + n0;
                    for (std::size_t k = 0; k < len; ++k) {
                        dst_cs[k] = c_b[k];
                        dst_sn[k] = s_b[k];
                    }
                }
            }
            if (out_stack_cache != nullptr) {
                for (std::size_t g = 0; g < n_groups; ++g) {
                    const double* sa_g = SA + g * kTile;
                    const double* sb_g = SB + g * kTile;
                    double* dst_sa = out_stack_cache + (0 * g_stride + g) * n_refl + n0;
                    double* dst_sb = out_stack_cache + (1 * g_stride + g) * n_refl + n0;
                    for (std::size_t k = 0; k < len; ++k) {
                        dst_sa[k] = sa_g[k];
                        dst_sb[k] = sb_g[k];
                    }
                }
            }
        }

        // 3. Multiply base templates by stack factors
        for (std::size_t g = 0; g < n_groups; ++g) {
            const double* ag01 = Ag01 + g * kTile;
            const double* bg01 = Bg01 + g * kTile;
            const double* ag11 = Ag11 + g * kTile;
            const double* bg11 = Bg11 + g * kTile;
            const double* sa_g = SA + g * kTile;
            const double* sb_g = SB + g * kTile;
            for (std::size_t k = 0; k < len; ++k) {
                const double sa = sa_g[k], sb = sb_g[k];
                a01_b[k] += ag01[k] * sa - bg01[k] * sb;
                b01_b[k] += ag01[k] * sb + bg01[k] * sa;
                a11_b[k] += ag11[k] * sa - bg11[k] * sb;
                b11_b[k] += ag11[k] * sb + bg11[k] * sa;
            }
        }

        // 4. Finalize SF outputs
        const bool active_flack = has_flack && !ignore_friedel;
        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t n = n0 + k;
            const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
            if (A01) A01[n] = a01;
            if (A11) A11[n] = a11;
            if (B01) B01[n] = b01;
            if (B11) B11[n] = b11;

            const double fp_re = a01 - b11;
            const double fp_im = a11 + b01;
            const double f2_p = fp_re * fp_re + fp_im * fp_im;
            const double fm_re = a01 + b11;
            const double fm_im = a11 - b01;
            const double f2_m = fm_re * fm_re + fm_im * fm_im;
            const double q1 = a01 * a01 + b01 * b01 + a11 * a11 + b11 * b11;
            const double q2 = 2.0 * (b01 * a11 - a01 * b11);

            if (F_re) F_re[n] = fp_re;
            if (F_im) F_im[n] = fp_im;
            if (F2_p) F2_p[n] = f2_p;
            if (F2_m) F2_m[n] = f2_m;
            if (Q1) Q1[n] = q1;
            if (Q2) Q2[n] = q2;
            if (F2_mrg) F2_mrg[n] = q1;

            double f2_active = f2_p;
            if (has_flack) {
                const double f2_f = (1.0 - flack) * f2_p + flack * f2_m;
                if (F2_flk) F2_flk[n] = f2_f;
                f2_active = (!ignore_friedel) ? f2_f : q1;
            } else if (ignore_friedel) {
                f2_active = q1;
            }
            if (F2) F2[n] = f2_active;
            if (phase) {
                const double im_ph = (std::abs(fp_im) <= 1e-13 * std::abs(fp_re)) ? 0.0 : fp_im;
                double ph_ang = (fp_re == 0.0 && im_ph == 0.0) ? 0.0 : std::atan2(im_ph, fp_re);
                if (ph_ang == -0.0) ph_ang = 0.0;
                phase[n] = ph_ang;
            }
            if (compute_grad && dF2_dflk != nullptr) {
                dF2_dflk[n] = active_flack ? (f2_m - f2_p) : 0.0;
            }
        }

        if (!compute_grad) return;

        // 5a. Stack shift gradients dF2_dstack[st, 3, n]
        if (dF2_dstack != nullptr) {
            for (std::size_t st = 0; st < n_stacks; ++st) {
                const std::size_t gu = static_cast<std::size_t>(stack_group[st]);
                const double* ag01 = Ag01 + gu * kTile;
                const double* bg01 = Bg01 + gu * kTile;
                const double* ag11 = Ag11 + gu * kTile;
                const double* bg11 = Bg11 + gu * kTile;
                const double* cs_row = stk_ws.data() + (st * 2 + 0) * kTile;
                const double* sn_row = stk_ws.data() + (st * 2 + 1) * kTile;
                double* out_x = dF2_dstack + (st * 3 + 0) * n_refl + n0;
                double* out_y = dF2_dstack + (st * 3 + 1) * n_refl + n0;
                double* out_z = dF2_dstack + (st * 3 + 2) * n_refl + n0;
                for (std::size_t k = 0; k < len; ++k) {
                    const double cs = cs_row[k], sn = sn_row[k];
                    const double dA01_p = -ag01[k] * sn - bg01[k] * cs;
                    const double dB01_p =  ag01[k] * cs - bg01[k] * sn;
                    const double dA11_p = -ag11[k] * sn - bg11[k] * cs;
                    const double dB11_p =  ag11[k] * cs - bg11[k] * sn;
                    const double df2_dphi = chain_dF2_gen_scalar(
                        a01_b[k], a11_b[k], b01_b[k], b11_b[k],
                        flack, has_flack, ignore_friedel,
                        dA01_p, dA11_p, dB01_p, dB11_p);
                    out_x[k] = (kTwoPi * hi_b[k]) * df2_dphi;
                    out_y[k] = (kTwoPi * ki_b[k]) * df2_dphi;
                    out_z[k] = (kTwoPi * li_b[k]) * df2_dphi;
                }
            }
        }

        if (!compute_site_grad) return;

        // 5b. Base site effective A_sites, B_sites, dF2_dxyz, dF2_dbeq, dF2_du6
        for (std::size_t s = 0; s < n_sites; ++s) {
            const std::int64_t e0 = o_offs[s];
            const std::int64_t e1 = o_offs[s + 1];
            const std::int32_t g = site_group[s];
            const double* sa_mul_ptr = (g >= 0) ? (SA + static_cast<std::size_t>(g) * kTile) : nullptr;
            const double* sb_mul_ptr = (g >= 0) ? (SB + static_cast<std::size_t>(g) * kTile) : nullptr;
            const double* ab_a = site_ab_ws.data() + (s * 2 + 0) * kTile;
            const double* ab_b = site_ab_ws.data() + (s * 2 + 1) * kTile;
            const double* fr_row = f_re + s * n_refl + n0;
            const double* fi_row = f_im + s * n_refl + n0;
            const double* Ps = (p_xyz != nullptr) ? (p_xyz + s * 9) : nullptr;

            double a_eff_b[kTile], b_eff_b[kTile];
            for (std::size_t k = 0; k < len; ++k) {
                const double sm_a = sa_mul_ptr ? sa_mul_ptr[k] : 1.0;
                const double sm_b = sb_mul_ptr ? sb_mul_ptr[k] : 0.0;
                const double ae = ab_a[k] * sm_a - ab_b[k] * sm_b;
                const double be = ab_a[k] * sm_b + ab_b[k] * sm_a;
                a_eff_b[k] = ae;
                b_eff_b[k] = be;
                if (A_sites != nullptr) A_sites[s * n_refl + n0 + k] = ae;
                if (B_sites != nullptr) B_sites[s * n_refl + n0 + k] = be;
            }

            if (is_aniso[s] == 0 && site_rot_ident[s] != 0) {
                const double beq_s = beq[s];
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double ae = a_eff_b[k], be = b_eff_b[k];
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) {
                        const double ex_raw = -beq_s * s2_b[k];
                        dF2_dbeq[s * n_refl + n] = (ex_raw > -700.0 && ex_raw < 700.0)
                            ? chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, -s2_b[k] * ae, -s2_b[k] * be)
                            : 0.0;
                    }
                    if (dF2_dxyz != nullptr) {
                        const double dA_dx0_0 = -kTwoPi * hi_b[k] * be;
                        const double dA_dx0_1 = -kTwoPi * ki_b[k] * be;
                        const double dA_dx0_2 = -kTwoPi * li_b[k] * be;
                        const double dB_dx0_0 =  kTwoPi * hi_b[k] * ae;
                        const double dB_dx0_1 =  kTwoPi * ki_b[k] * ae;
                        const double dB_dx0_2 =  kTwoPi * li_b[k] * ae;
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA_dx0_0 + Ps[1 * 3 + j] * dA_dx0_1 + Ps[2 * 3 + j] * dA_dx0_2;
                                dB_xraw[j] = Ps[0 * 3 + j] * dB_dx0_0 + Ps[1 * 3 + j] * dB_dx0_1 + Ps[2 * 3 + j] * dB_dx0_2;
                            }
                        } else {
                            dA_xraw[0] = dA_dx0_0; dA_xraw[1] = dA_dx0_1; dA_xraw[2] = dA_dx0_2;
                            dB_xraw[0] = dB_dx0_0; dB_xraw[1] = dB_dx0_1; dB_xraw[2] = dB_dx0_2;
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] =
                                chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                }
            } else if (is_aniso[s] == 0) {
                const double beq_s = beq[s];
                double dA0_b[3][kTile] = {}, dB0_b[3][kTile] = {};
                double w_iso_b[kTile];
                for (std::size_t k = 0; k < len; ++k) {
                    w_iso_b[k] = kTwoPi * std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                {
                    alignas(32) double ph_b[kTile];
                alignas(32) double c_b[kTile];
                alignas(32) double s_b[kTile];
                    const Eigen::Index elen = static_cast<Eigen::Index>(len);
                    for (std::int64_t e = e0; e < e1; ++e) {
                        const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                        const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                        const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                        const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                        const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                        const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                        const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                        for (std::size_t k = 0; k < len; ++k) {
                            ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                        }
                        Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                        Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                        Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                        for (std::size_t k = 0; k < len; ++k) {
                            const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                            const double h_t0 = r00 * hi + r10 * ki + r20 * li;
                            const double h_t1 = r01 * hi + r11 * ki + r21 * li;
                            const double h_t2 = r02 * hi + r12 * ki + r22 * li;
                            const double ws = -w_iso_b[k] * s_b[k];
                            const double wc = w_iso_b[k] * c_b[k];
                            dA0_b[0][k] += ws * h_t0; dA0_b[1][k] += ws * h_t1; dA0_b[2][k] += ws * h_t2;
                            dB0_b[0][k] += wc * h_t0; dB0_b[1][k] += wc * h_t1; dB0_b[2][k] += wc * h_t2;
                        }
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double sm_a = sa_mul_ptr ? sa_mul_ptr[k] : 1.0;
                    const double sm_b = sb_mul_ptr ? sb_mul_ptr[k] : 0.0;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) {
                        const double ex_raw = -beq_s * s2_b[k];
                        dF2_dbeq[s * n_refl + n] = (ex_raw > -700.0 && ex_raw < 700.0)
                            ? chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, -s2_b[k] * a_eff_b[k], -s2_b[k] * b_eff_b[k])
                            : 0.0;
                    }
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                const double ra = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                                const double rb = Ps[0 * 3 + j] * dB0_b[0][k] + Ps[1 * 3 + j] * dB0_b[1][k] + Ps[2 * 3 + j] * dB0_b[2][k];
                                dA_xraw[j] = ra * sm_a - rb * sm_b;
                                dB_xraw[j] = ra * sm_b + rb * sm_a;
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k] * sm_a - dB0_b[j][k] * sm_b;
                                dB_xraw[j] = dA0_b[j][k] * sm_b + dB0_b[j][k] * sm_a;
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] =
                                chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                }
            } else {
                double dA0_b[3][kTile] = {}, dB0_b[3][kTile] = {};
                double dAU_b[6][kTile] = {}, dBU_b[6][kTile] = {};
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                    const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                    const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                    const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                    const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                    const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                    const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                    const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                        const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                        const double ph = kTwoPi * (hi * xe0 + ki * xe1 + li * xe2);
                        const double q_u_q =
                            qx * (u00 * qx + u01 * qy + u02 * qz) +
                            qy * (u10 * qx + u11 * qy + u12 * qz) +
                            qz * (u20 * qx + u21 * qy + u22 * qz);
                        const double ex_raw = kMinusTwoPiSq * q_u_q;
                        const double te = std::exp(std::clamp(ex_raw, -700.0, 700.0));
                        const double cph = std::cos(ph), sph = std::sin(ph);
                        const double h_t0 = r00 * hi + r10 * ki + r20 * li;
                        const double h_t1 = r01 * hi + r11 * ki + r21 * li;
                        const double h_t2 = r02 * hi + r12 * ki + r22 * li;
                        const double ws = -kTwoPi * te * sph;
                        const double wc = kTwoPi * te * cph;
                        dA0_b[0][k] += ws * h_t0; dA0_b[1][k] += ws * h_t1; dA0_b[2][k] += ws * h_t2;
                        dB0_b[0][k] += wc * h_t0; dB0_b[1][k] += wc * h_t1; dB0_b[2][k] += wc * h_t2;
                        if (dF2_du6 != nullptr && ex_raw > -700.0 && ex_raw < 700.0) {
                            const double u0 = r00 * qx + r10 * qy + r20 * qz;
                            const double u1 = r01 * qx + r11 * qy + r21 * qz;
                            const double u2 = r02 * qx + r12 * qy + r22 * qz;
                            const double v0 = u0 * u0, v1 = u1 * u1, v2 = u2 * u2;
                            const double v3 = 2.0 * u0 * u1, v4 = 2.0 * u0 * u2, v5 = 2.0 * u1 * u2;
                            const double fA = kMinusTwoPiSq * te * cph;
                            const double fB = kMinusTwoPiSq * te * sph;
                            dAU_b[0][k] += fA * v0; dBU_b[0][k] += fB * v0;
                            dAU_b[1][k] += fA * v1; dBU_b[1][k] += fB * v1;
                            dAU_b[2][k] += fA * v2; dBU_b[2][k] += fB * v2;
                            dAU_b[3][k] += fA * v3; dBU_b[3][k] += fB * v3;
                            dAU_b[4][k] += fA * v4; dBU_b[4][k] += fB * v4;
                            dAU_b[5][k] += fA * v5; dBU_b[5][k] += fB * v5;
                        }
                    }
                }
                const double* Pa = (p_adp != nullptr) ? (p_adp + s * 36) : nullptr;
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double sm_a = sa_mul_ptr ? sa_mul_ptr[k] : 1.0;
                    const double sm_b = sb_mul_ptr ? sb_mul_ptr[k] : 0.0;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) dF2_dbeq[s * n_refl + n] = 0.0;
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                const double ra = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                                const double rb = Ps[0 * 3 + j] * dB0_b[0][k] + Ps[1 * 3 + j] * dB0_b[1][k] + Ps[2 * 3 + j] * dB0_b[2][k];
                                dA_xraw[j] = ra * sm_a - rb * sm_b;
                                dB_xraw[j] = ra * sm_b + rb * sm_a;
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k] * sm_a - dB0_b[j][k] * sm_b;
                                dB_xraw[j] = dA0_b[j][k] * sm_b + dB0_b[j][k] * sm_a;
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] =
                                chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                    if (dF2_du6 != nullptr) {
                        double dA_uraw[6], dB_uraw[6];
                        if (Pa != nullptr) {
                            for (int j = 0; j < 6; ++j) {
                                double sa_p = 0.0, sb_p = 0.0;
                                for (int i = 0; i < 6; ++i) {
                                    sa_p += Pa[i * 6 + j] * dAU_b[i][k];
                                    sb_p += Pa[i * 6 + j] * dBU_b[i][k];
                                }
                                dA_uraw[j] = sa_p * sm_a - sb_p * sm_b;
                                dB_uraw[j] = sa_p * sm_b + sb_p * sm_a;
                            }
                        } else {
                            for (int j = 0; j < 6; ++j) {
                                dA_uraw[j] = dAU_b[j][k] * sm_a - dBU_b[j][k] * sm_b;
                                dB_uraw[j] = dAU_b[j][k] * sm_b + dBU_b[j][k] * sm_a;
                            }
                        }
                        for (int j = 0; j < 6; ++j) {
                            dF2_du6[(s * 6 + static_cast<std::size_t>(j)) * n_refl + n] =
                                chain_dF2_scalar(a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_uraw[j], dB_uraw[j]);
                        }
                    }
                }
            }
        }
    };

    const std::size_t n_tiles = (n_refl + kTile - 1) / kTile;
    const std::size_t work_units = n_refl * std::max<std::size_t>(1, use_in_base ? n_stacks : (m_tot + n_stacks));
#ifdef _OPENMP
    const int nthreads = allow_omp ? clamp_threads() : 1;
    if (allow_omp && work_units >= (use_in_base ? 4096ULL : 256ULL) && nthreads > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            std::vector<double> g_ws, stk_ws, site_ab_ws;
#pragma omp for schedule(static)
            for (std::ptrdiff_t ti = 0; ti < static_cast<std::ptrdiff_t>(n_tiles); ++ti) {
                const std::size_t n0 = static_cast<std::size_t>(ti) * kTile;
                const std::size_t n1 = std::min(n_refl, n0 + kTile);
                eval_tile(n0, n1, g_ws, stk_ws, site_ab_ws);
            }
        }
        return;
    }
#else
    (void)allow_omp;
#endif
    std::vector<double> g_ws, stk_ws, site_ab_ws;
    for (std::size_t ti = 0; ti < n_tiles; ++ti) {
        const std::size_t n0 = ti * kTile;
        const std::size_t n1 = std::min(n_refl, n0 + kTile);
        eval_tile(n0, n1, g_ws, stk_ws, site_ab_ws);
    }
}

nb::dict compute_factored_stack_sf_batch(
    const NbArray2DConst<double>& hkl_mat_arr,
    const NbArray1DConst<double>& s2_vals_arr,
    const NbArray2DConst<double>& q_cart_arr,
    const NbArray2DConst<double>& all_orbits_arr,
    const NbArray1DConst<std::int64_t>& site_orbit_offs_arr,
    const NbArray1DConst<std::int8_t>& site_is_aniso_arr,
    const NbArray1DConst<double>& site_beq_arr,
    const NbArray2DConst<double>& all_u_stack_arr,
    const NbArray2DConst<double>& site_f_re_arr,
    const NbArray2DConst<double>& site_f_im_arr,
    const NbArray1DConst<std::int32_t>& site_group_arr,
    const NbArray2DConst<double>& stack_xyz_arr,
    const NbArray1DConst<std::int32_t>& stack_group_arr,
    std::size_t n_groups,
    double flack,
    bool merge_friedel,
    int ignore_friedel_mode,
    bool compute_grad = false,
    std::optional<NbArray2DConst<double>> all_rot_stack_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> site_p_xyz_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> site_p_adp_opt = std::nullopt,
    bool compute_u6 = true,
    std::optional<NbArray2DConst<double>> in_base_cache_opt = std::nullopt,
    bool return_base_cache = false,
    std::optional<NbArray2DConst<double>> in_stack_cache_opt = std::nullopt,
    bool return_stack_cache = false,
    bool compute_site_grad = true
) {
    const std::size_t n_refl = hkl_mat_arr.shape(0);
    const std::size_t n_sites = site_is_aniso_arr.shape(0);
    const std::size_t m_tot = all_orbits_arr.shape(0);
    const std::size_t n_stacks = stack_xyz_arr.shape(0);

    if (hkl_mat_arr.shape(1) != 3 || s2_vals_arr.shape(0) != n_refl ||
        q_cart_arr.shape(0) != n_refl || q_cart_arr.shape(1) != 3 ||
        site_orbit_offs_arr.shape(0) != n_sites + 1 ||
        site_beq_arr.shape(0) != n_sites ||
        site_f_re_arr.shape(0) != n_sites || site_f_re_arr.shape(1) != n_refl ||
        site_f_im_arr.shape(0) != n_sites || site_f_im_arr.shape(1) != n_refl ||
        site_group_arr.shape(0) != n_sites ||
        stack_xyz_arr.shape(1) != 3 ||
        stack_group_arr.shape(0) != n_stacks ||
        (m_tot > 0 && (all_orbits_arr.shape(1) != 3 || all_u_stack_arr.shape(0) != m_tot || all_u_stack_arr.shape(1) != 9))) {
        throw std::invalid_argument("compute_factored_stack_sf_batch array shape mismatch");
    }

    auto A01_arr = make_numpy_1d<double>(n_refl);
    auto A11_arr = make_numpy_1d<double>(n_refl);
    auto B01_arr = make_numpy_1d<double>(n_refl);
    auto B11_arr = make_numpy_1d<double>(n_refl);
    auto F_real_arr = make_numpy_1d<double>(n_refl);
    auto F_imag_arr = make_numpy_1d<double>(n_refl);
    auto F2_arr = make_numpy_1d<double>(n_refl);
    auto F2_plus_arr = make_numpy_1d<double>(n_refl);
    auto F2_minus_arr = make_numpy_1d<double>(n_refl);
    auto F2_merged_arr = make_numpy_1d<double>(n_refl);
    auto Q1_arr = make_numpy_1d<double>(n_refl);
    auto Q2_arr = make_numpy_1d<double>(n_refl);
    auto phase_arr = make_numpy_1d<double>(n_refl);
    const bool has_flack = !std::isnan(flack);
    auto F2_flack_arr = has_flack ? make_numpy_1d<double>(n_refl) : make_numpy_1d<double>(0);

    const bool need_site_grad = compute_grad && compute_site_grad;
    bool any_aniso_u6 = false;
    if (need_site_grad && compute_u6) {
        const std::int8_t* ia_chk = site_is_aniso_arr.data();
        for (std::size_t s = 0; s < n_sites; ++s) {
            if (ia_chk[s] != 0) {
                any_aniso_u6 = true;
                break;
            }
        }
    }
    auto A_sites_arr = need_site_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto B_sites_arr = need_site_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto dF2_dxyz_arr = need_site_grad ? make_numpy_3d<double>(n_sites, 3, n_refl) : make_numpy_3d<double>(0, 0, 0);
    auto dF2_dbeq_arr = need_site_grad ? make_numpy_2d<double>(n_sites, n_refl) : make_numpy_2d<double>(0, 0);
    auto dF2_du6_arr = any_aniso_u6 ? make_numpy_3d<double>(n_sites, 6, n_refl) : make_numpy_3d<double>(0, 0, 0);
    auto dF2_dflack_arr = compute_grad ? make_numpy_1d<double>(n_refl) : make_numpy_1d<double>(0);
    auto dF2_dstack_arr = compute_grad ? make_numpy_3d<double>(n_stacks, 3, n_refl) : make_numpy_3d<double>(0, 0, 0);

    const bool has_in_base_cache = in_base_cache_opt.has_value() && (!compute_grad || !compute_site_grad);
    const std::size_t base_cache_rows = 4 * std::max<std::size_t>(1, n_groups) + 4;
    if (in_base_cache_opt.has_value() &&
        (in_base_cache_opt->shape(0) != base_cache_rows || in_base_cache_opt->shape(1) != n_refl)) {
        throw std::invalid_argument("compute_factored_stack_sf_batch in_base_cache shape mismatch");
    }
    const bool need_out_base_cache = return_base_cache && !has_in_base_cache;
    auto base_cache_arr = need_out_base_cache
        ? make_numpy_2d<double>(base_cache_rows, n_refl)
        : make_numpy_2d<double>(0, 0);

    const bool has_in_stack_cache = in_stack_cache_opt.has_value() && (!compute_grad || !compute_site_grad);
    const std::size_t stack_cache_rows = 2 * std::max<std::size_t>(1, n_groups) + 2 * n_stacks;
    if (in_stack_cache_opt.has_value() &&
        (in_stack_cache_opt->shape(0) != stack_cache_rows || in_stack_cache_opt->shape(1) != n_refl)) {
        throw std::invalid_argument("compute_factored_stack_sf_batch in_stack_cache shape mismatch");
    }
    const bool need_out_stack_cache = return_stack_cache && !has_in_stack_cache;
    auto stack_cache_arr = need_out_stack_cache
        ? make_numpy_2d<double>(stack_cache_rows, n_refl)
        : make_numpy_2d<double>(0, 0);

    if (n_refl > 0) {
        const bool ignore_friedel = (ignore_friedel_mode < 0) ? merge_friedel : (ignore_friedel_mode != 0);
        const double* rot_st = (compute_grad && all_rot_stack_opt) ? all_rot_stack_opt->data() : nullptr;
        const double* p_xyz = (compute_grad && site_p_xyz_opt) ? site_p_xyz_opt->data() : nullptr;
        const double* p_adp = (compute_grad && site_p_adp_opt) ? site_p_adp_opt->data() : nullptr;
        const double* in_bc_ptr = has_in_base_cache ? in_base_cache_opt->data() : nullptr;
        double* out_bc_ptr = need_out_base_cache ? base_cache_arr.data() : nullptr;
        const double* in_sc_ptr = has_in_stack_cache ? in_stack_cache_opt->data() : nullptr;
        double* out_sc_ptr = need_out_stack_cache ? stack_cache_arr.data() : nullptr;
        nb::gil_scoped_release release;
        compute_factored_stack_sf_impl(
            n_refl, n_sites, m_tot, n_groups, n_stacks,
            hkl_mat_arr.data(), s2_vals_arr.data(), q_cart_arr.data(),
            all_orbits_arr.data(), site_orbit_offs_arr.data(), site_is_aniso_arr.data(),
            site_beq_arr.data(), all_u_stack_arr.data(), site_f_re_arr.data(), site_f_im_arr.data(),
            site_group_arr.data(), stack_xyz_arr.data(), stack_group_arr.data(),
            flack, has_flack, ignore_friedel, compute_grad, rot_st, p_xyz, p_adp,
            A01_arr.data(), A11_arr.data(), B01_arr.data(), B11_arr.data(),
            F_real_arr.data(), F_imag_arr.data(), F2_arr.data(), F2_plus_arr.data(),
            F2_minus_arr.data(), F2_merged_arr.data(), has_flack ? F2_flack_arr.data() : nullptr,
            Q1_arr.data(), Q2_arr.data(), phase_arr.data(),
            compute_grad ? A_sites_arr.data() : nullptr,
            compute_grad ? B_sites_arr.data() : nullptr,
            compute_grad ? dF2_dxyz_arr.data() : nullptr,
            compute_grad ? dF2_dbeq_arr.data() : nullptr,
            any_aniso_u6 ? dF2_du6_arr.data() : nullptr,
            compute_grad ? dF2_dflack_arr.data() : nullptr,
            compute_grad ? dF2_dstack_arr.data() : nullptr,
            true,
            in_bc_ptr,
            out_bc_ptr,
            in_sc_ptr,
            out_sc_ptr,
            compute_site_grad);
    }

    nb::dict out;
    out["A01"] = A01_arr;
    out["A11"] = A11_arr;
    out["B01"] = B01_arr;
    out["B11"] = B11_arr;
    out["F_real"] = F_real_arr;
    out["F_imag"] = F_imag_arr;
    out["F2"] = F2_arr;
    out["F2_plus"] = F2_plus_arr;
    out["F2_minus"] = F2_minus_arr;
    out["F2_merged"] = F2_merged_arr;
    out["F2_flack"] = has_flack ? nb::cast(F2_flack_arr) : nb::none();
    out["Q1"] = Q1_arr;
    out["Q2"] = Q2_arr;
    out["phase_angles"] = phase_arr;
    if (need_out_base_cache) {
        out["base_cache"] = base_cache_arr;
    }
    if (need_out_stack_cache) {
        out["stack_cache"] = stack_cache_arr;
    }
    if (compute_grad) {
        out["A_sites"] = A_sites_arr;
        out["B_sites"] = B_sites_arr;
        out["dF2_dxyz"] = dF2_dxyz_arr;
        out["dF2_dbeq"] = dF2_dbeq_arr;
        out["dF2_du6"] = dF2_du6_arr;
        out["dF2_dflack"] = dF2_dflack_arr;
        out["dF2_dstack"] = dF2_dstack_arr;
    }
    return out;
}

}  // namespace

void batch_pb_synthesize_impl(
    const double* x_eval,
    std::size_t n_x,
    const double* th2_src,
    const double* th2_off,
    const double* weights,
    const std::int64_t* i_lo_p,
    const std::int64_t* i_hi_p,
    const std::int64_t* lo_row_p,
    const std::int64_t* hi_row_p,
    const double* t_p,
    const double* prof_mat,
    std::size_t n_lines,
    std::size_t n_ent,
    std::size_t m_cols,
    double u0,
    double u_max,
    double inv_dx,
    double* y_calc,
    bool allow_omp
) {
    if (n_lines == 0 || n_x == 0 || m_cols == 0 || n_ent == 0) return;

    const std::int64_t m_last = static_cast<std::int64_t>(m_cols) - 1;
    const double m_last_d = static_cast<double>(m_last);
    const std::int64_t nx_i = static_cast<std::int64_t>(n_x);
    const std::int64_t nent_i = static_cast<std::int64_t>(n_ent);

    std::size_t total_span = 0;
    for (std::size_t r = 0; r < n_lines; ++r) {
        if (i_hi_p[r] > i_lo_p[r]) {
            total_span += static_cast<std::size_t>(i_hi_p[r] - i_lo_p[r]);
        }
    }

    std::vector<std::int64_t> row_nz_lo(n_ent, static_cast<std::int64_t>(m_cols));
    std::vector<std::int64_t> row_nz_hi(n_ent, 0);
#ifdef _OPENMP
#pragma omp parallel for if (allow_omp && n_ent * m_cols >= 65536) schedule(static)
#endif
    for (std::ptrdiff_t e_i = 0; e_i < static_cast<std::ptrdiff_t>(n_ent); ++e_i) {
        const std::size_t e = static_cast<std::size_t>(e_i);
        const double* prow = prof_mat + e * m_cols;
        std::int64_t lo_c = 0;
        const std::int64_t mc_i = static_cast<std::int64_t>(m_cols);
        while (lo_c < mc_i && prow[lo_c] == 0.0) ++lo_c;
        std::int64_t hi_c = mc_i;
        while (hi_c > lo_c && prow[hi_c - 1] == 0.0) --hi_c;
        row_nz_lo[e] = lo_c;
        row_nz_hi[e] = hi_c;
    }

    bool is_unif_x = (n_x >= 2);
    const double x0_e = (n_x > 0) ? x_eval[0] : 0.0;
    double dx_e = (n_x >= 2) ? ((x_eval[n_x - 1] - x0_e) / static_cast<double>(n_x - 1)) : 0.0;
    if (is_unif_x) {
        if (dx_e <= 0.0) {
            is_unif_x = false;
        } else {
            const double tol = 1e-9 * dx_e + 1e-12;
            for (std::size_t i = 1; i + 1 < n_x; ++i) {
                const double err = std::abs((x_eval[i] - x0_e) - static_cast<double>(i) * dx_e);
                if (err > tol) {
                    is_unif_x = false;
                    break;
                }
            }
        }
    }
    const double dpos_u = is_unif_x ? (dx_e * inv_dx) : 0.0;

    auto synth_point = [&](double xv, double off, double th2,
                           const double* p_lo, const double* p_hi,
                           bool has_blend, double one_m_t, double t) noexcept -> double {
        const double u_rel = (xv - off) - th2;
        if (u_rel < u0 || u_rel > u_max) return 0.0;
        const double pos = (u_rel - u0) * inv_dx;
        if (pos <= 0.0) {
            return has_blend ? (one_m_t * p_lo[0] + t * p_hi[0]) : p_lo[0];
        }
        if (pos >= m_last_d) {
            return has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
        }
        const std::int64_t idx = static_cast<std::int64_t>(pos);
        if (idx >= m_last) {
            return has_blend ? (one_m_t * p_lo[m_last] + t * p_hi[m_last]) : p_lo[m_last];
        }
        const double frac = pos - static_cast<double>(idx);
        const double v_lo = p_lo[idx] * (1.0 - frac) + p_lo[idx + 1] * frac;
        if (has_blend) {
            const double v_hi = p_hi[idx] * (1.0 - frac) + p_hi[idx + 1] * frac;
            return one_m_t * v_lo + t * v_hi;
        }
        return v_lo;
    };

    auto synth_line = [&](std::size_t r, double* y_dst) {
        const double w = weights[r];
        if (w == 0.0) return;
        const std::int64_t r_lo = lo_row_p[r];
        const std::int64_t r_hi = hi_row_p[r];
        if (r_lo < 0 || r_lo >= nent_i || r_hi < 0 || r_hi >= nent_i) return;
        const double t = t_p[r];
        const double one_m_t = 1.0 - t;
        const bool has_blend = (t != 0.0);
        const std::int64_t nz_l = has_blend ? std::min(row_nz_lo[static_cast<std::size_t>(r_lo)], row_nz_lo[static_cast<std::size_t>(r_hi)]) : row_nz_lo[static_cast<std::size_t>(r_lo)];
        const std::int64_t nz_h = has_blend ? std::max(row_nz_hi[static_cast<std::size_t>(r_lo)], row_nz_hi[static_cast<std::size_t>(r_hi)]) : row_nz_hi[static_cast<std::size_t>(r_lo)];
        if (nz_l >= nz_h) return;
        const double* p_lo = prof_mat + static_cast<std::size_t>(r_lo) * m_cols;
        const double* p_hi = prof_mat + static_cast<std::size_t>(r_hi) * m_cols;
        const double th2 = th2_src[r];
        const double off = th2_off[r];
        std::int64_t ilo = std::max<std::int64_t>(0, i_lo_p[r]);
        std::int64_t ihi = std::min<std::int64_t>(nx_i, i_hi_p[r]);
        if (ilo >= ihi) return;
        if (is_unif_x) {
            const double pos_u_lo = ((x0_e - off) - th2 - u0) * inv_dx;
            const double inv_dpos = 1.0 / dpos_u;
            // Effective nonzero pos span is [max(0, nz_l - 1), min(m_last_d, nz_h)]
            const double act_lo = (nz_l >= 2) ? static_cast<double>(nz_l - 1) : 0.0;
            const double act_hi = (nz_h < static_cast<std::int64_t>(m_cols)) ? static_cast<double>(nz_h) : m_last_d;
            const std::int64_t j_lo = std::max(ilo, static_cast<std::int64_t>(std::floor((act_lo - pos_u_lo) * inv_dpos)));
            const std::int64_t j_hi = std::min(ihi, static_cast<std::int64_t>(std::ceil((act_hi - pos_u_lo) * inv_dpos)) + 1);
            if (j_lo >= j_hi) return;
            const std::int64_t int_lo = std::max(j_lo, static_cast<std::int64_t>(std::ceil((std::max(1e-7, act_lo) - pos_u_lo) * inv_dpos)));
            const std::int64_t int_hi = std::min(j_hi, static_cast<std::int64_t>(std::floor((std::min(m_last_d - 1e-7, act_hi) - pos_u_lo) * inv_dpos)));
            for (std::int64_t i = j_lo; i < std::min(int_lo, j_hi); ++i) {
                y_dst[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
            }
            if (int_hi > int_lo) {
                const std::int64_t n_int = int_hi - int_lo;
                const std::int64_t k_step = std::llround(dpos_u);
                const double pos0 = (((x_eval[int_lo] - off) - th2) - u0) * inv_dx;
                const std::int64_t idx0 = static_cast<std::int64_t>(pos0);
                const double fr0 = pos0 - static_cast<double>(idx0);
                const double x_tol_pos = (1e-9 * dx_e + 1e-12) * inv_dx;
                if (k_step >= 1
                    && idx0 >= 0
                    && idx0 + (n_int - 1) * k_step < m_last
                    && n_int <= std::numeric_limits<std::int32_t>::max()
                    && (idx0 + (n_int - 1) * k_step) <= std::numeric_limits<std::int32_t>::max()
                    && (2.0 * x_tol_pos + std::abs(dpos_u - static_cast<double>(k_step)) * static_cast<double>(n_int)) <= 5e-7
                    && fr0 >= 1e-6
                    && fr0 <= 1.0 - 1e-6) {
                    const std::int32_t n_i32 = static_cast<std::int32_t>(n_int);
                    const std::int32_t idx0_32 = static_cast<std::int32_t>(idx0);
                    const std::int32_t k_step_32 = static_cast<std::int32_t>(k_step);
                    const double* __restrict__ x_int = x_eval + int_lo;
                    double* __restrict__ y_int = y_dst + int_lo;
                    const double* __restrict__ pl = p_lo + idx0;
                    if (!has_blend) {
                        if (k_step == 1) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::int32_t q = 0; q < n_i32; ++q) {
                                const double pos = (((x_int[q] - off) - th2) - u0) * inv_dx;
                                const double fr = pos - static_cast<double>(idx0_32 + q);
                                y_int[q] += w * (pl[q] * (1.0 - fr) + pl[q + 1] * fr);
                            }
                        } else {
                            for (std::int32_t q = 0; q < n_i32; ++q) {
                                const double pos = (((x_int[q] - off) - th2) - u0) * inv_dx;
                                const std::int32_t off_q = q * k_step_32;
                                const double fr = pos - static_cast<double>(idx0_32 + off_q);
                                y_int[q] += w * (pl[off_q] * (1.0 - fr) + pl[off_q + 1] * fr);
                            }
                        }
                    } else {
                        const double* __restrict__ ph = p_hi + idx0;
                        if (k_step == 1) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                            for (std::int32_t q = 0; q < n_i32; ++q) {
                                const double pos = (((x_int[q] - off) - th2) - u0) * inv_dx;
                                const double fr = pos - static_cast<double>(idx0_32 + q);
                                const double v_lo = pl[q] * (1.0 - fr) + pl[q + 1] * fr;
                                const double v_hi = ph[q] * (1.0 - fr) + ph[q + 1] * fr;
                                y_int[q] += w * (one_m_t * v_lo + t * v_hi);
                            }
                        } else {
                            for (std::int32_t q = 0; q < n_i32; ++q) {
                                const double pos = (((x_int[q] - off) - th2) - u0) * inv_dx;
                                const std::int32_t off_q = q * k_step_32;
                                const double fr = pos - static_cast<double>(idx0_32 + off_q);
                                const double v_lo = pl[off_q] * (1.0 - fr) + pl[off_q + 1] * fr;
                                const double v_hi = ph[off_q] * (1.0 - fr) + ph[off_q + 1] * fr;
                                y_int[q] += w * (one_m_t * v_lo + t * v_hi);
                            }
                        }
                    }
                } else {
                    for (std::int64_t i = int_lo; i < int_hi; ++i) {
                        const double pos = (((x_eval[i] - off) - th2) - u0) * inv_dx;
                        const std::int64_t idx = static_cast<std::int64_t>(pos);
                        const double fr = pos - static_cast<double>(idx);
                        const double v_lo = p_lo[idx] * (1.0 - fr) + p_lo[idx + 1] * fr;
                        const double val = has_blend ? (one_m_t * v_lo + t * (p_hi[idx] * (1.0 - fr) + p_hi[idx + 1] * fr)) : v_lo;
                        y_dst[i] += w * val;
                    }
                }
            }
            for (std::int64_t i = std::max(int_hi, int_lo); i < j_hi; ++i) {
                y_dst[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
            }
            return;
        }
        for (std::int64_t i = ilo; i < ihi; ++i) {
            y_dst[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
        }
    };

#ifdef _OPENMP
    const int nthreads = allow_omp ? clamp_threads() : 1;
    if (allow_omp && n_lines >= 16 && total_span >= 2048 && nthreads > 1) {
        struct PbLineSpan {
            std::int64_t j_lo = 0;
            std::int64_t j_hi = 0;
            std::int64_t int_lo = 0;
            std::int64_t int_hi = 0;
            std::int32_t idx0_32 = 0;
            std::int32_t k_step_32 = 0;
            std::uint8_t mode = 0;  // 0=skip, 1=unif fast k_step, 2=unif generic, 3=non-unif
        };
        std::vector<PbLineSpan> spans(n_lines);
        const double inv_dpos = is_unif_x ? (1.0 / dpos_u) : 0.0;
        const double x_tol_pos = is_unif_x ? ((1e-9 * dx_e + 1e-12) * inv_dx) : 0.0;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_lines >= 1024)
        for (std::ptrdiff_t r_p = 0; r_p < static_cast<std::ptrdiff_t>(n_lines); ++r_p) {
            const std::size_t r = static_cast<std::size_t>(r_p);
            const double w = weights[r];
            if (w == 0.0) continue;
            const std::int64_t r_lo = lo_row_p[r];
            const std::int64_t r_hi = hi_row_p[r];
            if (r_lo < 0 || r_lo >= nent_i || r_hi < 0 || r_hi >= nent_i) continue;
            const bool has_blend = (t_p[r] != 0.0);
            const std::int64_t nz_l = has_blend ? std::min(row_nz_lo[static_cast<std::size_t>(r_lo)], row_nz_lo[static_cast<std::size_t>(r_hi)]) : row_nz_lo[static_cast<std::size_t>(r_lo)];
            const std::int64_t nz_h = has_blend ? std::max(row_nz_hi[static_cast<std::size_t>(r_lo)], row_nz_hi[static_cast<std::size_t>(r_hi)]) : row_nz_hi[static_cast<std::size_t>(r_lo)];
            if (nz_l >= nz_h) continue;
            const std::int64_t ilo = std::max<std::int64_t>(0, i_lo_p[r]);
            const std::int64_t ihi = std::min<std::int64_t>(nx_i, i_hi_p[r]);
            if (ilo >= ihi) continue;
            PbLineSpan& sp = spans[r];
            if (is_unif_x) {
                const double th2 = th2_src[r];
                const double off = th2_off[r];
                const double pos_u_lo = ((x0_e - off) - th2 - u0) * inv_dx;
                const double act_lo = (nz_l >= 2) ? static_cast<double>(nz_l - 1) : 0.0;
                const double act_hi = (nz_h < static_cast<std::int64_t>(m_cols)) ? static_cast<double>(nz_h) : m_last_d;
                const std::int64_t j_lo = std::max(ilo, static_cast<std::int64_t>(std::floor((act_lo - pos_u_lo) * inv_dpos)));
                const std::int64_t j_hi = std::min(ihi, static_cast<std::int64_t>(std::ceil((act_hi - pos_u_lo) * inv_dpos)) + 1);
                if (j_lo >= j_hi) continue;
                const std::int64_t int_lo = std::max(j_lo, static_cast<std::int64_t>(std::ceil((std::max(1e-7, act_lo) - pos_u_lo) * inv_dpos)));
                const std::int64_t int_hi = std::min(j_hi, static_cast<std::int64_t>(std::floor((std::min(m_last_d - 1e-7, act_hi) - pos_u_lo) * inv_dpos)));
                sp.j_lo = j_lo;
                sp.j_hi = j_hi;
                sp.int_lo = int_lo;
                sp.int_hi = int_hi;
                if (int_hi > int_lo) {
                    const std::int64_t n_int = int_hi - int_lo;
                    const std::int64_t k_step = std::llround(dpos_u);
                    const double pos0 = (((x_eval[int_lo] - off) - th2) - u0) * inv_dx;
                    const std::int64_t idx0 = static_cast<std::int64_t>(pos0);
                    const double fr0 = pos0 - static_cast<double>(idx0);
                    if (k_step >= 1
                        && idx0 >= 0
                        && idx0 + (n_int - 1) * k_step < m_last
                        && n_int <= std::numeric_limits<std::int32_t>::max()
                        && (idx0 + (n_int - 1) * k_step) <= std::numeric_limits<std::int32_t>::max()
                        && (2.0 * x_tol_pos + std::abs(dpos_u - static_cast<double>(k_step)) * static_cast<double>(n_int)) <= 5e-7
                        && fr0 >= 1e-6
                        && fr0 <= 1.0 - 1e-6) {
                        sp.idx0_32 = static_cast<std::int32_t>(idx0);
                        sp.k_step_32 = static_cast<std::int32_t>(k_step);
                        sp.mode = 1;
                    } else {
                        sp.mode = 2;
                    }
                } else {
                    sp.mode = 2;
                }
            } else {
                sp.j_lo = ilo;
                sp.j_hi = ihi;
                sp.mode = 3;
            }
        }

        std::int64_t g_lo = nx_i;
        std::int64_t g_hi = 0;
        for (std::size_t r = 0; r < n_lines; ++r) {
            const PbLineSpan& sp = spans[r];
            if (sp.mode == 0) continue;
            if (sp.j_lo < g_lo) g_lo = sp.j_lo;
            if (sp.j_hi > g_hi) g_hi = sp.j_hi;
        }
        if (g_lo >= g_hi) return;

        const std::int64_t g_span = g_hi - g_lo;
        if (g_span >= 32) {
            std::array<std::int64_t, 65> bin_diff{};
            for (std::size_t r = 0; r < n_lines; ++r) {
                const PbLineSpan& sp = spans[r];
                if (sp.mode == 0) continue;
                std::int64_t b0 = ((sp.j_lo - g_lo) * 64) / g_span;
                std::int64_t b1 = ((sp.j_hi - 1 - g_lo) * 64) / g_span + 1;
                b0 = std::clamp<std::int64_t>(b0, 0, 63);
                b1 = std::clamp<std::int64_t>(b1, b0 + 1, 64);
                ++bin_diff[static_cast<std::size_t>(b0)];
                --bin_diff[static_cast<std::size_t>(b1)];
            }
            std::array<std::int64_t, 64> bin_work{};
            std::array<std::int64_t, 65> cum_work{};
            std::int64_t cur_act = 0;
            for (int b = 0; b < 64; ++b) {
                cur_act += bin_diff[static_cast<std::size_t>(b)];
                bin_work[static_cast<std::size_t>(b)] = cur_act;
                cum_work[static_cast<std::size_t>(b + 1)] = cum_work[static_cast<std::size_t>(b)] + cur_act;
            }
            const std::int64_t total_work = cum_work[64];
            if (total_work > 0) {
                std::vector<std::int64_t> t_lo_arr(static_cast<std::size_t>(nthreads), g_hi);
                std::vector<std::int64_t> t_hi_arr(static_cast<std::size_t>(nthreads), g_hi);
                t_lo_arr[0] = g_lo;
                for (int t = 1; t < nthreads; ++t) {
                    const std::int64_t target = (total_work * static_cast<std::int64_t>(t)) / static_cast<std::int64_t>(nthreads);
                    int b = 0;
                    while (b < 63 && cum_work[static_cast<std::size_t>(b + 1)] < target) ++b;
                    const std::int64_t bw = bin_work[static_cast<std::size_t>(b)];
                    const std::int64_t b_x0 = g_lo + (static_cast<std::int64_t>(b) * g_span) / 64;
                    const std::int64_t b_x1 = g_lo + (static_cast<std::int64_t>(b + 1) * g_span) / 64;
                    std::int64_t split_x = b_x0;
                    if (bw > 0) {
                        const std::int64_t rem = target - cum_work[static_cast<std::size_t>(b)];
                        split_x = b_x0 + ((b_x1 - b_x0) * rem) / bw;
                    }
                    std::int64_t aligned_x = (split_x + 4) & ~std::int64_t{7};
                    aligned_x = std::clamp(aligned_x, t_lo_arr[static_cast<std::size_t>(t - 1)], g_hi);
                    t_lo_arr[static_cast<std::size_t>(t)] = aligned_x;
                    t_hi_arr[static_cast<std::size_t>(t - 1)] = aligned_x;
                }
                t_hi_arr[static_cast<std::size_t>(nthreads - 1)] = g_hi;

                std::exception_ptr omp_exc;
                std::mutex omp_exc_mtx;
#pragma omp parallel num_threads(nthreads)
                {
                    const int tid = omp_get_thread_num();
                    const std::int64_t t_lo = t_lo_arr[static_cast<std::size_t>(tid)];
                    const std::int64_t t_hi = t_hi_arr[static_cast<std::size_t>(tid)];
                    if (t_lo < t_hi) {
                        try {
                            for (std::size_t r = 0; r < n_lines; ++r) {
                                const PbLineSpan& sp = spans[r];
                                if (sp.mode == 0 || sp.j_hi <= t_lo || sp.j_lo >= t_hi) continue;
                                const double w = weights[r];
                                const std::int64_t r_lo = lo_row_p[r];
                                const std::int64_t r_hi = hi_row_p[r];
                                const double t = t_p[r];
                                const double one_m_t = 1.0 - t;
                                const bool has_blend = (t != 0.0);
                                const double* p_lo = prof_mat + static_cast<std::size_t>(r_lo) * m_cols;
                                const double* p_hi = prof_mat + static_cast<std::size_t>(r_hi) * m_cols;
                                const double th2 = th2_src[r];
                                const double off = th2_off[r];
                                const std::int64_t c_lo = std::max(sp.j_lo, t_lo);
                                const std::int64_t c_hi = std::min(sp.j_hi, t_hi);
                                if (sp.mode == 1) {
                                    const std::int64_t pre_hi = std::min(sp.int_lo, c_hi);
                                    for (std::int64_t i = c_lo; i < pre_hi; ++i) {
                                        y_calc[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
                                    }
                                    const std::int64_t ci_lo = std::max(sp.int_lo, c_lo);
                                    const std::int64_t ci_hi = std::min(sp.int_hi, c_hi);
                                    if (ci_hi > ci_lo) {
                                        const std::int32_t q_beg = static_cast<std::int32_t>(ci_lo - sp.int_lo);
                                        const std::int32_t n_sub = static_cast<std::int32_t>(ci_hi - ci_lo);
                                        const std::int32_t idx0_32 = sp.idx0_32;
                                        const std::int32_t k_step_32 = sp.k_step_32;
                                        const std::int32_t idx_base = idx0_32 + q_beg * k_step_32;
                                        const double* __restrict__ x_s = x_eval + ci_lo;
                                        double* __restrict__ y_s = y_calc + ci_lo;
                                        const double* __restrict__ pl_s = p_lo + idx_base;
                                        if (!has_blend) {
                                            if (k_step_32 == 1) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                                for (std::int32_t qs = 0; qs < n_sub; ++qs) {
                                                    const double pos = (((x_s[qs] - off) - th2) - u0) * inv_dx;
                                                    const double fr = pos - static_cast<double>(idx_base + qs);
                                                    y_s[qs] += w * (pl_s[qs] * (1.0 - fr) + pl_s[qs + 1] * fr);
                                                }
                                            } else {
                                                for (std::int32_t qs = 0; qs < n_sub; ++qs) {
                                                    const double pos = (((x_s[qs] - off) - th2) - u0) * inv_dx;
                                                    const std::int32_t off_q = qs * k_step_32;
                                                    const double fr = pos - static_cast<double>(idx_base + off_q);
                                                    y_s[qs] += w * (pl_s[off_q] * (1.0 - fr) + pl_s[off_q + 1] * fr);
                                                }
                                            }
                                        } else {
                                            const double* __restrict__ ph_s = p_hi + idx_base;
                                            if (k_step_32 == 1) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                                                for (std::int32_t qs = 0; qs < n_sub; ++qs) {
                                                    const double pos = (((x_s[qs] - off) - th2) - u0) * inv_dx;
                                                    const double fr = pos - static_cast<double>(idx_base + qs);
                                                    const double v_lo = pl_s[qs] * (1.0 - fr) + pl_s[qs + 1] * fr;
                                                    const double v_hi = ph_s[qs] * (1.0 - fr) + ph_s[qs + 1] * fr;
                                                    y_s[qs] += w * (one_m_t * v_lo + t * v_hi);
                                                }
                                            } else {
                                                for (std::int32_t qs = 0; qs < n_sub; ++qs) {
                                                    const double pos = (((x_s[qs] - off) - th2) - u0) * inv_dx;
                                                    const std::int32_t off_q = qs * k_step_32;
                                                    const double fr = pos - static_cast<double>(idx_base + off_q);
                                                    const double v_lo = pl_s[off_q] * (1.0 - fr) + pl_s[off_q + 1] * fr;
                                                    const double v_hi = ph_s[off_q] * (1.0 - fr) + ph_s[off_q + 1] * fr;
                                                    y_s[qs] += w * (one_m_t * v_lo + t * v_hi);
                                                }
                                            }
                                        }
                                    }
                                    const std::int64_t suf_lo = std::max(std::max(sp.int_hi, sp.int_lo), c_lo);
                                    for (std::int64_t i = suf_lo; i < c_hi; ++i) {
                                        y_calc[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
                                    }
                                } else if (sp.mode == 2) {
                                    const std::int64_t pre_hi = std::min(sp.int_lo, c_hi);
                                    for (std::int64_t i = c_lo; i < pre_hi; ++i) {
                                        y_calc[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
                                    }
                                    if (sp.int_hi > sp.int_lo) {
                                        const std::int64_t ci_lo = std::max(sp.int_lo, c_lo);
                                        const std::int64_t ci_hi = std::min(sp.int_hi, c_hi);
                                        for (std::int64_t i = ci_lo; i < ci_hi; ++i) {
                                            const double pos = (((x_eval[i] - off) - th2) - u0) * inv_dx;
                                            const std::int64_t idx = static_cast<std::int64_t>(pos);
                                            const double fr = pos - static_cast<double>(idx);
                                            const double v_lo = p_lo[idx] * (1.0 - fr) + p_lo[idx + 1] * fr;
                                            const double val = has_blend ? (one_m_t * v_lo + t * (p_hi[idx] * (1.0 - fr) + p_hi[idx + 1] * fr)) : v_lo;
                                            y_calc[i] += w * val;
                                        }
                                    }
                                    const std::int64_t suf_lo = std::max(std::max(sp.int_hi, sp.int_lo), c_lo);
                                    for (std::int64_t i = suf_lo; i < c_hi; ++i) {
                                        y_calc[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
                                    }
                                } else {
                                    for (std::int64_t i = c_lo; i < c_hi; ++i) {
                                        y_calc[i] += w * synth_point(x_eval[i], off, th2, p_lo, p_hi, has_blend, one_m_t, t);
                                    }
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(omp_exc_mtx);
                            if (!omp_exc) omp_exc = std::current_exception();
                        }
                    }
                }
                if (omp_exc) std::rethrow_exception(omp_exc);
                return;
            }
        }
    }
#else
    (void)allow_omp;
#endif
    for (std::size_t r = 0; r < n_lines; ++r) {
        synth_line(r, y_calc);
    }
}

void synthesize_phase_unbuffered_impl(
    const UnbufferedInputs& in,
    double* y_calc,
    bool allow_omp
) {
    if (in.n_r == 0 || in.n_x == 0 || in.k_em == 0) return;

    bool is_unif = false;
    double x0_g = 0.0, inv_dx = 0.0;
    grid_uniform_params(in.x_eval, in.n_x, is_unif, x0_g, inv_dx);

#ifdef _OPENMP
    const int nthreads = allow_omp ? clamp_threads() : 1;
    if (allow_omp && in.n_r >= 2 && nthreads > 1) {
        constexpr std::size_t kChunkR = 64;
        const std::size_t c_cap = std::min(kChunkR, in.n_r);
        std::vector<std::int64_t> chunk_ilo(c_cap, 0);
        std::vector<std::int64_t> chunk_ihi(c_cap, 0);
        std::vector<std::vector<double>> chunk_bufs(c_cap);
        std::exception_ptr omp_exc;
        std::mutex omp_exc_mtx;
#pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
            const std::size_t t_lo = (in.n_x * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
            const std::size_t t_hi = (in.n_x * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads);
            for (std::size_t b0 = 0; b0 < in.n_r; b0 += kChunkR) {
                const std::size_t b_cnt = std::min(kChunkR, in.n_r - b0);
#pragma omp for schedule(dynamic, 1)
                for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(b_cnt); ++bi) {
                    try {
                        const std::size_t bu = static_cast<std::size_t>(bi);
                        chunk_ilo[bu] = 0;
                        chunk_ihi[bu] = 0;
                        chunk_bufs[bu].clear();
                        synthesize_single_reflection_lines(
                            b0 + bu, in, is_unif, x0_g, inv_dx,
                            chunk_ilo[bu], chunk_ihi[bu], chunk_bufs[bu], false, nullptr);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(omp_exc_mtx);
                        if (!omp_exc) omp_exc = std::current_exception();
                    }
                }
                if (!omp_exc && t_hi > t_lo) {
                    for (std::size_t bu = 0; bu < b_cnt; ++bu) {
                        const std::vector<double>& rb = chunk_bufs[bu];
                        if (rb.empty()) continue;
                        const std::int64_t ilo = chunk_ilo[bu];
                        const std::int64_t ihi = chunk_ihi[bu];
                        if (ihi <= ilo) continue;
                        const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(ilo));
                        const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(ihi));
                        if (ov_hi > ov_lo) {
                            const std::size_t src_off = ov_lo - static_cast<std::size_t>(ilo);
                            const std::size_t len = ov_hi - ov_lo;
                            double* dst = y_calc + ov_lo;
                            const double* src = rb.data() + src_off;
                            for (std::size_t q = 0; q < len; ++q) {
                                dst[q] += src[q];
                            }
                        }
                    }
                }
#pragma omp barrier
                if (omp_exc) break;
            }
        }
        if (omp_exc) std::rethrow_exception(omp_exc);
        return;
    }
#else
    (void)allow_omp;
#endif
    std::int64_t r_ilo = 0, r_ihi = 0;
    std::vector<double> r_buf;
    for (std::size_t b = 0; b < in.n_r; ++b) {
        r_ilo = 0;
        r_ihi = 0;
        r_buf.clear();
        synthesize_single_reflection_lines(b, in, is_unif, x0_g, inv_dx, r_ilo, r_ihi, r_buf, false, nullptr);
        if (!r_buf.empty() && r_ihi > r_ilo) {
            const std::size_t n_loc = static_cast<std::size_t>(r_ihi - r_ilo);
            double* dst = y_calc + static_cast<std::size_t>(r_ilo);
            for (std::size_t q = 0; q < n_loc; ++q) {
                dst[q] += r_buf[q];
            }
        }
    }
}

void synthesize_phase_group_unbuffered_impl(
    const UnbufferedInputs& rep_in,
    const std::size_t* eval_indices,
    std::size_t n_group_evals,
    const double* ev_intensities,
    std::size_t n_r,
    double* eval_bufs,
    std::size_t n_x,
    bool allow_omp
) {
    if (n_group_evals == 0 || n_r == 0 || n_x == 0) return;
    if (n_group_evals == 1) {
        UnbufferedInputs in_e = rep_in;
        const std::size_t e = eval_indices[0];
        in_e.intensities = ev_intensities + e * n_r;
        synthesize_phase_unbuffered_impl(in_e, eval_bufs + e * n_x, allow_omp);
        return;
    }

    UnbufferedInputs in_unit = rep_in;
    in_unit.intensities = nullptr;

    bool is_unif = false;
    double x0_g = 0.0, inv_dx = 0.0;
    grid_uniform_params(in_unit.x_eval, in_unit.n_x, is_unif, x0_g, inv_dx);

#ifdef _OPENMP
    const int nthreads = allow_omp ? clamp_threads() : 1;
    if (allow_omp && nthreads > 1 && n_r >= 2 && (n_r * in_unit.k_em >= 4 || n_x >= 4096)) {
        constexpr std::size_t kChunkR = 64;
        const std::size_t c_cap = std::min(kChunkR, n_r);
        std::vector<std::int64_t> chunk_ilo(c_cap, 0);
        std::vector<std::int64_t> chunk_ihi(c_cap, 0);
        std::vector<std::vector<double>> chunk_bufs(c_cap);
        const bool split_by_g = (n_group_evals >= static_cast<std::size_t>(nthreads));
        std::exception_ptr omp_exc;
        std::mutex omp_exc_mtx;
#pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
            const std::size_t g_lo = split_by_g
                ? ((n_group_evals * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads))
                : 0;
            const std::size_t g_hi = split_by_g
                ? ((n_group_evals * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads))
                : n_group_evals;
            const std::size_t t_lo = split_by_g
                ? 0
                : ((n_x * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads));
            const std::size_t t_hi = split_by_g
                ? n_x
                : ((n_x * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads));
            for (std::size_t b0 = 0; b0 < n_r; b0 += kChunkR) {
                const std::size_t b_cnt = std::min(kChunkR, n_r - b0);
#pragma omp for schedule(dynamic, 1)
                for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(b_cnt); ++bi) {
                    try {
                        const std::size_t bu = static_cast<std::size_t>(bi);
                        const std::size_t b = b0 + bu;
                        chunk_ilo[bu] = 0;
                        chunk_ihi[bu] = 0;
                        chunk_bufs[bu].clear();
                        bool any_nz = false;
                        for (std::size_t gi = 0; gi < n_group_evals; ++gi) {
                            if (ev_intensities[eval_indices[gi] * n_r + b] != 0.0) {
                                any_nz = true;
                                break;
                            }
                        }
                        if (!any_nz) continue;
                        synthesize_single_reflection_lines(
                            b, in_unit, is_unif, x0_g, inv_dx,
                            chunk_ilo[bu], chunk_ihi[bu], chunk_bufs[bu], false, nullptr
                        );
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(omp_exc_mtx);
                        if (!omp_exc) omp_exc = std::current_exception();
                    }
                }
                if (!omp_exc && g_hi > g_lo && t_hi > t_lo) {
                    for (std::size_t bu = 0; bu < b_cnt; ++bu) {
                        const std::vector<double>& rb = chunk_bufs[bu];
                        if (rb.empty()) continue;
                        const std::int64_t ilo = chunk_ilo[bu];
                        const std::int64_t ihi = chunk_ihi[bu];
                        if (ihi <= ilo) continue;
                        const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(ilo));
                        const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(ihi));
                        if (ov_hi <= ov_lo) continue;
                        const std::size_t b = b0 + bu;
                        const std::size_t src_off = ov_lo - static_cast<std::size_t>(ilo);
                        const std::size_t len = ov_hi - ov_lo;
                        const double* src = rb.data() + src_off;
                        for (std::size_t gi = g_lo; gi < g_hi; ++gi) {
                            const std::size_t e_idx = eval_indices[gi];
                            const double inten = ev_intensities[e_idx * n_r + b];
                            if (inten == 0.0) continue;
                            double* dst = eval_bufs + e_idx * n_x + ov_lo;
                            for (std::size_t q = 0; q < len; ++q) {
                                dst[q] += inten * src[q];
                            }
                        }
                    }
                }
#pragma omp barrier
                if (omp_exc) break;
            }
        }
        if (omp_exc) std::rethrow_exception(omp_exc);
        return;
    }
#endif

    std::vector<double> unit_buf;
    for (std::size_t b = 0; b < n_r; ++b) {
        bool any_nz = false;
        for (std::size_t gi = 0; gi < n_group_evals; ++gi) {
            if (ev_intensities[eval_indices[gi] * n_r + b] != 0.0) {
                any_nz = true;
                break;
            }
        }
        if (!any_nz) continue;
        std::int64_t r_ilo = 0, r_ihi = 0;
        unit_buf.clear();
        synthesize_single_reflection_lines(
            b, in_unit, is_unif, x0_g, inv_dx,
            r_ilo, r_ihi, unit_buf, false, nullptr
        );
        if (!unit_buf.empty() && r_ihi > r_ilo) {
            const std::size_t n_loc = static_cast<std::size_t>(r_ihi - r_ilo);
            const std::size_t ilo_u = static_cast<std::size_t>(r_ilo);
            for (std::size_t gi = 0; gi < n_group_evals; ++gi) {
                const double inten = ev_intensities[eval_indices[gi] * n_r + b];
                if (inten == 0.0) continue;
                double* dst = eval_bufs + eval_indices[gi] * n_x + ilo_u;
                for (std::size_t q = 0; q < n_loc; ++q) {
                    dst[q] += inten * unit_buf[q];
                }
            }
        }
    }
}

void synthesize_phase_groups_flat_omp_impl(
    const UnbufferedInputs& base_in,
    const double* ev_th2_0,
    const double* ev_th2_off,
    const double* ev_int,
    const double* ev_pk,
    const double* ev_ldx,
    const std::int8_t* ev_unb,
    const double* ev_em_th,
    const double* ev_em_l,
    const double* ev_em_g,
    const double* ev_pt_p,
    const double* ev_pt_l,
    const double* ev_pt_g,
    const double* ev_op_f64_ptr,
    std::size_t ev_op_f64_stride,
    const double* ev_wppm_params_ptr,
    std::size_t ev_wppm_stride,
    const std::vector<std::vector<std::size_t>>& groups,
    std::size_t n_evals,
    double* eval_bufs,
    const std::int8_t* cell_eval_mask,
    const double* base_th2_plus_off,
    const double* base_pk_steps,
    const double* base_loc_dxs,
    const std::int8_t* base_unb,
    const double* base_spks,
    const std::int64_t* base_sl_ridx,
    const std::int64_t* base_sl_ilo,
    const std::int64_t* base_sl_ihi,
    const double* base_sl_vals,
    const std::int64_t* base_sl_offs,
    std::size_t n_base_slices,
    const std::int64_t* ev_pre_offs_ptr,
    const double* ev_pre_weights_ptr,
    const double* ev_pre_meta_ptr,
    const std::int64_t* ev_pre_spans_ptr
) {
    const std::uint64_t ev_pre_uid_base = (ev_pre_spans_ptr != nullptr && n_evals > 0)
        ? next_prekern_uid(static_cast<std::uint64_t>(n_evals))
        : 0;
    std::vector<std::uint64_t> ev_pre_uids(n_evals, 0);
    if (ev_pre_uid_base != 0) {
        for (std::size_t e = 0; e < n_evals; ++e) {
            const std::int64_t o0 = ev_pre_spans_ptr[e * 4 + 0];
            const std::int64_t o1 = ev_pre_spans_ptr[e * 4 + 1];
            const std::int64_t o2 = ev_pre_spans_ptr[e * 4 + 2];
            const std::int64_t n_pe = ev_pre_spans_ptr[e * 4 + 3];
            if (n_pe < 0) continue;
            std::uint64_t uid_e = ev_pre_uid_base + static_cast<std::uint64_t>(e);
            for (std::size_t ep = 0; ep < e; ++ep) {
                if (ev_pre_spans_ptr[ep * 4 + 0] == o0
                    && ev_pre_spans_ptr[ep * 4 + 1] == o1
                    && ev_pre_spans_ptr[ep * 4 + 2] == o2
                    && ev_pre_spans_ptr[ep * 4 + 3] == n_pe) {
                    uid_e = ev_pre_uids[ep];
                    break;
                }
            }
            ev_pre_uids[e] = uid_e;
        }
    }
    auto set_pre = [&](UnbufferedInputs& u, std::size_t e_idx) {
        if (ev_pre_spans_ptr != nullptr && ev_pre_offs_ptr != nullptr && ev_pre_weights_ptr != nullptr && ev_pre_meta_ptr != nullptr) {
            const std::int64_t n_pe = ev_pre_spans_ptr[e_idx * 4 + 3];
            if (n_pe >= 0) {
                u.pre_kerns.offsets = ev_pre_offs_ptr + ev_pre_spans_ptr[e_idx * 4 + 0];
                u.pre_kerns.weights = ev_pre_weights_ptr + ev_pre_spans_ptr[e_idx * 4 + 1];
                u.pre_kerns.meta = ev_pre_meta_ptr + ev_pre_spans_ptr[e_idx * 4 + 2] * 3;
                u.pre_kerns.n_pre = static_cast<std::size_t>(n_pe);
                u.pre_kerns.uid = ev_pre_uids[e_idx];
            }
        }
    };
    const std::size_t n_groups = groups.size();
    const std::size_t n_r = base_in.n_r;
    const std::size_t n_x = base_in.n_x;
    const std::size_t k_em = base_in.k_em;
    if (n_groups == 0 || n_r == 0 || n_x == 0 || n_evals == 0) return;

    bool is_unif = false;
    double x0_g = 0.0, inv_dx = 0.0;
    grid_uniform_params(base_in.x_eval, n_x, is_unif, x0_g, inv_dx);

    std::vector<std::size_t> cell_evals;
    std::vector<std::vector<std::size_t>> non_cell_groups;
    std::vector<std::int64_t> b_to_sl;
    const bool has_base_sl = (
        cell_eval_mask != nullptr
        && base_th2_plus_off != nullptr
        && base_pk_steps != nullptr
        && base_loc_dxs != nullptr
        && base_unb != nullptr
        && base_spks != nullptr
        && base_sl_ridx != nullptr
        && base_sl_ilo != nullptr
        && base_sl_ihi != nullptr
        && base_sl_vals != nullptr
        && base_sl_offs != nullptr
    );
    if (has_base_sl) {
        for (std::size_t e = 0; e < n_evals; ++e) {
            if (cell_eval_mask[e] != 0) cell_evals.push_back(e);
        }
    }
    bool has_pre_op_b = false;
    if (base_in.op_offs != nullptr && base_in.op_kinds != nullptr && n_r > 0) {
        const std::size_t n_ops_tot_b = static_cast<std::size_t>(base_in.op_offs[n_r]);
        for (std::size_t oi = 0; oi < n_ops_tot_b; ++oi) {
            if (base_in.op_kinds[oi] == static_cast<std::int32_t>(ConvOpKind::PRECOMPUTED_KERNEL)) {
                has_pre_op_b = true;
                break;
            }
        }
    }
    bool cell_has_dyn_pre = false;
    if (has_base_sl && ev_pre_spans_ptr != nullptr) {
        for (std::size_t e : cell_evals) {
            if (ev_pre_spans_ptr[e * 4 + 3] >= 0) {
                cell_has_dyn_pre = true;
                break;
            }
        }
    }
    const bool use_cell_rep = (has_base_sl && cell_evals.size() >= 2 && !has_pre_op_b && !cell_has_dyn_pre);
    if (use_cell_rep) {
        b_to_sl.assign(n_r, -1);
        for (std::size_t si = 0; si < n_base_slices; ++si) {
            const std::int64_t rb = base_sl_ridx[si];
            if (rb >= 0 && static_cast<std::size_t>(rb) < n_r) {
                b_to_sl[static_cast<std::size_t>(rb)] = static_cast<std::int64_t>(si);
            }
        }
        non_cell_groups.reserve(n_groups);
        for (const auto& grp : groups) {
            std::vector<std::size_t> ng;
            for (std::size_t e : grp) {
                if (cell_eval_mask[e] == 0) ng.push_back(e);
            }
            if (!ng.empty()) non_cell_groups.push_back(std::move(ng));
        }
    }
    const auto& active_groups = use_cell_rep ? non_cell_groups : groups;
    const std::size_t n_active_groups = active_groups.size();

#ifdef _OPENMP
    const int nthreads = clamp_threads();
#else
    const int nthreads = 1;
#endif
    const std::size_t tot_tasks = (n_active_groups + (use_cell_rep ? 1 : 0)) * n_r;

#ifdef _OPENMP
    if (nthreads > 1 && tot_tasks >= 2) {
        struct FlatSlotResult {
            std::int64_t ilo = 0;
            std::int64_t ihi = 0;
            std::vector<double> vals;
        };
        struct FlatCellResult {
            int mode = 0; // 0 = empty, 1 = can_rep, 2 = per-eval fallback
            std::size_t rep_e = 0;
            double dth_rep = 0.0;
            double b_spks_v = 0.0;
            double b_tpo = 0.0;
            std::int64_t ilo0 = 0;
            std::int64_t ihi0 = 0;
            std::int64_t off0 = 0;
            bool has_rep = false;
            std::int64_t rep_ilo = 0;
            std::int64_t rep_ihi = 0;
            std::vector<double> rep_vals;
            std::vector<FlatSlotResult> eval_slices;
        };
        const std::size_t slots_per_b = n_active_groups + (use_cell_rep ? 1 : 0);
        const std::size_t est_slices_per_b = std::max<std::size_t>(
            1, n_active_groups + (use_cell_rep ? cell_evals.size() : 0));
        const std::size_t b_chunk = std::min(
            n_r,
            std::max<std::size_t>(1, std::min<std::size_t>(64, 512 / est_slices_per_b))
        );
        std::vector<FlatSlotResult> grp_slots(b_chunk * n_active_groups);
        std::vector<FlatCellResult> cell_slots(use_cell_rep ? b_chunk : 0);
        std::vector<std::vector<std::size_t>> eval_to_groups(n_evals);
        for (std::size_t g_i = 0; g_i < n_active_groups; ++g_i) {
            for (std::size_t e : active_groups[g_i]) {
                eval_to_groups[e].push_back(g_i);
            }
        }
        std::vector<std::int64_t> eval_to_cell_idx(n_evals, -1);
        if (use_cell_rep) {
            for (std::size_t ci = 0; ci < cell_evals.size(); ++ci) {
                eval_to_cell_idx[cell_evals[ci]] = static_cast<std::int64_t>(ci);
            }
        }
        const std::size_t n_tiles_x = (n_evals >= static_cast<std::size_t>(nthreads))
            ? static_cast<std::size_t>(1)
            : static_cast<std::size_t>(nthreads);
        const std::size_t n_red_tasks = n_evals * n_tiles_x;

        std::exception_ptr omp_exc;
        std::mutex omp_exc_mtx;
#pragma omp parallel num_threads(nthreads)
        {
            for (std::size_t b0 = 0; b0 < n_r; b0 += b_chunk) {
                const std::size_t b_cnt = std::min(b_chunk, n_r - b0);
                const std::size_t tot_work = b_cnt * slots_per_b;
#pragma omp for schedule(dynamic, 1)
                for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(tot_work); ++wi) {
                    try {
                        const std::size_t wu = static_cast<std::size_t>(wi);
                        const std::size_t b_idx = wu / slots_per_b;
                        const std::size_t slot_i = wu % slots_per_b;
                        const std::size_t b = b0 + b_idx;

                        if (slot_i < n_active_groups) {
                            FlatSlotResult& out = grp_slots[b_idx * n_active_groups + slot_i];
                            out.ilo = 0;
                            out.ihi = 0;
                            out.vals.clear();
                            const auto& grp = active_groups[slot_i];
                            bool any_nz = false;
                            for (std::size_t e : grp) {
                                if (ev_int[e * n_r + b] != 0.0) {
                                    any_nz = true;
                                    break;
                                }
                            }
                            if (!any_nz) continue;

                            const std::size_t rep = grp[0];
                            UnbufferedInputs in_unit = base_in;
                            in_unit.th2_0 = ev_th2_0 + rep * n_r;
                            in_unit.th2_off = ev_th2_off + rep * n_r;
                            in_unit.intensities = nullptr;
                            in_unit.pk_steps = ev_pk + rep * n_r;
                            in_unit.loc_dxs = ev_ldx + rep * n_r;
                            in_unit.unbounded_x = ev_unb + rep * n_r;
                            in_unit.em_th2_0 = ev_em_th + rep * n_r * k_em;
                            in_unit.em_lor = ev_em_l + rep * n_r * k_em;
                            in_unit.em_gauss = ev_em_g + rep * n_r * k_em;
                            in_unit.pt_params = ev_pt_p + rep * n_r * 4;
                            in_unit.pt_lor = ev_pt_l + rep * n_r;
                            in_unit.pt_gauss = ev_pt_g + rep * n_r;
                            if (ev_op_f64_ptr != nullptr) {
                                in_unit.op_f64 = ev_op_f64_ptr + rep * ev_op_f64_stride;
                            }
                            if (ev_wppm_params_ptr != nullptr && in_unit.has_wppm) {
                                in_unit.wppm_params = ev_wppm_params_ptr + rep * ev_wppm_stride;
                            }
                            set_pre(in_unit, rep);

                            synthesize_single_reflection_lines(
                                b, in_unit, is_unif, x0_g, inv_dx,
                                out.ilo, out.ihi, out.vals, false, nullptr
                            );
                        } else {
                            FlatCellResult& cr = cell_slots[b_idx];
                            cr.mode = 0;
                            cr.has_rep = false;
                            cr.rep_vals.clear();
                            bool any_cnz = false;
                            for (std::size_t e : cell_evals) {
                                if (ev_int[e * n_r + b] != 0.0) {
                                    any_cnz = true;
                                    break;
                                }
                            }
                            if (!any_cnz) continue;

                            const std::int64_t sl_idx = b_to_sl[b];
                            const double b_spks_v = base_spks[b];
                            bool can_rep = (sl_idx >= 0 && b_spks_v != 0.0 && !has_pre_op_b && ev_pre_spans_ptr == nullptr);
                            std::size_t rep_e = cell_evals[0];
                            double max_abs_dth = -1.0;
                            double dth_rep = 0.0;
                            if (can_rep) {
                                const double b_tpo = base_th2_plus_off[b];
                                const double b_pk = base_pk_steps[b];
                                const double b_ldx = base_loc_dxs[b];
                                const std::int8_t b_un = base_unb[b];
                                const double pk_tol = 1e-12 * std::max(1.0, std::abs(b_pk));
                                const double ldx_tol = 1e-12 * std::max(1.0, std::abs(b_ldx));
                                const std::size_t e0 = cell_evals[0];
                                const double pt_l0 = ev_pt_l[e0 * n_r + b];
                                const double pt_g0 = ev_pt_g[e0 * n_r + b];
                                const double pt_l_tol = 1e-9 * std::max(1.0, std::abs(pt_l0));
                                const double pt_g_tol = 1e-9 * std::max(1.0, std::abs(pt_g0));
                                const double* pt_p0 = ev_pt_p + (e0 * n_r + b) * 4;
                                const std::int32_t o0_b = (base_in.op_offs != nullptr) ? base_in.op_offs[b] : 0;
                                const std::int32_t o1_b = (base_in.op_offs != nullptr) ? base_in.op_offs[b + 1] : 0;
                                const std::int32_t w0_b = (base_in.has_wppm && base_in.wppm_offs != nullptr) ? base_in.wppm_offs[b] : 0;
                                const std::int32_t w1_b = (base_in.has_wppm && base_in.wppm_offs != nullptr) ? base_in.wppm_offs[b + 1] : 0;
                                bool need_op_colin_chk = false;
                                for (std::size_t e : cell_evals) {
                                    if (std::abs(ev_pk[e * n_r + b] - b_pk) > pk_tol
                                        || std::abs(ev_ldx[e * n_r + b] - b_ldx) > ldx_tol
                                        || ev_unb[e * n_r + b] != b_un
                                        || std::abs(ev_pt_l[e * n_r + b] - pt_l0) > pt_l_tol
                                        || std::abs(ev_pt_g[e * n_r + b] - pt_g0) > pt_g_tol) {
                                        can_rep = false;
                                        break;
                                    }
                                    const double* pt_pe = ev_pt_p + (e * n_r + b) * 4;
                                    for (int pc = 0; pc < 4; ++pc) {
                                        if (std::abs(pt_pe[pc] - pt_p0[pc]) > 1e-9 * std::max(1.0, std::abs(pt_p0[pc]))) {
                                            can_rep = false;
                                            break;
                                        }
                                    }
                                    if (!can_rep) break;
                                    if (ev_op_f64_ptr != nullptr && base_in.op_f64 != nullptr && o1_b > o0_b) {
                                        const double* op_e = ev_op_f64_ptr + e * ev_op_f64_stride + static_cast<std::size_t>(o0_b) * 8;
                                        const double* op_b = base_in.op_f64 + static_cast<std::size_t>(o0_b) * 8;
                                        const std::size_t n_op_d = static_cast<std::size_t>(o1_b - o0_b) * 8;
                                        for (std::size_t di = 0; di < n_op_d; ++di) {
                                            const double d_op = std::abs(op_e[di] - op_b[di]);
                                            const double sc_op = std::max(1.0, std::abs(op_b[di]));
                                            if (d_op > 1e-9 * sc_op) {
                                                if (d_op > 1e-3 * sc_op) {
                                                    can_rep = false;
                                                    break;
                                                }
                                                need_op_colin_chk = true;
                                            }
                                        }
                                        if (!can_rep) break;
                                    }
                                    if (ev_wppm_params_ptr != nullptr && base_in.has_wppm && base_in.wppm_params != nullptr && w1_b > w0_b) {
                                        const double* wp_e = ev_wppm_params_ptr + e * ev_wppm_stride + static_cast<std::size_t>(w0_b) * 12;
                                        const double* wp_b = base_in.wppm_params + static_cast<std::size_t>(w0_b) * 12;
                                        const std::size_t n_wp_d = static_cast<std::size_t>(w1_b - w0_b) * 12;
                                        for (std::size_t wi_w = 0; wi_w < n_wp_d; ++wi_w) {
                                            if (std::abs(wp_e[wi_w] - wp_b[wi_w]) > 1e-9 * std::max(1.0, std::abs(wp_b[wi_w]))) {
                                                can_rep = false;
                                                break;
                                            }
                                        }
                                        if (!can_rep) break;
                                    }
                                    const double dth = (ev_th2_0[e * n_r + b] + ev_th2_off[e * n_r + b]) - b_tpo;
                                    const double adth = std::abs(dth);
                                    if (adth > max_abs_dth) {
                                        max_abs_dth = adth;
                                        rep_e = e;
                                        dth_rep = dth;
                                    }
                                }
                                if (can_rep && need_op_colin_chk && max_abs_dth > 1e-13) {
                                    const double* op_rep = ev_op_f64_ptr + rep_e * ev_op_f64_stride + static_cast<std::size_t>(o0_b) * 8;
                                    const double* op_b = base_in.op_f64 + static_cast<std::size_t>(o0_b) * 8;
                                    const std::size_t n_op_d = static_cast<std::size_t>(o1_b - o0_b) * 8;
                                    const double inv_dr = 1.0 / dth_rep;
                                    for (std::size_t e : cell_evals) {
                                        if (e == rep_e) continue;
                                        const double rat_e = ((ev_th2_0[e * n_r + b] + ev_th2_off[e * n_r + b]) - b_tpo) * inv_dr;
                                        const double* op_e = ev_op_f64_ptr + e * ev_op_f64_stride + static_cast<std::size_t>(o0_b) * 8;
                                        for (std::size_t di = 0; di < n_op_d; ++di) {
                                            const double err = std::abs((op_e[di] - op_b[di]) - rat_e * (op_rep[di] - op_b[di]));
                                            if (err > 1e-7 * std::max(1.0, std::abs(op_b[di]))) {
                                                can_rep = false;
                                                break;
                                            }
                                        }
                                        if (!can_rep) break;
                                    }
                                }
                            }
                            if (can_rep && max_abs_dth > 1e-13) {
                                const std::int64_t ilo0 = base_sl_ilo[sl_idx];
                                const std::int64_t ihi0 = base_sl_ihi[sl_idx];
                                const std::int64_t off0 = base_sl_offs[sl_idx];
                                const std::int64_t off1 = base_sl_offs[sl_idx + 1];
                                if (ilo0 >= 0 && ihi0 > ilo0 && static_cast<std::size_t>(ihi0) <= n_x
                                    && (off1 - off0) == (ihi0 - ilo0)) {
                                    UnbufferedInputs in_unit = base_in;
                                    in_unit.th2_0 = ev_th2_0 + rep_e * n_r;
                                    in_unit.th2_off = ev_th2_off + rep_e * n_r;
                                    in_unit.intensities = nullptr;
                                    in_unit.pk_steps = ev_pk + rep_e * n_r;
                                    in_unit.loc_dxs = ev_ldx + rep_e * n_r;
                                    in_unit.unbounded_x = ev_unb + rep_e * n_r;
                                    in_unit.em_th2_0 = ev_em_th + rep_e * n_r * k_em;
                                    in_unit.em_lor = ev_em_l + rep_e * n_r * k_em;
                                    in_unit.em_gauss = ev_em_g + rep_e * n_r * k_em;
                                    in_unit.pt_params = ev_pt_p + rep_e * n_r * 4;
                                    in_unit.pt_lor = ev_pt_l + rep_e * n_r;
                                    in_unit.pt_gauss = ev_pt_g + rep_e * n_r;
                                    if (ev_op_f64_ptr != nullptr) {
                                        in_unit.op_f64 = ev_op_f64_ptr + rep_e * ev_op_f64_stride;
                                    }
                                    if (ev_wppm_params_ptr != nullptr && in_unit.has_wppm) {
                                        in_unit.wppm_params = ev_wppm_params_ptr + rep_e * ev_wppm_stride;
                                    }
                                    set_pre(in_unit, rep_e);
                                    synthesize_single_reflection_lines(
                                        b, in_unit, is_unif, x0_g, inv_dx,
                                        cr.rep_ilo, cr.rep_ihi, cr.rep_vals, false, nullptr
                                    );
                                    cr.has_rep = (!cr.rep_vals.empty() && cr.rep_ihi > cr.rep_ilo);
                                    cr.rep_e = rep_e;
                                    cr.dth_rep = dth_rep;
                                    cr.b_spks_v = b_spks_v;
                                    cr.b_tpo = base_th2_plus_off[b];
                                    cr.ilo0 = ilo0;
                                    cr.ihi0 = ihi0;
                                    cr.off0 = off0;
                                    cr.mode = 1;
                                } else {
                                    can_rep = false;
                                }
                            }
                            if (!can_rep) {
                                cr.mode = 2;
                                cr.eval_slices.resize(cell_evals.size());
                                for (std::size_t ci = 0; ci < cell_evals.size(); ++ci) {
                                    FlatSlotResult& es = cr.eval_slices[ci];
                                    es.ilo = 0;
                                    es.ihi = 0;
                                    es.vals.clear();
                                    const std::size_t e = cell_evals[ci];
                                    if (ev_int[e * n_r + b] == 0.0) continue;
                                    UnbufferedInputs in_unit = base_in;
                                    in_unit.th2_0 = ev_th2_0 + e * n_r;
                                    in_unit.th2_off = ev_th2_off + e * n_r;
                                    in_unit.intensities = nullptr;
                                    in_unit.pk_steps = ev_pk + e * n_r;
                                    in_unit.loc_dxs = ev_ldx + e * n_r;
                                    in_unit.unbounded_x = ev_unb + e * n_r;
                                    in_unit.em_th2_0 = ev_em_th + e * n_r * k_em;
                                    in_unit.em_lor = ev_em_l + e * n_r * k_em;
                                    in_unit.em_gauss = ev_em_g + e * n_r * k_em;
                                    in_unit.pt_params = ev_pt_p + e * n_r * 4;
                                    in_unit.pt_lor = ev_pt_l + e * n_r;
                                    in_unit.pt_gauss = ev_pt_g + e * n_r;
                                    if (ev_op_f64_ptr != nullptr) {
                                        in_unit.op_f64 = ev_op_f64_ptr + e * ev_op_f64_stride;
                                    }
                                    if (ev_wppm_params_ptr != nullptr && in_unit.has_wppm) {
                                        in_unit.wppm_params = ev_wppm_params_ptr + e * ev_wppm_stride;
                                    }
                                    set_pre(in_unit, e);
                                    synthesize_single_reflection_lines(
                                        b, in_unit, is_unif, x0_g, inv_dx,
                                        es.ilo, es.ihi, es.vals, false, nullptr
                                    );
                                }
                            }
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(omp_exc_mtx);
                        if (!omp_exc) omp_exc = std::current_exception();
                    }
                }
                if (!omp_exc) {
#pragma omp for schedule(static)
                    for (std::ptrdiff_t ri = 0; ri < static_cast<std::ptrdiff_t>(n_red_tasks); ++ri) {
                        const std::size_t ru = static_cast<std::size_t>(ri);
                        const std::size_t e = ru / n_tiles_x;
                        const std::size_t tx = ru % n_tiles_x;
                        const std::size_t t_lo = (n_x * tx) / n_tiles_x;
                        const std::size_t t_hi = (n_x * (tx + 1)) / n_tiles_x;
                        if (t_hi <= t_lo) continue;
                        double* dst_base = eval_bufs + e * n_x;
                        for (std::size_t g_i : eval_to_groups[e]) {
                            for (std::size_t b_idx = 0; b_idx < b_cnt; ++b_idx) {
                                const FlatSlotResult& sr = grp_slots[b_idx * n_active_groups + g_i];
                                if (sr.vals.empty() || sr.ihi <= sr.ilo) continue;
                                const double inten = ev_int[e * n_r + (b0 + b_idx)];
                                if (inten == 0.0) continue;
                                const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(sr.ilo));
                                const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(sr.ihi));
                                if (ov_hi > ov_lo) {
                                    const std::size_t src_off = ov_lo - static_cast<std::size_t>(sr.ilo);
                                    const std::size_t len = ov_hi - ov_lo;
                                    double* dst = dst_base + ov_lo;
                                    const double* src = sr.vals.data() + src_off;
                                    for (std::size_t q = 0; q < len; ++q) {
                                        dst[q] += inten * src[q];
                                    }
                                }
                            }
                        }
                        if (use_cell_rep) {
                            const std::int64_t ci = eval_to_cell_idx[e];
                            if (ci >= 0) {
                                const std::size_t cu = static_cast<std::size_t>(ci);
                                for (std::size_t b_idx = 0; b_idx < b_cnt; ++b_idx) {
                                    const std::size_t b = b0 + b_idx;
                                    const double inten_e = ev_int[e * n_r + b];
                                    if (inten_e == 0.0) continue;
                                    const FlatCellResult& cr = cell_slots[b_idx];
                                    if (cr.mode == 1) {
                                        if (e == cr.rep_e) {
                                            if (cr.has_rep) {
                                                const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(cr.rep_ilo));
                                                const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(cr.rep_ihi));
                                                if (ov_hi > ov_lo) {
                                                    const std::size_t src_off = ov_lo - static_cast<std::size_t>(cr.rep_ilo);
                                                    const std::size_t len = ov_hi - ov_lo;
                                                    double* dst = dst_base + ov_lo;
                                                    const double* src = cr.rep_vals.data() + src_off;
                                                    for (std::size_t q = 0; q < len; ++q) {
                                                        dst[q] += inten_e * src[q];
                                                    }
                                                }
                                            }
                                        } else {
                                            const double alpha = ((ev_th2_0[e * n_r + b] + ev_th2_off[e * n_r + b]) - cr.b_tpo) / cr.dth_rep;
                                            const double c_rep = inten_e * alpha;
                                            const double c_u0 = inten_e * (1.0 - alpha) / cr.b_spks_v;
                                            if (cr.has_rep && c_rep != 0.0) {
                                                const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(cr.rep_ilo));
                                                const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(cr.rep_ihi));
                                                if (ov_hi > ov_lo) {
                                                    const std::size_t src_off = ov_lo - static_cast<std::size_t>(cr.rep_ilo);
                                                    const std::size_t len = ov_hi - ov_lo;
                                                    double* dst = dst_base + ov_lo;
                                                    const double* src = cr.rep_vals.data() + src_off;
                                                    for (std::size_t q = 0; q < len; ++q) {
                                                        dst[q] += c_rep * src[q];
                                                    }
                                                }
                                            }
                                            if (c_u0 != 0.0) {
                                                const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(cr.ilo0));
                                                const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(cr.ihi0));
                                                if (ov_hi > ov_lo) {
                                                    const std::size_t src_off = ov_lo - static_cast<std::size_t>(cr.ilo0);
                                                    const std::size_t len = ov_hi - ov_lo;
                                                    double* dst0 = dst_base + ov_lo;
                                                    const double* u0_ptr = base_sl_vals + cr.off0 + src_off;
                                                    for (std::size_t q = 0; q < len; ++q) {
                                                        dst0[q] += c_u0 * u0_ptr[q];
                                                    }
                                                }
                                            }
                                        }
                                    } else if (cr.mode == 2 && cu < cr.eval_slices.size()) {
                                        const FlatSlotResult& es = cr.eval_slices[cu];
                                        if (!es.vals.empty() && es.ihi > es.ilo) {
                                            const std::size_t ov_lo = std::max(t_lo, static_cast<std::size_t>(es.ilo));
                                            const std::size_t ov_hi = std::min(t_hi, static_cast<std::size_t>(es.ihi));
                                            if (ov_hi > ov_lo) {
                                                const std::size_t src_off = ov_lo - static_cast<std::size_t>(es.ilo);
                                                const std::size_t len = ov_hi - ov_lo;
                                                double* dst = dst_base + ov_lo;
                                                const double* src = es.vals.data() + src_off;
                                                for (std::size_t q = 0; q < len; ++q) {
                                                    dst[q] += inten_e * src[q];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (omp_exc) break;
            }
        }
        if (omp_exc) std::rethrow_exception(omp_exc);
        return;
    }
#endif

    std::vector<double> unit_buf;
    for (std::size_t g_i = 0; g_i < n_groups; ++g_i) {
        const auto& grp = groups[g_i];
        const std::size_t rep = grp[0];
        UnbufferedInputs in_unit = base_in;
        in_unit.th2_0 = ev_th2_0 + rep * n_r;
        in_unit.th2_off = ev_th2_off + rep * n_r;
        in_unit.intensities = nullptr;
        in_unit.pk_steps = ev_pk + rep * n_r;
        in_unit.loc_dxs = ev_ldx + rep * n_r;
        in_unit.unbounded_x = ev_unb + rep * n_r;
        in_unit.em_th2_0 = ev_em_th + rep * n_r * k_em;
        in_unit.em_lor = ev_em_l + rep * n_r * k_em;
        in_unit.em_gauss = ev_em_g + rep * n_r * k_em;
        in_unit.pt_params = ev_pt_p + rep * n_r * 4;
        in_unit.pt_lor = ev_pt_l + rep * n_r;
        in_unit.pt_gauss = ev_pt_g + rep * n_r;
        if (ev_op_f64_ptr != nullptr) {
            in_unit.op_f64 = ev_op_f64_ptr + rep * ev_op_f64_stride;
        }
        if (ev_wppm_params_ptr != nullptr && in_unit.has_wppm) {
            in_unit.wppm_params = ev_wppm_params_ptr + rep * ev_wppm_stride;
        }
        set_pre(in_unit, rep);
        for (std::size_t b = 0; b < n_r; ++b) {
            bool any_nz = false;
            for (std::size_t e : grp) {
                if (ev_int[e * n_r + b] != 0.0) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) continue;
            std::int64_t r_ilo = 0, r_ihi = 0;
            unit_buf.clear();
            synthesize_single_reflection_lines(
                b, in_unit, is_unif, x0_g, inv_dx,
                r_ilo, r_ihi, unit_buf, false, nullptr
            );
            if (!unit_buf.empty() && r_ihi > r_ilo) {
                const std::size_t n_loc = static_cast<std::size_t>(r_ihi - r_ilo);
                const std::size_t ilo_u = static_cast<std::size_t>(r_ilo);
                for (std::size_t e : grp) {
                    const double inten = ev_int[e * n_r + b];
                    if (inten == 0.0) continue;
                    double* dst = eval_bufs + e * n_x + ilo_u;
                    for (std::size_t q = 0; q < n_loc; ++q) {
                        dst[q] += inten * unit_buf[q];
                    }
                }
            }
        }
    }
}

void compute_sf_batch_impl(
    std::size_t n_refl,
    std::size_t n_sites,
    std::size_t m_tot,
    const double* hkl,
    const double* s2,
    const double* qc,
    const double* orbs,
    const std::int64_t* o_offs,
    const std::int8_t* is_aniso,
    const double* beq,
    const double* u_st,
    const double* f_re,
    const double* f_im,
    double flack,
    bool has_flack,
    bool ignore_friedel,
    bool compute_grad,
    const double* rot_st,
    const double* p_xyz,
    const double* p_adp,
    double* A01,
    double* A11,
    double* B01,
    double* B11,
    double* F_re,
    double* F_im,
    double* F2,
    double* F2_p,
    double* F2_m,
    double* F2_mrg,
    double* F2_flk,
    double* Q1,
    double* Q2,
    double* phase,
    double* A_sites,
    double* B_sites,
    double* dF2_dxyz,
    double* dF2_dbeq,
    double* dF2_du6,
    double* dF2_dflk,
    bool allow_omp
) {
    if (n_refl == 0) return;

    std::vector<std::uint8_t> site_rot_ident(n_sites, 0);
    std::vector<std::uint8_t> site_centro(n_sites, 0);
    std::vector<std::uint8_t> site_centro_grad(n_sites, 0);
    std::vector<std::int64_t> centro_offs(n_sites + 1, 0);
    std::vector<std::int64_t> centro_reps;
    {
        bool all_int_hkl = true;
        for (std::size_t n = 0; n < n_refl; ++n) {
            const double h0 = hkl[n * 3 + 0], h1 = hkl[n * 3 + 1], h2 = hkl[n * 3 + 2];
            if (std::abs(h0 - std::round(h0)) > 1e-12
                || std::abs(h1 - std::round(h1)) > 1e-12
                || std::abs(h2 - std::round(h2)) > 1e-12) {
                all_int_hkl = false;
                break;
            }
        }
        if (all_int_hkl) {
            centro_reps.reserve(m_tot / 2);
            std::vector<std::uint8_t> used_op;
            for (std::size_t s = 0; s < n_sites; ++s) {
                centro_offs[s] = static_cast<std::int64_t>(centro_reps.size());
                const std::int64_t e0 = o_offs[s];
                const std::int64_t e1 = o_offs[s + 1];
                const std::size_t m = static_cast<std::size_t>(std::max<std::int64_t>(0, e1 - e0));
                const bool aniso_s = (is_aniso[s] != 0);
                if (m >= 2 && (m % 2) == 0 && (!aniso_s || u_st != nullptr)) {
                    used_op.assign(m, 0);
                    std::size_t n_pairs = 0;
                    bool grad_ok = (compute_grad && rot_st != nullptr);
                    const std::size_t base_r = centro_reps.size();
                    for (std::size_t a = 0; a < m; ++a) {
                        if (used_op[a]) continue;
                        const std::int64_t ea = e0 + static_cast<std::int64_t>(a);
                        const double* oa = orbs + static_cast<std::size_t>(ea) * 3;
                        const double* ua = aniso_s ? (u_st + static_cast<std::size_t>(ea) * 9) : nullptr;
                        bool found = false;
                        for (std::size_t b = a + 1; b < m; ++b) {
                            if (used_op[b]) continue;
                            const std::int64_t eb = e0 + static_cast<std::int64_t>(b);
                            const double* ob = orbs + static_cast<std::size_t>(eb) * 3;
                            const double sx = oa[0] + ob[0];
                            const double sy = oa[1] + ob[1];
                            const double sz = oa[2] + ob[2];
                            if (std::abs(sx - std::round(sx)) < 1e-11
                                && std::abs(sy - std::round(sy)) < 1e-11
                                && std::abs(sz - std::round(sz)) < 1e-11) {
                                if (aniso_s) {
                                    const double* ub = u_st + static_cast<std::size_t>(eb) * 9;
                                    bool u_match = true;
                                    for (int d = 0; d < 9; ++d) {
                                        if (std::abs(ua[d] - ub[d]) > 1e-11) {
                                            u_match = false;
                                            break;
                                        }
                                    }
                                    if (!u_match) continue;
                                }
                                used_op[a] = 1;
                                used_op[b] = 1;
                                centro_reps.push_back(ea);
                                ++n_pairs;
                                if (grad_ok) {
                                    const double* ra = rot_st + static_cast<std::size_t>(ea) * 9;
                                    const double* rb = rot_st + static_cast<std::size_t>(eb) * 9;
                                    for (int d = 0; d < 9; ++d) {
                                        if (std::abs(ra[d] + rb[d]) > 1e-11) {
                                            grad_ok = false;
                                            break;
                                        }
                                    }
                                }
                                found = true;
                                break;
                            }
                        }
                        if (!found) break;
                    }
                    if (n_pairs * 2 == m) {
                        site_centro[s] = 1;
                        if (grad_ok) site_centro_grad[s] = 1;
                    } else {
                        centro_reps.resize(base_r);
                    }
                }
            }
            centro_offs[n_sites] = static_cast<std::int64_t>(centro_reps.size());
        }
    }
    if (compute_grad) {
        for (std::size_t s = 0; s < n_sites; ++s) {
            if (is_aniso[s] == 0) {
                if (rot_st == nullptr) {
                    site_rot_ident[s] = 1;
                } else {
                    const std::int64_t e0 = o_offs[s];
                    const std::int64_t e1 = o_offs[s + 1];
                    bool all_id = true;
                    for (std::int64_t e = e0; e < e1; ++e) {
                        const double* re = rot_st + static_cast<std::size_t>(e) * 9;
                        if (re[0] != 1.0 || re[4] != 1.0 || re[8] != 1.0 ||
                            re[1] != 0.0 || re[2] != 0.0 || re[3] != 0.0 ||
                            re[5] != 0.0 || re[6] != 0.0 || re[7] != 0.0) {
                            all_id = false;
                            break;
                        }
                    }
                    site_rot_ident[s] = all_id ? 1 : 0;
                }
            }
        }
    }

    constexpr std::size_t kTile = 128;
    auto eval_tile = [&](std::size_t n0, std::size_t n1) {
        const std::size_t len = n1 - n0;
        double hi_b[kTile], ki_b[kTile], li_b[kTile], s2_b[kTile];
        double qx_b[kTile], qy_b[kTile], qz_b[kTile];
        double a01_b[kTile] = {}, a11_b[kTile] = {}, b01_b[kTile] = {}, b11_b[kTile] = {};

        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t n = n0 + k;
            hi_b[k] = hkl[n * 3 + 0];
            ki_b[k] = hkl[n * 3 + 1];
            li_b[k] = hkl[n * 3 + 2];
            s2_b[k] = s2[n];
            qx_b[k] = qc[n * 3 + 0];
            qy_b[k] = qc[n * 3 + 1];
            qz_b[k] = qc[n * 3 + 2];
        }

        for (std::size_t s = 0; s < n_sites; ++s) {
            const std::int64_t e0 = o_offs[s];
            const std::int64_t e1 = o_offs[s + 1];
            double sa_b[kTile] = {}, sb_b[kTile] = {};

            if (is_aniso[s] != 0) {
                double ph_b[kTile];
                double ex_b[kTile];
                double te_b[kTile];
                double c_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                if (site_centro[s] != 0) {
                    const std::int64_t c0 = centro_offs[s];
                    const std::int64_t c1 = centro_offs[s + 1];
                    for (std::int64_t ci = c0; ci < c1; ++ci) {
                        const std::int64_t e = centro_reps[static_cast<std::size_t>(ci)];
                        const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                        const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                        const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                        const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                        const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                        const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                        const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                        for (std::size_t k = 0; k < len; ++k) {
                            ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                            const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                            const double q_u_q =
                                qx * (u00 * qx + u01 * qy + u02 * qz) +
                                qy * (u10 * qx + u11 * qy + u12 * qz) +
                                qz * (u20 * qx + u21 * qy + u22 * qz);
                            ex_b[k] = std::clamp(kMinusTwoPiSq * q_u_q, -700.0, 700.0);
                        }
                        Eigen::Map<const Eigen::ArrayXd> ex_m(ex_b, elen);
                        Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                        Eigen::Map<Eigen::ArrayXd>(te_b, elen) = ex_m.exp();
                        Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                        for (std::size_t k = 0; k < len; ++k) {
                            sa_b[k] += te_b[k] * c_b[k];
                        }
                    }
                    for (std::size_t k = 0; k < len; ++k) {
                        sa_b[k] *= 2.0;
                    }
                } else {
                    for (std::int64_t e = e0; e < e1; ++e) {
                        const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                        const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                        const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                        const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                        const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                        const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                        const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                        for (std::size_t k = 0; k < len; ++k) {
                            ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                            const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                            const double q_u_q =
                                qx * (u00 * qx + u01 * qy + u02 * qz) +
                                qy * (u10 * qx + u11 * qy + u12 * qz) +
                                qz * (u20 * qx + u21 * qy + u22 * qz);
                            ex_b[k] = std::clamp(kMinusTwoPiSq * q_u_q, -700.0, 700.0);
                        }
                        Eigen::Map<const Eigen::ArrayXd> ex_m(ex_b, elen);
                        Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                        Eigen::Map<Eigen::ArrayXd>(te_b, elen) = ex_m.exp();
                        Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                        Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                        for (std::size_t k = 0; k < len; ++k) {
                            sa_b[k] += te_b[k] * c_b[k];
                            sb_b[k] += te_b[k] * s_b[k];
                        }
                    }
                }
            } else if (site_centro[s] != 0) {
                const double beq_s = beq[s];
                double t_iso_b[kTile];
                double csum_b[kTile] = {};
                for (std::size_t k = 0; k < len; ++k) {
                    t_iso_b[k] = std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                double ph_b[kTile];
                double c_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                const std::int64_t c0 = centro_offs[s];
                const std::int64_t c1 = centro_offs[s + 1];
                for (std::int64_t ci = c0; ci < c1; ++ci) {
                    const std::int64_t e = centro_reps[static_cast<std::size_t>(ci)];
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    for (std::size_t k = 0; k < len; ++k) {
                        ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                    for (std::size_t k = 0; k < len; ++k) {
                        csum_b[k] += c_b[k];
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    sa_b[k] = 2.0 * t_iso_b[k] * csum_b[k];
                }
            } else {
                const double beq_s = beq[s];
                double t_iso_b[kTile];
                double csum_b[kTile] = {}, ssum_b[kTile] = {};
                for (std::size_t k = 0; k < len; ++k) {
                    t_iso_b[k] = std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                double ph_b[kTile];
                double c_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    for (std::size_t k = 0; k < len; ++k) {
                        ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                    Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                    for (std::size_t k = 0; k < len; ++k) {
                        csum_b[k] += c_b[k];
                        ssum_b[k] += s_b[k];
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    sa_b[k] = t_iso_b[k] * csum_b[k];
                    sb_b[k] = t_iso_b[k] * ssum_b[k];
                }
            }

            if (compute_grad && A_sites != nullptr && B_sites != nullptr) {
                double* A_row = A_sites + s * n_refl + n0;
                double* B_row = B_sites + s * n_refl + n0;
                for (std::size_t k = 0; k < len; ++k) {
                    A_row[k] = sa_b[k];
                    B_row[k] = sb_b[k];
                }
            }
            const double* fr_row = f_re + s * n_refl + n0;
            const double* fi_row = f_im + s * n_refl + n0;
            if (site_centro[s] != 0) {
                for (std::size_t k = 0; k < len; ++k) {
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double sa = sa_b[k];
                    a01_b[k] += fr * sa;
                    a11_b[k] += fi * sa;
                }
            } else {
                for (std::size_t k = 0; k < len; ++k) {
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double sa = sa_b[k], sb = sb_b[k];
                    a01_b[k] += fr * sa;
                    a11_b[k] += fi * sa;
                    b01_b[k] += fr * sb;
                    b11_b[k] += fi * sb;
                }
            }
        }

        const bool active_flack = has_flack && !ignore_friedel;
        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t n = n0 + k;
            const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
            if (A01) A01[n] = a01;
            if (A11) A11[n] = a11;
            if (B01) B01[n] = b01;
            if (B11) B11[n] = b11;

            const double fp_re = a01 - b11;
            const double fp_im = a11 + b01;
            const double f2_p = fp_re * fp_re + fp_im * fp_im;
            const double fm_re = a01 + b11;
            const double fm_im = a11 - b01;
            const double f2_m = fm_re * fm_re + fm_im * fm_im;
            const double q1 = a01 * a01 + b01 * b01 + a11 * a11 + b11 * b11;
            const double q2 = 2.0 * (b01 * a11 - a01 * b11);

            if (F_re) F_re[n] = fp_re;
            if (F_im) F_im[n] = fp_im;
            if (F2_p) F2_p[n] = f2_p;
            if (F2_m) F2_m[n] = f2_m;
            if (Q1) Q1[n] = q1;
            if (Q2) Q2[n] = q2;
            if (F2_mrg) F2_mrg[n] = q1;

            double f2_active = f2_p;
            if (has_flack) {
                const double f2_f = (1.0 - flack) * f2_p + flack * f2_m;
                if (F2_flk) F2_flk[n] = f2_f;
                f2_active = (!ignore_friedel) ? f2_f : q1;
            } else if (ignore_friedel) {
                f2_active = q1;
            }
            if (F2) F2[n] = f2_active;

            if (phase) {
                const double im_ph = (std::abs(fp_im) <= 1e-13 * std::abs(fp_re)) ? 0.0 : fp_im;
                double ph_ang = (fp_re == 0.0 && im_ph == 0.0) ? 0.0 : std::atan2(im_ph, fp_re);
                if (ph_ang == -0.0) ph_ang = 0.0;
                phase[n] = ph_ang;
            }
            if (compute_grad && dF2_dflk != nullptr) {
                dF2_dflk[n] = active_flack ? (f2_m - f2_p) : 0.0;
            }
        }

        if (!compute_grad) return;

        for (std::size_t s = 0; s < n_sites; ++s) {
            const std::int64_t e0 = o_offs[s];
            const std::int64_t e1 = o_offs[s + 1];
            const double* fr_row = f_re + s * n_refl + n0;
            const double* fi_row = f_im + s * n_refl + n0;
            const double* A_row = (A_sites != nullptr) ? (A_sites + s * n_refl + n0) : nullptr;
            const double* B_row = (B_sites != nullptr) ? (B_sites + s * n_refl + n0) : nullptr;
            const double* Ps = (p_xyz != nullptr) ? (p_xyz + s * 9) : nullptr;

            if (is_aniso[s] == 0 && site_rot_ident[s] != 0) {
                const double beq_s = beq[s];
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double sa = A_row ? A_row[k] : 0.0;
                    const double sb = B_row ? B_row[k] : 0.0;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];

                    if (dF2_dbeq != nullptr) {
                        const double ex_raw = -beq_s * s2_b[k];
                        if (ex_raw > -700.0 && ex_raw < 700.0) {
                            const double dAs_b = -s2_b[k] * sa;
                            const double dBs_b = -s2_b[k] * sb;
                            dF2_dbeq[s * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dAs_b, dBs_b);
                        } else {
                            dF2_dbeq[s * n_refl + n] = 0.0;
                        }
                    }
                    if (dF2_dxyz != nullptr) {
                        const double dA_dx0_0 = -kTwoPi * hi_b[k] * sb;
                        const double dA_dx0_1 = -kTwoPi * ki_b[k] * sb;
                        const double dA_dx0_2 = -kTwoPi * li_b[k] * sb;
                        const double dB_dx0_0 = kTwoPi * hi_b[k] * sa;
                        const double dB_dx0_1 = kTwoPi * ki_b[k] * sa;
                        const double dB_dx0_2 = kTwoPi * li_b[k] * sa;
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA_dx0_0 + Ps[1 * 3 + j] * dA_dx0_1 + Ps[2 * 3 + j] * dA_dx0_2;
                                dB_xraw[j] = Ps[0 * 3 + j] * dB_dx0_0 + Ps[1 * 3 + j] * dB_dx0_1 + Ps[2 * 3 + j] * dB_dx0_2;
                            }
                        } else {
                            dA_xraw[0] = dA_dx0_0; dA_xraw[1] = dA_dx0_1; dA_xraw[2] = dA_dx0_2;
                            dB_xraw[0] = dB_dx0_0; dB_xraw[1] = dB_dx0_1; dB_xraw[2] = dB_dx0_2;
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                }
            } else if (is_aniso[s] == 0 && site_centro_grad[s] != 0) {
                const double beq_s = beq[s];
                double dA0_b[3][kTile] = {};
                double w_iso_b[kTile];
                for (std::size_t k = 0; k < len; ++k) {
                    w_iso_b[k] = 2.0 * kTwoPi * std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                double ph_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                const std::int64_t c0 = centro_offs[s];
                const std::int64_t c1 = centro_offs[s + 1];
                for (std::int64_t ci = c0; ci < c1; ++ci) {
                    const std::int64_t e = centro_reps[static_cast<std::size_t>(ci)];
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                    const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                    const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                    const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        ph_b[k] = kTwoPi * (hi_b[k] * xe0 + ki_b[k] * xe1 + li_b[k] * xe2);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                    for (std::size_t k = 0; k < len; ++k) {
                        const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                        const double ws = -w_iso_b[k] * s_b[k];
                        dA0_b[0][k] += ws * (r00 * hi + r10 * ki + r20 * li);
                        dA0_b[1][k] += ws * (r01 * hi + r11 * ki + r21 * li);
                        dA0_b[2][k] += ws * (r02 * hi + r12 * ki + r22 * li);
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) {
                        const double ex_raw = -beq_s * s2_b[k];
                        if (ex_raw > -700.0 && ex_raw < 700.0) {
                            const double dAs_b = -s2_b[k] * (A_row ? A_row[k] : 0.0);
                            dF2_dbeq[s * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dAs_b, 0.0);
                        } else {
                            dF2_dbeq[s * n_refl + n] = 0.0;
                        }
                    }
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k];
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], 0.0);
                        }
                    }
                }
            } else if (is_aniso[s] == 0) {
                const double beq_s = beq[s];
                double dA0_b[3][kTile] = {}, dB0_b[3][kTile] = {};
                double w_iso_b[kTile];
                for (std::size_t k = 0; k < len; ++k) {
                    w_iso_b[k] = kTwoPi * std::exp(std::clamp(-beq_s * s2_b[k], -700.0, 700.0));
                }
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                    const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                    const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                    const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                        const double ph = kTwoPi * (hi * xe0 + ki * xe1 + li * xe2);
                        const double cph = std::cos(ph), sph = std::sin(ph);
                        const double h_t0 = r00 * hi + r10 * ki + r20 * li;
                        const double h_t1 = r01 * hi + r11 * ki + r21 * li;
                        const double h_t2 = r02 * hi + r12 * ki + r22 * li;
                        const double ws = -w_iso_b[k] * sph;
                        const double wc = w_iso_b[k] * cph;
                        dA0_b[0][k] += ws * h_t0;
                        dA0_b[1][k] += ws * h_t1;
                        dA0_b[2][k] += ws * h_t2;
                        dB0_b[0][k] += wc * h_t0;
                        dB0_b[1][k] += wc * h_t1;
                        dB0_b[2][k] += wc * h_t2;
                    }
                }
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) {
                        const double ex_raw = -beq_s * s2_b[k];
                        if (ex_raw > -700.0 && ex_raw < 700.0) {
                            const double dAs_b = -s2_b[k] * (A_row ? A_row[k] : 0.0);
                            const double dBs_b = -s2_b[k] * (B_row ? B_row[k] : 0.0);
                            dF2_dbeq[s * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dAs_b, dBs_b);
                        } else {
                            dF2_dbeq[s * n_refl + n] = 0.0;
                        }
                    }
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                                dB_xraw[j] = Ps[0 * 3 + j] * dB0_b[0][k] + Ps[1 * 3 + j] * dB0_b[1][k] + Ps[2 * 3 + j] * dB0_b[2][k];
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k];
                                dB_xraw[j] = dB0_b[j][k];
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                }
            } else if (site_centro_grad[s] != 0) {
                double dA0_b[3][kTile] = {};
                double dAU_b[6][kTile] = {};
                double ph_b[kTile];
                double ex_raw_b[kTile];
                double ex_b[kTile];
                double te_b[kTile];
                double c_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                const std::int64_t c0 = centro_offs[s];
                const std::int64_t c1 = centro_offs[s + 1];
                for (std::int64_t ci = c0; ci < c1; ++ci) {
                    const std::int64_t e = centro_reps[static_cast<std::size_t>(ci)];
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                    const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                    const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                    const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                    const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                    const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                    const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                    const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                        const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                        ph_b[k] = kTwoPi * (hi * xe0 + ki * xe1 + li * xe2);
                        const double q_u_q =
                            qx * (u00 * qx + u01 * qy + u02 * qz) +
                            qy * (u10 * qx + u11 * qy + u12 * qz) +
                            qz * (u20 * qx + u21 * qy + u22 * qz);
                        const double ex_raw = kMinusTwoPiSq * q_u_q;
                        ex_raw_b[k] = ex_raw;
                        ex_b[k] = std::clamp(ex_raw, -700.0, 700.0);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ex_m(ex_b, elen);
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(te_b, elen) = ex_m.exp();
                    if (dF2_du6 != nullptr) {
                        Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                    }
                    if (dF2_dxyz != nullptr) {
                        Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                    }
                    for (std::size_t k = 0; k < len; ++k) {
                        const double te = te_b[k];
                        if (dF2_dxyz != nullptr) {
                            const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                            const double ws = -2.0 * kTwoPi * te * s_b[k];
                            dA0_b[0][k] += ws * (r00 * hi + r10 * ki + r20 * li);
                            dA0_b[1][k] += ws * (r01 * hi + r11 * ki + r21 * li);
                            dA0_b[2][k] += ws * (r02 * hi + r12 * ki + r22 * li);
                        }
                        if (dF2_du6 != nullptr && ex_raw_b[k] > -700.0 && ex_raw_b[k] < 700.0) {
                            const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                            const double u0 = r00 * qx + r10 * qy + r20 * qz;
                            const double u1 = r01 * qx + r11 * qy + r21 * qz;
                            const double u2 = r02 * qx + r12 * qy + r22 * qz;
                            const double v0 = u0 * u0, v1 = u1 * u1, v2 = u2 * u2;
                            const double v3 = 2.0 * u0 * u1, v4 = 2.0 * u0 * u2, v5 = 2.0 * u1 * u2;
                            const double fA = 2.0 * kMinusTwoPiSq * te * c_b[k];
                            dAU_b[0][k] += fA * v0;
                            dAU_b[1][k] += fA * v1;
                            dAU_b[2][k] += fA * v2;
                            dAU_b[3][k] += fA * v3;
                            dAU_b[4][k] += fA * v4;
                            dAU_b[5][k] += fA * v5;
                        }
                    }
                }
                const double* Pa = (p_adp != nullptr) ? (p_adp + s * 36) : nullptr;
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) dF2_dbeq[s * n_refl + n] = 0.0;
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k];
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], 0.0);
                        }
                    }
                    if (dF2_du6 != nullptr) {
                        double dA_uraw[6];
                        if (Pa != nullptr) {
                            for (int j = 0; j < 6; ++j) {
                                double sa_p = 0.0;
                                for (int i = 0; i < 6; ++i) {
                                    sa_p += Pa[i * 6 + j] * dAU_b[i][k];
                                }
                                dA_uraw[j] = sa_p;
                            }
                        } else {
                            for (int j = 0; j < 6; ++j) {
                                dA_uraw[j] = dAU_b[j][k];
                            }
                        }
                        for (int j = 0; j < 6; ++j) {
                            dF2_du6[(s * 6 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_uraw[j], 0.0);
                        }
                    }
                }
            } else {
                double dA0_b[3][kTile] = {}, dB0_b[3][kTile] = {};
                double dAU_b[6][kTile] = {}, dBU_b[6][kTile] = {};
                double ph_b[kTile];
                double ex_raw_b[kTile];
                double ex_b[kTile];
                double te_b[kTile];
                double c_b[kTile];
                double s_b[kTile];
                const Eigen::Index elen = static_cast<Eigen::Index>(len);
                for (std::int64_t e = e0; e < e1; ++e) {
                    const double xe0 = orbs[static_cast<std::size_t>(e) * 3 + 0];
                    const double xe1 = orbs[static_cast<std::size_t>(e) * 3 + 1];
                    const double xe2 = orbs[static_cast<std::size_t>(e) * 3 + 2];
                    const double* ue = u_st + static_cast<std::size_t>(e) * 9;
                    const double u00 = ue[0], u01 = ue[1], u02 = ue[2];
                    const double u10 = ue[3], u11 = ue[4], u12 = ue[5];
                    const double u20 = ue[6], u21 = ue[7], u22 = ue[8];
                    const double* re_m = rot_st + static_cast<std::size_t>(e) * 9;
                    const double r00 = re_m[0], r10 = re_m[3], r20 = re_m[6];
                    const double r01 = re_m[1], r11 = re_m[4], r21 = re_m[7];
                    const double r02 = re_m[2], r12 = re_m[5], r22 = re_m[8];
                    for (std::size_t k = 0; k < len; ++k) {
                        const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                        const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                        ph_b[k] = kTwoPi * (hi * xe0 + ki * xe1 + li * xe2);
                        const double q_u_q =
                            qx * (u00 * qx + u01 * qy + u02 * qz) +
                            qy * (u10 * qx + u11 * qy + u12 * qz) +
                            qz * (u20 * qx + u21 * qy + u22 * qz);
                        const double ex_raw = kMinusTwoPiSq * q_u_q;
                        ex_raw_b[k] = ex_raw;
                        ex_b[k] = std::clamp(ex_raw, -700.0, 700.0);
                    }
                    Eigen::Map<const Eigen::ArrayXd> ex_m(ex_b, elen);
                    Eigen::Map<const Eigen::ArrayXd> ph_m(ph_b, elen);
                    Eigen::Map<Eigen::ArrayXd>(te_b, elen) = ex_m.exp();
                    Eigen::Map<Eigen::ArrayXd>(c_b, elen) = ph_m.cos();
                    Eigen::Map<Eigen::ArrayXd>(s_b, elen) = ph_m.sin();
                    for (std::size_t k = 0; k < len; ++k) {
                        const double te = te_b[k], cph = c_b[k], sph = s_b[k];
                        if (dF2_dxyz != nullptr) {
                            const double hi = hi_b[k], ki = ki_b[k], li = li_b[k];
                            const double h_t0 = r00 * hi + r10 * ki + r20 * li;
                            const double h_t1 = r01 * hi + r11 * ki + r21 * li;
                            const double h_t2 = r02 * hi + r12 * ki + r22 * li;
                            const double ws = -kTwoPi * te * sph;
                            const double wc = kTwoPi * te * cph;
                            dA0_b[0][k] += ws * h_t0;
                            dA0_b[1][k] += ws * h_t1;
                            dA0_b[2][k] += ws * h_t2;
                            dB0_b[0][k] += wc * h_t0;
                            dB0_b[1][k] += wc * h_t1;
                            dB0_b[2][k] += wc * h_t2;
                        }
                        if (dF2_du6 != nullptr && ex_raw_b[k] > -700.0 && ex_raw_b[k] < 700.0) {
                            const double qx = qx_b[k], qy = qy_b[k], qz = qz_b[k];
                            const double u0 = r00 * qx + r10 * qy + r20 * qz;
                            const double u1 = r01 * qx + r11 * qy + r21 * qz;
                            const double u2 = r02 * qx + r12 * qy + r22 * qz;
                            const double v0 = u0 * u0, v1 = u1 * u1, v2 = u2 * u2;
                            const double v3 = 2.0 * u0 * u1, v4 = 2.0 * u0 * u2, v5 = 2.0 * u1 * u2;
                            const double fA = kMinusTwoPiSq * te * cph;
                            const double fB = kMinusTwoPiSq * te * sph;
                            dAU_b[0][k] += fA * v0; dBU_b[0][k] += fB * v0;
                            dAU_b[1][k] += fA * v1; dBU_b[1][k] += fB * v1;
                            dAU_b[2][k] += fA * v2; dBU_b[2][k] += fB * v2;
                            dAU_b[3][k] += fA * v3; dBU_b[3][k] += fB * v3;
                            dAU_b[4][k] += fA * v4; dBU_b[4][k] += fB * v4;
                            dAU_b[5][k] += fA * v5; dBU_b[5][k] += fB * v5;
                        }
                    }
                }
                const double* Pa = (p_adp != nullptr) ? (p_adp + s * 36) : nullptr;
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t n = n0 + k;
                    const double fr = fr_row[k], fi = fi_row[k];
                    const double a01 = a01_b[k], a11 = a11_b[k], b01 = b01_b[k], b11 = b11_b[k];
                    if (dF2_dbeq != nullptr) dF2_dbeq[s * n_refl + n] = 0.0;
                    if (dF2_dxyz != nullptr) {
                        double dA_xraw[3], dB_xraw[3];
                        if (Ps != nullptr) {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = Ps[0 * 3 + j] * dA0_b[0][k] + Ps[1 * 3 + j] * dA0_b[1][k] + Ps[2 * 3 + j] * dA0_b[2][k];
                                dB_xraw[j] = Ps[0 * 3 + j] * dB0_b[0][k] + Ps[1 * 3 + j] * dB0_b[1][k] + Ps[2 * 3 + j] * dB0_b[2][k];
                            }
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                dA_xraw[j] = dA0_b[j][k];
                                dB_xraw[j] = dB0_b[j][k];
                            }
                        }
                        for (int j = 0; j < 3; ++j) {
                            dF2_dxyz[(s * 3 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_xraw[j], dB_xraw[j]);
                        }
                    }
                    if (dF2_du6 != nullptr) {
                        double dA_uraw[6], dB_uraw[6];
                        if (Pa != nullptr) {
                            for (int j = 0; j < 6; ++j) {
                                double sa_p = 0.0, sb_p = 0.0;
                                for (int i = 0; i < 6; ++i) {
                                    sa_p += Pa[i * 6 + j] * dAU_b[i][k];
                                    sb_p += Pa[i * 6 + j] * dBU_b[i][k];
                                }
                                dA_uraw[j] = sa_p;
                                dB_uraw[j] = sb_p;
                            }
                        } else {
                            for (int j = 0; j < 6; ++j) {
                                dA_uraw[j] = dAU_b[j][k];
                                dB_uraw[j] = dBU_b[j][k];
                            }
                        }
                        for (int j = 0; j < 6; ++j) {
                            dF2_du6[(s * 6 + static_cast<std::size_t>(j)) * n_refl + n] = chain_dF2_scalar(
                                a01, a11, b01, b11, flack, has_flack, ignore_friedel, fr, fi, dA_uraw[j], dB_uraw[j]);
                        }
                    }
                }
            }
        }
    };

    const std::size_t n_tiles = (n_refl + kTile - 1) / kTile;
#ifdef _OPENMP
    const int nthreads = allow_omp ? clamp_threads() : 1;
    if (allow_omp && n_refl * std::max<std::size_t>(1, m_tot) >= 256 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (std::ptrdiff_t ti = 0; ti < static_cast<std::ptrdiff_t>(n_tiles); ++ti) {
            const std::size_t n0 = static_cast<std::size_t>(ti) * kTile;
            const std::size_t n1 = std::min(n_refl, n0 + kTile);
            eval_tile(n0, n1);
        }
        return;
    }
#else
    (void)allow_omp;
#endif
    for (std::size_t ti = 0; ti < n_tiles; ++ti) {
        const std::size_t n0 = ti * kTile;
        const std::size_t n1 = std::min(n_refl, n0 + kTile);
        eval_tile(n0, n1);
    }
}

namespace {

inline std::complex<double> faddeeva_w_complex_scalar(double x, double y_in) noexcept {
    const double ax = std::abs(x);
    const double y = std::abs(y_in);
    std::complex<double> w(0.0, 0.0);

    if (y == 0.0) {
        return std::complex<double>(std::exp(-ax * ax), 0.0);
    }

    if (ax > 6.5 || y > 6.5) {
        const std::complex<double> z(ax, y);
        std::complex<double> cf(0.0, 0.0);
        for (int n = 12; n >= 1; --n) {
            cf = (0.5 * static_cast<double>(n)) / (z - cf);
        }
        w = std::complex<double>(0.0, 1.0 / kSqrtPi) / (z - cf);
    } else {
        static constexpr double kH = 0.5;
        static constexpr double kTwoPiOverH = 4.0 * kPi;
        static constexpr int kN = 13;

        static const std::array<double, kN + 1> exp_unshifted = [] {
            std::array<double, kN + 1> a{};
            for (int k = 0; k <= kN; ++k) {
                const double t = static_cast<double>(k) * kH;
                a[static_cast<std::size_t>(k)] = std::exp(-t * t);
            }
            return a;
        }();
        static const std::array<double, kN + 1> exp_shifted = [] {
            std::array<double, kN + 1> a{};
            for (int k = 0; k <= kN; ++k) {
                const double t = (static_cast<double>(k) + 0.5) * kH;
                a[static_cast<std::size_t>(k)] = std::exp(-t * t);
            }
            return a;
        }();

        const std::complex<double> z(ax, y);
        const std::complex<double> z2 = z * z;
        const bool use_shifted = std::abs(std::sin((kPi / kH) * ax)) < 0.5;

        std::complex<double> sum_s(0.0, 0.0);
        if (use_shifted) {
            for (int k = 0; k <= kN; ++k) {
                const double t = (static_cast<double>(k) + 0.5) * kH;
                sum_s += exp_shifted[static_cast<std::size_t>(k)] / (z2 - t * t);
            }
            sum_s *= (2.0 * kH) * z;
        } else {
            sum_s = 1.0 / z;
            std::complex<double> tail(0.0, 0.0);
            for (int k = 1; k <= kN; ++k) {
                const double t = static_cast<double>(k) * kH;
                tail += exp_unshifted[static_cast<std::size_t>(k)] / (z2 - t * t);
            }
            sum_s = kH * (sum_s + 2.0 * z * tail);
        }

        const std::complex<double> trap_term(0.0, 1.0 / kPi);
        const std::complex<double> base_w = trap_term * sum_s;

        const double exp_mz2_mag = std::exp(y * y - ax * ax);
        const double ang_mz2 = -2.0 * ax * y;
        const std::complex<double> exp_mz2(exp_mz2_mag * std::cos(ang_mz2),
                                           exp_mz2_mag * std::sin(ang_mz2));
        const double p_mag = std::exp(kTwoPiOverH * y);
        const double p_ang = -kTwoPiOverH * ax;
        const std::complex<double> p_exp(p_mag * std::cos(p_ang), p_mag * std::sin(p_ang));
        const std::complex<double> pole_term = use_shifted
            ? ((2.0 * exp_mz2) / (p_exp + 1.0))
            : (-(2.0 * exp_mz2) / (p_exp - 1.0));
        w = base_w + pole_term;
    }

    if (y_in < 0.0) {
        const std::complex<double> z_pos(ax, y);
        const std::complex<double> exp_mz2 = std::exp(-(z_pos * z_pos));
        w = 2.0 * exp_mz2 - std::conj(w);
    }
    if (x < 0.0) {
        w.imag(-w.imag());
    }
    return w;
}

inline bool dual_validate_width(Dual& w, bool force_pos, bool allow_zero = false) noexcept {
    if (force_pos) {
        if (w.val < 0.0) {
            w = Dual{-w.val, -w.dx};
        } else if (w.val == 0.0 && w.dx != 0.0) {
            return false;
        }
    }
    if (allow_zero) {
        if (w.val < 0.0) return false;
        return true;
    }
    return w.val > 0.0;
}

inline bool dual_sqrt(const Dual& a, Dual& out) noexcept {
    if (a.val < 0.0) return false;
    out.val = std::sqrt(a.val);
    if (a.val == 0.0) {
        if (a.dx == 0.0) { out.dx = 0.0; return true; }
        return false;
    }
    out.dx = 0.5 * a.dx / out.val;
    return std::isfinite(out.val) && std::isfinite(out.dx);
}

inline Dual dual_exp(const Dual& a) noexcept {
    const double ev = std::exp(a.val);
    return Dual{ev, ev * a.dx};
}

inline Dual dual_atan(const Dual& a) noexcept {
    return Dual{std::atan(a.val), a.dx / (1.0 + a.val * a.val)};
}

inline Dual dual_erf(const Dual& a) noexcept {
    static constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
    return Dual{std::erf(a.val), kTwoOverSqrtPi * std::exp(-(a.val * a.val)) * a.dx};
}

inline bool bin_avg_lorentzian_dual(
    const double* e_lo,
    const double* e_hi,
    const double* bw,
    std::size_t n,
    const Dual& x0,
    const Dual& fwhm,
    Dual* out
) noexcept {
    if (fwhm.val <= 0.0) return false;
    const Dual inv_g = Dual{2.0, 0.0} / fwhm;
    const double inv_pi = 1.0 / kPi;
    for (std::size_t i = 0; i < n; ++i) {
        const Dual u_hi = (Dual{e_hi[i], 0.0} - x0) * inv_g;
        const Dual u_lo = (Dual{e_lo[i], 0.0} - x0) * inv_g;
        out[i] = (dual_atan(u_hi) - dual_atan(u_lo)) * (inv_pi / bw[i]);
    }
    return true;
}

inline bool bin_avg_gaussian_dual(
    const double* e_lo,
    const double* e_hi,
    const double* bw,
    std::size_t n,
    const Dual& x0,
    const Dual& fwhm,
    Dual* out
) noexcept {
    if (fwhm.val <= 0.0) return false;
    const Dual scale = Dual{1.66510922231539551271, 0.0} / fwhm;
    for (std::size_t i = 0; i < n; ++i) {
        const Dual a = (Dual{e_lo[i], 0.0} - x0) * scale;
        const Dual b = (Dual{e_hi[i], 0.0} - x0) * scale;
        if ((a.val <= -8.0 && b.val <= -8.0) || (a.val >= 8.0 && b.val >= 8.0)) {
            out[i] = Dual{0.0, 0.0};
        } else {
            out[i] = (dual_erf(b) - dual_erf(a)) * (0.5 / bw[i]);
        }
    }
    return true;
}

inline bool eval_gaussian_dual(
    const double* x_rel, std::size_t n, const Dual& fwhm, bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    Dual h = fwhm;
    if (!dual_validate_width(h, force_pos)) return false;
    const Dual a = Dual{kG1, 0.0} / h;
    const Dual inv_h = Dual{1.0, 0.0} / h;
    for (std::size_t i = 0; i < n; ++i) {
        const Dual u = Dual{x_rel[i], x_rel_dx} * inv_h;
        out[i] = a * dual_exp(Dual{-kG2, 0.0} * u * u);
    }
    return true;
}

inline bool eval_lorentzian_dual(
    const double* x_rel, std::size_t n, const Dual& fwhm, bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    Dual h = fwhm;
    if (!dual_validate_width(h, force_pos)) return false;
    const Dual a = Dual{kL1, 0.0} / h;
    const Dual inv_h = Dual{1.0, 0.0} / h;
    for (std::size_t i = 0; i < n; ++i) {
        const Dual u = Dual{x_rel[i], x_rel_dx} * inv_h;
        out[i] = a / (Dual{1.0, 0.0} + Dual{kL2, 0.0} * u * u);
    }
    return true;
}

inline bool eval_pv_dual(
    const double* x_rel, std::size_t n, const Dual& pv_fwhm, const Dual& pv_lor,
    bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    Dual h = pv_fwhm;
    if (!dual_validate_width(h, force_pos)) return false;
    Dual eta = pv_lor;
    if (eta.val <= 0.0) {
        if (eta.val == 0.0 && eta.dx != 0.0) return false;
        eta = Dual{0.0, 0.0};
    } else if (eta.val >= 1.0) {
        if (eta.val == 1.0 && eta.dx != 0.0) return false;
        eta = Dual{1.0, 0.0};
    }
    const Dual one_m_eta = Dual{1.0, 0.0} - eta;
    const Dual inv_h = Dual{1.0, 0.0} / h;
    const Dual lor_c = eta * (Dual{kL1, 0.0} * inv_h);
    const Dual gau_c = one_m_eta * (Dual{kG1, 0.0} * inv_h);
    for (std::size_t i = 0; i < n; ++i) {
        const Dual sdx = Dual{x_rel[i], x_rel_dx} * inv_h;
        const Dual dx2 = sdx * sdx;
        out[i] = lor_c / (Dual{1.0, 0.0} + Dual{kL2, 0.0} * dx2)
               + gau_c * dual_exp(Dual{-kG2, 0.0} * dx2);
    }
    return true;
}

inline bool eval_voigt_dual(
    const double* x_rel, std::size_t n, const Dual& g_fwhm, const Dual& l_fwhm,
    bool more_acc, bool num_lg_conv, bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    Dual g = g_fwhm;
    Dual l = l_fwhm;
    if (force_pos) {
        if (g.val < 0.0) g = Dual{-g.val, -g.dx};
        else if (g.val == 0.0 && g.dx != 0.0) return false;
        if (l.val < 0.0) l = Dual{-l.val, -l.dx};
        else if (l.val == 0.0 && l.dx != 0.0) return false;
    } else if (g.val < 0.0 || l.val < 0.0) {
        return false;
    }
    if (g.val == 0.0 && l.val == 0.0) return false;
    if (g.val == 0.0) {
        if (g.dx != 0.0) return false;
        return eval_lorentzian_dual(x_rel, n, l, force_pos, out, x_rel_dx);
    }
    if (l.val == 0.0) {
        if (l.dx != 0.0) return false;
        return eval_gaussian_dual(x_rel, n, g, force_pos, out, x_rel_dx);
    }
    if (more_acc || num_lg_conv) {
        const Dual sigma = g / kTwoSqrt2Ln2;
        const Dual gamma = 0.5 * l;
        const Dual inv_s_sqrt2 = Dual{1.0, 0.0} / (sigma * kSqrt2);
        const Dual norm = Dual{1.0, 0.0} / (sigma * kSqrt2Pi);
        const Dual y_im = gamma * inv_s_sqrt2;
        for (std::size_t i = 0; i < n; ++i) {
            const Dual x_re = Dual{x_rel[i], x_rel_dx} * inv_s_sqrt2;
            const std::complex<double> z(x_re.val, y_im.val);
            const std::complex<double> w = faddeeva_w_complex_scalar(x_re.val, y_im.val);
            const std::complex<double> dw_dz = -2.0 * z * w + std::complex<double>(0.0, 2.0 / kSqrtPi);
            const double dre = dw_dz.real() * x_re.dx - dw_dz.imag() * y_im.dx;
            const Dual re_w{w.real(), dre};
            out[i] = re_w * norm;
        }
        return true;
    }

    const Dual total = g + l;
    if (total.val <= 0.0) return false;
    const Dual t = l / total;
    if (l.val > 0.0 && g.val > 0.0 && g.val < (0.0005 / 0.9995) * l.val) {
        const Dual u_v_raw = (t - 0.9995) / 0.0005;
        Dual u_v = u_v_raw;
        if (u_v.val <= 0.0) {
            if (u_v.val == 0.0 && u_v.dx != 0.0) return false;
            u_v = Dual{0.0, 0.0};
        } else if (u_v.val >= 1.0) {
            if (u_v.val == 1.0 && u_v.dx != 0.0) return false;
            u_v = Dual{1.0, 0.0};
        }
        const Dual fh_v = VoigtSplineTables::last_fh() * (Dual{1.0, 0.0} - u_v) + u_v;
        const Dual eta_v = VoigtSplineTables::last_feta() * (Dual{1.0, 0.0} - u_v) + u_v;
        return eval_pv_dual(x_rel, n, total * fh_v, eta_v, force_pos, out, x_rel_dx);
    }

    const auto& tbl = voigt_tables();
    const double t_clamped = std::min(t.val, VoigtSplineTables::t_max());
    const Dual t_d = (t.val > VoigtSplineTables::t_max()) ? Dual{VoigtSplineTables::t_max(), 0.0} : t;
    const int n_seg = VoigtSplineTables::kN - 1;
    int idx = 0;
    if (t_clamped >= tbl.t[static_cast<std::size_t>(n_seg)]) {
        idx = n_seg - 1;
    } else if (t_clamped > tbl.t[0]) {
        auto it = std::upper_bound(tbl.t.begin(), tbl.t.end(), t_clamped);
        idx = static_cast<int>(it - tbl.t.begin()) - 1;
        idx = std::clamp(idx, 0, n_seg - 1);
    }
    const auto ui = static_cast<std::size_t>(idx);
    const Dual dt = t_d - tbl.t[ui];
    const Dual fh = ((tbl.fh_c[0][ui] * dt + tbl.fh_c[1][ui]) * dt + tbl.fh_c[2][ui]) * dt + tbl.fh_c[3][ui];
    const Dual eta = ((tbl.feta_c[0][ui] * dt + tbl.feta_c[1][ui]) * dt + tbl.feta_c[2][ui]) * dt + tbl.feta_c[3][ui];
    return eval_pv_dual(x_rel, n, total * fh, eta, force_pos, out, x_rel_dx);
}

inline bool eval_spv_dual(
    const double* x_rel, std::size_t n,
    const Dual& spv_h1, const Dual& spv_h2, const Dual& spv_l1, const Dual& spv_l2,
    bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    Dual h1 = spv_h1, h2 = spv_h2;
    if (!dual_validate_width(h1, force_pos) || !dual_validate_width(h2, force_pos)) return false;
    auto clamp_eta = [](Dual v, Dual& dst) noexcept -> bool {
        if (v.val <= 0.0) {
            if (v.val == 0.0 && v.dx != 0.0) return false;
            dst = Dual{0.0, 0.0};
            return true;
        }
        if (v.val >= 1.0) {
            if (v.val == 1.0 && v.dx != 0.0) return false;
            dst = Dual{1.0, 0.0};
            return true;
        }
        dst = v;
        return true;
    };
    Dual l1{}, l2{};
    if (!clamp_eta(spv_l1, l1) || !clamp_eta(spv_l2, l2)) return false;
    const Dual fw1 = 2.0 * h1;
    const Dual fw2 = 2.0 * h2;
    const Dual p_l0 = (l1 * kL1 + (Dual{1.0, 0.0} - l1) * kG1) / fw1;
    const Dual p_r0 = (l2 * kL1 + (Dual{1.0, 0.0} - l2) * kG1) / fw2;
    const Dual a = p_l0 / p_r0;
    const Dual s_l = Dual{2.0, 0.0} / (Dual{1.0, 0.0} + a);
    const Dual s_r = (Dual{2.0, 0.0} * a) / (Dual{1.0, 0.0} + a);
    const Dual inv_fw1 = Dual{1.0, 0.0} / fw1;
    const Dual inv_fw2 = Dual{1.0, 0.0} / fw2;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x_rel[i];
        if (dx == 0.0 && x_rel_dx != 0.0) return false;
        const Dual dx_d{dx, x_rel_dx};
        if (dx < 0.0) {
            const Dual u = dx_d * inv_fw1;
            const Dual u2 = u * u;
            const Dual pl = l1 * (kL1 * inv_fw1) / (Dual{1.0, 0.0} + kL2 * u2)
                          + (Dual{1.0, 0.0} - l1) * (kG1 * inv_fw1) * dual_exp(-kG2 * u2);
            out[i] = s_l * pl;
        } else {
            const Dual u = dx_d * inv_fw2;
            const Dual u2 = u * u;
            const Dual pr = l2 * (kL1 * inv_fw2) / (Dual{1.0, 0.0} + kL2 * u2)
                          + (Dual{1.0, 0.0} - l2) * (kG1 * inv_fw2) * dual_exp(-kG2 * u2);
            out[i] = s_r * pr;
        }
    }
    return true;
}

inline bool eval_spvii_dual(
    const double* x_rel, std::size_t n,
    const Dual& h1, const Dual& h2, const Dual& m1, const Dual& m2,
    bool force_pos, Dual* out, double x_rel_dx = 0.0
) noexcept {
    if (m1.val <= 0.5 || m2.val <= 0.5) {
        std::fill(out, out + n, Dual{0.0, 0.0});
        return (m1.val < 0.5 && m2.val < 0.5) || (m1.dx == 0.0 && m2.dx == 0.0);
    }
    Dual h1v = h1, h2v = h2;
    if (!dual_validate_width(h1v, force_pos) || !dual_validate_width(h2v, force_pos)) return false;

    auto pow2_inv_m = [](const Dual& m) noexcept -> Dual {
        const double inv_m = 1.0 / m.val;
        const double p = std::pow(2.0, inv_m);
        const double dp = -p * std::log(2.0) * (m.dx / (m.val * m.val));
        return Dual{p, dp};
    };
    const Dual b1 = (pow2_inv_m(m1) - 1.0) / (h1v * h1v);
    const Dual b2 = (pow2_inv_m(m2) - 1.0) / (h2v * h2v);
    auto gamma_ratio = [](const Dual& m) noexcept -> Dual {
        const double lr = std::lgamma(m.val - 0.5) - std::lgamma(m.val);
        const double gr = std::exp(lr);
        const double dgr = gr * (math_special::digamma_scalar(m.val - 0.5) - math_special::digamma_scalar(m.val)) * m.dx;
        return Dual{gr, dgr};
    };
    const Dual gr1 = gamma_ratio(m1);
    const Dual gr2 = gamma_ratio(m2);
    Dual sb1{}, sb2{};
    if (!dual_sqrt(b1, sb1) || !dual_sqrt(b2, sb2)) return false;
    const Dual norm_a = (0.5 * kSqrtPi) * (gr1 / sb1 + gr2 / sb2);
    const Dual inv_norm = Dual{1.0, 0.0} / norm_a;
    for (std::size_t i = 0; i < n; ++i) {
        if (x_rel[i] == 0.0 && x_rel_dx != 0.0) return false;
        const Dual dx_d{x_rel[i], x_rel_dx};
        const Dual dx2 = dx_d * dx_d;
        const Dual& bm = (x_rel[i] < 0.0) ? b1 : b2;
        const Dual& mm = (x_rel[i] < 0.0) ? m1 : m2;
        const Dual arg = Dual{1.0, 0.0} + bm * dx2;
        const double l1p = std::log1p(bm.val * dx2.val);
        const Dual d_log1p{l1p, (bm.dx * dx2.val + bm.val * dx2.dx) / arg.val};
        out[i] = dual_exp(-mm * d_log1p) * inv_norm;
    }
    return true;
}

inline bool eval_peak_type_dual_rel(
    const PeakTypeDualData& pt,
    const double* x_rel,
    std::size_t n,
    const Dual& comp_lor,
    const Dual& comp_gauss,
    double lh_ratio,
    Dual* out,
    std::vector<Dual>& tmp_buf,
    double x_rel_dx = 0.0
) noexcept {
    Dual lor_conv = pt.lor_fwhm;
    Dual gauss_conv = pt.gauss_fwhm;
    if (pt.force_positive_fwhm) {
        if (lor_conv.val < 0.0) lor_conv = Dual{-lor_conv.val, -lor_conv.dx};
        else if (lor_conv.val == 0.0 && lor_conv.dx != 0.0) return false;
        if (gauss_conv.val < 0.0) gauss_conv = Dual{-gauss_conv.val, -gauss_conv.dx};
        else if (gauss_conv.val == 0.0 && gauss_conv.dx != 0.0) return false;
    } else if (lor_conv.val < 0.0 || gauss_conv.val < 0.0) {
        return false;
    }

    if (pt.kind == PeakKind::FP) {
        const Dual l_tot = comp_lor + lor_conv;
        const double g_val = std::hypot(comp_gauss.val, gauss_conv.val);
        Dual g_tot{g_val, 0.0};
        if (g_val == 0.0) {
            if (comp_gauss.dx != 0.0 || gauss_conv.dx != 0.0) return false;
        } else {
            g_tot.dx = (comp_gauss.val * comp_gauss.dx + gauss_conv.val * gauss_conv.dx) / g_val;
        }
        return eval_voigt_dual(
            x_rel, n, g_tot, l_tot,
            pt.more_accurate_voigt, pt.numerical_lor_gauss_conv, pt.force_positive_fwhm, out, x_rel_dx);
    }
    if (pt.kind == PeakKind::PV) {
        Dual h_base = pt.p[0] * lh_ratio;
        const bool allow_zero_pv = (lor_conv.val + gauss_conv.val) > 0.0;
        if (!dual_validate_width(h_base, pt.force_positive_fwhm && !allow_zero_pv, allow_zero_pv)) return false;
        Dual eta = pt.p[1];
        if (eta.val <= 0.0) {
            if (eta.val == 0.0 && eta.dx != 0.0) return false;
            eta = Dual{0.0, 0.0};
        } else if (eta.val >= 1.0) {
            if (eta.val == 1.0 && eta.dx != 0.0) return false;
            eta = Dual{1.0, 0.0};
        }
        if (lor_conv.val == 0.0 && gauss_conv.val == 0.0) {
            if (lor_conv.dx != 0.0 || gauss_conv.dx != 0.0) return false;
            return eval_pv_dual(x_rel, n, h_base, eta, pt.force_positive_fwhm, out, x_rel_dx);
        }
        std::fill(out, out + n, Dual{0.0, 0.0});
        tmp_buf.resize(n);
        if (eta.val > 0.0) {
            if (!eval_voigt_dual(x_rel, n, gauss_conv, h_base + lor_conv, pt.more_accurate_voigt,
                                 pt.numerical_lor_gauss_conv, pt.force_positive_fwhm, tmp_buf.data(), x_rel_dx)) {
                return false;
            }
            for (std::size_t i = 0; i < n; ++i) out[i] += eta * tmp_buf[i];
        }
        if (eta.val < 1.0) {
            const double hg_val = std::hypot(h_base.val, gauss_conv.val);
            Dual hg{hg_val, 0.0};
            if (hg_val == 0.0) {
                if (h_base.dx != 0.0 || gauss_conv.dx != 0.0) return false;
            } else {
                hg.dx = (h_base.val * h_base.dx + gauss_conv.val * gauss_conv.dx) / hg_val;
            }
            if (!eval_voigt_dual(x_rel, n, hg, lor_conv, pt.more_accurate_voigt,
                                 pt.numerical_lor_gauss_conv, pt.force_positive_fwhm, tmp_buf.data(), x_rel_dx)) {
                return false;
            }
            const Dual w2 = Dual{1.0, 0.0} - eta;
            for (std::size_t i = 0; i < n; ++i) out[i] += w2 * tmp_buf[i];
        }
        return true;
    }
    if (pt.kind == PeakKind::SPV) {
        return eval_spv_dual(
            x_rel, n, pt.p[0] * lh_ratio, pt.p[1] * lh_ratio, pt.p[2], pt.p[3],
            pt.force_positive_fwhm, out, x_rel_dx);
    }
    return eval_spvii_dual(
        x_rel, n, pt.p[0] * lh_ratio, pt.p[1] * lh_ratio, pt.p[2], pt.p[3],
        pt.force_positive_fwhm, out, x_rel_dx);
}

}  // namespace

bool eval_unbuf_smooth_refl_dual_impl(
    const double* x_eval,
    std::size_t n_x,
    bool is_unif,
    double x0_g,
    double inv_dx,
    const Dual& th2_0,
    const Dual& th2_off,
    const Dual& intensity,
    double eff_pk_step,
    double loc_dx,
    bool unbounded_base,
    double rs_mm,
    std::size_t k_em,
    const Dual* em_th2_0,
    const double* em_w,
    const Dual* em_lor,
    const Dual* em_gauss,
    const double* lh_ratios,
    const PeakTypeDualData& pt,
    double* d_y_out,
    double ymin_on_ymax,
    double lam_ref,
    const double* em_lo
) {
    if (n_x == 0 || k_em == 0 || eff_pk_step <= 0.0) return false;
    if (intensity.val == 0.0 && intensity.dx == 0.0) return true;
    if (pt.numerical_area) return false;
    if ((pt.kind == PeakKind::SPV || pt.kind == PeakKind::SPVII || pt.kind == PeakKind::PVII)
        && (pt.lor_fwhm.val != 0.0 || pt.gauss_fwhm.val != 0.0 || pt.lor_fwhm.dx != 0.0 || pt.gauss_fwhm.dx != 0.0)) {
        return false;
    }

    PeakTypeData pt_prim{};
    pt_prim.kind = pt.kind;
    for (int i = 0; i < 4; ++i) pt_prim.p[i] = pt.p[i].val;
    pt_prim.lor_fwhm = pt.lor_fwhm.val;
    pt_prim.gauss_fwhm = pt.gauss_fwhm.val;
    pt_prim.more_accurate_voigt = pt.more_accurate_voigt;
    pt_prim.numerical_lor_gauss_conv = pt.numerical_lor_gauss_conv;
    pt_prim.force_positive_fwhm = pt.force_positive_fwhm;
    pt_prim.numerical_area = false;

    const double x_min = x_eval[0];
    const double x_max = x_eval[n_x - 1];
    const std::vector<ConvOpDesc> empty_ops;
    const double dx = eff_pk_step;
    const double inv_du = 1.0 / dx;

    std::vector<double> u_rel;
    std::vector<Dual> u_init;
    std::vector<Dual> tmp_buf;

    for (std::size_t k_line = 0; k_line < k_em; ++k_line) {
        const Dual th2_l0 = em_th2_0[k_line];
        if (!std::isfinite(th2_l0.val)) continue;
        const double w_k = em_w[k_line];
        if (w_k == 0.0) continue;
        const Dual tth_k = th2_l0 + th2_off;
        const Dual comp_lor = em_lor[k_line];
        const Dual comp_gauss = em_gauss[k_line];
        const double lh_ratio = lh_ratios[k_line];

        const bool unb = unbounded_base || (tth_k.val > 180.0);
        const double eff_ymin = (ymin_on_ymax > 0.0) ? ymin_on_ymax : 0.001;
        const double half_win = estimate_local_half_window(
            pt_prim, empty_ops, 0.0, comp_lor.val, comp_gauss.val, lh_ratio,
            tth_k.val, rs_mm, eff_ymin, unb, loc_dx);
        if (tth_k.val + half_win < x_min || tth_k.val - half_win > x_max) continue;

        auto [i_lo, i_hi] = fast_bounds(x_eval, n_x, tth_k.val - half_win, tth_k.val + half_win, is_unif, x0_g, inv_dx);
        if (i_hi <= i_lo) continue;

        const std::size_t n_loc = static_cast<std::size_t>(i_hi - i_lo);
        const double dx_eff = (n_loc >= 2) ? std::abs(x_eval[i_lo + 1] - x_eval[i_lo]) : ((loc_dx > 0.0) ? loc_dx : eff_pk_step);
        const double fwhm_eff = approx_peak_fwhm_cpp(pt_prim, comp_lor.val, comp_gauss.val, lh_ratio);

        // Check delta-peak degenerate case -> route to FD
        if (pt.kind == PeakKind::FP) {
            if (comp_lor.val + pt.lor_fwhm.val == 0.0 && comp_gauss.val == 0.0 && pt.gauss_fwhm.val == 0.0) {
                return false;
            }
        } else if (pt.kind == PeakKind::PV) {
            if (pt.p[0].val == 0.0 && pt.lor_fwhm.val == 0.0 && pt.gauss_fwhm.val == 0.0) {
                return false;
            }
        }

        // Direct analytical Dual evaluation for unbroadened PV, narrow FP, and wide SPV/PVII/SPVII (matches eval_unconvolved_peak_profile)
        if ((pt.kind == PeakKind::PV && comp_lor.val == 0.0 && comp_gauss.val == 0.0)
            || (pt.kind == PeakKind::FP && fwhm_eff < 1.0 * dx_eff)
            || ((pt.kind == PeakKind::SPV || pt.kind == PeakKind::PVII || pt.kind == PeakKind::SPVII) && fwhm_eff >= 2.0 * dx_eff)) {
            std::vector<double> x_rel_loc(n_loc);
            for (std::size_t q = 0; q < n_loc; ++q) {
                x_rel_loc[q] = x_eval[static_cast<std::size_t>(i_lo) + q] - tth_k.val;
            }
            Dual cl_eff = comp_lor;
            Dual cg_eff = comp_gauss;
            Dual pt_g_eff = pt.gauss_fwhm;
            Dual pt_l_eff = pt.lor_fwhm;
            const double g_scale = std::max({std::abs(cg_eff.val), std::abs(pt_g_eff.val), 1e-30});
            const double l_scale = std::max({std::abs(cl_eff.val), std::abs(pt_l_eff.val), 1e-30});
            if (std::abs(cg_eff.val) > 0.0 && std::abs(cg_eff.val) <= 1e-12 * l_scale) cg_eff = Dual{0.0, 0.0};
            if (std::abs(cl_eff.val) > 0.0 && std::abs(cl_eff.val) <= 1e-12 * g_scale) cl_eff = Dual{0.0, 0.0};
            if (std::abs(pt_g_eff.val) > 0.0 && std::abs(pt_g_eff.val) <= 1e-12 * l_scale) pt_g_eff = Dual{0.0, 0.0};
            if (std::abs(pt_l_eff.val) > 0.0 && std::abs(pt_l_eff.val) <= 1e-12 * g_scale) pt_l_eff = Dual{0.0, 0.0};
            PeakTypeDualData pt_eff = pt;
            pt_eff.gauss_fwhm = pt_g_eff;
            pt_eff.lor_fwhm = pt_l_eff;
            u_init.resize(n_loc);
            bool bin_avg_done = false;
            if (pt_eff.kind == PeakKind::FP) {
                auto abs_dual = [](const Dual& v) noexcept -> Dual {
                    return Dual{std::abs(v.val), (v.val >= 0.0) ? v.dx : -v.dx};
                };
                Dual l_conv_d = pt_eff.force_positive_fwhm ? abs_dual(pt_l_eff) : pt_l_eff;
                Dual g_conv_d = pt_eff.force_positive_fwhm ? abs_dual(pt_g_eff) : pt_g_eff;
                Dual c_lor_d = pt_eff.force_positive_fwhm ? abs_dual(cl_eff) : cl_eff;
                Dual c_gauss_d = pt_eff.force_positive_fwhm ? abs_dual(cg_eff) : cg_eff;
                Dual l_tot_d = l_conv_d + c_lor_d;
                Dual g_tot_d = Dual{std::hypot(g_conv_d.val, c_gauss_d.val), 0.0};
                if (g_tot_d.val > 0.0) {
                    g_tot_d.dx = (g_conv_d.val * g_conv_d.dx + c_gauss_d.val * c_gauss_d.dx) / g_tot_d.val;
                }
                if ((l_tot_d.val > 0.0 && g_tot_d.val == 0.0) || (g_tot_d.val > 0.0 && l_tot_d.val == 0.0)) {
                    std::vector<double> e_lo(n_loc), e_hi(n_loc), bw(n_loc);
                    if (n_loc == 1) {
                        const double dx0 = (loc_dx > 0.0) ? loc_dx : ((eff_pk_step > 0.0) ? eff_pk_step : 0.01);
                        e_lo[0] = x_rel_loc[0] + tth_k.val - th2_off.val - 0.5 * dx0;
                        e_hi[0] = x_rel_loc[0] + tth_k.val - th2_off.val + 0.5 * dx0;
                        bw[0] = dx0;
                    } else {
                        std::vector<double> xs(n_loc);
                        for (std::size_t q = 0; q < n_loc; ++q) xs[q] = x_eval[static_cast<std::size_t>(i_lo) + q] - th2_off.val;
                        e_lo[0] = xs[0] - 0.5 * (xs[1] - xs[0]);
                        for (std::size_t q = 1; q < n_loc; ++q) e_lo[q] = xs[q] - 0.5 * (xs[q] - xs[q - 1]);
                        for (std::size_t q = 0; q + 1 < n_loc; ++q) e_hi[q] = e_lo[q + 1];
                        e_hi[n_loc - 1] = xs[n_loc - 1] + 0.5 * (xs[n_loc - 1] - xs[n_loc - 2]);
                        for (std::size_t q = 0; q < n_loc; ++q) {
                            const double w = std::abs(e_hi[q] - e_lo[q]);
                            bw[q] = (w > 0.0) ? w : 1e-12;
                        }
                    }
                    const Dual x0_rel_d{th2_l0.val, tth_k.dx};
                    if (g_tot_d.val == 0.0) {
                        bin_avg_done = bin_avg_lorentzian_dual(e_lo.data(), e_hi.data(), bw.data(), n_loc, x0_rel_d, l_tot_d, u_init.data());
                    } else {
                        bin_avg_done = bin_avg_gaussian_dual(e_lo.data(), e_hi.data(), bw.data(), n_loc, x0_rel_d, g_tot_d, u_init.data());
                    }
                }
            }
            if (!bin_avg_done && !eval_peak_type_dual_rel(pt_eff, x_rel_loc.data(), n_loc, cl_eff, cg_eff, lh_ratio, u_init.data(), tmp_buf, -tth_k.dx)) {
                return false;
            }
            if (ymin_on_ymax > 0.0 && pt_eff.kind != PeakKind::FP) {
                bool has_yref = false;
                double yref = 0.0;
                if (k_em == 1) {
                    std::vector<double> x_loc_sh(n_loc);
                    for (std::size_t q = 0; q < n_loc; ++q) x_loc_sh[q] = x_eval[static_cast<std::size_t>(i_lo) + q] - th2_off.val;
                    std::tie(has_yref, yref) = compute_single_line_ymin_ref_peak_max(
                        x_loc_sh.data(), n_loc, th2_l0.val, eff_pk_step, rs_mm, rs_mm,
                        pt_prim, empty_ops, comp_lor.val, comp_gauss.val, lh_ratio,
                        ymin_on_ymax, nullptr, nullptr);
                } else if (em_lo != nullptr) {
                    std::vector<double> em_th_v(k_em), em_l_v(k_em), em_g_v(k_em);
                    for (std::size_t k = 0; k < k_em; ++k) {
                        em_th_v[k] = em_th2_0[k].val;
                        em_l_v[k] = em_lor[k].val;
                        em_g_v[k] = em_gauss[k].val;
                    }
                    std::tie(has_yref, yref) = compute_cluster_ymin_ref_peak_max(
                        k_line, k_em, em_lo, em_w, em_l_v.data(), em_g_v.data(),
                        lh_ratios, lam_ref, ymin_on_ymax, pt_prim, th2_l0.val);
                }
                double ref_max_g = 0.0;
                if (has_yref && yref > 0.0) {
                    ref_max_g = yref;
                } else {
                    const double zero_x = 0.0;
                    Dual pk0_d{};
                    if (eval_peak_type_dual_rel(pt_eff, &zero_x, 1, cl_eff, cg_eff, lh_ratio, &pk0_d, tmp_buf, 0.0)) {
                        ref_max_g = pk0_d.val;
                    }
                }
                if (ref_max_g > 0.0) {
                    const double thresh_g = ymin_on_ymax * ref_max_g;
                    for (std::size_t q = 0; q < n_loc; ++q) {
                        if (u_init[q].val < thresh_g) u_init[q] = Dual{0.0, 0.0};
                    }
                }
            }
            const Dual scale_wt = intensity * w_k;
            for (std::size_t q = 0; q < n_loc; ++q) {
                const Dual contrib = scale_wt * u_init[q];
                if (!std::isfinite(contrib.dx)) return false;
                d_y_out[static_cast<std::size_t>(i_lo) + q] += contrib.dx;
            }
            continue;
        }

        double x_out_min = x_eval[i_lo] - th2_off.val;
        double x_out_max = x_out_min;
        for (std::int64_t i = i_lo + 1; i < i_hi; ++i) {
            const double xv = x_eval[i] - th2_off.val;
            x_out_min = std::min(x_out_min, xv);
            x_out_max = std::max(x_out_max, xv);
        }

        double pad_deg = 0.0;
        if (pt.kind == PeakKind::FP || pt.kind == PeakKind::PV) {
            const double lor_w = (pt.kind == PeakKind::FP)
                ? std::abs(comp_lor.val + pt.lor_fwhm.val)
                : (std::abs(pt.lor_fwhm.val) + std::abs(pt.p[0].val));
            if (lor_w > 0.0) {
                pad_deg = std::max(
                    pad_deg,
                    (th2_l0.val > 180.0 || lor_w > 5.0)
                        ? std::min(25.0 * lor_w, 5000.0 * dx)
                        : std::min(25.0 * lor_w, 20.0));
            }
        }
        const double span_lo = std::min(x_out_min, th2_l0.val - 2.0) - pad_deg;
        const double span_hi = std::max(x_out_max, th2_l0.val + 2.0) + pad_deg;
        const std::int64_t n_lo = static_cast<std::int64_t>(std::ceil((th2_l0.val - span_lo) / dx));
        const std::int64_t n_hi = static_cast<std::int64_t>(std::ceil((span_hi - th2_l0.val) / dx));
        const std::size_t n_u = static_cast<std::size_t>(n_lo + n_hi + 1);
        if (n_u < 2) return false;

        u_rel.resize(n_u);
        for (std::int64_t i = -n_lo; i <= n_hi; ++i) {
            u_rel[static_cast<std::size_t>(i + n_lo)] = static_cast<double>(i) * dx;
        }
        u_init.resize(n_u);

        // Apply exact threshold zeroing from eval_base_peak_grid_impl
        Dual cl_eff = comp_lor;
        Dual cg_eff = comp_gauss;
        Dual pt_g_eff = pt.gauss_fwhm;
        Dual pt_l_eff = pt.lor_fwhm;
        const double g_scale = std::max({std::abs(cg_eff.val), std::abs(pt_g_eff.val), 1e-30});
        const double l_scale = std::max({std::abs(cl_eff.val), std::abs(pt_l_eff.val), 1e-30});
        if (std::abs(cg_eff.val) > 0.0 && std::abs(cg_eff.val) <= 1e-12 * l_scale) cg_eff = Dual{0.0, 0.0};
        if (std::abs(cl_eff.val) > 0.0 && std::abs(cl_eff.val) <= 1e-12 * g_scale) cl_eff = Dual{0.0, 0.0};
        if (std::abs(pt_g_eff.val) > 0.0 && std::abs(pt_g_eff.val) <= 1e-12 * l_scale) pt_g_eff = Dual{0.0, 0.0};
        if (std::abs(pt_l_eff.val) > 0.0 && std::abs(pt_l_eff.val) <= 1e-12 * g_scale) pt_l_eff = Dual{0.0, 0.0};

        PeakTypeDualData pt_eff = pt;
        pt_eff.gauss_fwhm = pt_g_eff;
        pt_eff.lor_fwhm = pt_l_eff;

        if (!eval_peak_type_dual_rel(pt_eff, u_rel.data(), n_u, cl_eff, cg_eff, lh_ratio, u_init.data(), tmp_buf)) {
            return false;
        }

        Dual pre_s{0.0, 0.0};
        for (std::size_t i = 0; i < n_u; ++i) pre_s += u_init[i];
        const Dual pre_area = pre_s * dx;
        if (pre_area.val <= 0.0) return false;

        if (ymin_on_ymax > 0.0) {
            bool has_yref = false;
            double yref = 0.0;
            if (k_em == 1) {
                const std::size_t n_loc = static_cast<std::size_t>(i_hi - i_lo);
                std::vector<double> x_loc_shifted(n_loc);
                for (std::size_t q = 0; q < n_loc; ++q) {
                    x_loc_shifted[q] = x_eval[static_cast<std::size_t>(i_lo) + q] - th2_off.val;
                }
                std::tie(has_yref, yref) = compute_single_line_ymin_ref_peak_max(
                    x_loc_shifted.data(), n_loc, th2_l0.val, eff_pk_step, rs_mm, rs_mm,
                    pt_prim, empty_ops, comp_lor.val, comp_gauss.val, lh_ratio,
                    ymin_on_ymax, nullptr, nullptr);
            } else if (em_lo != nullptr) {
                std::vector<double> em_th_v(k_em), em_l_v(k_em), em_g_v(k_em);
                for (std::size_t k = 0; k < k_em; ++k) {
                    em_th_v[k] = em_th2_0[k].val;
                    em_l_v[k] = em_lor[k].val;
                    em_g_v[k] = em_gauss[k].val;
                }
                std::tie(has_yref, yref) = compute_cluster_ymin_ref_peak_max(
                    k_line, k_em, em_lo, em_w, em_l_v.data(), em_g_v.data(),
                    lh_ratios, lam_ref, ymin_on_ymax, pt_prim, th2_l0.val);
            }
            double ref_max_g = 0.0;
            if (has_yref && yref > 0.0) {
                ref_max_g = yref;
            } else {
                for (std::size_t i = 0; i < n_u; ++i) ref_max_g = std::max(ref_max_g, u_init[i].val);
            }
            const double thresh_g = ymin_on_ymax * ref_max_g;
            if (thresh_g > 0.0 && pre_area.val > 1e-30) {
                if (dx <= 0.005) {
                    const double lo = 0.95 * thresh_g;
                    const double span = 1.05 * thresh_g - lo;
                    if (span > 0.0) {
                        const double inv_sp = 1.0 / span;
                        for (std::size_t i = 0; i < n_u; ++i) {
                            if (u_init[i].val <= lo) {
                                u_init[i] = Dual{0.0, 0.0};
                            } else if (u_init[i].val < 1.05 * thresh_g) {
                                const Dual t = (u_init[i] - lo) * inv_sp;
                                u_init[i] *= t * t * (Dual{3.0, 0.0} - Dual{2.0, 0.0} * t);
                            }
                        }
                    } else {
                        for (std::size_t i = 0; i < n_u; ++i) {
                            if (u_init[i].val < thresh_g) u_init[i] = Dual{0.0, 0.0};
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < n_u; ++i) {
                        if (u_init[i].val < thresh_g) u_init[i] = Dual{0.0, 0.0};
                    }
                }
                double post_s = 0.0;
                for (std::size_t i = 0; i < n_u; ++i) post_s += u_init[i].val;
                if (post_s * dx <= 0.0) return false;
            }
        }

        const Dual inv_area = Dual{1.0, 0.0} / pre_area;
        for (std::size_t i = 0; i < n_u; ++i) u_init[i] *= inv_area;

        const Dual u_min = th2_l0 - static_cast<double>(n_lo) * dx;
        const Dual u_max = th2_l0 + static_cast<double>(n_hi) * dx;
        const std::size_t m_last = n_u - 1;
        const double m_last_d = static_cast<double>(m_last);
        const Dual scale_wt = intensity * w_k;

        for (std::int64_t i = i_lo; i < i_hi; ++i) {
            const Dual xq = Dual{x_eval[i], 0.0} - th2_off;
            if (xq.val < u_min.val || xq.val > u_max.val) continue;
            const Dual pos = (xq - u_min) * inv_du;
            Dual val{};
            if (pos.val <= 0.0) {
                val = u_init[0];
            } else if (pos.val >= m_last_d) {
                val = u_init[m_last];
            } else {
                const std::size_t idx = static_cast<std::size_t>(pos.val);
                if (idx >= m_last) {
                    val = u_init[m_last];
                } else {
                    const Dual frac = pos - static_cast<double>(idx);
                    val = u_init[idx] * (Dual{1.0, 0.0} - frac) + u_init[idx + 1] * frac;
                }
            }
            const Dual contrib = scale_wt * val;
            if (!std::isfinite(contrib.dx)) return false;
            d_y_out[static_cast<std::size_t>(i)] += contrib.dx;
        }
    }
    return true;
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> synthesize_reflection_basis(
    std::int64_t n_x,
    const NbArray1DConst<std::int32_t>& refl_idx,
    const NbArray1DConst<std::int32_t>& i_lo,
    const NbArray1DConst<std::int32_t>& i_hi,
    const NbArray1DConst<std::int64_t>& prof_offs,
    const NbArray1DConst<double>& prof_flat,
    const NbArray1DConst<double>& eff_intensities,
    double phase_scale,
    const std::optional<NbArray1DConst<double>>& scale_x_opt) {
    if (n_x < 0) {
        throw std::invalid_argument("n_x must be non-negative");
    }
    const std::size_t n_slices = refl_idx.shape(0);
    if (i_lo.shape(0) != n_slices || i_hi.shape(0) != n_slices || prof_offs.shape(0) != n_slices + 1) {
        throw std::invalid_argument("ReflectionBasis array shapes mismatch");
    }
    const std::int64_t n_refl = static_cast<std::int64_t>(eff_intensities.shape(0));
    const bool has_sx = scale_x_opt.has_value();
    if (has_sx && static_cast<std::int64_t>(scale_x_opt->shape(0)) != n_x) {
        throw std::invalid_argument("scale_x length mismatch with n_x");
    }

    auto out_buf = make_numpy_1d<double>(static_cast<std::size_t>(n_x));
    double* out_ptr = out_buf.data();
    std::fill(out_ptr, out_ptr + n_x, 0.0);
    if (n_x == 0 || n_slices == 0 || phase_scale == 0.0) {
        return out_buf;
    }

    const std::int32_t* r_ptr = refl_idx.data();
    const std::int32_t* lo_ptr = i_lo.data();
    const std::int32_t* hi_ptr = i_hi.data();
    const std::int64_t* off_ptr = prof_offs.data();
    const double* pf_ptr = prof_flat.data();
    const double* ik_ptr = eff_intensities.data();
    const double* sx_ptr = has_sx ? scale_x_opt->data() : nullptr;
    const std::int64_t n_flat = static_cast<std::int64_t>(prof_flat.shape(0));

    {
        nb::gil_scoped_release release;
        const std::int64_t total_nnz = off_ptr[n_slices];
#ifdef _OPENMP
        const int max_t = std::min(4, clamp_threads());
        if (max_t > 1 && n_slices >= 64 && total_nnz >= 131072 && n_x >= static_cast<std::int64_t>(max_t)) {
#pragma omp parallel num_threads(max_t)
            {
                const int tid = omp_get_thread_num();
                const std::int64_t t_lo = (n_x * static_cast<std::int64_t>(tid)) / static_cast<std::int64_t>(max_t);
                const std::int64_t t_hi = (n_x * static_cast<std::int64_t>(tid + 1)) / static_cast<std::int64_t>(max_t);
                if (t_hi > t_lo) {
                    for (std::size_t s = 0; s < n_slices; ++s) {
                        const std::int32_t rk = r_ptr[s];
                        if (rk < 0 || rk >= n_refl) continue;
                        const double amp = phase_scale * ik_ptr[rk];
                        if (amp == 0.0) continue;
                        const std::int64_t ilo = static_cast<std::int64_t>(lo_ptr[s]);
                        const std::int64_t ihi = static_cast<std::int64_t>(hi_ptr[s]);
                        const std::int64_t p0 = off_ptr[s];
                        const std::int64_t p1 = off_ptr[s + 1];
                        const std::int64_t len = ihi - ilo;
                        if (ilo < 0 || ihi > n_x || len <= 0 || p0 < 0 || p1 > n_flat || (p1 - p0) != len) continue;
                        const std::int64_t ov_lo = std::max(t_lo, ilo);
                        const std::int64_t ov_hi = std::min(t_hi, ihi);
                        if (ov_hi > ov_lo) {
                            const double* src = pf_ptr + p0 + (ov_lo - ilo);
                            double* dst = out_ptr + ov_lo;
                            const std::int64_t ov_len = ov_hi - ov_lo;
                            for (std::int64_t j = 0; j < ov_len; ++j) {
                                dst[j] += amp * src[j];
                            }
                        }
                    }
                }
            }
        } else
#endif
        {
            for (std::size_t s = 0; s < n_slices; ++s) {
                const std::int32_t rk = r_ptr[s];
                if (rk < 0 || rk >= n_refl) continue;
                const double amp = phase_scale * ik_ptr[rk];
                if (amp == 0.0) continue;
                const std::int64_t ilo = static_cast<std::int64_t>(lo_ptr[s]);
                const std::int64_t ihi = static_cast<std::int64_t>(hi_ptr[s]);
                const std::int64_t p0 = off_ptr[s];
                const std::int64_t p1 = off_ptr[s + 1];
                const std::int64_t len = ihi - ilo;
                if (ilo < 0 || ihi > n_x || len <= 0 || p0 < 0 || p1 > n_flat || (p1 - p0) != len) continue;
                const double* src = pf_ptr + p0;
                double* dst = out_ptr + ilo;
                for (std::int64_t j = 0; j < len; ++j) {
                    dst[j] += amp * src[j];
                }
            }
        }
        if (has_sx) {
            for (std::int64_t i = 0; i < n_x; ++i) {
                out_ptr[i] *= sx_ptr[i];
            }
        }
    }
    return out_buf;
}

nb::tuple compute_r_bragg_packed_native(
    std::int64_t n_refl,
    const NbArray1DConst<std::int32_t>& refl_idx,
    const NbArray1DConst<std::int32_t>& i_lo,
    const NbArray1DConst<std::int32_t>& i_hi,
    const NbArray1DConst<std::int64_t>& prof_offs,
    const NbArray1DConst<double>& prof_flat,
    const NbArray1DConst<double>& base_intensities,
    const NbArray1DConst<double>& pos_eff,
    const NbArray1DConst<double>& ratio_eff,
    double phase_scale
) {
    if (n_refl < 0) {
        throw std::invalid_argument("n_refl must be non-negative");
    }
    const std::size_t n_slices = refl_idx.shape(0);
    if (i_lo.shape(0) != n_slices || i_hi.shape(0) != n_slices || prof_offs.shape(0) != n_slices + 1) {
        throw std::invalid_argument("ReflectionBasis array shapes mismatch");
    }
    const std::size_t n_x = pos_eff.shape(0);
    if (ratio_eff.shape(0) != n_x) {
        throw std::invalid_argument("pos_eff and ratio_eff length mismatch");
    }
    const std::int64_t n_bi = static_cast<std::int64_t>(base_intensities.shape(0));
    auto i_calc_buf = make_numpy_1d<double>(static_cast<std::size_t>(n_refl));
    auto i_obs_buf = make_numpy_1d<double>(static_cast<std::size_t>(n_refl));
    double* ic_ptr = i_calc_buf.data();
    double* io_ptr = i_obs_buf.data();
    std::fill(ic_ptr, ic_ptr + n_refl, 0.0);
    std::fill(io_ptr, io_ptr + n_refl, 0.0);
    if (n_refl == 0 || n_slices == 0 || n_x == 0 || phase_scale == 0.0) {
        return nb::make_tuple(i_calc_buf, i_obs_buf);
    }

    const std::int32_t* r_ptr = refl_idx.data();
    const std::int32_t* lo_ptr = i_lo.data();
    const std::int32_t* hi_ptr = i_hi.data();
    const std::int64_t* off_ptr = prof_offs.data();
    const double* pf_ptr = prof_flat.data();
    const double* bi_ptr = base_intensities.data();
    const double* pos_ptr = pos_eff.data();
    const double* rat_ptr = ratio_eff.data();
    const std::int64_t n_flat = static_cast<std::int64_t>(prof_flat.shape(0));
    const std::int64_t nx_i = static_cast<std::int64_t>(n_x);

    {
        nb::gil_scoped_release release;
        for (std::size_t s = 0; s < n_slices; ++s) {
            const std::int32_t rk = r_ptr[s];
            if (rk < 0 || rk >= n_refl || rk >= n_bi) continue;
            const double amp = phase_scale * bi_ptr[rk];
            if (amp == 0.0) continue;
            const std::int64_t ilo = static_cast<std::int64_t>(lo_ptr[s]);
            const std::int64_t ihi = static_cast<std::int64_t>(hi_ptr[s]);
            const std::int64_t p0 = off_ptr[s];
            const std::int64_t p1 = off_ptr[s + 1];
            const std::int64_t len = ihi - ilo;
            if (ilo < 0 || ihi > nx_i || len <= 0 || p0 < 0 || p1 > n_flat || (p1 - p0) != len) continue;
            const double* __restrict src = pf_ptr + p0;
            const double* __restrict m_sl = pos_ptr + ilo;
            const double* __restrict r_sl = rat_ptr + ilo;
            double dc = 0.0;
            double do_v = 0.0;
            for (std::int64_t j = 0; j < len; ++j) {
                const double pv = amp * src[j];
                dc += pv * m_sl[j];
                do_v += pv * r_sl[j];
            }
            ic_ptr[rk] += dc;
            io_ptr[rk] += do_v;
        }
    }
    return nb::make_tuple(i_calc_buf, i_obs_buf);
}

void apply_del_approx_transfers_native(
    const NbArray1DConst<std::int64_t>& src_arr,
    const NbArray1DConst<std::int64_t>& d1_arr,
    const NbArray1DConst<std::int64_t>& d2_arr,
    const NbArray1DConst<double>& w1_arr,
    nb::ndarray<double, nb::ndim<2>, nb::c_contig>& dI_mat
) {
    const std::size_t n_tr = src_arr.shape(0);
    if (d1_arr.shape(0) != n_tr || d2_arr.shape(0) != n_tr || w1_arr.shape(0) != n_tr) {
        throw std::invalid_argument("del_approx transfer arrays length mismatch");
    }
    const std::size_t n_cols = dI_mat.shape(0);
    const std::int64_t n_refl = static_cast<std::int64_t>(dI_mat.shape(1));
    if (n_tr == 0 || n_cols == 0 || n_refl == 0) {
        return;
    }
    const std::int64_t* s_ptr = src_arr.data();
    const std::int64_t* d1_ptr = d1_arr.data();
    const std::int64_t* d2_ptr = d2_arr.data();
    const double* w_ptr = w1_arr.data();
    double* mat_ptr = dI_mat.data();
    nb::gil_scoped_release release;
    for (std::size_t c = 0; c < n_cols; ++c) {
        double* row = mat_ptr + c * static_cast<std::size_t>(n_refl);
        for (std::size_t k = 0; k < n_tr; ++k) {
            const std::int64_t s = s_ptr[k];
            const std::int64_t d1 = d1_ptr[k];
            const std::int64_t d2 = d2_ptr[k];
            if (s < 0 || s >= n_refl || d1 < 0 || d1 >= n_refl || d2 < 0 || d2 >= n_refl) continue;
            const double v = row[s];
            if (v != 0.0) {
                const double w = w_ptr[k];
                row[d1] += w * v;
                row[d2] += (1.0 - w) * v;
                row[s] = 0.0;
            }
        }
    }
}

void apply_del_approx_transfers_1d_native(
    const NbArray1DConst<std::int64_t>& src_arr,
    const NbArray1DConst<std::int64_t>& d1_arr,
    const NbArray1DConst<std::int64_t>& d2_arr,
    const NbArray1DConst<double>& w1_arr,
    nb::ndarray<double, nb::ndim<1>, nb::c_contig>& vec
) {
    const std::size_t n_tr = src_arr.shape(0);
    if (d1_arr.shape(0) != n_tr || d2_arr.shape(0) != n_tr || w1_arr.shape(0) != n_tr) {
        throw std::invalid_argument("del_approx transfer arrays length mismatch");
    }
    const std::int64_t n_refl = static_cast<std::int64_t>(vec.shape(0));
    if (n_tr == 0 || n_refl == 0) {
        return;
    }
    const std::int64_t* s_ptr = src_arr.data();
    const std::int64_t* d1_ptr = d1_arr.data();
    const std::int64_t* d2_ptr = d2_arr.data();
    const double* w_ptr = w1_arr.data();
    double* row = vec.data();
    nb::gil_scoped_release release;
    for (std::size_t k = 0; k < n_tr; ++k) {
        const std::int64_t s = s_ptr[k];
        const std::int64_t d1 = d1_ptr[k];
        const std::int64_t d2 = d2_ptr[k];
        if (s < 0 || s >= n_refl || d1 < 0 || d1 >= n_refl || d2 < 0 || d2 >= n_refl) continue;
        const double v = row[s];
        if (v != 0.0) {
            const double w = w_ptr[k];
            row[d1] += w * v;
            row[d2] += (1.0 - w) * v;
            row[s] = 0.0;
        }
    }
}

void register_physics_kernels(nb::module_& m_physics) {
    m_physics.def("batch_pb_synthesize", &batch_pb_synthesize,
                  nb::arg("x_eval").noconvert(),
                  nb::arg("th2_src").noconvert(),
                  nb::arg("th2_off").noconvert(),
                  nb::arg("weights").noconvert(),
                  nb::arg("i_lo").noconvert(),
                  nb::arg("i_hi").noconvert(),
                  nb::arg("lo_row").noconvert(),
                  nb::arg("hi_row").noconvert(),
                  nb::arg("t_arr").noconvert(),
                  nb::arg("prof_mat").noconvert(),
                  nb::arg("u0"), nb::arg("u_max"), nb::arg("inv_dx"),
                  nb::arg("y_calc").noconvert());

    m_physics.def("batch_pb_synthesize_slices", &batch_pb_synthesize_slices,
                  nb::arg("x_eval").noconvert(),
                  nb::arg("th2_src").noconvert(),
                  nb::arg("th2_off").noconvert(),
                  nb::arg("weights").noconvert(),
                  nb::arg("i_lo").noconvert(),
                  nb::arg("i_hi").noconvert(),
                  nb::arg("lo_row").noconvert(),
                  nb::arg("hi_row").noconvert(),
                  nb::arg("t_arr").noconvert(),
                  nb::arg("prof_mat").noconvert(),
                  nb::arg("u0"), nb::arg("u_max"), nb::arg("inv_dx"),
                  nb::arg("dst_off").noconvert(),
                  nb::arg("flat_bufs").noconvert());

    m_physics.def("batch_pb_synthesize_slices_multi", &batch_pb_synthesize_slices_multi,
                  nb::arg("x_eval").noconvert(),
                  nb::arg("th2_src").noconvert(),
                  nb::arg("th2_off").noconvert(),
                  nb::arg("weights").noconvert(),
                  nb::arg("i_lo").noconvert(),
                  nb::arg("i_hi").noconvert(),
                  nb::arg("lo_row").noconvert(),
                  nb::arg("hi_row").noconvert(),
                  nb::arg("t_arr").noconvert(),
                  nb::arg("job_idx").noconvert(),
                  nb::arg("out_idx").noconvert(),
                  nb::arg("dst_off").noconvert(),
                  nb::arg("prof_mats"),
                  nb::arg("job_u0").noconvert(),
                  nb::arg("job_umax").noconvert(),
                  nb::arg("job_invdx").noconvert(),
                  nb::arg("n_out"),
                  nb::arg("flat_bufs").noconvert());

    m_physics.def("build_peak_buffer_entries", &build_peak_buffer_entries,
                  nb::arg("th2_anchors").noconvert(),
                  nb::arg("rel_u").noconvert(),
                  nb::arg("peak_calc_step"),
                  nb::arg("rs_mm"),
                  nb::arg("rp_mm"),
                  nb::arg("lam_ref"),
                  nb::arg("ymin_on_ymax"),
                  nb::arg("peak_kind"),
                  nb::arg("force_positive_fwhm"),
                  nb::arg("more_accurate_voigt"),
                  nb::arg("numerical_lor_gauss_conv"),
                  nb::arg("numerical_area"),
                  nb::arg("pt_params").noconvert(),
                  nb::arg("pt_lor_fwhm").noconvert(),
                  nb::arg("pt_gauss_fwhm").noconvert(),
                  nb::arg("em_lo").noconvert(),
                  nb::arg("em_la").noconvert(),
                  nb::arg("em_lh").noconvert(),
                  nb::arg("em_lg").noconvert(),
                  nb::arg("cluster_idx").noconvert(),
                  nb::arg("anchor_em_idx"),
                  nb::arg("no_th_dependence"),
                  nb::arg("op_offsets").noconvert(),
                  nb::arg("op_kinds").noconvert(),
                  nb::arg("op_f64").noconvert(),
                  nb::arg("op_i32").noconvert(),
                  nb::arg("shat_intervals").noconvert(),
                  nb::arg("em_lo_anchors").none() = nb::none());

    m_physics.def("synthesize_phase_unbuffered", &synthesize_phase_unbuffered,
                  nb::arg("x_eval").noconvert(),
                  nb::arg("th2_0").noconvert(),
                  nb::arg("th2_off").noconvert(),
                  nb::arg("intensities").noconvert(),
                  nb::arg("pk_steps").noconvert(),
                  nb::arg("loc_dxs").noconvert(),
                  nb::arg("unbounded_x").noconvert(),
                  nb::arg("rs_mm"), nb::arg("rp_mm"), nb::arg("lam_ref"), nb::arg("ymin_on_ymax"),
                  nb::arg("em_th2_0").noconvert(),
                  nb::arg("em_w").noconvert(),
                  nb::arg("em_lor").noconvert(),
                  nb::arg("em_gauss").noconvert(),
                  nb::arg("lh_ratios").noconvert(),
                  nb::arg("em_lo").noconvert(),
                  nb::arg("peak_kind"),
                  nb::arg("force_positive_fwhm"),
                  nb::arg("more_accurate_voigt"),
                  nb::arg("numerical_lor_gauss_conv"),
                  nb::arg("numerical_area"),
                  nb::arg("pt_params").noconvert(),
                  nb::arg("pt_lor_fwhm").noconvert(),
                  nb::arg("pt_gauss_fwhm").noconvert(),
                  nb::arg("op_offsets").noconvert(),
                  nb::arg("op_kinds").noconvert(),
                  nb::arg("op_f64").noconvert(),
                  nb::arg("op_i32").noconvert(),
                  nb::arg("shat_intervals").noconvert(),
                  nb::arg("has_abs_edge"),
                  nb::arg("abs_edge_params").noconvert(),
                  nb::arg("wppm_offsets").noconvert(),
                  nb::arg("wppm_kinds").noconvert(),
                  nb::arg("wppm_params").noconvert(),
                  nb::arg("wppm_correct_is").noconvert(),
                  nb::arg("y_calc").noconvert(),
                  nb::arg("pre_kern_offs").none() = nb::none(),
                  nb::arg("pre_kern_weights").none() = nb::none(),
                  nb::arg("pre_kern_meta").none() = nb::none());

    m_physics.def("evaluate_reflection_basis_native", &evaluate_reflection_basis_native,
                  nb::arg("x_eval").noconvert(),
                  nb::arg("refl_indices_in").noconvert(),
                  nb::arg("th2_0").noconvert(),
                  nb::arg("th2_off").noconvert(),
                  nb::arg("spks").noconvert(),
                  nb::arg("pk_steps").noconvert(),
                  nb::arg("loc_dxs").noconvert(),
                  nb::arg("unbounded_x").noconvert(),
                  nb::arg("rs_mm"), nb::arg("rp_mm"), nb::arg("lam_ref"), nb::arg("ymin_on_ymax"),
                  nb::arg("em_th2_0").noconvert(),
                  nb::arg("em_w").noconvert(),
                  nb::arg("em_lor").noconvert(),
                  nb::arg("em_gauss").noconvert(),
                  nb::arg("lh_ratios").noconvert(),
                  nb::arg("em_lo").noconvert(),
                  nb::arg("peak_kind"),
                  nb::arg("force_positive_fwhm"),
                  nb::arg("more_accurate_voigt"),
                  nb::arg("numerical_lor_gauss_conv"),
                  nb::arg("numerical_area"),
                  nb::arg("pt_params").noconvert(),
                  nb::arg("pt_lor_fwhm").noconvert(),
                  nb::arg("pt_gauss_fwhm").noconvert(),
                  nb::arg("op_offsets").noconvert(),
                  nb::arg("op_kinds").noconvert(),
                  nb::arg("op_f64").noconvert(),
                  nb::arg("op_i32").noconvert(),
                  nb::arg("shat_intervals").noconvert(),
                  nb::arg("has_abs_edge"),
                  nb::arg("abs_edge_params").noconvert(),
                  nb::arg("wppm_offsets").noconvert(),
                  nb::arg("wppm_kinds").noconvert(),
                  nb::arg("wppm_params").noconvert(),
                  nb::arg("wppm_correct_is").noconvert(),
                  nb::arg("pre_kern_offs").none() = nb::none(),
                  nb::arg("pre_kern_weights").none() = nb::none(),
                  nb::arg("pre_kern_meta").none() = nb::none());

    m_physics.def("faddeeva_re", &faddeeva_re_batch,
                  nb::arg("z_re").noconvert(), nb::arg("z_im").noconvert());
    m_physics.def("voigt_profile_batch", &voigt_profile_batch,
                  nb::arg("x").noconvert(), nb::arg("x0"), nb::arg("g_fwhm"), nb::arg("l_fwhm"),
                  nb::arg("more_accurate_voigt") = false,
                  nb::arg("force_positive_fwhm") = false,
                  nb::arg("numerical_area") = false);
    m_physics.def("axial_conv_kernel_native", &axial_conv_kernel_native,
                  nb::arg("two_theta_deg"), nb::arg("lf"), nb::arg("ls"), nb::arg("lr"), nb::arg("dx"),
                  nb::arg("psol") = 0.0, nb::arg("has_psol") = false,
                  nb::arg("ssol") = 0.0, nb::arg("has_ssol") = false,
                  nb::arg("rs") = 217.5, nb::arg("rp") = -1.0,
                  nb::arg("axial_n_beta") = 30, nb::arg("need_raw_weight_sum") = true);
    m_physics.def("capillary_kernel_native", &capillary_kernel_native,
                  nb::arg("two_theta_deg"), nb::arg("diameter_mm"), nb::arg("u_cm_inv"), nb::arg("dx"),
                  nb::arg("rs") = 217.5, nb::arg("beam_mode") = 0,
                  nb::arg("normalize") = true, nb::arg("apply_attenuation") = false,
                  nb::arg("discrete_step_scaling") = false);
    m_physics.def("lpsd_kernel_native", &lpsd_kernel_native,
                  nb::arg("two_theta_deg"), nb::arg("th2_range_deg"), nb::arg("eq_div_deg"),
                  nb::arg("eq_sample_len_mm"), nb::arg("dx"), nb::arg("rs") = 217.5,
                  nb::arg("beam_spill_correct_intensity") = false);
    m_physics.def("bin_ud_kernel_trapezoids_native", &bin_ud_kernel_trapezoids_native,
                  nb::arg("x0_v").noconvert(), nb::arg("x1_v").noconvert(), nb::arg("sl_v").noconvert(),
                  nb::arg("f0_v").noconvert(), nb::arg("f1_v").noconvert(),
                  nb::arg("dx_f"), nb::arg("j_min"), nb::arg("n_vals"));
    m_physics.def("ab_cyl_corr_batch", &ab_cyl_corr_batch, nb::arg("mu_r").noconvert());
    m_physics.def("al_cyl_corr_batch", &al_cyl_corr_batch, nb::arg("mu_r").noconvert());
    m_physics.def("project_emission_d_spacings", &project_emission_d_spacings,
                  nb::arg("d_arr").noconvert(), nb::arg("lo").noconvert(),
                  nb::arg("lh").noconvert(), nb::arg("lg").noconvert(),
                  nb::arg("lam_ref"), nb::arg("no_th_dependence"));
    m_physics.def("project_emission_two_thetas", &project_emission_two_thetas,
                  nb::arg("th2_arr").noconvert(), nb::arg("lo").noconvert(),
                  nb::arg("lh").noconvert(), nb::arg("lg").noconvert(),
                  nb::arg("lam_ref"), nb::arg("no_th_dependence"));
    m_physics.def("ft_conv_kernel_from_spec", &ft_conv_kernel_from_spec,
                  nb::arg("h_spec_re").noconvert(),
                  nb::arg("h_spec_im").none() = nb::none(),
                  nb::arg("n_fft"), nb::arg("crop_half"), nb::arg("dx_f"));
    m_physics.def("ft_conv_kernels_batch_from_spec", &ft_conv_kernels_batch_from_spec,
                  nb::arg("h_spec_re_mat").noconvert(),
                  nb::arg("n_fft"), nb::arg("crop_half"), nb::arg("dx_f"),
                  nb::arg("ft_min") = 0.0, nb::arg("normalize_dc") = true,
                  nb::arg("crop_half_arr").none() = nb::none());
    m_physics.def("ft_conv_kernels_packed_from_spec", &ft_conv_kernels_packed_from_spec,
                  nb::arg("h_spec_re_mat").noconvert(),
                  nb::arg("n_fft"), nb::arg("crop_half_arr").noconvert(), nb::arg("dx_f"),
                  nb::arg("ft_min") = 0.0, nb::arg("normalize_dc") = true);
    m_physics.def("ft_conv_kernels_packed_from_spec_multi", &ft_conv_kernels_packed_from_spec_multi,
                  nb::arg("h_spec_re_mat").noconvert(),
                  nb::arg("n_fft"), nb::arg("crop_half_arr").noconvert(), nb::arg("dx_f"),
                  nb::arg("ft_min_arr").noconvert(), nb::arg("normalize_dc") = true);
    m_physics.def("convolve_with_kernel_native", &convolve_with_kernel_native,
                  nb::arg("y").noconvert(), nb::arg("weights").noconvert(), nb::arg("origin_idx"));
    m_physics.def("wppm_ln_normal_shape_ft", &wppm_ln_normal_shape_ft,
                  nb::arg("l_nm").noconvert(), nb::arg("mu"), nb::arg("sigma"), nb::arg("kc"),
                  nb::arg("h0"), nb::arg("h1"), nb::arg("h2"), nb::arg("h3"), nb::arg("l_max"));
    m_physics.def("wppm_ft_conv_re_im_native", &wppm_ft_conv_re_im_native,
                  nb::arg("x").noconvert(), nb::arg("y").noconvert(),
                  nb::arg("x0"), nb::arg("lam_a"), nb::arg("l_max"), nb::arg("th2_range"),
                  nb::arg("min_th2"), nb::arg("break_on_small"), nb::arg("correct_is"),
                  nb::arg("ft_min"), nb::arg("normalize"), nb::arg("shape_kind"),
                  nb::arg("shape_params").noconvert(),
                  nb::arg("custom_re").none() = nb::none(),
                  nb::arg("custom_im").none() = nb::none());
    m_physics.def("wppm_prepare_s_grid", &wppm_prepare_s_grid,
                  nb::arg("x").noconvert(), nb::arg("y").noconvert(),
                  nb::arg("x0"), nb::arg("lam_a"), nb::arg("l_max"),
                  nb::arg("th2_range"), nb::arg("min_th2"));
    m_physics.def("wppm_finish_s_conv", &wppm_finish_s_conv,
                  nb::arg("x").noconvert(), nb::arg("dx"), nb::arg("lam_a"),
                  nb::arg("out_lo"), nb::arg("out_hi"), nb::arg("n_fft"),
                  nb::arg("s_grid").noconvert(),
                  nb::arg("y_s_rfft_re").noconvert(), nb::arg("y_s_rfft_im").noconvert(),
                  nb::arg("h_re").noconvert(), nb::arg("h_im").none() = nb::none(),
                  nb::arg("break_on_small"), nb::arg("correct_is"),
                  nb::arg("ft_min"), nb::arg("normalize"), nb::arg("area_in"));
    m_physics.def("compute_structure_factors_batch", &compute_structure_factors_batch,
                  nb::arg("hkl_mat").noconvert(),
                  nb::arg("s2_vals").noconvert(),
                  nb::arg("q_cart").noconvert(),
                  nb::arg("all_orbits").noconvert(),
                  nb::arg("site_orbit_offsets").noconvert(),
                  nb::arg("site_is_aniso").noconvert(),
                  nb::arg("site_beq").noconvert(),
                  nb::arg("all_u_stack").noconvert(),
                  nb::arg("site_f_re").noconvert(),
                  nb::arg("site_f_im").noconvert(),
                  nb::arg("flack"),
                  nb::arg("merge_friedel"),
                  nb::arg("ignore_friedel_mode"),
                  nb::arg("compute_grad") = false,
                  nb::arg("all_rot_stack").none() = nb::none(),
                  nb::arg("site_p_xyz").none() = nb::none(),
                  nb::arg("site_p_adp").none() = nb::none(),
                  nb::arg("compute_u6") = true,
                  nb::arg("in_base_cache").none() = nb::none(),
                  nb::arg("return_base_cache") = false,
                  nb::arg("in_stack_cache").none() = nb::none(),
                  nb::arg("return_stack_cache") = false,
                  nb::arg("compute_site_grad") = true);
    m_physics.def("compute_factored_stack_sf_batch", &compute_factored_stack_sf_batch,
                  nb::arg("hkl_mat").noconvert(),
                  nb::arg("s2_vals").noconvert(),
                  nb::arg("q_cart").noconvert(),
                  nb::arg("all_orbits").noconvert(),
                  nb::arg("site_orbit_offsets").noconvert(),
                  nb::arg("site_is_aniso").noconvert(),
                  nb::arg("site_beq").noconvert(),
                  nb::arg("all_u_stack").noconvert(),
                  nb::arg("site_f_re").noconvert(),
                  nb::arg("site_f_im").noconvert(),
                  nb::arg("site_group").noconvert(),
                  nb::arg("stack_xyz").noconvert(),
                  nb::arg("stack_group").noconvert(),
                  nb::arg("n_groups"),
                  nb::arg("flack"),
                  nb::arg("merge_friedel"),
                  nb::arg("ignore_friedel_mode"),
                  nb::arg("compute_grad") = false,
                  nb::arg("all_rot_stack").none() = nb::none(),
                  nb::arg("site_p_xyz").none() = nb::none(),
                  nb::arg("site_p_adp").none() = nb::none(),
                  nb::arg("compute_u6") = true,
                  nb::arg("in_base_cache").none() = nb::none(),
                  nb::arg("return_base_cache") = false,
                  nb::arg("in_stack_cache").none() = nb::none(),
                  nb::arg("return_stack_cache") = false,
                  nb::arg("compute_site_grad") = true);
    m_physics.def("synthesize_reflection_basis", &synthesize_reflection_basis,
                  nb::arg("n_x"),
                  nb::arg("refl_idx").noconvert(),
                  nb::arg("i_lo").noconvert(),
                  nb::arg("i_hi").noconvert(),
                  nb::arg("prof_offs").noconvert(),
                  nb::arg("prof_flat").noconvert(),
                  nb::arg("eff_intensities").noconvert(),
                  nb::arg("phase_scale") = 1.0,
                  nb::arg("scale_x").none() = nb::none());
    m_physics.def("compute_r_bragg_packed_native", &compute_r_bragg_packed_native,
                  nb::arg("n_refl"),
                  nb::arg("refl_idx").noconvert(),
                  nb::arg("i_lo").noconvert(),
                  nb::arg("i_hi").noconvert(),
                  nb::arg("prof_offs").noconvert(),
                  nb::arg("prof_flat").noconvert(),
                  nb::arg("base_intensities").noconvert(),
                  nb::arg("pos_eff").noconvert(),
                  nb::arg("ratio_eff").noconvert(),
                  nb::arg("phase_scale") = 1.0);
    m_physics.def("apply_del_approx_transfers_native", &apply_del_approx_transfers_native,
                  nb::arg("src_arr").noconvert(),
                  nb::arg("d1_arr").noconvert(),
                  nb::arg("d2_arr").noconvert(),
                  nb::arg("w1_arr").noconvert(),
                  nb::arg("dI_mat").noconvert());
    m_physics.def("apply_del_approx_transfers_1d_native", &apply_del_approx_transfers_1d_native,
                  nb::arg("src_arr").noconvert(),
                  nb::arg("d1_arr").noconvert(),
                  nb::arg("d2_arr").noconvert(),
                  nb::arg("w1_arr").noconvert(),
                  nb::arg("vec").noconvert());
    m_physics.def("clear_physics_caches", &clear_physics_caches);
}

}  // namespace newtopas_native
