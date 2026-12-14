#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>

namespace newtopas_native::math_special {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;
inline constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
inline constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;
inline constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
inline constexpr double kLn2 = 0.693147180559945309417232121458176568;
inline constexpr double kSqrtLn2 = 0.832554611157697756353164644895201048;
inline constexpr double kLn10 = 2.302585092994045684017991454684364208;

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

inline double faddeeva_w_re_scalar(double x, double y_in) noexcept {
    const double ax = std::abs(x);
    const double y = std::abs(y_in);

    if (y == 0.0) {
        return std::exp(-ax * ax);
    }

    if (ax > 6.5 || y > 6.5) {
        const std::complex<double> z(ax, y);
        std::complex<double> cf(0.0, 0.0);
        for (int n = 12; n >= 1; --n) {
            cf = (0.5 * static_cast<double>(n)) / (z - cf);
        }
        const std::complex<double> w = std::complex<double>(0.0, 1.0 / kSqrtPi) / (z - cf);
        return w.real();
    }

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

    std::complex<double> pole_term;
    if (use_shifted) {
        pole_term = (2.0 * exp_mz2) / (p_exp + 1.0);
    } else {
        pole_term = -(2.0 * exp_mz2) / (p_exp - 1.0);
    }

    std::complex<double> w = base_w + pole_term;
    if (y_in < 0.0) {
        w = 2.0 * exp_mz2 - std::conj(w);
    }
    return w.real();
}

inline double ab_cyl_corr_scalar(double mu_r) noexcept {
    if (mu_r <= 1e-12) {
        return 1.0;
    }
    double total = 0.0;
    for (std::size_t k = 0; k < 16; ++k) {
        const double y = kGl16Nodes[k];
        const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
        total += kGl16Weights[k] * (-std::expm1(-4.0 * mu_r * chord)) / (2.0 * mu_r);
    }
    return total / kPi;
}

inline void ab_cyl_corr_deriv(double mu_r, double& val, double& dval) noexcept {
    if (mu_r <= 1e-12) {
        val = 1.0;
        dval = 0.0;
        return;
    }
    double total = 0.0;
    double dtotal = 0.0;
    const double inv_2u = 0.5 / mu_r;
    const double inv_u = 1.0 / mu_r;
    for (std::size_t k = 0; k < 16; ++k) {
        const double y = kGl16Nodes[k];
        const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double e = std::exp(-4.0 * mu_r * chord);
        const double one_minus_e = -std::expm1(-4.0 * mu_r * chord);
        const double fk = one_minus_e * inv_2u;
        const double dfk = (2.0 * chord * e - fk) * inv_u;
        total += kGl16Weights[k] * fk;
        dtotal += kGl16Weights[k] * dfk;
    }
    val = total / kPi;
    dval = dtotal / kPi;
}

inline double al_cyl_corr_scalar(double mu_r) noexcept {
    if (mu_r <= 0.0) {
        return 1.0;
    }
    double total = 0.0;
    for (std::size_t k = 0; k < 16; ++k) {
        const double y = kGl16Nodes[k];
        const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
        total += kGl16Weights[k] * (2.0 * chord) * std::exp(-2.0 * mu_r * chord);
    }
    return total / kPi;
}

inline void al_cyl_corr_deriv(double mu_r, double& val, double& dval) noexcept {
    if (mu_r <= 0.0) {
        val = 1.0;
        dval = 0.0;
        return;
    }
    double total = 0.0;
    double dtotal = 0.0;
    for (std::size_t k = 0; k < 16; ++k) {
        const double y = kGl16Nodes[k];
        const double chord = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double e = std::exp(-2.0 * mu_r * chord);
        total += kGl16Weights[k] * (2.0 * chord) * e;
        dtotal += kGl16Weights[k] * (-4.0 * chord * chord) * e;
    }
    val = total / kPi;
    dval = dtotal / kPi;
}

inline double digamma_scalar(double x) noexcept {
    if (!std::isfinite(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double result = 0.0;
    if (x <= 0.0) {
        if (x == std::floor(x)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        // Reflection: psi(x) = psi(1 - x) - pi / tan(pi * x)
        const double r = std::fmod(x, 1.0);
        result -= kPi / std::tan(kPi * r);
        x = 1.0 - x;
    }
    while (x < 10.0) {
        result -= 1.0 / x;
        x += 1.0;
    }
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    result += std::log(x) - 0.5 * inv_x
        - inv_x2 * ((1.0 / 12.0)
        - inv_x2 * ((1.0 / 120.0)
        - inv_x2 * ((1.0 / 252.0)
        - inv_x2 * ((1.0 / 240.0)
        - inv_x2 * (1.0 / 132.0)))));
    return result;
}

inline double erfinv_scalar(double y) noexcept {
    if (!(y > -1.0 && y < 1.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (y == 0.0) {
        return 0.0;
    }
    const double sgn = (y < 0.0) ? -1.0 : 1.0;
    const double ay = std::abs(y);
    double x = 0.0;
    if (ay <= 0.7) {
        const double z = ay * ay;
        const double num = ((((-0.140543331 * z + 0.914624893) * z - 1.645349621) * z + 0.886226899) * ay);
        const double den = ((((0.012229801 * z - 0.329097515) * z + 1.442710462) * z - 2.118377725) * z + 1.0);
        x = num / den;
        for (int it = 0; it < 3; ++it) {
            const double err = std::erf(x) - ay;
            const double deriv = 2.0 * kInvSqrtPi * std::exp(-x * x);
            x -= err / deriv;
        }
    } else {
        const double q = 1.0 - ay;
        const double z = std::sqrt(-std::log(0.5 * q));
        x = (((1.641345311 * z + 3.429567803) * z - 1.624906493) * z - 1.970840454) /
            ((1.637067818 * z + 3.543889247) * z + 1.0);
        if (x < 0.5) {
            x = z;
        }
        for (int it = 0; it < 4; ++it) {
            const double err = std::erfc(x) - q;
            const double deriv = -2.0 * kInvSqrtPi * std::exp(-x * x);
            x -= err / deriv;
        }
    }
    return sgn * x;
}

inline bool gammainc_pq_scalar(double a, double x, double& p_out, double& q_out) noexcept {
    if (!(a > 0.0) || !(x >= 0.0) || !std::isfinite(a) || !std::isfinite(x)) {
        return false;
    }
    if (x == 0.0) {
        p_out = 0.0;
        q_out = 1.0;
        return true;
    }
    const double lga = std::lgamma(a);
    const double log_pref = a * std::log(x) - x - lga;
    if (x < a + 1.0) {
        // Lower series representation for P(a, x)
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 2000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) <= std::abs(sum) * 1e-16) {
                break;
            }
        }
        const double p = sum * std::exp(log_pref);
        p_out = std::clamp(p, 0.0, 1.0);
        q_out = std::clamp(1.0 - p_out, 0.0, 1.0);
        return std::isfinite(p_out) && std::isfinite(q_out);
    } else {
        // Modified Lentz continued fraction for Q(a, x)
        constexpr double kTiny = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / kTiny;
        double d = (std::abs(b) < kTiny) ? (1.0 / kTiny) : (1.0 / b);
        double h = d;
        for (int i = 1; i <= 2000; ++i) {
            const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::abs(d) < kTiny) d = kTiny;
            c = b + an / c;
            if (std::abs(c) < kTiny) c = kTiny;
            d = 1.0 / d;
            const double del = d * c;
            h *= del;
            if (std::abs(del - 1.0) <= 1e-15) {
                break;
            }
        }
        const double q = std::exp(log_pref) * h;
        q_out = std::clamp(q, 0.0, 1.0);
        p_out = std::clamp(1.0 - q_out, 0.0, 1.0);
        return std::isfinite(p_out) && std::isfinite(q_out);
    }
}

inline double voigt_fwhm_gl_scalar(double g_in, double l_in) noexcept {
    const double g = std::max(0.0, g_in);
    const double l = std::max(0.0, l_in);
    const double g2 = g * g;
    const double l2 = l * l;
    const double val =
        g2 * g2 * g
        + 2.69269 * g2 * g2 * l
        + 2.42843 * g2 * g * l2
        + 4.47163 * g2 * l2 * l
        + 0.07842 * g * l2 * l2
        + l2 * l2 * l;
    return (val > 0.0) ? std::pow(val, 0.2) : 0.0;
}

inline double pv_lor_from_gl_scalar(double g_in, double l_in) noexcept {
    const double hv = voigt_fwhm_gl_scalar(g_in, l_in);
    if (hv <= 0.0) {
        return 0.0;
    }
    const double q = std::max(0.0, l_in) / hv;
    return 1.36603 * q - 0.47719 * q * q + 0.1116 * q * q * q;
}

inline double voigt_integral_breadth_gl_scalar(double g_in, double l_in) noexcept {
    const double g = std::max(0.0, g_in);
    const double l = std::max(0.0, l_in);
    if (g <= 1e-15 && l <= 1e-15) {
        return 0.0;
    }
    if (g <= 1e-15) {
        return 0.5 * kPi * l;
    }
    if (l <= 1e-15) {
        return 0.5 * std::sqrt(kPi / kLn2) * g;
    }
    const double k = kSqrtLn2 * l / g;
    const double re_w = faddeeva_w_re_scalar(0.0, k);
    if (re_w <= 0.0) {
        return 0.5 * kPi * l;
    }
    return (0.5 * kSqrtPi / kSqrtLn2) * g / re_w;
}

}  // namespace newtopas_native::math_special
