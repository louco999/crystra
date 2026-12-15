#pragma once

#include "math_special.hpp"
#include "vm.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace newtopas_native {

inline constexpr int kMaxCallDepth = 256;
inline constexpr int kSmallStackCap = 256;
inline constexpr int kSmallLocalsCap = 256;

struct Dual {
    double val = 0.0;
    double dx = 0.0;
};

inline Dual operator+(const Dual& a, const Dual& b) noexcept { return Dual{a.val + b.val, a.dx + b.dx}; }
inline Dual operator+(const Dual& a, double b) noexcept { return Dual{a.val + b, a.dx}; }
inline Dual operator+(double a, const Dual& b) noexcept { return Dual{a + b.val, b.dx}; }
inline Dual operator-(const Dual& a, const Dual& b) noexcept { return Dual{a.val - b.val, a.dx - b.dx}; }
inline Dual operator-(const Dual& a, double b) noexcept { return Dual{a.val - b, a.dx}; }
inline Dual operator-(double a, const Dual& b) noexcept { return Dual{a - b.val, -b.dx}; }
inline Dual operator-(const Dual& a) noexcept { return Dual{-a.val, -a.dx}; }
inline Dual operator*(const Dual& a, const Dual& b) noexcept { return Dual{a.val * b.val, a.dx * b.val + a.val * b.dx}; }
inline Dual operator*(const Dual& a, double b) noexcept { return Dual{a.val * b, a.dx * b}; }
inline Dual operator*(double a, const Dual& b) noexcept { return Dual{a * b.val, a * b.dx}; }
inline Dual operator/(const Dual& a, const Dual& b) noexcept {
    const double inv = 1.0 / b.val;
    return Dual{a.val * inv, (a.dx * b.val - a.val * b.dx) * (inv * inv)};
}
inline Dual operator/(const Dual& a, double b) noexcept {
    const double inv = 1.0 / b;
    return Dual{a.val * inv, a.dx * inv};
}
inline Dual operator/(double a, const Dual& b) noexcept {
    const double inv = 1.0 / b.val;
    return Dual{a * inv, (-a * b.dx) * (inv * inv)};
}
inline Dual& operator+=(Dual& a, const Dual& b) noexcept { a.val += b.val; a.dx += b.dx; return a; }
inline Dual& operator-=(Dual& a, const Dual& b) noexcept { a.val -= b.val; a.dx -= b.dx; return a; }
inline Dual& operator*=(Dual& a, const Dual& b) noexcept { a = a * b; return a; }
inline Dual& operator*=(Dual& a, double b) noexcept { a.val *= b; a.dx *= b; return a; }

template <typename T>
struct is_dual : std::false_type {};

template <>
struct is_dual<Dual> : std::true_type {};

template <typename T>
inline constexpr bool is_dual_v = is_dual<T>::value;

inline double primal_val(double x) noexcept { return x; }
inline double primal_val(const Dual& x) noexcept { return x.val; }

inline Dual make_val(double v, Dual /*tag*/) noexcept { return Dual{v, 0.0}; }
inline double make_val(double v, double /*tag*/) noexcept { return v; }

struct CallFrame {
    std::int32_t ret_pc = 0;
    std::int32_t pc_end = 0;
    std::int32_t fp = 0;
    std::int32_t next_fp = 0;
    int saved_const_depth = 0;
};

template <typename T>
struct VmWorkspace {
    std::vector<T> prms;
    std::vector<T> cnodes;
    std::array<T, kSmallStackCap> small_stack;
    std::array<T, kSmallLocalsCap> small_locals;
    std::vector<T> big_locals;
    std::vector<T> big_stack;
    std::array<CallFrame, kMaxCallDepth> frames;
    bool ad_singular = false;

    void reserve_for(const VmProgram& prog) {
        if (static_cast<int>(prms.size()) < prog.n_total_prms) {
            prms.resize(static_cast<std::size_t>(prog.n_total_prms));
        }
        if (static_cast<int>(cnodes.size()) < prog.n_consts) {
            cnodes.resize(static_cast<std::size_t>(prog.n_consts));
        }
    }
};

inline bool eval_op_unary(
    VmOp op,
    const double& a,
    double& out,
    bool& /*ad_singular*/
) noexcept {
    switch (op) {
        case VmOp::OP_UPLUS: out = a; return true;
        case VmOp::OP_NEG: out = -a; return true;
        case VmOp::OP_NOT: out = (a == 0.0) ? 1.0 : 0.0; return true;
        case VmOp::OP_TO_BOOL: out = (a != 0.0) ? 1.0 : 0.0; return true;
        case VmOp::OP_ZERO_DX: out = a; return true;
        case VmOp::OP_ABS: out = std::abs(a); return true;
        case VmOp::OP_SQRT:
            if (a < 0.0) return false;
            out = std::sqrt(a);
            return std::isfinite(out);
        case VmOp::OP_EXP:
            out = (a < -745.1332191019412) ? 0.0 : std::exp(a);
            return std::isfinite(out);
        case VmOp::OP_LN:
            if (a <= 0.0) return false;
            out = std::log(a);
            return std::isfinite(out);
        case VmOp::OP_LOG10:
            if (a <= 0.0) return false;
            out = std::log10(a);
            return std::isfinite(out);
        case VmOp::OP_SIN: out = std::sin(a); return std::isfinite(out);
        case VmOp::OP_COS: out = std::cos(a); return std::isfinite(out);
        case VmOp::OP_TAN: out = std::tan(a); return std::isfinite(out);
        case VmOp::OP_ASIN:
            if (a < -1.0 || a > 1.0) return false;
            out = std::asin(a);
            return std::isfinite(out);
        case VmOp::OP_ACOS:
            if (a < -1.0 || a > 1.0) return false;
            out = std::acos(a);
            return std::isfinite(out);
        case VmOp::OP_ATAN: out = std::atan(a); return std::isfinite(out);
        case VmOp::OP_SINH: out = std::sinh(a); return std::isfinite(out);
        case VmOp::OP_COSH: out = std::cosh(a); return std::isfinite(out);
        case VmOp::OP_TANH: out = std::tanh(a); return std::isfinite(out);
        case VmOp::OP_FLOOR: out = std::floor(a); return std::isfinite(out);
        case VmOp::OP_CEIL: out = std::ceil(a); return std::isfinite(out);
        case VmOp::OP_ROUND: out = (a == 0.0) ? 0.0 : std::round(a); return std::isfinite(out);
        case VmOp::OP_INT: out = std::trunc(a); return std::isfinite(out);
        case VmOp::OP_SIGN: out = (a > 0.0) ? 1.0 : ((a < 0.0) ? -1.0 : 0.0); return true;
        case VmOp::OP_ERF: out = std::erf(a); return std::isfinite(out);
        case VmOp::OP_ERFC: out = std::erfc(a); return std::isfinite(out);
        case VmOp::OP_GAMMA_APPROX:
            if (a <= 0.0 && a == std::floor(a)) return false;
            out = std::tgamma(a);
            return std::isfinite(out);
        case VmOp::OP_GAMMA_LN:
            if (a <= 0.0 && a == std::floor(a)) return false;
            out = std::lgamma(a);
            return std::isfinite(out);
        case VmOp::OP_AB_CYL_CORR:
            out = math_special::ab_cyl_corr_scalar(a);
            return std::isfinite(out);
        case VmOp::OP_AL_CYL_CORR:
            out = math_special::al_cyl_corr_scalar(a);
            return std::isfinite(out);
        default:
            return false;
    }
}

inline bool eval_op_unary(
    VmOp op,
    const Dual& a,
    Dual& out,
    bool& ad_singular
) noexcept {
    switch (op) {
        case VmOp::OP_UPLUS: out = a; return true;
        case VmOp::OP_NEG: out = Dual{-a.val, -a.dx}; return true;
        case VmOp::OP_NOT: out = Dual{(a.val == 0.0) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_TO_BOOL: out = Dual{(a.val != 0.0) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_ZERO_DX: out = Dual{a.val, 0.0}; return true;
        case VmOp::OP_ABS:
            out.val = std::abs(a.val);
            out.dx = (a.val > 0.0) ? a.dx : ((a.val < 0.0) ? -a.dx : 0.0);
            return true;
        case VmOp::OP_SQRT:
            if (a.val < 0.0) return false;
            out.val = std::sqrt(a.val);
            if (!std::isfinite(out.val)) return false;
            if (a.val == 0.0) {
                if (a.dx == 0.0) { out.dx = 0.0; return true; }
                ad_singular = true;
                return false;
            }
            out.dx = 0.5 * a.dx / out.val;
            return std::isfinite(out.dx);
        case VmOp::OP_EXP:
            out.val = std::exp(a.val);
            if (!std::isfinite(out.val)) return false;
            out.dx = out.val * a.dx;
            return std::isfinite(out.dx);
        case VmOp::OP_LN:
            if (a.val <= 0.0) return false;
            out.val = std::log(a.val);
            out.dx = a.dx / a.val;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_LOG10:
            if (a.val <= 0.0) return false;
            out.val = std::log10(a.val);
            out.dx = a.dx / (a.val * math_special::kLn10);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_SIN:
            out.val = std::sin(a.val);
            out.dx = std::cos(a.val) * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_COS:
            out.val = std::cos(a.val);
            out.dx = -std::sin(a.val) * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_TAN: {
            out.val = std::tan(a.val);
            if (!std::isfinite(out.val)) return false;
            const double c = std::cos(a.val);
            if (c == 0.0) { ad_singular = true; return false; }
            out.dx = a.dx / (c * c);
            return std::isfinite(out.dx);
        }
        case VmOp::OP_ASIN: {
            if (a.val < -1.0 || a.val > 1.0) return false;
            out.val = std::asin(a.val);
            const double d = 1.0 - a.val * a.val;
            if (d <= 0.0) {
                if (a.dx == 0.0) { out.dx = 0.0; return true; }
                ad_singular = true;
                return false;
            }
            out.dx = a.dx / std::sqrt(d);
            return std::isfinite(out.dx);
        }
        case VmOp::OP_ACOS: {
            if (a.val < -1.0 || a.val > 1.0) return false;
            out.val = std::acos(a.val);
            const double d = 1.0 - a.val * a.val;
            if (d <= 0.0) {
                if (a.dx == 0.0) { out.dx = 0.0; return true; }
                ad_singular = true;
                return false;
            }
            out.dx = -a.dx / std::sqrt(d);
            return std::isfinite(out.dx);
        }
        case VmOp::OP_ATAN:
            out.val = std::atan(a.val);
            out.dx = a.dx / (1.0 + a.val * a.val);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_SINH:
            out.val = std::sinh(a.val);
            out.dx = std::cosh(a.val) * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_COSH:
            out.val = std::cosh(a.val);
            out.dx = std::sinh(a.val) * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_TANH: {
            out.val = std::tanh(a.val);
            const double c = std::cosh(a.val);
            out.dx = (std::isfinite(c) && c != 0.0) ? (a.dx / (c * c)) : 0.0;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_FLOOR: out = Dual{std::floor(a.val), 0.0}; return std::isfinite(out.val);
        case VmOp::OP_CEIL: out = Dual{std::ceil(a.val), 0.0}; return std::isfinite(out.val);
        case VmOp::OP_ROUND: out = Dual{(a.val == 0.0) ? 0.0 : std::round(a.val), 0.0}; return std::isfinite(out.val);
        case VmOp::OP_INT: out = Dual{std::trunc(a.val), 0.0}; return std::isfinite(out.val);
        case VmOp::OP_SIGN: out = Dual{(a.val > 0.0) ? 1.0 : ((a.val < 0.0) ? -1.0 : 0.0), 0.0}; return true;
        case VmOp::OP_ERF:
            out.val = std::erf(a.val);
            out.dx = (a.dx == 0.0) ? 0.0 : (2.0 * math_special::kInvSqrtPi * std::exp(-a.val * a.val) * a.dx);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_ERFC:
            out.val = std::erfc(a.val);
            out.dx = (a.dx == 0.0) ? 0.0 : (-2.0 * math_special::kInvSqrtPi * std::exp(-a.val * a.val) * a.dx);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_GAMMA_APPROX: {
            if (a.val <= 0.0 && a.val == std::floor(a.val)) return false;
            out.val = std::tgamma(a.val);
            if (!std::isfinite(out.val)) return false;
            if (a.dx == 0.0) { out.dx = 0.0; return true; }
            const double psi = math_special::digamma_scalar(a.val);
            if (!std::isfinite(psi)) { ad_singular = true; return false; }
            out.dx = out.val * psi * a.dx;
            return std::isfinite(out.dx);
        }
        case VmOp::OP_GAMMA_LN: {
            if (a.val <= 0.0 && a.val == std::floor(a.val)) return false;
            out.val = std::lgamma(a.val);
            if (!std::isfinite(out.val)) return false;
            if (a.dx == 0.0) { out.dx = 0.0; return true; }
            const double psi = math_special::digamma_scalar(a.val);
            if (!std::isfinite(psi)) { ad_singular = true; return false; }
            out.dx = psi * a.dx;
            return std::isfinite(out.dx);
        }
        case VmOp::OP_AB_CYL_CORR: {
            double dv = 0.0;
            math_special::ab_cyl_corr_deriv(a.val, out.val, dv);
            out.dx = dv * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_AL_CYL_CORR: {
            double dv = 0.0;
            math_special::al_cyl_corr_deriv(a.val, out.val, dv);
            out.dx = dv * a.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        default:
            return false;
    }
}

inline bool eval_op_binary(
    VmOp op,
    const double& a,
    const double& b,
    double& out,
    bool& /*ad_singular*/
) noexcept {
    switch (op) {
        case VmOp::OP_ADD: out = a + b; return std::isfinite(out);
        case VmOp::OP_SUB: out = a - b; return std::isfinite(out);
        case VmOp::OP_MUL: out = a * b; return std::isfinite(out);
        case VmOp::OP_DIV:
            if (b == 0.0) return false;
            out = a / b;
            return std::isfinite(out);
        case VmOp::OP_POW:
            if (b == 2.0) {
                out = a * a;
            } else if (b == 3.0) {
                out = a * a * a;
            } else if (b == 0.5) {
                out = std::sqrt(a);
            } else if (b == 1.0) {
                out = a;
            } else if (b == 0.0) {
                out = 1.0;
                return true;
            } else if (b == -1.0) {
                if (a == 0.0) return false;
                out = 1.0 / a;
            } else {
                out = std::pow(a, b);
            }
            return std::isfinite(out);
        case VmOp::OP_LT: out = (a < b) ? 1.0 : 0.0; return true;
        case VmOp::OP_LE: out = (a <= b) ? 1.0 : 0.0; return true;
        case VmOp::OP_GT: out = (a > b) ? 1.0 : 0.0; return true;
        case VmOp::OP_GE: out = (a >= b) ? 1.0 : 0.0; return true;
        case VmOp::OP_EQ: out = (a == b) ? 1.0 : 0.0; return true;
        case VmOp::OP_NE: out = (a != b) ? 1.0 : 0.0; return true;
        case VmOp::OP_ATAN2: out = std::atan2(a, b); return std::isfinite(out);
        case VmOp::OP_MOD: {
            if (b == 0.0) return false;
            double r = std::fmod(a, b);
            if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
            if (r == 0.0) r = 0.0;
            out = r;
            return std::isfinite(out);
        }
        case VmOp::OP_MIN: out = (a <= b) ? a : b; return std::isfinite(out);
        case VmOp::OP_MAX: out = (a >= b) ? a : b; return std::isfinite(out);
        case VmOp::OP_GAMMA_P: {
            double p = 0.0, q = 0.0;
            if (!math_special::gammainc_pq_scalar(a, b, p, q)) return false;
            out = p;
            return true;
        }
        case VmOp::OP_GAMMA_Q: {
            double p = 0.0, q = 0.0;
            if (!math_special::gammainc_pq_scalar(a, b, p, q)) return false;
            out = q;
            return true;
        }
        case VmOp::OP_VOIGT_FWHM_GL:
            out = math_special::voigt_fwhm_gl_scalar(a, b);
            return std::isfinite(out);
        case VmOp::OP_PV_LOR_FROM_GL:
            out = math_special::pv_lor_from_gl_scalar(a, b);
            return std::isfinite(out);
        case VmOp::OP_VOIGT_IB_GL:
            out = math_special::voigt_integral_breadth_gl_scalar(a, b);
            return std::isfinite(out);
        default:
            return false;
    }
}

inline bool eval_op_binary(
    VmOp op,
    const Dual& a,
    const Dual& b,
    Dual& out,
    bool& ad_singular
) noexcept {
    switch (op) {
        case VmOp::OP_ADD:
            out.val = a.val + b.val;
            out.dx = a.dx + b.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_SUB:
            out.val = a.val - b.val;
            out.dx = a.dx - b.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_MUL:
            out.val = a.val * b.val;
            out.dx = a.dx * b.val + a.val * b.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_DIV: {
            if (b.val == 0.0) return false;
            const double inv = 1.0 / b.val;
            out.val = a.val * inv;
            out.dx = (a.dx * b.val - a.val * b.dx) * (inv * inv);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_POW: {
            if (b.dx == 0.0) {
                if (b.val == 0.0) {
                    out = Dual{1.0, 0.0};
                    return true;
                }
                if (b.val == 1.0) {
                    out = a;
                    return std::isfinite(out.val) && std::isfinite(out.dx);
                }
                if (b.val == 2.0) {
                    out.val = a.val * a.val;
                    out.dx = 2.0 * a.val * a.dx;
                    return std::isfinite(out.val) && std::isfinite(out.dx);
                }
                if (b.val == 3.0) {
                    const double a2 = a.val * a.val;
                    out.val = a2 * a.val;
                    out.dx = 3.0 * a2 * a.dx;
                    return std::isfinite(out.val) && std::isfinite(out.dx);
                }
                if (b.val == 0.5) {
                    const double r = std::sqrt(a.val);
                    if (!std::isfinite(r)) return false;
                    out.val = r;
                    if (a.dx == 0.0) {
                        out.dx = 0.0;
                        return true;
                    }
                    if (r == 0.0) {
                        ad_singular = true;
                        return false;
                    }
                    out.dx = 0.5 * a.dx / r;
                    return std::isfinite(out.dx);
                }
            }
            const double r = std::pow(a.val, b.val);
            if (!std::isfinite(r)) return false;
            out.val = r;
            if (b.dx == 0.0) {
                if (b.val == 0.0 || a.dx == 0.0) {
                    out.dx = 0.0;
                    return true;
                }
                if (b.val == 1.0) {
                    out.dx = a.dx;
                    return std::isfinite(out.dx);
                }
                if (a.val == 0.0) {
                    if (b.val > 1.0) {
                        out.dx = 0.0;
                        return true;
                    }
                    ad_singular = true;
                    return false;
                }
                const double db = b.val * std::pow(a.val, b.val - 1.0);
                if (!std::isfinite(db)) {
                    ad_singular = true;
                    return false;
                }
                out.dx = db * a.dx;
                return std::isfinite(out.dx);
            }
            if (a.val <= 0.0) {
                ad_singular = true;
                return false;
            }
            out.dx = r * (b.dx * std::log(a.val) + b.val * a.dx / a.val);
            return std::isfinite(out.dx);
        }
        case VmOp::OP_LT: out = Dual{(a.val < b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_LE: out = Dual{(a.val <= b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_GT: out = Dual{(a.val > b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_GE: out = Dual{(a.val >= b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_EQ: out = Dual{(a.val == b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_NE: out = Dual{(a.val != b.val) ? 1.0 : 0.0, 0.0}; return true;
        case VmOp::OP_ATAN2: {
            out.val = std::atan2(a.val, b.val);
            const double r2 = a.val * a.val + b.val * b.val;
            if (r2 == 0.0) {
                if (a.dx == 0.0 && b.dx == 0.0) { out.dx = 0.0; return true; }
                ad_singular = true;
                return false;
            }
            out.dx = (b.val * a.dx - a.val * b.dx) / r2;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_MOD: {
            if (b.val == 0.0) return false;
            double r = std::fmod(a.val, b.val);
            if (r != 0.0 && ((r < 0.0) != (b.val < 0.0))) r += b.val;
            if (r == 0.0) r = 0.0;
            out.val = r;
            out.dx = a.dx - std::floor(a.val / b.val) * b.dx;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_MIN:
            if (a.val < b.val) out = a;
            else if (b.val < a.val) out = b;
            else out = Dual{a.val, a.dx};
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_MAX:
            if (a.val > b.val) out = a;
            else if (b.val > a.val) out = b;
            else out = Dual{a.val, a.dx};
            return std::isfinite(out.val) && std::isfinite(out.dx);
        case VmOp::OP_GAMMA_P:
        case VmOp::OP_GAMMA_Q: {
            const bool is_p = (op == VmOp::OP_GAMMA_P);
            double p = 0.0, q = 0.0;
            if (!math_special::gammainc_pq_scalar(a.val, b.val, p, q)) return false;
            out.val = is_p ? p : q;
            if (a.dx == 0.0 && b.dx == 0.0) { out.dx = 0.0; return true; }
            if (a.dx != 0.0) { ad_singular = true; return false; }
            if (b.val == 0.0) {
                if (a.val > 1.0) { out.dx = 0.0; return true; }
                if (a.val == 1.0) { out.dx = is_p ? b.dx : -b.dx; return true; }
                ad_singular = true;
                return false;
            }
            const double dp = std::exp((a.val - 1.0) * std::log(b.val) - b.val - std::lgamma(a.val)) * b.dx;
            if (!std::isfinite(dp)) { ad_singular = true; return false; }
            out.dx = is_p ? dp : -dp;
            return std::isfinite(out.dx);
        }
        case VmOp::OP_VOIGT_FWHM_GL: {
            const double g = (a.val > 0.0) ? a.val : 0.0;
            const double dg = (a.val > 0.0) ? a.dx : 0.0;
            const double l = (b.val > 0.0) ? b.val : 0.0;
            const double dl = (b.val > 0.0) ? b.dx : 0.0;
            if (g == 0.0 && l == 0.0) {
                if (dg == 0.0 && dl == 0.0) { out = Dual{0.0, 0.0}; return true; }
                ad_singular = true;
                return false;
            }
            const double g2 = g * g, g3 = g2 * g, g4 = g2 * g2, g5 = g4 * g;
            const double l2 = l * l, l3 = l2 * l, l4 = l2 * l2, l5 = l4 * l;
            const double poly = g5 + 2.69269 * g4 * l + 2.42843 * g3 * l2
                + 4.47163 * g2 * l3 + 0.07842 * g * l4 + l5;
            if (poly <= 0.0) { out = Dual{0.0, 0.0}; return true; }
            const double dpoly_dg = 5.0 * g4 + 4.0 * 2.69269 * g3 * l + 3.0 * 2.42843 * g2 * l2
                + 2.0 * 4.47163 * g * l3 + 0.07842 * l4;
            const double dpoly_dl = 2.69269 * g4 + 2.0 * 2.42843 * g3 * l + 3.0 * 4.47163 * g2 * l2
                + 4.0 * 0.07842 * g * l3 + 5.0 * l4;
            const double hv = std::pow(poly, 0.2);
            out.val = hv;
            out.dx = 0.2 * (hv / poly) * (dpoly_dg * dg + dpoly_dl * dl);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_PV_LOR_FROM_GL: {
            Dual hv{};
            if (!eval_op_binary(VmOp::OP_VOIGT_FWHM_GL, a, b, hv, ad_singular)) return false;
            if (hv.val <= 0.0) { out = Dual{0.0, 0.0}; return true; }
            const double l = (b.val > 0.0) ? b.val : 0.0;
            const double dl = (b.val > 0.0) ? b.dx : 0.0;
            const double q = l / hv.val;
            const double dq = (dl * hv.val - l * hv.dx) / (hv.val * hv.val);
            out.val = 1.36603 * q - 0.47719 * q * q + 0.1116 * q * q * q;
            out.dx = (1.36603 - 2.0 * 0.47719 * q + 3.0 * 0.1116 * q * q) * dq;
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        case VmOp::OP_VOIGT_IB_GL: {
            const double g = (a.val > 0.0) ? a.val : 0.0;
            const double dg = (a.val > 0.0) ? a.dx : 0.0;
            const double l = (b.val > 0.0) ? b.val : 0.0;
            const double dl = (b.val > 0.0) ? b.dx : 0.0;
            if (g <= 1e-15 && l <= 1e-15) { out = Dual{0.0, 0.0}; return true; }
            if (g <= 1e-15) {
                out.val = 0.5 * math_special::kPi * l;
                out.dx = 0.5 * math_special::kPi * dl;
                return true;
            }
            if (l <= 1e-15) {
                const double c = 0.5 * std::sqrt(math_special::kPi / math_special::kLn2);
                out.val = c * g;
                out.dx = c * dg;
                return true;
            }
            const double k = math_special::kSqrtLn2 * l / g;
            const double dk = math_special::kSqrtLn2 * (dl * g - l * dg) / (g * g);
            const double re_w = math_special::faddeeva_w_re_scalar(0.0, k);
            if (re_w <= 0.0) {
                out.val = 0.5 * math_special::kPi * l;
                out.dx = 0.5 * math_special::kPi * dl;
                return true;
            }
            double dre_w_dk = 0.0;
            if (k > 20.0) {
                const double ik2 = 1.0 / (k * k);
                dre_w_dk = -(math_special::kInvSqrtPi * ik2) * (1.0 - 1.5 * ik2 + 3.75 * ik2 * ik2 - 13.125 * ik2 * ik2 * ik2);
            } else {
                dre_w_dk = 2.0 * k * re_w - 2.0 * math_special::kInvSqrtPi;
            }
            const double c = 0.5 * math_special::kSqrtPi / math_special::kSqrtLn2;
            out.val = c * g / re_w;
            out.dx = c * (dg * re_w - g * dre_w_dk * dk) / (re_w * re_w);
            return std::isfinite(out.val) && std::isfinite(out.dx);
        }
        default:
            return false;
    }
}

template <typename T, typename CbT = const nb::object*>
inline bool exec_range(
    const VmProgram& prog,
    std::int32_t pc_start,
    std::int32_t pc_end,
    const T* prms,
    const T* cnodes,
    const double* res_scalars,
    const double* const* res_arrays,
    std::size_t n_res_arrays,
    std::size_t pt_idx,
    CbT callbacks,
    VmWorkspace<T>& ws,
    T& result_out,
    int initial_locals = 0,
    int seed_res_arr_idx = -1
) {
    const std::size_t n_insts = prog.code.size() / 2;
    if (pc_start < 0 || pc_end < pc_start || static_cast<std::size_t>(pc_end) > n_insts) {
        return false;
    }

    T* stack = ws.big_stack.empty() ? ws.small_stack.data() : ws.big_stack.data();
    int stack_cap = ws.big_stack.empty() ? kSmallStackCap : static_cast<int>(ws.big_stack.size());
    int sp = 0;

    T* locals = ws.small_locals.data();
    int locals_cap = kSmallLocalsCap;
    bool using_big_locals = (initial_locals > locals_cap);
    if (using_big_locals) {
        if (static_cast<int>(ws.big_locals.size()) < initial_locals) {
            ws.big_locals.resize(static_cast<std::size_t>(initial_locals));
        }
        locals = ws.big_locals.data();
        locals_cap = static_cast<int>(ws.big_locals.size());
    }

    auto ensure_stack = [&](int needed) {
        if (needed > stack_cap) {
            int new_cap = std::max(needed, stack_cap * 2);
            if (ws.big_stack.empty()) {
                ws.big_stack.assign(stack, stack + sp);
            }
            ws.big_stack.resize(static_cast<std::size_t>(new_cap));
            stack = ws.big_stack.data();
            stack_cap = new_cap;
        }
    };

    auto ensure_locals = [&](int needed) {
        if (needed > locals_cap) {
            int new_cap = std::max(needed, locals_cap * 2);
            if (!using_big_locals) {
                ws.big_locals.assign(locals, locals + locals_cap);
                using_big_locals = true;
            }
            ws.big_locals.resize(static_cast<std::size_t>(new_cap));
            locals = ws.big_locals.data();
            locals_cap = static_cast<int>(ws.big_locals.size());
        }
    };

    CallFrame* frames = ws.frames.data();
    int call_depth = 0;
    int const_depth = 0;
    std::int32_t fp = 0;
    std::int32_t next_fp = initial_locals;
    std::int32_t pc = pc_start;
    std::int32_t cur_end = pc_end;

    const std::int32_t* code = prog.code.data();
    const double* const_pool = prog.const_pool.data();

    while (true) {
        while (pc < cur_end) {
            const VmOp op = static_cast<VmOp>(code[2 * pc]);
            const std::int32_t arg = code[2 * pc + 1];

            switch (op) {
                case VmOp::OP_PUSH_CONST: {
                    if (arg < 0 || static_cast<std::size_t>(arg) >= prog.const_pool.size()) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = make_val(const_pool[arg], T{});
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_PRM: {
                    if (prms == nullptr || arg < 0 || arg >= prog.n_total_prms) return false;
                    ensure_stack(sp + 1);
                    if constexpr (is_dual_v<T>) {
                        stack[sp++] = (const_depth > 0) ? make_val(primal_val(prms[arg]), T{}) : prms[arg];
                    } else {
                        stack[sp++] = prms[arg];
                    }
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_RES_SCALAR: {
                    if (res_scalars == nullptr || arg < 0 || arg >= prog.n_res_scalars) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = make_val(res_scalars[arg], T{});
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_RES_ARRAY: {
                    if (res_arrays == nullptr || arg < 0 || arg >= prog.n_res_arrays
                        || static_cast<std::size_t>(arg) >= n_res_arrays || res_arrays[arg] == nullptr) {
                        return false;
                    }
                    ensure_stack(sp + 1);
                    if constexpr (is_dual_v<T>) {
                        const double av = res_arrays[arg][pt_idx];
                        stack[sp++] = (const_depth == 0 && arg == seed_res_arr_idx) ? Dual{av, 1.0} : Dual{av, 0.0};
                    } else {
                        stack[sp++] = res_arrays[arg][pt_idx];
                    }
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_CNODE: {
                    if (cnodes == nullptr || arg < 0 || arg >= prog.n_consts) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = cnodes[arg];
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_LOC: {
                    if (arg < 0 || fp + arg >= locals_cap) return false;
                    ensure_stack(sp + 1);
                    if constexpr (is_dual_v<T>) {
                        stack[sp++] = (const_depth > 0) ? make_val(primal_val(locals[fp + arg]), T{}) : locals[fp + arg];
                    } else {
                        stack[sp++] = locals[fp + arg];
                    }
                    ++pc;
                    break;
                }
                case VmOp::OP_STORE_LOC: {
                    if (sp < 1 || arg < 0 || fp + arg >= locals_cap) return false;
                    locals[fp + arg] = stack[--sp];
                    ++pc;
                    break;
                }
                case VmOp::OP_POP: {
                    if (sp < 1) return false;
                    --sp;
                    ++pc;
                    break;
                }
                case VmOp::OP_JMP: {
                    if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                    pc = arg;
                    break;
                }
                case VmOp::OP_JMP_IF_FALSE: {
                    if (sp < 1) return false;
                    const double v = primal_val(stack[--sp]);
                    if (v == 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        pc = arg;
                    } else {
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_DUP_JMP_IF_FALSE: {
                    if (sp < 1) return false;
                    if (primal_val(stack[sp - 1]) == 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        stack[sp - 1] = make_val(0.0, T{});
                        pc = arg;
                    } else {
                        --sp;
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_DUP_JMP_IF_TRUE: {
                    if (sp < 1) return false;
                    if (primal_val(stack[sp - 1]) != 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        stack[sp - 1] = make_val(1.0, T{});
                        pc = arg;
                    } else {
                        --sp;
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_LOOP_CHECK: {
                    if (arg < 0 || fp + arg >= locals_cap) return false;
                    const double nxt = primal_val(locals[fp + arg]) + 1.0;
                    if (nxt > 1000000.0) return false;
                    locals[fp + arg] = make_val(nxt, T{});
                    ++pc;
                    break;
                }
                case VmOp::OP_CALL_FN: {
                    if (call_depth >= kMaxCallDepth) return false;
                    if (arg < 0 || static_cast<std::size_t>(arg) >= prog.funcs.size()) return false;
                    const FnMeta& fn = prog.funcs[static_cast<std::size_t>(arg)];
                    if (fn.n_args < 0 || fn.n_locals < fn.n_args || sp < fn.n_args) return false;
                    if (fn.pc_start < 0 || fn.pc_end < fn.pc_start || static_cast<std::size_t>(fn.pc_end) > n_insts) {
                        return false;
                    }
                    ensure_locals(next_fp + fn.n_locals);
                    for (int k = fn.n_args - 1; k >= 0; --k) {
                        locals[next_fp + k] = stack[--sp];
                    }
                    frames[call_depth++] = CallFrame{pc + 1, cur_end, fp, next_fp, const_depth};
                    fp = next_fp;
                    next_fp = fp + fn.n_locals;
                    pc = fn.pc_start;
                    cur_end = fn.pc_end;
                    break;
                }
                case VmOp::OP_RET: {
                    if (call_depth == 0) {
                        if (sp < 1) return false;
                        result_out = stack[sp - 1];
                        return true;
                    }
                    const CallFrame& fr = frames[--call_depth];
                    const_depth = fr.saved_const_depth;
                    next_fp = fr.next_fp;
                    fp = fr.fp;
                    pc = fr.ret_pc;
                    cur_end = fr.pc_end;
                    break;
                }
                case VmOp::OP_ENTER_CONST: {
                    ++const_depth;
                    ++pc;
                    break;
                }
                case VmOp::OP_EXIT_CONST: {
                    if (const_depth > 0) --const_depth;
                    if constexpr (is_dual_v<T>) {
                        if (sp >= 1) {
                            stack[sp - 1].dx = 0.0;
                        }
                    }
                    ++pc;
                    break;
                }
                case VmOp::OP_CALL_CB: {
                    if constexpr (is_dual_v<T>) {
                        ws.ad_singular = true;
                        return false;
                    } else {
                        const int cb_idx = arg >> 8;
                        const int n_args = arg & 0xFF;
                        if (sp < n_args || cb_idx < 0 || cb_idx >= prog.n_cbs) return false;
                        double val = 0.0;
                        if constexpr (std::is_same_v<std::decay_t<CbT>, std::nullptr_t>) {
                            return false;
                        } else if constexpr (std::is_same_v<std::decay_t<CbT>, const nb::object*>) {
                            if (callbacks == nullptr) return false;
                            {
                                nb::gil_scoped_acquire acquire;
                                try {
                                    nb::tuple py_args = nb::steal<nb::tuple>(PyTuple_New(n_args));
                                    for (int k = 0; k < n_args; ++k) {
                                        const double av = primal_val(stack[sp - n_args + k]);
                                        PyTuple_SET_ITEM(py_args.ptr(), k, nb::cast(av).release().ptr());
                                    }
                                    nb::object res_obj = callbacks[cb_idx](*py_args);
                                    val = nb::cast<double>(res_obj);
                                } catch (...) {
                                    return false;
                                }
                            }
                        } else {
                            std::array<double, 16> small_args{};
                            std::vector<double> big_args;
                            double* ap = small_args.data();
                            if (n_args > 16) {
                                big_args.resize(static_cast<std::size_t>(n_args));
                                ap = big_args.data();
                            }
                            for (int k = 0; k < n_args; ++k) {
                                ap[k] = primal_val(stack[sp - n_args + k]);
                            }
                            if (!callbacks(cb_idx, n_args, ap, val)) return false;
                        }
                        sp -= n_args;
                        if (!std::isfinite(val)) return false;
                        ensure_stack(sp + 1);
                        stack[sp++] = make_val(val, T{});
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_LN_NORMAL_X_AT_CD: {
                    if (sp < 4) return false;
                    const T& u = stack[sp - 4];
                    const T& s = stack[sp - 3];
                    const T& cd = stack[sp - 2];
                    const double cd_v = primal_val(cd);
                    if (!(cd_v > 0.0 && cd_v < 1.0)) return false;
                    const double e = math_special::erfinv_scalar(2.0 * cd_v - 1.0);
                    const double z = math_special::kSqrt2 * e;
                    const double res_v = std::exp(primal_val(u) + primal_val(s) * z);
                    if (!std::isfinite(res_v)) return false;
                    T out = make_val(res_v, T{});
                    if constexpr (is_dual_v<T>) {
                        double d_cd = 0.0;
                        if (cd.dx != 0.0) {
                            d_cd = math_special::kSqrt2 * math_special::kSqrtPi * std::exp(e * e) * cd.dx;
                        }
                        out.dx = res_v * (u.dx + s.dx * z + s.val * d_cd);
                        if (!std::isfinite(out.dx)) return false;
                    }
                    sp -= 3;
                    stack[sp - 1] = out;
                    ++pc;
                    break;
                }
                default: {
                    const int iop = static_cast<int>(op);
                    if ((iop >= static_cast<int>(VmOp::OP_ZERO_DX) && iop <= static_cast<int>(VmOp::OP_TO_BOOL))
                        || (iop >= static_cast<int>(VmOp::OP_ABS) && iop <= static_cast<int>(VmOp::OP_AL_CYL_CORR))) {
                        if (sp < 1) return false;
                        T out{};
                        if (!eval_op_unary(op, stack[sp - 1], out, ws.ad_singular)) return false;
                        stack[sp - 1] = out;
                        ++pc;
                    } else if ((iop >= static_cast<int>(VmOp::OP_ADD) && iop <= static_cast<int>(VmOp::OP_NE))
                               || (iop >= static_cast<int>(VmOp::OP_ATAN2) && iop <= static_cast<int>(VmOp::OP_VOIGT_IB_GL))) {
                        if (sp < 2) return false;
                        T out{};
                        if (!eval_op_binary(op, stack[sp - 2], stack[sp - 1], out, ws.ad_singular)) return false;
                        --sp;
                        stack[sp - 1] = out;
                        ++pc;
                    } else {
                        return false;
                    }
                    break;
                }
            }
        }
        if (call_depth == 0) {
            break;
        }
        const CallFrame& fr = frames[--call_depth];
        const_depth = fr.saved_const_depth;
        next_fp = fr.next_fp;
        fp = fr.fp;
        pc = fr.ret_pc;
        cur_end = fr.pc_end;
    }

    if (sp < 1) return false;
    result_out = stack[sp - 1];
    return true;
}

inline bool compile_sl_batch_plan(
    const VmProgram& prog,
    std::size_t n_res_arrays,
    SlBatchPlan& plan
) {
    if (prog.has_callbacks || prog.main_pc_end <= prog.main_pc_start) return false;
    const std::int32_t* code = prog.code.data();
    std::vector<std::uint8_t> vstack;
    std::vector<bool> vinv;
    vstack.reserve(32);
    vinv.reserve(32);
    plan.inv_insts.clear();
    plan.var_insts.clear();
    int next_reg = 0;

    auto push_inst = [&](VmOp op, std::int32_t arg, std::uint8_t s1, std::uint8_t s2, bool inv) -> bool {
        if (next_reg >= SlBatchPlan::kMaxRegs) return false;
        const std::uint8_t dst = static_cast<std::uint8_t>(next_reg++);
        SlInst inst{op, arg, dst, s1, s2, inv};
        if (inv) plan.inv_insts.push_back(inst);
        else plan.var_insts.push_back(inst);
        vstack.push_back(dst);
        vinv.push_back(inv);
        return true;
    };

    for (std::int32_t pc = prog.main_pc_start; pc < prog.main_pc_end; ++pc) {
        const VmOp op = static_cast<VmOp>(code[2 * pc]);
        const std::int32_t arg = code[2 * pc + 1];
        switch (op) {
            case VmOp::OP_ENTER_CONST:
            case VmOp::OP_EXIT_CONST:
                break;
            case VmOp::OP_RET:
                pc = prog.main_pc_end;
                break;
            case VmOp::OP_JMP:
                if (arg <= pc || arg > prog.main_pc_end) return false;
                pc = arg - 1;
                break;
            case VmOp::OP_PUSH_CONST:
                if (arg < 0 || static_cast<std::size_t>(arg) >= prog.const_pool.size()) return false;
                if (!push_inst(op, arg, 0, 0, true)) return false;
                break;
            case VmOp::OP_LOAD_PRM:
                if (arg < 0 || arg >= prog.n_total_prms) return false;
                if (!push_inst(op, arg, 0, 0, true)) return false;
                break;
            case VmOp::OP_LOAD_RES_SCALAR:
                if (arg < 0 || arg >= prog.n_res_scalars) return false;
                if (!push_inst(op, arg, 0, 0, true)) return false;
                break;
            case VmOp::OP_LOAD_CNODE:
                if (arg < 0 || arg >= prog.n_consts) return false;
                if (!push_inst(op, arg, 0, 0, true)) return false;
                break;
            case VmOp::OP_LOAD_RES_ARRAY:
                if (arg < 0 || arg >= prog.n_res_arrays || static_cast<std::size_t>(arg) >= n_res_arrays) return false;
                if (!push_inst(op, arg, 0, 0, false)) return false;
                break;
            case VmOp::OP_UPLUS:
            case VmOp::OP_ZERO_DX:
            case VmOp::OP_NEG:
            case VmOp::OP_ABS:
            case VmOp::OP_SQRT:
            case VmOp::OP_EXP:
            case VmOp::OP_LN:
            case VmOp::OP_LOG10:
            case VmOp::OP_SIN:
            case VmOp::OP_COS:
            case VmOp::OP_TAN:
            case VmOp::OP_ERF:
            case VmOp::OP_ERFC:
            case VmOp::OP_FLOOR:
            case VmOp::OP_CEIL:
            case VmOp::OP_ROUND:
            case VmOp::OP_INT:
            case VmOp::OP_SIGN: {
                if (vstack.empty()) return false;
                const std::uint8_t s1 = vstack.back();
                const bool inv1 = vinv.back();
                vstack.pop_back();
                vinv.pop_back();
                if (!push_inst(op, 0, s1, 0, inv1)) return false;
                break;
            }
            case VmOp::OP_ADD:
            case VmOp::OP_SUB:
            case VmOp::OP_MUL:
            case VmOp::OP_DIV:
            case VmOp::OP_POW:
            case VmOp::OP_MIN:
            case VmOp::OP_MAX:
            case VmOp::OP_ATAN2:
            case VmOp::OP_MOD: {
                if (vstack.size() < 2) return false;
                const std::uint8_t s2 = vstack.back();
                const bool inv2 = vinv.back();
                vstack.pop_back();
                vinv.pop_back();
                const std::uint8_t s1 = vstack.back();
                const bool inv1 = vinv.back();
                vstack.pop_back();
                vinv.pop_back();
                if (!push_inst(op, 0, s1, s2, inv1 && inv2)) return false;
                break;
            }
            default:
                return false;
        }
    }
    if (vstack.empty()) return false;
    plan.out_reg = vstack.back();
    plan.out_is_inv = vinv.back();
    plan.n_regs = next_reg;
    return true;
}

inline std::shared_ptr<const SlBatchPlan> get_cached_sl_batch_plan(
    const VmProgram& prog,
    std::size_t n_res_arrays
) {
    if (prog.has_callbacks) return nullptr;
    std::lock_guard<std::mutex> lk(prog.sl_cache_mtx);
    if (prog.cached_sl_narr == n_res_arrays) {
        return prog.cached_sl_plan;
    }
    auto plan = std::make_shared<SlBatchPlan>();
    if (!compile_sl_batch_plan(prog, n_res_arrays, *plan)) {
        plan.reset();
    }
    prog.cached_sl_narr = n_res_arrays;
    prog.cached_sl_plan = plan;
    return plan;
}

inline bool exec_sl_batch_row(
    const VmProgram& prog,
    const SlBatchPlan& plan,
    const double* prms,
    const double* cnodes,
    const double* res_scalars,
    const double* const* res_arrays,
    std::size_t n_pts,
    double* dst
) {
    alignas(64) double regs[SlBatchPlan::kMaxRegs][SlBatchPlan::kChunk];
    double inv_vals[SlBatchPlan::kMaxRegs];
    const double* const_pool = prog.const_pool.data();
    bool dummy_ad = false;

    for (const SlInst& inst : plan.inv_insts) {
        double v = 0.0;
        switch (inst.op) {
            case VmOp::OP_PUSH_CONST: v = const_pool[inst.arg]; break;
            case VmOp::OP_LOAD_PRM: v = prms[inst.arg]; break;
            case VmOp::OP_LOAD_RES_SCALAR: v = res_scalars[inst.arg]; break;
            case VmOp::OP_LOAD_CNODE: v = cnodes[inst.arg]; break;
            case VmOp::OP_UPLUS:
            case VmOp::OP_ZERO_DX:
                v = inv_vals[inst.s1];
                break;
            case VmOp::OP_NEG:
                v = -inv_vals[inst.s1];
                break;
            case VmOp::OP_ADD: v = inv_vals[inst.s1] + inv_vals[inst.s2]; break;
            case VmOp::OP_SUB: v = inv_vals[inst.s1] - inv_vals[inst.s2]; break;
            case VmOp::OP_MUL: v = inv_vals[inst.s1] * inv_vals[inst.s2]; break;
            case VmOp::OP_DIV:
                if (inv_vals[inst.s2] == 0.0) return false;
                v = inv_vals[inst.s1] / inv_vals[inst.s2];
                break;
            default: {
                const int iop = static_cast<int>(inst.op);
                if ((iop >= static_cast<int>(VmOp::OP_ZERO_DX) && iop <= static_cast<int>(VmOp::OP_TO_BOOL))
                    || (iop >= static_cast<int>(VmOp::OP_ABS) && iop <= static_cast<int>(VmOp::OP_AL_CYL_CORR))) {
                    if (!eval_op_unary(inst.op, inv_vals[inst.s1], v, dummy_ad)) return false;
                } else {
                    if (!eval_op_binary(inst.op, inv_vals[inst.s1], inv_vals[inst.s2], v, dummy_ad)) return false;
                }
                break;
            }
        }
        if (!std::isfinite(v)) return false;
        inv_vals[inst.dst] = v;
        double* rd = regs[inst.dst];
        for (int l = 0; l < SlBatchPlan::kChunk; ++l) rd[l] = v;
    }

    if (plan.out_is_inv) {
        const double ov = inv_vals[plan.out_reg];
        std::fill_n(dst, n_pts, ov);
        return true;
    }

    const int K = SlBatchPlan::kChunk;
    const std::size_t n_var = plan.var_insts.size();
    const SlInst* vi = plan.var_insts.data();
    std::size_t i = 0;
    for (; i + static_cast<std::size_t>(K) <= n_pts; i += static_cast<std::size_t>(K)) {
        for (std::size_t p = 0; p < n_var; ++p) {
            const SlInst& inst = vi[p];
            double* rd = regs[inst.dst];
            const double* a = regs[inst.s1];
            const double* b = regs[inst.s2];
            switch (inst.op) {
                case VmOp::OP_LOAD_RES_ARRAY: {
                    const double* src = res_arrays[inst.arg] + i;
                    for (int l = 0; l < K; ++l) rd[l] = src[l];
                    break;
                }
                case VmOp::OP_UPLUS:
                case VmOp::OP_ZERO_DX:
                    for (int l = 0; l < K; ++l) rd[l] = a[l];
                    break;
                case VmOp::OP_NEG:
                    for (int l = 0; l < K; ++l) rd[l] = -a[l];
                    break;
                case VmOp::OP_ABS:
                    for (int l = 0; l < K; ++l) rd[l] = std::abs(a[l]);
                    break;
                case VmOp::OP_SQRT: {
                    Eigen::Map<const Eigen::Array<double, K, 1>> va(a);
                    if ((va < 0.0).any()) return false;
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = va.sqrt();
                    break;
                }
                case VmOp::OP_EXP: {
                    Eigen::Map<const Eigen::Array<double, K, 1>> va(a);
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = (va < -745.1332191019412).select(0.0, va.max(-745.1332191019412).exp());
                    break;
                }
                case VmOp::OP_LN: {
                    Eigen::Map<const Eigen::Array<double, K, 1>> va(a);
                    if ((va <= 0.0).any()) return false;
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = va.log();
                    break;
                }
                case VmOp::OP_LOG10: {
                    Eigen::Map<const Eigen::Array<double, K, 1>> va(a);
                    if ((va <= 0.0).any()) return false;
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = va.log10();
                    break;
                }
                case VmOp::OP_SIN: {
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = Eigen::Map<const Eigen::Array<double, K, 1>>(a).sin();
                    break;
                }
                case VmOp::OP_COS: {
                    Eigen::Map<Eigen::Array<double, K, 1>> out_m(rd);
                    out_m = Eigen::Map<const Eigen::Array<double, K, 1>>(a).cos();
                    break;
                }
                case VmOp::OP_TAN:
                    for (int l = 0; l < K; ++l) rd[l] = std::tan(a[l]);
                    break;
                case VmOp::OP_ADD:
                    for (int l = 0; l < K; ++l) rd[l] = a[l] + b[l];
                    break;
                case VmOp::OP_SUB:
                    for (int l = 0; l < K; ++l) rd[l] = a[l] - b[l];
                    break;
                case VmOp::OP_MUL:
                    for (int l = 0; l < K; ++l) rd[l] = a[l] * b[l];
                    break;
                case VmOp::OP_DIV:
                    for (int l = 0; l < K; ++l) {
                        if (b[l] == 0.0) return false;
                        rd[l] = a[l] / b[l];
                    }
                    break;
                case VmOp::OP_POW: {
                    if (b[0] == 2.0 && b[1] == 2.0 && b[15] == 2.0) {
                        bool all2 = true;
                        for (int l = 2; l < K; ++l) { if (b[l] != 2.0) { all2 = false; break; } }
                        if (all2) {
                            for (int l = 0; l < K; ++l) rd[l] = a[l] * a[l];
                            break;
                        }
                    }
                    for (int l = 0; l < K; ++l) {
                        if (!eval_op_binary(VmOp::OP_POW, a[l], b[l], rd[l], dummy_ad)) return false;
                    }
                    break;
                }
                case VmOp::OP_MIN:
                    for (int l = 0; l < K; ++l) rd[l] = (a[l] <= b[l]) ? a[l] : b[l];
                    break;
                case VmOp::OP_MAX:
                    for (int l = 0; l < K; ++l) rd[l] = (a[l] >= b[l]) ? a[l] : b[l];
                    break;
                default: {
                    const int iop = static_cast<int>(inst.op);
                    const bool is_un = (iop >= static_cast<int>(VmOp::OP_ZERO_DX) && iop <= static_cast<int>(VmOp::OP_TO_BOOL))
                        || (iop >= static_cast<int>(VmOp::OP_ABS) && iop <= static_cast<int>(VmOp::OP_AL_CYL_CORR));
                    for (int l = 0; l < K; ++l) {
                        if (is_un) {
                            if (!eval_op_unary(inst.op, a[l], rd[l], dummy_ad)) return false;
                        } else {
                            if (!eval_op_binary(inst.op, a[l], b[l], rd[l], dummy_ad)) return false;
                        }
                    }
                    break;
                }
            }
        }
        const double* out_r = regs[plan.out_reg];
        double* d_out = dst + i;
        for (int l = 0; l < K; ++l) {
            if (!std::isfinite(out_r[l])) return false;
            d_out[l] = out_r[l];
        }
    }
    if (i < n_pts) {
        const int rem = static_cast<int>(n_pts - i);
        for (std::size_t p = 0; p < n_var; ++p) {
            const SlInst& inst = vi[p];
            double* rd = regs[inst.dst];
            const double* a = regs[inst.s1];
            const double* b = regs[inst.s2];
            if (inst.op == VmOp::OP_LOAD_RES_ARRAY) {
                const double* src = res_arrays[inst.arg] + i;
                for (int l = 0; l < rem; ++l) rd[l] = src[l];
            } else if (inst.op == VmOp::OP_ADD) {
                for (int l = 0; l < rem; ++l) rd[l] = a[l] + b[l];
            } else if (inst.op == VmOp::OP_SUB) {
                for (int l = 0; l < rem; ++l) rd[l] = a[l] - b[l];
            } else if (inst.op == VmOp::OP_MUL) {
                for (int l = 0; l < rem; ++l) rd[l] = a[l] * b[l];
            } else if (inst.op == VmOp::OP_EXP) {
                for (int l = 0; l < rem; ++l) rd[l] = (a[l] < -745.1332191019412) ? 0.0 : std::exp(a[l]);
            } else if (inst.op == VmOp::OP_UPLUS || inst.op == VmOp::OP_ZERO_DX) {
                for (int l = 0; l < rem; ++l) rd[l] = a[l];
            } else if (inst.op == VmOp::OP_NEG) {
                for (int l = 0; l < rem; ++l) rd[l] = -a[l];
            } else if (inst.op == VmOp::OP_DIV) {
                for (int l = 0; l < rem; ++l) {
                    if (b[l] == 0.0) return false;
                    rd[l] = a[l] / b[l];
                }
            } else {
                const int iop = static_cast<int>(inst.op);
                const bool is_un = (iop >= static_cast<int>(VmOp::OP_ZERO_DX) && iop <= static_cast<int>(VmOp::OP_TO_BOOL))
                    || (iop >= static_cast<int>(VmOp::OP_ABS) && iop <= static_cast<int>(VmOp::OP_AL_CYL_CORR));
                for (int l = 0; l < rem; ++l) {
                    if (is_un) {
                        if (!eval_op_unary(inst.op, a[l], rd[l], dummy_ad)) return false;
                    } else {
                        if (!eval_op_binary(inst.op, a[l], b[l], rd[l], dummy_ad)) return false;
                    }
                }
            }
        }
        const double* out_r = regs[plan.out_reg];
        double* d_out = dst + i;
        for (int l = 0; l < rem; ++l) {
            if (!std::isfinite(out_r[l])) return false;
            d_out[l] = out_r[l];
        }
    }
    return true;
}

template <typename T, typename CbT = const nb::object*>
inline bool eval_preamble(
    const VmProgram& prog,
    const double* base_prms_ptr,
    int seed_base_slot,
    const double* res_scalars,
    CbT callbacks,
    VmWorkspace<T>& ws
) {
    ws.reserve_for(prog);
    ws.ad_singular = false;
    for (int i = 0; i < prog.n_base_prms; ++i) {
        T v = make_val(base_prms_ptr[i], T{});
        if constexpr (is_dual_v<T>) {
            v.dx = (i == seed_base_slot) ? 1.0 : 0.0;
        }
        ws.prms[static_cast<std::size_t>(i)] = v;
    }
    std::unique_ptr<VmWorkspace<double>> scalar_ws;
    for (const auto& op : prog.preamble) {
        if (op.is_cnode) {
            if (op.slot < 0 || op.slot >= prog.n_consts) return false;
            if constexpr (is_dual_v<T>) {
                if (!scalar_ws) {
                    scalar_ws = std::make_unique<VmWorkspace<double>>();
                    scalar_ws->reserve_for(prog);
                    for (int i = 0; i < prog.n_total_prms; ++i) {
                        scalar_ws->prms[static_cast<std::size_t>(i)] = ws.prms[static_cast<std::size_t>(i)].val;
                    }
                    for (int i = 0; i < prog.n_consts; ++i) {
                        scalar_ws->cnodes[static_cast<std::size_t>(i)] = ws.cnodes[static_cast<std::size_t>(i)].val;
                    }
                }
                double c_val = 0.0;
                if (!exec_range<double>(
                        prog, op.pc_start, op.pc_end,
                        scalar_ws->prms.data(), scalar_ws->cnodes.data(),
                        res_scalars, nullptr, 0, 0, callbacks, *scalar_ws, c_val, prog.n_locals)
                    || !std::isfinite(c_val)) {
                    return false;
                }
                scalar_ws->cnodes[static_cast<std::size_t>(op.slot)] = c_val;
                ws.cnodes[static_cast<std::size_t>(op.slot)] = make_val(c_val, T{});
            } else {
                double c_val = 0.0;
                if (!exec_range<double>(
                        prog, op.pc_start, op.pc_end,
                        ws.prms.data(), ws.cnodes.data(),
                        res_scalars, nullptr, 0, 0, callbacks, ws, c_val, prog.n_locals)
                    || !std::isfinite(c_val)) {
                    return false;
                }
                ws.cnodes[static_cast<std::size_t>(op.slot)] = c_val;
            }
        } else {
            if (op.slot < 0 || op.slot >= prog.n_total_prms) return false;
            T val{};
            if (!exec_range(
                    prog, op.pc_start, op.pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    res_scalars, nullptr, 0, 0, callbacks, ws, val, prog.n_locals)) {
                return false;
            }
            ws.prms[static_cast<std::size_t>(op.slot)] = val;
            if constexpr (is_dual_v<T>) {
                if (scalar_ws) {
                    scalar_ws->prms[static_cast<std::size_t>(op.slot)] = val.val;
                }
            }
        }
    }
    return true;
}

template <typename T, typename CbT = const nb::object*>
inline bool eval_program_single(
    const VmProgram& prog,
    const double* base_prms_ptr,
    int seed_base_slot,
    const double* res_scalars,
    const double* const* res_arrays,
    std::size_t n_res_arrays,
    std::size_t pt_idx,
    CbT callbacks,
    VmWorkspace<T>& ws,
    T& out,
    int seed_res_arr_idx = -1
) {
    if (!eval_preamble(prog, base_prms_ptr, seed_base_slot, res_scalars, callbacks, ws)) {
        return false;
    }
    return exec_range(
        prog, prog.main_pc_start, prog.main_pc_end,
        ws.prms.data(), ws.cnodes.data(),
        res_scalars, res_arrays, n_res_arrays, pt_idx, callbacks, ws, out, prog.n_locals,
        seed_res_arr_idx
    );
}

inline bool eval_program_dual_batch_impl(
    const VmProgram& prog,
    const double* base_prms_ptr,
    int seed_base_slot,
    const double* res_scalars,
    const double* const* res_arrays,
    std::size_t n_res_arrays,
    std::size_t n_pts,
    int seed_res_arr_idx,
    double* val_out,
    double* dx_out,
    bool& ad_singular_out
) {
    ad_singular_out = false;
    if (prog.has_callbacks) {
        ad_singular_out = true;
        return false;
    }
    if (n_pts == 0) return true;

    VmWorkspace<Dual> pre_ws;
    if (!eval_preamble<Dual>(prog, base_prms_ptr, seed_base_slot, res_scalars, nullptr, pre_ws)) {
        ad_singular_out = pre_ws.ad_singular;
        return false;
    }

    std::atomic<bool> all_ok{true};
    std::atomic<bool> any_sing{false};
#ifdef _OPENMP
    if (n_pts >= 256) {
        const int nthreads = clamp_threads();
#pragma omp parallel num_threads(nthreads)
        {
            VmWorkspace<Dual> ws;
            ws.prms = pre_ws.prms;
            ws.cnodes = pre_ws.cnodes;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_pts); ++i) {
                if (!all_ok.load(std::memory_order_relaxed)) continue;
                Dual d{};
                const bool ok_i = exec_range<Dual>(
                    prog, prog.main_pc_start, prog.main_pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    res_scalars, res_arrays, n_res_arrays, static_cast<std::size_t>(i),
                    nullptr, ws, d, prog.n_locals, seed_res_arr_idx
                );
                if (ws.ad_singular) any_sing.store(true, std::memory_order_relaxed);
                if (!ok_i || !std::isfinite(d.val) || !std::isfinite(d.dx)) {
                    all_ok.store(false, std::memory_order_relaxed);
                } else {
                    if (val_out != nullptr) val_out[i] = d.val;
                    if (dx_out != nullptr) dx_out[i] = d.dx;
                }
            }
        }
        ad_singular_out = any_sing.load(std::memory_order_relaxed);
        return all_ok.load(std::memory_order_relaxed);
    }
#endif
    for (std::size_t i = 0; i < n_pts; ++i) {
        Dual d{};
        const bool ok_i = exec_range<Dual>(
            prog, prog.main_pc_start, prog.main_pc_end,
            pre_ws.prms.data(), pre_ws.cnodes.data(),
            res_scalars, res_arrays, n_res_arrays, i,
            nullptr, pre_ws, d, prog.n_locals, seed_res_arr_idx
        );
        if (pre_ws.ad_singular) ad_singular_out = true;
        if (!ok_i || !std::isfinite(d.val) || !std::isfinite(d.dx)) {
            return false;
        }
        if (val_out != nullptr) val_out[i] = d.val;
        if (dx_out != nullptr) dx_out[i] = d.dx;
    }
    return true;
}

struct RevTapeEntry {
    std::int32_t in0 = -1;
    std::int32_t in1 = -1;
    double d0 = 0.0;
    double d1 = 0.0;
};

struct RevVal {
    double val = 0.0;
    std::int32_t node = -1;
};

struct RevWorkspace {
    std::vector<RevVal> prms;
    std::vector<double> cnodes;
    std::array<RevVal, kSmallStackCap> small_stack{};
    std::array<RevVal, kSmallLocalsCap> small_locals{};
    std::vector<RevVal> big_locals;
    std::vector<RevTapeEntry> tape;
    std::vector<double> adj;
    bool ad_singular = false;

    void reserve_for(const VmProgram& prog) {
        if (static_cast<int>(prms.size()) < prog.n_total_prms) {
            prms.resize(static_cast<std::size_t>(prog.n_total_prms));
        }
        if (static_cast<int>(cnodes.size()) < prog.n_consts) {
            cnodes.resize(static_cast<std::size_t>(prog.n_consts));
        }
    }
};

inline bool exec_range_reverse(
    const VmProgram& prog,
    std::int32_t pc_start,
    std::int32_t pc_end,
    const RevVal* prms,
    const double* cnodes,
    const double* res_scalars,
    const double* const* res_arrays,
    std::size_t n_res_arrays,
    std::size_t pt_idx,
    RevWorkspace& ws,
    RevVal& result_out,
    int initial_locals = 0
) {
    const std::size_t n_insts = prog.code.size() / 2;
    if (pc_start < 0 || pc_end < pc_start || static_cast<std::size_t>(pc_end) > n_insts) {
        return false;
    }

    RevVal* stack = ws.small_stack.data();
    std::vector<RevVal> big_stack;
    int stack_cap = kSmallStackCap;
    int sp = 0;

    RevVal* locals = ws.small_locals.data();
    int locals_cap = kSmallLocalsCap;
    bool using_big_locals = (initial_locals > locals_cap);
    if (using_big_locals) {
        if (static_cast<int>(ws.big_locals.size()) < initial_locals) {
            ws.big_locals.resize(static_cast<std::size_t>(initial_locals));
        }
        locals = ws.big_locals.data();
        locals_cap = static_cast<int>(ws.big_locals.size());
    }

    auto ensure_stack = [&](int needed) {
        if (needed > stack_cap) {
            int new_cap = std::max(needed, stack_cap * 2);
            if (big_stack.empty()) {
                big_stack.assign(stack, stack + sp);
            }
            big_stack.resize(static_cast<std::size_t>(new_cap));
            stack = big_stack.data();
            stack_cap = new_cap;
        }
    };

    auto ensure_locals = [&](int needed) {
        if (needed > locals_cap) {
            int new_cap = std::max(needed, locals_cap * 2);
            if (!using_big_locals) {
                ws.big_locals.assign(locals, locals + locals_cap);
                using_big_locals = true;
            }
            ws.big_locals.resize(static_cast<std::size_t>(new_cap));
            locals = ws.big_locals.data();
            locals_cap = static_cast<int>(ws.big_locals.size());
        }
    };

    const std::int32_t n_base = prog.n_base_prms;
    auto push_tape = [&](double v, std::int32_t in0, std::int32_t in1, double d0, double d1) -> RevVal {
        const bool u0 = (in0 >= 0 && d0 != 0.0);
        const bool u1 = (in1 >= 0 && d1 != 0.0);
        if (!u0 && !u1) {
            return RevVal{v, -1};
        }
        const std::int32_t nid = n_base + static_cast<std::int32_t>(ws.tape.size());
        ws.tape.push_back(RevTapeEntry{u0 ? in0 : -1, u1 ? in1 : -1, u0 ? d0 : 0.0, u1 ? d1 : 0.0});
        return RevVal{v, nid};
    };

    CallFrame frames[kMaxCallDepth];
    int call_depth = 0;
    int const_depth = 0;
    std::int32_t fp = 0;
    std::int32_t next_fp = initial_locals;
    std::int32_t pc = pc_start;
    std::int32_t cur_end = pc_end;

    const std::int32_t* code = prog.code.data();
    const double* const_pool = prog.const_pool.data();

    while (true) {
        while (pc < cur_end) {
            const VmOp op = static_cast<VmOp>(code[2 * pc]);
            const std::int32_t arg = code[2 * pc + 1];

            switch (op) {
                case VmOp::OP_PUSH_CONST: {
                    if (arg < 0 || static_cast<std::size_t>(arg) >= prog.const_pool.size()) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = RevVal{const_pool[arg], -1};
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_PRM: {
                    if (prms == nullptr || arg < 0 || arg >= prog.n_total_prms) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = (const_depth > 0) ? RevVal{prms[arg].val, -1} : prms[arg];
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_RES_SCALAR: {
                    if (res_scalars == nullptr || arg < 0 || arg >= prog.n_res_scalars) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = RevVal{res_scalars[arg], -1};
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_RES_ARRAY: {
                    if (res_arrays == nullptr || arg < 0 || arg >= prog.n_res_arrays
                        || static_cast<std::size_t>(arg) >= n_res_arrays || res_arrays[arg] == nullptr) {
                        return false;
                    }
                    ensure_stack(sp + 1);
                    stack[sp++] = RevVal{res_arrays[arg][pt_idx], -1};
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_CNODE: {
                    if (cnodes == nullptr || arg < 0 || arg >= prog.n_consts) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = RevVal{cnodes[arg], -1};
                    ++pc;
                    break;
                }
                case VmOp::OP_LOAD_LOC: {
                    if (arg < 0 || fp + arg >= locals_cap) return false;
                    ensure_stack(sp + 1);
                    stack[sp++] = (const_depth > 0) ? RevVal{locals[fp + arg].val, -1} : locals[fp + arg];
                    ++pc;
                    break;
                }
                case VmOp::OP_STORE_LOC: {
                    if (sp < 1 || arg < 0 || fp + arg >= locals_cap) return false;
                    locals[fp + arg] = stack[--sp];
                    ++pc;
                    break;
                }
                case VmOp::OP_POP: {
                    if (sp < 1) return false;
                    --sp;
                    ++pc;
                    break;
                }
                case VmOp::OP_JMP: {
                    if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                    pc = arg;
                    break;
                }
                case VmOp::OP_JMP_IF_FALSE: {
                    if (sp < 1) return false;
                    const double v = stack[--sp].val;
                    if (v == 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        pc = arg;
                    } else {
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_DUP_JMP_IF_FALSE: {
                    if (sp < 1) return false;
                    if (stack[sp - 1].val == 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        stack[sp - 1] = RevVal{0.0, -1};
                        pc = arg;
                    } else {
                        --sp;
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_DUP_JMP_IF_TRUE: {
                    if (sp < 1) return false;
                    if (stack[sp - 1].val != 0.0) {
                        if (arg < 0 || static_cast<std::size_t>(arg) > n_insts) return false;
                        stack[sp - 1] = RevVal{1.0, -1};
                        pc = arg;
                    } else {
                        --sp;
                        ++pc;
                    }
                    break;
                }
                case VmOp::OP_LOOP_CHECK: {
                    if (arg < 0 || fp + arg >= locals_cap) return false;
                    const double nxt = locals[fp + arg].val + 1.0;
                    if (nxt > 1000000.0) return false;
                    locals[fp + arg] = RevVal{nxt, -1};
                    ++pc;
                    break;
                }
                case VmOp::OP_CALL_FN: {
                    if (call_depth >= kMaxCallDepth) return false;
                    if (arg < 0 || static_cast<std::size_t>(arg) >= prog.funcs.size()) return false;
                    const FnMeta& fn = prog.funcs[static_cast<std::size_t>(arg)];
                    if (fn.n_args < 0 || fn.n_locals < fn.n_args || sp < fn.n_args) return false;
                    if (fn.pc_start < 0 || fn.pc_end < fn.pc_start || static_cast<std::size_t>(fn.pc_end) > n_insts) {
                        return false;
                    }
                    ensure_locals(next_fp + fn.n_locals);
                    for (int k = fn.n_args - 1; k >= 0; --k) {
                        locals[next_fp + k] = stack[--sp];
                    }
                    frames[call_depth++] = CallFrame{pc + 1, cur_end, fp, next_fp, const_depth};
                    fp = next_fp;
                    next_fp = fp + fn.n_locals;
                    pc = fn.pc_start;
                    cur_end = fn.pc_end;
                    break;
                }
                case VmOp::OP_RET: {
                    if (call_depth == 0) {
                        if (sp < 1) return false;
                        result_out = stack[sp - 1];
                        return true;
                    }
                    const CallFrame& fr = frames[--call_depth];
                    const_depth = fr.saved_const_depth;
                    next_fp = fr.next_fp;
                    fp = fr.fp;
                    pc = fr.ret_pc;
                    cur_end = fr.pc_end;
                    break;
                }
                case VmOp::OP_ENTER_CONST: {
                    ++const_depth;
                    ++pc;
                    break;
                }
                case VmOp::OP_EXIT_CONST: {
                    if (const_depth > 0) --const_depth;
                    if (sp >= 1) {
                        stack[sp - 1].node = -1;
                    }
                    ++pc;
                    break;
                }
                case VmOp::OP_CALL_CB: {
                    ws.ad_singular = true;
                    return false;
                }
                case VmOp::OP_LN_NORMAL_X_AT_CD: {
                    if (sp < 4) return false;
                    const RevVal u = stack[sp - 4];
                    const RevVal s = stack[sp - 3];
                    const RevVal cd = stack[sp - 2];
                    const double cd_v = cd.val;
                    if (!(cd_v > 0.0 && cd_v < 1.0)) return false;
                    const double e = math_special::erfinv_scalar(2.0 * cd_v - 1.0);
                    const double z = math_special::kSqrt2 * e;
                    const double res_v = std::exp(u.val + s.val * z);
                    if (!std::isfinite(res_v)) return false;
                    RevVal out{res_v, -1};
                    if (u.node >= 0 || s.node >= 0 || cd.node >= 0) {
                        const double d_cd = (cd.node >= 0)
                            ? (res_v * s.val * math_special::kSqrt2 * math_special::kSqrtPi * std::exp(e * e))
                            : 0.0;
                        if (!std::isfinite(d_cd)) return false;
                        RevVal tmp = push_tape(res_v, u.node, s.node, res_v, res_v * z);
                        out = push_tape(res_v, tmp.node, cd.node, 1.0, d_cd);
                    }
                    sp -= 3;
                    stack[sp - 1] = out;
                    ++pc;
                    break;
                }
                default: {
                    const int iop = static_cast<int>(op);
                    if ((iop >= static_cast<int>(VmOp::OP_ZERO_DX) && iop <= static_cast<int>(VmOp::OP_TO_BOOL))
                        || (iop >= static_cast<int>(VmOp::OP_ABS) && iop <= static_cast<int>(VmOp::OP_AL_CYL_CORR))) {
                        if (sp < 1) return false;
                        const RevVal a = stack[sp - 1];
                        if (a.node < 0
                            || op == VmOp::OP_ZERO_DX
                            || op == VmOp::OP_NOT
                            || op == VmOp::OP_TO_BOOL
                            || op == VmOp::OP_FLOOR
                            || op == VmOp::OP_CEIL
                            || op == VmOp::OP_ROUND
                            || op == VmOp::OP_INT
                            || op == VmOp::OP_SIGN) {
                            double ov = 0.0;
                            if (!eval_op_unary(op, a.val, ov, ws.ad_singular) || !std::isfinite(ov)) return false;
                            stack[sp - 1] = RevVal{ov, -1};
                        } else {
                            Dual d{};
                            if (!eval_op_unary(op, Dual{a.val, 1.0}, d, ws.ad_singular)
                                || !std::isfinite(d.val) || !std::isfinite(d.dx)) {
                                ws.ad_singular = true;
                                return false;
                            }
                            stack[sp - 1] = push_tape(d.val, a.node, -1, d.dx, 0.0);
                        }
                        ++pc;
                    } else if ((iop >= static_cast<int>(VmOp::OP_ADD) && iop <= static_cast<int>(VmOp::OP_NE))
                               || (iop >= static_cast<int>(VmOp::OP_ATAN2) && iop <= static_cast<int>(VmOp::OP_VOIGT_IB_GL))) {
                        if (sp < 2) return false;
                        const RevVal a = stack[sp - 2];
                        const RevVal b = stack[sp - 1];
                        RevVal out{};
                        if ((a.node < 0 && b.node < 0) || (iop >= static_cast<int>(VmOp::OP_LT) && iop <= static_cast<int>(VmOp::OP_NE))) {
                            double ov = 0.0;
                            if (!eval_op_binary(op, a.val, b.val, ov, ws.ad_singular) || !std::isfinite(ov)) return false;
                            out = RevVal{ov, -1};
                        } else if (op == VmOp::OP_ADD) {
                            const double ov = a.val + b.val;
                            if (!std::isfinite(ov)) return false;
                            out = push_tape(ov, a.node, b.node, 1.0, 1.0);
                        } else if (op == VmOp::OP_SUB) {
                            const double ov = a.val - b.val;
                            if (!std::isfinite(ov)) return false;
                            out = push_tape(ov, a.node, b.node, 1.0, -1.0);
                        } else if (op == VmOp::OP_MUL) {
                            const double ov = a.val * b.val;
                            if (!std::isfinite(ov)) return false;
                            out = push_tape(ov, a.node, b.node, b.val, a.val);
                        } else if (op == VmOp::OP_DIV) {
                            if (b.val == 0.0) return false;
                            const double inv = 1.0 / b.val;
                            const double ov = a.val * inv;
                            if (!std::isfinite(ov)) return false;
                            out = push_tape(ov, a.node, b.node, inv, -a.val * inv * inv);
                        } else {
                            double d0 = 0.0, d1 = 0.0, ov = 0.0;
                            if (a.node >= 0) {
                                Dual r0{};
                                if (!eval_op_binary(op, Dual{a.val, 1.0}, Dual{b.val, 0.0}, r0, ws.ad_singular)
                                    || !std::isfinite(r0.val) || !std::isfinite(r0.dx)) {
                                    ws.ad_singular = true;
                                    return false;
                                }
                                ov = r0.val;
                                d0 = r0.dx;
                            }
                            if (b.node >= 0) {
                                Dual r1{};
                                if (!eval_op_binary(op, Dual{a.val, 0.0}, Dual{b.val, 1.0}, r1, ws.ad_singular)
                                    || !std::isfinite(r1.val) || !std::isfinite(r1.dx)) {
                                    ws.ad_singular = true;
                                    return false;
                                }
                                ov = r1.val;
                                d1 = r1.dx;
                            }
                            out = push_tape(ov, a.node, b.node, d0, d1);
                        }
                        --sp;
                        stack[sp - 1] = out;
                        ++pc;
                    } else {
                        return false;
                    }
                    break;
                }
            }
        }
        if (call_depth == 0) {
            break;
        }
        const CallFrame& fr = frames[--call_depth];
        const_depth = fr.saved_const_depth;
        next_fp = fr.next_fp;
        fp = fr.fp;
        pc = fr.ret_pc;
        cur_end = fr.pc_end;
    }

    if (sp < 1) return false;
    result_out = stack[sp - 1];
    return true;
}

inline bool eval_preamble_reverse(
    const VmProgram& prog,
    const double* base_prms_ptr,
    const double* res_scalars,
    RevWorkspace& ws
) {
    ws.reserve_for(prog);
    ws.tape.clear();
    ws.ad_singular = false;
    for (int i = 0; i < prog.n_base_prms; ++i) {
        ws.prms[static_cast<std::size_t>(i)] = RevVal{base_prms_ptr[i], static_cast<std::int32_t>(i)};
    }
    std::unique_ptr<VmWorkspace<double>> scalar_ws;
    for (const auto& op : prog.preamble) {
        if (op.is_cnode) {
            if (op.slot < 0 || op.slot >= prog.n_consts) return false;
            if (!scalar_ws) {
                scalar_ws = std::make_unique<VmWorkspace<double>>();
                scalar_ws->reserve_for(prog);
                for (int i = 0; i < prog.n_total_prms; ++i) {
                    scalar_ws->prms[static_cast<std::size_t>(i)] = ws.prms[static_cast<std::size_t>(i)].val;
                }
                for (int i = 0; i < prog.n_consts; ++i) {
                    scalar_ws->cnodes[static_cast<std::size_t>(i)] = ws.cnodes[static_cast<std::size_t>(i)];
                }
            }
            double c_val = 0.0;
            if (!exec_range<double>(
                    prog, op.pc_start, op.pc_end,
                    scalar_ws->prms.data(), scalar_ws->cnodes.data(),
                    res_scalars, nullptr, 0, 0, nullptr, *scalar_ws, c_val, prog.n_locals)
                || !std::isfinite(c_val)) {
                return false;
            }
            scalar_ws->cnodes[static_cast<std::size_t>(op.slot)] = c_val;
            ws.cnodes[static_cast<std::size_t>(op.slot)] = c_val;
        } else {
            if (op.slot < 0 || op.slot >= prog.n_total_prms) return false;
            RevVal val{};
            if (!exec_range_reverse(
                    prog, op.pc_start, op.pc_end,
                    ws.prms.data(), ws.cnodes.data(),
                    res_scalars, nullptr, 0, 0, ws, val, prog.n_locals)) {
                return false;
            }
            ws.prms[static_cast<std::size_t>(op.slot)] = val;
            if (scalar_ws) {
                scalar_ws->prms[static_cast<std::size_t>(op.slot)] = val.val;
            }
        }
    }
    return true;
}

inline void backprop_reverse_ad(
    const VmProgram& prog,
    const RevVal& out_rev,
    RevWorkspace& ws,
    std::size_t start_tape_idx = 0
) {
    const std::size_t n_nodes = static_cast<std::size_t>(prog.n_base_prms) + ws.tape.size();
    ws.adj.assign(n_nodes, 0.0);
    if (out_rev.node < 0) {
        return;
    }
    ws.adj[static_cast<std::size_t>(out_rev.node)] = 1.0;
    const std::int32_t n_base = prog.n_base_prms;
    for (std::size_t idx = ws.tape.size(); idx-- > start_tape_idx;) {
        const double w = ws.adj[static_cast<std::size_t>(n_base) + idx];
        if (w == 0.0) continue;
        const RevTapeEntry& e = ws.tape[idx];
        if (e.in0 >= 0) ws.adj[static_cast<std::size_t>(e.in0)] += w * e.d0;
        if (e.in1 >= 0) ws.adj[static_cast<std::size_t>(e.in1)] += w * e.d1;
    }
    for (std::size_t idx = start_tape_idx; idx-- > 0;) {
        const double w = ws.adj[static_cast<std::size_t>(n_base) + idx];
        if (w == 0.0) continue;
        const RevTapeEntry& e = ws.tape[idx];
        if (e.in0 >= 0) ws.adj[static_cast<std::size_t>(e.in0)] += w * e.d0;
        if (e.in1 >= 0) ws.adj[static_cast<std::size_t>(e.in1)] += w * e.d1;
    }
}

inline bool eval_program_reverse_ad(
    const VmProgram& prog,
    const double* base_prms_ptr,
    const double* res_scalars,
    RevWorkspace& ws,
    double& val_out
) {
    if (!eval_preamble_reverse(prog, base_prms_ptr, res_scalars, ws)) {
        return false;
    }
    RevVal out_rev{};
    if (!exec_range_reverse(
            prog, prog.main_pc_start, prog.main_pc_end,
            ws.prms.data(), ws.cnodes.data(),
            res_scalars, nullptr, 0, 0, ws, out_rev, prog.n_locals)
        || !std::isfinite(out_rev.val)) {
        return false;
    }
    val_out = out_rev.val;
    backprop_reverse_ad(prog, out_rev, ws, 0);
    return true;
}

}  // namespace newtopas_native
