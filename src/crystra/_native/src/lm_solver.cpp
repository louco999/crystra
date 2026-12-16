#include "lm_solver.hpp"

#include "common.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <Eigen/Sparse>

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace newtopas_native {

namespace {

inline void build_diag_scale_vec(
    const double* diag_vals,
    const double* override_ptr,
    std::size_t p,
    Eigen::VectorXd& out
) {
    out.resize(static_cast<Eigen::Index>(p));
    if (p == 0) return;
    if (override_ptr != nullptr) {
        for (std::size_t i = 0; i < p; ++i) {
            const double v = override_ptr[i];
            out(static_cast<Eigen::Index>(i)) = (std::isfinite(v) && v > 1e-30) ? v : 1.0;
        }
        return;
    }
    double d_max = 0.0;
    for (std::size_t i = 0; i < p; ++i) {
        const double av = std::abs(diag_vals[i]);
        if (std::isfinite(av) && av > d_max) {
            d_max = av;
        }
    }
    if (d_max <= 1e-30) {
        out.setOnes();
        return;
    }
    const double thresh = std::max(1e-30, std::min(1e-12, 1e-12 * d_max));
    for (std::size_t i = 0; i < p; ++i) {
        const double av = std::abs(diag_vals[i]);
        if (!std::isfinite(av) || av <= 0.0) {
            out(static_cast<Eigen::Index>(i)) = 1.0;
        } else {
            out(static_cast<Eigen::Index>(i)) = (av > thresh) ? av : thresh;
        }
    }
}

inline Eigen::VectorXd solve_dense_impl(
    const Eigen::MatrixXd& a_dense,
    const Eigen::VectorXd& g,
    double lam,
    const double* diag_scale_override,
    bool use_lu
) {
    const Eigen::Index p = g.size();
    if (p == 0) return Eigen::VectorXd(0);
    const Eigen::VectorXd rhs = -g;

    std::vector<double> diag_buf(static_cast<std::size_t>(p));
    for (Eigen::Index i = 0; i < p; ++i) {
        diag_buf[static_cast<std::size_t>(i)] = a_dense(i, i);
    }
    Eigen::VectorXd d_vec;
    build_diag_scale_vec(diag_buf.data(), diag_scale_override, static_cast<std::size_t>(p), d_vec);

    Eigen::MatrixXd sys_dense = a_dense;
    sys_dense.diagonal().array() += lam * d_vec.array();

    const Eigen::VectorXd diag_sys = sys_dense.diagonal().cwiseAbs();
    const double max_diag = diag_sys.maxCoeff();
    const double max_a_diag = (p > 0) ? a_dense.diagonal().cwiseAbs().maxCoeff() : 0.0;
    const double g_max = (p > 0) ? g.cwiseAbs().maxCoeff() : 0.0;
    Eigen::VectorXd g_eq(p);
    double g_eq_max = 0.0;
    for (Eigen::Index i = 0; i < p; ++i) {
        const double d_i = std::max(diag_sys(i), 1e-300);
        g_eq(i) = std::abs(g(i)) / std::sqrt(d_i);
        if (g_eq(i) > g_eq_max) g_eq_max = g_eq(i);
    }

    // Symmetric diagonal equilibration D^{-1/2} A D^{-1/2}
    Eigen::VectorXd scale_d(p);
    bool any_decoupled = false;
    for (Eigen::Index i = 0; i < p; ++i) {
        const double ds = diag_sys(i);
        const double ai = std::abs(a_dense(i, i));
        const double off_norm = sys_dense.row(i).cwiseAbs().sum()
                              + sys_dense.col(i).cwiseAbs().sum()
                              - 2.0 * ds;
        const bool decoupled_tiny = (
            ((off_norm <= 1e-30) && (
                (ds <= 1e-12 * max_diag) || ((ds <= 1e-5) && (ds <= 1e-9 * max_diag))
            ))
            || (max_a_diag > 0.0
                && ai <= 1e-20 * max_a_diag
                && off_norm <= 1e-12 * max_diag
                && (g_max <= 0.0 || std::abs(g(i)) <= 1e-11 * g_max)
                && (g_eq_max <= 0.0 || g_eq(i) <= 1e-8 * g_eq_max))
        );
        if (decoupled_tiny) {
            scale_d(i) = 0.0;
            any_decoupled = true;
        } else if (ds > 1e-30) {
            scale_d(i) = 1.0 / std::sqrt(ds);
        } else {
            scale_d(i) = 1.0;
        }
    }

    const Eigen::MatrixXd sys_eq = scale_d.asDiagonal() * sys_dense * scale_d.asDiagonal();
    const Eigen::VectorXd rhs_eq = scale_d.cwiseProduct(rhs);
    Eigen::MatrixXd sys_eq_solve;
    if (any_decoupled) {
        sys_eq_solve = sys_eq;
        for (Eigen::Index i = 0; i < p; ++i) {
            if (scale_d(i) == 0.0) {
                sys_eq_solve(i, i) = 1.0;
            }
        }
    }
    const Eigen::MatrixXd& sys_eq_ref = any_decoupled ? sys_eq_solve : sys_eq;

    if (use_lu) {
        if (lam > 0.0 && p >= 100) {
            Eigen::LLT<Eigen::MatrixXd> llt(sys_eq_ref);
            if (llt.info() == Eigen::Success) {
                const Eigen::VectorXd sol_eq = llt.solve(rhs_eq);
                if (sol_eq.allFinite()) {
                    const double rhs_eq_n = rhs_eq.norm();
                    const double res_eq_n = (sys_eq * sol_eq - rhs_eq).norm();
                    const double max_sol_eq = sol_eq.cwiseAbs().maxCoeff();
                    if ((rhs_eq_n <= 1e-30 || res_eq_n <= 1e-10 * rhs_eq_n) &&
                        max_sol_eq <= 1e8 * std::max(1.0, rhs_eq_n)) {
                        const Eigen::VectorXd sol_chol = scale_d.cwiseProduct(sol_eq);
                        if (sol_chol.allFinite()) {
                            return sol_chol;
                        }
                    }
                }
            }
        }
        Eigen::PartialPivLU<Eigen::MatrixXd> lu(sys_eq_ref);
        const Eigen::VectorXd sol_eq = lu.solve(rhs_eq);
        if (sol_eq.allFinite()) {
            const double rhs_eq_n = rhs_eq.norm();
            const double res_eq_n = (sys_eq * sol_eq - rhs_eq).norm();
            const double max_sol_eq = sol_eq.cwiseAbs().maxCoeff();
            if ((rhs_eq_n <= 1e-30 || res_eq_n <= 1e-4 * rhs_eq_n) &&
                max_sol_eq <= 1e8 * std::max(1.0, rhs_eq_n)) {
                const Eigen::VectorXd sol_lu = scale_d.cwiseProduct(sol_eq);
                if (sol_lu.allFinite()) {
                    return sol_lu;
                }
            }
        }
    }

    if (p > 32) {
        Eigen::LDLT<Eigen::MatrixXd> ldlt(sys_eq_ref);
        if (ldlt.info() == Eigen::Success) {
            const Eigen::VectorXd d_ldlt = ldlt.vectorD();
            const double d_max = d_ldlt.cwiseAbs().maxCoeff();
            const double d_min = d_ldlt.minCoeff();
            if (d_max > 0.0 && d_min > 1e-11 * d_max) {
                const Eigen::VectorXd sol_eq = ldlt.solve(rhs_eq);
                if (sol_eq.allFinite()) {
                    const double rhs_eq_n = rhs_eq.norm();
                    const double res_eq_n = (sys_eq * sol_eq - rhs_eq).norm();
                    if (rhs_eq_n <= 1e-30 || res_eq_n <= 1e-4 * rhs_eq_n) {
                        const Eigen::VectorXd sol_ls = scale_d.cwiseProduct(sol_eq);
                        if (sol_ls.allFinite()) {
                            return sol_ls;
                        }
                    }
                }
            }
        }
    }

    auto solve_from_svd = [&](const auto& svd) -> Eigen::VectorXd {
        const auto& svals = svd.singularValues();
        if (svals.size() == 0 || svals(0) <= 0.0) {
            return Eigen::VectorXd::Zero(p);
        }
        const double cutoff = 1e-12 * svals(0);
        Eigen::VectorXd inv_s(svals.size());
        for (Eigen::Index k = 0; k < svals.size(); ++k) {
            inv_s(k) = (svals(k) > cutoff) ? (1.0 / svals(k)) : 0.0;
        }
        const Eigen::VectorXd ut_rhs = svd.matrixU().transpose() * rhs_eq;
        const Eigen::VectorXd sol_eq = svd.matrixV() * inv_s.cwiseProduct(ut_rhs);
        const Eigen::VectorXd sol_ls = scale_d.cwiseProduct(sol_eq);
        if (!sol_ls.allFinite()) {
            return Eigen::VectorXd::Zero(p);
        }
        return sol_ls;
    };
    if (p > 32) {
#if EIGEN_VERSION_AT_LEAST(5, 0, 0)
        Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(sys_eq);
#else
        Eigen::BDCSVD<Eigen::MatrixXd> svd(sys_eq, Eigen::ComputeThinU | Eigen::ComputeThinV);
#endif
        return solve_from_svd(svd);
    }
#if EIGEN_VERSION_AT_LEAST(5, 0, 0)
    Eigen::JacobiSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(sys_eq);
#else
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(sys_eq, Eigen::ComputeThinU | Eigen::ComputeThinV);
#endif
    return solve_from_svd(svd);
}

inline Eigen::VectorXd solve_csc_impl(
    std::size_t p,
    const double* csc_data,
    const std::int64_t* csc_indices,
    const std::int64_t* csc_indptr,
    const Eigen::VectorXd& g,
    double lam,
    const double* diag_scale_override,
    bool use_lu
) {
    if (p == 0) return Eigen::VectorXd(0);
    const Eigen::VectorXd rhs = -g;

    std::vector<double> diag_a(p, 0.0);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<std::size_t>(csc_indptr[p]) + p);

    for (std::size_t j = 0; j < p; ++j) {
        const std::int64_t p0 = csc_indptr[j];
        const std::int64_t p1 = csc_indptr[j + 1];
        for (std::int64_t idx = p0; idx < p1; ++idx) {
            const std::int64_t i = csc_indices[idx];
            const double v = csc_data[idx];
            if (i == static_cast<std::int64_t>(j)) {
                diag_a[j] += v;
            }
            if (v != 0.0) {
                triplets.emplace_back(static_cast<int>(i), static_cast<int>(j), v);
            }
        }
    }

    Eigen::VectorXd d_vec;
    build_diag_scale_vec(diag_a.data(), diag_scale_override, p, d_vec);

    for (std::size_t j = 0; j < p; ++j) {
        const double dv = lam * d_vec(static_cast<Eigen::Index>(j));
        if (dv != 0.0) {
            triplets.emplace_back(static_cast<int>(j), static_cast<int>(j), dv);
        }
    }

    Eigen::SparseMatrix<double> sys_mat(static_cast<int>(p), static_cast<int>(p));
    sys_mat.setFromTriplets(triplets.begin(), triplets.end());
    sys_mat.makeCompressed();

    {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        ldlt.compute(sys_mat);
        if (ldlt.info() == Eigen::Success) {
            Eigen::VectorXd sol = ldlt.solve(rhs);
            if (sol.allFinite()) {
                const double rhs_n = rhs.norm();
                const double res_n = (sys_mat * sol - rhs).norm();
                if (rhs_n <= 1e-30 || res_n <= 1e-6 * rhs_n) {
                    return sol;
                }
            }
        }
    }
    {
        Eigen::SparseLU<Eigen::SparseMatrix<double>> slu;
        slu.analyzePattern(sys_mat);
        slu.factorize(sys_mat);
        if (slu.info() == Eigen::Success) {
            Eigen::VectorXd sol = slu.solve(rhs);
            if (sol.allFinite()) {
                const double rhs_n = rhs.norm();
                const double res_n = (sys_mat * sol - rhs).norm();
                if (rhs_n <= 1e-30 || res_n <= 1e-6 * rhs_n) {
                    return sol;
                }
            }
        }
    }
    {
        Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper,
                                 Eigen::DiagonalPreconditioner<double>> cg;
        cg.setTolerance(1e-10);
        cg.setMaxIterations(std::max<Eigen::Index>(200, 10 * static_cast<Eigen::Index>(p)));
        cg.compute(sys_mat);
        if (cg.info() == Eigen::Success) {
            Eigen::VectorXd sol = cg.solve(rhs);
            if (cg.info() == Eigen::Success && sol.allFinite()) {
                return sol;
            }
        }
    }

    Eigen::MatrixXd a_dense = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p));
    for (std::size_t j = 0; j < p; ++j) {
        const std::int64_t p0 = csc_indptr[j];
        const std::int64_t p1 = csc_indptr[j + 1];
        for (std::int64_t idx = p0; idx < p1; ++idx) {
            a_dense(static_cast<Eigen::Index>(csc_indices[idx]), static_cast<Eigen::Index>(j)) += csc_data[idx];
        }
    }
    return solve_dense_impl(a_dense, g, lam, diag_scale_override, use_lu);
}

inline Eigen::VectorXd solve_pcg_matrix_free_impl(
    const Eigen::MatrixXd& j_sub,       // (m, n_sub)
    const Eigen::VectorXd& rhs_sub,     // (n_sub,)
    const Eigen::VectorXd& lam_d_eff,   // (n_sub,)
    const Eigen::VectorXd& a_diag_sub,  // (n_sub,)
    const Eigen::MatrixXd* a_rest_sub,
    const Eigen::VectorXd* a_pen_sub,
    double rtol,
    Eigen::Index maxiter,
    bool& converged_out
) {
    const Eigen::Index n = rhs_sub.size();
    converged_out = false;
    if (n == 0) {
        converged_out = true;
        return Eigen::VectorXd(0);
    }
    const double rhs_norm = rhs_sub.norm();
    if (rhs_norm <= 1e-30) {
        converged_out = true;
        return Eigen::VectorXd::Zero(n);
    }

    Eigen::VectorXd m_inv(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double md = a_diag_sub(i) + lam_d_eff(i);
        m_inv(i) = (md > 1e-30) ? (1.0 / md) : 1.0;
    }

    Eigen::VectorXd tmp_m(j_sub.rows());
    auto apply_a = [&](const Eigen::VectorXd& v, Eigen::VectorXd& out) {
        if (j_sub.rows() > 0) {
            tmp_m.noalias() = j_sub * v;
            out.noalias() = j_sub.transpose() * tmp_m;
        } else {
            out.setZero(n);
        }
        out.array() += lam_d_eff.array() * v.array();
        if (a_rest_sub != nullptr) {
            out.noalias() += (*a_rest_sub) * v;
        }
        if (a_pen_sub != nullptr) {
            out.array() += a_pen_sub->array() * v.array();
        }
    };

    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd r = rhs_sub;
    Eigen::VectorXd z = m_inv.cwiseProduct(r);
    Eigen::VectorXd p_vec = z;
    Eigen::VectorXd ap(n);
    double rz_old = r.dot(z);
    const double tol_abs = rtol * rhs_norm;

    for (Eigen::Index it = 0; it < maxiter; ++it) {
        if (r.norm() <= tol_abs) {
            converged_out = true;
            break;
        }
        apply_a(p_vec, ap);
        const double p_ap = p_vec.dot(ap);
        if (!std::isfinite(p_ap) || p_ap <= 1e-300) {
            break;
        }
        const double alpha = rz_old / p_ap;
        if (!std::isfinite(alpha)) {
            break;
        }
        x.noalias() += alpha * p_vec;
        r.noalias() -= alpha * ap;
        if (r.norm() <= tol_abs) {
            converged_out = true;
            break;
        }
        z = m_inv.cwiseProduct(r);
        const double rz_new = r.dot(z);
        if (!std::isfinite(rz_new) || std::abs(rz_old) <= 1e-300) {
            break;
        }
        const double beta = rz_new / rz_old;
        p_vec = z + beta * p_vec;
        rz_old = rz_new;
    }

    if (!x.allFinite()) {
        converged_out = false;
    }
    return x;
}

// 1. Assemble normal equations J^T W J, optional g = J^T W r, optional element_tol pruning & CSC
nb::tuple assemble_normal_eqs_native(
    const NbArray2DConst<double>& J_arr,
    std::optional<NbArray1DConst<double>> r_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> weights_opt = std::nullopt,
    double element_tol = 0.0,
    double percent_zeros_threshold = 50.0,
    bool approximate_a = false,
    double memory_limit_mb = -1.0,
    bool force_dense = false
) {
    (void)approximate_a;
    const std::size_t m = J_arr.shape(0);
    const std::size_t p = J_arr.shape(1);
    if (r_opt && r_opt->shape(0) != m) {
        throw std::invalid_argument("Residual vector length mismatch in assemble_normal_eqs");
    }
    if (weights_opt && weights_opt->shape(0) != m) {
        throw std::invalid_argument("Weights vector length mismatch in assemble_normal_eqs");
    }

    auto a_dense_arr = make_numpy_2d<double>(p, p);
    auto g_arr = make_numpy_1d<double>(r_opt ? p : 0);
    auto diag_arr = make_numpy_1d<double>(p);

    if (p == 0) {
        auto empty_f = make_numpy_1d<double>(0);
        auto empty_i = make_numpy_1d<std::int64_t>(0);
        auto indptr_e = make_numpy_1d<std::int64_t>(1);
        indptr_e.data()[0] = 0;
        return nb::make_tuple(
            a_dense_arr, g_arr, diag_arr, false,
            empty_f, empty_i, indptr_e,
            std::size_t(0), 0.0, 100.0);
    }

    const double* J_ptr = J_arr.data();
    const double* r_ptr = r_opt ? r_opt->data() : nullptr;
    const double* w_ptr = weights_opt ? weights_opt->data() : nullptr;
    double* a_ptr = a_dense_arr.data();
    double* g_ptr = r_opt ? g_arr.data() : nullptr;
    double* d_ptr = diag_arr.data();

    bool is_sparse_out = false;
    std::vector<double> csc_data_v;
    std::vector<std::int64_t> csc_idx_v;
    std::vector<std::int64_t> csc_indptr_v;
    std::size_t n_nonzero = 0;
    double pct_zeros = 0.0;
    double pct_nonzero = 100.0;

    {
        nb::gil_scoped_release release;

        if (m > 0) {
            std::vector<double> w_sqrt(m, 1.0);
            if (w_ptr != nullptr) {
                for (std::size_t k = 0; k < m; ++k) {
                    const double wk = w_ptr[k];
                    w_sqrt[k] = (std::isfinite(wk) && wk > 0.0) ? std::sqrt(wk) : 0.0;
                }
            }
            Eigen::VectorXd r_eff_vec;
            if (r_ptr != nullptr) {
                r_eff_vec.resize(static_cast<Eigen::Index>(m));
                for (std::size_t k = 0; k < m; ++k) {
                    r_eff_vec(static_cast<Eigen::Index>(k)) = w_sqrt[k] * r_ptr[k];
                }
            }

            const std::size_t nthreads_omp = static_cast<std::size_t>(clamp_threads());
            const std::size_t max_threads_mem = (p > 0)
                ? std::max<std::size_t>(1, (256ULL << 20) / (p * p * sizeof(double)))
                : 1;
            const int blk_threads = static_cast<int>(std::min(nthreads_omp, max_threads_mem));

            if (m >= 1024 && p >= 64 && m * p >= 250000ULL && blk_threads >= 1) {
                // Deterministic row-chunked active-column GEMM: avoids O(m*p) copy & zero-column FLOPs
                const std::size_t kRowChunk = (m >= 16384) ? 1024 : 256;
                const std::size_t n_chunks = (m + kRowChunk - 1) / kRowChunk;
                const int eff_threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(blk_threads), n_chunks));
                std::vector<Eigen::MatrixXd> tl_a(
                    static_cast<std::size_t>(eff_threads),
                    Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p))
                );
                std::vector<Eigen::VectorXd> tl_g;
                if (g_ptr != nullptr) {
                    tl_g.resize(
                        static_cast<std::size_t>(eff_threads),
                        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(p))
                    );
                }

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads) if (eff_threads > 1)
#endif
                {
#ifdef _OPENMP
                    const int tid = (eff_threads > 1) ? omp_get_thread_num() : 0;
#else
                    const int tid = 0;
#endif
                    Eigen::MatrixXd& a_loc = tl_a[static_cast<std::size_t>(tid)];
                    Eigen::VectorXd* g_loc = (g_ptr != nullptr) ? &tl_g[static_cast<std::size_t>(tid)] : nullptr;
                    std::vector<std::uint8_t> is_act(p, 0);
                    std::vector<std::size_t> act_cols;
                    act_cols.reserve(64);
                    Eigen::MatrixXd j_sub;
                    Eigen::MatrixXd a_sub;
                    Eigen::VectorXd r_sub;
                    Eigen::VectorXd g_sub;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t c_idx = 0; c_idx < static_cast<std::ptrdiff_t>(n_chunks); ++c_idx) {
                        const std::size_t r0 = static_cast<std::size_t>(c_idx) * kRowChunk;
                        const std::size_t r1 = std::min(m, r0 + kRowChunk);
                        const std::size_t len_r = r1 - r0;

                        std::fill(is_act.begin(), is_act.end(), 0);
                        act_cols.clear();
                        for (std::size_t k = r0; k < r1; ++k) {
                            if (w_sqrt[k] == 0.0) continue;
                            const double* row_p = J_ptr + k * p;
                            for (std::size_t j = 0; j < p; ++j) {
                                if (!is_act[j] && row_p[j] != 0.0) {
                                    is_act[j] = 1;
                                }
                            }
                        }
                        for (std::size_t j = 0; j < p; ++j) {
                            if (is_act[j]) act_cols.push_back(j);
                        }
                        const std::size_t k_act = act_cols.size();
                        if (k_act == 0) continue;

                        j_sub.resize(static_cast<Eigen::Index>(len_r), static_cast<Eigen::Index>(k_act));
                        for (std::size_t c = 0; c < k_act; ++c) {
                            const std::size_t jc = act_cols[c];
                            double* dst_c = j_sub.data() + static_cast<std::size_t>(c) * len_r;
                            for (std::size_t dr = 0; dr < len_r; ++dr) {
                                const std::size_t rr = r0 + dr;
                                dst_c[dr] = w_sqrt[rr] * J_ptr[rr * p + jc];
                            }
                        }

                        if (g_loc != nullptr) {
                            r_sub.resize(static_cast<Eigen::Index>(len_r));
                            for (std::size_t dr = 0; dr < len_r; ++dr) {
                                r_sub(static_cast<Eigen::Index>(dr)) = r_eff_vec(static_cast<Eigen::Index>(r0 + dr));
                            }
                            g_sub.noalias() = j_sub.transpose() * r_sub;
                            for (std::size_t c = 0; c < k_act; ++c) {
                                (*g_loc)(static_cast<Eigen::Index>(act_cols[c])) += g_sub(static_cast<Eigen::Index>(c));
                            }
                        }

                        a_sub.resize(static_cast<Eigen::Index>(k_act), static_cast<Eigen::Index>(k_act));
                        a_sub.noalias() = j_sub.transpose() * j_sub;
                        for (std::size_t c = 0; c < k_act; ++c) {
                            const Eigen::Index jc = static_cast<Eigen::Index>(act_cols[c]);
                            for (std::size_t r_a = 0; r_a <= c; ++r_a) {
                                const Eigen::Index ir = static_cast<Eigen::Index>(act_cols[r_a]);
                                a_loc(ir, jc) += a_sub(static_cast<Eigen::Index>(r_a), static_cast<Eigen::Index>(c));
                            }
                        }
                    }
                }

                std::fill(a_ptr, a_ptr + p * p, 0.0);
                if (g_ptr != nullptr) std::fill(g_ptr, g_ptr + p, 0.0);
                for (int t = 0; t < eff_threads; ++t) {
                    const Eigen::MatrixXd& al = tl_a[static_cast<std::size_t>(t)];
#ifdef _OPENMP
#pragma omp parallel for num_threads(eff_threads) schedule(static) if (p >= 128 && eff_threads > 1)
#endif
                    for (std::ptrdiff_t jp = 0; jp < static_cast<std::ptrdiff_t>(p); ++jp) {
                        const std::size_t j = static_cast<std::size_t>(jp);
                        for (std::size_t i = 0; i <= j; ++i) {
                            a_ptr[i * p + j] += al(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                        }
                    }
                    if (g_ptr != nullptr) {
                        const Eigen::VectorXd& gl = tl_g[static_cast<std::size_t>(t)];
                        for (std::size_t j = 0; j < p; ++j) {
                            g_ptr[j] += gl(static_cast<Eigen::Index>(j));
                        }
                    }
                }
#ifdef _OPENMP
#pragma omp parallel for num_threads(eff_threads) schedule(static) if (p >= 128 && eff_threads > 1)
#endif
                for (std::ptrdiff_t jp = 0; jp < static_cast<std::ptrdiff_t>(p); ++jp) {
                    const std::size_t j = static_cast<std::size_t>(jp);
                    for (std::size_t i = 0; i < j; ++i) {
                        a_ptr[j * p + i] = a_ptr[i * p + j];
                    }
                }
            } else {
                // Pack J into column-major J_col (m * p) with w_sqrt applied
                Eigen::MatrixXd J_col(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(p));
#ifdef _OPENMP
                const int nthreads = clamp_threads();
                if (p >= 2 && m * p >= 4096 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
                    for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(p); ++j) {
                        double* col_dst = J_col.data() + static_cast<std::size_t>(j) * m;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        for (std::size_t k = 0; k < m; ++k) {
                            col_dst[k] = w_sqrt[k] * J_ptr[k * p + ju];
                        }
                    }
                } else
#endif
                {
                    for (std::size_t j = 0; j < p; ++j) {
                        double* col_dst = J_col.data() + j * m;
                        for (std::size_t k = 0; k < m; ++k) {
                            col_dst[k] = w_sqrt[k] * J_ptr[k * p + j];
                        }
                    }
                }

                // Deterministic column-strip Eigen GEMM: bit-identical OMP=1 vs OMP=4
                constexpr std::size_t kStrip = 64;
                const std::size_t n_strips = (p + kStrip - 1) / kStrip;
                auto compute_strip = [&](std::size_t s_idx) {
                    const Eigen::Index j0 = static_cast<Eigen::Index>(s_idx * kStrip);
                    const Eigen::Index w_s = static_cast<Eigen::Index>(std::min(kStrip, p - s_idx * kStrip));
                    const Eigen::Index j1 = j0 + w_s;
                    if (g_ptr != nullptr) {
                        Eigen::VectorXd gs(w_s);
                        gs.noalias() = J_col.middleCols(j0, w_s).transpose() * r_eff_vec;
                        for (Eigen::Index c = 0; c < w_s; ++c) {
                            g_ptr[static_cast<std::size_t>(j0 + c)] = gs(c);
                        }
                    }
                    Eigen::MatrixXd panel(j1, w_s);
                    panel.noalias() = J_col.leftCols(j1).transpose() * J_col.middleCols(j0, w_s);
                    for (Eigen::Index c = 0; c < w_s; ++c) {
                        const std::size_t j = static_cast<std::size_t>(j0 + c);
                        for (Eigen::Index r_i = 0; r_i <= j0 + c; ++r_i) {
                            const double val = panel(r_i, c);
                            const std::size_t i = static_cast<std::size_t>(r_i);
                            a_ptr[i * p + j] = val;
                            a_ptr[j * p + i] = val;
                        }
                    }
                };

#ifdef _OPENMP
                if (n_strips >= 2 && nthreads > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static, 1)
                    for (std::ptrdiff_t s_idx = 0; s_idx < static_cast<std::ptrdiff_t>(n_strips); ++s_idx) {
                        compute_strip(static_cast<std::size_t>(s_idx));
                    }
                } else
#endif
                {
                    for (std::size_t s_idx = 0; s_idx < n_strips; ++s_idx) {
                        compute_strip(s_idx);
                    }
                }
            }
        } else {
            std::fill(a_ptr, a_ptr + p * p, 0.0);
            if (g_ptr != nullptr) std::fill(g_ptr, g_ptr + p, 0.0);
        }

        // Scale-invariant off-diagonal pruning
        if (element_tol > 0.0 && p > 1) {
            std::vector<double> abs_diag(p);
            for (std::size_t i = 0; i < p; ++i) abs_diag[i] = std::abs(a_ptr[i * p + i]);
            for (std::size_t i = 0; i < p; ++i) {
                const double di = abs_diag[i];
                for (std::size_t j = i + 1; j < p; ++j) {
                    const double dj = abs_diag[j];
                    const double denom = std::sqrt(di * dj);
                    const double aij = a_ptr[i * p + j];
                    if (denom <= 0.0 || std::abs(aij) < element_tol * denom) {
                        a_ptr[i * p + j] = 0.0;
                        a_ptr[j * p + i] = 0.0;
                    }
                }
            }
        }

        for (std::size_t i = 0; i < p; ++i) {
            d_ptr[i] = a_ptr[i * p + i];
        }

        for (std::size_t idx = 0; idx < p * p; ++idx) {
            if (a_ptr[idx] != 0.0) ++n_nonzero;
        }
        const std::size_t n_total = p * p;
        pct_zeros = 100.0 * static_cast<double>(n_total - n_nonzero) / static_cast<double>(n_total);
        pct_nonzero = 100.0 - pct_zeros;

        const bool exceeds_mem = (memory_limit_mb > 0.0) &&
            ((static_cast<double>(n_total) * 8.0) / (1024.0 * 1024.0) > memory_limit_mb);
        if (!force_dense && (pct_zeros >= percent_zeros_threshold || exceeds_mem)) {
            is_sparse_out = true;
            csc_indptr_v.resize(p + 1, 0);
            csc_data_v.reserve(n_nonzero);
            csc_idx_v.reserve(n_nonzero);
            for (std::size_t j = 0; j < p; ++j) {
                csc_indptr_v[j] = static_cast<std::int64_t>(csc_data_v.size());
                for (std::size_t i = 0; i < p; ++i) {
                    const double v = a_ptr[i * p + j];
                    if (v != 0.0) {
                        csc_data_v.push_back(v);
                        csc_idx_v.push_back(static_cast<std::int64_t>(i));
                    }
                }
            }
            csc_indptr_v[p] = static_cast<std::int64_t>(csc_data_v.size());
        }
    }

    auto csc_data_arr = make_numpy_1d<double>(is_sparse_out ? csc_data_v.size() : 0);
    auto csc_idx_arr = make_numpy_1d<std::int64_t>(is_sparse_out ? csc_idx_v.size() : 0);
    auto csc_ptr_arr = make_numpy_1d<std::int64_t>(is_sparse_out ? csc_indptr_v.size() : 0);
    if (is_sparse_out) {
        if (!csc_data_v.empty()) {
            std::copy(csc_data_v.begin(), csc_data_v.end(), csc_data_arr.data());
            std::copy(csc_idx_v.begin(), csc_idx_v.end(), csc_idx_arr.data());
        }
        std::copy(csc_indptr_v.begin(), csc_indptr_v.end(), csc_ptr_arr.data());
    }

    return nb::make_tuple(
        a_dense_arr, g_arr, diag_arr, is_sparse_out,
        csc_data_arr, csc_idx_arr, csc_ptr_arr,
        n_nonzero, pct_zeros, pct_nonzero);
}

// 2. BFGS damped rank-2 secant update
nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig> bfgs_update_a_native(
    const NbArray2DConst<double>& a_prev_arr,
    const NbArray1DConst<double>& s_arr,
    const NbArray1DConst<double>& y_arr
) {
    const std::size_t p = s_arr.shape(0);
    if (y_arr.shape(0) != p || a_prev_arr.shape(0) != p || a_prev_arr.shape(1) != p) {
        throw std::invalid_argument("bfgs_update_a dimension mismatch");
    }
    auto out_arr = make_numpy_2d<double>(p, p);
    if (p == 0) return out_arr;

    const double* a_in = a_prev_arr.data();
    double* a_out = out_arr.data();
    const Eigen::Map<const Eigen::VectorXd> s = as_eigen_vec(s_arr);
    const Eigen::Map<const Eigen::VectorXd> y = as_eigen_vec(y_arr);

    nb::gil_scoped_release release;

    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a_cur(
        a_in, static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p));
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a_new(
        a_out, static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p));

    const double s_norm = s.norm();
    const double y_norm = y.norm();
    if (s_norm <= 1e-30 || y_norm <= 1e-30) {
        a_new = a_cur;
        return out_arr;
    }

    const double sy = s.dot(y);
    const Eigen::VectorXd a_s = a_cur * s;
    const double s_a_s = s.dot(a_s);
    if (s_a_s <= 1e-30) {
        a_new = a_cur;
        return out_arr;
    }

    Eigen::VectorXd y_eff;
    double sy_eff = sy;
    if (sy < 0.2 * s_a_s) {
        const double theta_d = (0.8 * s_a_s) / std::max(s_a_s - sy, 1e-30);
        y_eff = theta_d * y + (1.0 - theta_d) * a_s;
        sy_eff = s.dot(y_eff);
    } else {
        y_eff = y;
    }

    if (sy_eff <= 1e-24 * s_norm * std::max(y_norm, a_s.norm())) {
        a_new = a_cur;
        return out_arr;
    }

    Eigen::MatrixXd tmp = a_cur;
    tmp.noalias() -= (a_s * a_s.transpose()) / s_a_s;
    tmp.noalias() += (y_eff * y_eff.transpose()) / sy_eff;
    tmp = 0.5 * (tmp + tmp.transpose());
    if (!tmp.allFinite()) {
        a_new = a_cur;
    } else {
        a_new = tmp;
    }
    return out_arr;
}

// 3. Solve dense or sparse normal equations (A + lam D) x = -g
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> solve_sparse_a_native(
    std::optional<NbArray2DConst<double>> a_dense_opt,
    std::optional<NbArray1DConst<double>> csc_data_opt,
    std::optional<NbArray1DConst<std::int64_t>> csc_indices_opt,
    std::optional<NbArray1DConst<std::int64_t>> csc_indptr_opt,
    const NbArray1DConst<double>& g_arr,
    double lam,
    std::optional<NbArray1DConst<double>> diag_scale_opt = std::nullopt,
    bool use_lu = false
) {
    const std::size_t p = g_arr.shape(0);
    auto out_arr = make_numpy_1d<double>(p);
    if (p == 0) return out_arr;

    const Eigen::VectorXd g = as_eigen_vec(g_arr);
    const double* d_ovr = (diag_scale_opt && diag_scale_opt->shape(0) == p)
        ? diag_scale_opt->data()
        : nullptr;

    if (csc_data_opt && csc_indices_opt && csc_indptr_opt) {
        if (csc_indptr_opt->shape(0) != p + 1) {
            throw std::invalid_argument("CSC indptr length mismatch in solve_sparse_a");
        }
        const double* cd = csc_data_opt->data();
        const std::int64_t* ci = csc_indices_opt->data();
        const std::int64_t* cp = csc_indptr_opt->data();
        nb::gil_scoped_release release;
        Eigen::VectorXd sol = solve_csc_impl(p, cd, ci, cp, g, lam, d_ovr, use_lu);
        std::copy(sol.data(), sol.data() + p, out_arr.data());
        return out_arr;
    }

    if (!a_dense_opt || a_dense_opt->shape(0) != p || a_dense_opt->shape(1) != p) {
        throw std::invalid_argument("solve_sparse_a requires dense A (p,p) or CSC arrays");
    }
    const double* ap = a_dense_opt->data();
    nb::gil_scoped_release release;
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a_map(
        ap, static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p));
    Eigen::MatrixXd a_mat = a_map;
    Eigen::VectorXd sol = solve_dense_impl(a_mat, g, lam, d_ovr, use_lu);
    std::copy(sol.data(), sol.data() + p, out_arr.data());
    return out_arr;
}

// 4. Matrix-free CG normal equations solver
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> solve_cg_native(
    const NbArray2DConst<double>& J_arr,
    const NbArray1DConst<double>& r_arr,
    double lam,
    std::optional<NbArray1DConst<double>> diag_scale_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> weights_opt = std::nullopt,
    std::int64_t maxiter = -1,
    double rtol = 1e-10
) {
    const std::size_t m = J_arr.shape(0);
    const std::size_t p = J_arr.shape(1);
    if (r_arr.shape(0) != m) throw std::invalid_argument("r length mismatch in solve_cg");
    auto out_arr = make_numpy_1d<double>(p);
    if (p == 0 || m == 0) return out_arr;

    const double* J_ptr = J_arr.data();
    const double* r_ptr = r_arr.data();
    const double* w_ptr = (weights_opt && weights_opt->shape(0) == m) ? weights_opt->data() : nullptr;
    const double* d_ovr = (diag_scale_opt && diag_scale_opt->shape(0) == p) ? diag_scale_opt->data() : nullptr;

    nb::gil_scoped_release release;

    Eigen::MatrixXd j_eff(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(p));
    Eigen::VectorXd r_eff(static_cast<Eigen::Index>(m));
    if (w_ptr != nullptr) {
        for (std::size_t k = 0; k < m; ++k) {
            const double wk = w_ptr[k];
            const double ws = (std::isfinite(wk) && wk > 0.0) ? std::sqrt(wk) : 0.0;
            r_eff(static_cast<Eigen::Index>(k)) = ws * r_ptr[k];
            for (std::size_t j = 0; j < p; ++j) {
                j_eff(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(j)) = ws * J_ptr[k * p + j];
            }
        }
    } else {
        for (std::size_t k = 0; k < m; ++k) {
            r_eff(static_cast<Eigen::Index>(k)) = r_ptr[k];
            for (std::size_t j = 0; j < p; ++j) {
                j_eff(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(j)) = J_ptr[k * p + j];
            }
        }
    }

    const Eigen::VectorXd rhs = -(j_eff.transpose() * r_eff);
    if (rhs.norm() <= 1e-30) return out_arr;

    Eigen::VectorXd j_col_sq = j_eff.colwise().squaredNorm();
    Eigen::VectorXd d_vec;
    build_diag_scale_vec(j_col_sq.data(), d_ovr, p, d_vec);
    const Eigen::VectorXd lam_d = lam * d_vec;
    const Eigen::Index n_it = (maxiter > 0)
        ? static_cast<Eigen::Index>(maxiter)
        : std::max<Eigen::Index>(200, 10 * static_cast<Eigen::Index>(p));

    bool ok = false;
    Eigen::VectorXd sol = solve_pcg_matrix_free_impl(
        j_eff, rhs, lam_d, j_col_sq, nullptr, nullptr, rtol, n_it, ok);
    if (!sol.allFinite()) {
        return out_arr;
    }
    std::copy(sol.data(), sol.data() + p, out_arr.data());
    return out_arr;
}

// 5. Bounded active-set LM step solver
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> solve_bounded_step_native(
    const NbArray1DConst<double>& theta_arr,
    const NbArray1DConst<double>& g_total_arr,
    const NbArray1DConst<double>& min_vals_arr,
    const NbArray1DConst<double>& max_vals_arr,
    double lam,
    bool no_normal_equations,
    bool use_lu,
    std::optional<NbArray2DConst<double>> a_dense_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> csc_data_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> csc_indices_opt = std::nullopt,
    std::optional<NbArray1DConst<std::int64_t>> csc_indptr_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> j_eff_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> r_eff_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> diag_extra_opt = std::nullopt,
    std::optional<NbArray1DConst<double>> diag_scale_opt = std::nullopt,
    std::optional<NbArray2DConst<double>> a_rest_opt = std::nullopt
) {
    const std::size_t p = theta_arr.shape(0);
    if (g_total_arr.shape(0) != p || min_vals_arr.shape(0) != p || max_vals_arr.shape(0) != p) {
        throw std::invalid_argument("solve_bounded_step array length mismatch");
    }
    auto delta_arr = make_numpy_1d<double>(p);
    if (p == 0) return delta_arr;

    const double* th = theta_arr.data();
    const double* g = g_total_arr.data();
    const double* min_v = min_vals_arr.data();
    const double* max_v = max_vals_arr.data();
    const double* d_ovr = (diag_scale_opt && diag_scale_opt->shape(0) == p) ? diag_scale_opt->data() : nullptr;
    const double* d_ext = (diag_extra_opt && diag_extra_opt->shape(0) == p) ? diag_extra_opt->data() : nullptr;

    nb::gil_scoped_release release;

    std::vector<std::uint8_t> free_mask(p, 1);
    std::vector<std::uint8_t> at_min_mask(p, 0);
    std::vector<std::uint8_t> at_max_mask(p, 0);
    for (std::size_t j = 0; j < p; ++j) {
        const double val = th[j];
        const double step_dir = -g[j];
        if (std::isfinite(min_v[j])) {
            const double tol_lo = (min_v[j] != 0.0) ? (1e-12 * std::abs(min_v[j])) : 1e-15;
            if (val <= min_v[j] + tol_lo) {
                at_min_mask[j] = 1;
                if (step_dir <= 0.0) free_mask[j] = 0;
            }
        }
        if (std::isfinite(max_v[j])) {
            const double tol_hi = (max_v[j] != 0.0) ? (1e-12 * std::abs(max_v[j])) : 1e-15;
            if (val >= max_v[j] - tol_hi) {
                at_max_mask[j] = 1;
                if (step_dir >= 0.0) free_mask[j] = 0;
            }
        }
    }

    std::vector<std::size_t> free_idx;
    free_idx.reserve(p);
    for (std::size_t j = 0; j < p; ++j) {
        if (free_mask[j]) free_idx.push_back(j);
    }
    if (free_idx.empty()) return delta_arr;

    const bool use_no_normal = bool(no_normal_equations && !a_dense_opt && !csc_data_opt && j_eff_opt && r_eff_opt);
    const bool use_csc = bool(!use_no_normal && csc_data_opt && csc_indices_opt && csc_indptr_opt);
    const bool use_dense = bool(!use_no_normal && !use_csc && a_dense_opt);
    if (!use_no_normal && !use_csc && !use_dense) return delta_arr;

    auto solve_for_free = [&](const std::vector<std::size_t>& f_idx) -> Eigen::VectorXd {
        const std::size_t n_sub = f_idx.size();
        Eigen::VectorXd g_sub(static_cast<Eigen::Index>(n_sub));
        std::vector<double> d_ovr_sub_v;
        const double* d_ovr_sub = nullptr;
        if (d_ovr != nullptr) {
            d_ovr_sub_v.resize(n_sub);
            for (std::size_t k = 0; k < n_sub; ++k) d_ovr_sub_v[k] = d_ovr[f_idx[k]];
            d_ovr_sub = d_ovr_sub_v.data();
        }
        for (std::size_t k = 0; k < n_sub; ++k) {
            g_sub(static_cast<Eigen::Index>(k)) = g[f_idx[k]];
        }

        if (use_no_normal) {
            const std::size_t m = j_eff_opt->shape(0);
            const double* j_ptr = j_eff_opt->data();
            const double* r_ptr = r_eff_opt->data();
            Eigen::MatrixXd j_sub(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n_sub));
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t k = 0; k < n_sub; ++k) {
                    j_sub(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(k)) = j_ptr[i * p + f_idx[k]];
                }
            }
            Eigen::Map<const Eigen::VectorXd> r_eff(r_ptr, static_cast<Eigen::Index>(m));

            bool has_rest = false;
            Eigen::MatrixXd a_rest_sub;
            if (a_rest_opt && a_rest_opt->shape(0) == p && a_rest_opt->shape(1) == p) {
                const double* ar_ptr = a_rest_opt->data();
                for (std::size_t idx = 0; idx < p * p; ++idx) {
                    if (ar_ptr[idx] != 0.0) { has_rest = true; break; }
                }
                if (has_rest) {
                    a_rest_sub.resize(static_cast<Eigen::Index>(n_sub), static_cast<Eigen::Index>(n_sub));
                    for (std::size_t i = 0; i < n_sub; ++i) {
                        for (std::size_t k = 0; k < n_sub; ++k) {
                            a_rest_sub(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(k)) =
                                ar_ptr[f_idx[i] * p + f_idx[k]];
                        }
                    }
                }
            }

            bool has_pen = false;
            Eigen::VectorXd a_pen_sub;
            if (d_ext != nullptr) {
                for (std::size_t k = 0; k < n_sub; ++k) {
                    if (d_ext[f_idx[k]] > 0.0) { has_pen = true; break; }
                }
                if (has_pen) {
                    a_pen_sub.resize(static_cast<Eigen::Index>(n_sub));
                    for (std::size_t k = 0; k < n_sub; ++k) {
                        a_pen_sub(static_cast<Eigen::Index>(k)) = std::max(d_ext[f_idx[k]], 0.0);
                    }
                }
            }

            const bool has_extra_a = has_rest || has_pen;
            bool use_pure_cg = false;
            if (!has_extra_a && m > 0) {
                const Eigen::VectorXd jtr = j_sub.transpose() * r_eff;
                bool close = true;
                for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(n_sub); ++k) {
                    if (std::abs(jtr(k) - g_sub(k)) > 1e-12 + 1e-9 * std::abs(g_sub(k))) {
                        close = false;
                        break;
                    }
                }
                use_pure_cg = close;
            }

            if (use_pure_cg) {
                const Eigen::VectorXd j_col_sq = j_sub.colwise().squaredNorm();
                Eigen::VectorXd d_vec;
                build_diag_scale_vec(j_col_sq.data(), d_ovr_sub, n_sub, d_vec);
                const Eigen::VectorXd rhs_sub = -(j_sub.transpose() * r_eff);
                const Eigen::Index n_it = std::max<Eigen::Index>(200, 10 * static_cast<Eigen::Index>(n_sub));
                bool ok = false;
                Eigen::VectorXd s_out = solve_pcg_matrix_free_impl(
                    j_sub, rhs_sub, lam * d_vec, j_col_sq, nullptr, nullptr, 1e-10, n_it, ok);
                if (lam == 0.0 && s_out.norm() <= 1e-15 && g_sub.norm() > 1e-12) {
                    s_out = solve_pcg_matrix_free_impl(
                        j_sub, rhs_sub, 1e-6 * d_vec, j_col_sq, nullptr, nullptr, 1e-10, n_it, ok);
                }
                return s_out;
            }
            Eigen::VectorXd a_diag_sub = (m > 0)
                ? Eigen::VectorXd(j_sub.colwise().squaredNorm())
                : Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_sub));
            if (has_rest) a_diag_sub += a_rest_sub.diagonal();
            if (has_pen) a_diag_sub += a_pen_sub;

            Eigen::VectorXd d_vec;
            build_diag_scale_vec(a_diag_sub.data(), d_ovr_sub, n_sub, d_vec);
            const Eigen::VectorXd lam_d = lam * d_vec;
            Eigen::VectorXd lam_d_eff(static_cast<Eigen::Index>(n_sub));
            for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(n_sub); ++k) {
                lam_d_eff(k) = ((a_diag_sub(k) + lam_d(k)) > 1e-30)
                    ? lam_d(k)
                    : std::max(lam_d(k), 1e-6 * d_vec(k));
            }
            const Eigen::VectorXd rhs_sub = -g_sub;
            const Eigen::Index n_it = std::max<Eigen::Index>(200, 10 * static_cast<Eigen::Index>(n_sub));
            bool ok = false;
            Eigen::VectorXd s_out = solve_pcg_matrix_free_impl(
                j_sub, rhs_sub, lam_d_eff, a_diag_sub,
                has_rest ? &a_rest_sub : nullptr,
                has_pen ? &a_pen_sub : nullptr,
                1e-10, n_it, ok);
            if (!s_out.allFinite()) {
                Eigen::VectorXd lam_d_fb(static_cast<Eigen::Index>(n_sub));
                for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(n_sub); ++k) {
                    lam_d_fb(k) = std::max(lam_d_eff(k), 1e-6 * d_vec(k));
                }
                s_out = solve_pcg_matrix_free_impl(
                    j_sub, rhs_sub, lam_d_fb, a_diag_sub,
                    has_rest ? &a_rest_sub : nullptr,
                    has_pen ? &a_pen_sub : nullptr,
                    1e-10, n_it, ok);
                if (!s_out.allFinite()) {
                    for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(n_sub); ++k) {
                        const double denom = std::max(a_diag_sub(k) + lam_d_fb(k), 1.0);
                        s_out(k) = std::isfinite(rhs_sub(k)) ? (rhs_sub(k) / denom) : 0.0;
                    }
                }
            }
            return s_out;
        }
        if (use_csc) {
            std::vector<std::int64_t> full_to_sub(p, -1);
            for (std::size_t k = 0; k < n_sub; ++k) full_to_sub[f_idx[k]] = static_cast<std::int64_t>(k);
            const double* cd = csc_data_opt->data();
            const std::int64_t* ci = csc_indices_opt->data();
            const std::int64_t* cp = csc_indptr_opt->data();

            std::vector<double> sub_data;
            std::vector<std::int64_t> sub_idx;
            std::vector<std::int64_t> sub_ptr(n_sub + 1, 0);
            for (std::size_t k = 0; k < n_sub; ++k) {
                sub_ptr[k] = static_cast<std::int64_t>(sub_data.size());
                const std::size_t orig_col = f_idx[k];
                for (std::int64_t idx = cp[orig_col]; idx < cp[orig_col + 1]; ++idx) {
                    const std::int64_t srow = full_to_sub[static_cast<std::size_t>(ci[idx])];
                    if (srow >= 0) {
                        sub_data.push_back(cd[idx]);
                        sub_idx.push_back(srow);
                    }
                }
            }
            sub_ptr[n_sub] = static_cast<std::int64_t>(sub_data.size());
            return solve_csc_impl(
                n_sub, sub_data.data(), sub_idx.data(), sub_ptr.data(),
                g_sub, lam, d_ovr_sub, use_lu);
        }
        const double* ap = a_dense_opt->data();
        Eigen::MatrixXd a_sub(static_cast<Eigen::Index>(n_sub), static_cast<Eigen::Index>(n_sub));
        for (std::size_t i = 0; i < n_sub; ++i) {
            for (std::size_t k = 0; k < n_sub; ++k) {
                a_sub(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(k)) =
                    ap[f_idx[i] * p + f_idx[k]];
            }
        }
        return solve_dense_impl(a_sub, g_sub, lam, d_ovr_sub, use_lu);
    };

    Eigen::VectorXd sol_sub = solve_for_free(free_idx);

    // KKT active-set bound unlocking
    const std::size_t max_kkt = std::min<std::size_t>(p - free_idx.size(), 16);
    for (std::size_t kkt_pass = 0; kkt_pass < max_kkt; ++kkt_pass) {
        std::vector<std::size_t> clamped_idx;
        clamped_idx.reserve(p - free_idx.size());
        for (std::size_t j = 0; j < p; ++j) {
            if (!free_mask[j]) clamped_idx.push_back(j);
        }
        if (clamped_idx.empty()) break;

        const std::size_t n_clamped = clamped_idx.size();
        const std::size_t n_sub = free_idx.size();
        std::vector<double> grad_clamped(n_clamped, 0.0);
        for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
            grad_clamped[ci_k] = g[clamped_idx[ci_k]];
        }

        if (use_no_normal) {
            const std::size_t m = j_eff_opt->shape(0);
            const double* j_ptr = j_eff_opt->data();
            if (m > 0) {
                Eigen::VectorXd jv = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(m));
                for (std::size_t i = 0; i < m; ++i) {
                    double acc = 0.0;
                    for (std::size_t k = 0; k < n_sub; ++k) {
                        acc += j_ptr[i * p + free_idx[k]] * sol_sub(static_cast<Eigen::Index>(k));
                    }
                    jv(static_cast<Eigen::Index>(i)) = acc;
                }
                for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
                    const std::size_t jc = clamped_idx[ci_k];
                    double acc = 0.0;
                    for (std::size_t i = 0; i < m; ++i) {
                        acc += j_ptr[i * p + jc] * jv(static_cast<Eigen::Index>(i));
                    }
                    grad_clamped[ci_k] += acc;
                }
            }
            if (a_rest_opt && a_rest_opt->shape(0) == p && a_rest_opt->shape(1) == p) {
                const double* ar_ptr = a_rest_opt->data();
                for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
                    const std::size_t jc = clamped_idx[ci_k];
                    double acc = 0.0;
                    for (std::size_t k = 0; k < n_sub; ++k) {
                        acc += ar_ptr[jc * p + free_idx[k]] * sol_sub(static_cast<Eigen::Index>(k));
                    }
                    grad_clamped[ci_k] += acc;
                }
            }
        } else if (use_csc) {
            std::vector<std::int64_t> full_to_clamped(p, -1);
            for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
                full_to_clamped[clamped_idx[ci_k]] = static_cast<std::int64_t>(ci_k);
            }
            const double* cd = csc_data_opt->data();
            const std::int64_t* ci = csc_indices_opt->data();
            const std::int64_t* cp = csc_indptr_opt->data();
            for (std::size_t k = 0; k < n_sub; ++k) {
                const double sk = sol_sub(static_cast<Eigen::Index>(k));
                const std::size_t orig_col = free_idx[k];
                for (std::int64_t idx = cp[orig_col]; idx < cp[orig_col + 1]; ++idx) {
                    const std::int64_t crow = full_to_clamped[static_cast<std::size_t>(ci[idx])];
                    if (crow >= 0) {
                        grad_clamped[static_cast<std::size_t>(crow)] += cd[idx] * sk;
                    }
                }
            }
        } else if (use_dense) {
            const double* ap = a_dense_opt->data();
            for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
                const std::size_t jc = clamped_idx[ci_k];
                double acc = 0.0;
                for (std::size_t k = 0; k < n_sub; ++k) {
                    acc += ap[jc * p + free_idx[k]] * sol_sub(static_cast<Eigen::Index>(k));
                }
                grad_clamped[ci_k] += acc;
            }
        }

        std::int64_t best_j = -1;
        double best_viol = 0.0;
        for (std::size_t ci_k = 0; ci_k < n_clamped; ++ci_k) {
            const std::size_t jc = clamped_idx[ci_k];
            const bool is_lo = (at_min_mask[jc] != 0);
            const bool is_hi = (at_max_mask[jc] != 0);
            if (is_lo && is_hi) continue;
            const double gj_mod = grad_clamped[ci_k];
            if (!std::isfinite(gj_mod)) continue;
            const double tol_g = 1e-12 * std::max(1.0, std::abs(g[jc]));
            if (is_lo && gj_mod < -tol_g && (-gj_mod) > best_viol) {
                best_viol = -gj_mod;
                best_j = static_cast<std::int64_t>(jc);
            } else if (is_hi && gj_mod > tol_g && gj_mod > best_viol) {
                best_viol = gj_mod;
                best_j = static_cast<std::int64_t>(jc);
            }
        }
        if (best_j < 0) break;

        const std::size_t bj = static_cast<std::size_t>(best_j);
        std::vector<std::size_t> cand_free;
        cand_free.reserve(free_idx.size() + 1);
        std::size_t pos_best = 0;
        bool inserted = false;
        for (std::size_t k = 0; k < free_idx.size(); ++k) {
            if (!inserted && bj < free_idx[k]) {
                pos_best = cand_free.size();
                cand_free.push_back(bj);
                inserted = true;
            }
            cand_free.push_back(free_idx[k]);
        }
        if (!inserted) {
            pos_best = cand_free.size();
            cand_free.push_back(bj);
        }
        Eigen::VectorXd cand_sol = solve_for_free(cand_free);
        const double step_best = cand_sol(static_cast<Eigen::Index>(pos_best));
        if ((at_min_mask[bj] && step_best <= 0.0) || (at_max_mask[bj] && step_best >= 0.0)) {
            break;
        }
        free_mask[bj] = 1;
        free_idx.swap(cand_free);
        sol_sub = std::move(cand_sol);
    }

    double* out_p = delta_arr.data();
    for (std::size_t k = 0; k < free_idx.size(); ++k) {
        out_p[free_idx[k]] = sol_sub(static_cast<Eigen::Index>(k));
    }
    return delta_arr;
}

// 6. Per-iteration step cap clamping (x/y/z, beq, a/b/c, lattice_step_links)
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> clamp_step_caps_native(
    const NbArray1DConst<double>& theta_arr,
    const NbArray1DConst<double>& delta_arr,
    const NbArray1DConst<std::int32_t>& kw_kind_arr,   // 0=other, 1=xyz, 2=beq, 3=abc
    const NbArray1DConst<std::int8_t>& has_min_arr,
    const NbArray1DConst<std::int8_t>& has_max_arr,
    const NbArray1DConst<double>& min_vals_arr,
    const NbArray1DConst<double>& max_vals_arr,
    const NbArray1DConst<std::int32_t>& link_offs_arr, // (p + 1,)
    const NbArray1DConst<double>& link_c0_arr,
    const NbArray1DConst<double>& link_c1_arr,
    bool allow_lattice_caps
) {
    const std::size_t p = theta_arr.shape(0);
    if (delta_arr.shape(0) != p || kw_kind_arr.shape(0) != p ||
        has_min_arr.shape(0) != p || has_max_arr.shape(0) != p ||
        min_vals_arr.shape(0) != p || max_vals_arr.shape(0) != p ||
        link_offs_arr.shape(0) != p + 1) {
        throw std::invalid_argument("clamp_step_caps array shape mismatch");
    }
    auto out_arr = make_numpy_1d<double>(p);
    if (p == 0) return out_arr;

    const double* th = theta_arr.data();
    const double* d_in = delta_arr.data();
    const std::int32_t* kw = kw_kind_arr.data();
    const std::int8_t* h_min = has_min_arr.data();
    const std::int8_t* h_max = has_max_arr.data();
    const double* min_v = min_vals_arr.data();
    const double* max_v = max_vals_arr.data();
    const std::int32_t* l_offs = link_offs_arr.data();
    const double* c0_p = link_c0_arr.data();
    const double* c1_p = link_c1_arr.data();
    double* out = out_arr.data();

    nb::gil_scoped_release release;

    for (std::size_t j = 0; j < p; ++j) {
        out[j] = d_in[j];
        const bool has_min = (h_min[j] != 0);
        const bool has_max = (h_max[j] != 0);
        const int k = kw[j];

        if (!has_min && !has_max) {
            if (k == 1) {  // x, y, z
                if (std::isfinite(min_v[j]) && std::isfinite(max_v[j])) {
                    const double cap = 0.25 * (max_v[j] - min_v[j]);
                    if (cap > 0.0 && std::abs(out[j]) > cap) {
                        out[j] = std::copysign(cap, out[j]);
                    }
                }
                continue;
            }
            if (k == 2) {  // beq
                if (std::abs(out[j]) > 5.0) {
                    out[j] = std::copysign(5.0, out[j]);
                }
                continue;
            }
        }

        if (allow_lattice_caps && k == 3 && !(has_min && has_max)) {
            const double th_j = th[j];
            const double step_l = 0.005 * std::abs(th_j) + 0.05;
            double l_min_t;
            if (th_j > 1.5) l_min_t = std::max(1.5, th_j - step_l);
            else if (th_j > 0.0) l_min_t = std::max(1e-3, th_j - step_l);
            else l_min_t = th_j - step_l;
            const double lo_d = has_min ? -step_l : (l_min_t - th_j);
            const double hi_d = step_l;
            const double d_val = out[j];
            if (!has_min && d_val < lo_d) {
                out[j] = lo_d;
            } else if (!has_max && d_val > hi_d) {
                out[j] = hi_d;
            }
            continue;
        }

        const std::int32_t l0 = l_offs[j];
        const std::int32_t l1 = l_offs[j + 1];
        if (allow_lattice_caps && l1 > l0 && !(has_min && has_max)) {
            const double th_j = th[j];
            double lo_d = -std::numeric_limits<double>::infinity();
            double hi_d = std::numeric_limits<double>::infinity();
            for (std::int32_t li = l0; li < l1; ++li) {
                const double c0 = c0_p[li];
                const double c1 = c1_p[li];
                if (c1 == 0.0 || !std::isfinite(c0) || !std::isfinite(c1)) continue;
                const double l_cur = c0 + c1 * th_j;
                const double step_l = 0.005 * std::abs(l_cur) + 0.05;
                double l_min;
                if (l_cur > 1.5) l_min = std::max(1.5, l_cur - step_l);
                else if (l_cur > 0.0) l_min = std::max(1e-3, l_cur - step_l);
                else l_min = l_cur - step_l;
                const double l_max = l_cur + step_l;
                const double dl_lo = l_min - l_cur;
                const double dl_hi = l_max - l_cur;
                double d_lo_link, d_hi_link;
                if (c1 > 0.0) {
                    d_lo_link = dl_lo / c1;
                    d_hi_link = dl_hi / c1;
                } else {
                    d_lo_link = dl_hi / c1;
                    d_hi_link = dl_lo / c1;
                }
                if (!has_min) lo_d = std::max(lo_d, d_lo_link);
                if (!has_max) hi_d = std::min(hi_d, d_hi_link);
            }
            if (lo_d <= hi_d) {
                const double d_val = out[j];
                if (d_val < lo_d) out[j] = lo_d;
                else if (d_val > hi_d) out[j] = hi_d;
            }
        }
    }
    return out_arr;
}

nb::tuple chol_factor_and_solve_spd_native(
    const NbArray2DConst<double>& a_arr,
    const NbArray1DConst<double>& b_arr
) {
    const std::size_t n = a_arr.shape(0);
    if (a_arr.shape(1) != n || b_arr.shape(0) != n) {
        throw std::invalid_argument("chol_factor_and_solve_spd shape mismatch");
    }
    auto l_arr = make_numpy_2d<double>(n, n);
    auto x_arr = make_numpy_1d<double>(n);
    if (n == 0) {
        return nb::make_tuple(true, l_arr, x_arr);
    }
    const double* a_ptr = a_arr.data();
    const double* b_ptr = b_arr.data();
    double* l_ptr = l_arr.data();
    double* x_ptr = x_arr.data();
    bool ok = false;
    {
        nb::gil_scoped_release release;
        Eigen::MatrixXd mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
        std::copy(a_ptr, a_ptr + n * n, mat.data());
        Eigen::LLT<Eigen::MatrixXd> llt(mat);
        if (llt.info() == Eigen::Success) {
            const Eigen::MatrixXd& lm = llt.matrixLLT();
            Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(b_ptr, static_cast<Eigen::Index>(n));
            lm.triangularView<Eigen::Lower>().solveInPlace(x);
            lm.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
            if (x.allFinite()) {
                std::copy(lm.data(), lm.data() + n * n, l_ptr);
                std::copy(x.data(), x.data() + n, x_ptr);
                ok = true;
            }
        }
    }
    return nb::make_tuple(ok, l_arr, x_arr);
}

auto chol_solve_from_factor_native(
    const NbArray2DConst<double>& l_arr,
    const NbArray1DConst<double>& b_arr
) {
    const std::size_t n = l_arr.shape(0);
    if (l_arr.shape(1) != n || b_arr.shape(0) != n) {
        throw std::invalid_argument("chol_solve_from_factor shape mismatch");
    }
    auto x_arr = make_numpy_1d<double>(n);
    if (n == 0) {
        return x_arr;
    }
    const double* l_ptr = l_arr.data();
    const double* b_ptr = b_arr.data();
    double* x_ptr = x_arr.data();
    {
        nb::gil_scoped_release release;
        Eigen::Map<const Eigen::MatrixXd> lm(l_ptr, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
        Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(b_ptr, static_cast<Eigen::Index>(n));
        lm.triangularView<Eigen::Lower>().solveInPlace(x);
        lm.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
        std::copy(x.data(), x.data() + n, x_ptr);
    }
    return x_arr;
}

nb::tuple equilibrate_and_chol_spd_native(
    const NbArray2DConst<double>& a_dense,
    const NbArray1DConst<std::int64_t>& free_idx,
    const NbArray1DConst<double>& g_total,
    double lam,
    const std::optional<NbArray1DConst<double>>& diag_ovr_opt
) {
    const std::size_t p = a_dense.shape(0);
    const std::size_t n_s = free_idx.shape(0);
    if (a_dense.shape(1) != p || g_total.shape(0) != p) {
        throw std::invalid_argument("equilibrate_and_chol_spd shape mismatch");
    }
    if (diag_ovr_opt && diag_ovr_opt->shape(0) != p) {
        throw std::invalid_argument("equilibrate_and_chol_spd diag_scale_override shape mismatch");
    }

    auto l_arr = make_numpy_2d<double>(n_s, n_s);
    auto scale_d_arr = make_numpy_1d<double>(n_s);
    auto d_vec_arr = make_numpy_1d<double>(n_s);
    auto decoupled_arr = make_numpy_1d<std::uint8_t>(n_s);
    auto sol_u_arr = make_numpy_1d<double>(n_s);

    if (n_s == 0) {
        return nb::make_tuple(true, l_arr, scale_d_arr, d_vec_arr, decoupled_arr, 0.0, sol_u_arr);
    }

    const double* a_ptr = a_dense.data();
    const std::int64_t* f_ptr = free_idx.data();
    const double* g_ptr = g_total.data();
    const double* ovr_ptr = diag_ovr_opt ? diag_ovr_opt->data() : nullptr;

    double* l_ptr = l_arr.data();
    double* sd_ptr = scale_d_arr.data();
    double* dv_ptr = d_vec_arr.data();
    std::uint8_t* dec_ptr = decoupled_arr.data();
    double* su_ptr = sol_u_arr.data();

    bool ok = false;
    double d_max = 0.0;
    {
        nb::gil_scoped_release release;
        Eigen::MatrixXd mat(static_cast<Eigen::Index>(n_s), static_cast<Eigen::Index>(n_s));
        Eigen::VectorXd diag_raw(static_cast<Eigen::Index>(n_s));
        Eigen::VectorXd g_sub(static_cast<Eigen::Index>(n_s));
        Eigen::VectorXd d_vec(static_cast<Eigen::Index>(n_s));

        const bool full_slice = (n_s == p);
#ifdef _OPENMP
        const int nthreads = clamp_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_s >= 64 && nthreads > 1)
#endif
        for (std::ptrdiff_t i_s = 0; i_s < static_cast<std::ptrdiff_t>(n_s); ++i_s) {
            const std::size_t i = static_cast<std::size_t>(i_s);
            const std::size_t fi = full_slice ? i : static_cast<std::size_t>(f_ptr[i]);
            const double* src_row = a_ptr + fi * p;
            diag_raw(static_cast<Eigen::Index>(i)) = src_row[fi];
            g_sub(static_cast<Eigen::Index>(i)) = g_ptr[fi];
            if (full_slice) {
                for (std::size_t k = 0; k < n_s; ++k) {
                    mat(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(i)) = src_row[k];
                }
            } else {
                for (std::size_t k = 0; k < n_s; ++k) {
                    mat(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(i)) = src_row[static_cast<std::size_t>(f_ptr[k])];
                }
            }
        }

        if (ovr_ptr != nullptr) {
            for (std::size_t i = 0; i < n_s; ++i) {
                const Eigen::Index ei = static_cast<Eigen::Index>(i);
                const std::size_t fi = full_slice ? i : static_cast<std::size_t>(f_ptr[i]);
                const double ov = ovr_ptr[fi];
                d_vec(ei) = (std::isfinite(ov) && ov > 1e-30) ? ov : 1.0;
                const double ad = std::abs(diag_raw(ei));
                if (ad > d_max || !std::isfinite(ad)) d_max = ad;
            }
        } else {
            for (std::size_t i = 0; i < n_s; ++i) {
                const double ad = std::abs(diag_raw(static_cast<Eigen::Index>(i)));
                if (std::isfinite(ad) && ad > d_max) d_max = ad;
            }
            if (d_max <= 1e-30) {
                d_vec.setOnes();
            } else {
                const double thresh = std::max(1e-30, std::min(1e-12, 1e-12 * d_max));
                for (std::size_t i = 0; i < n_s; ++i) {
                    const double ad = std::abs(diag_raw(static_cast<Eigen::Index>(i)));
                    d_vec(static_cast<Eigen::Index>(i)) = (std::isfinite(ad) && ad > 0.0) ? std::max(ad, thresh) : 1.0;
                }
            }
        }

        for (std::size_t i = 0; i < n_s; ++i) {
            const Eigen::Index ei = static_cast<Eigen::Index>(i);
            mat(ei, ei) += lam * d_vec(ei);
        }

        double max_diag = 0.0;
        double max_a_diag = 0.0;
        double g_sub_max = 0.0;
        for (std::size_t i = 0; i < n_s; ++i) {
            const Eigen::Index ei = static_cast<Eigen::Index>(i);
            const double ds = std::abs(mat(ei, ei));
            const double da = std::abs(diag_raw(ei));
            const double ga = std::abs(g_sub(ei));
            if (ds > max_diag || !std::isfinite(ds)) max_diag = ds;
            if (da > max_a_diag || !std::isfinite(da)) max_a_diag = da;
            if (ga > g_sub_max || !std::isfinite(ga)) g_sub_max = ga;
        }

        Eigen::VectorXd row_abs_sum(static_cast<Eigen::Index>(n_s));
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_s >= 64 && nthreads > 1)
#endif
        for (std::ptrdiff_t i_s = 0; i_s < static_cast<std::ptrdiff_t>(n_s); ++i_s) {
            const Eigen::Index ei = static_cast<Eigen::Index>(i_s);
            row_abs_sum(ei) = mat.col(ei).cwiseAbs().sum();
        }

        Eigen::VectorXd scale_d(static_cast<Eigen::Index>(n_s));
        bool any_decoupled = false;
        for (std::size_t i = 0; i < n_s; ++i) {
            const Eigen::Index ei = static_cast<Eigen::Index>(i);
            const double ds = std::abs(mat(ei, ei));
            const double da = std::abs(diag_raw(ei));
            const double ga = std::abs(g_sub(ei));
            const double off_norm = 2.0 * (row_abs_sum(ei) - ds);
            const bool dec =
                ((off_norm <= 1e-30) &&
                 ((ds <= 1e-12 * max_diag) || ((ds <= 1e-5) && (ds <= 1e-9 * max_diag))))
                || ((max_a_diag > 0.0)
                    && (da <= 1e-20 * max_a_diag)
                    && (off_norm <= 1e-12 * max_diag)
                    && ((g_sub_max <= 0.0) || (ga <= 1e-11 * g_sub_max)));
            dec_ptr[i] = dec ? 1 : 0;
            if (dec) any_decoupled = true;
            if (dec) {
                scale_d(ei) = 0.0;
            } else if (ds > 1e-30) {
                scale_d(ei) = 1.0 / std::sqrt(ds);
            } else {
                scale_d(ei) = 1.0;
            }
            sd_ptr[i] = scale_d(ei);
            dv_ptr[i] = d_vec(ei);
        }

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (n_s >= 64 && nthreads > 1)
#endif
        for (std::ptrdiff_t j_s = 0; j_s < static_cast<std::ptrdiff_t>(n_s); ++j_s) {
            const Eigen::Index ej = static_cast<Eigen::Index>(j_s);
            const double sd_j = scale_d(ej);
            double* col_p = mat.data() + static_cast<std::size_t>(j_s) * n_s;
            for (std::size_t i = 0; i < n_s; ++i) {
                col_p[i] *= scale_d(static_cast<Eigen::Index>(i)) * sd_j;
            }
        }
        if (any_decoupled) {
            for (std::size_t i = 0; i < n_s; ++i) {
                if (dec_ptr[i]) {
                    const Eigen::Index ei = static_cast<Eigen::Index>(i);
                    mat(ei, ei) = 1.0;
                }
            }
        }

        const Eigen::VectorXd rhs_eq = scale_d.cwiseProduct(-g_sub);
        Eigen::LLT<Eigen::MatrixXd> llt(mat);
        if (llt.info() == Eigen::Success) {
            const Eigen::MatrixXd& lm = llt.matrixLLT();
            Eigen::VectorXd sol_eq = rhs_eq;
            lm.triangularView<Eigen::Lower>().solveInPlace(sol_eq);
            lm.transpose().triangularView<Eigen::Upper>().solveInPlace(sol_eq);
            if (sol_eq.allFinite()) {
                const double rhs_eq_n = rhs_eq.norm();
                const double res_eq_n = (mat * sol_eq - rhs_eq).norm();
                const double max_sol_eq = sol_eq.cwiseAbs().maxCoeff();
                if ((rhs_eq_n <= 1e-30 || res_eq_n <= 1e-4 * rhs_eq_n) &&
                    max_sol_eq <= 1e8 * std::max(1.0, rhs_eq_n)) {
                    const Eigen::VectorXd sol_u = scale_d.cwiseProduct(sol_eq);
                    if (sol_u.allFinite()) {
                        std::copy(lm.data(), lm.data() + n_s * n_s, l_ptr);
                        std::copy(sol_u.data(), sol_u.data() + n_s, su_ptr);
                        ok = true;
                    }
                }
            }
        }
    }
    return nb::make_tuple(ok, l_arr, scale_d_arr, d_vec_arr, decoupled_arr, d_max, sol_u_arr);
}

}  // namespace

void register_lm_solver_kernels(nb::module_& m_solver) {
    m_solver.def("chol_factor_and_solve_spd", &chol_factor_and_solve_spd_native,
                 nb::arg("a_mat").noconvert(),
                 nb::arg("b").noconvert());
    m_solver.def("equilibrate_and_chol_spd", &equilibrate_and_chol_spd_native,
                 nb::arg("a_dense").noconvert(),
                 nb::arg("free_idx").noconvert(),
                 nb::arg("g_total").noconvert(),
                 nb::arg("lam"),
                 nb::arg("diag_scale_override").none() = nb::none());
    m_solver.def("chol_solve_from_factor", &chol_solve_from_factor_native,
                 nb::arg("l_mat").noconvert(),
                 nb::arg("b").noconvert());
    m_solver.def("assemble_normal_eqs", &assemble_normal_eqs_native,
                 nb::arg("J").noconvert(),
                 nb::arg("r").none() = nb::none(),
                 nb::arg("weights").none() = nb::none(),
                 nb::arg("element_tol") = 0.0,
                 nb::arg("percent_zeros_threshold") = 50.0,
                 nb::arg("approximate_a") = false,
                 nb::arg("memory_limit_mb") = -1.0,
                 nb::arg("force_dense") = false);
    m_solver.def("bfgs_update_a", &bfgs_update_a_native,
                 nb::arg("a_prev").noconvert(),
                 nb::arg("delta_theta").noconvert(),
                 nb::arg("delta_grad").noconvert());
    m_solver.def("solve_sparse_a", &solve_sparse_a_native,
                 nb::arg("a_dense").none() = nb::none(),
                 nb::arg("csc_data").none() = nb::none(),
                 nb::arg("csc_indices").none() = nb::none(),
                 nb::arg("csc_indptr").none() = nb::none(),
                 nb::arg("g").noconvert(),
                 nb::arg("lam"),
                 nb::arg("diag_scale").none() = nb::none(),
                 nb::arg("use_lu") = false);
    m_solver.def("solve_cg_normal_equations", &solve_cg_native,
                 nb::arg("J").noconvert(),
                 nb::arg("r").noconvert(),
                 nb::arg("lam"),
                 nb::arg("diag_scale").none() = nb::none(),
                 nb::arg("weights").none() = nb::none(),
                 nb::arg("maxiter") = -1,
                 nb::arg("rtol") = 1e-10);
    m_solver.def("solve_bounded_step", &solve_bounded_step_native,
                 nb::arg("theta").noconvert(),
                 nb::arg("g_total").noconvert(),
                 nb::arg("min_vals").noconvert(),
                 nb::arg("max_vals").noconvert(),
                 nb::arg("lam"),
                 nb::arg("no_normal_equations"),
                 nb::arg("use_lu"),
                 nb::arg("a_dense").none() = nb::none(),
                 nb::arg("csc_data").none() = nb::none(),
                 nb::arg("csc_indices").none() = nb::none(),
                 nb::arg("csc_indptr").none() = nb::none(),
                 nb::arg("j_eff").none() = nb::none(),
                 nb::arg("r_eff").none() = nb::none(),
                 nb::arg("diag_extra").none() = nb::none(),
                 nb::arg("diag_scale").none() = nb::none(),
                 nb::arg("a_rest").none() = nb::none());
    m_solver.def("clamp_step_caps", &clamp_step_caps_native,
                 nb::arg("theta").noconvert(),
                 nb::arg("delta").noconvert(),
                 nb::arg("kw_kind").noconvert(),
                 nb::arg("has_min").noconvert(),
                 nb::arg("has_max").noconvert(),
                 nb::arg("min_vals").noconvert(),
                 nb::arg("max_vals").noconvert(),
                 nb::arg("link_offs").noconvert(),
                 nb::arg("link_c0").noconvert(),
                 nb::arg("link_c1").noconvert(),
                 nb::arg("allow_lattice_caps") = true);
}

}  // namespace newtopas_native
