#include "common.hpp"
#include "domain_kernels.hpp"
#include "jacobian.hpp"
#include "lm_solver.hpp"
#include "physics_kernels.hpp"
#include "vm.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace newtopas_native {

namespace {

nb::dict get_capabilities() {
    nb::dict info;
    info["abi_version"] = kAbiVersion;
    info["compiler"] = compiler_string();
    info["eigen_version"] = eigen_version_string();
    info["openmp"] = kOpenMpEnabled;
    info["omp_max_threads"] = clamp_threads();
    info["submodules"] = nb::make_tuple("physics", "domain", "vm", "solver");
    info["kernels"] = nb::make_tuple(
        "ping_sum",
        "ping_data_ptr",
        "eigen_omp_smoke",
        "physics.batch_pb_synthesize",
        "physics.batch_pb_synthesize_slices",
        "physics.build_peak_buffer_entries",
        "physics.synthesize_phase_unbuffered",
        "physics.evaluate_reflection_basis_native",
        "physics.faddeeva_re",
        "physics.voigt_profile_batch",
        "physics.axial_conv_kernel_native",
        "physics.capillary_kernel_native",
        "physics.lpsd_kernel_native",
        "physics.bin_ud_kernel_trapezoids_native",
        "physics.ab_cyl_corr_batch",
        "physics.al_cyl_corr_batch",
        "physics.project_emission_d_spacings",
        "physics.project_emission_two_thetas",
        "physics.ft_conv_kernel_from_spec",
        "physics.convolve_with_kernel_native",
        "physics.wppm_ln_normal_shape_ft",
        "physics.wppm_ft_conv_re_im_native",
        "physics.wppm_prepare_s_grid",
        "physics.wppm_finish_s_conv",
        "physics.compute_structure_factors_batch",
        "domain.draw_ensemble_native",
        "domain.compute_sf_corr_native",
        "domain.draw_ensemble_and_sf_corr_native",
        "domain.compute_stacking_f2_native",
        "domain.contract_sf_mc_f2_native",
        "domain.build_pairs_native",
        "domain.build_pairs_and_hist_native",
        "domain.bin_raw_pairs_and_convolve_native",
        "domain.group_shells_native",
        "domain.lebail_update_sweeps_native",
        "domain.eval_pdf_peaks_exact_native",
        "domain.ewald_coulomb_native",
        "domain.siv_coulomb_native",
        "domain.eval_repulsion_pairs_native",
        "domain.cf_step_native",
        "domain.find_best_origin_shift_native",
        "vm.make_program",
        "vm.eval_scalar",
        "vm.eval_dual_scalar",
        "vm.eval_batch",
        "vm.eval_terms_batch",
        "vm.eval_terms_dual_batch",
        "solver.eval_cheb_bkg_cols",
        "solver.synthesize_basis_derivs",
        "solver.compute_site_dF2_cols",
        "solver.scr_assemble_jacobian",
        "solver.eval_vm_dual_multi",
        "solver.eval_vm_dual_array_multi",
        "solver.eval_phase_unbuf_ad_cols",
        "solver.eval_unbuf_fd_cols",
        "solver.eval_pb_fd_cols",
        "solver.eval_pb_profile_fd_cols",
        "solver.build_pb_profile_fd_mats",
        "solver.eval_pb_profile_fd_cols_from_mats",
        "solver.assemble_normal_eqs",
        "solver.bfgs_update_a",
        "solver.solve_sparse_a",
        "solver.solve_cg_normal_equations",
        "solver.solve_bounded_step",
        "solver.clamp_step_caps"
    );
    return info;
}

double ping_sum(const NbArray1DConst<double>& arr) {
    const std::size_t n = arr.shape(0);
    const double* ptr = arr.data();
    if (n > 0 && ptr == nullptr) {
        throw std::invalid_argument("null ndarray data pointer");
    }
    if (n == 0) {
        return 0.0;
    }

    nb::gil_scoped_release release;
    double acc = 0.0;
    if (n < 4096) {
        for (std::size_t i = 0; i < n; ++i) {
            acc += ptr[i];
        }
        return acc;
    }

#ifdef _OPENMP
    const int nthreads = clamp_threads();
#pragma omp parallel for num_threads(nthreads) reduction(+:acc) schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        acc += ptr[i];
    }
#else
    for (std::size_t i = 0; i < n; ++i) {
        acc += ptr[i];
    }
#endif
    return acc;
}

std::uintptr_t ping_data_ptr(const NbArray1DConst<double>& arr) {
    return reinterpret_cast<std::uintptr_t>(arr.data());
}

nb::dict eigen_omp_smoke(int n = 1024) {
    if (n < 0) {
        throw std::invalid_argument("n must be non-negative");
    }

    double eigen_dot = 0.0;
    double omp_sum = 0.0;
    int threads_used = 1;
    const int max_threads = clamp_threads();

    {
        nb::gil_scoped_release release;
        if (n > 0) {
            Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(n, 1.0, static_cast<double>(n));
            eigen_dot = v.dot(v);
            const double* vdata = v.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(max_threads) reduction(+:omp_sum)
            {
#pragma omp single
                {
                    threads_used = omp_get_num_threads();
                }
#pragma omp for schedule(static)
                for (int i = 0; i < n; ++i) {
                    omp_sum += vdata[i];
                }
            }
#else
            for (int i = 0; i < n; ++i) {
                omp_sum += vdata[i];
            }
#endif
        }
    }

    nb::dict out;
    out["n"] = n;
    out["threads_used"] = threads_used;
    out["omp_max_threads"] = max_threads;
    out["eigen_dot"] = eigen_dot;
    out["omp_sum"] = omp_sum;
    return out;
}

}  // namespace

}  // namespace newtopas_native

NB_MODULE(_core, m) {
    newtopas_native::init_omp_thread_cap();

    m.doc() = "Crystra C++20 native hot-path acceleration core";
    m.attr("ABI_VERSION") = newtopas_native::kAbiVersion;

    m.def("capabilities", &newtopas_native::get_capabilities,
          "Return native extension ABI, compiler, Eigen, OpenMP, and kernel metadata.");
    m.def("ping_sum", &newtopas_native::ping_sum, nb::arg("arr").noconvert(),
          "Zero-copy C-contiguous float64 1D array sum smoke kernel.");
    m.def("ping_data_ptr", &newtopas_native::ping_data_ptr, nb::arg("arr").noconvert(),
          "Return raw data pointer address of zero-copy C-contiguous float64 1D array.");
    m.def("eigen_omp_smoke", &newtopas_native::eigen_omp_smoke, nb::arg("n") = 1024,
          "Run Eigen3 + OpenMP smoke verification and report active thread count.");

    auto m_physics = m.def_submodule("physics", "Native diffraction physics kernels");
    newtopas_native::register_physics_kernels(m_physics);
    auto m_domain = m.def_submodule("domain", "Native crystallographic domain kernels");
    newtopas_native::register_domain_kernels(m_domain);
    auto m_vm = m.def_submodule("vm", "Native expression bytecode VM and forward AD");
    newtopas_native::register_vm_kernels(m_vm);
    auto m_solver = m.def_submodule("solver", "Native Jacobian and Levenberg-Marquardt solver kernels");
    newtopas_native::register_jacobian_kernels(m_solver);
    newtopas_native::register_lm_solver_kernels(m_solver);
}
