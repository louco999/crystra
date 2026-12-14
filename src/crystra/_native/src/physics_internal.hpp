#pragma once

#include "common.hpp"
#include "physics_kernels.hpp"
#include "vm_internal.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace newtopas_native {

struct PeakTypeData {
    PeakKind kind = PeakKind::FP;
    double p[4] = {0.0, 0.0, 0.0, 0.0};
    double lor_fwhm = 0.0;
    double gauss_fwhm = 0.0;
    bool more_accurate_voigt = false;
    bool numerical_lor_gauss_conv = false;
    bool force_positive_fwhm = false;
    bool numerical_area = false;
};

struct ConvOpDesc {
    ConvOpKind kind = ConvOpKind::AXIAL_CONV;
    double f64[8] = {};
    std::int32_t i32[4] = {};
};

struct PrecomputedKernelView {
    const std::int64_t* offsets = nullptr;
    const double* weights = nullptr;
    const double* meta = nullptr;  // (N_pre, 3): [origin_idx, area, raw_weight_sum]
    std::size_t n_pre = 0;
    std::uint64_t uid = 0;
};

inline std::uint64_t next_prekern_uid(std::uint64_t count = 1) noexcept {
    static std::atomic<std::uint64_t> g_prekern_uid{1};
    return g_prekern_uid.fetch_add(count, std::memory_order_relaxed);
}

struct CoreTailBounds {
    std::int64_t i_lo = -1;
    std::int64_t i_hi = -1;
    std::int64_t n_lo_in = -1;
    std::int64_t n_hi_in = -1;
    std::size_t j_c0 = 0;
    std::size_t j_c1 = 0;
    bool active = false;
};

struct UnbufferedInputs {
    const double* x_eval;
    std::size_t n_x;
    const double* th2_0;
    const double* th2_off;
    const double* intensities;
    const double* pk_steps;
    const double* loc_dxs;
    const std::int8_t* unbounded_x;
    std::size_t n_r;
    double rs_mm;
    double rp_mm;
    double lam_ref;
    double ymin_on_ymax;
    const double* em_th2_0;
    const double* em_w;
    const double* em_lor;
    const double* em_gauss;
    const double* lh_ratios;
    const double* em_lo;
    std::size_t k_em;
    PeakKind peak_kind;
    bool force_positive_fwhm;
    bool more_accurate_voigt;
    bool numerical_lor_gauss_conv;
    bool numerical_area;
    const double* pt_params;
    const double* pt_lor;
    const double* pt_gauss;
    const std::int32_t* op_offs;
    const std::int32_t* op_kinds;
    const double* op_f64;
    const std::int32_t* op_i32;
    const double* shat_data;
    PrecomputedKernelView pre_kerns;
    bool has_abs_edge;
    const double* abs_edge_params;
    bool has_wppm;
    const std::int32_t* wppm_offs;
    const std::int32_t* wppm_kinds;
    const double* wppm_params;
    const std::int8_t* wppm_correct_is;
    bool allow_core_tail = false;
    const CoreTailBounds* core_bounds_in = nullptr;
    CoreTailBounds* core_bounds_out = nullptr;
};

struct PeakTypeDualData {
    PeakKind kind = PeakKind::FP;
    Dual p[4] = {};
    Dual lor_fwhm{};
    Dual gauss_fwhm{};
    bool more_accurate_voigt = false;
    bool numerical_lor_gauss_conv = false;
    bool force_positive_fwhm = false;
    bool numerical_area = false;
};

inline double chain_dF2_scalar(
    double a01,
    double a11,
    double b01,
    double b11,
    double flack,
    bool has_flack,
    bool ignore_friedel,
    double fr,
    double fi,
    double dAs,
    double dBs
) noexcept {
    const double dA01 = fr * dAs;
    const double dA11 = fi * dAs;
    const double dB01 = fr * dBs;
    const double dB11 = fi * dBs;
    if (ignore_friedel) {
        return 2.0 * (a01 * dA01 + a11 * dA11 + b01 * dB01 + b11 * dB11);
    }
    const double fp_re = a01 - b11;
    const double fp_im = a11 + b01;
    const double df2_p = 2.0 * (fp_re * (dA01 - dB11) + fp_im * (dA11 + dB01));
    if (!has_flack) return df2_p;
    const double fm_re = a01 + b11;
    const double fm_im = a11 - b01;
    const double df2_m = 2.0 * (fm_re * (dA01 + dB11) + fm_im * (dA11 - dB01));
    return (1.0 - flack) * df2_p + flack * df2_m;
}

inline double chain_dF2_gen_scalar(
    double a01,
    double a11,
    double b01,
    double b11,
    double flack,
    bool has_flack,
    bool ignore_friedel,
    double dA01,
    double dA11,
    double dB01,
    double dB11
) noexcept {
    if (ignore_friedel) {
        return 2.0 * (a01 * dA01 + a11 * dA11 + b01 * dB01 + b11 * dB11);
    }
    const double fp_re = a01 - b11;
    const double fp_im = a11 + b01;
    const double df2_p = 2.0 * (fp_re * (dA01 - dB11) + fp_im * (dA11 + dB01));
    if (!has_flack) return df2_p;
    const double fm_re = a01 + b11;
    const double fm_im = a11 - b01;
    const double df2_m = 2.0 * (fm_re * (dA01 + dB11) + fm_im * (dA11 - dB01));
    return (1.0 - flack) * df2_p + flack * df2_m;
}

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
);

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
);

void synthesize_phase_unbuffered_impl(
    const UnbufferedInputs& in,
    double* y_calc,
    bool allow_omp
);

void synthesize_phase_group_unbuffered_impl(
    const UnbufferedInputs& rep_in,
    const std::size_t* eval_indices,
    std::size_t n_group_evals,
    const double* ev_intensities,
    std::size_t n_r,
    double* eval_bufs,
    std::size_t n_x,
    bool allow_omp
);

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
    const std::int8_t* cell_eval_mask = nullptr,
    const double* base_th2_plus_off = nullptr,
    const double* base_pk_steps = nullptr,
    const double* base_loc_dxs = nullptr,
    const std::int8_t* base_unb = nullptr,
    const double* base_spks = nullptr,
    const std::int64_t* base_sl_ridx = nullptr,
    const std::int64_t* base_sl_ilo = nullptr,
    const std::int64_t* base_sl_ihi = nullptr,
    const double* base_sl_vals = nullptr,
    const std::int64_t* base_sl_offs = nullptr,
    std::size_t n_base_slices = 0,
    const std::int64_t* ev_pre_offs_ptr = nullptr,
    const double* ev_pre_weights_ptr = nullptr,
    const double* ev_pre_meta_ptr = nullptr,
    const std::int64_t* ev_pre_spans_ptr = nullptr
);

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
);

// Smooth analytical unbuffered single-reflection Dual evaluator (returns false if singular/non-smooth -> fallback to FD)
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
    double ymin_on_ymax = 0.0,
    double lam_ref = 1.540596,
    const double* em_lo = nullptr
);

}  // namespace newtopas_native
