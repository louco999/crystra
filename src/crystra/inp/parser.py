"""Two-pass TOPAS .inp AST parser (`parse_inp`).

Pass 1 builds the typed AST (`TopNode` -> `XddNode`/`XddScrNode`/`IndexingNode`/
`ChargeFlippingNode` -> `StrNode`/`HklIsNode`/`DIsNode`/`XoIsNode`/`FitObjNode`
-> `SiteNode`/`RigidNode`/`LamNode`/`PeakTypeNode`/`ConvNode`/`BkgNode`/`OutNode`/
`OutRecordNode`/`RestraintNode`/`DirectiveNode`), executes load-time control flow
(`if`/`else if`/`else`, `for xdds`, `for strs [m to n]`, `move_to`, `load`,
`inp_text`/`inp_text_insert`, `existing_prm`), and records exact M1.4 spans.

Pass 2 resolves forward parameter references, verifies zero cyclic references,
and runs algebraic simplification/inlining (`simplify_all`).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any, Callable, Sequence

from crystra.inp.ast_nodes import (
    AstNode,
    BkgNode,
    ChargeFlippingNode,
    ConvNode,
    DIsNode,
    DirectiveNode,
    FitObjNode,
    HklIsNode,
    IndexingNode,
    InpDocument,
    LamNode,
    OutNode,
    OutRecordNode,
    ParamAttr,
    ParamDef,
    ParamTable,
    PeakTypeNode,
    RestraintNode,
    RigidNode,
    SiteNode,
    StrNode,
    TopNode,
    XddNode,
    XddScrNode,
    XoIsNode,
    get_default_bounds,
)
from crystra.inp.expr import (
    BUILTIN_FUNCS,
    BinaryOpNode,
    CallNode,
    EvalContext,
    ExprNode,
    ExprParser,
    LiteralNode,
    RESERVED_PARAM_NAMES,
    ScopedExprNode,
    UnaryOpNode,
    UserFunction,
    VarNode,
)
from crystra.inp.lexer import InpParseError, String, Token, TokenKind, tokenize_inp
from crystra.inp.macros import LineMapping

# ---------------------------------------------------------------------------
# Keyword Classification Tables (from Technical_Reference.pdf §11.1-11.2 & NEW6.pdf)
# ---------------------------------------------------------------------------

PARAM_ATTR_KEYWORDS: frozenset[str] = frozenset({
    "min",
    "max",
    "del",
    "update",
    "stop_when",
    "val_on_continue",
    "_rem",
})

# Explicit brace block keywords (MUST be followed by '{' or head + '{')
EXPLICIT_BRACE_KEYWORDS: frozenset[str] = frozenset({
    "if",
    "else",
    "for",
    "load",
    "user_y",
    "generate_stack_sequences",
    "system_before_save_OUT",
    "system_after_save_OUT",
    "inp_text",
})

# Implicitly closed structural nodes (MUST NOT be followed by '{')
IMPLICIT_NO_BRACE_KEYWORDS: frozenset[str] = frozenset({
    "str",
    "dummy_str",
    "xdd_scr",
    "xo_Is",
    "d_Is",
    "hkl_Is",
    "fit_obj",
    "site",
    "rigid",
    "lam",
    "axial_conv",
    "stacked_hats_conv",
    "peak_type",
    "out",
    "xdd_out",
    "phase_out",
    "phase_out_X",
    "atom_out",
    "mag_atom_out",
    "out_record",
    "indexing",
    "charge_flipping",
})

# Allowed child keywords for Level 3/4 sub-blocks (for auto-closing when a parent-level keyword arrives)
_SUBBLOCK_CHILDREN: dict[str, frozenset[str]] = {
    "lam": frozenset({
        "ymin_on_ymax", "no_th_dependence", "Lam", "calculate_Lam",
        "la", "lo", "lh", "lg", "lo_ref", "load",
    }),
    "axial_conv": frozenset({
        "filament_length", "sample_length", "receiving_slit_length",
        "primary_soller_angle", "secondary_soller_angle", "axial_n_beta",
    }),
    "stacked_hats_conv": frozenset({
        "whole_hat", "half_hat", "hat_height",
    }),
    "peak_type": frozenset({
        "fp", "pv", "spv", "pvii", "spvii",
        "pv_lor", "pv_fwhm", "h1", "h2", "m1", "m2",
        "spv_h1", "spv_h2", "spv_l1", "spv_l2",
    }),
    "ft_conv": frozenset({"ft_min", "ft_x_axis_range"}),
    "WPPM_ft_conv": frozenset({
        "WPPM_L_max", "WPPM_th2_range", "WPPM_min_th2",
        "WPPM_correct_Is", "WPPM_break_on_small",
    }),
    "modify_peak": frozenset({
        "modify_peak_apply_before_convolutions", "modify_peak_eqn",
        "current_peak_min_x", "current_peak_max_x",
    }),
    "site": frozenset({
        "x", "y", "z", "num_posns", "rand_xyz", "inter", "occ", "beq",
        "u11", "u22", "u33", "u12", "u13", "u23", "adps", "adps_keep_pd", "layer",
        "mlx", "mly", "mlz", "mg", "mag_only",
        "prm", "local", "prm_with_error",
        "load",  # ADPs expands to `load u11 u22 u33 u12 u13 u23`
    }),
    "rigid": frozenset({
        "point_for_site", "z_matrix", "rotate", "translate",
        "in_cartesian", "in_FC", "operate_on_points",
        "operate_on_points_skip_site_check", "rand_xyz",
        "start_values_from_site", "start_values_from_site_name", "load",
    }),
    "point_for_site": frozenset({
        "ux", "uy", "uz", "ua", "ub", "uc", "in_cartesian", "in_FC",
    }),
    "rotate": frozenset({
        "qa", "qb", "qc", "qx", "qy", "qz",
        "in_cartesian", "in_FC", "operate_on_points", "operate_on_points_skip_site_check",
    }),
    "translate": frozenset({
        "ta", "tb", "tc", "tx", "ty", "tz",
        "in_cartesian", "in_FC", "operate_on_points", "operate_on_points_skip_site_check",
        "start_values_from_site", "start_values_from_site_name", "rand_xyz",
    }),
    "out": frozenset({"out_record", "out_fmt", "out_fmt_err", "out_eqn", "append", "adps", "load"}),
    "out_record": frozenset({"out_fmt", "out_fmt_err", "out_eqn"}),
    "spherical_harmonics_hkl": frozenset({"sh_Cij_prm", "sh_order", "sh_alpha", "load"}),
    "phase_penalties": frozenset({
        "hkl_Re_Im", "accumulate_phases_and_save_to_file", "accumulate_phases_when", "load",
    }),
    "f0_f1_f11_atom": frozenset({"f0", "f1", "f11"}),
    "sites_distance": frozenset({"site_to_restrain", "load"}),
    "sites_angle": frozenset({"site_to_restrain", "load"}),
    "sites_flatten": frozenset({"site_to_restrain", "sites_flatten_tol", "load"}),
    "sites_geometry": frozenset({"site_to_restrain", "load"}),
    "atomic_interaction": frozenset({
        "ai_anti_bump", "ai_no_self_inter", "no_self_interaction", "ai_radius", "ai_only_eq_0",
        "ai_exclude_eq_0", "ai_closest_N", "ai_sites_1", "ai_sites_2",
    }),
    "ai_anti_bump": frozenset({
        "ai_anti_bump_distance", "ai_anti_bump_weight", "ai_radius",
        "ai_only_eq_0", "ai_exclude_eq_0", "ai_closest_N", "ai_sites_1", "ai_sites_2",
        "ai_no_self_inter", "no_self_interaction",
    }),
    "box_interaction": frozenset({
        "box_interaction_x", "box_interaction_y", "box_interaction_z",
        "ai_only_eq_0", "ai_exclude_eq_0", "ai_closest_N", "ai_no_self_inter",
        "no_self_interaction", "from_N", "to_N",
    }),
    "grs_interaction": frozenset({
        "grs_interaction_r_max", "no_coulomb", "no_self_interaction", "ai_no_self_inter",
        "from_N", "to_N",
    }),
    "out_A_matrix": frozenset({"A_matrix_prm_filter"}),
    "approximate_A": frozenset({
        "A_matrix_memory_allowed_in_Mbytes", "A_matrix_elements_tollerance", "A_matrix_report_on",
    }),
    "bootstrap_errors": frozenset({
        "fraction_of_yobs_to_resample", "determine_values_from_samples", "resample_from_current_ycalc",
    }),
    "temperature": frozenset({
        "move_to_the_next_temperature_regardless_of_the_change_in_rwp",
        "save_values_as_best_after_randomization", "use_best_values", "on_best_rewind", "load",
    }),
    "out_prm_vals_per_iteration": frozenset({
        "out_prm_vals_filter", "out_prm_vals_dependents_filter",
    }),
    "out_prm_vals_on_convergence": frozenset({
        "out_prm_vals_filter", "out_prm_vals_dependents_filter",
    }),
    "pdf_for_pairs": frozenset({"pdf_only_eq_0", "pdf_gauss_fwhm", "convolute_X_recal", "prm", "local"}),
    "pdf_convolute": frozenset({"min_X", "max_X", "convolute_X_recal", "yobs_eqn"}),
    "dp_convolute": frozenset({"min_X", "max_X", "convolute_X_recal", "yobs_eqn"}),
    "q_convolute": frozenset({"min_X", "max_X", "convolute_X_recal", "yobs_eqn"}),
    "nq_convolute": frozenset({"min_X", "max_X", "convolute_X_recal", "yobs_eqn"}),
    "pdf_generate": frozenset({
        "dr", "r_max", "pdf_r_max", "pdf_r_step", "pdf_min_r_for_fwhm", "pdf_single_unit_cell",
        "gr_sst_file", "gr_to_fq", "hat", "num_hats",
        "pdf_ymin_on_ymax", "pdf_scale_simple", "pdf_zero",
        "pdf_info", "pdf_for_pairs", "pdf_only_eq_0", "pdf_gauss_fwhm",
        "pdf_convolute", "min_X", "max_X", "convolute_X_recal",
        "dp_convolute", "q_convolute", "nq_convolute",
        "pdf_partial_1", "pdf_partial_2", "pdf_partial_when",
        "prm", "local",
    }),
    "generate_stack_sequences": frozenset({
        "number_of_sequences", "number_of_stacks_per_sequence", "num_unique_vx_vy",
        "layers_tol", "n_avg",
        "transition", "use_layer", "height", "to", "a_add", "b_add", "z_add", "ta", "tb", "tz", "n",
        "save_sequences", "save_sequences_as_str", "save_sequences_as_strs", "load_sequences",
        "match_transition_matrix_stats", "prm", "local",
    }),
    "transition": frozenset({
        "use_layer", "height", "to", "a_add", "b_add", "z_add", "ta", "tb", "tz", "n",
    }),
    "to": frozenset({
        "a_add", "b_add", "z_add", "ta", "tb", "tz", "n",
    }),
    "stack": frozenset({"sx", "sy", "sz", "generate_these", "generate_name_append", "prm", "local"}),
    "pick_atoms": frozenset({
        "pick_atoms_when", "choose_to", "choose_from", "insert",
        "omit", "activate", "min_d", "on_best_rewind",
    }),
}

_XDD_KEYWORDS_CLOSING_FIT_OBJ: frozenset[str] = frozenset({
    "start_X", "finish_X", "extra_X_left", "extra_X_right",
    "rebin_with_dx_of", "rebin_start_x_at", "smooth",
    "convolution_step", "x_calculation_step", "weighting",
    "neutron_data", "scale_pks", "LP_Factor", "lp_factor",
    "Zero_Error", "zero_error", "Specimen_Displacement", "Sample_Displacement",
})

_TOP_LEVEL_SOLVER_FLAG_KEYWORDS: frozenset[str] = frozenset({
    "A_matrix",
    "C_matrix",
    "A_matrix_normalized",
    "C_matrix_normalized",
    "conserve_memory",
    "continue_after_convergence",
    "do_errors",
    "do_errors_include_restraints",
    "do_errors_include_penalties",
    "line_min",
    "use_extrapolation",
    "no_normal_equations",
    "use_LU",
    "use_LU_for_errors",
    "no_LIMIT_warnings",
    "only_penalties",
    "out_refinement_stats",
    "process_times",
    "randomize_on_errors",
    "save_best_chi2",
})

_TOP_LEVEL_SOLVER_PARAM_KEYWORDS: frozenset[str] = frozenset({
    "chi2_convergence_criteria",
    "del_approx",
    "iters",
    "marquardt_constant",
    "num_cycles",
    "num_runs",
    "penalties_weighting_K1",
    "percent_zeros_before_sparse_A",
    "quick_refine",
    "quick_refine_remove",
    "verbose",
})

# Keyword arity/signature classes for general directives
# Flag keywords (0 arguments)
_FLAG_KEYWORDS: frozenset[str] = frozenset({
    "A_matrix",
    "C_matrix",
    "A_matrix_normalized",
    "C_matrix_normalized",
    "A_matrix_report_on",
    "approximate_A",
    "determine_values_from_samples",
    "resample_from_current_ycalc",
    "conserve_memory",
    "continue_after_convergence",
    "do_errors",
    "do_errors_include_restraints",
    "do_errors_include_penalties",
    "force_positive_fwhm",
    "line_min",
    "use_extrapolation",
    "no_normal_equations",
    "use_LU",
    "use_LU_for_errors",
    "no_LIMIT_warnings",
    "only_penalties",
    "out_refinement_stats",
    "process_times",
    "randomize_on_errors",
    "save_best_chi2",
    "move_to_the_next_temperature_regardless_of_the_change_in_rwp",
    "save_values_as_best_after_randomization",
    "use_best_values",
    "use_tube_dispersion_coefficients",
    "neutron_data",
    "xye_format",
    "gsas_format",
    "fullprof_format",
    "recal_weighting_on_iter",
    "elemental_composition",
    "pdf_data",
    "pdf_scale_simple",
    "pdf_only_eq_0",
    "dont_merge_equivalent_reflections",
    "dont_merge_Friedel_pairs",
    "ignore_differences_in_Friedel_pairs",
    "no_th_dependence",
    "lo_ref",
    "calculate_Lam",
    "more_accurate_Voigt",
    "numerical_lor_gauss_conv",
    "push_peak",
    "bring_2nd_peak_to_top",
    "add_pop_1st_2nd_peak",
    "modify_peak_apply_before_convolutions",
    "auto_scale",
    "append_cartesian",
    "append_fractional",
    "in_str_format",
    "append_bond_lengths",
    "consider_lattice_parameters",
    "mag_only",
    "mag_only_for_mag_sites",
    "report_on_str",
    "view_structure",
    "normals_plot",
    "in_cartesian",
    "in_FC",
    "operate_on_points_skip_site_check",
    "append",
    "adps",
    "report_on",
    "use_Fc",
    "flip_neutron",
    "view_cloud",
    "qr_removed",
    "index_zero_error",
    "on_best_rewind",
    "ai_only_eq_0",
    "ai_exclude_eq_0",
    "ai_no_self_inter",
    "no_self_interaction",
    "capillary_divergent_beam",
    "amorphous_phase",
    "SHELX_HKL4",
    "SCR",
    "molecular_dynamics",
    "no_coulomb",
})

# Numeric/Param keywords taking 1 parameter spec (E or !E)
_SINGLE_PARAM_KEYWORDS: frozenset[str] = frozenset({
    "convolution_step",
    "r_p",
    "r_wp",
    "r_exp",
    "gof",
    "r_p_dash",
    "r_wp_dash",
    "r_exp_dash",
    "Rp",
    "Rs",
    "weighted_Durbin_Watson",
    "x_calculation_step",
    "A_matrix_memory_allowed_in_Mbytes",
    "A_matrix_elements_tollerance",
    "bootstrap_errors",
    "fraction_of_yobs_to_resample",
    "chi2",
    "chi2_convergence_criteria",
    "iters",
    "marquardt_constant",
    "pen_weight",
    "penalties_weighting_K1",
    "percent_zeros_before_sparse_A",
    "quick_refine",
    "quick_refine_remove",
    "temperature",
    "verbose",
    "num_runs",
    "d_spacing_to_energy_in_eV_for_f1_f11",
    "extra_X_left",
    "extra_X_right",
    "rebin_with_dx_of",
    "rebin_start_x_at",
    "smooth",
    "start_X",
    "finish_X",
    "weighting",
    "yobs_to_xo_posn_yobs",
    "gui_add_bkg",
    "gui_tof_t0",
    "gui_tof_t1",
    "mixture_MAC",
    "mixture_density_g_on_cm3",
    "scale_phase_X",
    "weight_percent_amorphous",
    "crystalline_area",
    "amorphous_area",
    "fit_obj_phase",
    "fo_transform_X",
    "lp_search",
    "lebail",
    "capillary_diameter_mm",
    "capillary_u_cm_inv",
    "lpsd_th2_angular_range_degrees",
    "lpsd_equitorial_divergence_degrees",
    "lpsd_equitorial_sample_length_mm",
    "axial_n_beta",
    "default_I_attributes",
    "degree_of_crystallinity",
    "ai_radius",
    "ai_closest_N",
    "occ_merge_radius",
    "I",
    "hm_size_limit_in_fwhm",
    "fft_max_order",
    "gamma_mu_variance",
    "sphere_2th",
    "convolute_X_recal",
    "choose_to",
    "choose_from",
    "insert",
    "circles_conv",
    "exp_conv_const",
    "exp_limit",
    "ft_conv",
    "ft_min",
    "ft_x_axis_range",
    "gauss_fwhm",
    "h1",
    "h2",
    "m1",
    "m2",
    "hat",
    "num_hats",
    "modify_peak_eqn",
    "current_peak_min_x",
    "current_peak_max_x",
    "lor_fwhm",
    "numerical_lor_ymin_on_ymax",
    "one_on_x_conv",
    "pk_xo",
    "scale_top_peak",
    "pv_lor",
    "pv_fwhm",
    "spv_h1",
    "spv_h2",
    "spv_l1",
    "spv_l2",
    "whole_hat",
    "half_hat",
    "hat_height",
    "th2_offset",
    "user_defined_convolution",
    "WPPM_ft_conv",
    "WPPM_L_max",
    "WPPM_th2_range",
    "WPPM_min_th2",
    "WPPM_correct_Is",
    "WPPM_break_on_small",
    "hm_covalent_fwhm",
    "omit",
    "activate",
    "f0",
    "f1",
    "f11",
    "ymin_on_ymax",
    "Lam",
    "la",
    "lo",
    "lh",
    "lg",
    "scale_pks",
    "cell_mass",
    "cell_volume",
    "weight_percent",
    "spiked_phase_measured_weight_percent",
    "corrected_weight_percent",
    "phase_MAC",
    "brindley_spherical_r_cm",
    "r_bragg",
    "scale",
    "peak_buffer_step",
    "peak_buffer_based_on",
    "peak_buffer_based_on_tol",
    "x",
    "y",
    "z",
    "num_posns",
    "rand_xyz",
    "beq",
    "u11",
    "u22",
    "u33",
    "u12",
    "u13",
    "u23",
    "mlx",
    "mly",
    "mlz",
    "mg",
    "a",
    "b",
    "c",
    "al",
    "be",
    "ga",
    "volume",
    "normals_plot_min_d",
    "sh_order",
    "sh_alpha",
    "filament_length",
    "sample_length",
    "receiving_slit_length",
    "primary_soller_angle",
    "secondary_soller_angle",
    "Flack",
    "i_on_error_ratio_tolerance",
    "num_highest_I_values_to_keep",
    "pdf_zero",
    "pdf_ymin_on_ymax",
    "pdf_gauss_fwhm",
    "pdf_convolute",
    "dp_convolute",
    "q_convolute",
    "nq_convolute",
    "sites_flatten_tol",
    "occ_merge",
    "occ_merge_radius",
    "sx",
    "sy",
    "sz",
    "index_lam",
    "index_min_lp",
    "index_max_lp",
    "index_max_Nc",
    "index_max_Nc_on_No",
    "index_max_number_of_solutions",
    "index_max_th2_error",
    "index_th2_resolution",
    "index_max_zero_error",
    "index_x0",
    "x_angle_scaler",
    "x_scaler",
    "break_cycle_if_true",
    "delete_observed_reflections",
    "ewald_sphere_d",
    "extend_calculated_sphere_to",
    "fraction_density_to_flip",
    "fraction_reflections_weak",
    "min_d",
    "min_grid_spacing",
    "flip_equation",
    "histogram_match_scale_fwhm",
    "scale_density_below_threshold",
    "symmetry_obey_0_to_1",
    "add_to_phases_of_weak_reflections",
    "randomize_phases_on_new_cycle_by",
    "randomize_initial_phases_by",
    "set_initial_phases_to",
    "modify_initial_phases",
    "tangent_num_h_read",
    "tangent_num_h_keep",
    "tangent_num_k_read",
    "tangent_min_triplets_per_h",
    "tangent_max_triplets_per_h",
    "tangent_scale_difference_by",
    "scale_Aij",
    "scale_E",
    "scale_F",
    "scale_F000",
    "scale_weak_reflections",
    "user_threshold",
    "add_to_cloud_N",
    "pick_atoms_when",
    "find_origin",
    "flip_regime_2",
    "flip_regime_3",
    "apply_exp_scale",
    "number_of_sequences",
    "number_of_stacks_per_sequence",
    "num_unique_vx_vy",
    "layers_tol",
    "n_avg",
    "height",
    "a_add",
    "b_add",
    "z_add",
    "n",
    "ta",
    "tb",
    "tc",
    "tx",
    "ty",
    "tz",
    "qa",
    "qb",
    "qc",
    "qx",
    "qy",
    "qz",
    "ux",
    "uy",
    "uz",
    "ua",
    "ub",
    "uc",
    "rx",
    "ry",
    "rz",
    "from_N",
    "to_N",
    "fourier_map_formula",
    "out_eqn",
    "dr",
    "r_max",
    "pdf_r_max",
    "pdf_r_step",
    "pdf_min_r_for_fwhm",
    "pdf_partial_when",
    "md_time_step",
    "md_time",
    "md_scale",
    "grs_interaction_r_max",
})

# Keywords taking 1 string argument
_STRING_ARG_KEYWORDS: frozenset[str] = frozenset({
    "file_name_for_best_solutions",
    "out_A_matrix",
    "A_matrix_prm_filter",
    "out_rwp",
    "out_prm_vals_per_iteration",
    "out_prm_vals_on_convergence",
    "out_prm_vals_filter",
    "out_prm_vals_dependents_filter",
    "randomise_file_out_normal",
    "out_file",
    "phase_name",
    "space_group",
    "mag_space_group",
    "I_parameter_names_have_hkl",
    "f0_f1_f11_atom",
    "layer",
    "operate_on_points",
    "start_values_from_site",
    "start_values_from_site_name",
    "out_fmt",
    "out_fmt_err",
    "try_space_groups",
    "cf_hkl_file",
    "cf_in_A_matrix",
    "accumulate_phases_and_save_to_file",
    "accumulate_phases_when",
    "inp_text_insert",
    "out_dependences",
    "use_layer",
    "generate_name_append",
    "fourier_map",
    "hkl_plane",
    "pk_xo_file",
    "save_sequences",
    "save_sequences_as_str",
    "save_sequences_as_strs",
    "load_sequences",
    "ai_sites_1",
    "ai_sites_2",
    "gr_sst_file",
    "pdf_partial_1",
    "pdf_partial_2",
})

# All known TOPAS keywords (used so list parsers like `bkg` stop cleanly before next statement)
ALL_TOPAS_KEYWORDS: frozenset[str] = (
    PARAM_ATTR_KEYWORDS
    | EXPLICIT_BRACE_KEYWORDS
    | IMPLICIT_NO_BRACE_KEYWORDS
    | _FLAG_KEYWORDS
    | _SINGLE_PARAM_KEYWORDS
    | _STRING_ARG_KEYWORDS
    | frozenset({
        "xdd", "xdd_scr", "range",
        "prm", "local", "prm_with_error", "existing_prm",
        "fn", "noinline", "move_to",
        "bkg", "exclude", "min_X", "max_X",
        "xo", "d", "hkl_m_d_th2", "hkl_Re_Im", "I",
        "occ", "ADPs", "sh_Cij_prm", "march_dollase", "spherical_harmonics_hkl",
        "point_for_site", "z_matrix", "rotate", "translate",
        "sites_distance", "sites_angle", "sites_flatten", "sites_geometry",
        "site_to_restrain", "atomic_interaction", "ai_anti_bump", "box_interaction",
        "grs_interaction", "siv_s1_s2", "inter", "phase_penalties", "pick_atoms", "pdf_for_pairs",
        "stack", "transition", "to", "generate_these", "yobs_eqn", "xdd_sum",
        "element_weight_percent", "element_weight_percent_known",
        "index_d", "index_th2", "index_I", "good",
        "f_atom_type", "f_atom_quantity",
        "out_dependences_for", "str_hkl_angle", "omit_hkls",
        "restraint", "penalty", "match_transition_matrix_stats",
    })
)

_CONTAINER_LEVEL: dict[str, int] = {
    "top": 0,
    "xdd": 1,
    "xdd_scr": 1,
    "indexing": 1,
    "charge_flipping": 1,
    "str": 2,
    "hkl_Is": 2,
    "d_Is": 2,
    "xo_Is": 2,
    "fit_obj": 2,
    "site": 3,
    "rigid": 3,
    "lam": 3,
    "peak_type": 3,
    "conv": 3,
    "bkg": 3,
    "out": 3,
    "restraint": 3,
    "directive_l3": 3,
    "out_record": 4,
    "directive_l4": 4,
}


class _Parser:
    def __init__(
        self,
        tokens: list[Token],
        source_text: str,
        source_name: str,
        line_map: list[LineMapping],
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.source_text = source_text
        self.source_name = source_name
        self.line_map = line_map

        self.root = TopNode(source_file=source_name, source_line=1)
        self.cur: AstNode = self.root
        self.params = ParamTable()
        self.functions: dict[str, UserFunction] = {}
        self._known_fn_names: frozenset[str] = frozenset()
        self.inp_texts: dict[str, str] = {}
        self.r_factor_spans: dict[str, tuple[int, int]] = {}
        self.last_param: ParamDef | None = None
        self._active_out_record: OutRecordNode | None = None
        self._top_yobs_snapshot: tuple[int, set[str], set[str], set[str], str, int] | None = None
        self._top_yobs_split_active: bool = False

    def _make_expr_parser(self, pos: int | None = None) -> ExprParser:
        if len(self.functions) != len(self._known_fn_names):
            self._known_fn_names = frozenset(self.functions)
        return ExprParser(
            self.tokens,
            self.pos if pos is None else pos,
            known_functions=self._known_fn_names,
            source_name=self.source_name,
        )

    def _validate_val_change(
        self,
        expr: ExprNode,
        tok: Token,
        *,
        allow_val: bool = False,
        allow_change: bool = False,
        bound_params: frozenset[str] = frozenset(),
    ) -> None:
        if allow_val and allow_change:
            return
        vars_used = expr.referenced_vars(self.functions, _bound=bound_params)
        if "Val" in vars_used and not allow_val:
            raise self._err(
                "'Val' is only allowed inside parameter attributes (min, max, del, update, stop_when, val_on_continue, _rem)",
                tok,
            )
        if "Change" in vars_used and not allow_change:
            raise self._err(
                "'Change' is only allowed inside 'update', 'stop_when', or '_rem' parameter attributes",
                tok,
            )

    @property
    def cur_tok(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def _err(self, msg: str, tok: Token | None = None) -> InpParseError:
        t = tok or self.cur_tok
        sf = t.origin.source_file if t.origin else self.source_name
        sl = t.origin.source_line if t.origin else t.line
        mt = t.origin.macro_trace if t.origin else ()
        return InpParseError(msg, source_file=sf, source_line=sl, col=t.col, macro_trace=mt)

    @staticmethod
    def _tok_loc(tok: Token, default_file: str) -> tuple[str, int]:
        if tok.origin is not None:
            return tok.origin.source_file, tok.origin.source_line
        return default_file, tok.line

    # ------------------------------------------------------------------
    # Scoping helpers
    # ------------------------------------------------------------------

    def _node_level(self, node: AstNode) -> int:
        if node.node_type == "directive":
            kw = getattr(node, "keyword", "")
            if kw in ("point_for_site", "rotate", "translate", "transition", "z_matrix"):
                return 4
            if kw == "to":
                return 5
            return 3
        return _CONTAINER_LEVEL.get(node.node_type, 3)

    def _subblock_key(self, node: AstNode) -> str | None:
        if isinstance(node, ConvNode):
            return node.conv_kind
        if isinstance(node, RestraintNode):
            return node.kind
        if isinstance(node, DirectiveNode):
            return node.keyword
        if node.node_type in ("lam", "peak_type", "site", "rigid", "out", "out_record"):
            return node.node_type
        return None

    def _close_subblocks_for_keyword(self, kw: str) -> None:
        """Auto-close implicit L3/L4 sub-blocks when a non-child keyword arrives."""
        while self.cur is not self.root:
            lvl = self._node_level(self.cur)
            if lvl < 3:
                break
            sb_key = self._subblock_key(self.cur)
            if sb_key is not None:
                allowed = _SUBBLOCK_CHILDREN.get(sb_key)
                if allowed is not None and kw in allowed:
                    break
                # OutNode also accepts out_record directly
                if self.cur.node_type == "out" and kw == "out_record":
                    break
                # OutRecordNode accepts out_fmt/out_fmt_err/out_eqn
                if self.cur.node_type == "out_record" and kw in ("out_fmt", "out_fmt_err", "out_eqn"):
                    break
            # Pop sub-block back up
            assert self.cur.parent is not None
            self.cur = self.cur.parent

    def _ascend_to_level(self, max_parent_level: int) -> None:
        """Ascend cursor until current node has level <= max_parent_level."""
        while self.cur is not self.root and self._node_level(self.cur) > max_parent_level:
            assert self.cur.parent is not None
            self.cur = self.cur.parent

    def _scope_node_for_local(self) -> AstNode:
        """`local` scopes to enclosing `pdf_for_pairs`, top, xdd, phase (`str`/`hkl_Is`/`d_Is`/`xo_Is`), or `fit_obj`."""
        cur = self.cur
        while cur is not None:
            if isinstance(cur, DirectiveNode) and cur.keyword == "pdf_for_pairs":
                return cur
            if cur.node_type in ("top", "xdd", "xdd_scr", "str", "hkl_Is", "d_Is", "xo_Is", "fit_obj", "indexing", "charge_flipping"):
                return cur
            cur = cur.parent
        return self.root

    def _enclosing_xdd(self) -> XddNode | XddScrNode | None:
        cur: AstNode | None = self.cur
        while cur is not None:
            if isinstance(cur, (XddNode, XddScrNode)):
                return cur
            cur = cur.parent
        return None

    def _promote_top_yobs_to_xdd(self) -> None:
        """Promote a prior single top-level `yobs_eqn` slice of `self.root` into an `XddNode`."""
        snap = self._top_yobs_snapshot
        if snap is None:
            idx0, attr_keys0, param_keys0, rf_keys0, sf1, sl1 = (
                0,
                set(),
                set(),
                set(),
                self.source_name,
                1,
            )
        else:
            idx0, attr_keys0, param_keys0, rf_keys0, sf1, sl1 = snap
        xdd1 = XddNode(source_file=sf1, source_line=sl1)
        xdd1.attrs["_from_yobs_eqn"] = True

        # Move children added since snapshot (skip any non-pattern level-1 nodes)
        kept_children: list[AstNode] = list(self.root.children[:idx0])
        for ch in self.root.children[idx0:]:
            if isinstance(ch, (XddNode, XddScrNode, IndexingNode, ChargeFlippingNode)):
                kept_children.append(ch)
            else:
                ch.parent = xdd1
                xdd1.children.append(ch)
        kept_children.append(xdd1)
        xdd1.parent = self.root
        self.root.children = kept_children

        # Move attrs added since snapshot (keeping top-level solver controls on root)
        _top_solver_attrs = frozenset(
            {
                "iters", "continue_after_convergence", "save_best_chi2", "verbose",
                "only_penalties", "do_errors", "seed", "approximate_A",
                "chi2_convergence_criteria", "conserve_memory", "no_normal_equations",
                "marquardt_constant", "line_min", "use_extrapolation", "use_LU",
                "use_LU_for_errors", "randomize_on_errors", "auto_t", "temperature",
                "bootstrap_errors", "out_prm_vals_per_iteration",
                "out_prm_vals_on_convergence", "no_LIMIT_warnings",
                "penalties_weighting_K1", "pen_weight", "quick_refine",
                "quick_refine_remove", "del_approx", "rand_xyz",
            }
        )
        for k in list(self.root.attrs.keys()):
            if k not in attr_keys0 and k not in _top_solver_attrs:
                xdd1.attrs[k] = self.root.attrs.pop(k)
        for k in list(self.root.node_params.keys()):
            if k not in param_keys0 and k not in _top_solver_attrs:
                pdef = self.root.node_params.pop(k)
                xdd1.node_params[k] = pdef
                if pdef.owner_node is self.root:
                    pdef.owner_node = xdd1
        for k in list(self.r_factor_spans.keys()):
            if k not in rf_keys0:
                xdd1.r_factor_spans[k] = self.r_factor_spans.pop(k)

    def _enclosing_out(self) -> OutNode | None:
        cur: AstNode | None = self.cur
        while cur is not None:
            if isinstance(cur, OutNode):
                return cur
            for ch in reversed(cur.children):
                if isinstance(ch, OutNode):
                    return ch
            cur = cur.parent
        return None

    def _reject_brace_after(self, kw_tok: Token) -> None:
        if self.cur_tok.kind == TokenKind.LBRACE:
            raise self._err(f"{{ {{ }} unknown or misplaced keyword after '{kw_tok.lexeme}'", self.cur_tok)

    # ------------------------------------------------------------------
    # Token reading helpers
    # ------------------------------------------------------------------

    def _read_signed_number(self, ctx_msg: str = "number") -> tuple[float, Token, Token, tuple[int, int]]:
        """Read `[+|-] NUM`, returning `(float_val, first_tok, num_tok, span)`."""
        tokens = self.tokens
        pos = self.pos
        t0 = tokens[pos]
        sign = 1.0
        if t0.kind == TokenKind.OP and t0.lexeme in ("+", "-"):
            if t0.lexeme == "-":
                sign = -1.0
            pos += 1
            t1 = tokens[pos]
        else:
            t1 = t0
        if t1.kind != TokenKind.NUM or t1.num_value is None:
            self.pos = pos
            raise self._err(f"Expected {ctx_msg}, got {t1.lexeme!r}", t1)
        self.pos = pos + 1
        val = sign * t1.num_value
        return val, t0, t1, (t0.start, t1.end)

    def _read_string_token(self) -> tuple[str, Token]:
        """Read either `"..."` or a contiguous unquoted token sequence on the same line."""
        t0 = self.cur_tok
        if t0.kind == TokenKind.STR:
            self.advance()
            return String(t0), t0
        if t0.kind in (TokenKind.EOF, TokenKind.LBRACE, TokenKind.RBRACE, TokenKind.SEMI):
            raise self._err(f"Expected string token, got {t0.lexeme!r}", t0)
        # Reconstruct contiguous unquoted characters (e.g. `Fm-3m`, `I_41/A_M_D:2`, `sub\file.xy`, `Al+3`)
        start = t0.start
        end = t0.end
        line = t0.line
        self.advance()
        while self.cur_tok.kind not in (TokenKind.EOF, TokenKind.LBRACE, TokenKind.RBRACE, TokenKind.SEMI, TokenKind.COMMA):
            nxt = self.cur_tok
            if nxt.line != line or nxt.start != end:
                break
            end = nxt.end
            self.advance()
        return self.source_text[start:end], t0

    def _eval_percent_concat(self) -> tuple[str, Token]:
        """Evaluate `%Concat(...)` to produce a dynamic parameter name string."""
        pct_tok = self.advance()  # consume '%'
        if self.cur_tok.kind != TokenKind.IDENT or self.cur_tok.lexeme != "Concat":
            raise self._err("Expected Concat(...) after '%'", self.cur_tok)
        self.advance()
        if self.cur_tok.kind != TokenKind.LPAREN:
            raise self._err("Expected '(' after '%Concat'", self.cur_tok)
        ep = self._make_expr_parser()
        args = ep._parse_call_args("Concat")
        self.pos = ep.pos
        sf, sl = self._tok_loc(pct_tok, self.source_name)
        node = CallNode("Concat", args, sf, sl, is_percent_concat=True)
        doc = InpDocument(self.root, self.params, self.functions, self.source_text, self.source_name)
        node = doc.resolve_bang_expr(node, self.cur)
        ctx = doc.make_eval_context(self.cur)
        res = node.eval(ctx)
        if not isinstance(res, str) or not res:
            raise self._err(f"%Concat(...) produced invalid parameter name {res!r}", pct_tok)
        return res, pct_tok

    def _validate_param_name(self, name: str, tok: Token) -> None:
        if name in RESERVED_PARAM_NAMES:
            raise self._err(f"{name!r} is a reserved parameter name; it cannot be used as a parameter name", tok)
        if name in BUILTIN_FUNCS:
            raise self._err(f"{name!r} is an equation operator or function; it cannot be used as a parameter name", tok)
        if not (name[0].isalpha() or name[0] == "$"):
            raise self._err(f"Parameter name {name!r} must start with a letter or '$'", tok)

    def _parse_expr_or_block_eq(
        self,
        require_semi: bool = True,
        *,
        allow_val: bool = False,
        allow_change: bool = False,
    ) -> tuple[ExprNode, Token]:
        """Parse `expr;` OR `{ block }` starting right after `=`."""
        start_tok = self.cur_tok
        if start_tok.kind == TokenKind.LBRACE:
            ep = self._make_expr_parser()
            blk = ep.parse_block_expr(is_function_body=True)
            self.pos = ep.pos
            # Block equations MUST NOT have a trailing `;`
            if self.cur_tok.kind == TokenKind.SEMI:
                raise self._err("{ ; } unknown or misplaced keyword after block equation", self.cur_tok)
            self._validate_val_change(blk, start_tok, allow_val=allow_val, allow_change=allow_change)
            return blk, start_tok

        if require_semi:
            k0 = start_tok.kind
            if k0 == TokenKind.NUM and self.peek(1).kind == TokenKind.SEMI:
                self.pos += 2
                sf, sl = self._tok_loc(start_tok, self.source_name)
                return LiteralNode(start_tok.num_value, sf, sl), start_tok
            if (
                k0 == TokenKind.OP
                and start_tok.lexeme == "-"
                and self.peek(1).kind == TokenKind.NUM
                and self.peek(2).kind == TokenKind.SEMI
            ):
                num_tok = self.tokens[self.pos + 1]
                self.pos += 3
                sf0, sl0 = self._tok_loc(start_tok, self.source_name)
                sf1, sl1 = self._tok_loc(num_tok, self.source_name)
                return UnaryOpNode("-", LiteralNode(num_tok.num_value, sf1, sl1), sf0, sl0), start_tok
            if (
                k0 == TokenKind.IDENT
                and start_tok.lexeme not in ("Break", "Break_Cycle")
                and self.peek(1).kind == TokenKind.SEMI
            ):
                name = start_tok.lexeme
                if name == "Val" and not allow_val:
                    raise self._err(
                        "'Val' is only allowed inside parameter attributes (min, max, del, update, stop_when, val_on_continue, _rem)",
                        start_tok,
                    )
                if name == "Change" and not allow_change:
                    raise self._err(
                        "'Change' is only allowed inside 'update', 'stop_when', or '_rem' parameter attributes",
                        start_tok,
                    )
                self.pos += 2
                sf, sl = self._tok_loc(start_tok, self.source_name)
                return VarNode(name, sf, sl), start_tok
            if self.pos + 3 < len(self.tokens):
                t1 = self.tokens[self.pos + 1]
                t2 = self.tokens[self.pos + 2]
                t3 = self.tokens[self.pos + 3]
                if (
                    t3.kind == TokenKind.SEMI
                    and t1.kind == TokenKind.OP
                    and t1.lexeme in ("+", "-", "*", "/")
                ):
                    k2 = t2.kind
                    ok0 = k0 == TokenKind.NUM or (
                        k0 == TokenKind.IDENT and start_tok.lexeme not in ("Break", "Break_Cycle")
                    )
                    ok2 = k2 == TokenKind.NUM or (
                        k2 == TokenKind.IDENT and t2.lexeme not in ("Break", "Break_Cycle")
                    )
                    if ok0 and ok2:
                        if not allow_val and (
                            (k0 == TokenKind.IDENT and start_tok.lexeme == "Val")
                            or (k2 == TokenKind.IDENT and t2.lexeme == "Val")
                        ):
                            raise self._err(
                                "'Val' is only allowed inside parameter attributes (min, max, del, update, stop_when, val_on_continue, _rem)",
                                start_tok,
                            )
                        if not allow_change and (
                            (k0 == TokenKind.IDENT and start_tok.lexeme == "Change")
                            or (k2 == TokenKind.IDENT and t2.lexeme == "Change")
                        ):
                            raise self._err(
                                "'Change' is only allowed inside 'update', 'stop_when', or '_rem' parameter attributes",
                                start_tok,
                            )
                        sf0, sl0 = self._tok_loc(start_tok, self.source_name)
                        sf1, sl1 = self._tok_loc(t1, self.source_name)
                        sf2, sl2 = self._tok_loc(t2, self.source_name)
                        left_n: ExprNode = (
                            LiteralNode(start_tok.num_value, sf0, sl0)
                            if k0 == TokenKind.NUM
                            else VarNode(start_tok.lexeme, sf0, sl0)
                        )
                        right_n: ExprNode = (
                            LiteralNode(t2.num_value, sf2, sl2)
                            if k2 == TokenKind.NUM
                            else VarNode(t2.lexeme, sf2, sl2)
                        )
                        self.pos += 4
                        return BinaryOpNode(t1.lexeme, left_n, right_n, sf1, sl1), start_tok

        ep = self._make_expr_parser()
        expr = ep.parse_expr()
        self.pos = ep.pos
        if require_semi:
            if self.cur_tok.kind != TokenKind.SEMI:
                raise self._err(f"Expected ';' at end of equation (got {self.cur_tok.lexeme!r})", self.cur_tok)
            self.advance()
        self._validate_val_change(expr, start_tok, allow_val=allow_val, allow_change=allow_change)
        return expr, start_tok

    def _parse_param_attrs(self, pdef: ParamDef) -> None:
        """Parse trailing `[: readback]` and `[min|max|del|update|stop_when|val_on_continue|_rem ...]`."""
        tokens = self.tokens
        while True:
            tk = tokens[self.pos]
            tk_kind = tk.kind
            if tk_kind == TokenKind.COLON and pdef.readback_span is None:
                self.pos += 1  # consume ':'
                val, _, _, rspan = self._read_signed_number("readback value after ':'")
                pdef.readback_value = val
                pdef.readback_span = rspan
                continue
            if tk_kind == TokenKind.IDENT and tk.lexeme in PARAM_ATTR_KEYWORDS:
                self.pos += 1
                attr_tok = tk
                attr_name = attr_tok.lexeme
                sf, sl = self._tok_loc(attr_tok, self.source_name)
                allow_chg = attr_name in ("update", "stop_when", "_rem")
                cur2 = tokens[self.pos]
                if cur2.kind == TokenKind.OP and cur2.lexeme == "=":
                    self.pos += 1
                    expr, eq_tok = self._parse_expr_or_block_eq(
                        require_semi=True,
                        allow_val=True,
                        allow_change=allow_chg,
                    )
                    span = (attr_tok.start, tokens[self.pos - 1].end)
                else:
                    had_bang = False
                    if cur2.kind == TokenKind.BANG:
                        had_bang = True
                        self.pos += 1
                        cur2 = tokens[self.pos]
                    if cur2.kind == TokenKind.IDENT and (
                        had_bang
                        or cur2.lexeme not in ALL_TOPAS_KEYWORDS
                        or self.params.has(cur2.lexeme, self._scope_node_for_local())
                        or cur2.lexeme in ("Val", "Change")
                    ):
                        self.pos += 1
                        ntok = cur2
                        expr = VarNode(ntok.lexeme, sf, sl)
                        span = (ntok.start, ntok.end)
                        self._validate_val_change(expr, ntok, allow_val=True, allow_change=allow_chg)
                    else:
                        val, _, num_tok, nspan = self._read_signed_number(f"value for parameter attribute '{attr_name}'")
                        expr = LiteralNode(val, sf, sl)
                        span = nspan
                pdef.attrs[attr_name] = ParamAttr(attr_name, expr, span)
                continue
            break

    def _parse_param_spec(
        self,
        keyword: str,
        owner_node: AstNode,
        *,
        is_prm_decl: bool = False,
        is_local_decl: bool = False,
        has_error_param: bool = False,
        allow_named: bool = True,
        force_fixed: bool = False,
        attach_to_owner: bool = True,
        override_name: str | None = None,
        allow_val: bool = False,
    ) -> ParamDef:
        """Parse a TOPAS parameter specification `E` / `!E` / `prm` / `local`."""
        scope_node = self._scope_node_for_local() if is_local_decl else self.root
        tokens = self.tokens
        t0 = tokens[self.pos]
        k0 = t0.kind
        sf, sl = (t0.origin.source_file, t0.origin.source_line) if t0.origin is not None else (self.source_name, t0.line)

        is_auto = False
        is_fixed = force_fixed
        is_bang_fixed = force_fixed
        is_refined = False
        is_equation = False
        is_anonymous = False
        name = ""
        init_val = 0.0
        esd: float | None = None
        limit_tag: str | None = None
        has_backtick = False
        value_span: tuple[int, int] | None = None
        eq_span: tuple[int, int] | None = None
        expr: ExprNode | None = None

        if k0 == TokenKind.OP and t0.lexeme == "=":
            # Anonymous equation `= expr;` or `= { block }`
            self.pos += 1
            expr, _ = self._parse_expr_or_block_eq(require_semi=True, allow_val=allow_val)
            eq_span = (t0.start, tokens[self.pos - 1].end)
            is_equation = True
            if override_name is not None:
                is_anonymous = False
                name = override_name
            else:
                is_anonymous = True
                name = f"__anon_{self.params.alloc_id()}"
            is_fixed = True

        elif k0 == TokenKind.AT:
            self.pos += 1
            is_auto = True
            is_refined = not force_fixed
            is_fixed = force_fixed
            # Optional ignored name after `@`: `@name val`
            cur_t = tokens[self.pos]
            if (
                cur_t.kind == TokenKind.IDENT
                and cur_t.lexeme not in ALL_TOPAS_KEYWORDS
                and (
                    self.peek().kind == TokenKind.NUM
                    or (self.peek().kind == TokenKind.OP and self.peek().lexeme in ("+", "-") and self.peek(2).kind == TokenKind.NUM)
                )
            ):
                self.pos += 1
            init_val, _, num_tok, value_span = self._read_signed_number("numeric value after '@'")
            esd = num_tok.esd
            limit_tag = num_tok.limit_tag
            has_backtick = num_tok.has_backtick
            name = self.params.next_auto_name()

        elif k0 == TokenKind.BANG:
            self.pos += 1
            is_fixed = True
            is_bang_fixed = True
            is_refined = False
            cur_t = tokens[self.pos]
            if cur_t.kind == TokenKind.PERCENT:
                name, ntok = self._eval_percent_concat()
                self._validate_param_name(name, ntok)
            elif cur_t.kind == TokenKind.IDENT:
                self.pos += 1
                name = cur_t.lexeme
                self._validate_param_name(name, cur_t)
            else:
                raise self._err("Expected parameter name after '!'", cur_t)
            cur_t = tokens[self.pos]
            if cur_t.kind == TokenKind.OP and cur_t.lexeme == "=":
                self.pos += 1
                expr, _ = self._parse_expr_or_block_eq(require_semi=True, allow_val=allow_val)
                eq_span = (cur_t.start, tokens[self.pos - 1].end)
                is_equation = True
            else:
                init_val, _, num_tok, value_span = self._read_signed_number(f"value for fixed parameter '{name}'")
                esd = num_tok.esd
                limit_tag = num_tok.limit_tag
                has_backtick = num_tok.has_backtick

        elif k0 == TokenKind.PERCENT:
            name, ntok = self._eval_percent_concat()
            self._validate_param_name(name, ntok)
            cur_t = tokens[self.pos]
            if cur_t.kind == TokenKind.OP and cur_t.lexeme == "=":
                self.pos += 1
                expr, _ = self._parse_expr_or_block_eq(require_semi=True, allow_val=allow_val)
                eq_span = (cur_t.start, tokens[self.pos - 1].end)
                is_equation = True
                is_fixed = True
            else:
                init_val, _, num_tok, value_span = self._read_signed_number(f"value for parameter '{name}'")
                esd = num_tok.esd
                limit_tag = num_tok.limit_tag
                has_backtick = num_tok.has_backtick
                is_refined = not force_fixed

        elif k0 == TokenKind.IDENT and allow_named and (
            is_prm_decl
            or is_local_decl
            or t0.lexeme not in ALL_TOPAS_KEYWORDS
            or (
                t0.lexeme not in PARAM_ATTR_KEYWORDS
                and (
                    self.peek().kind == TokenKind.NUM
                    or (self.peek().kind == TokenKind.OP and self.peek().lexeme in ("=", "+", "-"))
                    or (
                        self.peek().kind == TokenKind.AT
                        and (
                            self.peek(2).kind == TokenKind.NUM
                            or (
                                self.peek(2).kind == TokenKind.OP
                                and self.peek(2).lexeme in ("+", "-")
                                and self.peek(3).kind == TokenKind.NUM
                            )
                        )
                    )
                )
            )
        ):
            self.pos += 1
            name = t0.lexeme
            self._validate_param_name(name, t0)
            cur_t = tokens[self.pos]
            if cur_t.kind == TokenKind.OP and cur_t.lexeme == "=":
                self.pos += 1
                expr, _ = self._parse_expr_or_block_eq(require_semi=True, allow_val=allow_val)
                eq_span = (cur_t.start, tokens[self.pos - 1].end)
                is_equation = True
                is_fixed = True
            else:
                if cur_t.kind == TokenKind.AT and (
                    self.peek().kind == TokenKind.NUM
                    or (
                        self.peek().kind == TokenKind.OP
                        and self.peek().lexeme in ("+", "-")
                        and self.peek(2).kind == TokenKind.NUM
                    )
                ):
                    self.pos += 1
                init_val, _, num_tok, value_span = self._read_signed_number(f"value for parameter '{name}'")
                esd = num_tok.esd
                limit_tag = num_tok.limit_tag
                has_backtick = num_tok.has_backtick
                is_refined = not force_fixed
                is_fixed = force_fixed

        elif k0 == TokenKind.NUM or (k0 == TokenKind.OP and t0.lexeme in ("+", "-")):
            if has_error_param:
                raise self._err("prm_with_error must have a parameter name", t0)
            init_val, _, num_tok, value_span = self._read_signed_number(f"value for '{keyword}'")
            esd = num_tok.esd
            limit_tag = num_tok.limit_tag
            has_backtick = num_tok.has_backtick
            is_fixed = True
            is_refined = False
            if override_name is not None:
                is_anonymous = False
                name = override_name
            else:
                is_anonymous = True
                name = keyword
        else:
            raise self._err(f"Expected parameter specification after '{keyword}', got {t0.lexeme!r}", t0)

        if has_error_param:
            if not is_fixed or is_auto or is_anonymous:
                raise self._err("prm_with_error must have a fixed '!' named parameter", t0)
            if esd is None:
                # Allow `prm_with_error !name val` even if no `_esd` suffix, or store esd
                esd = 0.0

        dmin, dmax = get_default_bounds(keyword)
        pdef = ParamDef(
            id=self.params.alloc_id(),
            name=name,
            keyword=keyword,
            owner_node=owner_node,
            scope_node=scope_node,
            is_local=is_local_decl,
            is_auto=is_auto,
            is_fixed=is_fixed,
            is_bang_fixed=is_bang_fixed,
            is_refined=is_refined,
            is_equation=is_equation,
            is_anonymous=is_anonymous,
            has_error_param=has_error_param,
            initial_value=init_val,
            esd=esd,
            limit_tag=limit_tag,
            has_backtick=has_backtick,
            expr=expr,
            value_span=value_span,
            eq_span=eq_span,
            default_min=dmin,
            default_max=dmax,
            source_file=sf,
            source_line=sl,
        )
        self._parse_param_attrs(pdef)
        registered = self.params.register(pdef)
        self.last_param = registered
        if attach_to_owner and not is_prm_decl and not is_local_decl:
            owner_node.node_params[keyword] = registered
        return registered

    # ------------------------------------------------------------------
    # Load Block Parsers
    # ------------------------------------------------------------------

    def _parse_load(self) -> None:
        self._close_subblocks_for_keyword("load")
        load_tok = self.advance()  # consume 'load'
        headers: list[str] = []
        while self.cur_tok.kind not in (TokenKind.LBRACE, TokenKind.EOF):
            if self.cur_tok.kind == TokenKind.IDENT:
                headers.append(self.advance().lexeme)
            else:
                raise self._err(f"Unexpected token {self.cur_tok.lexeme!r} in load header", self.cur_tok)
        if not headers:
            raise self._err("Expected column specification after 'load'", load_tok)
        if self.cur_tok.kind != TokenKind.LBRACE:
            raise self._err("Expected '{' after load header", self.cur_tok)
        open_brace = self.advance()

        h0 = headers[0]
        if h0 in ("f0_f1_f11_atom", "site", "hkl_m_d_th2", "f_atom_type", "exclude"):
            self._ascend_to_level(2)
        elif h0 == "temperature":
            if not (isinstance(self.cur, DirectiveNode) and self.cur.keyword == "temperature"):
                self._ascend_to_level(2)
        elif isinstance(self.cur, DirectiveNode) and self.cur.keyword == "temperature":
            assert self.cur.parent is not None
            self.cur = self.cur.parent
        elif isinstance(self.cur, SiteNode) and h0 not in ("u11", "u22", "u33", "u12", "u13", "u23"):
            assert self.cur.parent is not None
            self.cur = self.cur.parent
        elif isinstance(self.cur, LamNode) and headers != ["la", "lo", "lh"]:
            assert self.cur.parent is not None
            self.cur = self.cur.parent
        elif isinstance(self.cur, OutNode) and h0 != "out_record":
            assert self.cur.parent is not None
            self.cur = self.cur.parent

        if h0 == "out_record":
            self._parse_load_out_record(headers, open_brace)
        elif h0 == "prm":
            if any(h in PARAM_ATTR_KEYWORDS for h in headers[1:]):
                raise self._err("Misplaced parameter attribute in 'load prm' header", load_tok)
            if not all(h == "prm" for h in headers):
                raise self._err(f"Unsupported column in 'load prm': {headers}", load_tok)
            ncols = len(headers)
            while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
                for _ in range(ncols):
                    if self.cur_tok.kind in (TokenKind.RBRACE, TokenKind.EOF):
                        raise self._err("Incomplete row in 'load prm' block")
                    self._parse_param_spec("prm", self.cur, is_prm_decl=True)
        elif h0 == "site":
            self._parse_load_site(headers)
        elif h0 in ("u11", "u22", "u33", "u12", "u13", "u23"):
            self._parse_load_adps(headers)
        elif h0 == "z_matrix":
            self._parse_load_z_matrix()
        elif h0 == "hkl_m_d_th2":
            self._parse_load_hkl_m_d_th2(headers)
        elif h0 == "hkl_Re_Im":
            self._parse_load_numeric_rows("hkl_Re_Im", 5)
        elif h0 == "f0_f1_f11_atom":
            self._parse_load_f0_f1_f11(headers)
        elif h0 == "sh_Cij_prm":
            self._parse_load_sh_cij(headers)
        elif h0 == "f_atom_type":
            self._parse_load_f_atom_type(headers)
        elif headers == ["la", "lo", "lh"]:
            self._parse_load_la_lo_lh()
        elif h0 in ("exclude", "temperature"):
            self._parse_load_exclude_or_temp(h0)
        elif h0 == "site_to_restrain":
            items: list[str] = []
            while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
                s, _ = self._read_string_token()
                items.append(s)
            self.cur.attrs.setdefault("site_to_restrain", []).extend(items)
        elif h0 in ("index_d", "index_th2") or (
            h0 == "index_I" and any(h in ("index_d", "index_th2") for h in headers)
        ):
            self._parse_load_index(headers)
        elif h0 == "dummy" and "ndx_sg" in headers:
            self._parse_load_indexing_solutions(headers)
        elif h0 == "point_for_site":
            self._parse_load_generic_cols(headers)
        elif h0 == "rotate":
            self._parse_load_generic_cols(headers)
        else:
            self._parse_load_generic_cols(headers)

        if self.cur_tok.kind != TokenKind.RBRACE:
            raise self._err("Unterminated '{' in load block", open_brace)
        self.advance()

    def _parse_load_out_record(self, headers: list[str], open_brace: Token) -> None:
        out_node = self._enclosing_out()
        if out_node is None:
            raise self._err("load out_record used outside out/xdd_out/phase_out/atom_out", open_brace)
        cols = headers[1:]
        if not cols:
            raise self._err("load out_record requires at least one column (out_fmt / out_eqn)", open_brace)
        row_count = 0
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            rec = OutRecordNode(
                source_file=open_brace.origin.source_file if open_brace.origin else self.source_name,
                source_line=self.cur_tok.line,
            )
            for col in cols:
                if col in ("out_fmt", "out_fmt_err"):
                    if self.cur_tok.kind != TokenKind.STR:
                        raise self._err(f"Expected string literal for {col} in load out_record")
                    val_str = String(self.advance())
                    rec.items.append((col, val_str))
                elif col == "out_eqn":
                    p = self._parse_param_spec("out_eqn", rec, allow_named=True, attach_to_owner=False)
                    rec.items.append(("out_eqn", p))
                else:
                    raise self._err(f"Unknown column {col!r} in load out_record")
            out_node.records.append(rec)
            out_node.add_child(rec)
            row_count += 1
        if row_count == 0:
            raise self._err("Empty out_record block in load out_record", open_brace)

    def _parse_load_site(self, headers: list[str]) -> None:
        cols = headers[1:]
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            sname, stok = self._read_string_token()
            sf, sl = self._tok_loc(stok, self.source_name)
            snode = SiteNode(name=sname, site_name=sname, source_file=sf, source_line=sl)
            self.cur.add_child(snode)
            for col in cols:
                if col == "occ":
                    species, _ = self._read_string_token()
                    p = self._parse_param_spec("occ", snode)
                    snode.occupancies.append((species, p))
                elif col == "layer":
                    lay, _ = self._read_string_token()
                    snode.layer = lay
                    snode.attrs["layer"] = lay
                else:
                    self._parse_param_spec(col, snode)

    def _parse_load_adps(self, headers: list[str]) -> None:
        target_site = self.cur if isinstance(self.cur, SiteNode) else None
        if target_site is None:
            # Attach to most recent SiteNode child if any
            for ch in reversed(self.cur.children):
                if isinstance(ch, SiteNode):
                    target_site = ch
                    break
        owner = target_site or self.cur
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            # Support both labeled (`u11 @ 0.005 u22 = ...`) and positional (`@ 0.0018 ...`)
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in headers:
                col_kw = self.advance().lexeme
                p = self._parse_param_spec(col_kw, owner)
                if target_site is not None:
                    target_site.adps[col_kw] = p
            else:
                for col_kw in headers:
                    if self.cur_tok.kind in (TokenKind.RBRACE, TokenKind.EOF):
                        raise self._err(f"Incomplete ADP row (missing {col_kw})")
                    if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == col_kw:
                        self.advance()
                    p = self._parse_param_spec(col_kw, owner)
                    if target_site is not None:
                        target_site.adps[col_kw] = p

    def _parse_load_z_matrix(self) -> None:
        rigid_node = self.cur if isinstance(self.cur, RigidNode) else None
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            row_line = self.cur_tok.line
            atom_tok = self.cur_tok
            atom_name, _ = self._read_string_token()
            sf, sl = self._tok_loc(atom_tok, self.source_name)
            args: list[Any] = [atom_name]
            # Parse up to 3 (ref_atom, param_spec) pairs on this line (or until equation ';' finishes)
            pair_idx = 0
            while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF) and self.cur_tok.line == row_line:
                ref_atom, _ = self._read_string_token()
                p = self._parse_param_spec("z_matrix", self.cur, attach_to_owner=False)
                p.default_min, p.default_max = get_default_bounds(
                    "z_matrix_radius" if pair_idx == 0 else "z_matrix_angle"
                )
                args.append((ref_atom, p))
                pair_idx += 1
                row_line = self.tokens[self.pos - 1].line
            dnode = DirectiveNode(keyword="z_matrix", args=args, source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            if rigid_node is not None:
                rigid_node.z_matrix.append(dnode)

    def _parse_load_hkl_m_d_th2(self, headers: list[str]) -> None:
        rows: list[dict[str, Any]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            nums = [self._read_signed_number("hkl_m_d_th2 value")[0] for _ in range(6)]
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "I":
                self.advance()
            i_prm = self._parse_param_spec("I", self.cur, attach_to_owner=False)
            rows.append({
                "h": int(nums[0]), "k": int(nums[1]), "l": int(nums[2]),
                "m": int(nums[3]), "d": nums[4], "th2": nums[5], "I": i_prm,
            })
        self.cur.attrs.setdefault("hkl_m_d_th2", []).extend(rows)

    def _parse_load_numeric_rows(self, attr_key: str, width: int) -> None:
        rows: list[list[float]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            rows.append([self._read_signed_number(attr_key)[0] for _ in range(width)])
        self.cur.attrs.setdefault(attr_key, []).extend(rows)

    def _parse_load_f0_f1_f11(self, headers: list[str]) -> None:
        cols = headers[1:]
        rows: list[dict[str, Any]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            atom_sym, _ = self._read_string_token()
            row: dict[str, Any] = {"atom": atom_sym}
            for col in cols:
                row[col] = self._parse_param_spec(col, self.cur, attach_to_owner=False)
            rows.append(row)
        self.cur.attrs.setdefault("f0_f1_f11_atom", []).extend(rows)

    def _parse_load_sh_cij(self, headers: list[str]) -> None:
        attr_cols = headers[1:]
        rows: list[tuple[str, ParamDef]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            label, _ = self._read_string_token()
            p = self._parse_param_spec("sh_Cij_prm", self.cur, attach_to_owner=False)
            for ak in attr_cols:
                if ak not in PARAM_ATTR_KEYWORDS:
                    raise self._err(f"Unknown attribute {ak!r} in load sh_Cij_prm")
                val, _, _, nspan = self._read_signed_number(ak)
                p.attrs[ak] = ParamAttr(ak, LiteralNode(val), nspan)
            rows.append((label, p))
        self.cur.attrs.setdefault("sh_Cij_prm", []).extend(rows)

    def _parse_load_f_atom_type(self, headers: list[str]) -> None:
        rows: list[tuple[str, ParamDef]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            sym, _ = self._read_string_token()
            qty = self._parse_param_spec("f_atom_quantity", self.cur, attach_to_owner=False)
            rows.append((sym, qty))
        self.cur.attrs.setdefault("f_atom_type", []).extend(rows)

    def _parse_load_la_lo_lh(self) -> None:
        lam_node = self.cur if isinstance(self.cur, LamNode) else None
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            la = self._parse_param_spec("la", self.cur, attach_to_owner=False)
            lo = self._parse_param_spec("lo", self.cur, attach_to_owner=False)
            lh = self._parse_param_spec("lh", self.cur, attach_to_owner=False)
            entry = {"la": la, "lo": lo, "lh": lh}
            if lam_node is not None:
                lam_node.lines.append(entry)
            else:
                self.cur.attrs.setdefault("lam_lines", []).append(entry)

    def _parse_load_exclude_or_temp(self, kind: str) -> None:
        items: list[Any] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            if kind == "exclude":
                lo = self._parse_param_spec("exclude", self.cur, allow_named=False, attach_to_owner=False)
                hi = self._parse_param_spec("exclude", self.cur, allow_named=False, attach_to_owner=False)
                items.append((lo, hi))
            else:
                items.append(self._parse_param_spec("temperature", self.cur, allow_named=False, attach_to_owner=False))
        self.cur.attrs.setdefault(kind, []).extend(items)

    def _parse_load_index(self, headers: list[str]) -> None:
        rows: list[dict[str, Any]] = []
        ncols = len(headers)
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            row: dict[str, Any] = {}
            for c in range(ncols):
                row[headers[c]] = self._read_signed_number(headers[c])[0]
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "good":
                self.advance()
                row["good"] = True
            rows.append(row)
        target_key = "index_d" if "index_d" in headers else "index_th2"
        self.cur.attrs.setdefault(target_key, []).extend(rows)

    def _parse_load_indexing_solutions(self, headers: list[str]) -> None:
        rows: list[dict[str, Any]] = []
        cols = headers[1:]
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            row: dict[str, Any] = {}
            if self.cur_tok.kind == TokenKind.NUM and self.peek(1).kind == TokenKind.RPAREN:
                row["rank"] = int(round(self.advance().num_value or 0.0))
                self.advance()
            for col in cols:
                if col == "ndx_sg":
                    sg_s, _ = self._read_string_token()
                    row[col] = sg_s
                else:
                    row[col] = self._read_signed_number(col)[0]
            rows.append(row)
        self.cur.attrs.setdefault("indexing_solutions_input", []).extend(rows)

    def _parse_load_generic_cols(self, headers: list[str]) -> None:
        rows: list[list[Any]] = []
        while self.cur_tok.kind not in (TokenKind.RBRACE, TokenKind.EOF):
            row: list[Any] = []
            for col in headers:
                if col == "point_for_site":
                    s, _ = self._read_string_token()
                    row.append(s)
                elif col in _STRING_ARG_KEYWORDS:
                    s, _ = self._read_string_token()
                    row.append(s)
                elif col in _SINGLE_PARAM_KEYWORDS or col in ("ux", "uy", "uz", "qx", "qy", "qz"):
                    row.append(self._parse_param_spec(col, self.cur, attach_to_owner=False))
                else:
                    if self.cur_tok.kind == TokenKind.STR:
                        row.append(String(self.advance()))
                    elif self.cur_tok.kind == TokenKind.NUM or (
                        self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("+", "-", "=")
                    ) or self.cur_tok.kind in (TokenKind.AT, TokenKind.BANG):
                        row.append(self._parse_param_spec(col, self.cur, attach_to_owner=False))
                    else:
                        s, _ = self._read_string_token()
                        row.append(s)
            rows.append(row)
        self.cur.attrs.setdefault(f"load_{'_'.join(headers)}", []).extend(rows)

    # ------------------------------------------------------------------
    # Control Flow: if / else if / else, for xdds / for strs, move_to
    # ------------------------------------------------------------------

    def _capture_braced_tokens(self) -> list[Token]:
        """Consume `{ ... }` and return inner tokens + synthetic EOF."""
        tokens = self.tokens
        open_tok = tokens[self.pos]
        if open_tok.kind != TokenKind.LBRACE:
            raise self._err("Expected '{'")
        pos = self.pos + 1
        start = pos
        depth = 1
        n_tok = len(tokens)
        while pos < n_tok and depth > 0:
            tk_kind = tokens[pos].kind
            if tk_kind == TokenKind.EOF:
                break
            if tk_kind == TokenKind.LBRACE:
                depth += 1
            elif tk_kind == TokenKind.RBRACE:
                depth -= 1
            pos += 1
        if depth != 0:
            raise self._err("Unterminated '{' block", open_tok)
        self.pos = pos
        inner = tokens[start : pos - 1]
        last_end = inner[-1].end if inner else open_tok.end
        eof = Token(TokenKind.EOF, "", last_end, last_end, open_tok.line, open_tok.col, open_tok.origin)
        inner.append(eof)
        return inner

    def _skip_braced_block(self) -> None:
        self._capture_braced_tokens()

    def _replay_tokens(self, sub_tokens: list[Token]) -> None:
        saved_tokens = self.tokens
        saved_pos = self.pos
        self.tokens = sub_tokens
        self.pos = 0
        try:
            while self.cur_tok.kind != TokenKind.EOF:
                self._parse_statement()
        finally:
            self.tokens = saved_tokens
            self.pos = saved_pos

    def _eval_load_time_cond(self, cond_expr: ExprNode) -> bool:
        doc = InpDocument(self.root, self.params, self.functions, self.source_text, self.source_name)
        cond_expr = doc.resolve_bang_expr(cond_expr, self.cur)
        ctx = doc.make_eval_context(scope_node=self.cur)
        val = cond_expr.eval(ctx)
        if isinstance(val, str):
            return len(val) > 0
        return float(val) != 0.0

    def _parse_if(self) -> None:
        if_tok = self.advance()  # consume 'if'
        ep = self._make_expr_parser()
        cond_expr = ep.parse_expr()
        self.pos = ep.pos
        self._validate_val_change(cond_expr, if_tok, allow_val=False, allow_change=False)
        if self.cur_tok.kind != TokenKind.LBRACE:
            raise self._err("Expected '{' after 'if' condition")

        taken = self._eval_load_time_cond(cond_expr)
        body_tokens = self._capture_braced_tokens()
        if taken:
            self._replay_tokens(body_tokens)

        while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "else":
            self.advance()
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "if":
                elif_tok = self.advance()
                ep2 = self._make_expr_parser()
                cond2 = ep2.parse_expr()
                self.pos = ep2.pos
                self._validate_val_change(cond2, elif_tok, allow_val=False, allow_change=False)
                if self.cur_tok.kind != TokenKind.LBRACE:
                    raise self._err("Expected '{' after 'else if' condition")
                branch_tokens = self._capture_braced_tokens()
                if not taken and self._eval_load_time_cond(cond2):
                    taken = True
                    self._replay_tokens(branch_tokens)
            elif self.cur_tok.kind == TokenKind.LBRACE:
                else_tokens = self._capture_braced_tokens()
                if not taken:
                    taken = True
                    self._replay_tokens(else_tokens)
                break
            else:
                raise self._err("Expecting if or { after else")

    def _parse_for(self) -> None:
        for_tok = self.advance()  # consume 'for'
        if self.cur_tok.kind != TokenKind.IDENT or self.cur_tok.lexeme not in ("xdds", "strs"):
            raise self._err("Expected 'xdds' or 'strs' after 'for'", self.cur_tok)
        target = self.advance().lexeme

        idx_start: int | None = None
        idx_end: int | None = None
        if target == "strs" and self.cur_tok.kind == TokenKind.NUM:
            idx_start = int(self._read_signed_number("start index in 'for strs'")[0])
            if self.cur_tok.kind != TokenKind.IDENT or self.cur_tok.lexeme != "to":
                raise self._err("Expected 'to' in 'for strs m to n'")
            self.advance()
            idx_end = int(self._read_signed_number("end index in 'for strs'")[0])

        if self.cur_tok.kind != TokenKind.LBRACE:
            raise self._err(f"Expected '{{' after 'for {target}'", for_tok)
        body_tokens = self._capture_braced_tokens()

        saved_cur = self.cur
        if target == "xdds":
            targets = [c for c in self.root.children if isinstance(c, (XddNode, XddScrNode))]
            if not targets and "yobs_eqn" in self.root.attrs:
                targets = [self.root]
            for xnode in targets:
                self.cur = xnode
                self._replay_tokens(body_tokens)
            self.cur = saved_cur
            return

        # `for strs`: iterate phases inside active xdd (or top if no xdd)
        xdd = self._enclosing_xdd()
        parent = xdd if xdd is not None else self.root
        phases = [
            c for c in parent.children
            if isinstance(c, (StrNode, HklIsNode, DIsNode, XoIsNode))
        ]
        if idx_start is not None and idx_end is not None:
            lo = max(1, idx_start) - 1
            hi = max(0, idx_end)
            phases = phases[lo:hi]
        for pnode in phases:
            self.cur = pnode
            self._replay_tokens(body_tokens)
        self.cur = saved_cur

    def _parse_move_to(self) -> None:
        self.advance()  # consume 'move_to'
        target, ttok = self._read_string_token()

        # 1. Parameter attribute attachment? (e.g. `move_to a min 3 max 10` or `move_to u11 min 0`)
        if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in PARAM_ATTR_KEYWORDS:
            pdef: ParamDef | None = None
            if target in self.cur.node_params:
                pdef = self.cur.node_params[target]
            else:
                # Check recent child (e.g. `site` inside `str`)
                for ch in reversed(self.cur.children):
                    if target in ch.node_params:
                        pdef = ch.node_params[target]
                        break
                    if isinstance(ch, SiteNode) and target in ch.adps:
                        pdef = ch.adps[target]
                        break
            if pdef is None:
                pdef = self.params.lookup(target, self._scope_node_for_local())
            if pdef is None:
                raise self._err(f"Misplaced parameter attribute at object type {target!r}: target not found", ttok)
            self._parse_param_attrs(pdef)
            return

        # 2. Container cursor movement (`move_to xdd`, `move_to str`, `move_to site`, `move_to top`, etc.)
        if target == "top":
            self.cur = self.root
            return
        # Search upward first, then most recent descendant of root matching node_type/name
        cur: AstNode | None = self.cur
        while cur is not None:
            if cur.node_type == target or cur.name == target:
                self.cur = cur
                return
            cur = cur.parent
        matches = [n for n in self.root.iter_subtree() if n.node_type == target or n.name == target]
        if matches:
            self.cur = matches[-1]
            return
        raise self._err(f"move_to target {target!r} not found", ttok)

    def _parse_existing_prm(self) -> None:
        tok = self.advance()  # consume 'existing_prm'
        if self.cur_tok.kind == TokenKind.PERCENT:
            pname, ntok = self._eval_percent_concat()
        elif self.cur_tok.kind == TokenKind.IDENT:
            ntok = self.advance()
            pname = ntok.lexeme
        else:
            raise self._err("Expected parameter name after 'existing_prm'")

        pdef = self.params.lookup(pname, self._scope_node_for_local())
        if pdef is None:
            raise self._err(f"Error at existing_prm '{pname}': parameter not there", ntok)

        if self.cur_tok.kind != TokenKind.OP or self.cur_tok.lexeme not in ("=", "+=", "-=", "*=", "/=", "^=", ":="):
            raise self._err(f"Invalid equation operator {self.cur_tok.lexeme!r} in existing_prm", self.cur_tok)
        op_tok = self.advance()
        op = "=" if op_tok.lexeme == ":=" else op_tok.lexeme
        sf, sl = self._tok_loc(tok, self.source_name)
        rhs, _ = self._parse_expr_or_block_eq(require_semi=True)

        target_scope = pdef.owner_node or pdef.scope_node
        bound_rhs: ExprNode = (
            ScopedExprNode(rhs, scope_node=self.cur, source_file=sf, source_line=sl)
            if self.cur is not target_scope
            else rhs
        )

        if op == "=":
            pdef.expr = bound_rhs
            pdef.is_equation = True
            pdef.is_fixed = True
            pdef.is_refined = False
        else:
            base_expr: ExprNode = pdef.expr if pdef.expr is not None else LiteralNode(pdef.initial_value, sf, sl)
            bin_op = op[0]  # +, -, *, /, ^
            pdef.expr = BinaryOpNode(bin_op, base_expr, bound_rhs, sf, sl)
            pdef.is_equation = True
            pdef.is_fixed = True
            pdef.is_refined = False

    # ------------------------------------------------------------------
    # Statement Dispatcher
    # ------------------------------------------------------------------

    def _parse_statement(self) -> None:
        t = self.tokens[self.pos]
        tkind = t.kind

        if tkind == TokenKind.SEMI:
            self.pos += 1
            return

        if tkind == TokenKind.LBRACE:
            raise self._err("{ { } unknown or misplaced keyword.", t)
        if tkind == TokenKind.RBRACE:
            raise self._err("Unexpected '}'", t)

        if tkind != TokenKind.IDENT:
            raise self._err(f"Unexpected token {t.lexeme!r} in .inp statement", t)

        sf, sl = (t.origin.source_file, t.origin.source_line) if t.origin is not None else (self.source_name, t.line)
        kw = t.lexeme

        if kw not in ("out_record", "out_fmt", "out_fmt_err", "out_eqn", "if", "else", "for"):
            self._active_out_record = None

        # 1. Functions: `[noinline] fn ...`
        if kw in ("fn", "noinline"):
            ep = self._make_expr_parser()
            ufn = ep.parse_fn_decl(is_nested=False)
            self.pos = ep.pos
            self._validate_val_change(
                ufn.body,
                t,
                allow_val=False,
                allow_change=False,
                bound_params=frozenset(ufn.params),
            )
            if ufn.name in self.functions:
                raise self._err(f"Function {ufn.name!r} is already defined", t)
            self.functions[ufn.name] = ufn
            return

        # 2. Control flow (executes in active scope)
        if kw == "if":
            self._parse_if()
            return
        if kw == "for":
            self._parse_for()
            return
        if kw == "move_to":
            self._parse_move_to()
            return
        if kw == "existing_prm":
            self._parse_existing_prm()
            return
        if kw == "load":
            self._parse_load()
            return

        # 3. `inp_text name { ... }` and `inp_text_insert name`
        if kw == "inp_text":
            self.advance()
            name, _ = self._read_string_token()
            if self.cur_tok.kind != TokenKind.LBRACE:
                raise self._err("Expected '{' after inp_text name")
            open_b = self.tokens[self.pos]
            inner_toks = self._capture_braced_tokens()
            close_b = self.tokens[self.pos - 1]
            self.inp_texts[name] = self.source_text[open_b.end : close_b.start]
            dnode = DirectiveNode(keyword="inp_text", args=[name, self.inp_texts[name]], source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            return
        if kw == "inp_text_insert":
            self.advance()
            name, ntok = self._read_string_token()
            if name not in self.inp_texts:
                raise self._err(f"Unknown inp_text block {name!r}", ntok)
            sub_toks, _ = tokenize_inp(self.inp_texts[name], source_name=f"inp_text:{name}")
            self._replay_tokens(sub_toks)
            return

        # 4. Opaque braced blocks (`system_before_save_OUT`, `system_after_save_OUT`, `user_y`, `generate_stack_sequences`, `match_transition_matrix_stats`)
        if kw in ("system_before_save_OUT", "system_after_save_OUT"):
            self._ascend_to_level(0)
            self.advance()
            if self.cur_tok.kind != TokenKind.LBRACE:
                raise self._err(f"Expected '{{' after {kw}")
            open_b = self.tokens[self.pos]
            self._skip_braced_block()
            close_b = self.tokens[self.pos - 1]
            cmd_text = self.source_text[open_b.end : close_b.start].strip()
            self.cur.add_child(DirectiveNode(keyword=kw, args=[cmd_text], source_file=sf, source_line=sl))
            return

        if kw == "user_y":
            self._close_subblocks_for_keyword(kw)
            self.advance()
            name, _ = self._read_string_token()
            if self.cur_tok.kind == TokenKind.LBRACE:
                open_b = self.tokens[self.pos]
                self._skip_braced_block()
                close_b = self.tokens[self.pos - 1]
                body_txt = self.source_text[open_b.end : close_b.start].strip()
                self.cur.add_child(DirectiveNode(keyword="user_y", name=name, args=[body_txt], source_file=sf, source_line=sl))
            else:
                file_s, _ = self._read_string_token()
                self.cur.add_child(DirectiveNode(keyword="user_y", name=name, args=[file_s], source_file=sf, source_line=sl))
            return

        if kw == "generate_stack_sequences":
            self._close_subblocks_for_keyword(kw)
            self.advance()
            if self.cur_tok.kind != TokenKind.LBRACE:
                raise self._err(f"Expected '{{' after {kw}")
            dnode = DirectiveNode(keyword=kw, source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            saved = self.cur
            self.cur = dnode
            body_toks = self._capture_braced_tokens()
            self._replay_tokens(body_toks)
            self.cur = saved
            return

        if kw == "match_transition_matrix_stats":
            self._close_subblocks_for_keyword(kw)
            self.advance()
            if self.cur_tok.kind == TokenKind.LBRACE:
                dnode = DirectiveNode(keyword=kw, source_file=sf, source_line=sl)
                self.cur.add_child(dnode)
                saved = self.cur
                self.cur = dnode
                open_b = self.tokens[self.pos]
                body_toks = self._capture_braced_tokens()
                close_b = self.tokens[self.pos - 1]
                has_kw = any(
                    bt.kind == TokenKind.IDENT and bt.lexeme in ALL_TOPAS_KEYWORDS
                    for bt in body_toks
                )
                if has_kw:
                    self._replay_tokens(body_toks)
                else:
                    dnode.attrs["raw_text"] = self.source_text[open_b.end : close_b.start]
                    saved_toks, saved_pos = self.tokens, self.pos
                    self.tokens = body_toks
                    self.pos = 0
                    try:
                        while self.cur_tok.kind != TokenKind.EOF:
                            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                                self.advance()
                                ex, _ = self._parse_expr_or_block_eq(require_semi=True, allow_val=False)
                                pid = self.params.alloc_id()
                                p_eq = self.params.register(
                                    ParamDef(
                                        id=pid,
                                        name=f"@match_stat_{pid}",
                                        keyword="match_stat",
                                        owner_node=dnode,
                                        scope_node=self._scope_node_for_local(),
                                        is_auto=True,
                                        is_anonymous=True,
                                        is_fixed=True,
                                        is_equation=True,
                                        expr=ex,
                                        source_file=sf,
                                        source_line=sl,
                                    )
                                )
                                dnode.args.append(p_eq)
                            else:
                                val, _, _, _ = self._read_signed_number("numeric entry in match_transition_matrix_stats")
                                dnode.args.append(float(val))
                    finally:
                        self.tokens, self.pos = saved_toks, saved_pos
                self.cur = saved
            elif (
                self.cur_tok.kind in (TokenKind.NUM, TokenKind.AT, TokenKind.BANG, TokenKind.PERCENT)
                or (self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("=", "+", "-"))
                or (self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS)
            ):
                p = self._parse_param_spec(kw, self.cur)
                self.cur.attrs[kw] = p
            else:
                self.cur.attrs[kw] = True
            return

        # 5. Parameters: `prm`, `local`, `prm_with_error`
        if kw in ("prm", "local", "prm_with_error"):
            self._close_subblocks_for_keyword(kw)
            self.advance()
            self._parse_param_spec(
                kw,
                self.cur,
                is_prm_decl=(kw in ("prm", "prm_with_error")),
                is_local_decl=(kw == "local"),
                has_error_param=(kw == "prm_with_error"),
            )
            return

        # 6. Level 1 containers: `xdd`, `xdd_scr`, `indexing`, `charge_flipping`
        if kw == "xdd":
            self._ascend_to_level(0)
            self.advance()
            xnode = XddNode(source_file=sf, source_line=sl)
            if self.cur_tok.kind == TokenKind.LBRACE:
                open_b = self.tokens[self.pos]
                self._skip_braced_block()
                close_b = self.tokens[self.pos - 1]
                xnode.inline_data = self.source_text[open_b.end : close_b.start]
            else:
                fpath, _ = self._read_string_token()
                xnode.file_path = fpath
                xnode.name = fpath
                if self.cur_tok.kind == TokenKind.LBRACE:
                    open_b = self.tokens[self.pos]
                    self._skip_braced_block()
                    close_b = self.tokens[self.pos - 1]
                    xnode.inline_data = self.source_text[open_b.end : close_b.start]
            self.root.add_child(xnode)
            self.cur = xnode
            return

        if kw == "xdd_scr":
            self._ascend_to_level(0)
            self.advance()
            self._reject_brace_after(t)
            fpath, _ = self._read_string_token()
            low = fpath.strip().lower()
            inferred_fmt: str | None = None
            if low.endswith(".hkl"):
                inferred_fmt = "shelx_hkl4"
            elif low.endswith(".scr"):
                inferred_fmt = "scr"
            elif low.endswith(".hkl-lam"):
                inferred_fmt = "hkl_lam"
            xnode_scr = XddScrNode(
                name=fpath,
                file_path=fpath,
                data_format=inferred_fmt,
                source_file=sf,
                source_line=sl,
            )
            if inferred_fmt is not None:
                xnode_scr.attrs["data_format"] = inferred_fmt
            self.root.add_child(xnode_scr)
            self.cur = xnode_scr
            return

        if kw == "indexing":
            self._ascend_to_level(0)
            self.advance()
            self._reject_brace_after(t)
            inode = IndexingNode(source_file=sf, source_line=sl)
            self.root.add_child(inode)
            self.cur = inode
            return

        if kw == "charge_flipping":
            self._ascend_to_level(0)
            self.advance()
            self._reject_brace_after(t)
            cnode = ChargeFlippingNode(source_file=sf, source_line=sl)
            self.root.add_child(cnode)
            self.cur = cnode
            return

        # 7. Level 2 containers: `str`, `dummy_str`, `hkl_Is`, `d_Is`, `xo_Is`, `fit_obj`
        if kw in ("str", "dummy_str"):
            self._ascend_to_level(1)
            self.advance()
            self._reject_brace_after(t)
            snode = StrNode(is_dummy=(kw == "dummy_str"), source_file=sf, source_line=sl)
            self.cur.add_child(snode)
            self.cur = snode
            return

        if kw == "hkl_Is":
            self._ascend_to_level(1)
            self.advance()
            self._reject_brace_after(t)
            hnode = HklIsNode(source_file=sf, source_line=sl)
            self.cur.add_child(hnode)
            self.cur = hnode
            return

        if kw == "d_Is":
            self._ascend_to_level(1)
            self.advance()
            self._reject_brace_after(t)
            dnode = DIsNode(source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            self.cur = dnode
            return

        if kw == "xo_Is":
            self._ascend_to_level(1)
            self.advance()
            self._reject_brace_after(t)
            xnode_o = XoIsNode(source_file=sf, source_line=sl)
            self.cur.add_child(xnode_o)
            self.cur = xnode_o
            return

        if kw == "fit_obj":
            self._ascend_to_level(1)
            self.advance()
            self._reject_brace_after(t)
            fnode = FitObjNode(source_file=sf, source_line=sl)
            p = self._parse_param_spec("fit_obj", fnode, allow_named=True, attach_to_owner=True)
            fnode.eqn = p.expr if p.expr is not None else LiteralNode(p.initial_value, sf, sl)
            if not p.is_anonymous and not p.is_auto:
                fnode.fit_obj_name = p.name
                fnode.name = p.name
            self.cur.add_child(fnode)
            self.cur = fnode
            return

        # 8. Level 3/4 sub-blocks & specialized statements
        if kw == "site":
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            sname, _ = self._read_string_token()
            site = SiteNode(name=sname, site_name=sname, source_file=sf, source_line=sl)
            self.cur.add_child(site)
            self.cur = site
            return

        if kw == "rigid":
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            rnode = RigidNode(source_file=sf, source_line=sl)
            self.cur.add_child(rnode)
            self.cur = rnode
            return

        if kw == "lam":
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            lnode = LamNode(source_file=sf, source_line=sl)
            self.cur.add_child(lnode)
            self.cur = lnode
            return

        if kw == "peak_type":
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            pt_kind, _ = self._read_string_token()
            ptnode = PeakTypeNode(kind=pt_kind, name=pt_kind, source_file=sf, source_line=sl)
            self.cur.add_child(ptnode)
            self.cur = ptnode
            return

        if kw in ("axial_conv", "stacked_hats_conv", "modify_peak"):
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            cnode = ConvNode(conv_kind=kw, name=kw, source_file=sf, source_line=sl)
            self.cur.add_child(cnode)
            self.cur = cnode
            return

        if kw in ("ft_conv", "WPPM_ft_conv", "user_defined_convolution",
                  "pdf_convolute", "dp_convolute", "q_convolute", "nq_convolute"):
            self._ascend_to_level(2)
            self.advance()
            cnode = ConvNode(conv_kind=kw, name=kw, source_file=sf, source_line=sl)
            self._parse_param_spec(kw, cnode, allow_named=True)
            self.cur.add_child(cnode)
            self.cur = cnode
            return

        if kw == "pdf_generate":
            self._close_subblocks_for_keyword(kw)
            self.advance()
            dnode = DirectiveNode(keyword="pdf_generate", source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            if self.cur_tok.kind == TokenKind.LBRACE:
                saved = self.cur
                self.cur = dnode
                body_toks = self._capture_braced_tokens()
                self._replay_tokens(body_toks)
                self.cur = saved
            else:
                self.cur = dnode
            return

        if kw == "bkg":
            self._ascend_to_level(2)
            self.advance()
            bnode = BkgNode(source_file=sf, source_line=sl)
            self.cur.add_child(bnode)
            # Parse bkg list or equation
            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                p = self._parse_param_spec("bkg", bnode, attach_to_owner=False)
                bnode.coeffs.append(p)
            else:
                shared_auto = False
                if self.cur_tok.kind == TokenKind.AT:
                    self.advance()
                    shared_auto = True
                idx = 0
                while self.cur_tok.kind != TokenKind.EOF:
                    ct = self.cur_tok
                    if ct.kind == TokenKind.AT:
                        bnode.coeffs.append(self._parse_param_spec(f"bkg_{idx}", bnode, attach_to_owner=False))
                        idx += 1
                    elif ct.kind == TokenKind.NUM or (ct.kind == TokenKind.OP and ct.lexeme in ("+", "-")):
                        val, _, num_tok, vspan = self._read_signed_number("bkg coefficient")
                        p = ParamDef(
                            id=self.params.alloc_id(),
                            name=self.params.next_auto_name() if shared_auto else f"bkg_{idx}",
                            keyword=f"bkg_{idx}",
                            owner_node=bnode,
                            scope_node=self.root,
                            is_auto=shared_auto,
                            is_refined=shared_auto,
                            is_fixed=not shared_auto,
                            initial_value=val,
                            esd=num_tok.esd,
                            limit_tag=num_tok.limit_tag,
                            has_backtick=num_tok.has_backtick,
                            value_span=vspan,
                            source_file=sf,
                            source_line=sl,
                        )
                        self._parse_param_attrs(p)
                        self.params.register(p)
                        bnode.coeffs.append(p)
                        idx += 1
                    elif ct.kind == TokenKind.BANG or (
                        ct.kind == TokenKind.IDENT
                        and ct.lexeme not in ALL_TOPAS_KEYWORDS
                        and self.peek().kind in (TokenKind.NUM, TokenKind.OP)
                    ):
                        bnode.coeffs.append(self._parse_param_spec(f"bkg_{idx}", bnode, attach_to_owner=False))
                        idx += 1
                    else:
                        break
            return

        if kw in ("out", "xdd_out", "phase_out", "phase_out_X", "atom_out", "mag_atom_out"):
            self._ascend_to_level(2)
            self.advance()
            self._reject_brace_after(t)
            fpath, _ = self._read_string_token()
            onode = OutNode(out_kind=kw, file_path=fpath, name=fpath, source_file=sf, source_line=sl)
            while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ("append", "adps"):
                fl = self.advance().lexeme
                if fl == "append":
                    onode.append = True
                elif fl == "adps":
                    onode.adps = True
            self.cur.add_child(onode)
            self.cur = onode
            return

        if kw == "out_record":
            out_node = self._enclosing_out()
            if out_node is None:
                # Create synthetic OutNode on current scope if Out_String / Out used standalone
                out_node = OutNode(out_kind="out", file_path="", source_file=sf, source_line=sl)
                self.cur.add_child(out_node)
            self.advance()
            self._reject_brace_after(t)
            rec = OutRecordNode(source_file=sf, source_line=sl)
            out_node.records.append(rec)
            out_node.add_child(rec)
            self._active_out_record = rec
            return

        if kw in ("out_fmt", "out_fmt_err"):
            rec = self._active_out_record or (self.cur if isinstance(self.cur, OutRecordNode) else None)
            self.advance()
            if self.cur_tok.kind != TokenKind.STR:
                raise self._err(f"Expected string literal after {kw}")
            fmt = String(self.advance())
            if rec is not None:
                rec.items.append((kw, fmt))
            else:
                self.cur.attrs[kw] = fmt
            return

        if kw == "out_eqn":
            rec = self._active_out_record or (self.cur if isinstance(self.cur, OutRecordNode) else None)
            self.advance()
            p = self._parse_param_spec("out_eqn", self.cur, attach_to_owner=False)
            if rec is not None:
                rec.items.append(("out_eqn", p))
            else:
                self.cur.attrs["out_eqn"] = p
            return

        if kw in _XDD_KEYWORDS_CLOSING_FIT_OBJ and isinstance(self.cur, FitObjNode):
            assert self.cur.parent is not None
            self.cur = self.cur.parent

        # 9. Close L3/L4 subblocks if incoming keyword is not a child of current subblock
        self._close_subblocks_for_keyword(kw)

        # 10. Special keyword handlers
        if kw in ("restraint", "penalty"):
            self.advance()
            rnode = RestraintNode(kind=kw, source_file=sf, source_line=sl)
            p = self._parse_param_spec(kw, rnode, allow_named=True, attach_to_owner=True)
            rnode.eqn = p.expr if p.expr is not None else LiteralNode(p.initial_value, sf, sl)
            if not p.is_anonymous and not p.is_auto:
                rnode.name = p.name
            self.cur.add_child(rnode)
            return
        if kw in ("r_wp", "r_p", "r_exp", "gof"):
            self.advance()
            val, _, _, span = self._read_signed_number(kw)
            xdd_node = self._enclosing_xdd()
            if xdd_node is not None:
                xdd_node.r_factor_spans[kw] = span
            else:
                setattr(self.root, kw, val)
                self.r_factor_spans[kw] = span
            self.cur.attrs[kw] = val
            return

        if kw in ("min_X", "max_X"):
            self.advance()
            op = "="
            has_op = False
            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("<=", ">=", "<", ">", "="):
                op = self.advance().lexeme
                has_op = True
            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                self.advance()
                has_op = True
            if has_op:
                expr, _ = self._parse_expr_or_block_eq(require_semi=True)
            else:
                val, _, _, _ = self._read_signed_number(kw)
                expr = LiteralNode(val, sf, sl)
            if isinstance(self.cur, FitObjNode):
                if kw == "min_X":
                    self.cur.min_x_op = op
                    self.cur.min_x_expr = expr
                else:
                    self.cur.max_x_op = op
                    self.cur.max_x_expr = expr
            self.cur.attrs[kw] = (op, expr)
            return

        if kw == "range":
            self.advance()
            rval = int(self._read_signed_number("range")[0])
            if isinstance(self.cur, XddNode):
                self.cur.range_idx = rval
            self.cur.attrs["range"] = rval
            return

        if kw == "space_group":
            self.advance()
            sg, _ = self._read_string_token()
            if hasattr(self.cur, "space_group"):
                setattr(self.cur, "space_group", sg)
            self.cur.attrs["space_group"] = sg
            return

        if kw == "mag_space_group":
            self.advance()
            msg, _ = self._read_string_token()
            if hasattr(self.cur, "mag_space_group"):
                setattr(self.cur, "mag_space_group", msg)
            self.cur.attrs["mag_space_group"] = msg
            return

        if kw == "phase_name":
            self.advance()
            pn, _ = self._read_string_token()
            if hasattr(self.cur, "phase_name"):
                setattr(self.cur, "phase_name", pn)
            self.cur.attrs["phase_name"] = pn
            return

        if kw == "occ":
            self.advance()
            species, _ = self._read_string_token()
            p = self._parse_param_spec("occ", self.cur)
            if isinstance(self.cur, SiteNode):
                self.cur.occupancies.append((species, p))
            return

        if kw == "exclude":
            self.advance()
            lo = self._parse_param_spec("exclude_lo", self.cur, allow_named=False, attach_to_owner=False)
            hi = self._parse_param_spec("exclude_hi", self.cur, allow_named=False, attach_to_owner=False)
            self.cur.attrs.setdefault("exclude", []).append((lo, hi))
            return

        if kw == "xo":
            self.advance()
            pos_p = self._parse_param_spec("xo", self.cur, attach_to_owner=False)
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "I":
                self.advance()
                int_p = self._parse_param_spec("I", self.cur, attach_to_owner=False)
                self.cur.attrs.setdefault("xo_peaks", []).append((pos_p, int_p))
            else:
                pending_i = self.cur.attrs.pop("_pending_peak_I", None)
                self.cur.attrs.setdefault("xo_peaks", []).append((pos_p, pending_i))
            return

        if kw == "d":
            self.advance()
            d_p = self._parse_param_spec("d", self.cur, attach_to_owner=False)
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "I":
                self.advance()
                int_p = self._parse_param_spec("I", self.cur, attach_to_owner=False)
                self.cur.attrs.setdefault("d_peaks", []).append((d_p, int_p))
            else:
                pending_i = self.cur.attrs.pop("_pending_peak_I", None)
                self.cur.attrs.setdefault("d_peaks", []).append((d_p, pending_i))
            return

        if kw == "hkl_m_d_th2":
            self.advance()
            nums = [self._read_signed_number("hkl_m_d_th2")[0] for _ in range(6)]
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "I":
                self.advance()
            i_p = self._parse_param_spec("I", self.cur, attach_to_owner=False)
            self.cur.attrs.setdefault("hkl_m_d_th2", []).append({
                "h": int(nums[0]), "k": int(nums[1]), "l": int(nums[2]),
                "m": int(nums[3]), "d": nums[4], "th2": nums[5], "I": i_p,
            })
            return

        if kw == "hkl_Re_Im":
            self.advance()
            nums = [self._read_signed_number("hkl_Re_Im")[0] for _ in range(5)]
            self.cur.attrs.setdefault("hkl_Re_Im", []).append(nums)
            return

        if kw == "yobs_eqn":
            self.advance()
            enc_xdd = self._enclosing_xdd()
            if enc_xdd is not None and not enc_xdd.attrs.get("_from_yobs_eqn"):
                target_node: AstNode = self.cur
            else:
                self._ascend_to_level(0)
                if not self._top_yobs_split_active and "yobs_eqn" not in self.root.attrs:
                    self._top_yobs_snapshot = (
                        len(self.root.children),
                        set(self.root.attrs.keys()),
                        set(self.root.node_params.keys()),
                        set(self.r_factor_spans.keys()),
                        sf,
                        sl,
                    )
                    target_node = self.root
                else:
                    if not self._top_yobs_split_active:
                        self._promote_top_yobs_to_xdd()
                        self._top_yobs_split_active = True
                    xdd_new = XddNode(source_file=sf, source_line=sl)
                    xdd_new.attrs["_from_yobs_eqn"] = True
                    self.root.add_child(xdd_new)
                    self.cur = xdd_new
                    target_node = xdd_new

            # `yobs_eqn = expr;` OR `yobs_eqn [!]<name_or_filename> [= expr; | filename]`
            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                p = self._parse_param_spec("yobs_eqn", target_node, allow_named=True)
                target_node.attrs["yobs_eqn"] = p
                return
            y_fixed = False
            if self.cur_tok.kind == TokenKind.BANG:
                y_fixed = True
                self.advance()
            y_name, _ = self._read_string_token()
            if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                p = self._parse_param_spec(
                    "yobs_eqn",
                    target_node,
                    allow_named=True,
                    force_fixed=y_fixed,
                    override_name=y_name,
                )
            elif self.cur_tok.kind in (TokenKind.NUM, TokenKind.AT, TokenKind.BANG) or (
                self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("+", "-")
            ):
                p = self._parse_param_spec(
                    "yobs_eqn",
                    target_node,
                    force_fixed=y_fixed,
                    override_name=y_name,
                )
            else:
                src_file, _ = self._read_string_token()
                p = ParamDef(
                    id=self.params.alloc_id(),
                    name=y_name,
                    keyword="yobs_eqn",
                    owner_node=target_node,
                    scope_node=self.root,
                    is_fixed=y_fixed,
                    is_bang_fixed=y_fixed,
                    source_file=sf,
                    source_line=sl,
                )
                target_node.attrs["yobs_eqn_file"] = src_file
            target_node.attrs["yobs_eqn"] = p
            return

        if kw == "xdd_sum":
            self.advance()
            # `xdd_sum !N !E`
            n_tok = self._read_string_token()[0]
            e_p = self._parse_param_spec("xdd_sum", self.cur, attach_to_owner=False)
            self.cur.attrs.setdefault("xdd_sum", []).append((n_tok, e_p))
            return

        if kw in ("element_weight_percent", "element_weight_percent_known"):
            self.advance()
            atom, _ = self._read_string_token()
            if kw == "element_weight_percent":
                # `$atom . $Name #`
                if self.cur_tok.kind == TokenKind.DOT:
                    self.advance()
                target_name, _ = self._read_string_token()
                val_p = self._parse_param_spec(kw, self.cur, attach_to_owner=False)
                self.cur.attrs.setdefault(kw, []).append((atom, target_name, val_p))
            else:
                val_p = self._parse_param_spec(kw, self.cur, attach_to_owner=False)
                self.cur.attrs.setdefault(kw, []).append((atom, val_p))
            return

        if kw in ("index_d", "index_th2"):
            self.advance()
            val = self._read_signed_number(kw)[0]
            entry: dict[str, Any] = {kw: val}
            while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ("index_I", "good"):
                if self.cur_tok.lexeme == "index_I":
                    self.advance()
                    entry["index_I"] = self._read_signed_number("index_I")[0]
                elif self.cur_tok.lexeme == "good":
                    self.advance()
                    entry["good"] = True
            self.cur.attrs.setdefault("index_peaks", []).append(entry)
            return

        if kw == "march_dollase":
            self.advance()
            md_fixed = False
            if self.cur_tok.kind == TokenKind.BANG:
                md_fixed = True
                self.advance()
            md_name, _ = self._read_string_token()
            h = self._read_signed_number("h")[0]
            k = self._read_signed_number("k")[0]
            l = self._read_signed_number("l")[0]
            p = self._parse_param_spec(md_name, self.cur, force_fixed=md_fixed, attach_to_owner=True)
            if not md_fixed and not p.is_anonymous and not p.is_auto:
                pass
            # Also register md_name as a named param in ParamTable so `scale_pks = md_name;` resolves!
            if md_name and md_name != p.name:
                alias = ParamDef(
                    id=self.params.alloc_id(),
                    name=md_name,
                    keyword="march_dollase",
                    owner_node=self.cur,
                    scope_node=self.root,
                    is_fixed=md_fixed or p.is_fixed,
                    is_bang_fixed=md_fixed or p.is_bang_fixed,
                    is_refined=p.is_refined,
                    is_equation=p.is_equation,
                    initial_value=p.initial_value,
                    expr=p.expr,
                    source_file=sf,
                    source_line=sl,
                )
                self.params.register(alias)
                self.cur.node_params[md_name] = alias
            dnode = DirectiveNode(keyword="march_dollase", name=md_name, args=[md_name, h, k, l, p], source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            return

        if kw == "spherical_harmonics_hkl":
            self.advance()
            sh_fixed = False
            if self.cur_tok.kind == TokenKind.BANG:
                sh_fixed = True
                self.advance()
            sh_name, _ = self._read_string_token()
            dnode = DirectiveNode(keyword="spherical_harmonics_hkl", name=sh_name, attrs={"fixed": sh_fixed}, source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            self.cur = dnode
            return

        if kw == "sh_Cij_prm":
            self.advance()
            cij_name, _ = self._read_string_token()
            p = self._parse_param_spec("sh_Cij_prm", self.cur, attach_to_owner=False)
            self.cur.attrs.setdefault("sh_Cij_prm", []).append((cij_name, p))
            return

        if kw in ("sites_distance", "sites_angle", "sites_flatten", "sites_geometry", "atomic_interaction", "ai_anti_bump", "box_interaction", "grs_interaction"):
            self._ascend_to_level(2)
            self.advance()
            rnode = RestraintNode(kind=kw, source_file=sf, source_line=sl)
            if kw in ("sites_distance", "sites_angle", "sites_flatten", "sites_geometry"):
                if self.cur_tok.kind == TokenKind.BANG:
                    self.advance()
                rname, _ = self._read_string_token()
                rnode.name = rname
            elif kw in ("atomic_interaction", "ai_anti_bump"):
                if self.cur_tok.kind == TokenKind.BANG:
                    self.advance()
                rname, _ = self._read_string_token()
                rnode.name = rname
                if kw == "atomic_interaction":
                    p = self._parse_param_spec("atomic_interaction", rnode)
                    rnode.eqn = p.expr if p.expr is not None else LiteralNode(p.initial_value, sf, sl)
            elif kw == "box_interaction":
                while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ("from_N", "to_N"):
                    opt_kw = self.advance().lexeme
                    rnode.attrs[opt_kw] = self._parse_param_spec(opt_kw, rnode, attach_to_owner=False)
                s1, _ = self._read_string_token()
                s2, _ = self._read_string_token()
                if self.cur_tok.kind == TokenKind.BANG:
                    self.advance()
                cname, _ = self._read_string_token()
                rnode.name = cname
                rnode.attrs["sites"] = (s1, s2)
                if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                    p = self._parse_param_spec(cname, rnode, attach_to_owner=True, override_name=cname)
                    rnode.eqn = p.expr
            elif kw == "grs_interaction":
                while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in (
                    "qi", "qj", "no_self_interaction", "ai_no_self_inter", "from_N", "to_N"
                ):
                    opt_kw = self.advance().lexeme
                    if opt_kw in ("no_self_interaction", "ai_no_self_inter"):
                        rnode.attrs["no_self_interaction"] = True
                    else:
                        rnode.attrs[opt_kw] = self._parse_param_spec(opt_kw, rnode, attach_to_owner=False)
                s1, _ = self._read_string_token()
                s2, _ = self._read_string_token()
                while self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in (
                    "qi", "qj", "no_self_interaction", "ai_no_self_inter", "from_N", "to_N"
                ):
                    opt_kw = self.advance().lexeme
                    if opt_kw in ("no_self_interaction", "ai_no_self_inter"):
                        rnode.attrs["no_self_interaction"] = True
                    else:
                        rnode.attrs[opt_kw] = self._parse_param_spec(opt_kw, rnode, attach_to_owner=False)
                if self.cur_tok.kind == TokenKind.BANG:
                    self.advance()
                cname, _ = self._read_string_token()
                rnode.name = cname
                rnode.attrs["sites"] = (s1, s2)
                if self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme == "=":
                    p = self._parse_param_spec(cname, rnode, attach_to_owner=True, override_name=cname)
                    rnode.eqn = p.expr
            self.cur.add_child(rnode)
            self.cur = rnode
            return

        if kw in ("point_for_site", "rotate", "translate"):
            rigid_node = self.cur if isinstance(self.cur, RigidNode) else None
            self.advance()
            args: list[Any] = []
            if kw == "point_for_site":
                sname, _ = self._read_string_token()
                args.append(sname)
            elif kw == "rotate":
                p = self._parse_param_spec("rotate", self.cur, attach_to_owner=False)
                args.append(p)
            dnode = DirectiveNode(keyword=kw, args=args, source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            if rigid_node is not None:
                if kw == "point_for_site":
                    rigid_node.points.append(dnode)
                else:
                    rigid_node.ops.append(dnode)
            self.cur = dnode
            return

        if kw == "z_matrix":
            rigid_node = self.cur if isinstance(self.cur, RigidNode) else None
            self.advance()
            row_line = t.line
            atom_name, _ = self._read_string_token()
            args = [atom_name]
            pair_idx = 0
            while self.cur_tok.kind not in (TokenKind.EOF, TokenKind.RBRACE) and self.cur_tok.line == row_line:
                ref_atom, _ = self._read_string_token()
                p = self._parse_param_spec("z_matrix", self.cur, attach_to_owner=False)
                p.default_min, p.default_max = get_default_bounds(
                    "z_matrix_radius" if pair_idx == 0 else "z_matrix_angle"
                )
                args.append((ref_atom, p))
                pair_idx += 1
                row_line = self.tokens[self.pos - 1].line
            dnode = DirectiveNode(keyword="z_matrix", args=args, source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            if rigid_node is not None:
                rigid_node.z_matrix.append(dnode)
            return

        if kw == "out_dependences":
            self.advance()
            tag, _ = self._read_string_token()
            if self.last_param is not None:
                self.last_param.dependences_tag = tag
            self.cur.add_child(DirectiveNode(keyword="out_dependences", args=[tag], source_file=sf, source_line=sl))
            return

        if kw == "out_dependences_for":
            self.advance()
            tag, _ = self._read_string_token()
            obj, _ = self._read_string_token()
            self.cur.add_child(DirectiveNode(keyword="out_dependences_for", args=[tag, obj], source_file=sf, source_line=sl))
            return

        if kw == "layer" and isinstance(self.cur, SiteNode):
            self.advance()
            lname, _ = self._read_string_token()
            self.cur.layer = lname
            self.cur.attrs["layer"] = lname
            return

        if kw == "generate_these":
            self.advance()
            if (
                self.cur_tok.line == t.line
                and self.cur_tok.kind not in (TokenKind.EOF, TokenKind.LBRACE, TokenKind.RBRACE, TokenKind.SEMI)
                and not (self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ALL_TOPAS_KEYWORDS)
            ):
                if self.cur_tok.kind == TokenKind.STR:
                    pat, _ = self._read_string_token()
                    self.cur.attrs["generate_these"] = pat
                else:
                    parts: list[str] = []
                    prev_end: int | None = None
                    while (
                        self.cur_tok.line == t.line
                        and self.cur_tok.kind not in (TokenKind.EOF, TokenKind.LBRACE, TokenKind.RBRACE, TokenKind.SEMI)
                        and not (self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ALL_TOPAS_KEYWORDS)
                    ):
                        tok_p = self.advance()
                        if prev_end is not None and tok_p.start > prev_end:
                            parts.append(" ")
                        parts.append(tok_p.lexeme)
                        prev_end = tok_p.end
                    self.cur.attrs["generate_these"] = "".join(parts) if parts else True
            else:
                self.cur.attrs["generate_these"] = True
            return

        if kw in ("phase_penalties", "pick_atoms", "pdf_for_pairs", "layer", "stack",
                  "out_A_matrix", "approximate_A", "bootstrap_errors", "temperature",
                  "out_prm_vals_per_iteration", "out_prm_vals_on_convergence"):
            self._ascend_to_level(2 if kw not in ("approximate_A", "bootstrap_errors", "temperature", "out_prm_vals_per_iteration", "out_prm_vals_on_convergence") else 0)
            self.advance()
            dnode = DirectiveNode(keyword=kw, source_file=sf, source_line=sl)
            if kw in ("out_A_matrix", "out_prm_vals_per_iteration", "out_prm_vals_on_convergence"):
                s, _ = self._read_string_token()
                dnode.args.append(s)
                dnode.name = s
            elif kw == "phase_penalties":
                if self.cur_tok.kind not in (TokenKind.EOF, TokenKind.RBRACE):
                    if self.cur_tok.kind != TokenKind.IDENT or self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS:
                        flt, _ = self._read_string_token()
                        dnode.args.append(flt)
                        if self.cur_tok.kind == TokenKind.BANG:
                            self.advance()
                        if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS:
                            ntok_pp = self.advance()
                            pname = ntok_pp.lexeme
                            dnode.args.append(pname)
                            dnode.name = pname
                            self._validate_param_name(pname, ntok_pp)
                            pp_pdef = self.params.register(
                                ParamDef(
                                    id=self.params.alloc_id(),
                                    name=pname,
                                    keyword="phase_penalties",
                                    owner_node=dnode,
                                    scope_node=self._scope_node_for_local(),
                                    initial_value=0.0,
                                    is_fixed=True,
                                    source_file=sf,
                                    source_line=sl,
                                )
                            )
                            dnode.node_params[pname] = pp_pdef
            elif kw == "pick_atoms":
                if self.cur_tok.kind not in (TokenKind.EOF, TokenKind.RBRACE):
                    if self.cur_tok.kind != TokenKind.IDENT or self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS:
                        s, _ = self._read_string_token()
                        dnode.args.append(s)
                        dnode.name = s
            elif kw in ("bootstrap_errors", "temperature"):
                p = self._parse_param_spec(kw, dnode)
                dnode.args.append(p)
            elif kw == "pdf_for_pairs":
                s1, _ = self._read_string_token()
                s2, _ = self._read_string_token()
                dnode.args.extend([s1, s2])
            elif kw in ("layer", "stack"):
                s, _ = self._read_string_token()
                dnode.args.append(s)
                dnode.name = s
            self.cur.add_child(dnode)
            self.cur = dnode
            return

        if kw == "f0_f1_f11_atom":
            self._ascend_to_level(2)
            self.advance()
            asym, _ = self._read_string_token()
            dnode = DirectiveNode(keyword="f0_f1_f11_atom", name=asym, args=[asym], source_file=sf, source_line=sl)
            self.cur.add_child(dnode)
            self.cur = dnode
            return

        if kw == "transition":
            self._ascend_to_level(3)
            self.advance()
            tname, _ = self._read_string_token()
            dnode = DirectiveNode(keyword="transition", name=tname, args=[tname], source_file=sf, source_line=sl)
            if isinstance(self.cur, DirectiveNode) and self.cur.keyword == "generate_stack_sequences":
                self.cur.attrs["transition"] = tname
            self.cur.add_child(dnode)
            self.cur = dnode
            return

        if kw == "to":
            self._ascend_to_level(4)
            self.advance()
            if self.cur_tok.kind == TokenKind.NUM or (
                self.cur_tok.kind == TokenKind.OP
                and self.cur_tok.lexeme in ("+", "-")
            ):
                target_l: Any = self._read_signed_number("to target")[0]
                target_key = (
                    str(int(target_l))
                    if float(target_l).is_integer()
                    else str(target_l)
                )
            else:
                target_l, _ = self._read_string_token()
                target_key = str(target_l)
            to_node = DirectiveNode(
                keyword="to",
                name=target_key,
                args=[target_key],
                source_file=sf,
                source_line=sl,
            )
            prob = self._parse_param_spec("to_prob", to_node, attach_to_owner=True)
            to_node.args.append(prob)
            self.cur.add_child(to_node)
            gss_node = (
                self.cur.parent
                if isinstance(self.cur, DirectiveNode) and self.cur.keyword == "transition"
                else self.cur
            )
            if isinstance(gss_node, DirectiveNode) and gss_node.keyword == "generate_stack_sequences":
                gss_node.attrs.setdefault("transitions_to", []).append((target_l, prob))
            self.cur = to_node
            return

        if kw == "weighting":
            self.advance()
            p = self._parse_param_spec("weighting", self.cur)
            self.cur.attrs["weighting"] = p
            return

        if kw == "quick_refine":
            self.advance()
            p = self._parse_param_spec("quick_refine", self.cur)
            if self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme == "quick_refine_remove":
                self.advance()
                p2 = self._parse_param_spec("quick_refine_remove", self.cur)
                self.cur.attrs["quick_refine_remove"] = p2
            return

        if kw == "str_hkl_angle":
            self.advance()
            s, _ = self._read_string_token()
            p = self._parse_param_spec("str_hkl_angle", self.cur, attach_to_owner=False)
            self.cur.attrs.setdefault("str_hkl_angle", []).append((s, p))
            return

        if kw == "omit_hkls":
            self.advance()
            p = self._parse_param_spec("omit_hkls", self.cur)
            self.cur.attrs["omit_hkls"] = p
            return

        if kw == "macro":
            # Raw macro definition if parse_inp called without preprocess_inp
            raise self._err("Unexpanded 'macro' directive in Phase 2 input (run preprocess_inp first)", t)

        if kw == "occ_merge":
            self.advance()
            flt, _ = self._read_string_token()
            self.cur.attrs.setdefault("occ_merge", []).append(flt)
            return

        if kw in ("C_matrix_normalized", "C_matrix", "A_matrix", "A_matrix_normalized", "pdf_info"):
            self.advance()
            self.cur.attrs[kw] = True
            if self.cur_tok.kind == TokenKind.LBRACE:
                open_b = self.tokens[self.pos]
                self._skip_braced_block()
                close_b = self.tokens[self.pos - 1]
                self.cur.attrs[f"{kw}_data"] = self.source_text[open_b.end : close_b.start]
            return

        if kw in (
            "find_origin",
            "flip_regime_2",
            "flip_regime_3",
            "apply_exp_scale",
            "normalize_FCs",
            "correct_for_atomic_scattering_factors",
            "correct_for_temperature_factors",
            "no_f11",
            "remove_phase",
            "seed",
            "numerical_area",
            "del_approx",
            "aberration_range_change_allowed",
            "gr_to_fq",
            "pdf_single_unit_cell",
        ):
            self.advance()
            if self.cur_tok.kind in (TokenKind.NUM, TokenKind.AT, TokenKind.BANG) or (
                self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("=", "+", "-")
            ):
                p = self._parse_param_spec(kw, self.cur)
                self.cur.attrs[kw] = p
            else:
                self.cur.attrs[kw] = True
            return

        if kw == "hkl_I_d2Th_dL":
            self.advance()
            if self.cur_tok.kind == TokenKind.BANG:
                self.advance()
            name, _ = self._read_string_token()
            self.cur.attrs.setdefault("hkl_I_d2Th_dL", []).append(name)
            return

        if kw == "siv_s1_s2":
            self.advance()
            p1 = self._parse_param_spec("siv_s1", self.cur, attach_to_owner=False)
            p2 = None
            if (
                self.cur_tok.kind in (TokenKind.NUM, TokenKind.AT, TokenKind.BANG)
                or (self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("=", "+", "-"))
                or (
                    self.cur_tok.kind == TokenKind.IDENT
                    and self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS
                    and self.peek().kind in (TokenKind.NUM, TokenKind.OP, TokenKind.AT, TokenKind.BANG)
                )
            ):
                p2 = self._parse_param_spec("siv_s2", self.cur, attach_to_owner=False)
            self.cur.attrs["siv_s1_s2"] = (p1, p2) if p2 is not None else p1
            return

        if kw == "inter":
            self.advance()
            if (
                self.cur_tok.kind in (TokenKind.NUM, TokenKind.AT, TokenKind.BANG)
                or (self.cur_tok.kind == TokenKind.OP and self.cur_tok.lexeme in ("=", "+", "-"))
                or (
                    self.cur_tok.kind == TokenKind.IDENT
                    and self.cur_tok.lexeme not in ALL_TOPAS_KEYWORDS
                    and self.peek().kind in (TokenKind.NUM, TokenKind.OP, TokenKind.AT, TokenKind.BANG)
                )
            ):
                p = self._parse_param_spec("inter", self.cur, attach_to_owner=True)
                self.cur.attrs["inter"] = p
            else:
                self.cur.attrs["inter"] = True
            return

        if kw == "use_Fc":
            self.advance()
            if (
                self.cur_tok.line == t.line
                and self.cur_tok.kind not in (TokenKind.EOF, TokenKind.LBRACE, TokenKind.RBRACE, TokenKind.SEMI)
                and not (self.cur_tok.kind == TokenKind.IDENT and self.cur_tok.lexeme in ALL_TOPAS_KEYWORDS)
            ):
                fpath, _ = self._read_string_token()
                self.cur.attrs["use_Fc"] = fpath
            else:
                self.cur.attrs["use_Fc"] = True
            return

        if kw in ("SHELX_HKL4", "SCR"):
            self.advance()
            self.cur.attrs[kw] = True
            fmt = "shelx_hkl4" if kw == "SHELX_HKL4" else "scr"
            if isinstance(self.cur, XddScrNode):
                self.cur.data_format = fmt
            self.cur.attrs["data_format"] = fmt
            return

        # 11. Generic Flag / Single-Param / String-Arg keywords
        if kw in _FLAG_KEYWORDS:
            self.advance()
            if kw == "neutron_data" and hasattr(self.cur, "is_neutron"):
                setattr(self.cur, "is_neutron", True)
            if kw in ("xye_format", "gsas_format", "fullprof_format"):
                xenc = self._enclosing_xdd()
                if isinstance(xenc, XddNode):
                    xenc.data_format = kw
            target_flag_node = self.root if kw in _TOP_LEVEL_SOLVER_FLAG_KEYWORDS else self.cur
            target_flag_node.attrs[kw] = True
            if (
                kw == "adps"
                and isinstance(self.cur, SiteNode)
                and not self.cur.adps
                and self.cur_tok.lexeme not in ("u11", "u22", "u33", "u12", "u13", "u23")
            ):
                for ak in ("u11", "u22", "u33", "u12", "u13", "u23"):
                    init_u = 0.10 if ak in ("u11", "u22", "u33") else 0.02
                    dmin, dmax = get_default_bounds(ak)
                    pid = self.params.alloc_id()
                    self.cur.adps[ak] = self.params.register(
                        ParamDef(
                            id=pid,
                            name=f"@{ak}_{pid}",
                            keyword=ak,
                            owner_node=self.cur,
                            scope_node=self.cur,
                            is_auto=True,
                            is_refined=True,
                            initial_value=init_u,
                            default_min=dmin,
                            default_max=dmax,
                            source_file=sf,
                            source_line=sl,
                        )
                    )
            return

        if kw in _SINGLE_PARAM_KEYWORDS:
            self.advance()
            is_top_solver_kw = kw in _TOP_LEVEL_SOLVER_PARAM_KEYWORDS
            target_sp_node = self.root if is_top_solver_kw else self.cur
            p = self._parse_param_spec(
                kw,
                target_sp_node,
                attach_to_owner=not (
                    kw == "I" and isinstance(self.cur, (XoIsNode, DIsNode))
                ),
                force_fixed=(
                    kw
                    in (
                        "number_of_sequences",
                        "number_of_stacks_per_sequence",
                        "num_unique_vx_vy",
                        "layers_tol",
                        "n_avg",
                    )
                ),
                allow_val=(
                    kw
                    in (
                        "flip_equation",
                        "delete_observed_reflections",
                        "omit",
                        "insert",
                        "activate",
                        "modify_peak_eqn",
                        "user_defined_convolution",
                        "histogram_match_scale_fwhm",
                        "scale_density_below_threshold",
                    )
                ),
            )
            if kw == "I" and isinstance(self.cur, XoIsNode):
                xp = self.cur.attrs.get("xo_peaks")
                if isinstance(xp, list) and xp and xp[-1][1] is None:
                    xp[-1] = (xp[-1][0], p)
                else:
                    self.cur.attrs["_pending_peak_I"] = p
                return
            if kw == "I" and isinstance(self.cur, DIsNode):
                dp = self.cur.attrs.get("d_peaks")
                if isinstance(dp, list) and dp and dp[-1][1] is None:
                    dp[-1] = (dp[-1][0], p)
                else:
                    self.cur.attrs["_pending_peak_I"] = p
                return
            target_sp_node.attrs[kw] = p
            if is_top_solver_kw and self.cur is not self.root and kw in self.cur.attrs:
                self.cur.attrs.pop(kw, None)
            if kw == "index_x0":
                target_sp_node.attrs.setdefault("index_x0_list", []).append(p)
            return

        if kw in _STRING_ARG_KEYWORDS:
            self.advance()
            s, _ = self._read_string_token()
            self.cur.attrs[kw] = s
            if kw == "try_space_groups":
                self.cur.attrs.setdefault("try_space_groups_list", []).append(s)
            return

        # Unknown keyword or misplaced token
        raise self._err(f"Unknown or misplaced keyword {kw!r}", t)

    def parse(self) -> InpDocument:
        while self.cur_tok.kind != TokenKind.EOF:
            self._parse_statement()

        doc = InpDocument(
            root=self.root,
            params=self.params,
            functions=self.functions,
            source_text=self.source_text,
            source_name=self.source_name,
            line_map=self.line_map,
            inp_texts=self.inp_texts,
        )
        doc.r_factor_spans = self.r_factor_spans
        # Pass 2: Resolve `!ident` refs, cycle detection, and algebraic simplification/inlining
        doc.resolve_bang_idents()
        doc.validate_no_cycles()
        doc.simplify_all()
        return doc


def parse_inp(
    preprocessed: Any,
    source_name: str = "<inline>",
) -> InpDocument:
    """Parse a preprocessed or raw TOPAS `.inp` input into a typed `InpDocument` AST."""
    gc_was = gc.isenabled()
    if gc_was:
        gc.disable()
    try:
        tokens, norm_text = tokenize_inp(preprocessed, source_name=source_name)
        line_map: list[LineMapping] = []
        defines: dict[str, str] = {}
        pre_prms: dict[str, float | str] = {}
        if not isinstance(preprocessed, (str, bytes, Path)):
            line_map = list(getattr(preprocessed, "line_map", ()))
            defines = dict(getattr(preprocessed, "defines", {}))
            pre_prms = dict(getattr(preprocessed, "preprocessor_prms", {}))
            if getattr(preprocessed, "source_path", None) is not None:
                source_name = str(preprocessed.source_path)

        parser = _Parser(tokens, norm_text, source_name, line_map)
        doc = parser.parse()
        doc.preprocessor_defines = defines
        doc.preprocessor_prms = pre_prms
        return doc
    finally:
        if gc_was:
            gc.enable()


__all__ = [
    "ALL_TOPAS_KEYWORDS",
    "PARAM_ATTR_KEYWORDS",
    "parse_inp",
]
