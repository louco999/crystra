# Crystra Advanced Modalities Reference

Load this skill whenever the user works beyond single-phase lab-X-ray Rietveld refinement.

## 1. Quantitative Phase Analysis (QPA) & Amorphous Content
- **Hill–Howard Multi-Phase QPA:** Add `MVW(cell_mass, cell_volume, weight_pct)` inside each `str` block; Crystra computes `weight_percent` automatically and shows the **Weight% Pie Chart** (`View -> Weight% Pie`).
- **Microabsorption (Brindley):** Add `brindley_spherical_r_cm <radius_cm>` inside phases with contrasting linear absorption coefficients (e.g., heavy oxides mixed with light phases).
- **Amorphous Content (Internal Standard):** Include `spiked_phase_measured_weight_percent <known_wt%>` on the spiked standard phase; Crystra calculates `weight_percent_amorphous`.
- **External Standard (K-Factor):** Use `k_factor_k_local_` / `k_factor_mac_local_` as in `examples/02_quantitative_qpa/external_standard_kfactor/kfactor_qpa.inp`.

## 2. Whole-Pattern Decomposition (Pawley & Le Bail)
- **Pawley (`hkl_Is`):** Use `hkl_Is` + `space_group ...` + cell + profile (no atomic sites needed) to extract unit cell, optics, and peak intensities cleanly before structure solution.
- **Le Bail:** Add `lebail 1` inside `hkl_Is` for rapid iterative intensity extraction.
- **Single-Peak Fitting (`xo_Is`):** Fit isolated reflections (`xo_Is` + `xo @ ...` + `I @ ...` + peak type) for line-position / FWHM diagnostics.

## 3. Microstructure & Whole Powder Pattern Modeling (WPPM)
- **Isotropic Size & Strain:** `CS_L(@, 100.0)` / `CS_G(@, 100.0)` (crystallite size in nm) and `Strain_G(@, 0.1)` / `Strain_L(@, 0.1)`.
- **Anisotropic Microstrain:** Stephens tensor macros (`Stephens_Tetragonal(...)`, `Stephens_Cubic(...)`, etc.).
- **WPPM Lognormal Spheres:** Use `wppm_lognormal_spheres` (see `examples/04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp`).

## 4. Pair Distribution Function — Real-Space `G(r)`
- Required keywords in `xdd`: `pdf_data`, `pdf_scale_simple`, `pdf_ymin_on_ymax 0.001`, `start_X 1.5`, `finish_X 20.0`, `weighting 1`.
- Instrumental damping envelope: `prm damp_fwhm @ 50.0` + `scale_phase_X = Gauss(0, damp_fwhm);` and nanoparticle spherical envelope via `pdf_sp_diameter`.
- Always check `r`-range (`start_X >= 1.2 Å` to exclude Fourier termination ripples) and note that unit-weighted `G(r)` `GoF` is not directly comparable to Poisson Bragg `GoF`.

## 5. Neutron Time-of-Flight (TOF), Magnetic & Joint X-Ray + Neutron
- **Neutron TOF:** Use `TOF_XYE(file.xye, step)`, `TOF_LAM(0.001)`, `TOF_x_axis_calibration(...)`, `TOF_Exponential(...)`, `TOF_PV(...)`, and `scale_pks = D_spacing^4;`. Share a global `prm a_cell` across multiple detector banks (`Cubic(= a_cell;)`).
- **Magnetic Structures:** Specify `mag_space_group` (Shubnikov BNS symbol) and site moments `mlx`, `mly`, `mlz` (in Bohr magnetons).
- **Joint Multi-Scan Refinement:** Place multiple `xdd` blocks in one `.inp` file sharing global `prm` lattice/site coordinates across X-ray and neutron datasets.

## 6. Indexing, Single-Crystal, Charge Flipping, SA & Stacking Faults
- **Powder Indexing:** `index_lam`, `index_th2` / `index_d`, `try_space_groups` (LSI solver).
- **Single-Crystal:** `xdd_scr file.hkl` (HKLF4 or `.hkl-lam` Laue) with anisotropic ADPs (`adps { u11 ... u23 }`).
- **Structure Solution:** Simulated Annealing (`Auto_T`, `randomize_on_errors`, `rigid` Z-matrix, `occ_merge`, `Distance_Restrain`, `Anti_Bump`) and 3D Charge Flipping (`charge_flipping` + `cf_hkl_file`).
- **Stacking Faults:** Recursive S-matrix / DIFFaX-style `generate_stack_sequences` with `layer` / `transition` blocks.
