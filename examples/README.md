# Crystra v0.2.0 Examples Library

All **17 examples** across **9 crystallographic categories** are **100% original Apache-2.0 datasets** generated with Crystra's forward physics engine and realistic counting statistics. Every example runs out of the box from the desktop GUI (**File → Open Example**) or from the CLI (`crystra run <file.inp>`).

## Quick Launch

```bash
# Desktop GUI (File -> Open Example -> choose any category)
crystra gui

# CLI: syntax check or run any example directly
crystra check examples/01_rietveld/corundum_fpa/corundum_fpa.inp
crystra run   examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp
```

---

## Categorized Catalog (9 Categories · 17 Verified Examples)

### 01. Rietveld Refinement (`01_rietveld/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Corundum FPA ($\alpha\text{-Al}_2\text{O}_3$)** | [`corundum_fpa/corundum_fpa.inp`](01_rietveld/corundum_fpa/corundum_fpa.inp) | Fundamental Parameters Approach (`Full_Axial_Model`, `Divergence`, `Slit_Width`, `CuKa2`, `One_on_X`), $R\bar{3}c$ atomic sites & `CS_L` | `Rwp ≈ 4.0%`, `GoF ≈ 1.00` |
| **$\alpha$-Quartz TCHZ ($\alpha\text{-SiO}_2$)** | [`quartz_tchz/quartz_tchz.inp`](01_rietveld/quartz_tchz/quartz_tchz.inp) | Empirical Thompson-Cox-Hastings pseudo-Voigt (`TCHZ_Peak_Type`), `Simple_Axial_Model`, $P3_221$ Si/O fractional coordinates | `Rwp ≈ 5.2%`, `GoF ≈ 1.01` |

### 02. Quantitative Phase Analysis (`02_quantitative_qpa/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **3-Phase FPA QPA** | [`multiphase_qpa/multiphase_quant.inp`](02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp) | Full-pattern FPA Hill–Howard `MVW` quantification of Corundum (48 wt%) + Rutile (32 wt%) + Zircon (20 wt%) | `Rwp ≈ 3.8%`, `GoF ≈ 1.02`, wt% = `48.0 / 32.0 / 20.0` |
| **Internal-Standard Amorphous QPA** | [`amorphous_internal_standard/amorphous_qpa.inp`](02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp) | Spiked internal standard (`spiked_phase_measured_weight_percent 20.0` Si spike) + broad `xo_Is` silica halo (`weight_percent_amorphous`) | `Rwp ≈ 4.3%`, `GoF ≈ 1.00`, Amorphous ≈ `30.0 wt%` |

### 03. Pawley & Le Bail Whole-Pattern Decomposition (`03_pawley_lebail/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Corundum Pawley (`hkl_Is`)** | [`corundum_pawley/corundum_pawley.inp`](03_pawley_lebail/corundum_pawley/corundum_pawley.inp) | Structure-free Pawley decomposition (`hkl_Is`) with `TCHZ_Peak_Type` and hexagonal lattice refinement | `Rwp ≈ 5.9%` |
| **Rutile Le Bail Extraction** | [`rutile_lebail/rutile_lebail.inp`](03_pawley_lebail/rutile_lebail/rutile_lebail.inp) | Iterative Le Bail intensity extraction (`hkl_Is` + `lebail 1`) for tetragonal $\text{TiO}_2$ ($P4_2/mnm$) | `Rwp ≈ 4.1%`, `GoF ≈ 1.01` |

### 04. Microstructure & WPPM (`04_microstructure_wppm/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Nanocrystalline $\text{CeO}_2$ Size–Strain** | [`nanocrystalline_ceo2/ceo2_size_strain.inp`](04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp) | Double-Voigt crystallite size & microstrain (`LVol_FWHM_CS_G_L`, `Strain_G`) on fluorite $\text{CeO}_2$ | `Rwp ≈ 3.0%`, `CS_L ≈ 180 Å (18 nm)`, `Strain_G ≈ 0.25` |
| **WPPM Lognormal Spheres ($\text{CeO}_2$)** | [`wppm_lognormal_spheres/ceo2_wppm.inp`](04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp) | Whole Powder Pattern Modelling (`WPPM_Sphere_Ln_Normal`) refining lognormal sphere distribution $(\mu, \sigma)$ directly | `Rwp ≈ 2.5%`, $\mu \approx 2.15$, $\sigma \approx 0.30$ ($\bar{D} \approx 9.0\text{ nm}$) |

### 05. Ab-Initio Indexing & Single-Crystal Diffraction (`05_indexing_single_crystal/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Silicon LSI Powder Indexing** | [`silicon_indexing/silicon_indexing.inp`](05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp) | Singular-value LSI powder indexing (`Bravais_Cubic_sgs`, `index_zero_error`, `load index_th2`) with $+0.035^\circ$ zero shift | Rank-1 `Fd-3` cell: $a = 5.4309\text{ \AA}$, $V = 160.18\text{ \AA}^3$, `GoF > 400` |
| **Corundum Single-Crystal HKLF4** | [`corundum_single_crystal/corundum_sc.inp`](05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp) | Single-crystal $F^2$ refinement (`xdd_scr`, `SHELX_HKL4`, `MoKa2`) on $\alpha\text{-Al}_2\text{O}_3$ ($R\bar{3}c$) | `Rwp ≈ 0.77%`, recovers Al $z$ & O $x$ |

### 06. Structure Solution, Restraints & Rigid Bodies (`06_structure_solution_rigid/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Ab-Initio Charge Flipping (Rutile)** | [`charge_flipping_rutile/rutile_cf.inp`](06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp) | Dual-space Charge Flipping (`charge_flipping`, `symmetry_obey_0_to_1`, `Pick(4)`) from $|F|^2$ structure factors | Converged `P42/mnm` electron density & peak picks |
| **Distance Restraints ($\alpha$-Quartz)** | [`rigid_body_restraints/quartz_restraints.inp`](06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp) | Soft stereochemical bond-length restraint (`Distance_Restrain`) & live geometry readout (`sites_geometry`) | `Rwp ≈ 5.2%`, Si–O bond stabilized at $\approx 1.60\text{ \AA}$ |
| **Molecular Rigid Body (Z-Matrix)** | [`molecular_rigid_body/rigid_body_zmatrix.inp`](06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp) | Internal-coordinate Z-matrix rigid body (`rigid`, `z_matrix`, `Rotate_about_axies`, `Translate`) with ESD propagation | `Rwp ≈ 0.55%`, $r_{\text{C-C}} \approx 1.54\text{ \AA}$, $\theta_x \approx 22.0^\circ$ |

### 07. Pair Distribution Function / Total Scattering (`07_pdf_total_scattering/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Fluorite $\text{CeO}_2$ Real-Space $G(r)$** | [`ceo2_pdf_gr/ceo2_pdf.inp`](07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp) | Real-space PDF refinement (`pdf_data`, `pdf_scale_simple`, `pdf_zero`, Gaussian `scale_phase_X` $Q_{\text{damp}}$ envelope) over $r \in [1.5, 20.0]\text{ \AA}$ | `Rwp ≈ 3.7%`, $a \approx 5.4112\text{ \AA}$, `damp_fwhm ≈ 62` |

### 08. Magnetic Structures & Neutron Time-of-Flight (`08_magnetic_and_tof/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Neutron TOF Powder ($\text{CeO}_2$, 2 Banks)** | [`neutron_tof_ceo2/ceo2_tof.inp`](08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp) | Joint 2-bank Neutron Time-of-Flight refinement (`TOF_XYE`, `TOF_x_axis_calibration`, `TOF_Exponential`, `TOF_PV`) sharing cubic cell $a$ | `Rwp ≈ 6.3%`, `GoF ≈ 1.03`, $a \approx 5.4111\text{ \AA}$ |
| **Magnetic Structure ($Pnma$ Antiferromagnet)** | [`magnetic_antiferromagnet/afm_pnma_magnetic.inp`](08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp) | Joint nuclear ($Pnma$) + magnetic (`mag_space_group 62.441`, `mag_only`, `MM_CrystalAxis_Refine`) constant-wavelength neutron diffraction | `Rwp ≈ 7.4%`, `GoF ≈ 1.04`, $|M_x| \approx 3.82\,\mu_B$ |

### 09. Stacking-Fault & Planar Disorder (`09_stacking_faults/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **FCC/HCP Stacking-Fault Disorder** | [`fcc_hcp_stacking_faults/fcc_sf.inp`](09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp) | Markov-chain stacking sequences (`generate_stack_sequences`, `Transition`, `match_transition_matrix_stats`) for faulted close-packed layers | `Rwp ≈ 7.3%`, `GoF ≈ 1.00`, $p_a = 0.72$ |
