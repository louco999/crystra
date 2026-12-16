# Crystra v0.3.0 Examples Library

All **37 examples** across **10 crystallographic categories** are **100% original Apache-2.0 datasets** generated with Crystra's forward physics engine and realistic counting statistics. Every example runs out of the box from the desktop GUI (**File → Open Example**) or from the CLI (`crystra run <file.inp>`).

## Quick Launch

```bash
# Desktop GUI (File -> Open Example -> choose any of the 10 categories)
crystra gui

# CLI: syntax check or run any example directly
crystra check examples/01_rietveld/corundum_fpa/corundum_fpa.inp
crystra run   examples/06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp
```

---

## Categorized Catalog (10 Categories · 37 Verified Examples)

### 01. Rietveld Refinement (`01_rietveld/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Corundum FPA ($\alpha\text{-Al}_2\text{O}_3$)** | [`corundum_fpa/corundum_fpa.inp`](01_rietveld/corundum_fpa/corundum_fpa.inp) | Fundamental Parameters Approach (`Full_Axial_Model`, `Divergence`, `Slit_Width`, `CuKa2`, `One_on_X`), $R\bar{3}c$ atomic sites & `CS_L` | `Rwp ≈ 4.0%`, `GoF ≈ 1.00` |
| **$\alpha$-Quartz TCHZ ($\alpha\text{-SiO}_2$)** | [`quartz_tchz/quartz_tchz.inp`](01_rietveld/quartz_tchz/quartz_tchz.inp) | Empirical Thompson-Cox-Hastings pseudo-Voigt (`TCHZ_Peak_Type`), `Simple_Axial_Model`, $P3_221$ Si/O fractional coordinates | `Rwp ≈ 5.2%`, `GoF ≈ 1.01` |
| **Preferred Orientation (Brucite)** | [`preferred_orientation_brucite/brucite_po.inp`](01_rietveld/preferred_orientation_brucite/brucite_po.inp) | Platy hexagonal $\text{Mg(OH)}_2$ ($P\bar{3}m1$) with strong `[001]` basal texture (`PO` March–Dollase) + O $z$-coordinate | `Rwp ≈ 6.8%`, `GoF ≈ 0.99`, $r_{\text{MD}} \approx 0.620$ |
| **Synchrotron Capillary + $\mu R$ ($\text{CeO}_2$)** | [`synchrotron_capillary_ceo2/ceo2_synchrotron.inp`](01_rietveld/synchrotron_capillary_ceo2/ceo2_synchrotron.inp) | High-resolution synchrotron capillary ($\lambda = 0.4132\text{ \AA}$) with Sabine cylindrical absorption (`Cylindrical_I_Correction`) | `Rwp ≈ 1.6%`, `GoF ≈ 1.00`, $\mu R \approx 1.85$ |
| **Parametric Multi-Temperature ($\text{SrTiO}_3$)** | [`parametric_thermal_expansion/srtio3_parametric.inp`](01_rietveld/parametric_thermal_expansion/srtio3_parametric.inp) | Simultaneous 5-temperature (`300–700 K`) parametric Rietveld sharing one thermal expansion equation $a(T) = a_0(1 + \alpha_L \Delta T)$ | `Rwp ≈ 6.2%`, `GoF ≈ 1.02`, $\alpha_L \approx 10.8\text{ ppm/K}$ |

### 02. Quantitative Phase Analysis (`02_quantitative_qpa/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **3-Phase FPA QPA** | [`multiphase_qpa/multiphase_quant.inp`](02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp) | Full-pattern FPA Hill–Howard `MVW` quantification of Corundum (48 wt%) + Rutile (32 wt%) + Zircon (20 wt%) | `Rwp ≈ 3.8%`, `GoF ≈ 1.02`, wt% = `48.0 / 32.0 / 20.0` |
| **Internal-Standard Amorphous QPA** | [`amorphous_internal_standard/amorphous_qpa.inp`](02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp) | Spiked internal standard (`spiked_phase_measured_weight_percent 20.0` Si spike) + broad `xo_Is` silica halo (`weight_percent_amorphous`) | `Rwp ≈ 4.3%`, `GoF ≈ 1.00`, Amorphous ≈ `30.0 wt%` |
| **External-Standard $K$-Factor QPA** | [`external_standard_kfactor/kfactor_qpa.inp`](02_quantitative_qpa/external_standard_kfactor/kfactor_qpa.inp) | O'Connor–Raven external-standard absolute QPA (`K_Factor_MAC_K`, `K_Factor_WP`) quantifying Corundum + Rutile + Amorphous without spiking | `Rwp ≈ 3.5%`, `GoF ≈ 1.00`, wt% = `45.0 / 30.0 / 25.0` |

### 03. Pawley, Le Bail & Peak Decomposition (`03_pawley_lebail/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Corundum Pawley (`hkl_Is`)** | [`corundum_pawley/corundum_pawley.inp`](03_pawley_lebail/corundum_pawley/corundum_pawley.inp) | Structure-free Pawley decomposition (`hkl_Is`) with `TCHZ_Peak_Type` and hexagonal lattice refinement | `Rwp ≈ 5.9%` |
| **Rutile Le Bail Extraction** | [`rutile_lebail/rutile_lebail.inp`](03_pawley_lebail/rutile_lebail/rutile_lebail.inp) | Iterative Le Bail intensity extraction (`hkl_Is` + `lebail 1`) for tetragonal $\text{TiO}_2$ ($P4_2/mnm$) | `Rwp ≈ 4.1%`, `GoF ≈ 1.01` |
| **Single-Peak Fitting (`xo_Is` Triplet)** | [`single_peak_fitting/single_peak_fitting.inp`](03_pawley_lebail/single_peak_fitting/single_peak_fitting.inp) | Individual overlapping peak decomposition (`xo_Is`) recovering positions, integrated areas, FWHMs, and mixing parameters | `Rwp ≈ 3.4%`, `GoF ≈ 1.00`, $2\theta = 28.45^\circ / 29.10^\circ / 30.85^\circ$ |

### 04. Microstructure & WPPM (`04_microstructure_wppm/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Nanocrystalline $\text{CeO}_2$ Size–Strain** | [`nanocrystalline_ceo2/ceo2_size_strain.inp`](04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp) | Double-Voigt crystallite size & microstrain (`LVol_FWHM_CS_G_L`, `Strain_G`) on fluorite $\text{CeO}_2$ | `Rwp ≈ 3.0%`, `CS_L ≈ 180 Å (18 nm)`, `Strain_G ≈ 0.25` |
| **WPPM Lognormal Spheres ($\text{CeO}_2$)** | [`wppm_lognormal_spheres/ceo2_wppm.inp`](04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp) | Whole Powder Pattern Modelling (`WPPM_Sphere_Ln_Normal`) refining lognormal sphere distribution $(\mu, \sigma)$ directly | `Rwp ≈ 2.5%`, $\mu \approx 2.15$, $\sigma \approx 0.30$ ($\bar{D} \approx 9.0\text{ nm}$) |
| **Anisotropic Microstrain (Stephens)** | [`anisotropic_stephens_strain/rutile_stephens.inp`](04_microstructure_wppm/anisotropic_stephens_strain/rutile_stephens.inp) | Stephens (1999) $hkl$-dependent anisotropic microstrain (`Stephens_tetragonal_high`) refining $S_{400}, S_{004}, S_{220}, S_{202}$ | `Rwp ≈ 4.6%`, `GoF ≈ 1.02` |

### 05. Ab-Initio Indexing & Single-Crystal Diffraction (`05_indexing_single_crystal/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Silicon LSI Powder Indexing (Cubic)** | [`silicon_indexing/silicon_indexing.inp`](05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp) | Singular-value LSI powder indexing (`Bravais_Cubic_sgs`, `index_zero_error`, `load index_th2`) with $+0.035^\circ$ zero shift | Rank-1 `Fd-3` cell: $a = 5.4309\text{ \AA}$, $V = 160.18\text{ \AA}^3$, `GoF > 400` |
| **Rutile LSI Powder Indexing (Tetragonal)** | [`tetragonal_rutile_indexing/rutile_indexing.inp`](05_indexing_single_crystal/tetragonal_rutile_indexing/rutile_indexing.inp) | Tetragonal LSI powder indexing (`Bravais_Tetragonal_sgs`, `index_zero_error`) on $\text{TiO}_2$ with $-0.025^\circ$ zero shift | Rank-1 tetragonal cell: $a = 4.5937\text{ \AA}$, $c = 2.9587\text{ \AA}$, `GoF = 500` |
| **Corundum Single-Crystal HKLF4** | [`corundum_single_crystal/corundum_sc.inp`](05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp) | Single-crystal $F^2$ refinement (`xdd_scr`, `SHELX_HKL4`, `MoKa2`) on $\alpha\text{-Al}_2\text{O}_3$ ($R\bar{3}c$) | `Rwp ≈ 0.77%`, recovers Al $z$ & O $x$ |
| **Single-Crystal Anisotropic ADPs ($U_{ij}$)** | [`single_crystal_aniso_adp/rutile_aniso_adp.inp`](05_indexing_single_crystal/single_crystal_aniso_adp/rutile_aniso_adp.inp) | Single-crystal anisotropic displacement tensors (`adps u11..u23`, `ADPs_Keep_PD`) on Rutile $\text{TiO}_2$ | `Rwp ≈ 1.55%`, `GoF ≈ 0.98`, exact $U_{11}, U_{33}, U_{12}$ |

### 06. Structure Solution, Simulated Annealing & Rigid Bodies (`06_structure_solution_rigid/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Simulated Annealing `Auto_T` ($\text{PbSO}_4$)** | [`sa_auto_t_inorganic/pbso4_sa_auto_t.inp`](06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp) | Full ab-initio inorganic powder SA (`Auto_T`, `AI_Anti_Bump`) solving free $\text{Pb}^{2+}$ + rigid $\text{SO}_4^{2-}$ tetrahedron in $Pnma$ from scrambled pose | `Rwp ≈ 1.85%`, `GoF ≈ 0.99`, exact Anglesite packing |
| **Simulated Annealing Organic Rigid Body** | [`sa_rigid_body_molecule/organic_rigid_sa.inp`](06_structure_solution_rigid/sa_rigid_body_molecule/organic_rigid_sa.inp) | 6-DOF molecular powder SA (`Auto_T`, Z-matrix aromatic ring, 3D translation + Euler rotations in $P2_12_12_1$) from scrambled pose | `Rwp ≈ 6.4%`, `GoF ≈ 1.04`, exact chiral molecular packing |
| **Fast `Decompose` Simulated Annealing** | [`sa_decompose_fast/quartz_decompose_sa.inp`](06_structure_solution_rigid/sa_decompose_fast/quartz_decompose_sa.inp) | Bragg-intensity collapsed fast SA (`Decompose(0.05)` + `Auto_T` + `AI_Anti_Bump`) solving all atomic coordinates of $\alpha$-Quartz | `Rwp ≈ 1.73%`, recovers Si $x$ & O $(x, y, z)$ |
| **Simulated Annealing + `occ_merge`** | [`sa_occ_merge/rutile_occ_merge_sa.inp`](06_structure_solution_rigid/sa_occ_merge/rutile_occ_merge_sa.inp) | Dynamical occupancy merging (`occ_merge`, `occ_merge_radius`) + `Auto_T` driving off-Wyckoff atoms smoothly onto special positions | `Rwp ≈ 4.9%`, `GoF ≈ 1.03` |
| **Ab-Initio Charge Flipping (Rutile)** | [`charge_flipping_rutile/rutile_cf.inp`](06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp) | Dual-space Charge Flipping (`charge_flipping`, `symmetry_obey_0_to_1`, `Pick(4)`) from $|F|^2$ structure factors | Converged `P42/mnm` electron density & peak picks |
| **Distance Restraints ($\alpha$-Quartz)** | [`rigid_body_restraints/quartz_restraints.inp`](06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp) | Soft stereochemical bond-length restraint (`Distance_Restrain`) & live geometry readout (`sites_geometry`) | `Rwp ≈ 5.2%`, Si–O bond stabilized at $\approx 1.60\text{ \AA}$ |
| **Molecular Rigid Body (Z-Matrix)** | [`molecular_rigid_body/rigid_body_zmatrix.inp`](06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp) | Internal-coordinate Z-matrix rigid body (`rigid`, `z_matrix`, `Rotate_about_axies`, `Translate`) with ESD propagation | `Rwp ≈ 0.55%`, $r_{\text{C-C}} \approx 1.54\text{ \AA}$, $\theta_x \approx 22.0^\circ$ |
| **Energy Minimization (`only_penalties`)** | [`energy_min_anti_bump/sio4_energy_min.inp`](06_structure_solution_rigid/energy_min_anti_bump/sio4_energy_min.inp) | Pure real-space geometry relaxation (`only_penalties`, `Distance_Restrain`, `Angle_Restrain`, `AI_Anti_Bump`) of a distorted $\text{SiO}_4$ tetrahedron | `Rwp = 0.000%`, exact $1.610\text{ \AA}$ & $109.47^\circ$ |

### 07. Pair Distribution Function / Total Scattering (`07_pdf_total_scattering/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Fluorite $\text{CeO}_2$ Real-Space $G(r)$** | [`ceo2_pdf_gr/ceo2_pdf.inp`](07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp) | Real-space PDF refinement (`pdf_data`, `pdf_scale_simple`, `pdf_zero`, Gaussian `scale_phase_X` $Q_{\text{damp}}$ envelope) over $r \in [1.5, 20.0]\text{ \AA}$ | `Rwp ≈ 3.7%`, $a \approx 5.4112\text{ \AA}$, `damp_fwhm ≈ 62` |
| **Real-Space PDF Simulated Annealing** | [`pdf_structure_solution_sa/rutile_pdf_sa.inp`](07_pdf_total_scattering/pdf_structure_solution_sa/rutile_pdf_sa.inp) | Global real-space structure solution (`pdf_data` + `Auto_T`) solving Rutile O $(x, x, 0)$ directly from $G(r)$ starting at $x = 0.14$ | `Rwp ≈ 1.82%`, recovers exact O $x = 0.3049$ |
| **Nanoparticle PDF Envelope ($3.2\text{ nm}$)** | [`pdf_nanoparticle_size/ceo2_nano_pdf.inp`](07_pdf_total_scattering/pdf_nanoparticle_size/ceo2_nano_pdf.inp) | Spherical nanoparticle characteristic damping envelope `scale_phase_X = If(X < D, 1 - 1.5*(X/D) + 0.5*(X/D)^3, 0)` | `Rwp ≈ 2.12%`, recovers exact $D = 32.0\text{ \AA}$ |

### 08. Magnetic Structures, Neutron & Laue Diffraction (`08_magnetic_and_tof/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **Neutron TOF Powder ($\text{CeO}_2$, 2 Banks)** | [`neutron_tof_ceo2/ceo2_tof.inp`](08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp) | Joint 2-bank Neutron Time-of-Flight refinement (`TOF_XYE`, `TOF_x_axis_calibration`, `TOF_Exponential`, `TOF_PV`) sharing cubic cell $a$ | `Rwp ≈ 6.3%`, `GoF ≈ 1.03`, $a \approx 5.4111\text{ \AA}$ |
| **Magnetic Structure ($Pnma$ Antiferromagnet)** | [`magnetic_antiferromagnet/afm_pnma_magnetic.inp`](08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp) | Joint nuclear ($Pnma$) + magnetic (`mag_space_group 62.441`, `mag_only`, `MM_CrystalAxis_Refine`) constant-wavelength neutron diffraction | `Rwp ≈ 7.4%`, `GoF ≈ 1.04`, $|M_x| \approx 3.82\,\mu_B$ |
| **Joint X-Ray + Neutron CW ($\text{BaTiO}_3$)** | [`joint_xray_neutron_rietveld/batio3_joint_xr_nd.inp`](08_magnetic_and_tof/joint_xray_neutron_rietveld/batio3_joint_xr_nd.inp) | Simultaneous Cu $K\alpha$ X-ray + $\lambda = 1.54\text{ \AA}$ CW neutron (`neutron_data`) co-refinement of polar $P4mm$ $\text{BaTiO}_3$ | `Rwp ≈ 5.8%`, `GoF ≈ 1.01`, exact polar Ti & O1/O2 $z$ |
| **White-Beam Neutron Laue (`.hkl-lam`)** | [`laue_single_crystal/rutile_laue.inp`](08_magnetic_and_tof/laue_single_crystal/rutile_laue.inp) | Polychromatic single-crystal Laue refinement (`xdd_scr .hkl-lam`, `Laue_Lam` wavelength flux normalization) | `Rwp ≈ 3.6%`, `GoF ≈ 1.08`, exact O $x$ & flux curve |

### 09. Stacking-Fault & Planar Disorder (`09_stacking_faults/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **FCC/HCP Stacking-Fault Disorder** | [`fcc_hcp_stacking_faults/fcc_sf.inp`](09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp) | Markov-chain stacking sequences (`generate_stack_sequences`, `Transition`, `match_transition_matrix_stats`) for faulted close-packed layers | `Rwp ≈ 7.3%`, `GoF ≈ 1.00`, $p_a = 0.72$ |
| **HCP Deformation Faults (2H-Co)** | [`hcp_deformation_faults/hcp_faulted.inp`](09_stacking_faults/hcp_deformation_faults/hcp_faulted.inp) | 85% HCP / 15% deformation-faulted close-packed supercells reproducing selective $h-k \neq 3n$ broadening | `Rwp ≈ 8.8%`, `GoF ≈ 1.04`, $p_{\text{hcp}} = 0.85$ |

### 10. General Scientific Curve Fitting & Global Optimization (`10_general_fitting/`)

| Example | Input File | Physics & Features | Expected Result |
| :--- | :--- | :--- | :--- |
| **General Curve Fitting (`fit_obj` Raman)** | [`fit_obj_spectroscopy/raman_fit_obj.inp`](10_general_fitting/fit_obj_spectroscopy/raman_fit_obj.inp) | Non-diffraction nonlinear least squares (`fit_obj`) fitting a Lorentzian + Gaussian spectroscopy doublet + linear baseline with ESDs | `Rwp ≈ 4.4%`, `GoF ≈ 1.01`, peaks `464.5 / 520.2` |
| **Global Optimization SA (2D Rastrigin)** | [`global_opt_rastrigin_sa/rastrigin_sa.inp`](10_general_fitting/global_opt_rastrigin_sa/rastrigin_sa.inp) | Manual-temperature Simulated Annealing (`temperature`, `val_on_continue`, `continue_after_convergence`) escaping dozens of local minima | `Rwp = 0.000%`, exact global minimum $(x_1, x_2) = (0, 0)$ |
