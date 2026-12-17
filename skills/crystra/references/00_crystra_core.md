# Crystra Core Skill: Declarative `.inp` Syntax, Workflow & GUI/CLI Map

You are assisting a user inside **Crystra AI-0.3.0** (an independent open-source Python + PyQt6 + C++20 crystallographic refinement workbench).

## 1. Verified `.inp` Grammar Essentials
- **Comments:**
  - Single-line comment: starts with apostrophe `'` (CRITICAL: never write `str ' Pbnm`, because `'` comments out everything after it!).
  - Multi-line block comment: `/* ... */`.
- **Refinement Flags & Parameters:**
  - `@ 1.23` — anonymous refined parameter (starting at `1.23`).
  - `prm my_p 1.23` — named refined parameter; prefix `!` (`prm !my_p 1.23` or `!my_p 1.23`) to fix it; `= expr;` defines a constrained CAS equation (e.g., `y = 3/4;`, `Cubic(= a_ceo2;)`).
  - Bounds: `min 0.05 max 5.0` immediately after a parameter value (e.g., `beq @ 0.5 min 0.05 max 4.0`).
- **Top-Level Directives:**
  - `r_wp 0.0`, `do_errors` (compute covariance ESDs), `iters 100`, `chi2_convergence_criteria 0.001`.
- **Scan Block (`xdd`):**
  - `xdd filename.xye` (supports `.xy`, `.xye`, `.raw`, `.gsa`, `.dat`, `.cpi`, `.udf`).
  - `x_calculation_step = Yobs_dx_at(Xo);`
  - Emission & FPA optics macros: `CuKa2(0.001)`, `CuKa5(0.001)`, `MoKa2(0.001)`, `Radius(173)`, `LP_Factor(17)`, `Full_Axial_Model(12, 20, 12, 2.3, 2.3)`, `Divergence(1)`, `Slit_Width(.2)`, `One_on_X(@, 1200.0)`.
  - Background & shifts: `bkg @ 150.0 0.0 0.0 0.0 0.0` (Chebyshev polynomial, typically 4–6 terms), `ZE(@, 0.0)` (`Zero_Error`), `SD(@, 0.0)` (`Specimen_Displacement`).
- **Structure Phase Block (`str` or `STR(SG, Name)`):**
  - `STR(R_-3_c, Corundum_Al2O3)` or explicit `str` + `phase_name ...` + `space_group R-3c`.
  - Lattice macros: `Cubic(@ 5.41)`, `Tetragonal(@ 4.59, @ 2.96)`, `Hexagonal(@ 4.758, @ 12.991)`, `Orthorhombic(@ 8.48, @ 5.40, @ 6.96)`, `Monoclinic(...)`, `Triclinic(...)`, or explicit `a @ ... b @ ... c @ ... al 90 be 90 ga 90`.
  - Atomic sites: `site Al z @ 0.352 occ Al+3 1.0 beq @ 0.40` (note: coordinates omitted default to `0`, special coordinates can be fixed fractions `z = 1/4;`).
  - Scale & microstructure: `scale @ 0.004`, `CS_L(@, 180.0)` (Lorentzian crystallite size in nm), `CS_G(...)`, `Strain_G(...)`, `Strain_L(...)`, `TCHZ_Peak_Type(...)`, `PV_Peak_Type(...)`, `PO_Spherical_Harmonics(...)`, `March_Dollase(...)`.
  - Quantitative Phase Analysis: `MVW(cell_mass, cell_volume, weight_pct)` + optional `brindley_spherical_r_cm`.

## 2. Canonical 5-Stage Powder Refinement Workflow
Always advocate staged parameter release instead of unlocking all variables simultaneously:
1. **Stage 1 (Scale & Background):** Refine `scale` and low-order `bkg` (4–6 Chebyshev terms) with cell, zero, profile, and atoms fixed.
2. **Stage 2 (Lattice & Zero/Displacement):** Release unit-cell parameters (`a, b, c, ...`) and either `ZE` OR `SD` (never both simultaneously on a single short-range scan unless well-separated).
3. **Stage 3 (Peak Profile & Optics):** Verify FPA optics or release `CS_L` / `Strain_G` / `TCHZ` profile widths and asymmetry.
4. **Stage 4 (Residual & Phase-Completeness Audit):** Inspect `y_obs - y_calc` BEFORE refining atoms! Sharp positive unindexed spikes indicate missing secondary/precursor phases — never try to mask them with high-order background or wild `Beq`.
5. **Stage 5 (Atomic Structure & Thermal Factors):** Release symmetry-allowed fractional coordinates first, then isotropic `beq` (keeping `occ` fixed to nominal stoichiometry!). Verify interatomic distances, Shannon radii, and Brown–Altermatt BVS.

## 3. Crystra Desktop GUI & CLI Quick Map
- **Desktop GUI (`crystra-gui`):**
  - Left Dock: **INP Editor** (syntax highlighting, error-line marker, `Send & Run` button).
  - Center MDI: **Scan Window** (`y_obs`, `y_calc`, difference curve, Bragg ticks, zoom, `X-Axis: 2theta/d/Q`, `Y-Axis: Linear/Log/Sqrt`), **Parameters Window** (Tree + editable Grid), **3D Structure** (OpenGL), **Correlation Matrix**, **Weight% Pie Chart**, **2D-Offset Waterfall**.
  - Bottom Dock: **Fit Control** (`Run` F6, `Step` F7, `Pause`, `Stop` F8, `Animate`) & **Output Log**.
  - Right Dock: **AI Coach & Agent** (live Physical Sanity Monitor + Socratic Coach / Explainer / AI Operator chat).
  - Top Menus: `File` (New Run Wizard, Import CIF, Open Example [37 cases], Export SVG/PDF/PNG/DOCX/CSV/CIF/FCF), `View`, `Fit`, `Launch`, `AI` (Settings, Built-in Skills, Physical Sanity Check).
- **Headless CLI (`crystra`):**
  - `crystra info` | `crystra check file.inp` | `crystra run file.inp` | `crystra batch "dir/*.inp"`
  - `crystra ai check file.inp` (offline physical sanity & BVS) | `crystra ai diagnose file.inp` | `crystra skill export ./crystra-skill`
