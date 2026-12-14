# Changelog

All notable changes to Crystra will be documented in this file.

## [0.1.0] - 2026-12-14

### Highlights
Initial public release of **Crystra**, focusing on a lean, rock-solid core engine and interactive desktop workbench.

### Included in v0.1.0
- **Declarative `.inp` Scripting Engine**: Two-phase macro preprocessor, scoped AST parser, symbolic CAS expression engine with automatic differentiation, and span-preserving `.out` writeback.
- **Rietveld Structure Refinement**: Constant-wavelength X-ray & neutron powder diffraction, multi-phase & multi-histogram (`xdd`), Fundamental Parameters Approach (FPA), empirical TCHZ / PV / Split-PV / Pearson VII profiles, March-Dollase & spherical-harmonics texture, absorption/zero/displacement corrections.
- **Pawley & Le Bail Whole-Pattern Decomposition**: Structure-free profile & intensity extraction (`hkl_Is`, `d_Is`, `xo_Is`, `fit_obj`, `yobs_eqn`).
- **Quantitative Phase Analysis (QPA)**: Hill-Howard MVW, Brindley microabsorption, amorphous/internal-standard quantification, inline algebraic composition restraints.
- **Microstructure & Size-Strain**: LVol-IB / LVol-FWHM crystallite size, microstrain, and Stephens anisotropic broadening.
- **Powder Indexing & Single-Crystal Refinement**: LSI / LP-Search peak indexing with space-group screening; HKL4/HKLF4 single-crystal refinement with anisotropic ADPs and twinning.
- **Rigid Bodies, Restraints & Fourier Maps**: Z-matrix / Cartesian rigid bodies, distance/angle/flatten restraints & penalties, and 3D Fourier electron density maps.
- **PyQt6 + OpenGL Desktop Workbench (`crystra-gui`)**: Live dynamic Rietveld fit plotting, integrated `.inp` editor with 1-click Send & auto-writeback, `File -> Open Example` quick-start menu, Parameter Tree & Grids, Peak Search, Rigid Body Editor, 2D Waterfall, Correlation Matrix, Weight-% Pie Chart, real-time 3D OpenGL crystal viewer, and publication-grade SVG/PDF/PNG/DOCX/CIF export.
- **Zero-CLI Windows Desktop Installer & Cross-Platform Packaging**: Standalone Windows x64 `Setup.exe` installer (Desktop/Start Menu shortcuts + `.inp` file association + bundled C++20/OpenMP engine, no Python required) and `Portable.zip`, alongside prebuilt Python wheels (`win_amd64` + universal `py3-none-any`) and source builds for macOS & Linux.
- **C++20 / OpenMP Native Acceleration + Automatic Pure-Python Fallback**: Optional compiled native kernels (`_native`) delivering 2.3x–50.4x speedups over pure-Python / GSAS-II on laboratory standards, with seamless zero-compiler fallback across Windows, macOS, and Linux.

### Deferred to v0.2.0 (Roadmap)
The following advanced/experimental modalities are intentionally gated out of v0.1.0 and will arrive in upcoming major releases once full corpus validation completes:
- Stacking faults & planar disorder (supercell / Markov transition matrices)
- Real-space Pair Distribution Function (PDF / `G(r)`) total scattering
- Charge flipping & simulated annealing (`Auto_T`) ab-initio structure solution
- Whole Powder Pattern Modelling (WPPM)
- Magnetic structure refinement (Shubnikov space groups / k-vectors)
- Neutron TOF, polychromatic Laue, and EDXRD
- Ultra-large parametric 3D multi-surface refinements (>50 phases)
