# Changelog

All notable changes to Crystra will be documented in this file.

## [0.2.0] - 2026-12-15

### Highlights
Major milestone unlocking **all advanced crystallographic modalities**, substantial **C++20 / OpenMP native speed & memory optimizations**, and a **9-category, 17-example Apache-2.0 library** integrated directly into both the CLI and desktop GUI (`File → Open Example`).

### Newly Unlocked Modalities in v0.2.0
- **Real-Space Pair Distribution Function (PDF / `G(r)`)**: `pdf_data`, `pdf_scale_simple`, `pdf_zero`, `pdf_convolute`, `scale_phase_X` $Q_{\text{damp}}$ envelopes, correlated thermal motion (`pdf_for_pairs`), and C++20 streaming pair histograms.
- **Ab-Initio Structure Solution**: Dual-space **Charge Flipping** (`charge_flipping`, 3D FFT, tangent formula, `Pick`), **Simulated Annealing (`Auto_T`)**, and **GRS-MD** global optimization.
- **Whole Powder Pattern Modelling (WPPM)**: Physical lognormal crystallite size distributions (`WPPM_Sphere_Ln_Normal`) directly in `str` / `hkl_Is` / `xo_Is` phases.
- **Magnetic Structure Refinement**: Full support for all 1,651 **Shubnikov magnetic space groups** (`mag_space_group`, `mag_only`, `MM_CrystalAxis_Refine`, `MM_Cartesian_Refine`) in joint nuclear + magnetic neutron diffraction.
- **Non-CW Diffraction Geometries**: Multi-bank **Neutron Time-of-Flight (`TOF_XYE`, `TOF_x_axis_calibration`, `TOF_Exponential`, `TOF_PV`)**, polychromatic **Laue**, and **EDXRD**.
- **Stacking Faults & Planar Disorder**: Explicit layer/stack supercells and Markov-chain transition matrices (`generate_stack_sequences`, `Transition`, `match_transition_matrix_stats`).
- **Large-Scale Parametric 3D Refinements**: Unlocked >50-phase / multi-histogram parametric surface refinements with native C++20 Jacobian & memory-bounded chunked assembly (peak RSS strictly `< 4.0 GB` on large 3D surfaces).

### Categorized Examples Library & UX Improvements
- **17 Original Apache-2.0 Examples across 9 Numbered Categories** (`examples/01_rietveld/` through `examples/09_stacking_faults/`) with [`examples/README.md`](./examples/README.md) catalog and automated Native + Pure-Python verification.
- **Categorized Desktop Submenu**: `File → Open Example` now organizes all 17 tutorials into 9 crystallographic submenus inside `crystra-gui` and the Windows `Setup.exe` / `Portable.zip` distributions.
- **CLI Entry Point**: Added `python -m crystra` entry point alongside `crystra` and `crystra-gui`.
- **Native Engine Stability**: Fixed native unbuffered-basis guard when WPPM convolution operators are active inside `str` phases, plus Iter 23–28 C++20 solver speedups and memory optimizations.

---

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
