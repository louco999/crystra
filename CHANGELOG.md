# Changelog

All notable changes to Crystra will be documented in this file.

## [AI-0.3.0] - 2026-12-17 (AI Edition Branch `ai`, Synced with Classic `v0.3.0`)

### Highlights
First release of **Crystra AI Edition (`AI-0.3.0`)**, published alongside Classic `v0.3.0` (`main` branch, untouched) with a side-by-side Windows installer (`Crystra-AI-0.3.0-Windows-x64-Setup.exe` / `Portable.zip`) and dual-branch sync tooling (`tools/sync_ai_from_main.py`).

### Physics-Grounded AI Coach, Multi-API Operator & Skill Pack
- **Model-Agnostic Pure-Stdlib LLM Client (`crystra.ai.providers`)**: Native function calling + text-JSON `crystra-tool` fallback across **Google Gemini**, **OpenAI**, **DeepSeek**, **Alibaba Qwen (DashScope)**, **Anthropic Claude**, **Custom OpenAI-Compatible** (Kimi / GLM / OpenRouter / vLLM), and **Local Ollama** (`AI -> API Provider & Mode Settings...` with live `Test Connection`).
- **Deterministic Physical Sanity & BVS Monitor (`crystra.ai.sanity`, 100% Offline)**: Real-time verification of ambient `Beq` bounds, site occupancy & simultaneous `occ + beq` co-refinement guard, `Zero_Error` / specimen displacement / background polynomial order, symmetry-expanded interatomic distances, **Shannon (1976) ionic radii**, **Brown–Altermatt (1985) BVS**, and positive residual unindexed peak spikes (`2theta` & `d`-spacing).
- **Three Modes & JCE Guardrails (`crystra.ai.tools`, `crystra.ai.agent`)**:
  - **Socratic Coach** (read-only tool boundary enforcing all 4 JCE pedagogical guardrails)
  - **Explainer & Q&A** (explains Crystra menus, `.inp` directives, and errors with exact source-line snippets)
  - **AI Operator** (syntax-checked `.inp` patch preview/apply with undo history, parameter flag toggle, refinement execution, view switching, export, and automatic post-fit sanity audit)
- **Built-in & Exportable Crystra AI Skill Pack (`src/crystra/ai/skills/`, `skills/crystra/SKILL.md`)**: 5 compact modular skills injected automatically into any LLM plus `crystra skill export` & GUI Skill Viewer for external coding agents.
- **CLI & Pedagogical Teaching Case**: Added `crystra ai check|diagnose|ask`, `crystra skill list|export`, and `examples/11_ai_coach_demo/corundum_ai_coach_trap/corundum_ai_trap.inp` under `File -> Open Example`.

---

## [0.3.0] - 2026-12-16

### Highlights
Major **production-hardened release** unifying the final **Victory-Confirmed C++20 / M7.2 engine**, a complete **10-category, 37-example Apache-2.0 library**, and **freeze-free continuous Simulated Annealing** with instant graceful `Stop` global-best recovery.

### Engine, Performance & Hardening (M7.1d Closeout + M7.2)
- **Final C++20 / OpenMP Native Core**: Integrates final M7.1d/M7.2 optimizations across `domain_kernels.cpp`, `physics_kernels.cpp`, `jacobian.cpp`, `lm_solver.cpp`, and Cholesky normal-equation acceleration (`sparse_a.py`), achieving **0 accuracy regressions and 0 timeouts** across the full 232-case benchmark validation suite (`< 4.0 GB` peak RSS on 50+-phase 3D surfaces).
- **GUI & Writeback Hardening (M7.2)**: Safer `Send & Run` auto-save change detection, live warning surfacing in the output console, hardened lossless span-mapped `.out`/`.inp` writeback, and fast large-INP editor & plot responsiveness.
- **Freeze-Free Continuous Simulated Annealing**: Eliminated UI freezes and unbounded memory growth during multi-hour continuous SA (`Auto_T` / `continue_after_convergence` with `iters` omitted):
  - Coalesced 20 Hz UI telemetry & batched log throttling in `RefinementWorker`
  - Automatic scatter-symbol drop (`> 120` pts) & bounded 2,000-point rolling `Rwp` curve with live `Best Rwp` + cycle counter in `FitControlPanel`
  - 1,000-line rolling caps on both output log widgets + O(1) ring buffers in `sa.py`
  - Graceful `Stop` (`F8`) now responds in ~0.2 s while preserving, plotting, and writing back the **exact global-best crystal structure** found so far.

### Expanded Categorized Examples Library (10 Categories · 37 Verified Examples)
- Added **20 new original Apache-2.0 examples** (expanding from 17 to **37 verified examples across 10 categories**, all integrated under `File → Open Example`):
  - **Full Simulated Annealing Suite (6 examples)**: Inorganic `Auto_T` (`PbSO4` free $\text{Pb}^{2+}$ + rigid $\text{SO}_4^{2-}$), 6-DOF Organic Z-Matrix Rigid Body SA, Fast Bragg-Intensity `Decompose(0.05)` SA ($\alpha$-Quartz), Dynamical Occupancy Merging `occ_merge` SA, Real-Space PDF $G(r)$ SA, and Manual-Temperature 2D Rastrigin Global Optimization.
  - **New Diffraction & Fitting Modalities**: Preferred Orientation (Brucite March–Dollase), Synchrotron Capillary + $\mu R$ Absorption, 5-Temperature Parametric Thermal Expansion ($\text{SrTiO}_3$, 300–700 K), External-Standard $K$-Factor QPA, Single-Peak `xo_Is` Triplet Fitting, Stephens Anisotropic Microstrain, Tetragonal Rutile LSI Indexing, Single-Crystal Anisotropic ADPs ($U_{ij}$), `only_penalties` + `AI_Anti_Bump` Energy Minimization, 3.2 nm Nanoparticle PDF Spherical Envelope, Joint X-Ray + CW Neutron Co-Refinement ($\text{BaTiO}_3$), White-Beam Neutron Laue (`.hkl-lam`), 2H-Co HCP Deformation Stacking Faults, and `fit_obj` Non-Diffraction Raman Curve Fitting.

---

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
