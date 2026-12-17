<div align="center">

# Crystra AI Edition (`AI-0.3.0`)

**Open-Source Crystallographic Refinement Engine, Interactive Workbench & Physics-Grounded AI Coach**

*Declarative `.inp` Modeling · C++20 / OpenMP Acceleration · PyQt6 + OpenGL Workbench · Multi-API AI Coach & Operator*

[![AI Release](https://img.shields.io/badge/AI%20Edition-AI--0.3.0-7c3aed?style=flat-square)](https://github.com/louco999/crystra/releases/tag/AI-0.3.0)
[![Classic Release](https://img.shields.io/badge/Classic-v0.3.0-4f46e5?style=flat-square)](https://github.com/louco999/crystra/releases/tag/v0.3.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-10b981?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3b82f6?style=flat-square)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-64748b?style=flat-square)](#installation)
[![AI Guide](https://img.shields.io/badge/guide-AI%20Coach%20Docs-0ea5e9?style=flat-square)](./docs/AI_COACH_GUIDE.md)

**English** · [简体中文](./README_ZH.md) · [🤖 AI Coach Guide](./docs/AI_COACH_GUIDE.md) · [🧠 External Agent Skill (`SKILL.md`)](./skills/crystra/SKILL.md) · [📘 User Manual (EN)](https://louco999.github.io/crystra/manual/) · [📂 Categorized Examples (38)](./examples/README.md)

<br/>

<img src="site/assets/images/workbench_ai.png" alt="Crystra AI-0.3.0 PyQt6 + OpenGL Desktop Workbench with Physics-Grounded AI Coach" width="94%"/>

</div>

---

## Overview

**Crystra** (*Crystallographic Refinement & Analysis*) is an open-source, cross-platform diffraction refinement suite uniting a declarative `.inp` modeling language, a symbolic expression engine with automatic differentiation, optional **C++20 / OpenMP** computational kernels, and an interactive **PyQt6 + PyOpenGL** desktop workbench.

Identical `.inp` scripts run interchangeably from the command line (`crystra` or `python -m crystra`), Python API, or desktop GUI (`crystra-gui`). When the optional C++20 native extension is present, Crystra accelerates core laboratory Rietveld and QPA refinements by **2.3×–50.4×** relative to pure-Python and GSAS-II baselines; on machines without a C++ compiler, Crystra automatically falls back to its pure-Python / NumPy / SciPy backend with full numerical parity.

> **New in `AI-0.3.0` — Physics-Grounded AI Coach, Multi-API Software Operator & Crystra Skill Pack** (maintained in parallel with Classic [`v0.3.0`](https://github.com/louco999/crystra/releases/tag/v0.3.0) on `main`, side-by-side installable!):
> - **Model-Agnostic Multi-API Connector**: Connect **Google Gemini**, **OpenAI**, **DeepSeek**, **Alibaba Qwen (DashScope)**, **Anthropic Claude**, **Custom OpenAI-Compatible** (Kimi/GLM/OpenRouter/vLLM), or **Local Ollama** via `AI -> API Provider & Mode Settings...` (pure-stdlib HTTP, zero heavy dependencies).
> - **Deterministic Physical Sanity & BVS Monitor (100% Offline)**: Automatically checks `Beq` bounds, `occ`–`Beq` co-refinement traps, `Zero_Error`/displacement/background order, symmetry-expanded interatomic distances, **Shannon ionic radii**, **Brown–Altermatt BVS**, and positive residual unindexed peak spikes on every `.inp` sync and refinement.
> - **Three Modes**: **Socratic Coach** (4 JCE pedagogical guardrails, read-only), **Explainer & Q&A** (errors, menus & `.inp` syntax), and **AI Operator** (syntax-checked `.inp` patch preview/apply with undo, refinement execution, view control, and post-fit physical verification).
> - **Built-in & Exportable Agent Skill**: 5 modular runtime skills (`src/crystra/ai/skills/`) plus standalone [`skills/crystra/SKILL.md`](./skills/crystra/SKILL.md) (`crystra skill export`) so any LLM or external AI agent learns Crystra accurately. See **[AI Coach Guide](./docs/AI_COACH_GUIDE.md)**.

---

## Key Capabilities (`v0.3.0`)

- **Rietveld Structure Refinement**: Constant-wavelength X-ray & neutron powder diffraction, multi-phase & multi-histogram (`xdd`), Fundamental Parameters Approach (**FPA**) optical convolutions, empirical TCHZ / PV / Split-PV / Pearson VII peak profiles, March–Dollase and spherical-harmonics texture, and specimen absorption / displacement / zero-error corrections.
- **Pawley & Le Bail Decomposition**: Structure-free whole-pattern extraction (`hkl_Is`, `lebail 1`, `d_Is`, `xo_Is`, `fit_obj`, `yobs_eqn`).
- **Quantitative Phase Analysis (QPA)**: Hill–Howard MVW, Brindley spherical microabsorption, internal-standard / amorphous quantification (`weight_percent_amorphous`, `spiked_phase_measured_weight_percent`), K-factor, and inline algebraic chemical mass-balance restraints.
- **Microstructure & WPPM**: Double-Voigt crystallite size (`LVol-IB`, `LVol-FWHM`), microstrain, Stephens anisotropic broadening, and **Whole Powder Pattern Modelling (`WPPM_Sphere_Ln_Normal`)**.
- **Powder Indexing & Single-Crystal Refinement**: LSI / *Lp*-Search indexing with zero-shift refinement and space-group screening; HKL4 / HKLF4 single-crystal refinement with full-matrix ADPs, Flack parameter, and twinning.
- **Ab-Initio Structure Solution, Rigid Bodies & Restraints**: Dual-space **Charge Flipping** (3D FFT + tangent formula + peak picking), **Simulated Annealing (`Auto_T`) & GRS-MD**, Z-matrix / Cartesian rigid bodies, distance / angle / flatten restraints & penalties, and 3D Fourier electron-density synthesis.
- **Pair Distribution Function (PDF / *G*(*r*))**: Real-space total-scattering refinement (`pdf_data`, `pdf_zero`, `pdf_convolute`, instrumental $Q_{\text{damp}}$ envelopes, correlated atomic motion).
- **Magnetic Diffraction & Non-CW Geometries**: All 1,651 **Shubnikov magnetic space groups** (`mag_space_group`, `mag_only`, `MM_CrystalAxis_Refine`), multi-bank **Neutron Time-of-Flight (`TOF_XYE`)**, polychromatic **Laue**, and **EDXRD**.
- **Stacking Faults & Planar Disorder**: Explicit supercells and Markov-chain layer transition matrices (`generate_stack_sequences`, `Transition`, `match_transition_matrix_stats`).
- **Interactive Desktop Workbench (`crystra-gui`)**:
  - Live dynamic Rietveld fit animation with zero extra solver evaluations
  - Syntax-highlighted `.inp` editor with one-click **Send & Run** and lossless span-mapped `.out` writeback
  - Categorized **File → Open Example** menu spanning all 10 crystallographic categories (37 verified examples)
  - Synchronized Parameter Tree & Grid, Peak Search, CIF Import & New-Run Wizards, Rigid-Body Editor
  - Real-time PyOpenGL 3D crystal structure & coordination-polyhedra viewer, 2D Waterfall, Correlation Matrix, Weight-% Pie Chart, and publication SVG / PDF / 300-DPI PNG / DOCX / CIF / FCF export

---

## Categorized Examples Library (10 Categories · 37 Verified Examples)

All examples under [`examples/`](./examples/README.md) are **100% original Apache-2.0 datasets** verified in both Native C++20 and Pure-Python CI. Open any category directly inside the desktop GUI (**File → Open Example**) or run from the CLI:

| Category | Directory | Bundled Examples |
| :--- | :--- | :--- |
| **01. Rietveld** | [`examples/01_rietveld/`](./examples/01_rietveld/) | Corundum FPA, $\alpha$-Quartz TCHZ, Preferred Orientation (Brucite MD), Synchrotron Capillary $+\mu R$, Parametric Multi-T Thermal Expansion ($\text{SrTiO}_3$, 5 temps) |
| **02. Quantitative QPA** | [`examples/02_quantitative_qpa/`](./examples/02_quantitative_qpa/) | 3-Phase FPA QPA (48/32/20 wt%), Internal-Standard Amorphous QPA, External-Standard $K$-Factor Absolute QPA |
| **03. Pawley, Le Bail & Peaks** | [`examples/03_pawley_lebail/`](./examples/03_pawley_lebail/) | Corundum Pawley (`hkl_Is`), Rutile Le Bail (`lebail 1`), Single-Peak Fitting (`xo_Is` Triplet) |
| **04. Microstructure & WPPM** | [`examples/04_microstructure_wppm/`](./examples/04_microstructure_wppm/) | Nanocrystalline $\text{CeO}_2$ Size–Strain, WPPM Lognormal Spheres, Anisotropic Microstrain (`Stephens`) |
| **05. Indexing & Single Crystal** | [`examples/05_indexing_single_crystal/`](./examples/05_indexing_single_crystal/) | Silicon Cubic LSI Indexing, Rutile Tetragonal LSI Indexing, Corundum HKLF4, Single-Crystal Anisotropic ADPs ($U_{ij}$) |
| **06. Solution, SA & Rigid Bodies** | [`examples/06_structure_solution_rigid/`](./examples/06_structure_solution_rigid/) | **Simulated Annealing** (`Auto_T` Inorganic $\text{PbSO}_4$, Organic Rigid-Body Z-Matrix, Fast `Decompose`, `occ_merge`), Charge Flipping, Restraints, Z-Matrix Rigid Body, `only_penalties` Energy Minimization |
| **07. PDF Total Scattering** | [`examples/07_pdf_total_scattering/`](./examples/07_pdf_total_scattering/) | Bulk $\text{CeO}_2$ $G(r)$, **Real-Space PDF Simulated Annealing (`Auto_T`)**, Nanoparticle Spherical Envelope ($3.2\text{ nm}$ $\text{CeO}_2$) |
| **08. Magnetic, Neutron & Laue** | [`examples/08_magnetic_and_tof/`](./examples/08_magnetic_and_tof/) | 2-Bank Neutron TOF ($\text{CeO}_2$), $Pnma$ Antiferromagnet (`62.441`), Joint X-Ray + Neutron CW ($\text{BaTiO}_3$), White-Beam Neutron Laue (`.hkl-lam`) |
| **09. Stacking Faults** | [`examples/09_stacking_faults/`](./examples/09_stacking_faults/) | FCC/HCP Stacking-Fault Disorder, HCP Deformation Stacking Faults (2H-Co) |
| **10. General Fitting & Global Opt** | [`examples/10_general_fitting/`](./examples/10_general_fitting/) | General Curve Fitting (`fit_obj` Raman Doublet), Manual-Temperature SA Global Optimization (2D Rastrigin) |

See [`examples/README.md`](./examples/README.md) for the complete parameter & expected-$R_{\text{wp}}$ catalog.

---

## Installation

Crystra supports **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux** on **Python 3.11–3.13**.

> Full cross-platform instructions (including Conda, `uv`, headless Linux HPC clusters, and compiler troubleshooting) are in the **[English User Manual — Installation Guide](https://louco999.github.io/crystra/manual/installation.html)**.

### Windows (10 / 11 x64)

**Option A — One-Click Desktop Installer (Recommended — No Python / No Command Line Needed):**
1. **AI Edition (`AI-0.3.0`, side-by-side installable with Classic):** Download **[`Crystra-AI-0.3.0-Windows-x64-Setup.exe`](https://github.com/louco999/crystra/releases/download/AI-0.3.0/Crystra-AI-0.3.0-Windows-x64-Setup.exe)** or **[`Crystra-AI-0.3.0-Windows-x64-Portable.zip`](https://github.com/louco999/crystra/releases/download/AI-0.3.0/Crystra-AI-0.3.0-Windows-x64-Portable.zip)** from [AI-0.3.0 Release](https://github.com/louco999/crystra/releases/tag/AI-0.3.0).
2. **Classic Edition (`v0.3.0`, without AI Coach dock):** Download from [v0.3.0 Release](https://github.com/louco999/crystra/releases/tag/v0.3.0).
3. Double-click to install — no Administrator rights required; creates Desktop & Start Menu shortcuts and bundles the PyQt6 + OpenGL GUI, AI Coach & Physical Sanity Monitor, C++20/OpenMP native engine, and all categorized examples (`File -> Open Example`).

**Option B — Prebuilt Native C++20 Python Wheel (Python 3.12 x64, zero compiler needed):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-cp312-cp312-win_amd64.whl
```

**Option C — Universal Pure-Python Wheel (Python 3.11 / 3.12 / 3.13):**
```powershell
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
```

**Option D — From Source (with optional C++20 Native Build via MSYS2 Clang64 or MSVC):**
```powershell
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify   # optional C++20/OpenMP acceleration
```

### macOS (Apple Silicon M1–M4 & Intel)

**Out-of-the-Box Install (Pure-Python Backend):**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
```

**Optional C++20 / OpenMP Native Acceleration (via Homebrew):**
```bash
brew install cmake ninja eigen libomp
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

### Linux (Ubuntu / Debian / Fedora / HPC)

**1. Install Qt6 / OpenGL system runtime libraries (for `crystra-gui`):**
```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y libgl1 libegl1 libxkbcommon0 libxcb-cursor0

# Fedora / RHEL
sudo dnf install -y mesa-libGL mesa-libEGL libxkbcommon xcb-util-cursor
```

**2. Install Crystra:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
```

**3. Optional C++20 / OpenMP Native Build:**
```bash
# Ubuntu / Debian: sudo apt install -y build-essential cmake ninja-build libeigen3-dev libomp-dev
# Fedora / RHEL:   sudo dnf install -y gcc-c++ cmake ninja-build eigen3-devel libomp-devel
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

> **Headless HPC / SSH Servers**: Run `crystra run` / `crystra batch` directly without a display server. To force the pure-Python backend on any OS, set `CRYSTRA_DISABLE_NATIVE=1`.

---

## Quick Start

Verify your installation and active backend:
```bash
crystra info
```

Run any of the categorized examples from CLI or open them inside the desktop workbench:
```bash
# Validate syntax without solving
crystra check examples/01_rietveld/corundum_fpa/corundum_fpa.inp

# Run Rietveld FPA refinement (writes corundum_fpa.out)
crystra run examples/01_rietveld/corundum_fpa/corundum_fpa.inp

# Run 3-phase Quantitative Phase Analysis (Corundum + Rutile + Zircon, Rwp ~ 3.84%, GoF ~ 1.02)
crystra run examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp

# Run Real-Space PDF G(r) refinement on CeO2
crystra run examples/07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp

# Launch the interactive desktop workbench
crystra-gui examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp
```

---

## Verified Performance Benchmarks

Measured serially on an AMD Ryzen 7 4800H workstation (4-thread cap, median of 5 runs after 1 warmup) against GSAS-II (v5.11.2) on identical observed diffraction arrays:

| Standard Workload | Modality (Pts / Params) | Crystra C++20 Warm | Crystra Cold CLI | GSAS-II Warm | Speedup (Warm) | Peak RSS | $R_{\mathrm{wp}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\alpha\text{-}\mathrm{Al}_2\mathrm{O}_3$ (Corundum) | FPA Rietveld (5,851 / 18) | **0.28 s** | 1.23 s | 10.33 s | **36.4×** | 73.4 MB | 9.95% |
| $\mathrm{PbSO}_4$ (Anglesite) | FPA Rietveld (6,001 / 31) | **0.75 s** | 1.73 s | 38.04 s | **50.4×** | 82.4 MB | 8.44% |
| $\mathrm{ZrO}_2$ (3-Phase QPA) | Brindley QPA (5,251 / 15) | **2.82 s** | 4.27 s | 18.55 s | **6.6×** | 99.4 MB | 7.62% |
| $\mathrm{Y}_2\mathrm{O}_3$ (Dynamic $\lambda$) | FPA Rietveld (6,501 pts) | **13.71 s** | 18.08 s | 31.91 s | **2.3×** | 167.3 MB | 6.17% |
| Single-Crystal ADPs | HKL4 (6,118 refls / 389 p) | **3.58 s** | — | — | **18.6×** vs Py | 139.2 MB | 17.31% |
| Cimetidine Pawley | Pawley (7,699 / 954 p) | **45.80 s** | — | — | **1.55×** vs Py | 525.6 MB | 5.74% |

Independent structural cross-validation against GSAS-II confirms unit-cell agreement strictly `< 0.07%` across all refined phases (`0.007%–0.062%`) and heavy-atom coordinate agreement within `0.00002–0.0006` fractional units.

---

## `v0.3.0` Feature Matrix

| Modality / Feature | Status | Shipped In |
| :--- | :---: | :---: |
| Rietveld Refinement (CW X-ray & Neutron, FPA / TCHZ / PV) | ✅ Included | `v0.1.0` |
| Pawley & Le Bail Whole-Pattern Decomposition | ✅ Included | `v0.1.0` |
| Quantitative Phase Analysis (Hill–Howard, Brindley, Amorphous, K-Factor, CAS) | ✅ Included | `v0.1.0` |
| Microstructure (Size / Strain / Stephens Anisotropic Broadening) | ✅ Included | `v0.1.0` |
| Powder Indexing (LSI / *Lp*-Search) & Single-Crystal Refinement | ✅ Included | `v0.1.0` |
| Rigid Bodies, Z-Matrices, Restraints & Fourier Density Maps | ✅ Included | `v0.1.0` |
| PyQt6 + PyOpenGL Desktop Workbench & Publication Exporters | ✅ Included | `v0.1.0` |
| Stacking Faults / Planar Disorder Modeling (Markov & Supercells) | ✅ Included | **`v0.2.0`** |
| Pair Distribution Function (PDF / *G*(*r*)) Total Scattering | ✅ Included | **`v0.2.0`** |
| Charge Flipping & Simulated Annealing (`Auto_T`) / GRS-MD | ✅ Included | **`v0.2.0`** |
| Whole Powder Pattern Modelling (WPPM) | ✅ Included | **`v0.2.0`** |
| Magnetic Structure Refinement (1,651 Shubnikov Groups / *k*-Vector) | ✅ Included | **`v0.2.0`** |
| Neutron TOF, Polychromatic Laue & EDXRD | ✅ Included | **`v0.2.0`** |
| Large-Scale Parametric 3D Multi-Surface Refinement (>50 Phases) | ✅ Included | **`v0.2.0`** |

See [`ROADMAP.md`](./ROADMAP.md) for upcoming `v1.0.0` milestones.

---

## Documentation

- 🌐 **Project Website (English / 中文)**: https://louco999.github.io/crystra/
- 📘 **Complete User Manual (English Only)**: https://louco999.github.io/crystra/manual/
- 📂 **Categorized Examples Catalog**: [`examples/README.md`](./examples/README.md)
- 📄 **Offline Markdown Manual**: [`docs/USER_MANUAL.md`](./docs/USER_MANUAL.md)

---

## Citation & License

Crystra is released under the **[Apache License 2.0](./LICENSE)** (see [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)).

If you use Crystra in published research, please cite:
```bibtex
@software{crystra2026,
  title   = {Crystra: An Open-Source C++20/Python Crystallographic Refinement Engine and Desktop Workbench},
  author  = {Louco and Crystra Contributors},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/louco999/crystra}
}
```
