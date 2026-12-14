<div align="center">

# Crystra

**Open-Source Crystallographic Refinement Engine & Interactive Desktop Workbench**

*Declarative `.inp` Modeling · Symbolic Automatic Differentiation · C++20 / OpenMP Acceleration · PyQt6 + OpenGL Workbench*

[![Release](https://img.shields.io/badge/release-v0.1.0-4f46e5?style=flat-square)](https://github.com/louco999/crystra/releases/tag/v0.1.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-10b981?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3b82f6?style=flat-square)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-64748b?style=flat-square)](#installation)
[![Docs](https://img.shields.io/badge/manual-English%20Docs-0ea5e9?style=flat-square)](https://louco999.github.io/crystra/manual/)

**English** · [简体中文](./README_ZH.md) · [🌐 Bilingual Website (EN / 中文)](https://louco999.github.io/crystra/) · [📘 User Manual (EN)](https://louco999.github.io/crystra/manual/) · [🗺️ Roadmap](./ROADMAP.md)

<br/>

<img src="site/assets/images/workbench.png" alt="Crystra PyQt6 + OpenGL Desktop Workbench" width="92%"/>

</div>

---

## Overview

**Crystra** (*Crystallographic Refinement & Analysis*) is an open-source, cross-platform diffraction refinement suite uniting a declarative `.inp` modeling language, a symbolic expression engine with automatic differentiation, optional **C++20 / OpenMP** computational kernels, and an interactive **PyQt6 + PyOpenGL** desktop workbench.

Identical `.inp` scripts run interchangeably from the command line (`crystra`), Python API, or desktop GUI (`crystra-gui`). When the optional C++20 native extension is present, Crystra accelerates core laboratory Rietveld and QPA refinements by **2.3×–50.4×** relative to pure-Python and GSAS-II baselines; on machines without a C++ compiler, Crystra automatically falls back to its pure-Python / NumPy / SciPy backend with full numerical parity.

> **Scope of `v0.1.0`**: This inaugural release ships Crystra's rock-solid core refinement & analysis modalities. Complex experimental modules (stacking faults, PDF *G*(*r*), charge flipping / simulated annealing, WPPM, magnetic structures, TOF/Laue/EDXRD, and >50-phase parametric 3D surfaces) are intentionally deferred to **`v0.2.0`** while final full-corpus validation completes. See the [Feature Matrix & Roadmap](#v010-feature-scope--roadmap).

---

## Key Capabilities (`v0.1.0`)

- **Rietveld Structure Refinement**: Constant-wavelength X-ray & neutron powder diffraction, multi-phase & multi-histogram (`xdd`), Fundamental Parameters Approach (**FPA**) optical convolutions, empirical TCHZ / PV / Split-PV / Pearson VII peak profiles, March–Dollase and spherical-harmonics texture, and specimen absorption / displacement / zero-error corrections.
- **Pawley & Le Bail Decomposition**: Structure-free whole-pattern extraction (`hkl_Is`, `d_Is`, `xo_Is`, `fit_obj`, `yobs_eqn`).
- **Quantitative Phase Analysis (QPA)**: Hill–Howard MVW, Brindley spherical microabsorption, internal-standard / amorphous quantification, and inline algebraic chemical mass-balance restraints.
- **Microstructure Analysis**: Crystallite size (`LVol-IB`, `LVol-FWHM`), microstrain, and Stephens anisotropic broadening.
- **Powder Indexing & Single-Crystal Refinement**: LSI / *Lp*-Search indexing with space-group extinction screening; HKL4 / HKLF4 single-crystal refinement with full-matrix ADPs and twinning.
- **Rigid Bodies, Restraints & Fourier Maps**: Z-matrix / Cartesian rigid bodies, distance / angle / flatten restraints & penalties, and 3D Fourier electron-density synthesis.
- **Interactive Desktop Workbench (`crystra-gui`)**:
  - Live dynamic Rietveld fit animation with zero extra solver evaluations
  - Syntax-highlighted `.inp` editor with one-click **Send & Run** and lossless span-mapped `.out` writeback
  - Synchronized Parameter Tree & Grid, Peak Search, CIF Import & New-Run Wizards, Rigid-Body Editor
  - Real-time PyOpenGL 3D crystal structure & coordination-polyhedra viewer, 2D Waterfall, Correlation Matrix, Weight-% Pie Chart, and publication SVG / PDF / 300-DPI PNG / DOCX / CIF export

---

## Installation

Crystra supports **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux** on **Python 3.11–3.13**.

> Full cross-platform instructions (including Conda, `uv`, headless Linux HPC clusters, and compiler troubleshooting) are in the **[English User Manual — Installation Guide](https://louco999.github.io/crystra/manual/installation.html)**.

### Windows (10 / 11 x64)

**Option A — One-Click Desktop Installer (Recommended — No Python / No Command Line Needed):**
1. Download **[`Crystra-0.1.0-Windows-x64-Setup.exe`](https://github.com/louco999/crystra/releases/download/v0.1.0/Crystra-0.1.0-Windows-x64-Setup.exe)** from [GitHub Releases](https://github.com/louco999/crystra/releases/tag/v0.1.0).
2. Double-click to install — no Administrator rights required; creates Desktop & Start Menu shortcuts, associates `.inp` files, and bundles the PyQt6 + OpenGL GUI, C++20/OpenMP native engine, and ready-to-run examples (`File -> Open Example`).
3. Prefer a no-install portable folder? Download **[`Crystra-0.1.0-Windows-x64-Portable.zip`](https://github.com/louco999/crystra/releases/download/v0.1.0/Crystra-0.1.0-Windows-x64-Portable.zip)**, unzip anywhere, and double-click `Crystra.exe` (also includes `crystra-cli.exe`).

**Option B — Prebuilt Native C++20 Python Wheel (Python 3.12 x64, zero compiler needed):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-cp312-cp312-win_amd64.whl
```

**Option C — Universal Pure-Python Wheel (Python 3.11 / 3.12 / 3.13):**
```powershell
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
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
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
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
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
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

Run the bundled synthetic Corundum FPA Rietveld and 3-phase QPA examples:
```bash
# Validate syntax without solving
crystra check examples/corundum_fpa/corundum_fpa.inp

# Run Rietveld refinement (writes corundum_fpa.out)
crystra run examples/corundum_fpa/corundum_fpa.inp

# Run 3-phase Quantitative Phase Analysis (Corundum + Rutile + Zircon, Rwp ~ 3.83%, GoF ~ 1.00)
crystra run examples/multiphase_qpa/multiphase_quant.inp

# Launch the interactive desktop workbench
crystra-gui examples/multiphase_qpa/multiphase_quant.inp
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

## `v0.1.0` Feature Scope & Roadmap

| Modality / Feature | `v0.1.0` Status | Target Release |
| :--- | :---: | :---: |
| Rietveld Refinement (CW X-ray & Neutron, FPA / TCHZ / PV) | ✅ Included | `v0.1.0` |
| Pawley & Le Bail Whole-Pattern Decomposition | ✅ Included | `v0.1.0` |
| Quantitative Phase Analysis (Hill–Howard, Brindley, Amorphous, CAS) | ✅ Included | `v0.1.0` |
| Microstructure (Size / Strain / Stephens Anisotropic Broadening) | ✅ Included | `v0.1.0` |
| Powder Indexing (LSI / *Lp*-Search) & Single-Crystal Refinement | ✅ Included | `v0.1.0` |
| Rigid Bodies, Z-Matrices, Restraints & Fourier Density Maps | ✅ Included | `v0.1.0` |
| PyQt6 + PyOpenGL Desktop Workbench & Publication Exporters | ✅ Included | `v0.1.0` |
| Stacking Faults / Planar Disorder Modeling | 🚧 Deferred | `v0.2.0` |
| Pair Distribution Function (PDF / *G*(*r*)) Total Scattering | 🚧 Deferred | `v0.2.0` |
| Charge Flipping & Simulated Annealing (`Auto_T`) / GRS-MD | 🚧 Deferred | `v0.2.0` |
| Whole Powder Pattern Modelling (WPPM) | 🚧 Deferred | `v0.2.0` |
| Magnetic Structure Refinement (Shubnikov / *k*-vector) | 🚧 Deferred | `v0.2.0` |
| Neutron TOF, Polychromatic Laue & EDXRD | 🚧 Deferred | `v0.2.0` |
| Large Parametric 3D Multi-Surface Refinement (>50 Phases) | 🚧 Deferred | `v0.2.0` |

See [`ROADMAP.md`](./ROADMAP.md) for upcoming milestones.

---

## Documentation

- 🌐 **Project Website (English / 中文)**: https://louco999.github.io/crystra/
- 📘 **Complete User Manual (English Only)**: https://louco999.github.io/crystra/manual/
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
  version = {0.1.0},
  url     = {https://github.com/louco999/crystra}
}
```
