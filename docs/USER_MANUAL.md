# Crystra v0.3.0 — User Manual (English)

> **Online Interactive Manual**: [https://louco999.github.io/crystra/manual/](https://louco999.github.io/crystra/manual/)  
> **Bilingual Project Homepage (EN / 中文)**: [https://louco999.github.io/crystra/](https://louco999.github.io/crystra/)

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Cross-Platform Installation (Windows, macOS, Linux)](#2-cross-platform-installation)
3. [Quick Start (5-Minute First Refinement)](#3-quick-start)
4. [Command-Line Interface (CLI) Reference](#4-cli-reference)
5. [Desktop Workbench (`crystra-gui`) Guide](#5-desktop-workbench-guide)
6. [Declarative `.inp` Script & Macro Reference](#6-inp-script--macro-reference)
7. [Worked Tutorials](#7-worked-tutorials)
8. [v0.3.0 Feature Scope, Roadmap & FAQ](#8-feature-scope-roadmap--faq)

---

## 1. Overview & Architecture

**Crystra** (*Crystallographic Refinement & Analysis*) is an open-source crystallographic refinement engine and interactive PyQt6 + OpenGL desktop workbench licensed under **Apache-2.0**.

### Core Design Principles
- **Single Source of Truth**: Identical `.inp` refinement scripts run interchangeably across the headless CLI (`crystra`), Python API (`crystra.solver.runner.run_inp`), and PyQt6 desktop workbench (`crystra-gui`).
- **Declarative Modeling with Symbolic Automatic Differentiation**: A two-phase macro preprocessor and scoped parser lower `.inp` scripts, parameter constraints, and user-defined algebraic equations into a bytecode virtual machine supporting exact forward-mode dual-number differentiation.
- **Optional C++20 / OpenMP Native Acceleration**: Hot-path diffraction convolutions, structure-factor summation, Jacobian assembly, and Levenberg–Marquardt normal equations are accelerated by compiled C++20 + Eigen + OpenMP kernels (`crystra._native`). On platforms where the native extension has not been compiled, Crystra automatically falls back to its pure-Python / NumPy / SciPy backend with numerical parity.
- **Lossless Span-Mapped `.out` Writeback**: Completed refinements update refined values, ESDs, bound tags, and fit indices directly onto original source character spans while preserving comments, macros, `#define` guards, and formatting.

---

## 2. Cross-Platform Installation

Crystra supports **Python 3.11, 3.12, and 3.13** across **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux**.

### 2.1 Windows (10 / 11 x64)

#### Option A — Standalone Windows Desktop Installer (Recommended — No Python / No Command Line Needed)
1. Download **`Crystra-0.3.0-Windows-x64-Setup.exe`** from the [GitHub Release page](https://github.com/louco999/crystra/releases/tag/v0.3.0).
2. Double-click the installer and follow the setup wizard (per-user install by default, no Administrator privileges required). It creates Desktop and Start Menu shortcuts, registers `.inp` file associations, and bundles the complete PyQt6 + OpenGL desktop workbench, precompiled C++20/OpenMP native kernels, and all 37 categorized tutorials (`File -> Open Example`).
3. Prefer a portable ZIP with no installer? Download **`Crystra-0.3.0-Windows-x64-Portable.zip`**, extract it anywhere, and double-click `Crystra.exe` (the standalone CLI `crystra-cli.exe` is included in the same folder).

#### Option B — Prebuilt Native C++20 Python Wheel (Python 3.12 x64)
Includes precompiled C++20/OpenMP binaries (`_core.cp312-win_amd64.pyd`, `libc++.dll`, `libomp.dll`, `libunwind.dll`) — **no C++ compiler required**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-cp312-cp312-win_amd64.whl
crystra info
```

#### Option C — Universal Pure-Python Wheel (Python 3.11 / 3.12 / 3.13)
Works out-of-the-box on any Python 3.11–3.13 environment using the pure-Python/NumPy/SciPy engine:

```powershell
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
```

#### Option D — Build C++20 Native Extension from Source on Windows
Using **MSYS2 CLANG64** (recommended for fastest OpenMP/AVX2 performance):

```powershell
# Inside MSYS2 CLANG64 terminal:
pacman -S --needed mingw-w64-clang-x86_64-clang mingw-w64-clang-x86_64-cmake mingw-w64-clang-x86_64-ninja mingw-w64-clang-x86_64-eigen3 mingw-w64-clang-x86_64-llvm-openmp

# Back in Windows PowerShell (with your Python venv active):
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

Or with **Visual Studio Build Tools (MSVC)** + Eigen3:
```powershell
python tools/build_native.py --msvc --eigen-dir C:\path\to\eigen3\cmake --verify
```

---

### 2.2 macOS (Apple Silicon M1–M4 & Intel x86_64)

#### Quick Install (Pure-Python Engine — Zero Compiler Setup)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
crystra info
```

#### Enable C++20 / OpenMP Native Acceleration (Homebrew)
Crystra's CMake configuration automatically disables x86-only `-mavx2` on Apple Silicon (`arm64`) and detects Homebrew `libomp` and `eigen`:

```bash
xcode-select --install
brew install cmake ninja eigen libomp

git clone https://github.com/louco999/crystra.git
cd crystra
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[native]"
python tools/build_native.py --verify
```

---

### 2.3 Linux (Ubuntu / Debian / Fedora / Arch / HPC Clusters)

#### 1. System Runtime Libraries (Required for Desktop GUI `crystra-gui`)
```bash
# Ubuntu / Debian
sudo apt update
sudo apt install -y libgl1 libegl1 libxkbcommon0 libxcb-cursor0

# Fedora / RHEL / Rocky Linux
sudo dnf install -y mesa-libGL mesa-libEGL libxkbcommon xcb-util-cursor

# Arch Linux
sudo pacman -S --needed mesa libxkbcommon xcb-util-cursor
```

#### 2. Install Crystra
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
```

#### 3. Compile Optional C++20 / OpenMP Native Acceleration
```bash
# Ubuntu / Debian
sudo apt install -y build-essential cmake ninja-build libeigen3-dev libomp-dev

# Fedora / RHEL
sudo dnf install -y gcc-c++ cmake ninja-build eigen3-devel libomp-devel

git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

> **Note for older CPUs / HPC login nodes**: If compiling for heterogeneous cluster nodes without AVX2, pass `--no-avx2`:
> ```bash
> python tools/build_native.py --no-avx2 --verify
> ```

---

### 2.4 Environment Variables & Thread Control

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `CRYSTRA_DISABLE_NATIVE` | unset | Set to `1` to force pure-Python / NumPy / SciPy execution (useful for debugging or parity verification). |
| `OMP_NUM_THREADS` | `4` | Caps OpenMP thread count for native C++20 kernels (recommended: `2`–`4`). |
| `QT_QPA_PLATFORM` | OS default | Set to `offscreen` when running GUI smoke tests on headless Linux servers. |

---

## 3. Quick Start

After installation, check your runtime configuration:
```bash
crystra info
```

Clone or download the bundled `examples/` folder and run your first refinement:

```bash
# 1. Validate script syntax and data files without refining
crystra check examples/01_rietveld/corundum_fpa/corundum_fpa.inp

# 2. Run Fundamental Parameters Approach (FPA) Rietveld refinement on Corundum
crystra run examples/01_rietveld/corundum_fpa/corundum_fpa.inp

# 3. Run 3-phase Quantitative Phase Analysis (Corundum + Rutile + Zircon)
crystra run examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp

# 4. Run Real-Space PDF G(r) refinement on CeO2
crystra run examples/07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp

# 5. Launch the interactive PyQt6 + OpenGL desktop workbench
crystra-gui examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp
```

### Python API Quick Start
```python
from pathlib import Path
from crystra.solver.runner import run_inp

res = run_inp(Path("examples/01_rietveld/corundum_fpa/corundum_fpa.inp"), write_outputs=True)
print(f"Converged={res.converged}  Rwp={res.r_wp:.4f}%  GoF={res.gof:.4f}  Iters={res.iters_run}")
```

---

## 4. CLI Reference

Crystra installs two command-line executables: `crystra` (headless engine) and `crystra-gui` (desktop workbench).

### `crystra --version`
Print the installed Crystra version (`crystra 0.3.0`). You can also invoke the CLI via `python -m crystra`.

### `crystra info`
Print version, Python version, OS/CPU architecture, whether the C++20 native kernel is enabled or in pure-Python fallback, OpenMP thread cap, and active `v0.2.0` modalities.

### `crystra check <file.inp>`
Preprocess, parse, validate equations/constraints, and verify referenced diffraction scan files without running optimization. Returns exit code `0` on success.

### `crystra run <file.inp> [options]`
Execute refinement and write the updated `.out` file.
- `--iters N`: Override the iteration limit defined in the `.inp` file (`N >= 0`).
- `--out PATH`: Write output to a custom `.out` path instead of `<stem>.out`.
- `--no-system-hooks`: Disable `system_before_save_OUT` / `system_after_save_OUT` shell commands for untrusted scripts.

### `crystra batch <pattern1> [pattern2 ...]`
Batch-execute multiple `.inp` files matching one or more glob patterns (supports `--iters` and `--no-system-hooks`).

### `crystra-gui [file.inp | file.cif | scan.xye]`
Launch the desktop workbench, optionally pre-loading an `.inp` script, `.cif` crystal structure, or raw diffraction scan.

---

## 5. Desktop Workbench Guide

Launching `crystra-gui` opens a Multiple-Document Interface (MDI) workspace with synchronized views:

1. **Integrated `.inp` Editor & Live Writeback**:
   - Full `.inp` syntax highlighting, line numbers, brace matching, and inline parse-error diagnostics.
   - Click **Send & Run** (or press `F5`) to send editor text directly to the solver without manually saving first.
   - Upon normal completion, refined values, ESDs, and fit statistics are written back onto exact character spans inside one atomic Undo step (with optional auto-save to disk).
2. **Interactive Scan Plot Window**:
   - High-speed PyQtGraph display of observed ($Y_{\mathrm{obs}}$), calculated ($Y_{\mathrm{calc}}$), background, difference ($Y_{\mathrm{obs}} - Y_{\mathrm{calc}}$), and phase-colored Bragg reflection ticks.
   - Live dynamic animation during refinement (**Animate** toggle) reuses solver arrays with zero extra forward evaluations.
   - Switch X-axis seamlessly among $2\theta$, $d$-spacing ($\text{\AA}$), and $Q$ ($\text{\AA}^{-1}$); toggle linear/sqrt/log Y-scale and cumulative $\chi^2$ curves.
3. **Parameter Tree & Sortable Parameter Grid**:
   - Synchronized hierarchical browser of global, `xdd`, phase, and site parameters.
   - Toggle refinement flags (`@`) or edit initial values directly in the grid and sync back to the `.inp` editor.
4. **Fit Control Dock**:
   - Start, Pause, Resume, Single-Step, Stop, Break Cycle, and Fit Zoomed Range controls backed by a thread-safe worker.
   - Live $R_{\mathrm{wp}}$ convergence curve and console log.
5. **3D OpenGL Crystal Structure Viewer**:
   - Hardware-accelerated PyOpenGL rendering of unit cells, atoms colored by element, covalent bonds, coordination polyhedra, Bragg plane normals, and 3D Fourier electron-density clouds.
6. **Analytical Diagnostics & Wizards**:
   - **CIF Import Wizard**: Preview `.cif` symmetry, cell, and sites; insert clean `str` blocks directly into `.inp`.
   - **New Run Wizard**: Generate a starter `.inp` from a scan file, radiation choice (`CuKa5`, `CuKa1`, `CuKa2`, `MoKa2`, `CoKa3`, `Neutron`), profile (`TCHZ`, `FP`, `PV`), background order, and optional CIF.
   - **Peak Search Dialog**, **Rigid Body Editor**, **2D Waterfall Plot**, **Parameter Correlation Matrix**, and **Weight-% QPA Pie Chart**.
7. **Publication Exporters**:
   - Export vector **SVG / PDF** plots, **300-DPI PNG** figures, structured **DOCX** refinement reports, **CSV** parameter/pattern tables, **CIF** refined structures, and **FCF** reflection tables.

---

## 6. `.inp` Script & Macro Reference

Crystra implements an independent declarative `.inp` language compatible with standard crystallographic refinement conventions.

### 6.1 Comments, Macros & Preprocessor
- Single-line comment: `' comment text`
- Multi-line comment: `/* ... */`
- Conditional definitions: `#define NAME`, `#ifdef NAME ... #else ... #endif`, `#include "file.inc"`
- Parametric macros: `macro MyMacro(a, b) { ... }`

### 6.2 Parameters & Symbolic Constraints
- Fixed value: `a 4.758`
- Refined anonymous parameter: `a @ 4.758`
- Named refined parameter: `prm !cell_a 4.758` (fixed with `!`) or `prm cell_a 4.758` (refined)
- Algebraic equation: `c = 2.73 * cell_a;`
- Explicit bounds: `min 4.5 max 5.0`

### 6.3 Core Document Hierarchy
```text
iters 50
xdd "sample.xye"
    x_calculation_step 0.01
    CuKa5(0.001)
    bkg @ 20 0 0 0 0 0
    Zero_Error(@, 0.0)
    LP_Factor(26.4)
    str
        phase_name "Corundum"
        space_group "R-3c"
        a @ 4.758  c @ 12.991
        al 90  be 90  ga 120
        scale @ 0.0005
        CS_L(@, 200)
        Strain_G(@, 0.05)
        site Al1  x 0  y 0  z @ 0.3522  occ Al+3 1  beq @ 0.4
        site O1   x @ 0.3064  y 0  z 0.25  occ O-2 1  beq @ 0.5
```

### 6.4 Supported Peak Profiles & Modalities (`v0.3.0`)
- **Fundamental Parameters Approach (FPA)**: `Simple_Axial_Model(...)`, `Full_Axial_Model(...)`, `Divergence(...)`, `Slit_Width(...)`, `Specimen_Displacement(...)`, `Absorption(...)`, `CuKa5(...)`, `CuKa2(...)`, `MoKa2(...)`
- **Empirical Profiles**: `TCHZ_Peak_Type(...)`, `PV_Peak_Type(...)`, `SPV_Peak_Type(...)`, `P_VII_Peak_Type(...)`
- **Microstructure & WPPM**: `CS_L(...)`, `CS_G(...)`, `Strain_L(...)`, `Strain_G(...)`, `LVol_FWHM_CS_G_L(...)`, Stephens anisotropic microstrain macros, `WPPM_Sphere_Ln_Normal(...)`
- **Preferred Orientation**: `PO(@, 1.0, , h k l)` (March–Dollase) and `PO_Spherical_Harmonics(sh, order)`
- **Phase & Geometry Modes**: `str` (Rietveld), `hkl_Is` (Pawley / `lebail 1` Le Bail), `d_Is`, `xo_Is`, `fit_obj`, `yobs_eqn`, `xdd_scr` (single crystal / Laue), `load index_th2` / `load index_d` (powder indexing), `pdf_data` (real-space PDF $G(r)$), `TOF_XYE` (neutron TOF), `mag_space_group` / `mag_only` (Shubnikov magnetic structures), `charge_flipping` (ab-initio structure solution), `generate_stack_sequences` (Markov stacking faults)
- **Restraints & Rigid Bodies**: `Distance_Restrain(...)`, `Angle_Restrain(...)`, `Flatten(...)`, `penalty = ...;`, `rigid { z_matrix ... / Point_for_site(...) Rotate_about_axies(...) Translate(...) }`
- **Fourier Synthesis**: `fourier_map` (`Fobs`, `Fcalc`, `Fobs_minus_Fcalc`)

---

## 7. Worked Tutorials (10 Categories · 37 Verified Examples)

All 37 tutorial inputs are organized into 10 numbered crystallographic categories under `examples/` (see [`examples/README.md`](../examples/README.md)) and accessible via **File → Open Example** in `crystra-gui`.

### Category 01 — Rietveld Refinement (`examples/01_rietveld/`)
```bash
crystra run examples/01_rietveld/corundum_fpa/corundum_fpa.inp
crystra run examples/01_rietveld/quartz_tchz/quartz_tchz.inp
crystra run examples/01_rietveld/preferred_orientation_brucite/brucite_po.inp
crystra run examples/01_rietveld/synchrotron_capillary_ceo2/ceo2_synchrotron.inp
crystra run examples/01_rietveld/parametric_thermal_expansion/srtio3_parametric.inp
```
Covers FPA optics ($\alpha\text{-Al}_2\text{O}_3$), empirical TCHZ ($\alpha$-Quartz), March–Dollase basal texture (Brucite), synchrotron capillary $\mu R$ absorption ($\lambda = 0.4132\text{ \AA}$), and simultaneous 5-temperature (`300–700 K`) parametric thermal-expansion refinement of $\mathrm{SrTiO}_3$.

### Category 02 — Quantitative Phase Analysis (`examples/02_quantitative_qpa/`)
```bash
crystra run examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp
crystra run examples/02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp
crystra run examples/02_quantitative_qpa/external_standard_kfactor/kfactor_qpa.inp
```
Covers 3-phase FPA Hill–Howard QPA (48/32/20 wt%), internal-standard spiked amorphous QPA (30 wt% amorphous), and O'Connor–Raven external-standard $K$-factor absolute QPA (45/30/25 wt%, no spiking required).

### Category 03 — Pawley, Le Bail & Single-Peak Decomposition (`examples/03_pawley_lebail/`)
```bash
crystra run examples/03_pawley_lebail/corundum_pawley/corundum_pawley.inp
crystra run examples/03_pawley_lebail/rutile_lebail/rutile_lebail.inp
crystra run examples/03_pawley_lebail/single_peak_fitting/single_peak_fitting.inp
```
Demonstrates Pawley (`hkl_Is`), iterative Le Bail (`lebail 1`), and overlapping individual peak decomposition (`xo_Is`).

### Category 04 — Microstructure & WPPM (`examples/04_microstructure_wppm/`)
```bash
crystra run examples/04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp
crystra run examples/04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp
crystra run examples/04_microstructure_wppm/anisotropic_stephens_strain/rutile_stephens.inp
```
Recovers Double-Voigt crystallite size / microstrain (`CS_L = 180 Å`, `Strain_G = 0.25`), lognormal sphere size distributions (`WPPM_Sphere_Ln_Normal`), and Stephens $hkl$-dependent anisotropic microstrain (`Stephens_tetragonal_high`).

### Category 05 — Powder Indexing & Single Crystal (`examples/05_indexing_single_crystal/`)
```bash
crystra run examples/05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp
crystra run examples/05_indexing_single_crystal/tetragonal_rutile_indexing/rutile_indexing.inp
crystra run examples/05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp
crystra run examples/05_indexing_single_crystal/single_crystal_aniso_adp/rutile_aniso_adp.inp
```
Performs cubic and tetragonal LSI powder indexing with zero-shift recovery, Mo $K\alpha$ SHELX HKLF4 refinement, and full anisotropic thermal ellipsoid (`adps u11..u23`) refinement.

### Category 06 — Structure Solution, Simulated Annealing & Rigid Bodies (`examples/06_structure_solution_rigid/`)
```bash
crystra run examples/06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp
crystra run examples/06_structure_solution_rigid/sa_rigid_body_molecule/organic_rigid_sa.inp
crystra run examples/06_structure_solution_rigid/sa_decompose_fast/quartz_decompose_sa.inp
crystra run examples/06_structure_solution_rigid/sa_occ_merge/rutile_occ_merge_sa.inp
crystra run examples/06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp
crystra run examples/06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp
crystra run examples/06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp
crystra run examples/06_structure_solution_rigid/energy_min_anti_bump/sio4_energy_min.inp
```
Demonstrates the complete Simulated Annealing suite (`Auto_T` inorganic $\mathrm{PbSO}_4$, 6-DOF organic rigid-body Z-matrix, fast Bragg-intensity `Decompose`, dynamical occupancy merging `occ_merge`), dual-space Charge Flipping, soft restraints, Z-matrix rigid bodies, and `only_penalties` real-space energy minimization.

### Category 07 — Pair Distribution Function / Total Scattering (`examples/07_pdf_total_scattering/`)
```bash
crystra run examples/07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp
crystra run examples/07_pdf_total_scattering/pdf_structure_solution_sa/rutile_pdf_sa.inp
crystra run examples/07_pdf_total_scattering/pdf_nanoparticle_size/ceo2_nano_pdf.inp
```
Refines bulk fluorite $\mathrm{CeO}_2$ $G(r)$, solves atomic coordinates directly from real-space $G(r)$ via `Auto_T` Simulated Annealing, and extracts nanoparticle diameter ($3.2\text{ nm}$) using the spherical damping envelope.

### Category 08 — Magnetic Diffraction, Neutron & Laue (`examples/08_magnetic_and_tof/`)
```bash
crystra run examples/08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp
crystra run examples/08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp
crystra run examples/08_magnetic_and_tof/joint_xray_neutron_rietveld/batio3_joint_xr_nd.inp
crystra run examples/08_magnetic_and_tof/laue_single_crystal/rutile_laue.inp
```
Demonstrates 2-bank Neutron TOF (`TOF_XYE`), joint nuclear + Shubnikov magnetic refinement (`62.441`), simultaneous Cu $K\alpha$ X-ray + CW neutron co-refinement of ferroelectric $\mathrm{BaTiO}_3$, and white-beam neutron Laue (`.hkl-lam`) refinement.

### Category 09 — Stacking-Fault Disorder (`examples/09_stacking_faults/`)
```bash
crystra run examples/09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp
crystra run examples/09_stacking_faults/hcp_deformation_faults/hcp_faulted.inp
```
Models FCC/HCP and 2H-Co deformation planar stacking disorder via Markov-chain layer transition matrices (`generate_stack_sequences`).

### Category 10 — General Scientific Curve Fitting & Global Optimization (`examples/10_general_fitting/`)
```bash
crystra run examples/10_general_fitting/fit_obj_spectroscopy/raman_fit_obj.inp
crystra run examples/10_general_fitting/global_opt_rastrigin_sa/rastrigin_sa.inp
```
Demonstrates non-diffraction nonlinear least squares (`fit_obj`) on a Raman Lorentzian + Gaussian doublet and manual-temperature Simulated Annealing on the multimodal 2D Rastrigin global optimization benchmark.

---

## 8. Feature Scope, Roadmap & FAQ

### What changed between `v0.1.0` and `v0.2.0`?
`v0.2.0` removes the `v0.1.0` experimental feature gate and unlocks Crystra's full multi-modal crystallographic engine (PDF $G(r)$, Charge Flipping, `Auto_T` Simulated Annealing, GRS-MD, WPPM, all 1,651 Shubnikov magnetic space groups, Neutron TOF / Laue / EDXRD, Markov stacking faults, and >50-phase 3D parametric refinements) alongside the 10-category, 37-example library. See the [Roadmap](https://louco999.github.io/crystra/manual/roadmap.html) for upcoming `v1.0.0` plans.

### Troubleshooting FAQ
- **`crystra info` shows `PURE-PYTHON FALLBACK`**: This is completely normal if you installed the universal `py3-none-any` wheel. All `v0.3.0` modalities run accurately; to unlock 2×–50× C++20 speedups, either install the Windows Desktop Installer / native wheel from GitHub Releases or run `python tools/build_native.py --verify`.
- **Linux `crystra-gui` fails with `Could not load the Qt platform plugin "xcb"`**: Install `libxcb-cursor0`, `libxkbcommon0`, `libgl1`, and `libegl1` (see Section 2.3).
- **macOS `build_native.py` cannot find OpenMP**: Run `brew install libomp eigen cmake ninja` and re-run `python tools/build_native.py --verify`, or pass `--no-openmp` for single-threaded native C++20 kernels.
- **High CPU usage on laptops**: Set `OMP_NUM_THREADS=2` before launching `crystra` or `crystra-gui`.
