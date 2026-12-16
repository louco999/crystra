# Crystra Roadmap

Crystra follows a quality-first release cadence: every modality graduates into a public release only after passing numerical parity, memory, speed, and end-to-end verification.

## v0.1.0 — Core Platform (Shipped)
- [x] Declarative `.inp` preprocessor, scoped parser, symbolic CAS engine & lossless `.out` writeback
- [x] Rietveld refinement (CW X-ray & neutron, FPA + TCHZ/PV/Split-PV, multi-phase, multi-bank)
- [x] Pawley & Le Bail whole-pattern decomposition
- [x] Quantitative Phase Analysis (Hill–Howard, Brindley, internal standard, inline CAS restraints)
- [x] Microstructure (LVol-IB / LVol-FWHM, microstrain, Stephens anisotropic broadening)
- [x] Powder indexing (LSI / LP-Search) & Single-crystal refinement (HKL4/HKLF4)
- [x] Rigid bodies (Z-matrix / Cartesian), restraints/penalties, and Fourier density maps
- [x] PyQt6 + PyOpenGL desktop workbench (`crystra-gui`) & headless CLI (`crystra`)
- [x] Standalone Windows x64 `Setup.exe` installer & `Portable.zip` with bundled C++20/OpenMP native kernels
- [x] Cross-platform support (Windows, macOS, Linux)

## v0.2.0 — Full Multi-Modal Suite (Shipped)
- [x] **Real-Space PDF (`G(r)`)**: Streaming C++20 pair histograms, correlated atomic motion, instrumental $Q_{\text{damp}}$ envelopes
- [x] **Ab-Initio Structure Solution**: 3D FFT Charge Flipping + `Auto_T` Simulated Annealing + GRS-MD
- [x] **Stacking Faults**: Supercell & Markov-chain planar disorder modeling (`generate_stack_sequences`)
- [x] **Magnetic Diffraction**: All 1,651 Shubnikov magnetic space groups & spin vectors
- [x] **WPPM**: Whole Powder Pattern Modelling with lognormal size distributions
- [x] **Non-CW Geometries**: Multi-bank Neutron Time-of-Flight (TOF), polychromatic Laue, and EDXRD
- [x] **Large-Scale Parametric Refinement**: >50-phase / 3D surface refinements within bounded memory (`< 4 GB` RSS)

## v0.3.0 — Production Hardening, Continuous SA & 37-Example Library (Current Release)
- [x] **Final C++20 / OpenMP Core & M7.2 GUI Hardening**: Zero accuracy regressions & zero timeouts across full 232-case benchmark validation, Cholesky large-matrix acceleration, hardened lossless `.out` writeback & large-INP responsiveness
- [x] **Freeze-Free Continuous Simulated Annealing**: Coalesced 20 Hz UI telemetry, O(1) bounded rolling plots/logs/SA buffers, and graceful `Stop` (`F8`) preserving the global-best structure
- [x] **Complete Categorized Examples Library**: **37 verified Apache-2.0 examples across 10 crystallographic categories** (including a 6-example Simulated Annealing suite, Joint X-Ray + Neutron, White-Beam Laue, Parametric Multi-T, $K$-Factor QPA, Nanoparticle PDF, ADPs, Stephens strain, and `fit_obj`) integrated into `File → Open Example`

## v1.0.0 — Full Ecosystem & AI-Assisted Workflows (Upcoming)
- [ ] Prebuilt native C++20 wheels on PyPI for Windows x64, Linux `x86_64`/`aarch64`, and macOS `arm64`/`x86_64`
- [ ] Native macOS `.dmg` and Linux AppImage desktop bundles alongside Windows `Setup.exe`
- [ ] In-situ / operando high-throughput sequential refinement dashboard & automated report templates
- [ ] AI-assisted `.inp` script synthesis, phase identification, and refinement diagnostics
