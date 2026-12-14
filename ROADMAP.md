# Crystra Roadmap

Crystra follows a quality-first release cadence: every modality graduates into a public release only after passing full numerical parity, speed, and end-to-end verification.

## v0.1.0 — Core Platform (Current Release)
- [x] Declarative `.inp` preprocessor, scoped parser, symbolic CAS engine & lossless `.out` writeback
- [x] Rietveld refinement (CW X-ray & neutron, FPA + TCHZ/PV/Split-PV, multi-phase, multi-bank)
- [x] Pawley & Le Bail whole-pattern decomposition
- [x] Quantitative Phase Analysis (Hill-Howard, Brindley, internal standard, inline CAS restraints)
- [x] Microstructure (LVol-IB / LVol-FWHM, microstrain, Stephens anisotropic broadening)
- [x] Powder indexing (LSI / LP-Search) & Single-crystal refinement (HKL4/HKLF4)
- [x] Rigid bodies (Z-matrix / Cartesian), restraints/penalties, and Fourier density maps
- [x] PyQt6 + PyOpenGL desktop workbench (`crystra-gui`) & headless CLI (`crystra`)
- [x] Optional C++20/OpenMP native kernels with automatic pure-Python fallback
- [x] Cross-platform support (Windows, macOS, Linux)

## v0.2.0 — Advanced Multi-Modal Expansion (In Final Validation)
- [ ] **Real-Space PDF (`G(r)`)**: Streaming C++20 pair histograms, correlated atomic motion, low-*r* sharpening
- [ ] **Ab-Initio Structure Solution**: 3D FFT charge flipping + `Auto_T` simulated annealing + GRS-MD
- [ ] **Stacking Faults**: Supercell & Markov-chain planar disorder modeling
- [ ] **Magnetic Diffraction**: All 1,651 Shubnikov magnetic space groups & spin vectors
- [ ] **WPPM**: Whole Powder Pattern Modelling with lognormal size distributions
- [ ] **Non-CW Geometries**: Neutron Time-of-Flight (TOF), polychromatic Laue, and EDXRD
- [ ] **Large-Scale Parametric Refinement**: >50-phase / 3D surface sequential refinements

## v1.0.0 — Full Release & AI-Assisted Workflows
- [ ] Full cross-platform prebuilt native wheels (Windows x64, Linux x86_64/aarch64, macOS arm64/x86_64) on PyPI
- [ ] Standalone desktop installers (Windows `.exe`, macOS `.dmg`, Linux AppImage)
- [ ] AI-assisted script synthesis, phase identification, and refinement diagnostics
