# Crystra Error Diagnostics & Troubleshooting Playbook

Use this playbook when diagnosing parser failures, symmetry errors, CAS expression errors, solver divergence, or pathological refinement behavior.

## 1. Quick Diagnostic Triage Order
1. Call `diagnose_last_error` (and `get_workspace_state`) to inspect the exact failing line, snippet, and error class.
2. Identify the exact category below and propose the minimal surgical `.inp` fix.

## 2. Common Crystra Error Classes & Exact Fixes

### A. Single-Quote Comment Trap (`'`)
- **Symptom:** `Unknown space group`, `Expected ...`, or missing phase/site keywords.
- **Cause:** In Crystra `.inp` syntax, `'` starts a line comment! Writing `str ' PbSO4` or `space_group 'R-3c'` comments out the rest of the line.
- **Fix:** Use `STR(P_b_n_m, PbSO4)` or place `space_group Pbnm` on its own line; use double quotes `"..."` for file paths with spaces, never single quotes.

### B. Missing Scan / Include File (`FileNotFoundError` / `xdd`)
- **Symptom:** `Scan file not found` or `Cannot open ...`.
- **Cause:** Paths after `xdd` or `#include` resolve relative to the `.inp` file's directory (or current workspace if unsaved).
- **Fix:** Save the `.inp` beside the scan file, use an exact relative/absolute path, and wrap paths containing spaces in double quotes (`xdd "data/scan 01.xye"`).

### C. Space Group / Origin Choice Errors
- **Symptom:** `Unknown space group` or bad reflection extinctions / impossible short bonds.
- **Cause:** Origin-choice mismatch (e.g., `I41/amd` origin 1 vs `I41/amd:2`, `Fd-3m` vs `Fd-3m:2`, `R-3c` hexagonal vs rhombohedral setting) or missing spaces/underscores.
- **Fix:** Verify the CIF origin choice; Crystra accepts standard HM symbols (`R-3c`, `Fm-3m`, `Pnma`, `Pbnm`, `I41/amd:2`, `P42/mnm`) and TOPAS underscore forms (`R_-3_c`, `I_41/A_M_D:2`).

### D. Atomic Scattering Factor / Species Errors
- **Symptom:** `Unknown scattering species` or `KeyError` on `site ... occ`.
- **Cause:** Unrecognized valence or typo (e.g., `Al3` instead of `Al+3`, `O2-` vs `O-2`, or wrong symbol).
- **Fix:** Use standard Waasmaier–Kirfel / neutron species strings like `Al+3`, `O-2`, `Ti+4`, `Fe+3`, `Ce+4`, or neutral elements `Al`, `O`, `Si`, `Pb`, `S`.

### E. Singular Normal Matrix / Divergence / `NaN`
- **Symptom:** `Singular matrix`, exploding parameters, oscillating `Rwp`, or `NaN` residuals.
- **Cause:**
  - Simultaneous co-refinement of strongly correlated variables (`occ` + `beq` on same site; `Zero_Error` + `Specimen_Displacement` + lattice `a,b,c`; `scale` + `occ` of a single-atom phase; two overlapping peak widths `CS_L` + `PV_FWHM`).
  - Refining unconstrained fractional coordinates on special Wyckoff positions (e.g., refining `x` of `Al` at `(0,0,z)` in `R-3c`).
- **Fix:** Freeze correlated partners (`!` or remove `@`), keep special Wyckoff coordinates fixed, add physical `min`/`max` bounds, and revert to staged release.

### F. CAS Expression / VM Errors (`= ...;`)
- **Symptom:** `Undefined variable`, `Division by zero`, `Circular dependency`.
- **Cause:** Missing trailing semicolon `;` after an equation, typo in a `prm` name, or cyclic equation definitions.
- **Fix:** Ensure every `= expr;` ends with `;`, declare referenced `prm`s before or in enclosing scope, and guard denominators with `Max(x, 1e-8)`.

### G. Physically Broken Fit Despite Low `Rwp`
- **Negative `Beq`:** Usually caused by `occ`–`Beq` correlation, unmodeled absorption/surface roughness, or wrong atomic species. Fix `Beq` to `0.5–0.8 Å²`, fix `occ`, and verify phase/absorption model.
- **Huge `Zero_Error` (`> 0.05°`):** Often masks a wrong starting lattice parameter or specimen height displacement. Reset `ZE` near `0`, check starting cell, or use `SD` for Bragg–Brentano flat-plate height error.
- **GoF << 0.7 or GoF >> 4:** `GoF < 0.7` suggests inflated `sigma` / normalized intensities; `GoF > 4` suggests wrong profile optics, preferred orientation, or an unindexed impurity phase.
