---
name: crystra-ai
description: >-
  Operate, debug, and coach crystallographic refinements with Crystra (v0.3.0 / AI-0.3.0):
  declarative .inp scripting, FPA Rietveld, QPA, Pawley/Le Bail, PDF G(r), Neutron TOF,
  Simulated Annealing, Stacking Faults, Single-Crystal, and deterministic physical sanity/BVS checks.
---

# Crystra Crystallographic Refinement & AI Coach Skill

Use this skill whenever helping a user author, debug, run, or physically validate refinements in **Crystra** (`crystra` CLI, `crystra-gui`, or Python API).

## Quick CLI Reference
- Check environment & native C++20 status: `crystra info`
- Validate `.inp` syntax without running: `crystra check model.inp`
- Run headless refinement: `crystra run model.inp`
- Run batch refinements: `crystra batch "cases/*.inp"`
- Run offline physical sanity & BVS check: `crystra ai check model.inp`
- Diagnose an error or refinement via configured LLM: `crystra ai diagnose model.inp --mode coach`

## Mandatory Physics-Grounded Discipline
1. **Never treat low `Rwp` alone as proof of a valid crystal structure.**
2. **Always check physical sanity after convergence:** positive `beq` (`0.3–1.5 Å²` cations, `0.5–2.5 Å²` anions), valid `occ <= 1.0`, no simultaneous `occ` + `beq` co-refinement on the same site, `|Zero_Error| <= 0.05°`, smooth background (`<= 9` Chebyshev terms), valid interatomic distances / Brown–Altermatt BVS (`|ΔBVS| <= 0.25 v.u.`), and no sharp unindexed impurity spikes in `y_obs - y_calc`.
3. **Follow staged parameter release:** `S1` scale & background → `S2` cell & zero/displacement → `S3` peak profile → `S4` inspect difference curve for missing phases → `S5` atomic coordinates & `beq`.

## Reference Modules
Read these bundled reference files on demand:
- `references/00_crystra_core.md` — Verified `.inp` grammar, keywords, and GUI/CLI controls
- `references/01_socratic_coach.md` — JCE Socratic AI Coach 4 deterministic guardrails
- `references/02_error_diagnostics.md` — Error classification and surgical `.inp` fixes
- `references/03_modalities_advanced.md` — QPA, Pawley, PDF, TOF, SA, Stacking Faults, Single-Crystal
- `references/04_software_operation.md` — Closed-loop tool-calling & verification workflow
