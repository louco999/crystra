# Crystra AI Coach & Operator Guide (`AI-0.3.0`)

**Crystra AI Edition (`AI-0.3.0`)** extends the Classic Crystra `v0.3.0` crystallographic refinement workbench with a **model-agnostic, physics-grounded AI Coach, Explainer, and Software Operator** aligned with the *Journal of Chemical Education* physics-grounded AI Coach framework.

Classic (`v0.3.x`, branch `main`) and AI Edition (`AI-0.3.x`, branch `ai`) are maintained side-by-side and can be installed simultaneously on Windows without overwriting each other.

---

## 1. Supported LLM Providers (Zero Heavy Dependencies)

Open **`AI -> API Provider & Mode Settings...`** (or click **API Settings** in the right-hand **AI Coach & Operator** dock) to connect any provider using pure-Python standard-library HTTP:

| Provider Preset | Wire Protocol | Default Model | Environment Variable |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | Gemini REST (`generateContent`) | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| **OpenAI** | Chat Completions (`/v1`) | `gpt-4.1-mini` | `OPENAI_API_KEY` |
| **DeepSeek** | OpenAI-Compatible | `deepseek-chat` | `DEEPSEEK_API_KEY` |
| **Alibaba Qwen (DashScope)** | OpenAI-Compatible | `qwen-plus` | `DASHSCOPE_API_KEY` |
| **Anthropic Claude** | Messages API (`/v1/messages`) | `claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` |
| **Custom OpenAI-Compatible** | Kimi / GLM / OpenRouter / vLLM | Configurable | `CRYSTRA_AI_API_KEY` |
| **Local Ollama** | Local `/api/chat` (Offline / Campus GPU) | `qwen2.5:7b` | *(no key required)* |

- API keys stay in session memory or environment variables by default. Saving locally (`~/.crystra/ai_secrets.json`) is strictly opt-in.
- Click **Test Connection** to verify endpoint reachability and credentials before chatting.

---

## 2. Three Operating Modes & JCE Guardrails

Switch modes anytime from the top selector of the **AI Coach & Operator** dock:

1. **Socratic Coach (Default — Read-Only, 4 JCE Guardrails):**
   - Architecturally restricted to read-only inspection tools (`get_workspace_state`, `run_sanity_check`, `diagnose_last_error`, `list_examples`, `load_skill`).
   - Never one-click auto-refines everything; explains physical meaning & expected bounds before every step; pauses simultaneous `occ + beq` co-refinement; cites live deterministic sanity checks rather than guessing.
2. **Explainer & Q&A (Read-Only):**
   - Explains Crystra menus, `.inp` keywords, error tracebacks, and diffraction methods (FPA, QPA, Pawley/Le Bail, PDF `G(r)`, Neutron TOF, SA, Stacking Faults, Single-Crystal).
3. **AI Operator (Validated Direct Software Control):**
   - Unlocks tool-calling control (`load_example`, `propose_or_apply_inp_edit`, `set_parameter_refine`, `run_refinement`, `step_refinement`, `stop_refinement`, `open_view`, `export_output`).
   - **Syntax-Check Gate:** Every `.inp` edit proposed by the LLM is parsed via `parse_inp_text` BEFORE touching the editor. Invalid edits are rejected so the model self-corrects cleanly.
   - **Safe Preview vs Auto-Apply:** By default (`auto_apply_edits = False`), validated edits appear in a yellow **Proposed `.inp` Patch** card with a unified diff and pre-flight physical warnings so you can click **Apply Patch** or **Undo Last Edit**. Enable auto-apply in **API Settings** for full hands-free runs.
   - **Post-Fit Verification:** Every AI-triggered refinement automatically runs the Physical Sanity Monitor and reports both fit metrics (`Rwp`, `GoF`) and physical validity.

---

## 3. Deterministic Physical Sanity & BVS Monitor (Works 100% Offline)

Even without an API key, Crystra evaluates deterministic crystallographic validity on every `.inp` sync and completed refinement:

- **Thermal Displacement (`Beq`):** Flags negative or collapsed `Beq <= 0.05 Å²` (`FAIL`), and warns outside ambient inorganic bounds (`0.3–1.5 Å²` cations, `0.5–2.5 Å²` light anions).
- **Occupancy & `occ`–`Beq` Guard:** Flags unphysical `occ <= 0` or `occ > 1.02` (`FAIL`) and warns immediately if both `occ` and `beq` carry `@` simultaneously on the same site.
- **Instrument Shifts & Background:** Flags `|Zero_Error| > 0.05°`, `|Specimen_Displacement| > 0.50 mm`, or Chebyshev background order `> 9`.
- **Symmetry-Expanded Bonds, Shannon Radii & Brown–Altermatt BVS:** Expands unit-cell coordinates across space-group operations, flags impossible non-H contacts `< 1.10 Å`, compares shortest metal–ligand bonds against Shannon (1976) ionic radius sums, and evaluates Brown–Altermatt (1985) BVS (`|ΔBVS| <= 0.25 v.u.` PASS).
- **Residual Spike Scanner:** Scans positive `(y_obs - y_calc)` for sharp `> 6σ` unindexed spikes, reporting `2θ` and `d`-spacing (`Å`) to catch unmodeled secondary/impurity phases.

Try **`AI -> Open AI Coach Teaching Case (Corundum Trap)`** to test all safeguards immediately.

---

## 4. Built-in & Exportable Crystra AI Skill Pack

Because general-purpose LLMs do not natively know Crystra's `.inp` dialect, error codes, or GUI tools, Crystra ships **5 compact skill modules** under `src/crystra/ai/skills/` (loaded automatically by mode and on-demand via `load_skill`):

- `00_crystra_core.md` — Verified `.inp` grammar, keywords, 5-stage workflow, GUI/CLI map
- `01_socratic_coach.md` — JCE 4 deterministic pedagogical guardrails & physical bounds
- `02_error_diagnostics.md` — Parser, space-group, scattering-factor, VM/AD & divergence fixes
- `03_modalities_advanced.md` — QPA/Brindley, Pawley/Le Bail, PDF `G(r)`, TOF, SA, Stacking Faults, SC
- `04_software_operation.md` — Closed-loop tool-calling & verification protocol

You can also export a standalone **Agent Skill (`SKILL.md` + `references/*.md`)** for external AI coding agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI):

```bash
crystra skill list
crystra skill export ./crystra-ai-skill
```

Or click **`AI -> Built-in AI Skills & Export SKILL.md...`** inside the desktop app.

---

## 5. CLI Usage & Future Dual-Edition Sync

```bash
# Offline deterministic physical sanity & BVS check
crystra ai check examples/01_rietveld/corundum_fpa/corundum_fpa.inp --run

# Ask configured LLM Coach/Operator from terminal
crystra ai diagnose examples/11_ai_coach_demo/corundum_ai_coach_trap/corundum_ai_trap.inp --mode coach

# Synchronize future Classic `main` updates into `ai` branch
python tools/sync_ai_from_main.py --merge main --check
```
