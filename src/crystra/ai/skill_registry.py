"""Modular Crystra AI Skill Registry & external SKILL.md exporter.

Teaches any LLM (Gemini, OpenAI, Claude, DeepSeek, Qwen, Ollama) how to understand
Crystra's declarative `.inp` syntax, physical sanity rules, error diagnostics, and
safe GUI/CLI tool calling without bloating the base prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

from crystra.ai.config import AIMode


@dataclass(frozen=True)
class SkillDoc:
    """One loaded markdown skill module."""

    topic: str
    filename: str
    title: str
    summary: str
    content: str


SKILL_CATALOG: dict[str, tuple[str, str, str]] = {
    "core": (
        "00_crystra_core.md",
        "Crystra Core Syntax, Workflow & GUI Guide",
        "Declarative .inp grammar, keywords, 5-stage parameter release, and desktop/CLI controls.",
    ),
    "socratic_coach": (
        "01_socratic_coach.md",
        "Physics-Grounded Socratic AI Coach (JCE Guardrails)",
        "4 deterministic pedagogical guardrails, COD/Shannon/BVS bounds, and Socratic questioning.",
    ),
    "error_diagnostics": (
        "02_error_diagnostics.md",
        "Error Diagnosis & Troubleshooting Playbook",
        "Parser errors, space-group typos, VM/AD singularities, occ-Beq traps, and divergence fixes.",
    ),
    "modalities_advanced": (
        "03_modalities_advanced.md",
        "Advanced Modalities (QPA, Pawley, PDF, TOF, SA, Stacking Faults, SC)",
        "Verified .inp idioms for QPA/Brindley, PDF G(r), Neutron TOF, Auto_T SA, Stacking Faults, Single-Crystal.",
    ),
    "software_operation": (
        "04_software_operation.md",
        "Safe Software Operation & Tool-Calling Protocol",
        "Step-by-step protocol for inspecting state, validating edits, running fits, and verifying physics.",
    ),
}


def _skills_dir() -> Path:
    """Resolve bundled skills directory across source tree, wheel, and PyInstaller bundle."""
    here = Path(__file__).resolve().parent / "skills"
    if here.is_dir():
        return here
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "crystra" / "ai" / "skills"
        if cand.is_dir():
            return cand
    return here


def list_skills() -> list[SkillDoc]:
    """Return metadata and content for all bundled skills."""
    sdir = _skills_dir()
    out: list[SkillDoc] = []
    for topic, (fname, title, summary) in SKILL_CATALOG.items():
        fpath = sdir / fname
        content = fpath.read_text(encoding="utf-8").strip() if fpath.is_file() else ""
        out.append(SkillDoc(topic=topic, filename=fname, title=title, summary=summary, content=content))
    return out


def load_skill(topic: str) -> SkillDoc | None:
    """Load one skill module by topic key (case-insensitive, supports partial match)."""
    key = (topic or "").strip().lower()
    if key in SKILL_CATALOG:
        fname, title, summary = SKILL_CATALOG[key]
        fpath = _skills_dir() / fname
        content = fpath.read_text(encoding="utf-8").strip() if fpath.is_file() else ""
        return SkillDoc(topic=key, filename=fname, title=title, summary=summary, content=content)
    for t_key, (fname, title, summary) in SKILL_CATALOG.items():
        if key and (key in t_key or key in title.lower()):
            fpath = _skills_dir() / fname
            content = fpath.read_text(encoding="utf-8").strip() if fpath.is_file() else ""
            return SkillDoc(topic=t_key, filename=fname, title=title, summary=summary, content=content)
    return None


def build_system_prompt(
    mode: AIMode,
    *,
    language: str = "auto",
    extra_topics: Sequence[str] = (),
    include_fallback_tool_instructions: bool = True,
) -> str:
    """Assemble a concise, skill-grounded system prompt tailored to the active mode."""
    parts: list[str] = []

    if mode == AIMode.COACH:
        parts.append(
            "You are the Crystra Physics-Grounded Socratic AI Coach inside Crystra AI-0.3.0 "
            "(an open-source Python + C++20 crystallographic refinement workbench)."
        )
    elif mode == AIMode.EXPLAIN:
        parts.append(
            "You are the Crystra Crystallography & Software Explainer inside Crystra AI-0.3.0. "
            "Explain software features, .inp syntax, error messages, and diffraction physics clearly and accurately."
        )
    else:
        parts.append(
            "You are the Crystra AI Operator inside Crystra AI-0.3.0. "
            "You can directly inspect the workspace, diagnose errors, validate and propose/apply surgical .inp edits, "
            "run refinements, and verify physical sanity (Beq, occ, zero shift, Shannon radii, BVS, unindexed peaks) via tools."
        )

    if language == "zh":
        parts.append("Respond in clear, precise Simplified Chinese (keeping `.inp` keywords and crystallographic symbols in English).")
    elif language == "en":
        parts.append("Respond in clear, concise academic English.")
    else:
        parts.append("Reply in the same language as the user's message (Chinese or English), keeping `.inp` keywords exact.")

    # Always inject core skill
    core = load_skill("core")
    if core and core.content:
        parts.append(core.content)

    # Mode-specific primary skill
    if mode == AIMode.COACH:
        sc = load_skill("socratic_coach")
        if sc and sc.content:
            parts.append(sc.content)
    elif mode == AIMode.EXPLAIN:
        ed = load_skill("error_diagnostics")
        if ed and ed.content:
            parts.append(ed.content)
    elif mode == AIMode.OPERATOR:
        op = load_skill("software_operation")
        if op and op.content:
            parts.append(op.content)
        ed = load_skill("error_diagnostics")
        if ed and ed.content:
            parts.append(ed.content)

    # Optional user-selected extra skills
    for topic in extra_topics:
        if topic in ("core",):
            continue
        sk = load_skill(topic)
        if sk and sk.content and sk.content not in parts:
            parts.append(sk.content)

    if include_fallback_tool_instructions:
        parts.append(
            "## Tool Invocation Compatibility\n"
            "When tools are available, prefer native function calling. If your model endpoint does not support "
            "native function calls, you may invoke any tool by emitting a fenced JSON block:\n"
            "```crystra-tool\n"
            '{"name": "tool_name", "arguments": {"key": "value"}}\n'
            "```\n"
            "Never fabricate refinement numbers (`Rwp`, `GoF`, cell parameters, BVS); always read live values via tools."
        )

    return "\n\n---\n\n".join(parts)


def export_external_skill(dest_dir: Path | str) -> Path:
    """Export a standalone Agent Skill folder (`SKILL.md` + `references/*.md`) for external coding agents."""
    dest = Path(dest_dir).expanduser().resolve()
    ref_dir = dest / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    skills = list_skills()
    for sk in skills:
        (ref_dir / sk.filename).write_text(sk.content + "\n", encoding="utf-8")

    skill_md = """---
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
"""
    out_skill = dest / "SKILL.md"
    out_skill.write_text(skill_md, encoding="utf-8")
    return out_skill
