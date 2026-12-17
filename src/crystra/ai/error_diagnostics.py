"""Deterministic Crystra error classifier & diagnostic extractor.

Parses preprocessor, AST parser, data I/O, symmetry, VM/AD, and solver errors into
structured diagnostics with exact source-line snippets and actionable remedies —
usable offline (zero API key) and as grounding context for the AI Coach / Agent.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass
class ErrorDiagnosis:
    """Structured explanation of a Crystra error."""

    category: str
    error_line: int | None
    code_snippet: str
    root_cause: str
    suggested_fixes: list[str]
    raw_error: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "error_line": self.error_line,
            "code_snippet": self.code_snippet,
            "root_cause": self.root_cause,
            "suggested_fixes": self.suggested_fixes,
            "raw_error": self.raw_error,
        }

    def to_markdown(self) -> str:
        lines = [f"### Error Diagnosis: **{self.category}**"]
        if self.error_line is not None:
            lines.append(f"- **Location:** Line `{self.error_line}`")
        if self.code_snippet:
            lines.append(f"```text\n{self.code_snippet}\n```")
        lines.append(f"- **Likely Root Cause:** {self.root_cause}")
        lines.append("- **Recommended Fixes:**")
        for fx in self.suggested_fixes:
            lines.append(f"  1. {fx}")
        return "\n".join(lines)


_PATTERNS: list[tuple[str, str, str, list[str]]] = [
    (
        "Missing Data / Scan File",
        r"(file not found|no such file|cannot open|failed to read|scan file not found|xdd.*not found)",
        "The path referenced after `xdd` (or `#include`) cannot be resolved relative to the current `.inp` file directory.",
        [
            "Save the `.inp` file in the same folder as your `.xy` / `.xye` / `.raw` / `.gsa` scan, or specify a valid relative/absolute path.",
            "Quote filenames containing spaces, e.g. `xdd \"my scan.xye\"`.",
            "Use File -> Load Scan or Open Example to verify the scan file loads cleanly.",
        ],
    ),
    (
        "Space Group / Symmetry Symbol Error",
        r"(unknown space group|invalid space group|space_group|shubnikov|symmetry)",
        "The `space_group` string is not recognized or uses an ambiguous setting/comment syntax.",
        [
            "Use standard Hermann-Mauguin symbols (e.g. `space_group R-3c`, `space_group Pnma`, `space_group Pbnm`, `space_group Fm-3m`, `space_group P42/nmc`) or International Tables number (e.g. `space_group 62`).",
            "Check that single quotes `'` are not accidentally commenting out the space group name (in Crystra `.inp`, `'` starts a line comment!).",
        ],
    ),
    (
        "INP Syntax / Preprocessor / Macro Error",
        r"(parse error|unexpected token|unterminated|preprocessor|macro|syntax|expected)",
        "A keyword, macro call, brace/parenthesis, or `#ifdef`/`#endif` directive in the `.inp` script is malformed.",
        [
            "Check the flagged line and the line immediately above it for unclosed parentheses `(...)`, quotes `\"...\"`, or comment markers `/* ... */`.",
            "Remember that `'` starts a single-line comment in `.inp` syntax.",
            "Verify parameter refinement syntax: `@ 1.23` (anonymous refined), `prm a 4.75` (named), or `a @ 4.75` (keyword refined).",
        ],
    ),
    (
        "Expression / VM / Automatic Differentiation Error",
        r"(expr|undefined variable|unknown function|division by zero|zero division|circular|vm|domain error)",
        "A CAS equation (`= ...;`) references an undefined parameter, divides by zero, or creates a circular parameter dependency.",
        [
            "Verify every variable name inside `= ...;` matches a declared `prm` or built-in keyword in scope.",
            "Avoid circular equations (e.g. `prm a = b; prm b = a;`).",
            "Guard denominators or square roots with `Max(x, 1e-8)` or explicit `min`/`max` bounds.",
        ],
    ),
    (
        "Solver Divergence / Singular Normal Matrix",
        r"(singular|cholesky|svd|nan|inf|diverge|non-finite|matrix|least squares)",
        "Two or more refined parameters are strongly correlated or uncoupled from the observed data, causing an ill-conditioned normal matrix.",
        [
            "Freeze strongly correlated pairs: never co-refine `occ` with `beq`, or `Zero_Error` with `Specimen_Displacement` and cell parameters at the same time.",
            "Follow staged parameter release: S1 scale & background -> S2 cell & zero -> S3 peak profile -> S4 coordinates & Beq.",
            "Add sensible physical bounds (e.g. `min 0.05 max 5.0` on `beq` or `min 0` on scale/widths).",
        ],
    ),
    (
        "Atomic Species / Scattering Factor Error",
        r"(scattering|form factor|unknown atom|species|element|waasmaier)",
        "An atomic `load` species token inside a `site` block is not recognized in the X-ray/neutron scattering table.",
        [
            "Use standard element/ion notation such as `Fe+3`, `O-2`, `Al+3`, `Ca+2`, or neutral symbols `Si`, `Ti`, `O`.",
            "Verify the `site` syntax: `site O1 x 0.306 y 0 z 0.25 occ O-2 1.0 beq 0.5`.",
        ],
    ),
]


def _extract_line_number(err_text: str) -> int | None:
    for pat in (r":(\d+):", r"\bline\s+(\d+)\b", r"\bL(\d+)\b"):
        m = re.search(pat, err_text, re.IGNORECASE)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def _extract_snippet(inp_text: str, line_no: int | None, radius: int = 3) -> str:
    if not inp_text or line_no is None or line_no < 1:
        return ""
    lines = inp_text.splitlines()
    start = max(1, line_no - radius)
    end = min(len(lines), line_no + radius)
    out = []
    for ln in range(start, end + 1):
        marker = ">>" if ln == line_no else "  "
        out.append(f"{marker} {ln:4d} | {lines[ln - 1]}")
    return "\n".join(out)


def diagnose_error(err_text: str, inp_text: str = "") -> ErrorDiagnosis:
    """Classify a Crystra error string and produce actionable diagnostics."""
    raw = (err_text or "").strip()
    if not raw:
        return ErrorDiagnosis(
            category="No Active Error",
            error_line=None,
            code_snippet="",
            root_cause="No error is currently recorded in the workspace.",
            suggested_fixes=["Run Sync INP or Send & Run to check the current script."],
            raw_error="",
        )

    line_no = _extract_line_number(raw)
    snippet = _extract_snippet(inp_text, line_no)
    low = raw.lower()

    for cat, pat, cause, fixes in _PATTERNS:
        if re.search(pat, low):
            return ErrorDiagnosis(
                category=cat,
                error_line=line_no,
                code_snippet=snippet,
                root_cause=cause,
                suggested_fixes=list(fixes),
                raw_error=raw,
            )

    return ErrorDiagnosis(
        category="General Refinement / Runtime Error",
        error_line=line_no,
        code_snippet=snippet,
        root_cause="An unexpected error occurred during script processing or refinement execution.",
        suggested_fixes=[
            "Check the Output Log for the exact failing line or parameter.",
            "Verify your `.inp` script with `crystra check <file.inp>` or compare against a working example under File -> Open Example.",
        ],
        raw_error=raw,
    )
