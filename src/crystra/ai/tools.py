"""Validated tool registry and workspace adapters for Crystra AI Coach & Operator.

Enforces mode permissions architecturally:
  - COACH & EXPLAIN modes expose ONLY read-only inspection, sanity, error diagnosis, and skill tools.
  - OPERATOR mode unlocks validated `.inp` editing, parameter flag toggling, refinement control,
    view switching, and export tools — every `.inp` edit is parsed & sanity-checked before touching
    the workspace and preserves full undo history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Protocol

from crystra.ai.config import AIConfig, AIMode
from crystra.ai.error_diagnostics import diagnose_error
from crystra.ai.providers import ToolSpec
from crystra.ai.sanity import SanityReport, evaluate_physical_sanity
from crystra.ai.skill_registry import list_skills, load_skill
from crystra.gui.models import parse_inp_text
from crystra.inp.ast_nodes import InpDocument, ParamDef, SiteNode, StrNode
from crystra.solver.runner import RefinementResult, run_inp


READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_workspace_state",
        "run_sanity_check",
        "diagnose_last_error",
        "list_examples",
        "load_skill",
    }
)


@dataclass
class PendingEdit:
    """Syntax-validated `.inp` modification ready for preview/apply or already applied."""

    reason: str
    old_text: str
    new_text: str
    diff_text: str
    applied: bool = False
    warnings: list[str] = field(default_factory=list)


class WorkspaceAdapter(Protocol):
    """Abstract interface bridging the AI Agent to either the PyQt6 GUI or Headless CLI."""

    def get_inp_path(self) -> Path | None: ...
    def get_inp_text(self) -> str: ...
    def get_doc(self) -> InpDocument | None: ...
    def get_last_result(self) -> RefinementResult | None: ...
    def get_last_error(self) -> str: ...
    def is_fitting(self) -> bool: ...
    def set_inp_text(self, text: str) -> tuple[bool, str]: ...
    def undo_inp_edit(self) -> tuple[bool, str]: ...
    def load_example_file(self, path: Path) -> tuple[bool, str]: ...
    def run_refinement(self, iters: int | None = None) -> tuple[bool, str, RefinementResult | None]: ...
    def step_refinement(self) -> tuple[bool, str]: ...
    def stop_refinement(self) -> tuple[bool, str]: ...
    def open_view(self, view_name: str) -> tuple[bool, str]: ...
    def export_output(self, fmt: str, out_path: Path) -> tuple[bool, str]: ...


def discover_examples_root() -> Path | None:
    """Locate the bundled `examples/` directory across source tree and PyInstaller bundles."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "examples")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.append(exe_dir / "examples")
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "examples"
        if cand.is_dir():
            candidates.append(cand)
            break
    candidates.append(Path.cwd() / "examples")

    for c in candidates:
        if c.is_dir():
            return c
    return None


def catalog_bundled_examples(query: str = "") -> list[dict[str, str]]:
    """Return sorted list of bundled `.inp` examples filtered by optional keyword."""
    root = discover_examples_root()
    if root is None:
        return []
    q = (query or "").strip().lower()
    rows: list[dict[str, str]] = []
    for inp_file in sorted(root.rglob("*.inp")):
        rel = inp_file.relative_to(root).as_posix()
        category = rel.split("/")[0] if "/" in rel else "root"
        if q and q not in rel.lower() and q not in inp_file.stem.lower():
            continue
        rows.append(
            {
                "category": category,
                "name": inp_file.stem,
                "rel_path": rel,
                "abs_path": str(inp_file),
            }
        )
    return rows


class HeadlessWorkspaceAdapter:
    """In-memory + disk headless workspace adapter for CLI and automated testing."""

    def __init__(self, inp_path: Path | str | None = None, inp_text: str | None = None) -> None:
        self._inp_path: Path | None = Path(inp_path).resolve() if inp_path else None
        self._inp_text: str = ""
        self._doc: InpDocument | None = None
        self._last_result: RefinementResult | None = None
        self._last_error: str = ""
        self._undo_stack: list[str] = []
        self._opened_views: list[str] = []

        if inp_text is not None:
            self.set_inp_text(inp_text)
        elif self._inp_path is not None and self._inp_path.is_file():
            self.load_example_file(self._inp_path)

    def get_inp_path(self) -> Path | None:
        return self._inp_path

    def get_inp_text(self) -> str:
        return self._inp_text

    def get_doc(self) -> InpDocument | None:
        return self._doc

    def get_last_result(self) -> RefinementResult | None:
        return self._last_result

    def get_last_error(self) -> str:
        return self._last_error

    def is_fitting(self) -> bool:
        return False

    def set_inp_text(self, text: str) -> tuple[bool, str]:
        _, doc, err = parse_inp_text(text, inp_path=self._inp_path)
        if self._inp_text and self._inp_text != text:
            self._undo_stack.append(self._inp_text)
        self._inp_text = text
        self._doc = doc
        if err:
            self._last_error = err
            return False, err
        self._last_error = ""
        return True, "Updated INP text and parsed AST cleanly."

    def undo_inp_edit(self) -> tuple[bool, str]:
        if not self._undo_stack:
            return False, "No previous INP edit to undo."
        prev = self._undo_stack.pop()
        self._inp_text = prev
        _, doc, err = parse_inp_text(prev, inp_path=self._inp_path)
        self._doc = doc
        self._last_error = err or ""
        return True, "Reverted INP text to previous version."

    def load_example_file(self, path: Path) -> tuple[bool, str]:
        p = Path(path).resolve()
        if not p.is_file():
            msg = f"INP file not found: {p}"
            self._last_error = msg
            return False, msg
        text = p.read_text(encoding="utf-8", errors="replace")
        self._inp_path = p
        self._last_result = None
        self._undo_stack.clear()
        ok, msg = self.set_inp_text(text)
        return ok, f"Loaded {p.name}" if ok else msg

    def run_refinement(self, iters: int | None = None) -> tuple[bool, str, RefinementResult | None]:
        if not self._inp_text.strip():
            return False, "No .inp script loaded in workspace.", None

        # Execute against a temp file inside the inp's directory so relative scan paths resolve
        # cleanly without overwriting the user's original file on disk.
        run_dir = self._inp_path.parent if self._inp_path is not None else Path(tempfile.gettempdir())
        tmp_path: Path | None = None
        out_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".inp",
                prefix="_crystra_ai_run_",
                dir=str(run_dir),
                delete=False,
            ) as tf:
                tf.write(self._inp_text)
                tmp_path = Path(tf.name)
            out_path = tmp_path.with_suffix(".out")
            res = run_inp(
                tmp_path,
                iters_override=iters,
                out_path=out_path,
                allow_system_hooks=False,
            )
            self._last_result = res
            self._last_error = ""
            return True, f"Refinement finished (Rwp={res.r_wp:.4f}%, GoF={res.gof:.4f}, iters={res.iters_run}).", res
        except Exception as exc:
            self._last_error = str(exc)
            return False, str(exc), None
        finally:
            for fp in (tmp_path, out_path):
                if fp is not None and fp.is_file():
                    try:
                        fp.unlink()
                    except OSError:
                        pass

    def step_refinement(self) -> tuple[bool, str]:
        ok, msg, _ = self.run_refinement(iters=1)
        return ok, msg

    def stop_refinement(self) -> tuple[bool, str]:
        return True, "No background refinement running in headless mode."

    def open_view(self, view_name: str) -> tuple[bool, str]:
        self._opened_views.append(view_name)
        return True, f"Headless mode recorded view request '{view_name}'."

    def export_output(self, fmt: str, out_path: Path) -> tuple[bool, str]:
        if self._last_result is None:
            return False, "No refinement result available to export."
        fmt_l = fmt.strip().lower()
        target = Path(out_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if fmt_l == "csv":
            from crystra.gui.exporters import export_csv
            from crystra.gui.models import ProjectState

            st = ProjectState(
                current_inp_path=self._inp_path,
                inp_text=self._inp_text,
                doc=self._doc,
                last_result=self._last_result,
            )
            export_csv(st, target)
            return True, f"Exported CSV to {target}"
        if fmt_l == "cif":
            from crystra.gui.exporters import export_cif
            from crystra.gui.models import ProjectState

            st = ProjectState(
                current_inp_path=self._inp_path,
                inp_text=self._inp_text,
                doc=self._doc,
                last_result=self._last_result,
            )
            export_cif(st, target)
            return True, f"Exported CIF to {target}"
        return False, f"Headless export supports 'csv' and 'cif' (requested '{fmt}')."


# ---------------------------------------------------------------------------
# Workspace Snapshot Builder & Pure-Python Parameter Flag Toggle
# ---------------------------------------------------------------------------


def build_workspace_snapshot(workspace: WorkspaceAdapter, *, max_inp_chars: int = 4500) -> dict[str, Any]:
    """Assemble a concise, structured snapshot of the active Crystra workspace."""
    inp_path = workspace.get_inp_path()
    inp_text = workspace.get_inp_text() or ""
    doc = workspace.get_doc()
    res = workspace.get_last_result()
    last_err = workspace.get_last_error() or ""

    if doc is None and inp_text.strip():
        _, doc, _ = parse_inp_text(inp_text, inp_path=inp_path)

    phases: list[dict[str, Any]] = []
    if doc is not None:
        for node in doc.root.iter_subtree():
            if isinstance(node, StrNode) and not node.is_dummy:
                sites = []
                for ch in node.iter_subtree():
                    if isinstance(ch, SiteNode):
                        beq_p = ch.node_params.get("beq")
                        occs = []
                        for sp, op in getattr(ch, "occupancies", ()) or ():
                            occs.append(
                                {
                                    "species": sp,
                                    "value": round(float(op.initial_value), 4),
                                    "refined": bool(op.is_refined),
                                }
                            )
                        sites.append(
                            {
                                "site": ch.site_name,
                                "occupancies": occs,
                                "beq": round(float(beq_p.initial_value), 4) if beq_p is not None else None,
                                "beq_refined": bool(beq_p.is_refined) if beq_p is not None else False,
                            }
                        )
                phases.append(
                    {
                        "name": node.phase_name or "unnamed",
                        "space_group": node.space_group or node.attrs.get("space_group") or "?",
                        "n_sites": len(sites),
                        "sites": sites[:16],
                    }
                )

    refined_list: list[dict[str, Any]] = []
    if doc is not None:
        for pdef in doc.params.all_params:
            if pdef.is_refined:
                refined_list.append(
                    {
                        "name": pdef.name or pdef.keyword,
                        "keyword": pdef.keyword,
                        "value": round(float(pdef.initial_value), 6),
                        "line": pdef.source_line,
                    }
                )

    result_summary: dict[str, Any] | None = None
    if res is not None:
        struct_cells = []
        for st in getattr(res, "structures", ()) or ():
            if getattr(st, "is_dummy", False):
                continue
            cell = getattr(st, "cell_obj", None)
            cdict: dict[str, Any] = {
                "phase": getattr(st, "phase_name", "phase"),
                "space_group": getattr(st, "space_group", ""),
                "weight_pct": round(float(st.weight_pct), 2) if getattr(st, "weight_pct", None) is not None else None,
            }
            if cell is not None:
                cdict["cell"] = {
                    "a": round(float(cell.a), 5),
                    "b": round(float(cell.b), 5),
                    "c": round(float(cell.c), 5),
                    "alpha": round(float(cell.alpha), 3),
                    "beta": round(float(cell.beta), 3),
                    "gamma": round(float(cell.gamma), 3),
                }
            struct_cells.append(cdict)
        result_summary = {
            "mode": getattr(res, "mode", ""),
            "converged": bool(getattr(res, "converged", False)),
            "iters_run": int(getattr(res, "iters_run", 0)),
            "r_wp": round(float(res.r_wp), 4),
            "r_p": round(float(res.r_p), 4),
            "r_exp": round(float(res.r_exp), 4),
            "gof": round(float(res.gof), 4),
            "structures": struct_cells,
        }

    truncated_inp = inp_text
    if len(truncated_inp) > max_inp_chars:
        truncated_inp = truncated_inp[:max_inp_chars] + "\n... [truncated]"

    return {
        "inp_path": str(inp_path) if inp_path else None,
        "inp_lines": len(inp_text.splitlines()),
        "is_fitting": workspace.is_fitting(),
        "last_error": last_err,
        "phases": phases,
        "n_refined_params": len(refined_list),
        "refined_params_preview": refined_list[:25],
        "last_result": result_summary,
        "inp_text": truncated_inp,
    }


def _toggle_param_in_text(
    inp_text: str,
    *,
    keyword_or_name: str,
    refine: bool,
    site_name: str = "",
) -> tuple[str | None, str]:
    """Surgically add/remove `@` refine marker on a target parameter line without PyQt6."""
    target = (keyword_or_name or "").strip()
    if not target:
        return None, "Parameter name or keyword must be non-empty."
    site_q = (site_name or "").strip()

    lines = inp_text.splitlines(keepends=True)
    num_pat = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    # Pattern matches `<target> @ <num>` or `<target> <num>` (with optional leading whitespace)
    kw_re = re.compile(rf"(\b{re.escape(target)}\b\s+)(?:(@)\s+)?{num_pat}")

    for idx, line in enumerate(lines):
        code = line.split("'", 1)[0]
        if site_q and not re.search(rf"\bsite\s+{re.escape(site_q)}\b", code):
            continue
        m = kw_re.search(code)
        if m is None:
            continue
        has_at = m.group(2) is not None
        if refine and has_at:
            return inp_text, f"Parameter '{target}' on line {idx + 1} is already refined (@)."
        if not refine and not has_at:
            return inp_text, f"Parameter '{target}' on line {idx + 1} is already fixed."
        if refine:
            replacement = f"{m.group(1)}@ {m.group(3)}"
        else:
            replacement = f"{m.group(1)}{m.group(3)}"
        new_line = line[: m.start()] + replacement + line[m.end() :]
        new_lines = list(lines)
        new_lines[idx] = new_line
        return "".join(new_lines), f"Updated '{target}' on line {idx + 1} to {'refined (@)' if refine else 'fixed'}."

    return (
        None,
        f"Could not locate parameter '{target}'"
        + (f" on site '{site_q}'" if site_q else "")
        + " in `.inp` text; use `propose_or_apply_inp_edit` with exact `find_text`/`replace_text` instead.",
    )


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------


class CrystraToolRegistry:
    """Mode-aware registry & executor for all Crystra AI tools."""

    def __init__(self, workspace: WorkspaceAdapter, cfg: AIConfig) -> None:
        self.workspace = workspace
        self.cfg = cfg
        self.pending_edits: list[PendingEdit] = []

    def tool_specs(self, mode: AIMode | None = None) -> list[ToolSpec]:
        active_mode = mode or self.cfg.resolved_mode()
        specs: list[ToolSpec] = [
            ToolSpec(
                name="get_workspace_state",
                description=(
                    "Inspect the active Crystra workspace: current .inp text, file path, parsed phases/sites, "
                    "refined parameters, latest fit statistics (Rwp/Rp/GoF/cell/wt%), and any active error."
                ),
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="run_sanity_check",
                description=(
                    "Run the deterministic Physics-Grounded Sanity Monitor (Beq bounds, occupancy & occ-Beq guard, "
                    "Zero_Error/displacement/background order, symmetry-expanded bond distances, Shannon radii, "
                    "Brown-Altermatt BVS, and positive residual unindexed peak spikes)."
                ),
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="diagnose_last_error",
                description=(
                    "Classify and explain the active Crystra error (or a custom error message) with exact .inp "
                    "source-line snippet, root cause, and actionable fixes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "error_text": {
                            "type": "string",
                            "description": "Optional error text; omit to diagnose the current workspace error.",
                        }
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="list_examples",
                description="List Crystra's bundled .inp example projects (37 cases across 10 modalities), optionally filtered by keyword.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Optional filter keyword (e.g. 'corundum', 'pdf', 'tof', 'qpa', 'pawley').",
                        }
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="load_skill",
                description=(
                    "Load a specialized Crystra knowledge skill module on demand. Available topics: "
                    "'core', 'socratic_coach', 'error_diagnostics', 'modalities_advanced', 'software_operation'."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "Skill topic key to load.",
                        }
                    },
                    "required": ["topic"],
                },
            ),
        ]

        if active_mode == AIMode.OPERATOR:
            specs.extend(
                [
                    ToolSpec(
                        name="load_example",
                        description="Load one of Crystra's bundled example .inp files into the active workspace.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "query_or_rel_path": {
                                    "type": "string",
                                    "description": "Relative path or unambiguous name (e.g. 'corundum_fpa' or '01_rietveld/corundum_fpa/corundum_fpa.inp').",
                                }
                            },
                            "required": ["query_or_rel_path"],
                        },
                    ),
                    ToolSpec(
                        name="propose_or_apply_inp_edit",
                        description=(
                            "Validate and propose (or apply if auto-apply is enabled) a surgical edit to the active .inp script. "
                            "Provide either (`find_text` + `replace_text`) OR full `new_inp_text`, plus a concise `reason`. "
                            "Crystra parses and syntax-checks the resulting .inp before accepting it."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "reason": {
                                    "type": "string",
                                    "description": "Short crystallographic explanation of why this edit is made.",
                                },
                                "find_text": {
                                    "type": "string",
                                    "description": "Exact existing snippet to replace (preferred for surgical edits).",
                                },
                                "replace_text": {
                                    "type": "string",
                                    "description": "Replacement snippet for `find_text`.",
                                },
                                "new_inp_text": {
                                    "type": "string",
                                    "description": "Complete replacement .inp text (use only if not supplying `find_text`).",
                                },
                            },
                            "required": ["reason"],
                        },
                    ),
                    ToolSpec(
                        name="set_parameter_refine",
                        description=(
                            "Toggle refinement (@) ON or OFF for a specific parameter keyword (e.g. 'beq', 'scale', 'z', 'occ') "
                            "optionally scoped to a specific atomic site. Guards against simultaneous occ+Beq co-refinement."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "parameter": {
                                    "type": "string",
                                    "description": "Parameter keyword or name (e.g. 'beq', 'scale', 'z', 'occ').",
                                },
                                "refine": {
                                    "type": "boolean",
                                    "description": "True to refine (@), False to fix.",
                                },
                                "site_name": {
                                    "type": "string",
                                    "description": "Optional atomic site label (e.g. 'Al', 'O1') when toggling site parameters.",
                                },
                                "reason": {
                                    "type": "string",
                                    "description": "Physical reason for toggling this parameter.",
                                },
                            },
                            "required": ["parameter", "refine"],
                        },
                    ),
                    ToolSpec(
                        name="run_refinement",
                        description=(
                            "Run the Crystra refinement solver on the current validated .inp script and return converged "
                            "fit metrics (Rwp, Rp, GoF, iterations) together with an automatic Physical Sanity check."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "iters": {
                                    "type": "integer",
                                    "description": "Optional iteration limit override (omit to use script default).",
                                }
                            },
                            "required": [],
                        },
                    ),
                    ToolSpec(
                        name="step_refinement",
                        description="Advance the refinement by a single Levenberg-Marquardt iteration to observe parameter movement.",
                        parameters={"type": "object", "properties": {}, "required": []},
                    ),
                    ToolSpec(
                        name="stop_refinement",
                        description="Stop an active refinement cleanly while keeping the best solution found so far.",
                        parameters={"type": "object", "properties": {}, "required": []},
                    ),
                    ToolSpec(
                        name="open_view",
                        description=(
                            "Open or focus a desktop diagnostic view: 'scan_window', 'parameters', '3d_structure', "
                            "'corr_matrix', 'weight_pie', 'waterfall', or 'fit_window'."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "view": {
                                    "type": "string",
                                    "description": "Target view key.",
                                }
                            },
                            "required": ["view"],
                        },
                    ),
                    ToolSpec(
                        name="export_output",
                        description="Export the current refinement to CIF, CSV, SVG, PDF, PNG, or DOCX at `output_path`.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "format": {
                                    "type": "string",
                                    "description": "Export format: 'cif', 'csv', 'svg', 'pdf', 'png', or 'docx'.",
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "Destination file path.",
                                },
                            },
                            "required": ["format", "output_path"],
                        },
                    ),
                ]
            )
        return specs

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a tool call with strict mode permission enforcement."""
        args = dict(arguments or {})
        mode = self.cfg.resolved_mode()

        if mode != AIMode.OPERATOR and name not in READ_ONLY_TOOL_NAMES:
            return {
                "ok": False,
                "blocked_by_guardrail": True,
                "error": (
                    f"Tool '{name}' is blocked in {mode.value.upper()} mode (JCE Guardrail #1: read-only coaching/explaining). "
                    "Explain the physical step to the user instead, or advise them to switch mode to 'AI Operator' if they want direct software control."
                ),
            }

        if name == "get_workspace_state":
            return {"ok": True, "workspace": build_workspace_snapshot(self.workspace)}

        if name == "run_sanity_check":
            doc = self.workspace.get_doc()
            if doc is None and (self.workspace.get_inp_text() or "").strip():
                _, doc, _ = parse_inp_text(self.workspace.get_inp_text(), inp_path=self.workspace.get_inp_path())
            rep = evaluate_physical_sanity(doc, self.workspace.get_last_result())
            return {"ok": True, "sanity": rep.to_compact_dict()}

        if name == "diagnose_last_error":
            err_txt = str(args.get("error_text") or "").strip() or self.workspace.get_last_error()
            diag = diagnose_error(err_txt, self.workspace.get_inp_text())
            return {"ok": True, "diagnosis": diag.to_dict()}

        if name == "list_examples":
            q = str(args.get("query") or "")
            items = catalog_bundled_examples(q)
            return {
                "ok": True,
                "count": len(items),
                "examples": [{"category": x["category"], "name": x["name"], "rel_path": x["rel_path"]} for x in items[:40]],
            }

        if name == "load_skill":
            topic = str(args.get("topic") or "")
            sk = load_skill(topic)
            if sk is None:
                avail = [s.topic for s in list_skills()]
                return {"ok": False, "error": f"Unknown skill '{topic}'. Available: {avail}"}
            return {"ok": True, "topic": sk.topic, "title": sk.title, "content": sk.content}

        # --- Operator-only mutating / control tools ---
        if name == "load_example":
            q = str(args.get("query_or_rel_path") or "").strip()
            if not q:
                return {"ok": False, "error": "Provide `query_or_rel_path`."}
            items = catalog_bundled_examples("")
            q_low = q.lower().replace("\\", "/")
            match = None
            for it in items:
                if it["rel_path"].lower() == q_low or it["name"].lower() == q_low:
                    match = it
                    break
            if match is None:
                hits = [it for it in items if q_low in it["rel_path"].lower()]
                if len(hits) == 1:
                    match = hits[0]
                elif len(hits) > 1:
                    return {
                        "ok": False,
                        "error": f"Multiple examples matched '{q}'; specify one of: {[h['rel_path'] for h in hits[:6]]}",
                    }
            if match is None:
                return {"ok": False, "error": f"No bundled example matched '{q}'."}
            ok, msg = self.workspace.load_example_file(Path(match["abs_path"]))
            return {"ok": ok, "message": msg, "loaded": match["rel_path"]}

        if name == "propose_or_apply_inp_edit":
            return self._exec_inp_edit(args)

        if name == "set_parameter_refine":
            return self._exec_set_param_refine(args)

        if name == "run_refinement":
            iters_raw = args.get("iters")
            iters = int(iters_raw) if isinstance(iters_raw, int) and iters_raw >= 0 else None
            ok, msg, res = self.workspace.run_refinement(iters=iters)
            if not ok:
                diag = diagnose_error(msg, self.workspace.get_inp_text())
                return {"ok": False, "error": msg, "diagnosis": diag.to_dict()}
            doc = self.workspace.get_doc()
            if doc is None and self.workspace.get_inp_text().strip():
                _, doc, _ = parse_inp_text(self.workspace.get_inp_text(), inp_path=self.workspace.get_inp_path())
            sanity = evaluate_physical_sanity(doc, res)
            payload: dict[str, Any] = {
                "ok": True,
                "message": msg,
                "sanity": sanity.to_compact_dict(),
            }
            if res is not None:
                payload["fit"] = {
                    "mode": getattr(res, "mode", ""),
                    "converged": bool(getattr(res, "converged", False)),
                    "iters_run": int(getattr(res, "iters_run", 0)),
                    "r_wp": round(float(res.r_wp), 4),
                    "r_p": round(float(res.r_p), 4),
                    "r_exp": round(float(res.r_exp), 4),
                    "gof": round(float(res.gof), 4),
                }
            return payload

        if name == "step_refinement":
            ok, msg = self.workspace.step_refinement()
            return {"ok": ok, "message": msg}

        if name == "stop_refinement":
            ok, msg = self.workspace.stop_refinement()
            return {"ok": ok, "message": msg}

        if name == "open_view":
            view = str(args.get("view") or "").strip().lower()
            ok, msg = self.workspace.open_view(view)
            return {"ok": ok, "message": msg}

        if name == "export_output":
            fmt = str(args.get("format") or "").strip().lower()
            out_p = str(args.get("output_path") or "").strip()
            if not fmt or not out_p:
                return {"ok": False, "error": "Both `format` and `output_path` are required."}
            ok, msg = self.workspace.export_output(fmt, Path(out_p))
            return {"ok": ok, "message": msg}

        return {"ok": False, "error": f"Unknown tool: '{name}'"}

    def _validate_and_stage_text(self, new_text: str, reason: str) -> dict[str, Any]:
        old_text = self.workspace.get_inp_text() or ""
        inp_path = self.workspace.get_inp_path()
        _, new_doc, parse_err = parse_inp_text(new_text, inp_path=inp_path)
        if parse_err is not None or new_doc is None:
            diag = diagnose_error(parse_err or "Parse error", new_text)
            return {
                "ok": False,
                "validation_failed": True,
                "error": f"Proposed .inp edit failed syntax validation (NOT applied): {parse_err}",
                "diagnosis": diag.to_dict(),
            }

        # Pre-flight physical warnings on proposed AST (e.g., occ+Beq trap or negative Beq)
        pre_sanity: SanityReport = evaluate_physical_sanity(new_doc, None)
        warnings = [
            f"[{it.status}] {it.metric}: {it.message}"
            for it in pre_sanity.items
            if it.status in ("WARN", "FAIL")
        ]

        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile="current.inp",
                tofile="proposed.inp",
                n=2,
            )
        )
        diff_text = "".join(diff_lines) or "(no textual changes)"

        edit = PendingEdit(
            reason=reason,
            old_text=old_text,
            new_text=new_text,
            diff_text=diff_text,
            applied=False,
            warnings=warnings,
        )

        if self.cfg.auto_apply_edits:
            ok, msg = self.workspace.set_inp_text(new_text)
            edit.applied = ok
            self.pending_edits.append(edit)
            return {
                "ok": ok,
                "applied": ok,
                "message": msg,
                "diff": diff_text[:2000],
                "pre_flight_warnings": warnings,
            }

        self.pending_edits.append(edit)
        return {
            "ok": True,
            "applied": False,
            "staged_for_user_approval": True,
            "message": "Validated edit staged as a preview patch card for user approval (auto-apply is OFF).",
            "diff": diff_text[:2000],
            "pre_flight_warnings": warnings,
        }

    def _exec_inp_edit(self, args: dict[str, Any]) -> dict[str, Any]:
        reason = str(args.get("reason") or "AI Operator edit").strip()
        old_text = self.workspace.get_inp_text() or ""

        if "find_text" in args and args.get("find_text") is not None:
            find_t = str(args["find_text"])
            repl_t = str(args.get("replace_text") or "")
            if not find_t:
                return {"ok": False, "error": "`find_text` cannot be empty."}
            if find_t not in old_text:
                return {
                    "ok": False,
                    "error": "`find_text` was not found verbatim in the current .inp script. Call `get_workspace_state` to copy exact text.",
                }
            new_text = old_text.replace(find_t, repl_t, 1)
        elif "new_inp_text" in args and args.get("new_inp_text") is not None:
            new_text = str(args["new_inp_text"])
        else:
            return {"ok": False, "error": "Provide either (`find_text` + `replace_text`) or `new_inp_text`."}

        return self._validate_and_stage_text(new_text, reason)

    def _exec_set_param_refine(self, args: dict[str, Any]) -> dict[str, Any]:
        param = str(args.get("parameter") or "").strip()
        refine = bool(args.get("refine", False))
        site_name = str(args.get("site_name") or "").strip()
        reason = str(args.get("reason") or f"Set '{param}' refine={refine}").strip()

        old_text = self.workspace.get_inp_text() or ""
        new_text, msg = _toggle_param_in_text(
            old_text,
            keyword_or_name=param,
            refine=refine,
            site_name=site_name,
        )
        if new_text is None:
            return {"ok": False, "error": msg}

        res = self._validate_and_stage_text(new_text, f"{reason} ({msg})")
        return res


def serialize_tool_result(obj: dict[str, Any], *, max_chars: int = 8000) -> str:
    """Compact JSON serializer for feeding tool results back to any LLM provider."""
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(txt) > max_chars:
        return txt[: max_chars - 24] + '..."_truncated":true}'
    return txt
