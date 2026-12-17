"""Closed-loop multi-turn AI Coach & Operator agent orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from crystra.ai.config import AIConfig, AIMode
from crystra.ai.error_diagnostics import diagnose_error
from crystra.ai.providers import ChatMessage, LLMResponse, ProviderError, call_llm
from crystra.ai.sanity import SanityReport, evaluate_physical_sanity
from crystra.ai.skill_registry import build_system_prompt
from crystra.ai.tools import (
    CrystraToolRegistry,
    PendingEdit,
    WorkspaceAdapter,
    build_workspace_snapshot,
    serialize_tool_result,
)
from crystra.gui.models import parse_inp_text


@dataclass
class ToolTraceEntry:
    """Audit record for one tool invocation inside an agent turn."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    summary: str


@dataclass
class AgentTurnResult:
    """Final structured output of one user turn through `CrystraAIAgent`."""

    text: str
    tool_traces: list[ToolTraceEntry] = field(default_factory=list)
    pending_edits: list[PendingEdit] = field(default_factory=list)
    sanity_report: SanityReport | None = None
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    cancelled: bool = False


def _summarize_tool_output(name: str, result: dict[str, Any]) -> str:
    if not result.get("ok"):
        return str(result.get("error") or "failed")[:140]
    if name == "get_workspace_state":
        ws = result.get("workspace") or {}
        n_ph = len(ws.get("phases") or [])
        n_ref = ws.get("n_refined_params", 0)
        lr = ws.get("last_result")
        if lr:
            return f"{n_ph} phase(s), {n_ref} refined, Rwp={lr.get('r_wp')}%, GoF={lr.get('gof')}"
        return f"{n_ph} phase(s), {n_ref} refined"
    if name == "run_sanity_check":
        sn = result.get("sanity") or {}
        c = sn.get("counts") or {}
        return f"{sn.get('overall_status', '?')} ({c.get('fail', 0)} FAIL, {c.get('warn', 0)} WARN, {c.get('pass', 0)} PASS)"
    if name == "diagnose_last_error":
        dg = result.get("diagnosis") or {}
        return f"{dg.get('category', 'Error')} (line {dg.get('error_line') or '?'})"
    if name == "run_refinement":
        fit = result.get("fit") or {}
        sn = result.get("sanity") or {}
        return f"Rwp={fit.get('r_wp')}%, GoF={fit.get('gof')}, sanity={sn.get('overall_status', '?')}"
    if name in ("propose_or_apply_inp_edit", "set_parameter_refine"):
        tag = "applied" if result.get("applied") else "staged for preview"
        return f"syntax OK ({tag})"
    if name == "load_skill":
        return f"loaded skill '{result.get('topic', '')}'"
    return str(result.get("message") or "ok")[:140]


class CrystraAIAgent:
    """Model-agnostic physics-grounded AI Coach, Explainer, and Software Operator."""

    def __init__(
        self,
        workspace: WorkspaceAdapter,
        cfg: AIConfig,
        *,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]] | None = None,
    ) -> None:
        self.workspace = workspace
        self.cfg = cfg
        self.transport = transport
        self.history: list[ChatMessage] = []

    def update_config(self, cfg: AIConfig) -> None:
        self.cfg = cfg

    def reset_conversation(self) -> None:
        self.history.clear()

    def current_sanity_report(self) -> SanityReport:
        doc = self.workspace.get_doc()
        if doc is None and (self.workspace.get_inp_text() or "").strip():
            _, doc, _ = parse_inp_text(self.workspace.get_inp_text(), inp_path=self.workspace.get_inp_path())
        return evaluate_physical_sanity(doc, self.workspace.get_last_result())

    def offline_sanity_summary(self) -> str:
        """Deterministic offline physical sanity report (zero LLM API calls)."""
        return self.current_sanity_report().to_markdown()

    def offline_error_summary(self, error_text: str = "") -> str:
        """Deterministic offline error diagnosis (zero LLM API calls)."""
        err = error_text.strip() or self.workspace.get_last_error()
        return diagnose_error(err, self.workspace.get_inp_text()).to_markdown()

    def _build_context_block(self) -> str:
        snap = build_workspace_snapshot(self.workspace, max_inp_chars=2400)
        sanity = self.current_sanity_report()
        lines = [
            "## Live Workspace Grounding (Auto-Injected)",
            f"- Active file: `{snap['inp_path'] or '<unsaved>'}` ({snap['inp_lines']} lines)",
            f"- Refined parameters: {snap['n_refined_params']} | Fitting active: {snap['is_fitting']}",
        ]
        if snap["last_error"]:
            lines.append(f"- **Active Error:** `{snap['last_error'][:300]}`")
        lr = snap.get("last_result")
        if lr:
            lines.append(
                f"- Latest fit: mode=`{lr['mode']}`, converged=`{lr['converged']}`, iters=`{lr['iters_run']}`, "
                f"Rwp=`{lr['r_wp']}%`, Rp=`{lr['r_p']}%`, GoF=`{lr['gof']}`"
            )
        lines.append(sanity.to_markdown())
        return "\n".join(lines)

    def send_message(
        self,
        user_text: str,
        *,
        on_tool_event: Callable[[ToolTraceEntry], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentTurnResult:
        """Execute one user turn with multi-step closed-loop tool calling."""
        prompt_text = (user_text or "").strip()
        if not prompt_text:
            return AgentTurnResult(text="")

        mode = self.cfg.resolved_mode()
        sys_prompt = build_system_prompt(
            mode,
            language=self.cfg.language,
            extra_topics=self.cfg.enabled_extra_skills,
            include_fallback_tool_instructions=True,
        )
        live_ctx = self._build_context_block()
        full_system = f"{sys_prompt}\n\n---\n\n{live_ctx}"

        registry = CrystraToolRegistry(self.workspace, self.cfg)
        tools = registry.tool_specs(mode)

        # Keep recent conversation history bounded for token economy
        trimmed_history = self.history[-16:]
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=full_system),
            *trimmed_history,
            ChatMessage(role="user", content=prompt_text),
        ]

        tool_traces: list[ToolTraceEntry] = []
        total_latency_ms = 0.0
        total_usage: dict[str, int] = {}
        last_resp: LLMResponse | None = None
        max_steps = max(1, int(self.cfg.max_tool_steps))

        t0_all = time.perf_counter()
        final_text = ""

        for _step in range(max_steps):
            if cancel_check and cancel_check():
                return AgentTurnResult(
                    text="Stopped by user.",
                    tool_traces=tool_traces,
                    pending_edits=list(registry.pending_edits),
                    sanity_report=self.current_sanity_report(),
                    cancelled=True,
                )

            resp = call_llm(self.cfg, messages, tools=tools, transport=self.transport)
            last_resp = resp
            total_latency_ms += resp.latency_ms
            for k, v in resp.usage.items():
                total_usage[k] = total_usage.get(k, 0) + v

            if not resp.tool_calls:
                final_text = resp.text.strip()
                break

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=resp.text,
                    tool_calls=list(resp.tool_calls),
                )
            )

            for tc in resp.tool_calls:
                if cancel_check and cancel_check():
                    return AgentTurnResult(
                        text="Stopped by user.",
                        tool_traces=tool_traces,
                        pending_edits=list(registry.pending_edits),
                        sanity_report=self.current_sanity_report(),
                        cancelled=True,
                    )
                res_dict = registry.execute(tc.name, tc.arguments)
                entry = ToolTraceEntry(
                    name=tc.name,
                    arguments=dict(tc.arguments),
                    ok=bool(res_dict.get("ok")),
                    summary=_summarize_tool_output(tc.name, res_dict),
                )
                tool_traces.append(entry)
                if on_tool_event is not None:
                    try:
                        on_tool_event(entry)
                    except Exception:
                        pass
                messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=serialize_tool_result(res_dict),
                    )
                )
        else:
            # Reached max_steps while still invoking tools — request concise wrap-up without tools
            messages.append(
                ChatMessage(
                    role="user",
                    content="Summarize your findings and current workspace status concisely without calling more tools.",
                )
            )
            resp = call_llm(self.cfg, messages, tools=(), transport=self.transport)
            last_resp = resp
            total_latency_ms += resp.latency_ms
            final_text = resp.text.strip()

        if not final_text and tool_traces:
            final_text = "Completed actions: " + "; ".join(f"{t.name} ({t.summary})" for t in tool_traces)

        # Persist clean user + assistant turn in history
        self.history.append(ChatMessage(role="user", content=prompt_text))
        self.history.append(ChatMessage(role="assistant", content=final_text))

        elapsed_total = (time.perf_counter() - t0_all) * 1000.0
        return AgentTurnResult(
            text=final_text,
            tool_traces=tool_traces,
            pending_edits=list(registry.pending_edits),
            sanity_report=self.current_sanity_report(),
            provider=last_resp.provider if last_resp else self.cfg.preset().label,
            model=last_resp.model if last_resp else self.cfg.resolved_model(),
            latency_ms=total_latency_ms or elapsed_total,
            usage=total_usage,
            cancelled=False,
        )
