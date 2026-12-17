"""Tests for Crystra AI Coach guardrails, Operator closed-loop self-correction, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crystra.ai.agent import CrystraAIAgent
from crystra.ai.config import AIConfig, AIMode
from crystra.ai.tools import CrystraToolRegistry, HeadlessWorkspaceAdapter
from crystra.cli.main import main as cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAP_INP = REPO_ROOT / "examples" / "11_ai_coach_demo" / "corundum_ai_coach_trap" / "corundum_ai_trap.inp"
CORUNDUM_INP = REPO_ROOT / "examples" / "01_rietveld" / "corundum_fpa" / "corundum_fpa.inp"


def test_coach_and_explain_modes_architecturally_block_mutating_tools() -> None:
    ws = HeadlessWorkspaceAdapter(inp_path=TRAP_INP)
    for mode in (AIMode.COACH, AIMode.EXPLAIN):
        cfg = AIConfig(provider_id="ollama", mode=mode.value)
        reg = CrystraToolRegistry(ws, cfg)
        spec_names = {s.name for s in reg.tool_specs(mode)}
        assert "get_workspace_state" in spec_names
        assert "run_sanity_check" in spec_names
        assert "propose_or_apply_inp_edit" not in spec_names
        assert "run_refinement" not in spec_names

        # Even direct execution of mutating tool must be rejected by guardrail
        blocked = reg.execute("run_refinement", {})
        assert not blocked["ok"]
        assert blocked.get("blocked_by_guardrail") is True

        blocked_edit = reg.execute("propose_or_apply_inp_edit", {"reason": "test", "new_inp_text": "xdd foo.xy"})
        assert not blocked_edit["ok"]
        assert blocked_edit.get("blocked_by_guardrail") is True


def test_operator_self_corrects_bad_syntax_fixes_trap_and_runs_real_fit() -> None:
    ws = HeadlessWorkspaceAdapter(inp_path=TRAP_INP)
    original_text = ws.get_inp_text()
    cfg = AIConfig(
        provider_id="openai",
        model="mock-op",
        api_key="sk-mock",
        mode=AIMode.OPERATOR.value,
        auto_apply_edits=True,
        max_tool_steps=8,
    )

    # Scripted 5-step mock LLM conversation exercising the full closed loop:
    # Step 1: inspect workspace & sanity
    # Step 2: propose intentionally broken `.inp` syntax (must be rejected without corrupting workspace)
    # Step 3: self-correct with valid surgical edits removing occ-Beq trap, negative Beq, and large ZE
    # Step 4: execute real Crystra refinement
    # Step 5: deliver final physics-grounded report
    scripted_responses: list[dict[str, Any]] = [
        {
            "model": "mock-op",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "run_sanity_check", "arguments": "{}"}}
                        ],
                    },
                }
            ],
        },
        {
            "model": "mock-op",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "propose_or_apply_inp_edit",
                                    "arguments": json.dumps(
                                        {
                                            "reason": "Broken syntax attempt",
                                            "new_inp_text": "xdd corundum_fpa.xye\n   STR(R_-3_c, Broken\n",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
        },
        {
            "model": "mock-op",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "propose_or_apply_inp_edit",
                                    "arguments": json.dumps(
                                        {
                                            "reason": "Fix Al negative Beq, freeze Al occ=1.0, reset ZE=0.0",
                                            "find_text": "   ZE(@, 0.12)\n\n   STR(R_-3_c, Corundum_Al2O3)\n      Hexagonal(@ 4.752, @ 12.980)\n      site Al  z @ 0.350  occ Al+3 @ 1.0  beq @ -0.80",
                                            "replace_text": "   ZE(@, 0.0)\n\n   STR(R_-3_c, Corundum_Al2O3)\n      Hexagonal(@ 4.752, @ 12.980)\n      site Al  z @ 0.350  occ Al+3 1.0  beq @ 0.35",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
        },
        {
            "model": "mock-op",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c4", "type": "function", "function": {"name": "run_refinement", "arguments": "{}"}}
                        ],
                    },
                }
            ],
        },
        {
            "model": "mock-op",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Fixed Al occ/Beq and ZE, refined corundum cleanly, and verified Physical Sanity = PASS.",
                    },
                }
            ],
        },
    ]

    def fake_transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> tuple[dict[str, Any], float]:
        assert scripted_responses, "Unexpected extra LLM call"
        return scripted_responses.pop(0), 5.0

    agent = CrystraAIAgent(ws, cfg, transport=fake_transport)
    turn = agent.send_message("Diagnose and fix this corundum script, then refine and verify BVS.")

    assert not turn.cancelled
    assert len(turn.tool_traces) == 4
    assert turn.tool_traces[0].name == "run_sanity_check" and turn.tool_traces[0].ok
    assert turn.tool_traces[1].name == "propose_or_apply_inp_edit" and not turn.tool_traces[1].ok  # syntax rejected!
    assert turn.tool_traces[2].name == "propose_or_apply_inp_edit" and turn.tool_traces[2].ok
    assert turn.tool_traces[3].name == "run_refinement" and turn.tool_traces[3].ok
    assert turn.sanity_report is not None
    assert turn.sanity_report.overall_status == "PASS", turn.sanity_report.to_markdown()
    assert ws.get_last_result() is not None
    assert ws.get_last_result().r_wp < 15.0

    # Undo restores original script cleanly
    ok_undo, _ = ws.undo_inp_edit()
    assert ok_undo
    assert ws.get_inp_text() == original_text


def test_operator_preview_mode_stages_without_mutating() -> None:
    ws = HeadlessWorkspaceAdapter(inp_path=TRAP_INP)
    before = ws.get_inp_text()
    cfg = AIConfig(provider_id="ollama", mode=AIMode.OPERATOR.value, auto_apply_edits=False)
    reg = CrystraToolRegistry(ws, cfg)

    res = reg.execute(
        "set_parameter_refine",
        {"parameter": "beq", "refine": False, "site_name": "O", "reason": "Fix O Beq first"},
    )
    assert res["ok"]
    assert res["applied"] is False
    assert res["staged_for_user_approval"] is True
    assert ws.get_inp_text() == before  # untouched until user approves!
    assert len(reg.pending_edits) == 1
    assert "beq 0.45" in reg.pending_edits[0].new_text


def test_cli_ai_and_skill_subcommands(tmp_path: Path, capsys: Any) -> None:
    assert cli_main(["info"]) == 0
    out_info = capsys.readouterr().out
    assert "AI-0.3.0" in out_info
    assert "AI Coach: ENABLED" in out_info

    assert cli_main(["skill", "list"]) == 0
    out_sk = capsys.readouterr().out
    assert "socratic_coach" in out_sk
    assert "software_operation" in out_sk

    exp_dir = tmp_path / "exported_skill"
    assert cli_main(["skill", "export", str(exp_dir)]) == 0
    assert (exp_dir / "SKILL.md").is_file()
    assert (exp_dir / "references" / "00_crystra_core.md").is_file()
    assert (exp_dir / "references" / "01_socratic_coach.md").is_file()

    # Trap file fails strict offline sanity check (exit code 2)
    assert cli_main(["ai", "check", str(TRAP_INP), "--strict"]) == 2
    out_trap = capsys.readouterr().out
    assert "FAIL" in out_trap

    # Real corundum run passes strict offline sanity & BVS check (exit code 0)
    assert cli_main(["ai", "check", str(CORUNDUM_INP), "--run", "--strict", "--json"]) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["overall_status"] == "PASS"
    assert len(out_ok["bvs"]) >= 1

    # Offline diagnose runs cleanly with zero API key
    assert cli_main(["ai", "diagnose", str(TRAP_INP), "--offline"]) == 0
    out_diag = capsys.readouterr().out
    assert "Physical Sanity Monitor" in out_diag
