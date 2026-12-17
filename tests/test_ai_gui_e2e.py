"""Headless PyQt6 end-to-end tests for Crystra AI Coach dock, dialogs, and live operator bridge."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from crystra.ai.config import AIConfig, AIMode
from crystra.ai.settings_dialog import AISettingsDialog, AISkillViewerDialog
from crystra.gui.main_window import MainWindow


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAP_INP = REPO_ROOT / "examples" / "11_ai_coach_demo" / "corundum_ai_coach_trap" / "corundum_ai_trap.inp"
CORUNDUM_INP = REPO_ROOT / "examples" / "01_rietveld" / "corundum_fpa" / "corundum_fpa.inp"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump_events(app: QApplication, timeout_s: float, cond: Any) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(cond())


def test_main_window_ai_dock_sanity_monitor_and_error_banner(qapp: QApplication, tmp_path: Path) -> None:
    mw = MainWindow()
    try:
        assert "AI-0.3.0" in mw.windowTitle()
        assert hasattr(mw, "ai_coach_dock")
        assert hasattr(mw, "ai_coach_widget")
        assert hasattr(mw, "menu_ai")

        ai = mw.ai_coach_widget

        # 1. Load trap case -> Sanity Monitor table immediately shows FAIL/WARN rows offline
        assert mw.load_inp(TRAP_INP)
        qapp.processEvents()
        assert "FAIL" in ai.lbl_sanity_status.text()
        assert ai.tbl_sanity.rowCount() >= 3

        # 2. Trigger an error -> red error banner appears and offline error diagnosis renders
        mw._log_error("Unknown space group 'BadSG' on line 12")
        qapp.processEvents()
        assert not ai.error_banner.isHidden()
        ai.run_offline_error_diagnosis()
        assert "Space Group" in ai.chat_view.toPlainText()

        # 3. Load clean Corundum FPA in tmp_path and run real refinement -> Sanity Monitor turns PASS with BVS
        work_cor = tmp_path / "corundum_fpa"
        shutil.copytree(CORUNDUM_INP.parent, work_cor)
        assert mw.load_inp(work_cor / CORUNDUM_INP.name)
        assert mw.send_and_run()
        finished = _pump_events(qapp, 30.0, lambda: (not mw.is_fitting) and (mw.state.last_result is not None))
        assert finished, "Refinement did not finish within 30s"
        qapp.processEvents()
        assert "PASS" in ai.lbl_sanity_status.text()
        assert ai.error_banner.isHidden()
    finally:
        mw.close()
        qapp.processEvents()


def test_ai_settings_and_skill_viewer_dialogs(qapp: QApplication, tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("CRYSTRA_CONFIG_DIR", str(tmp_path))

    cfg = AIConfig(provider_id="google_gemini", mode=AIMode.COACH.value)
    dlg = AISettingsDialog(cfg)
    try:
        # Switch preset to DeepSeek -> Base URL & model update cleanly
        ds_idx = dlg.cmb_provider.findData("deepseek")
        assert ds_idx >= 0
        dlg.cmb_provider.setCurrentIndex(ds_idx)
        qapp.processEvents()
        assert "deepseek" in dlg.ed_base_url.text().lower()
        built = dlg.build_config()
        assert built.provider_id == "deepseek"
        assert built.resolved_model() == "deepseek-chat"
    finally:
        dlg.close()

    sk_dlg = AISkillViewerDialog()
    try:
        assert sk_dlg.list_skills.count() == 5
        assert "Crystra Core Skill" in sk_dlg.viewer.toPlainText()
    finally:
        sk_dlg.close()


def test_gui_operator_preview_apply_and_undo_with_live_mock_http(qapp: QApplication) -> None:
    responses: list[dict[str, Any]] = [
        {
            "model": "mock-gui",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "g1",
                                "type": "function",
                                "function": {
                                    "name": "propose_or_apply_inp_edit",
                                    "arguments": json.dumps(
                                        {
                                            "reason": "Reset Al Beq to 0.35 and fix Al occupancy",
                                            "find_text": "site Al  z @ 0.350  occ Al+3 @ 1.0  beq @ -0.80",
                                            "replace_text": "site Al  z @ 0.350  occ Al+3 1.0  beq @ 0.35",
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
            "model": "mock-gui",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "I have staged a syntax-verified patch fixing Al occ and Beq. Click Apply Patch to confirm.",
                    },
                }
            ],
        },
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(responses.pop(0)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    mw = MainWindow()
    try:
        assert mw.load_inp(TRAP_INP)
        original_inp = mw.inp_editor.toPlainText()
        ai = mw.ai_coach_widget
        ai._cfg = AIConfig(
            provider_id="openai",
            base_url=f"http://127.0.0.1:{httpd.server_port}/v1",
            model="mock-gui",
            api_key="sk-local-test",
            mode=AIMode.OPERATOR.value,
            auto_apply_edits=False,
        )
        ai._agent.update_config(ai._cfg)
        ai._refresh_header_badges()

        ai._dispatch_prompt("Please fix the negative Al Beq and occ-Beq trap.")
        done = _pump_events(qapp, 10.0, lambda: ai.btn_send.isEnabled() and (not ai.patch_card.isHidden()))
        assert done, "AI worker did not stage PendingEdit card in time"
        assert mw.inp_editor.toPlainText() == original_inp  # untouched before approval

        # Click Apply Patch -> editor updates cleanly and Sanity Monitor no longer FAILs
        ai.btn_apply_patch.click()
        qapp.processEvents()
        assert "beq @ 0.35" in mw.inp_editor.toPlainText()
        assert "occ Al+3 1.0" in mw.inp_editor.toPlainText()
        assert "FAIL" not in ai.lbl_sanity_status.text()

        # Click Undo Last Edit -> restores exact original text
        ai.btn_undo_patch.click()
        qapp.processEvents()
        assert mw.inp_editor.toPlainText() == original_inp
    finally:
        mw.close()
        qapp.processEvents()
        httpd.shutdown()
        httpd.server_close()
