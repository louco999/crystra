"""PyQt6 AI Coach & Agent Dock Widget for Crystra AI Edition."""

from __future__ import annotations

import html
import re
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from crystra.ai.agent import AgentTurnResult, CrystraAIAgent, ToolTraceEntry
from crystra.ai.config import AIConfig, AIMode, load_ai_config, save_ai_config
from crystra.ai.gui_bridge import AIAgentWorker, GuiWorkspaceAdapter
from crystra.ai.sanity import SanityReport
from crystra.ai.settings_dialog import AISettingsDialog, AISkillViewerDialog
from crystra.ai.tools import PendingEdit


_STATUS_BG: dict[str, str] = {
    "PASS": "#dcfce7",
    "WARN": "#fef3c7",
    "FAIL": "#fee2e2",
}
_STATUS_FG: dict[str, str] = {
    "PASS": "#166534",
    "WARN": "#92400e",
    "FAIL": "#991b1b",
}


def _md_to_html(text: str) -> str:
    """Compact safe Markdown -> HTML converter for chat bubbles (zero external deps)."""
    if not text:
        return ""

    # Preserve fenced code blocks before escaping inline markdown
    code_blocks: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code = html.escape(m.group(2).strip("\n"))
        idx = len(code_blocks)
        code_blocks.append(
            "<pre style='background:#f1f5f9;border:1px solid #cbd5e1;border-radius:4px;"
            "padding:6px 8px;margin:4px 0;font-family:Consolas,monospace;font-size:11px;"
            "white-space:pre-wrap;'>"
            f"{code}</pre>"
        )
        return f"@@CODEBLOCK_{idx}@@"

    staged = re.sub(r"```([A-Za-z0-9_-]*)\n(.*?)```", _stash_code, text, flags=re.DOTALL)
    lines = staged.splitlines()
    html_parts: list[str] = []
    in_list = False

    def _fmt_inline(raw: str) -> str:
        s = html.escape(raw)
        s = re.sub(
            r"`([^`]+)`",
            r"<code style='background:#eef2f7;padding:1px 3px;border-radius:3px;font-family:Consolas,monospace;font-size:11px;'>\1</code>",
            s,
        )
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", s)
        return s

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("@@CODEBLOCK_") and stripped.endswith("@@"):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            idx = int(stripped[len("@@CODEBLOCK_") : -2])
            html_parts.append(code_blocks[idx])
            continue
        if stripped.startswith("### "):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(
                f"<div style='font-weight:700;color:#0f172a;margin:6px 0 3px 0;font-size:12.5px;'>{_fmt_inline(stripped[4:])}</div>"
            )
        elif stripped.startswith("## "):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(
                f"<div style='font-weight:700;color:#0f172a;margin:7px 0 3px 0;font-size:13px;'>{_fmt_inline(stripped[3:])}</div>"
            )
        elif re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            if not in_list:
                html_parts.append("<ul style='margin:3px 0 4px 16px;padding:0;'>")
                in_list = True
            item_body = re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)
            html_parts.append(f"<li style='margin:1px 0;'>{_fmt_inline(item_body)}</li>")
        elif not stripped:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append("<div style='height:4px;'></div>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<div style='margin:2px 0;line-height:1.42;'>{_fmt_inline(stripped)}</div>")

    if in_list:
        html_parts.append("</ul>")

    out = "".join(html_parts)
    for idx, blk in enumerate(code_blocks):
        out = out.replace(f"@@CODEBLOCK_{idx}@@", blk)
    return out


class _PromptInputEdit(QPlainTextEdit):
    """Multi-line prompt box: Enter sends, Shift+Enter inserts newline."""

    send_requested = pyqtSignal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            mods = event.modifiers()
            if not (mods & Qt.KeyboardModifier.ShiftModifier):
                self.send_requested.emit()
                event.accept()
                return
        super().keyPressEvent(event)


class AICoachDockWidget(QWidget):
    """Right-hand dock combining live Physical Sanity Monitor + Multi-API AI Coach & Operator."""

    def __init__(self, main_window: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ai_coach_dock_widget")
        self.setMinimumWidth(340)

        self._mw = main_window
        self._cfg: AIConfig = load_ai_config()
        self._adapter = GuiWorkspaceAdapter(main_window)
        self._agent = CrystraAIAgent(self._adapter, self._cfg)
        self._worker: AIAgentWorker | None = None
        self._pending_edit: PendingEdit | None = None
        self._messages_html: list[str] = []

        self._build_ui()
        self._refresh_header_badges()
        self._append_welcome_card()
        self.refresh_sanity_monitor()

    # ------------------------------------------------------------------
    # Public Properties & Hooks
    # ------------------------------------------------------------------

    @property
    def config(self) -> AIConfig:
        return self._cfg

    @property
    def adapter(self) -> GuiWorkspaceAdapter:
        return self._adapter

    @property
    def agent(self) -> CrystraAIAgent:
        return self._agent

    def on_workspace_synced(self, _state: Any) -> None:
        if not self._adapter.get_last_error():
            self._hide_error_banner()
        self.refresh_sanity_monitor()

    def on_refinement_finished(self, result: Any) -> None:
        self._adapter.record_result(result)
        self._hide_error_banner()
        self.refresh_sanity_monitor()

    def on_workspace_error(self, message: str) -> None:
        self._adapter.record_error(message)
        self._show_error_banner(message)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- Row 1: Mode Selector + Action Buttons ---
        top_row = QHBoxLayout()
        top_row.setSpacing(4)

        self.cmb_mode = QComboBox(self)
        self.cmb_mode.setObjectName("cmb_dock_ai_mode")
        self.cmb_mode.addItem("Socratic Coach", AIMode.COACH.value)
        self.cmb_mode.addItem("Explainer & Q&A", AIMode.EXPLAIN.value)
        self.cmb_mode.addItem("AI Operator", AIMode.OPERATOR.value)
        self.cmb_mode.setToolTip(
            "Socratic Coach: Physics-grounded read-only JCE coaching\n"
            "Explainer & Q&A: Syntax, error & software explanations\n"
            "AI Operator: Direct validated tool control of Crystra"
        )
        m_idx = self.cmb_mode.findData(self._cfg.resolved_mode().value)
        self.cmb_mode.setCurrentIndex(max(0, m_idx))
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)

        self.btn_settings = QPushButton("API Settings", self)
        self.btn_settings.setObjectName("btn_ai_settings")
        self.btn_settings.clicked.connect(self.open_settings_dialog)

        self.btn_skills = QPushButton("Skills", self)
        self.btn_skills.setObjectName("btn_ai_skills")
        self.btn_skills.clicked.connect(self.open_skill_viewer)

        self.btn_clear = QPushButton("Clear", self)
        self.btn_clear.setObjectName("btn_ai_clear")
        self.btn_clear.clicked.connect(self._on_clear_chat)

        top_row.addWidget(self.cmb_mode, 1)
        top_row.addWidget(self.btn_settings)
        top_row.addWidget(self.btn_skills)
        top_row.addWidget(self.btn_clear)
        root.addLayout(top_row)

        # --- Row 2: Active Provider & Model Status Strip ---
        self.lbl_provider_pill = QLabel("", self)
        self.lbl_provider_pill.setObjectName("lbl_ai_provider_pill")
        self.lbl_provider_pill.setStyleSheet(
            "background:#f8fafc;border:1px solid #cbd5e1;border-radius:4px;"
            "padding:3px 7px;color:#334155;font-size:11px;"
        )
        root.addWidget(self.lbl_provider_pill)

        # --- Active Error Alert Banner (Hidden by default) ---
        self.error_banner = QFrame(self)
        self.error_banner.setObjectName("ai_error_banner")
        self.error_banner.setStyleSheet(
            "QFrame#ai_error_banner { background:#fef2f2; border:1px solid #fca5a5; border-radius:5px; }"
        )
        eb_lay = QVBoxLayout(self.error_banner)
        eb_lay.setContentsMargins(8, 6, 8, 6)
        eb_lay.setSpacing(4)
        self.lbl_error_preview = QLabel("", self.error_banner)
        self.lbl_error_preview.setWordWrap(True)
        self.lbl_error_preview.setStyleSheet("color:#991b1b;font-size:11px;font-weight:600;")
        eb_btns = QHBoxLayout()
        self.btn_err_offline = QPushButton("Explain Offline", self.error_banner)
        self.btn_err_offline.setObjectName("btn_ai_explain_error_offline")
        self.btn_err_offline.setStyleSheet(
            "QPushButton { background:#ffffff; color:#991b1b; border:1px solid #f87171; border-radius:4px; padding:2px 8px; font-size:11px; }"
            "QPushButton:hover { background:#fee2e2; }"
        )
        self.btn_err_offline.clicked.connect(self.run_offline_error_diagnosis)
        self.btn_err_ai = QPushButton("Ask AI to Diagnose", self.error_banner)
        self.btn_err_ai.setObjectName("btn_ai_explain_error_llm")
        self.btn_err_ai.setStyleSheet(
            "QPushButton { background:#dc2626; color:#ffffff; border:none; border-radius:4px; padding:2px 9px; font-size:11px; font-weight:600; }"
            "QPushButton:hover { background:#b91c1c; }"
        )
        self.btn_err_ai.clicked.connect(self._on_quick_explain_error)
        eb_btns.addWidget(self.btn_err_offline)
        eb_btns.addWidget(self.btn_err_ai)
        eb_btns.addStretch(1)
        eb_lay.addWidget(self.lbl_error_preview)
        eb_lay.addLayout(eb_btns)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        # --- Vertical Splitter: Physical Sanity Monitor (top) + Chat (bottom) ---
        splitter = QSplitter(Qt.Orientation.Vertical, self)

        # Top pane: Live Physical Sanity Monitor
        sanity_box = QFrame(splitter)
        sanity_box.setObjectName("ai_sanity_panel")
        sanity_box.setStyleSheet(
            "QFrame#ai_sanity_panel { background:#ffffff; border:1px solid #d1d5db; border-radius:5px; }"
        )
        s_lay = QVBoxLayout(sanity_box)
        s_lay.setContentsMargins(6, 5, 6, 5)
        s_lay.setSpacing(4)

        s_hdr = QHBoxLayout()
        self.lbl_sanity_status = QLabel("Physical Sanity Monitor: Ready", sanity_box)
        self.lbl_sanity_status.setObjectName("lbl_ai_sanity_status")
        self.lbl_sanity_status.setStyleSheet("font-weight:700;font-size:11.5px;color:#0f172a;")
        self.btn_refresh_sanity = QPushButton("Check", sanity_box)
        self.btn_refresh_sanity.setObjectName("btn_ai_refresh_sanity")
        self.btn_refresh_sanity.setFixedHeight(22)
        self.btn_refresh_sanity.setStyleSheet(
            "QPushButton { background:#f1f5f9; color:#0f172a; border:1px solid #cbd5e1; border-radius:4px; padding:1px 8px; font-size:11px; }"
            "QPushButton:hover { background:#e2e8f0; }"
        )
        self.btn_refresh_sanity.clicked.connect(self.run_offline_sanity_check)
        s_hdr.addWidget(self.lbl_sanity_status, 1)
        s_hdr.addWidget(self.btn_refresh_sanity)
        s_lay.addLayout(s_hdr)

        self.tbl_sanity = QTableWidget(0, 4, sanity_box)
        self.tbl_sanity.setObjectName("tbl_ai_sanity")
        self.tbl_sanity.setHorizontalHeaderLabels(["Category", "Metric", "Value", "Status"])
        self.tbl_sanity.verticalHeader().setVisible(False)
        self.tbl_sanity.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_sanity.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_sanity.setAlternatingRowColors(True)
        self.tbl_sanity.setStyleSheet(
            "QTableWidget { background:#ffffff; color:#0f172a; alternate-background-color:#f8fafc; "
            "font-size:11px; gridline-color:#e2e8f0; border:1px solid #e2e8f0; }"
            "QHeaderView::section { background:#f1f5f9; color:#334155; font-weight:600; "
            "padding:3px 5px; border:none; border-bottom:1px solid #cbd5e1; font-size:11px; }"
        )
        hh = self.tbl_sanity.horizontalHeader()
        hh.setMinimumSectionSize(54)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl_sanity.setColumnWidth(3, 56)
        self.tbl_sanity.setMinimumHeight(96)
        s_lay.addWidget(self.tbl_sanity, 1)

        # Bottom pane: Quick actions + Chat + Pending Patch + Input
        chat_pane = QWidget(splitter)
        c_lay = QVBoxLayout(chat_pane)
        c_lay.setContentsMargins(0, 2, 0, 0)
        c_lay.setSpacing(5)

        # Quick action chips
        chips = QHBoxLayout()
        chips.setSpacing(4)
        for label, obj_name, handler in (
            ("Diagnose Fit", "btn_chip_diagnose", self._on_quick_diagnose),
            ("Next Stage", "btn_chip_next_stage", self._on_quick_next_stage),
            ("Explain INP", "btn_chip_explain_inp", self._on_quick_explain_inp),
            ("Bonds / BVS", "btn_chip_bvs", self._on_quick_bvs),
        ):
            btn = QPushButton(label, chat_pane)
            btn.setObjectName(obj_name)
            btn.setStyleSheet(
                "QPushButton { background:#eff6ff; color:#1e3a8a; border:1px solid #bfdbfe;"
                "border-radius:4px; padding:3px 6px; font-size:11px; }"
                "QPushButton:hover { background:#dbeafe; }"
            )
            btn.clicked.connect(handler)
            chips.addWidget(btn)
        c_lay.addLayout(chips)

        # Chat transcript
        self.chat_view = QTextBrowser(chat_pane)
        self.chat_view.setObjectName("txt_ai_chat_transcript")
        self.chat_view.setOpenExternalLinks(False)
        self.chat_view.setStyleSheet(
            "QTextBrowser { background:#f8fafc; border:1px solid #d1d5db; border-radius:5px; padding:6px; }"
        )
        c_lay.addWidget(self.chat_view, 1)

        # Pending Patch Preview Card (Hidden unless AI Operator stages an edit)
        self.patch_card = QFrame(chat_pane)
        self.patch_card.setObjectName("ai_patch_card")
        self.patch_card.setStyleSheet(
            "QFrame#ai_patch_card { background:#fffbeb; border:1px solid #f59e0b; border-radius:5px; }"
        )
        p_lay = QVBoxLayout(self.patch_card)
        p_lay.setContentsMargins(7, 6, 7, 6)
        p_lay.setSpacing(4)
        self.lbl_patch_title = QLabel("Proposed .inp Patch (Syntax Validated)", self.patch_card)
        self.lbl_patch_title.setStyleSheet("font-weight:700;color:#92400e;font-size:11.5px;")
        self.txt_patch_diff = QPlainTextEdit(self.patch_card)
        self.txt_patch_diff.setReadOnly(True)
        self.txt_patch_diff.setMinimumHeight(76)
        self.txt_patch_diff.setMaximumHeight(112)
        self.txt_patch_diff.setStyleSheet(
            "QPlainTextEdit { font-family:Consolas,monospace; font-size:10.5px; "
            "background:#ffffff; color:#0f172a; border:1px solid #fcd34d; border-radius:3px; }"
        )
        p_btns = QHBoxLayout()
        self.btn_apply_patch = QPushButton("Apply Patch", self.patch_card)
        self.btn_apply_patch.setObjectName("btn_ai_apply_patch")
        self.btn_apply_patch.setStyleSheet(
            "QPushButton { background:#15803d; color:#ffffff; font-weight:600; padding:3px 10px; border:none; border-radius:4px; }"
            "QPushButton:hover { background:#166534; }"
        )
        self.btn_apply_patch.clicked.connect(self._on_apply_pending_patch)
        self.btn_dismiss_patch = QPushButton("Dismiss", self.patch_card)
        self.btn_dismiss_patch.setStyleSheet(
            "QPushButton { background:#ffffff; color:#334155; border:1px solid #cbd5e1; padding:3px 9px; border-radius:4px; }"
            "QPushButton:hover { background:#f1f5f9; }"
        )
        self.btn_dismiss_patch.clicked.connect(self._on_dismiss_pending_patch)
        self.btn_undo_patch = QPushButton("Undo Last Edit", self.patch_card)
        self.btn_undo_patch.setObjectName("btn_ai_undo_patch")
        self.btn_undo_patch.setStyleSheet(
            "QPushButton { background:#ffffff; color:#1e3a8a; border:1px solid #93c5fd; padding:3px 9px; border-radius:4px; }"
            "QPushButton:hover { background:#eff6ff; }"
            "QPushButton:disabled { color:#94a3b8; border-color:#e2e8f0; }"
        )
        self.btn_undo_patch.clicked.connect(self._on_undo_last_edit)
        p_btns.addWidget(self.btn_apply_patch)
        p_btns.addWidget(self.btn_dismiss_patch)
        p_btns.addWidget(self.btn_undo_patch)
        p_btns.addStretch(1)
        p_lay.addWidget(self.lbl_patch_title)
        p_lay.addWidget(self.txt_patch_diff)
        p_lay.addLayout(p_btns)
        self.patch_card.hide()
        c_lay.addWidget(self.patch_card)

        # Prompt input + Send/Stop
        in_row = QHBoxLayout()
        in_row.setSpacing(4)
        self.input_box = _PromptInputEdit(chat_pane)
        self.input_box.setObjectName("txt_ai_prompt_input")
        self.input_box.setPlaceholderText("Ask AI Coach about this fit, errors, .inp syntax, or operations (Enter to send)...")
        self.input_box.setFixedHeight(60)
        self.input_box.send_requested.connect(self._on_send_clicked)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(3)
        self.btn_send = QPushButton("Send", chat_pane)
        self.btn_send.setObjectName("btn_ai_send")
        self.btn_send.setStyleSheet(
            "QPushButton { background:#1d4ed8; color:#ffffff; font-weight:600; border-radius:4px; padding:5px 12px; }"
            "QPushButton:hover { background:#1e40af; }"
            "QPushButton:disabled { background:#94a3b8; }"
        )
        self.btn_send.clicked.connect(self._on_send_clicked)
        self.btn_stop = QPushButton("Stop", chat_pane)
        self.btn_stop.setObjectName("btn_ai_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        btn_col.addWidget(self.btn_send)
        btn_col.addWidget(self.btn_stop)

        in_row.addWidget(self.input_box, 1)
        in_row.addLayout(btn_col)
        c_lay.addLayout(in_row)

        splitter.addWidget(sanity_box)
        splitter.addWidget(chat_pane)
        splitter.setSizes([145, 540])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Rendering & Sanity Monitor
    # ------------------------------------------------------------------

    def _refresh_header_badges(self) -> None:
        s = self._cfg.safe_summary()
        key_state = "API Ready" if s["api_key_configured"] else "Offline Sanity Only (Set API Key)"
        key_color = "#15803d" if s["api_key_configured"] else "#b45309"
        auto_tag = " | Auto-Apply ON" if (self._cfg.resolved_mode() == AIMode.OPERATOR and self._cfg.auto_apply_edits) else ""
        self.lbl_provider_pill.setText(
            f"<b>{html.escape(s['provider_label'])}</b> · <code>{html.escape(s['model'])}</code> · "
            f"<span style='color:{key_color};font-weight:600;'>{key_state}</span>{auto_tag}"
        )

    def _render_chat(self) -> None:
        doc_html = (
            "<html><body style='font-family:Segoe UI,Arial,sans-serif;font-size:12px;color:#1e293b;margin:0;'>"
            + "".join(self._messages_html)
            + "</body></html>"
        )
        self.chat_view.setHtml(doc_html)
        sb = self.chat_view.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _append_welcome_card(self) -> None:
        self._messages_html.append(
            "<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:6px;padding:8px 10px;margin-bottom:8px;'>"
            "<div style='font-weight:700;color:#0f172a;margin-bottom:3px;'>Crystra AI Coach &amp; Operator (AI-0.3.0)</div>"
            "<div style='color:#475569;font-size:11.5px;line-height:1.4;'>"
            "• <b>Physical Sanity Monitor</b> runs deterministically offline on every sync &amp; fit (Beq, occ-Beq guard, Zero/Bkg, Shannon/BVS, unindexed spikes).<br>"
            "• Configure any LLM API (<b>Gemini, OpenAI, DeepSeek, Qwen, Claude, Kimi/Custom, Ollama</b>) in <b>API Settings</b>.<br>"
            "• Switch between <b>Socratic Coach</b> (JCE read-only), <b>Explainer</b>, and <b>AI Operator</b> (validated tool control)."
            "</div></div>"
        )
        self._render_chat()

    def _append_user_bubble(self, text: str) -> None:
        esc = html.escape(text).replace("\n", "<br>")
        self._messages_html.append(
            "<div style='background:#dbeafe;border:1px solid #93c5fd;border-radius:6px;"
            "padding:7px 9px;margin:0 0 8px 22px;'>"
            f"<div style='font-size:10.5px;font-weight:700;color:#1e3a8a;margin-bottom:2px;'>You</div>"
            f"<div style='color:#0f172a;line-height:1.4;'>{esc}</div></div>"
        )
        self._render_chat()

    def _append_assistant_bubble(
        self,
        title: str,
        markdown_text: str,
        *,
        traces: list[ToolTraceEntry] | None = None,
        meta: str = "",
        accent_border: str = "#cbd5e1",
        bg: str = "#ffffff",
    ) -> None:
        trace_html = ""
        if traces:
            pills = []
            for t in traces:
                c = "#166534" if t.ok else "#991b1b"
                pbg = "#dcfce7" if t.ok else "#fee2e2"
                pills.append(
                    f"<span style='background:{pbg};color:{c};border-radius:3px;padding:1px 5px;"
                    f"font-family:Consolas,monospace;font-size:10px;margin-right:4px;'>"
                    f"{'OK' if t.ok else 'ERR'} {html.escape(t.name)}</span>"
                )
            trace_html = f"<div style='margin-bottom:5px;line-height:1.6;'>{''.join(pills)}</div>"

        meta_html = (
            f"<span style='font-weight:400;color:#64748b;font-size:10px;margin-left:6px;'>{html.escape(meta)}</span>"
            if meta
            else ""
        )
        self._messages_html.append(
            f"<div style='background:{bg};border:1px solid {accent_border};border-radius:6px;"
            "padding:8px 10px;margin:0 12px 8px 0;'>"
            f"<div style='font-size:10.5px;font-weight:700;color:#0f172a;margin-bottom:3px;'>"
            f"{html.escape(title)}{meta_html}</div>"
            f"{trace_html}{_md_to_html(markdown_text)}</div>"
        )
        self._render_chat()

    def refresh_sanity_monitor(self) -> SanityReport:
        report = self._agent.current_sanity_report()
        fit_part = ""
        if report.r_wp is not None:
            gof_s = f", GoF={report.gof:.2f}" if report.gof is not None else ""
            fit_part = f" · Rwp={report.r_wp:.2f}%{gof_s}"
        st = report.overall_status
        fg = _STATUS_FG.get(st, "#0f172a")
        self.lbl_sanity_status.setText(
            f"Physical Sanity: {st} ({report.n_fail}F / {report.n_warn}W / {report.n_pass}P){fit_part}"
        )
        self.lbl_sanity_status.setStyleSheet(f"font-weight:700;font-size:11.5px;color:{fg};")

        self.tbl_sanity.setRowCount(len(report.items))
        for r, item in enumerate(report.items):
            vals = (item.category, item.metric, item.value, item.status)
            for c, txt in enumerate(vals):
                tw = QTableWidgetItem(txt)
                tw.setToolTip(f"{item.message}\nExpected: {item.expected}" + (f"\nAction: {item.suggested_action}" if item.suggested_action else ""))
                if c == 3:
                    tw.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    tw.setBackground(QColor(_STATUS_BG.get(item.status, "#ffffff")))
                    tw.setForeground(QColor(_STATUS_FG.get(item.status, "#0f172a")))
                self.tbl_sanity.setItem(r, c, tw)
        self.tbl_sanity.resizeRowsToContents()
        return report

    def _show_error_banner(self, message: str) -> None:
        short = message.strip().splitlines()[0][:160] if message else "Workspace error"
        self.lbl_error_preview.setText(f"Active Error: {short}")
        self.error_banner.show()

    def _hide_error_banner(self) -> None:
        self.error_banner.hide()

    def _show_pending_patch(self, edit: PendingEdit) -> None:
        self._pending_edit = edit
        warn_suffix = f" ({len(edit.warnings)} pre-flight warning(s))" if edit.warnings else ""
        self.lbl_patch_title.setText(f"Proposed .inp Patch: {edit.reason}{warn_suffix}")
        preview = edit.diff_text
        if edit.warnings:
            preview = "PRE-FLIGHT WARNINGS:\n" + "\n".join(f"  ! {w}" for w in edit.warnings) + "\n\n" + preview
        self.txt_patch_diff.setPlainText(preview)
        self.btn_apply_patch.setVisible(not edit.applied)
        self.btn_undo_patch.setEnabled(self._adapter.has_undo() or edit.applied)
        self.patch_card.show()

    # ------------------------------------------------------------------
    # Slots & Actions
    # ------------------------------------------------------------------

    def _on_mode_changed(self, _idx: int) -> None:
        new_mode = str(self.cmb_mode.currentData() or AIMode.COACH.value)
        self._cfg.mode = new_mode
        self._agent.update_config(self._cfg)
        try:
            save_ai_config(self._cfg)
        except OSError:
            pass
        self._refresh_header_badges()

    def open_settings_dialog(self) -> None:
        dlg = AISettingsDialog(self._cfg, self)
        if dlg.exec():
            self._cfg = dlg.result_config()
            self._agent.update_config(self._cfg)
            m_idx = self.cmb_mode.findData(self._cfg.resolved_mode().value)
            self.cmb_mode.blockSignals(True)
            self.cmb_mode.setCurrentIndex(max(0, m_idx))
            self.cmb_mode.blockSignals(False)
            self._refresh_header_badges()

    def open_skill_viewer(self) -> None:
        dlg = AISkillViewerDialog(self)
        dlg.exec()

    def _on_clear_chat(self) -> None:
        self._agent.reset_conversation()
        self._messages_html.clear()
        self.patch_card.hide()
        self._pending_edit = None
        self._append_welcome_card()

    def run_offline_sanity_check(self) -> None:
        rep = self.refresh_sanity_monitor()
        self._append_assistant_bubble(
            "Offline Physical Sanity Check",
            rep.to_markdown(),
            accent_border="#86efac" if rep.overall_status == "PASS" else ("#fcd34d" if rep.overall_status == "WARN" else "#fca5a5"),
        )

    def run_offline_error_diagnosis(self) -> None:
        md = self._agent.offline_error_summary()
        self._append_assistant_bubble(
            "Offline Error Diagnostics",
            md,
            accent_border="#fca5a5",
            bg="#fffafa",
        )

    def _dispatch_prompt(self, prompt: str, *, offline_fallback_fn: Any = None) -> None:
        text = (prompt or "").strip()
        if not text:
            return
        if self._worker is not None and self._worker.isRunning():
            return

        if not self._cfg.safe_summary()["api_key_configured"]:
            self._append_user_bubble(text)
            if callable(offline_fallback_fn):
                offline_fallback_fn()
            self._append_assistant_bubble(
                "API Key Needed for Conversational AI",
                "No LLM API key is configured for the selected provider (**"
                + self._cfg.preset().label
                + "**). Click **API Settings** above to enter a key (Gemini / OpenAI / DeepSeek / Qwen / Claude / Custom) "
                "or switch to **Local Ollama** for free local inference. Deterministic offline sanity & error diagnostics remain available anytime.",
                accent_border="#f59e0b",
                bg="#fffbeb",
            )
            return

        self._append_user_bubble(text)
        self.btn_send.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self._worker = AIAgentWorker(self._agent, text, self)
        self._worker.tool_event.connect(self._on_worker_tool_event)
        self._worker.turn_finished.connect(self._on_worker_finished)
        self._worker.turn_failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_send_clicked(self) -> None:
        text = self.input_box.toPlainText().strip()
        if not text:
            return
        self.input_box.clear()
        self._dispatch_prompt(text)

    def _on_stop_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.btn_stop.setEnabled(False)

    def _on_worker_tool_event(self, entry: ToolTraceEntry) -> None:
        if hasattr(self._mw, "statusBar") and self._mw.statusBar() is not None:
            self._mw.statusBar().showMessage(f"AI Tool [{entry.name}]: {entry.summary}", 4000)

    def _on_worker_finished(self, res: AgentTurnResult) -> None:
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.refresh_sanity_monitor()

        mode_label = self.cmb_mode.currentText()
        meta = f"{res.provider} / {res.model} · {res.latency_ms:.0f} ms" if res.model else ""
        self._append_assistant_bubble(
            f"Crystra {mode_label}",
            res.text,
            traces=res.tool_traces,
            meta=meta,
        )
        if res.pending_edits:
            self._show_pending_patch(res.pending_edits[-1])

    def _on_worker_failed(self, message: str, hint: str) -> None:
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)
        body = f"**Request Failed:** `{message}`"
        if hint:
            body += f"\n\n**Hint:** {hint}"
        self._append_assistant_bubble("AI Connection Error", body, accent_border="#f87171", bg="#fef2f2")

    def _on_apply_pending_patch(self) -> None:
        if self._pending_edit is None:
            return
        ok, msg = self._adapter.set_inp_text(self._pending_edit.new_text)
        self._pending_edit.applied = ok
        self.btn_apply_patch.setVisible(not ok)
        self.btn_undo_patch.setEnabled(self._adapter.has_undo())
        self.refresh_sanity_monitor()
        self._append_assistant_bubble(
            "Patch Applied" if ok else "Patch Failed",
            msg,
            accent_border="#86efac" if ok else "#fca5a5",
        )

    def _on_dismiss_pending_patch(self) -> None:
        self._pending_edit = None
        self.patch_card.hide()

    def _on_undo_last_edit(self) -> None:
        ok, msg = self._adapter.undo_inp_edit()
        self.btn_undo_patch.setEnabled(self._adapter.has_undo())
        self.refresh_sanity_monitor()
        self._append_assistant_bubble("Undo AI Edit", msg, accent_border="#93c5fd" if ok else "#fca5a5")

    # --- Quick Action Chip Handlers ---

    def _on_quick_diagnose(self) -> None:
        self._dispatch_prompt(
            "Diagnose the current refinement and Physical Sanity Monitor findings. "
            "Highlight any unphysical parameters (Beq, occ-Beq trap, zero shift, BVS, unindexed peaks) and explain the physical cause.",
            offline_fallback_fn=self.run_offline_sanity_check,
        )

    def _on_quick_explain_error(self) -> None:
        self._dispatch_prompt(
            "Inspect and explain the active Crystra error in my workspace, cite the exact .inp line, and give the minimal fix.",
            offline_fallback_fn=self.run_offline_error_diagnosis,
        )

    def _on_quick_next_stage(self) -> None:
        self._dispatch_prompt(
            "Based on my current .inp script and fit state, what is the single safest next refinement stage (Stage 1-5) and why?",
            offline_fallback_fn=self.run_offline_sanity_check,
        )

    def _on_quick_explain_inp(self) -> None:
        self._dispatch_prompt(
            "Walk through my current .inp script section by section (optics, background, phase, sites, refined @ parameters) and explain what each directive controls."
        )

    def _on_quick_bvs(self) -> None:
        self._dispatch_prompt(
            "Inspect the interatomic distances, Shannon ionic radii expectations, and Brown-Altermatt bond-valence sums (BVS) for my current structure.",
            offline_fallback_fn=self.run_offline_sanity_check,
        )

    def shutdown_workers(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(1500)


def attach_ai_coach(main_window: Any) -> AICoachDockWidget:
    """Attach the AI Coach & Operator dock and `&AI` menu to a Crystra `MainWindow`."""
    widget = AICoachDockWidget(main_window, main_window)
    dock = main_window.register_dock(
        "ai_coach",
        "AI Coach && Operator",
        widget,
        area=Qt.DockWidgetArea.RightDockWidgetArea,
    )
    # Give both Fit Window and AI Coach full vertical height via crisp top tabs on the right dock
    if getattr(main_window, "fit_dock", None) is not None:
        main_window.setTabPosition(
            Qt.DockWidgetArea.RightDockWidgetArea,
            QTabWidget.TabPosition.North,
        )
        main_window.tabifyDockWidget(main_window.fit_dock, dock)
        dock.show()
        dock.raise_()
    main_window.ai_coach_widget = widget
    main_window.ai_coach_dock = dock

    main_window.register_sync_callback(widget.on_workspace_synced)
    main_window.register_result_callback(widget.on_refinement_finished)
    if hasattr(main_window, "register_error_callback"):
        main_window.register_error_callback(widget.on_workspace_error)

    # Register top-level `&AI` menu cleanly before `&Help` if possible
    mbar = main_window.menuBar()
    menu_ai = mbar.addMenu("&AI")
    main_window.menu_ai = menu_ai

    act_show = main_window._make_action(
        "AI Coach && Operator Panel",
        lambda _c=False: (dock.show(), dock.raise_()),
        object_name="action_ai_coach_panel",
    )
    act_settings = main_window._make_action(
        "API Provider && Mode Settings...",
        lambda _c=False: widget.open_settings_dialog(),
        object_name="action_ai_settings",
    )
    act_skills = main_window._make_action(
        "Built-in AI Skills && Export SKILL.md...",
        lambda _c=False: widget.open_skill_viewer(),
        object_name="action_ai_skills",
    )
    act_sanity = main_window._make_action(
        "Run Physical Sanity && BVS Check (Offline)",
        lambda _c=False: (dock.show(), dock.raise_(), widget.run_offline_sanity_check()),
        object_name="action_ai_sanity_check",
    )
    act_diag = main_window._make_action(
        "Diagnose Last Error (Offline)",
        lambda _c=False: (dock.show(), dock.raise_(), widget.run_offline_error_diagnosis()),
        object_name="action_ai_diagnose_error",
    )
    act_demo = main_window._make_action(
        "Open AI Coach Teaching Case (Corundum Trap)",
        lambda _c=False: (
            dock.show(),
            dock.raise_(),
            main_window._open_bundled_example("11_ai_coach_demo/corundum_ai_coach_trap/corundum_ai_trap.inp"),
        ),
        object_name="action_ai_open_demo_trap",
    )

    for act in (act_show, act_settings, act_skills):
        menu_ai.addAction(act)
    menu_ai.addSeparator()
    menu_ai.addAction(act_sanity)
    menu_ai.addAction(act_diag)
    menu_ai.addSeparator()
    menu_ai.addAction(act_demo)

    return widget
