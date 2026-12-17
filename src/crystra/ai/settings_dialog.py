"""PyQt6 dialogs for Multi-API AI Provider Settings and Crystra Skill Viewer/Exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from crystra.ai.config import AIConfig, AIMode, PROVIDER_PRESETS, save_ai_config
from crystra.ai.gui_bridge import ConnectionTestWorker
from crystra.ai.skill_registry import export_external_skill, list_skills


_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    (AIMode.COACH.value, "Socratic Coach (JCE Physics-Grounded, Read-Only)"),
    (AIMode.EXPLAIN.value, "Explainer & Q&A (Syntax, Errors & Software Guide)"),
    (AIMode.OPERATOR.value, "AI Operator (Direct Software Control via Tools)"),
)

_LANG_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "Auto (Match User Language)"),
    ("zh", "简体中文 (Simplified Chinese)"),
    ("en", "English"),
)


class AISettingsDialog(QDialog):
    """Configure LLM provider preset, API key, endpoint URL, model, mode, and guardrails."""

    def __init__(self, cfg: AIConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ai_settings_dialog")
        self.setWindowTitle("Crystra AI Coach — API & Mode Settings")
        self.resize(560, 500)

        self._cfg = AIConfig(**cfg.__dict__)
        self._cfg.enabled_extra_skills = list(cfg.enabled_extra_skills)
        self._test_worker: ConnectionTestWorker | None = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # --- Provider Group ---
        prov_grp = QGroupBox("LLM Provider && API Connection", self)
        prov_form = QFormLayout(prov_grp)
        prov_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.cmb_provider = QComboBox(prov_grp)
        self.cmb_provider.setObjectName("cmb_ai_provider")
        for pid, preset in PROVIDER_PRESETS.items():
            self.cmb_provider.addItem(preset.label, pid)

        self.ed_base_url = QLineEdit(prov_grp)
        self.ed_base_url.setObjectName("ed_ai_base_url")
        self.ed_base_url.setPlaceholderText("Leave empty to use provider default URL")

        self.cmb_model = QComboBox(prov_grp)
        self.cmb_model.setObjectName("cmb_ai_model")
        self.cmb_model.setEditable(True)
        self.cmb_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        key_row = QHBoxLayout()
        self.ed_api_key = QLineEdit(prov_grp)
        self.ed_api_key.setObjectName("ed_ai_api_key")
        self.ed_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_api_key.setPlaceholderText("Paste API key or set environment variable")
        self.btn_show_key = QPushButton("Show", prov_grp)
        self.btn_show_key.setCheckable(True)
        self.btn_show_key.setFixedWidth(56)
        self.btn_show_key.toggled.connect(self._on_toggle_key_vis)
        key_row.addWidget(self.ed_api_key, 1)
        key_row.addWidget(self.btn_show_key)

        self.chk_remember_key = QCheckBox(
            "Save API key locally in ~/.crystra/ai_secrets.json (off = session memory / env var only)",
            prov_grp,
        )
        self.chk_remember_key.setObjectName("chk_ai_remember_key")

        self.lbl_provider_hint = QLabel("", prov_grp)
        self.lbl_provider_hint.setWordWrap(True)
        self.lbl_provider_hint.setStyleSheet("font-size: 11px; opacity: 0.85;")

        prov_form.addRow("Provider:", self.cmb_provider)
        prov_form.addRow("Base URL:", self.ed_base_url)
        prov_form.addRow("Model:", self.cmb_model)
        prov_form.addRow("API Key:", key_row)
        prov_form.addRow("", self.chk_remember_key)
        prov_form.addRow("", self.lbl_provider_hint)
        root.addWidget(prov_grp)

        # --- Behavior & Guardrails Group ---
        beh_grp = QGroupBox("Coaching Mode && Operator Guardrails", self)
        beh_form = QFormLayout(beh_grp)

        self.cmb_mode = QComboBox(beh_grp)
        self.cmb_mode.setObjectName("cmb_ai_mode")
        for val, label in _MODE_OPTIONS:
            self.cmb_mode.addItem(label, val)

        self.cmb_lang = QComboBox(beh_grp)
        self.cmb_lang.setObjectName("cmb_ai_language")
        for val, label in _LANG_OPTIONS:
            self.cmb_lang.addItem(label, val)

        self.chk_auto_apply = QCheckBox(
            "Auto-apply syntax-verified .inp edits in AI Operator mode (unchecked = preview && approve)",
            beh_grp,
        )
        self.chk_auto_apply.setObjectName("chk_ai_auto_apply")

        tune_row = QHBoxLayout()
        self.spin_temp = QDoubleSpinBox(beh_grp)
        self.spin_temp.setRange(0.0, 1.5)
        self.spin_temp.setSingleStep(0.1)
        self.spin_temp.setDecimals(2)
        self.spin_steps = QSpinBox(beh_grp)
        self.spin_steps.setRange(1, 20)
        self.spin_timeout = QSpinBox(beh_grp)
        self.spin_timeout.setRange(10, 300)
        self.spin_timeout.setSuffix(" s")

        tune_row.addWidget(QLabel("Temp:", beh_grp))
        tune_row.addWidget(self.spin_temp)
        tune_row.addSpacing(10)
        tune_row.addWidget(QLabel("Max Tool Steps:", beh_grp))
        tune_row.addWidget(self.spin_steps)
        tune_row.addSpacing(10)
        tune_row.addWidget(QLabel("Timeout:", beh_grp))
        tune_row.addWidget(self.spin_timeout)
        tune_row.addStretch(1)

        beh_form.addRow("Default Mode:", self.cmb_mode)
        beh_form.addRow("Reply Language:", self.cmb_lang)
        beh_form.addRow("", self.chk_auto_apply)
        beh_form.addRow("Inference:", tune_row)
        root.addWidget(beh_grp)

        # --- Connection Test Row ---
        test_row = QHBoxLayout()
        self.btn_test = QPushButton("Test Connection", self)
        self.btn_test.setObjectName("btn_ai_test_connection")
        self.btn_test.clicked.connect(self._on_test_connection)
        self.lbl_test_status = QLabel("Not tested yet.", self)
        self.lbl_test_status.setObjectName("lbl_ai_test_status")
        self.lbl_test_status.setWordWrap(True)
        test_row.addWidget(self.btn_test)
        test_row.addWidget(self.lbl_test_status, 1)
        root.addLayout(test_row)

        # --- Dialog Buttons ---
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        btns.accepted.connect(self._on_save)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._load_into_widgets()
        self.cmb_provider.currentIndexChanged.connect(self._on_provider_changed)

    def _load_into_widgets(self) -> None:
        idx = self.cmb_provider.findData(self._cfg.provider_id)
        self.cmb_provider.setCurrentIndex(max(0, idx))
        self._populate_preset_fields(reset_url_and_model=False)

        self.ed_base_url.setText(self._cfg.base_url or self._cfg.preset().default_base_url)
        self.cmb_model.setCurrentText(self._cfg.resolved_model())
        self.ed_api_key.setText(self._cfg.api_key)
        self.chk_remember_key.setChecked(bool(self._cfg.remember_api_key))

        m_idx = self.cmb_mode.findData(self._cfg.resolved_mode().value)
        self.cmb_mode.setCurrentIndex(max(0, m_idx))

        l_idx = self.cmb_lang.findData(self._cfg.language)
        self.cmb_lang.setCurrentIndex(max(0, l_idx))

        self.chk_auto_apply.setChecked(bool(self._cfg.auto_apply_edits))
        self.spin_temp.setValue(float(self._cfg.temperature))
        self.spin_steps.setValue(int(self._cfg.max_tool_steps))
        self.spin_timeout.setValue(int(self._cfg.timeout_s))

    def _populate_preset_fields(self, *, reset_url_and_model: bool) -> None:
        pid = str(self.cmb_provider.currentData() or "google_gemini")
        preset = PROVIDER_PRESETS.get(pid, PROVIDER_PRESETS["custom_openai"])

        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        for m in preset.suggested_models:
            self.cmb_model.addItem(m)
        if reset_url_and_model:
            self.ed_base_url.setText(preset.default_base_url)
            self.cmb_model.setCurrentText(preset.default_model)
        self.cmb_model.blockSignals(False)

        self.ed_api_key.setEnabled(preset.requires_api_key)
        if preset.requires_api_key:
            env_hint = f"Environment fallback: `{preset.env_var}` or `CRYSTRA_AI_API_KEY`." if preset.env_var else "Environment fallback: `CRYSTRA_AI_API_KEY`."
            self.lbl_provider_hint.setText(f"{preset.notes} {env_hint}")
        else:
            self.lbl_provider_hint.setText(f"{preset.notes} No API key required.")

    def _on_provider_changed(self, _idx: int) -> None:
        self._populate_preset_fields(reset_url_and_model=True)
        self.lbl_test_status.setText("Provider changed — click Test Connection to verify.")
        self.lbl_test_status.setStyleSheet("")

    def _on_toggle_key_vis(self, checked: bool) -> None:
        self.ed_api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self.btn_show_key.setText("Hide" if checked else "Show")

    def build_config(self) -> AIConfig:
        pid = str(self.cmb_provider.currentData() or "google_gemini")
        preset = PROVIDER_PRESETS.get(pid, PROVIDER_PRESETS["custom_openai"])
        raw_url = self.ed_base_url.text().strip()
        raw_model = self.cmb_model.currentText().strip()
        return AIConfig(
            provider_id=pid,
            base_url="" if raw_url == preset.default_base_url else raw_url,
            model="" if raw_model == preset.default_model else raw_model,
            api_key=self.ed_api_key.text().strip() if preset.requires_api_key else "",
            mode=str(self.cmb_mode.currentData() or AIMode.COACH.value),
            temperature=float(self.spin_temp.value()),
            max_tokens=int(self._cfg.max_tokens),
            timeout_s=float(self.spin_timeout.value()),
            max_tool_steps=int(self.spin_steps.value()),
            auto_apply_edits=bool(self.chk_auto_apply.isChecked()),
            remember_api_key=bool(self.chk_remember_key.isChecked()),
            language=str(self.cmb_lang.currentData() or "auto"),
            enabled_extra_skills=list(self._cfg.enabled_extra_skills),
        )

    def _on_test_connection(self) -> None:
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        cfg = self.build_config()
        self.btn_test.setEnabled(False)
        self.lbl_test_status.setText(f"Testing {cfg.preset().label} ({cfg.resolved_model()})...")
        self.lbl_test_status.setStyleSheet("color: #2563eb; font-weight: 600;")
        self._test_worker = ConnectionTestWorker(cfg, self)
        self._test_worker.finished_test.connect(self._on_test_finished)
        self._test_worker.start()

    def _on_test_finished(self, ok: bool, msg: str) -> None:
        self.btn_test.setEnabled(True)
        self.lbl_test_status.setText(msg)
        self.lbl_test_status.setStyleSheet("color: #16a34a; font-weight: 600;" if ok else "color: #dc2626; font-weight: 600;")

    def _on_save(self) -> None:
        self._cfg = self.build_config()
        try:
            save_ai_config(self._cfg)
        except OSError as exc:
            QMessageBox.warning(self, "Save Warning", f"Settings updated for this session, but saving to disk failed:\n{exc}")
        self.accept()

    def result_config(self) -> AIConfig:
        return self._cfg

    def closeEvent(self, event: Any) -> None:
        if self._test_worker is not None and self._test_worker.isRunning():
            self._test_worker.wait(1500)
        super().closeEvent(event)


class AISkillViewerDialog(QDialog):
    """Inspect bundled Crystra AI Skills and export standalone SKILL.md for external agents."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ai_skill_viewer_dialog")
        self.setWindowTitle("Crystra Built-in AI Skills & External Skill Pack")
        self.resize(780, 520)

        self._skills = list_skills()

        root = QVBoxLayout(self)
        intro = QLabel(
            "Crystra injects these compact, verified crystallographic skill modules into any connected LLM "
            "(Gemini, OpenAI, Claude, DeepSeek, Qwen, Kimi, Ollama) so it knows exact `.inp` grammar, "
            "JCE physics guardrails, error remedies, and safe tool operation. You can also export a standalone "
            "`SKILL.md` pack for external AI coding agents (Claude Code, Codex, Cursor, Antigravity).",
            self,
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("padding-bottom: 4px;")
        root.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.list_skills = QListWidget(splitter)
        self.list_skills.setObjectName("list_ai_skills")
        for sk in self._skills:
            item = QListWidgetItem(f"{sk.title}\n[{sk.filename}]")
            item.setData(Qt.ItemDataRole.UserRole, sk.topic)
            self.list_skills.addItem(item)

        self.viewer = QPlainTextEdit(splitter)
        self.viewer.setObjectName("txt_ai_skill_content")
        self.viewer.setReadOnly(True)
        self.viewer.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 12px;")

        splitter.addWidget(self.list_skills)
        splitter.addWidget(self.viewer)
        splitter.setSizes([250, 510])
        root.addWidget(splitter, 1)

        btn_row = QHBoxLayout()
        self.btn_export = QPushButton("Export External Agent Skill (SKILL.md)...", self)
        self.btn_export.setObjectName("btn_export_ai_skill")
        self.btn_export.clicked.connect(self._on_export_skill)
        btn_close = QPushButton("Close", self)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_export)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

        self.list_skills.currentRowChanged.connect(self._on_select_skill)
        if self._skills:
            self.list_skills.setCurrentRow(0)

    def _on_select_skill(self, row: int) -> None:
        if 0 <= row < len(self._skills):
            self.viewer.setPlainText(self._skills[row].content)

    def _on_export_skill(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Destination Folder for Crystra Agent Skill (SKILL.md)",
            str(Path.home()),
        )
        if not folder:
            return
        try:
            dest = Path(folder) / "crystra-ai"
            out_md = export_external_skill(dest)
            QMessageBox.information(
                self,
                "Skill Exported",
                f"Exported standalone Crystra AI Skill pack to:\n{out_md}\n\n"
                "Point Claude Code, Codex, Cursor, or Antigravity at this folder to teach it Crystra.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Failed to export skill pack:\n{exc}")
