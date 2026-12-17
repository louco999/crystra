"""Configuration, provider presets, and safe local persistence for Crystra AI Edition."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
from typing import Any


class AIMode(str, Enum):
    """Operating mode for the Crystra AI Coach & Agent."""

    COACH = "coach"        # Physics-grounded Socratic AI Coach (4 JCE guardrails, read-only)
    EXPLAIN = "explain"    # Software / syntax / error explainer & Q&A (read-only + draft snippets)
    OPERATOR = "operator"  # Direct software operation via validated tool-calling


@dataclass(frozen=True)
class ProviderPreset:
    """Built-in configuration preset for a supported LLM API provider."""

    id: str
    label: str
    wire_kind: str  # "gemini" | "openai" | "anthropic" | "ollama"
    default_base_url: str
    default_model: str
    suggested_models: tuple[str, ...]
    env_var: str
    requires_api_key: bool = True
    supports_native_tools: bool = True
    notes: str = ""


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "google_gemini": ProviderPreset(
        id="google_gemini",
        label="Google Gemini",
        wire_kind="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.5-flash",
        suggested_models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
        env_var="GEMINI_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="Official Google Gemini REST API (AI Studio key).",
    ),
    "openai": ProviderPreset(
        id="openai",
        label="OpenAI",
        wire_kind="openai",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4.1-mini",
        suggested_models=("gpt-4.1-mini", "gpt-4.1", "gpt-4o", "o4-mini"),
        env_var="OPENAI_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="Official OpenAI Chat Completions API.",
    ),
    "deepseek": ProviderPreset(
        id="deepseek",
        label="DeepSeek",
        wire_kind="openai",
        default_base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        suggested_models=("deepseek-chat", "deepseek-reasoner"),
        env_var="DEEPSEEK_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="DeepSeek OpenAI-compatible API.",
    ),
    "qwen": ProviderPreset(
        id="qwen",
        label="Alibaba Qwen (DashScope)",
        wire_kind="openai",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
        suggested_models=("qwen-plus", "qwen-max", "qwen-turbo", "qwen3-max"),
        env_var="DASHSCOPE_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="Alibaba Cloud DashScope OpenAI-compatible mode.",
    ),
    "anthropic": ProviderPreset(
        id="anthropic",
        label="Anthropic Claude",
        wire_kind="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        default_model="claude-sonnet-4-20250514",
        suggested_models=(
            "claude-sonnet-4-20250514",
            "claude-3-7-sonnet-latest",
            "claude-3-5-haiku-latest",
        ),
        env_var="ANTHROPIC_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="Official Anthropic Messages API.",
    ),
    "custom_openai": ProviderPreset(
        id="custom_openai",
        label="Custom OpenAI-Compatible (Kimi / GLM / OpenRouter / vLLM)",
        wire_kind="openai",
        default_base_url="https://api.moonshot.cn/v1",
        default_model="moonshot-v1-32k",
        suggested_models=(
            "moonshot-v1-32k",
            "glm-4-plus",
            "deepseek-ai/DeepSeek-V3",
            "openai/gpt-4.1-mini",
        ),
        env_var="CRYSTRA_AI_API_KEY",
        requires_api_key=True,
        supports_native_tools=True,
        notes="Any endpoint implementing POST /chat/completions.",
    ),
    "ollama": ProviderPreset(
        id="ollama",
        label="Local Ollama (Campus / Offline)",
        wire_kind="ollama",
        default_base_url="http://127.0.0.1:11434",
        default_model="qwen2.5:7b",
        suggested_models=("qwen2.5:7b", "qwen3:8b", "llama3.1:8b", "deepseek-r1:8b"),
        env_var="",
        requires_api_key=False,
        supports_native_tools=True,
        notes="Zero-cost local or campus GPU inference via Ollama.",
    ),
}


def get_config_dir() -> Path:
    """Return per-user Crystra configuration directory (overrideable via CRYSTRA_CONFIG_DIR)."""
    override = os.environ.get("CRYSTRA_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".crystra"


@dataclass
class AIConfig:
    """Runtime and persisted settings for Crystra AI Coach & Agent."""

    provider_id: str = "google_gemini"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    mode: str = AIMode.COACH.value
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 60.0
    max_tool_steps: int = 8
    auto_apply_edits: bool = False
    remember_api_key: bool = False
    language: str = "auto"  # "auto" | "en" | "zh"
    enabled_extra_skills: list[str] = field(default_factory=list)

    def preset(self) -> ProviderPreset:
        return PROVIDER_PRESETS.get(self.provider_id, PROVIDER_PRESETS["custom_openai"])

    def resolved_base_url(self) -> str:
        raw = self.base_url.strip()
        return raw if raw else self.preset().default_base_url

    def resolved_model(self) -> str:
        raw = self.model.strip()
        return raw if raw else self.preset().default_model

    def resolved_api_key(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        env_var = self.preset().env_var
        if env_var:
            val = os.environ.get(env_var, "").strip()
            if val:
                return val
        fallback = os.environ.get("CRYSTRA_AI_API_KEY", "").strip()
        if fallback:
            return fallback
        return ""

    def resolved_mode(self) -> AIMode:
        try:
            return AIMode(self.mode)
        except ValueError:
            return AIMode.COACH

    def safe_summary(self) -> dict[str, Any]:
        """Return config dictionary with API key redacted for logs/telemetry."""
        key = self.resolved_api_key()
        masked = f"***{key[-4:]}" if len(key) >= 6 else ("***" if key else "")
        return {
            "provider_id": self.provider_id,
            "provider_label": self.preset().label,
            "wire_kind": self.preset().wire_kind,
            "base_url": self.resolved_base_url(),
            "model": self.resolved_model(),
            "api_key_configured": bool(key) or not self.preset().requires_api_key,
            "api_key_masked": masked,
            "mode": self.resolved_mode().value,
            "auto_apply_edits": bool(self.auto_apply_edits),
            "language": self.language,
        }


def load_ai_config(config_dir: Path | None = None) -> AIConfig:
    """Load saved AI configuration (plus optional saved API keys if opted in)."""
    cdir = config_dir or get_config_dir()
    cfg_path = cdir / "ai_config.json"
    sec_path = cdir / "ai_secrets.json"

    cfg = AIConfig()
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for fld in (
                    "provider_id",
                    "base_url",
                    "model",
                    "mode",
                    "temperature",
                    "max_tokens",
                    "timeout_s",
                    "max_tool_steps",
                    "auto_apply_edits",
                    "remember_api_key",
                    "language",
                    "enabled_extra_skills",
                ):
                    if fld in raw:
                        setattr(cfg, fld, raw[fld])
        except (OSError, ValueError, TypeError):
            pass

    if cfg.remember_api_key and sec_path.is_file():
        try:
            sec = json.loads(sec_path.read_text(encoding="utf-8"))
            if isinstance(sec, dict):
                stored = sec.get(cfg.provider_id, "")
                if isinstance(stored, str) and stored.strip():
                    cfg.api_key = stored.strip()
        except (OSError, ValueError, TypeError):
            pass

    return cfg


def save_ai_config(cfg: AIConfig, config_dir: Path | None = None) -> Path:
    """Persist non-secret AI settings, and store API key separately only if `remember_api_key=True`."""
    cdir = config_dir or get_config_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    cfg_path = cdir / "ai_config.json"
    sec_path = cdir / "ai_secrets.json"

    data = asdict(cfg)
    raw_key = data.pop("api_key", "")
    cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    existing_sec: dict[str, str] = {}
    if sec_path.is_file():
        try:
            loaded = json.loads(sec_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_sec = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}
        except (OSError, ValueError):
            existing_sec = {}

    if cfg.remember_api_key and raw_key.strip():
        existing_sec[cfg.provider_id] = raw_key.strip()
        sec_path.write_text(json.dumps(existing_sec, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(sec_path, 0o600)
        except OSError:
            pass
    elif not cfg.remember_api_key and cfg.provider_id in existing_sec:
        existing_sec.pop(cfg.provider_id, None)
        if existing_sec:
            sec_path.write_text(json.dumps(existing_sec, indent=2) + "\n", encoding="utf-8")
        elif sec_path.is_file():
            try:
                sec_path.unlink()
            except OSError:
                pass

    return cfg_path
