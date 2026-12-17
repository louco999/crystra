"""Crystra AI Coach & Operator subsystem (model-agnostic, physics-grounded).

Headless modules (`config`, `providers`, `sanity`, `error_diagnostics`, `skill_registry`,
`tools`, `agent`) have zero PyQt6 dependency and work cleanly from CLI and Python scripts.
GUI components (`dock_widget`, `settings_dialog`, `gui_bridge`) are imported on demand.
"""

from __future__ import annotations

from crystra.ai.agent import AgentTurnResult, CrystraAIAgent, ToolTraceEntry
from crystra.ai.config import (
    AIConfig,
    AIMode,
    PROVIDER_PRESETS,
    ProviderPreset,
    load_ai_config,
    save_ai_config,
)
from crystra.ai.error_diagnostics import ErrorDiagnosis, diagnose_error
from crystra.ai.providers import (
    ChatMessage,
    LLMResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    call_llm,
    test_provider_connection,
)
from crystra.ai.sanity import (
    BondValenceSummary,
    SanityCheckItem,
    SanityReport,
    UnindexedPeak,
    evaluate_physical_sanity,
)
from crystra.ai.skill_registry import (
    SkillDoc,
    build_system_prompt,
    export_external_skill,
    list_skills,
    load_skill,
)
from crystra.ai.tools import (
    CrystraToolRegistry,
    HeadlessWorkspaceAdapter,
    PendingEdit,
    WorkspaceAdapter,
    catalog_bundled_examples,
)

__all__ = [
    "AIConfig",
    "AIMode",
    "AgentTurnResult",
    "BondValenceSummary",
    "ChatMessage",
    "CrystraAIAgent",
    "CrystraToolRegistry",
    "ErrorDiagnosis",
    "HeadlessWorkspaceAdapter",
    "LLMResponse",
    "PROVIDER_PRESETS",
    "PendingEdit",
    "ProviderError",
    "ProviderPreset",
    "SanityCheckItem",
    "SanityReport",
    "SkillDoc",
    "ToolCall",
    "ToolSpec",
    "ToolTraceEntry",
    "UnindexedPeak",
    "WorkspaceAdapter",
    "build_system_prompt",
    "call_llm",
    "catalog_bundled_examples",
    "diagnose_error",
    "evaluate_physical_sanity",
    "export_external_skill",
    "list_skills",
    "load_ai_config",
    "load_skill",
    "save_ai_config",
    "test_provider_connection",
]
