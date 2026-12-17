"""Wire-protocol tests for Multi-API LLM providers using a real local HTTP server."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

import pytest

from crystra.ai.config import AIConfig, load_ai_config, save_ai_config
from crystra.ai.providers import (
    ChatMessage,
    ProviderError,
    ToolSpec,
    call_llm,
    parse_fallback_tool_calls,
    test_provider_connection,
)


class _MockLLMServer:
    """Real loopback HTTP server recording requests and emitting provider-accurate JSON."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.next_status: int = 200
        self.next_body: dict[str, Any] | list[dict[str, Any]] = {}
        self._queue: list[tuple[int, dict[str, Any]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw else {}
                outer.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": parsed,
                    }
                )
                if outer._queue:
                    status, resp_obj = outer._queue.pop(0)
                else:
                    status, resp_obj = outer.next_status, outer.next_body
                out = json.dumps(resp_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def enqueue(self, status: int, body: dict[str, Any]) -> None:
        self._queue.append((status, body))

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture()
def mock_server() -> _MockLLMServer:
    srv = _MockLLMServer()
    try:
        yield srv
    finally:
        srv.close()


_SAMPLE_TOOLS = [
    ToolSpec(
        name="run_sanity_check",
        description="Run physical sanity check",
        parameters={"type": "object", "properties": {}, "required": []},
    )
]


def test_openai_deepseek_qwen_wire_and_tool_call(mock_server: _MockLLMServer) -> None:
    mock_server.enqueue(
        200,
        {
            "model": "deepseek-chat",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "run_sanity_check", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
    )
    cfg = AIConfig(
        provider_id="deepseek",
        base_url=f"{mock_server.base_url}/v1",
        model="deepseek-chat",
        api_key="sk-test-123456",
    )
    resp = call_llm(
        cfg,
        [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="check")],
        tools=_SAMPLE_TOOLS,
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "run_sanity_check"
    assert resp.usage["total_tokens"] == 20

    req = mock_server.requests[-1]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer sk-test-123456"
    assert req["body"]["tools"][0]["function"]["name"] == "run_sanity_check"


def test_gemini_wire_and_function_call(mock_server: _MockLLMServer) -> None:
    mock_server.enqueue(
        200,
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Checking workspace."},
                            {"functionCall": {"name": "run_sanity_check", "args": {}}},
                        ],
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5, "totalTokenCount": 25},
        },
    )
    cfg = AIConfig(
        provider_id="google_gemini",
        base_url=f"{mock_server.base_url}/v1beta",
        model="gemini-2.5-flash",
        api_key="AIza-test-key",
    )
    resp = call_llm(
        cfg,
        [ChatMessage(role="system", content="coach"), ChatMessage(role="user", content="hi")],
        tools=_SAMPLE_TOOLS,
    )
    assert resp.text == "Checking workspace."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "run_sanity_check"

    req = mock_server.requests[-1]
    assert req["path"] == "/v1beta/models/gemini-2.5-flash:generateContent?key=AIza-test-key"
    assert "system_instruction" in req["body"]
    assert req["body"]["tools"][0]["function_declarations"][0]["name"] == "run_sanity_check"


def test_anthropic_wire_and_tool_use(mock_server: _MockLLMServer) -> None:
    mock_server.enqueue(
        200,
        {
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Inspecting sanity."},
                {"type": "tool_use", "id": "toolu_01", "name": "run_sanity_check", "input": {}},
            ],
            "usage": {"input_tokens": 30, "output_tokens": 10},
        },
    )
    cfg = AIConfig(
        provider_id="anthropic",
        base_url=f"{mock_server.base_url}/v1",
        model="claude-sonnet-4-20250514",
        api_key="sk-ant-test",
    )
    resp = call_llm(
        cfg,
        [ChatMessage(role="system", content="coach"), ChatMessage(role="user", content="inspect")],
        tools=_SAMPLE_TOOLS,
    )
    assert resp.text == "Inspecting sanity."
    assert resp.tool_calls[0].id == "toolu_01"
    assert resp.tool_calls[0].name == "run_sanity_check"

    req = mock_server.requests[-1]
    assert req["path"] == "/v1/messages"
    assert req["headers"]["x-api-key"] == "sk-ant-test"
    assert req["headers"]["anthropic-version"] == "2023-06-01"


def test_ollama_400_tool_fallback_and_text_json_parsing(mock_server: _MockLLMServer) -> None:
    # First request with `tools` returns 400 (model doesn't support native tools);
    # client retries without `tools` and parses ```crystra-tool``` block cleanly!
    mock_server.enqueue(400, {"error": "model does not support tools"})
    mock_server.enqueue(
        200,
        {
            "model": "qwen2.5:7b",
            "done_reason": "stop",
            "message": {
                "role": "assistant",
                "content": 'Let me check.\n```crystra-tool\n{"name":"run_sanity_check","arguments":{}}\n```',
            },
        },
    )
    cfg = AIConfig(
        provider_id="ollama",
        base_url=mock_server.base_url,
        model="qwen2.5:7b",
    )
    resp = call_llm(cfg, [ChatMessage(role="user", content="check")], tools=_SAMPLE_TOOLS)
    assert len(mock_server.requests) == 2
    assert "tools" in mock_server.requests[0]["body"]
    assert "tools" not in mock_server.requests[1]["body"]
    assert resp.text == "Let me check."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "run_sanity_check"


def test_http_401_error_hint_and_connection_test(mock_server: _MockLLMServer) -> None:
    mock_server.enqueue(401, {"error": {"message": "Invalid API key"}})
    cfg = AIConfig(
        provider_id="openai",
        base_url=f"{mock_server.base_url}/v1",
        model="gpt-4.1-mini",
        api_key="bad-key",
    )
    with pytest.raises(ProviderError) as ei:
        call_llm(cfg, [ChatMessage(role="user", content="ping")])
    assert ei.value.status_code == 401
    assert "API key" in ei.value.hint

    mock_server.enqueue(
        200,
        {"model": "gpt-4.1-mini", "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
    )
    ok, msg, ms = test_provider_connection(cfg)
    assert ok, msg
    assert "OK" in msg
    assert ms >= 0.0


def test_config_persistence_and_secret_opt_in(tmp_path: Path) -> None:
    # 1. Default remember_api_key=False must NOT write secret to disk
    cfg1 = AIConfig(provider_id="deepseek", model="deepseek-chat", api_key="secret-xyz", remember_api_key=False)
    save_ai_config(cfg1, config_dir=tmp_path)
    assert (tmp_path / "ai_config.json").is_file()
    assert not (tmp_path / "ai_secrets.json").exists()
    assert "secret-xyz" not in (tmp_path / "ai_config.json").read_text(encoding="utf-8")

    # 2. Opt-in remember_api_key=True stores secret separately and loads it back
    cfg2 = AIConfig(provider_id="deepseek", model="deepseek-chat", api_key="secret-xyz", remember_api_key=True)
    save_ai_config(cfg2, config_dir=tmp_path)
    assert (tmp_path / "ai_secrets.json").is_file()
    loaded = load_ai_config(config_dir=tmp_path)
    assert loaded.provider_id == "deepseek"
    assert loaded.api_key == "secret-xyz"

    # 3. Turning off remember_api_key removes the stored secret
    cfg3 = AIConfig(provider_id="deepseek", model="deepseek-chat", api_key="", remember_api_key=False)
    save_ai_config(cfg3, config_dir=tmp_path)
    assert not (tmp_path / "ai_secrets.json").exists()


def test_parse_fallback_tool_calls_helper() -> None:
    raw = 'Before\n```crystra-tool\n{"name":"load_skill","arguments":{"topic":"modalities_advanced"}}\n```\nAfter'
    cleaned, calls = parse_fallback_tool_calls(raw)
    assert "Before" in cleaned and "After" in cleaned
    assert len(calls) == 1
    assert calls[0].name == "load_skill"
    assert calls[0].arguments["topic"] == "modalities_advanced"
