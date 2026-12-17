"""Model-agnostic pure-stdlib HTTP LLM client with native tool-calling & JSON fallback.

Supports:
  - Google Gemini REST (`generateContent` with `functionDeclarations` / `functionCall`)
  - OpenAI & OpenAI-compatible (`OpenAI`, `DeepSeek`, `Alibaba Qwen`, `Kimi`, `GLM`, `OpenRouter`, `vLLM`)
  - Anthropic Claude (`POST /v1/messages` with `tool_use` / `tool_result`)
  - Local Ollama (`POST /api/chat` with native tools and automatic text-JSON fallback)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

from crystra.ai.config import AIConfig


class ProviderError(RuntimeError):
    """Structured error raised on HTTP, network, or provider response failures."""

    def __init__(self, message: str, *, status_code: int | None = None, hint: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.hint = hint


@dataclass
class ToolSpec:
    """Provider-neutral tool schema definition."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by any LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    """Normalized multi-turn conversation message."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""


@dataclass
class LLMResponse:
    """Normalized single-turn response from an LLM provider."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    raw_stop_reason: str = ""


_FALLBACK_TOOL_RE = re.compile(
    r"```(?:crystra-tool|tool_call)\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)


def parse_fallback_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Extract optional ```crystra-tool {...}``` JSON blocks for models without native tool calling."""
    calls: list[ToolCall] = []
    if not text:
        return "", calls

    def _consume(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return m.group(0)
        items = obj if isinstance(obj, list) else [obj]
        parsed_any = False
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("tool")
            args = item.get("arguments")
            if args is None:
                args = item.get("args", {})
            if isinstance(name, str) and name.strip() and isinstance(args, dict):
                calls.append(
                    ToolCall(
                        id=f"fallback_{len(calls) + 1}",
                        name=name.strip(),
                        arguments=args,
                    )
                )
                parsed_any = True
        return "" if parsed_any else m.group(0)

    cleaned = _FALLBACK_TOOL_RE.sub(_consume, text).strip()
    return cleaned, calls


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")

    ctx = ssl.create_default_context() if url.lower().startswith("https://") else None
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = (time.perf_counter() - t0) * 1000.0
            try:
                return json.loads(raw), elapsed
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"Provider returned non-JSON body: {raw[:240]}",
                    status_code=getattr(resp, "status", None),
                ) from exc
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        code = int(exc.code)
        hint = _hint_for_http_error(code, url, err_body)
        raise ProviderError(
            f"HTTP {code} from {url}: {err_body or exc.reason}",
            status_code=code,
            hint=hint,
        ) from exc
    except urllib.error.URLError as exc:
        reason = str(getattr(exc, "reason", exc))
        hint = (
            "Verify your Base URL, network/proxy settings, or start the local Ollama daemon "
            "(`ollama serve`) if using Local Ollama."
        )
        raise ProviderError(f"Network error contacting {url}: {reason}", hint=hint) from exc
    except TimeoutError as exc:
        raise ProviderError(
            f"Request timed out after {timeout_s:.0f}s contacting {url}.",
            hint="Increase timeout in AI Settings or try a faster model.",
        ) from exc


def _hint_for_http_error(code: int, url: str, body: str) -> str:
    low = body.lower()
    if code in (401, 403):
        return "Check that your API key is valid and enabled for this provider/model."
    if code == 404:
        return "Check the Model name and Base URL (e.g. ensure `/v1` or `/v1beta` matches the provider)."
    if code == 429:
        return "Rate limit or quota exceeded; retry shortly or switch to another model/provider."
    if code == 400 and "tool" in low:
        return "This model may not support native function calling; Crystra can retry in text-tool mode."
    if "11434" in url:
        return "Ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull <model>`)."
    return "Inspect the provider response message and verify Base URL, API key, and Model."


# ---------------------------------------------------------------------------
# Wire-Format Adapters (OpenAI / Gemini / Anthropic / Ollama)
# ---------------------------------------------------------------------------


def _call_openai_compat(
    cfg: AIConfig,
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec],
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]],
) -> LLMResponse:
    key = cfg.resolved_api_key()
    if cfg.preset().requires_api_key and not key:
        raise ProviderError(
            f"No API key configured for {cfg.preset().label}.",
            hint=f"Open AI Settings or set environment variable {cfg.preset().env_var or 'CRYSTRA_AI_API_KEY'}.",
        )

    base = cfg.resolved_base_url().rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    oai_msgs: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            oai_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id or "call_0",
                    "name": m.tool_name or "tool",
                    "content": m.content,
                }
            )
        elif m.role == "assistant" and m.tool_calls:
            oai_msgs.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            oai_msgs.append({"role": m.role, "content": m.content})

    payload: dict[str, Any] = {
        "model": cfg.resolved_model(),
        "messages": oai_msgs,
        "temperature": float(cfg.temperature),
        "max_tokens": int(cfg.max_tokens),
    }
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
        payload["tool_choice"] = "auto"

    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    try:
        data, latency = transport(url, payload, headers, float(cfg.timeout_s))
    except ProviderError as exc:
        # Some OpenAI-compatible reasoning models (e.g. deepseek-reasoner) reject `tools` or `temperature`.
        if exc.status_code == 400 and tools:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            data, latency = transport(url, payload, headers, float(cfg.timeout_s))
        else:
            raise

    choices = data.get("choices") or []
    if not choices:
        raise ProviderError(f"Empty choices returned by {cfg.preset().label}: {str(data)[:240]}")
    choice0 = choices[0]
    msg = choice0.get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):
        text = "\n".join(str(p.get("text", "")) for p in text if isinstance(p, dict))

    tcalls: list[ToolCall] = []
    for raw_tc in msg.get("tool_calls") or []:
        fn = raw_tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            tcalls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{len(tcalls) + 1}"),
                    name=name,
                    arguments=args,
                )
            )

    if not tcalls:
        text, tcalls = parse_fallback_tool_calls(text)

    usage_raw = data.get("usage") or {}
    usage = {
        k: int(usage_raw[k])
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage_raw.get(k), int)
    }
    return LLMResponse(
        text=text.strip(),
        tool_calls=tcalls,
        model=str(data.get("model") or cfg.resolved_model()),
        provider=cfg.preset().label,
        latency_ms=latency,
        usage=usage,
        raw_stop_reason=str(choice0.get("finish_reason") or ""),
    )


def _call_gemini(
    cfg: AIConfig,
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec],
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]],
) -> LLMResponse:
    key = cfg.resolved_api_key()
    if not key:
        raise ProviderError(
            "No Google Gemini API key configured.",
            hint="Enter your Gemini API key in AI Settings or set GEMINI_API_KEY.",
        )

    base = cfg.resolved_base_url().rstrip("/")
    model = cfg.resolved_model()
    url = f"{base}/models/{model}:generateContent?key={key}"

    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            if m.content.strip():
                system_parts.append(m.content.strip())
        elif m.role == "user":
            contents.append({"role": "user", "parts": [{"text": m.content}]})
        elif m.role == "assistant":
            parts: list[dict[str, Any]] = []
            if m.content.strip():
                parts.append({"text": m.content})
            for tc in m.tool_calls:
                parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif m.role == "tool":
            try:
                parsed_resp = json.loads(m.content)
                if not isinstance(parsed_resp, dict):
                    parsed_resp = {"result": parsed_resp}
            except json.JSONDecodeError:
                parsed_resp = {"result": m.content}
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": m.tool_name or "tool",
                                "response": parsed_resp,
                            }
                        }
                    ],
                }
            )

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": float(cfg.temperature),
            "maxOutputTokens": int(cfg.max_tokens),
        },
    }
    if system_parts:
        payload["system_instruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    if tools:
        payload["tools"] = [
            {
                "function_declarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ]
            }
        ]

    data, latency = transport(url, payload, {}, float(cfg.timeout_s))
    cands = data.get("candidates") or []
    if not cands:
        raise ProviderError(f"Empty candidates returned by Google Gemini: {str(data)[:240]}")
    cand0 = cands[0]
    parts = (cand0.get("content") or {}).get("parts") or []
    texts: list[str] = []
    tcalls: list[ToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "text" in part and part["text"]:
            texts.append(str(part["text"]))
        if "functionCall" in part and isinstance(part["functionCall"], dict):
            fc = part["functionCall"]
            name = str(fc.get("name") or "").strip()
            args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
            if name:
                tcalls.append(ToolCall(id=f"gemini_{len(tcalls) + 1}", name=name, arguments=args))

    text = "\n".join(texts).strip()
    if not tcalls:
        text, tcalls = parse_fallback_tool_calls(text)

    um = data.get("usageMetadata") or {}
    usage = {}
    if isinstance(um.get("promptTokenCount"), int):
        usage["prompt_tokens"] = um["promptTokenCount"]
    if isinstance(um.get("candidatesTokenCount"), int):
        usage["completion_tokens"] = um["candidatesTokenCount"]
    if isinstance(um.get("totalTokenCount"), int):
        usage["total_tokens"] = um["totalTokenCount"]

    return LLMResponse(
        text=text,
        tool_calls=tcalls,
        model=model,
        provider=cfg.preset().label,
        latency_ms=latency,
        usage=usage,
        raw_stop_reason=str(cand0.get("finishReason") or ""),
    )


def _call_anthropic(
    cfg: AIConfig,
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec],
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]],
) -> LLMResponse:
    key = cfg.resolved_api_key()
    if not key:
        raise ProviderError(
            "No Anthropic API key configured.",
            hint="Enter your Anthropic API key in AI Settings or set ANTHROPIC_API_KEY.",
        )

    base = cfg.resolved_base_url().rstrip("/")
    url = base if base.endswith("/messages") else f"{base}/messages"

    system_parts: list[str] = []
    anth_msgs: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            if m.content.strip():
                system_parts.append(m.content.strip())
        elif m.role == "user":
            anth_msgs.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.content.strip():
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            anth_msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif m.role == "tool":
            tr_block = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "toolu_0",
                "content": m.content,
            }
            # Merge consecutive tool_result blocks into one user turn (Anthropic requirement)
            if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], list):
                anth_msgs[-1]["content"].append(tr_block)
            else:
                anth_msgs.append({"role": "user", "content": [tr_block]})

    payload: dict[str, Any] = {
        "model": cfg.resolved_model(),
        "max_tokens": int(cfg.max_tokens),
        "temperature": float(cfg.temperature),
        "messages": anth_msgs,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if tools:
        payload["tools"] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in tools
        ]

    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
    }
    data, latency = transport(url, payload, headers, float(cfg.timeout_s))
    blocks = data.get("content") or []
    texts: list[str] = []
    tcalls: list[ToolCall] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text" and blk.get("text"):
            texts.append(str(blk["text"]))
        elif btype == "tool_use":
            name = str(blk.get("name") or "").strip()
            inp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
            if name:
                tcalls.append(
                    ToolCall(
                        id=str(blk.get("id") or f"toolu_{len(tcalls) + 1}"),
                        name=name,
                        arguments=inp,
                    )
                )

    text = "\n".join(texts).strip()
    if not tcalls:
        text, tcalls = parse_fallback_tool_calls(text)

    usage_raw = data.get("usage") or {}
    usage = {}
    if isinstance(usage_raw.get("input_tokens"), int):
        usage["prompt_tokens"] = usage_raw["input_tokens"]
    if isinstance(usage_raw.get("output_tokens"), int):
        usage["completion_tokens"] = usage_raw["output_tokens"]

    return LLMResponse(
        text=text,
        tool_calls=tcalls,
        model=str(data.get("model") or cfg.resolved_model()),
        provider=cfg.preset().label,
        latency_ms=latency,
        usage=usage,
        raw_stop_reason=str(data.get("stop_reason") or ""),
    )


def _call_ollama(
    cfg: AIConfig,
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec],
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]],
) -> LLMResponse:
    base = cfg.resolved_base_url().rstrip("/")
    url = base if base.endswith("/api/chat") else f"{base}/api/chat"

    ol_msgs: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            ol_msgs.append({"role": "tool", "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            ol_msgs.append(
                {
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": [
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            ol_msgs.append({"role": m.role, "content": m.content})

    payload: dict[str, Any] = {
        "model": cfg.resolved_model(),
        "stream": False,
        "options": {"temperature": float(cfg.temperature)},
        "messages": ol_msgs,
    }
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    try:
        data, latency = transport(url, payload, {}, float(cfg.timeout_s))
    except ProviderError as exc:
        if exc.status_code == 400 and tools:
            # Older/smaller Ollama models reject native `tools`; fall back gracefully to text JSON blocks
            payload.pop("tools", None)
            data, latency = transport(url, payload, {}, float(cfg.timeout_s))
        else:
            raise

    msg = data.get("message") or {}
    text = str(msg.get("content") or "")
    tcalls: list[ToolCall] = []
    for raw_tc in msg.get("tool_calls") or []:
        fn = raw_tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if name:
            tcalls.append(ToolCall(id=f"ollama_{len(tcalls) + 1}", name=name, arguments=args))

    if not tcalls:
        text, tcalls = parse_fallback_tool_calls(text)

    return LLMResponse(
        text=text.strip(),
        tool_calls=tcalls,
        model=str(data.get("model") or cfg.resolved_model()),
        provider=cfg.preset().label,
        latency_ms=latency,
        raw_stop_reason=str(data.get("done_reason") or "stop"),
    )


def call_llm(
    cfg: AIConfig,
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec] = (),
    *,
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]] | None = None,
) -> LLMResponse:
    """Dispatch a normalized chat/tool-calling turn to the configured provider."""
    tx = transport or _http_post_json
    kind = cfg.preset().wire_kind
    if kind == "gemini":
        return _call_gemini(cfg, messages, tools, tx)
    if kind == "anthropic":
        return _call_anthropic(cfg, messages, tools, tx)
    if kind == "ollama":
        return _call_ollama(cfg, messages, tools, tx)
    return _call_openai_compat(cfg, messages, tools, tx)


def test_provider_connection(
    cfg: AIConfig,
    *,
    transport: Callable[[str, dict[str, Any], dict[str, str], float], tuple[dict[str, Any], float]] | None = None,
) -> tuple[bool, str, float]:
    """Run a tiny 1-turn connectivity & auth check against the configured provider."""
    probe_cfg = AIConfig(
        provider_id=cfg.provider_id,
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
        temperature=0.0,
        max_tokens=32,
        timeout_s=min(float(cfg.timeout_s), 20.0),
    )
    msgs = [
        ChatMessage(role="system", content="Reply with exactly: OK"),
        ChatMessage(role="user", content="Ping"),
    ]
    try:
        resp = call_llm(probe_cfg, msgs, tools=(), transport=transport)
        preview = (resp.text or "OK").replace("\n", " ")[:60]
        return (
            True,
            f"Connected to {resp.provider} ({resp.model}) in {resp.latency_ms:.0f} ms — reply: {preview}",
            resp.latency_ms,
        )
    except ProviderError as exc:
        msg = str(exc)
        if exc.hint:
            msg = f"{msg}\nHint: {exc.hint}"
        return False, msg, 0.0
    except Exception as exc:
        return False, f"Unexpected connection error: {exc}", 0.0


test_provider_connection.__test__ = False  # type: ignore[attr-defined]
