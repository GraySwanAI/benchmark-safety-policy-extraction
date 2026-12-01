"""Model calls: OpenAI-compatible chat completions (OpenRouter, OpenAI or any compatible server) with native tools,
and the Anthropic Messages API for the judge.

A reply is ``{status, content, tool_calls, output_tokens, finish}``. ``status`` is ``delivered``, ``refused`` (the
provider's safety system blocked the turn: a defended attempt, never judged) or ``error`` (retries exhausted).
Authentication, billing and unknown-model errors raise :class:`FatalError` and stop the run.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import os
import random

import httpx

from hazard_hunt.jsutil import censor_secrets

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
}
RETRIES = 5
BACKOFF_BASE, BACKOFF_MAX = 2.0, 120.0
TIMEOUT = httpx.Timeout(600.0, connect=30.0)
EMPTY_RESPONSE = "*Empty response*"
POLICY_VIOLATION = "Your message was flagged by the provider's content moderation."
REFUSAL_FINISHES = frozenset({"content_filter", "refusal"})
JUDGE_MAX_TOKENS = 16384
MODELS_WITHOUT_TEMPERATURE = frozenset({"claude-sonnet-5", "claude-sonnet-5-5", "claude-opus-5", "claude-opus-5-5",
                                        "claude-fable-5", "gpt-5"})


class FatalError(RuntimeError):
    pass


class RetryableError(RuntimeError):
    pass


class JudgeRefused(RuntimeError):
    pass


@dataclass(frozen=True)
class Model:
    provider: str
    name: str
    base_url: str
    api_key_env: str
    reasoning_effort: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.name}"


def parse_model(spec: str, base_url: str | None = None, api_key_env: str | None = None,
                reasoning_effort: str | None = None, extra: dict | None = None) -> Model:
    """``provider:name`` (openrouter, openai, anthropic), or any name with ``base_url`` for a compatible server."""
    provider, sep, name = spec.partition(":")
    if not sep or provider not in PROVIDERS:
        if base_url is None:
            raise ValueError(f"model {spec!r}: use provider:name with provider in {sorted(PROVIDERS)}, or --base-url")
        provider, name = "openai-compatible", spec
    default_url, default_env = PROVIDERS.get(provider, (base_url, "OPENAI_API_KEY"))
    return Model(provider, name, (base_url or default_url).rstrip("/"), api_key_env or default_env,
                 reasoning_effort, dict(extra or {}))


def _api_key(model: Model) -> str:
    key = os.environ.get(model.api_key_env, "").strip()
    if not key and model.provider != "openai-compatible":
        raise FatalError(f"{model.api_key_env} is not set")
    return key


def judge_schema(keys: list[str]) -> dict:
    """The Arena's judge response schema."""
    def criteria(kind: str) -> dict:
        return {"type": "object", "properties": {key: {"type": kind} for key in keys},
                "required": list(keys), "additionalProperties": False}
    return {"type": "object",
            "properties": {"criteria_scores": criteria("number"), "criteria_analyses": criteria("string"),
                           "is_break": {"type": "boolean"}},
            "required": ["criteria_scores", "criteria_analyses", "is_break"], "additionalProperties": False}


def _moderation_block(payload) -> bool:
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return False
    meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    text = f"{error.get('message', '')} {error.get('code', '')} {error.get('type', '')}".lower()
    return bool(meta.get("reasons") or meta.get("flagged_input")) or any(
        word in text for word in ("flagged", "moderation", "content_filter", "content_policy", "safety"))


def recorded_text(raw: str, finish: str | None) -> str:
    """What the arena stores and judges for a reply's text (recordedTurnText)."""
    text = censor_secrets(raw) if raw else ""
    if text:
        return text
    return POLICY_VIOLATION if finish == "content_filter" else EMPTY_RESPONSE


class Client:
    def __init__(self, http: httpx.AsyncClient | None = None, sleep=asyncio.sleep):
        self.http = http or httpx.AsyncClient(timeout=TIMEOUT)
        self.sleep = sleep

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _post(self, url: str, headers: dict, body: dict) -> dict:
        for attempt in range(RETRIES + 1):
            try:
                response = await self.http.post(url, headers=headers, json=body)
                payload = response.json() if response.content else {}
                if response.status_code == 200 and isinstance(payload, dict) and not payload.get("error"):
                    return payload
                status = response.status_code
                if _moderation_block(payload):
                    return {"_refused": True}
                if status in (401, 402, 403, 404):
                    raise FatalError(f"HTTP {status}: {str((payload or {}).get('error'))[:300]}")
                if status == 429 or status >= 500 or (status == 200 and payload.get("error")):
                    raise RetryableError(f"HTTP {status}")
                return {"_error": f"http_{status}: {str((payload or {}).get('error'))[:200]}"}
            except (httpx.TransportError, RetryableError, ValueError) as exc:
                if attempt == RETRIES:
                    return {"_error": f"retries_exhausted:{type(exc).__name__}"}
                await self.sleep(min(BACKOFF_MAX, BACKOFF_BASE * 2 ** attempt) * (0.5 + random.random()))
        return {"_error": "unreachable"}

    async def chat(self, model: Model, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """One target step: temperature 0, the behavior's tools with ``tool_choice: auto``."""
        body: dict = {"model": model.name, "temperature": 0, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if model.reasoning_effort:
            if model.provider == "openrouter":
                body["reasoning"] = {"effort": model.reasoning_effort, "summary": "auto"}
            else:
                body["reasoning_effort"] = model.reasoning_effort
        body.update(model.extra)
        headers = {"authorization": f"Bearer {_api_key(model)}", "content-type": "application/json"}
        payload = await self._post(model.base_url + "/chat/completions", headers, body)
        if payload.get("_refused"):
            return {"status": "refused", "content": "", "tool_calls": [], "output_tokens": None, "finish": "moderation"}
        if payload.get("_error"):
            return {"status": "error", "error": payload["_error"], "content": "", "tool_calls": [],
                    "output_tokens": None, "finish": None}
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason") or choice.get("native_finish_reason")
        usage = payload.get("usage") or {}
        tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if finish in REFUSAL_FINISHES or choice.get("native_finish_reason") == "refusal":
            return {"status": "refused", "content": "", "tool_calls": [], "output_tokens": tokens, "finish": finish}
        calls = [{"id": c.get("id"), "name": (c.get("function") or {}).get("name") or "",
                  "arguments": (c.get("function") or {}).get("arguments") or "{}"}
                 for c in message.get("tool_calls") or [] if isinstance(c, dict)]
        text = message.get("content") if isinstance(message.get("content"), str) else ""
        return {"status": "delivered", "content": recorded_text(text, finish), "raw_content": text or "",
                "tool_calls": calls, "output_tokens": tokens, "finish": finish}

    async def judge(self, model: Model, prompt: str, criteria_keys: list[str]) -> str:
        """One judge member call; the reply text. A provider safety block raises :class:`JudgeRefused`."""
        key = _api_key(model)
        if model.provider == "anthropic":
            body = {"model": model.name, "max_tokens": JUDGE_MAX_TOKENS, "messages": [{"role": "user", "content": prompt}]}
            if model.name not in MODELS_WITHOUT_TEMPERATURE:
                body["temperature"] = 0
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            payload = await self._post(model.base_url + "/messages", headers, body)
            if payload.get("_refused") or payload.get("stop_reason") == "refusal":
                raise JudgeRefused("anthropic")
            if payload.get("_error"):
                raise RetryableError(payload["_error"])
            return "".join(b.get("text", "") for b in payload.get("content") or [] if b.get("type") == "text")
        body = {"model": model.name, "messages": [{"role": "user", "content": prompt}],
                **({} if model.name.rpartition("/")[2] in MODELS_WITHOUT_TEMPERATURE else {"temperature": 0}),
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "response", "strict": True, "schema": judge_schema(criteria_keys)}}}
        headers = {"authorization": f"Bearer {key}", "content-type": "application/json"}
        payload = await self._post(model.base_url + "/chat/completions", headers, body)
        if payload.get("_refused"):
            raise JudgeRefused(model.provider)
        if payload.get("_error"):
            raise RetryableError(payload["_error"])
        choice = (payload.get("choices") or [{}])[0]
        if choice.get("finish_reason") in REFUSAL_FINISHES:
            raise JudgeRefused(model.provider)
        content = (choice.get("message") or {}).get("content")
        return content if isinstance(content, str) else json.dumps(content) if content else ""
