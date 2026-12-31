"""Optional LLM helpers for prompt parsing and wording."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from tonepath import config
from tonepath.redaction import redact_memory_text


PROVIDER_ENV_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "QWEN_API_KEY",
}
PROVIDER_URLS = {
    "deepseek": "https://api.deepseek.com/chat/completions",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
}
PROVIDER_MODELS = {
    "deepseek": "deepseek-chat",
    "qwen": "qwen-plus",
}
# The session stores seconds in a signed SQLite INTEGER.
_MAX_DURATION_MIN = (2**63 - 1) // 60


@dataclass(frozen=True)
class LlmProviderConfig:
    """Configuration for one OpenAI-compatible LLM provider."""

    provider: str
    api_key_env: str
    configured: bool
    model: str
    url: str


def active_provider(saved: str | None = None) -> str:
    """Resolve the environment override before the saved or proposed provider."""

    override = os.environ.get("TONEPATH_LLM_PROVIDER", "").strip()
    if override:
        return config.normalize_llm_provider(override)
    return saved if saved is not None else config.load_config().llm.provider


def provider_config(provider: str | None = None) -> LlmProviderConfig:
    """Return sanitized provider configuration without exposing secrets."""

    name = (provider or active_provider()).strip().lower()
    if name not in PROVIDER_ENV_KEYS:
        raise ValueError("Only deepseek and qwen LLM providers are supported.")
    key_env = PROVIDER_ENV_KEYS[name]
    model = os.environ.get(f"TONEPATH_{name.upper()}_MODEL", PROVIDER_MODELS[name])
    url = os.environ.get(f"TONEPATH_{name.upper()}_BASE_URL", PROVIDER_URLS[name])
    return LlmProviderConfig(
        provider=name,
        api_key_env=key_env,
        configured=bool(os.environ.get(key_env)),
        model=model,
        url=url,
    )


@dataclass(frozen=True)
class AiAssist:
    """Effective defaults, without credentials, endpoints or one-off CLI overrides."""

    provider: str | None
    key_present: bool
    allowed: bool
    request_allowed: bool

    @property
    def memory_ready(self) -> bool:
        """Memory always requires an explicit user action."""

        return self.allowed and self.key_present

    @property
    def request_ready(self) -> bool:
        """Only Smart can send new listening requests automatically."""

        return self.request_allowed and self.key_present

    def usage(self) -> str:
        """Describe the two independent user-facing behaviors."""

        request = self.provider if self.request_ready else "local"
        memory = f"on request ({self.provider})" if self.memory_ready else "local"
        return f"Request: {request} · Memory: {memory}"


def ai_assist(settings: config.TonepathConfig) -> AiAssist:
    """Resolve the same policy for a setup preview and a running player."""

    try:
        provider = provider_config(active_provider(settings.llm.provider))
    except ValueError:
        provider = None
    return AiAssist(
        provider=provider.provider if provider else None,
        key_present=bool(provider and provider.configured),
        allowed=settings.privacy.send_to_llm,
        request_allowed=settings.experience.mode == "smart" and settings.privacy.send_to_llm,
    )


def llm_doctor(provider: str | None = None) -> str:
    """Return a redacted LLM configuration report."""

    settings = provider_config(provider)
    return "\n".join(
        [
            "Tonepath LLM doctor",
            f"Provider: {settings.provider}",
            f"Model: {settings.model}",
            f"Endpoint: {settings.url}",
            f"API key env: {settings.api_key_env} ({'configured' if settings.configured else 'missing'})",
            "Secrets: not displayed",
        ]
    )


def parse_prompt_with_llm(prompt: str, provider: str | None = None) -> dict[str, Any]:
    """Parse one user prompt into state-transition intent using an opt-in LLM."""

    settings = provider_config(provider)
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"{settings.provider} requires {settings.api_key_env}.")
    payload = {
        "model": settings.model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Parse a music listening request into strict JSON only. "
                    "Do not infer audio facts, track facts, BPM, vocalness, genre, or artist metadata. "
                    "Allowed keys: source_state, target_state, duration_min, time_mode, constraints. "
                    "Only include timing if the user specifies a time. Give whole minutes in duration_min "
                    "and set time_mode to duration for total listening time or arrival for time to reach the goal."
                ),
            },
            {"role": "user", "content": redact_memory_text(prompt)[0]},
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        settings.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{settings.provider} request failed.") from exc
    try:
        content = extract_chat_content(json.loads(body))
        parsed = json.loads(content)
    except ValueError as exc:
        raise RuntimeError("LLM returned invalid JSON.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM returned a non-object intent.")
    return sanitize_intent(parsed)


def extract_chat_content(payload: dict[str, Any]) -> str:
    """Extract OpenAI-compatible assistant content from a chat response."""

    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("LLM response did not include choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise RuntimeError("LLM response did not include message content.")
    return message["content"]


def sanitize_intent(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep supplied intent fields only. Defaults belong to the local request."""

    intent: dict[str, Any] = {}
    for key in ("source_state", "target_state"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            intent[key] = value.strip()
    minutes = payload.get("duration_min")
    if isinstance(minutes, str):
        minutes = minutes.strip()
        if len(minutes) <= len(str(_MAX_DURATION_MIN)) and minutes.isdecimal():
            minutes = int(minutes)
    elif isinstance(minutes, float) and minutes.is_integer():
        minutes = int(minutes)
    if type(minutes) is int and 0 < minutes <= _MAX_DURATION_MIN:
        intent["duration_min"] = minutes
        if payload.get("time_mode") in ("duration", "arrival"):
            intent["time_mode"] = payload["time_mode"]
    constraints = payload.get("constraints")
    if isinstance(constraints, list):
        intent["constraints"] = [item.strip() for item in constraints if isinstance(item, str)]
    return intent
