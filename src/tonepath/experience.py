"""Smart default experience helpers for Tonepath."""

from __future__ import annotations

import shutil
from collections.abc import Set
from dataclasses import replace

from tonepath import config
from tonepath.llm import parse_prompt_with_llm, provider_config
from tonepath.models import SessionPlan
from tonepath.planner import SOURCE_STATE_KEYWORDS, TARGET_STATE_KEYWORDS, build_phases, parse_request, plan_session


def setup_next_step(settings: config.TonepathConfig) -> str:
    """Return concise guidance after applying an experience preset."""

    if settings.experience.mode == "smart":
        return "Next: run `uv run tonepath prepare --full`, then `uv run tonepath listen \"...\"`."
    return "Next: run `uv run tonepath prepare`, then `uv run tonepath listen \"...\"`."


def listen_intelligence_summary(settings: config.TonepathConfig, runtime_ready: bool) -> str:
    """Return a compact product-mode summary for listen output."""

    model = "model ready" if runtime_ready else "model optional"
    try:
        provider = provider_config()
        llm = f"LLM {provider.provider} configured" if settings.privacy.send_to_llm and provider.configured else "LLM deterministic fallback"
    except ValueError:
        llm = "LLM deterministic fallback"
    codex = "Codex available" if shutil.which("codex") else "Codex optional"
    if settings.experience.mode == "private":
        return f"Intelligence: {model} · local deterministic · {codex}"
    return f"Intelligence: {model} · {llm} · {codex}"


def smart_plan_session(prompt: str, settings: config.TonepathConfig) -> tuple[SessionPlan, str | None]:
    """Return an LLM-assisted plan when Smart mode is enabled and configured."""

    if settings.experience.mode != "smart" or not settings.privacy.send_to_llm:
        return plan_session(prompt), None
    try:
        provider = provider_config()
    except ValueError:
        return plan_session(prompt), "LLM intent: provider config invalid; using deterministic parser."
    if not provider.configured:
        return plan_session(prompt), f"LLM intent: {provider.api_key_env} missing; using deterministic parser."
    try:
        parsed = parse_prompt_with_llm(prompt, provider=provider.provider)
    except RuntimeError as exc:
        exc_text = str(exc).strip() or "request failed"
        return plan_session(prompt), f"LLM intent: {exc_text}. Using deterministic parser."
    return plan_from_llm_payload(prompt, parsed), f"LLM intent: parsed with {provider.provider}."


def plan_from_llm_payload(prompt: str, payload: dict[str, object]) -> SessionPlan:
    """Build a safe session plan from a validated LLM intent payload."""

    fallback = parse_request(prompt)
    # "unspecified" is not a concrete state and must not erase a known source.
    source_state = safe_state(payload.get("source_state"), SOURCE_STATE_KEYWORDS.keys())
    target_state = safe_state(payload.get("target_state"), TARGET_STATE_KEYWORDS.keys())
    duration_sec = fallback.duration_sec
    time_mode = fallback.time_mode
    minutes = payload.get("duration_min")
    if time_mode == "default" and type(minutes) is int and minutes > 0:
        duration_sec = minutes * 60
        time_mode = "arrival" if payload.get("time_mode") == "arrival" else "duration"
    constraints = payload.get("constraints")
    constraint_labels = set()
    if isinstance(constraints, list):
        constraint_labels = {item.lower() for item in constraints if isinstance(item, str)}
    request = replace(
        fallback,
        source_state=source_state or fallback.source_state,
        target_state=target_state or fallback.target_state,
        duration_sec=duration_sec,
        time_mode=time_mode,
        no_vocals=fallback.no_vocals or bool({"avoid_vocals", "no_vocals", "no vocals"} & constraint_labels),
        quiet=fallback.quiet or bool({"low_stimulation", "quiet", "low stimulation"} & constraint_labels),
        avoid_gloom=fallback.avoid_gloom or "avoid_gloom" in constraint_labels,
    )
    return SessionPlan(request=request, phases=tuple(build_phases(request)))


def safe_state(value: object, allowed: Set[str]) -> str | None:
    """Accept only concrete states supported by the planner."""

    text = value.strip() if isinstance(value, str) else ""
    return text if text in allowed else None
