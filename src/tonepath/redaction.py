"""Sanitize personal evidence before caching or external processing."""

from __future__ import annotations

import os
import re


# Tokens have ASCII boundaries even when pasted directly into Chinese prose.
API_KEY_RE = re.compile(
    r"(bearer\s+|[a-z0-9_-]*api[_-]?key\s*[:=：]\s*['\"]?)[A-Za-z0-9._~+/=-]+|"
    r"(?a:\b(?:sk-[A-Za-z0-9_-]{12,}|[A-Za-z0-9_-]{24,}\.[A-Za-z0-9_-]{24,}\.[A-Za-z0-9_-]{16,})\b)",
    re.IGNORECASE,
)
ABSOLUTE_PATH_RE = re.compile(
    r"(?<![a-zA-Z0-9_./-])(?:/(?=[\w.-]+/)|[A-Za-z]:[\\/])[^\n\r\"'<>|，。；！？]+"
)


def redact_memory_text(text: str) -> tuple[str, dict[str, bool]]:
    """Report detections in the original text without changing user files."""

    text, keys = API_KEY_RE.subn(lambda m: (m.group(1) or "") + "[redacted-api-key]", text)
    for name in ("DEEPSEEK_API_KEY", "QWEN_API_KEY"):
        secret = os.environ.get(name)
        if secret and secret in text:
            text = text.replace(secret, "[redacted-api-key]")
            keys += 1
    text, paths = ABSOLUTE_PATH_RE.subn("[redacted-absolute-path]", text)
    return text, {"contains_api_keys": bool(keys), "contains_absolute_paths": bool(paths)}


def sanitize_evidence(evidence: dict[str, object]) -> dict[str, object]:
    """Copy the whole evidence tree and merge detections from nested text."""

    flags = {"contains_api_keys": False, "contains_absolute_paths": False}

    def clean(value: object) -> object:
        if isinstance(value, str):
            text, detected = redact_memory_text(value)
            for key, found in detected.items():
                flags[key] |= found
            return text
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    result = {key: clean(value) for key, value in evidence.items()}
    privacy = result.get("privacy")
    if isinstance(privacy, dict):
        for key, found in flags.items():
            privacy[key] = bool(privacy.get(key)) or found
    return result
