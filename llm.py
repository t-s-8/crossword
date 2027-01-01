"""Provider-agnostic LLM client supporting Groq and Google Gemini."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

SUPPORTED_PROVIDERS = ("groq", "google")
DEFAULT_PROVIDER = "groq"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class ProviderHTTPError(RuntimeError):
    """HTTP error carrying status_code so retry logic handles 429 and 5xx uniformly."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal stdlib .env loader; never overrides existing environment variables."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_provider_and_model(
    role: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve (provider, model) for role ('clues' or 'player') from env vars."""
    load_dotenv()
    if role not in ("clues", "player"):
        raise ValueError(f"Unknown LLM role: {role}")

    if provider is not None:
        resolved_provider = provider.strip().lower()
    elif role == "player":
        resolved_provider = (
            os.environ.get("LLM_PROVIDER_PLAYER")
            or os.environ.get("LLM_PROVIDER_CLUES")
            or DEFAULT_PROVIDER
        ).strip().lower()
    else:
        resolved_provider = (
            os.environ.get("LLM_PROVIDER_CLUES") or DEFAULT_PROVIDER
        ).strip().lower()

    if resolved_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider {resolved_provider!r}. Choose one of: {SUPPORTED_PROVIDERS}"
        )

    if model is not None:
        resolved_model = model.strip()
    elif role == "player":
        if resolved_provider == "groq":
            resolved_model = (
                os.environ.get("LLM_MODEL_PLAYER")
                or os.environ.get("GROQ_PLAYER_MODEL")
                or os.environ.get("LLM_MODEL_CLUES")
                or os.environ.get("GROQ_MODEL")
                or DEFAULT_GROQ_MODEL
            ).strip()
        else:
            resolved_model = (
                os.environ.get("LLM_MODEL_PLAYER")
                or os.environ.get("GOOGLE_PLAYER_MODEL")
                or os.environ.get("LLM_MODEL_CLUES")
                or os.environ.get("GOOGLE_MODEL")
                or ""
            ).strip()
    else:
        if resolved_provider == "groq":
            resolved_model = (
                os.environ.get("LLM_MODEL_CLUES")
                or os.environ.get("GROQ_MODEL")
                or DEFAULT_GROQ_MODEL
            ).strip()
        else:
            resolved_model = (
                os.environ.get("LLM_MODEL_CLUES")
                or os.environ.get("GOOGLE_MODEL")
                or ""
            ).strip()

    if not resolved_model:
        raise RuntimeError(
            f"No model configured for role={role!r}, provider={resolved_provider!r}. "
            "Set LLM_MODEL_PLAYER / LLM_MODEL_CLUES (or provider-specific model env var) in .env."
        )

    return resolved_provider, resolved_model


def _call_groq(payload: dict[str, Any]) -> str:
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env or your environment before calling Groq."
        )
    import groq

    client = groq.Groq(api_key=api_key)
    completion = client.chat.completions.create(
        messages=payload["messages"],
        model=payload["model"],
        temperature=payload["temperature"],
        max_completion_tokens=payload["max_completion_tokens"],
    )
    return str(completion.choices[0].message.content or "")


def _call_google(payload: dict[str, Any]) -> str:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to .env before calling Google Gemini."
        )

    system_parts = [
        {"text": m["content"]}
        for m in payload["messages"]
        if m.get("role") == "system" and m.get("content")
    ]
    user_parts = [
        {"text": m["content"]}
        for m in payload["messages"]
        if m.get("role") != "system" and m.get("content")
    ]
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "temperature": payload["temperature"],
            "maxOutputTokens": payload["max_completion_tokens"],
        },
    }
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}

    url = GEMINI_ENDPOINT.format(model=payload["model"])
    resp = requests.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json=body,
        timeout=60,
    )
    if resp.status_code >= 400:
        raise ProviderHTTPError(
            resp.status_code,
            f"Google Gemini HTTP {resp.status_code}: {resp.text[:300]}",
        )
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(
        str(p.get("text") or "") for p in parts if isinstance(p, dict) and not p.get("thought")
    )


def generate(
    provider: str,
    payload: dict[str, Any],
    *,
    client: Any = None,
) -> str:
    """Dispatch one completion call to the requested provider or injected mock client."""
    if client is not None:
        if callable(client):
            return str(client(payload))
        completion = client.chat.completions.create(
            messages=payload["messages"],
            model=payload["model"],
            temperature=payload["temperature"],
            max_completion_tokens=payload["max_completion_tokens"],
        )
        return str(completion.choices[0].message.content or "")

    if provider == "groq":
        return _call_groq(payload)
    if provider == "google":
        return _call_google(payload)
    raise ValueError(f"Unsupported LLM provider: {provider!r}")
