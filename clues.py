"""Generate and cache grounded single-sentence crossword clues via Groq."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import llm as llm_client
from news import atomic_write_text

CACHE_DIR = Path("cache")
DEFAULT_MODEL = llm_client.DEFAULT_GROQ_MODEL
MAX_COMPLETION_TOKENS = 1024
MAX_RETRY_ATTEMPTS = 6
INITIAL_BACKOFF_SECONDS = 2
MAX_BACKOFF_SECONDS = 60


class ClueCallBudgetExceeded(RuntimeError):
    """Raised when uncached clue generation calls would exceed --max-clue-calls."""


class ClueCallBudget:
    """Tracks uncached clue LLM calls across a run or round."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.used = 0

    def consume(self) -> None:
        if self.limit is not None and self.used >= self.limit:
            raise ClueCallBudgetExceeded(
                f"Clue call limit reached ({self.used}/{self.limit}). "
                "Stopping early to preserve quota; rerun with a higher --max-clue-calls to continue."
            )
        self.used += 1


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal stdlib .env loader; never overrides existing environment variables."""
    llm_client.load_dotenv(path)


def clue_contains_answer(clue: str, answer: str) -> bool:
    """True when answer appears in clue after stripping all non-letters."""
    cleaned_clue = re.sub(r"[^a-z]", "", clue.lower())
    cleaned_answer = re.sub(r"[^a-z]", "", answer.lower())
    return bool(cleaned_answer) and cleaned_answer in cleaned_clue


def _clean_single_sentence(raw: str) -> str:
    text = " ".join(raw.strip().split())
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        text = text[1:-1].strip()
    if text.startswith("'") and text.endswith("'") and len(text) >= 2:
        text = text[1:-1].strip()
    return text


def _build_messages(
    candidate: dict, article: dict, *, strict: bool = False
) -> list[dict[str, str]]:
    answer = candidate["answer"]
    title = str(article.get("title") or "")
    body = str(article.get("body") or "")[:1600]
    strict_note = (
        f" CRITICAL: your previous attempt leaked the answer '{answer}'. "
        "Do NOT include that word, its letters as a contiguous word, or any derivative."
        if strict
        else ""
    )
    system = (
        "You write factual crossword clues grounded strictly in a news article. "
        "Return exactly ONE concise sentence describing a concrete fact from the story "
        "that identifies the answer. Never write a dictionary definition. "
        "Never include the answer word itself (or any form containing it as a substring). "
        "Return only the clue sentence, with no quotes, labels, or explanations."
        + strict_note
    )
    user = (
        f"Answer: {answer}\n"
        f"Headline: {title}\n"
        f"Article: {body}\n\n"
        "Write one factual crossword clue grounded in this story."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _cache_path(
    cache_dir: Path,
    answer: str,
    article_url: str,
    provider: str,
    model: str,
) -> tuple[dict[str, str], Path]:
    key_obj = {
        "answer": answer.upper(),
        "article_url": article_url,
        "provider": provider,
        "model": model,
    }
    canonical = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return key_obj, cache_dir / f"{digest}.json"


def _legacy_groq_cache_path(cache_dir: Path, answer: str, article_url: str, model: str) -> Path:
    key_obj = {"answer": answer.upper(), "article_url": article_url, "model": model}
    canonical = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _is_retryable_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    if isinstance(status_code, int) and 500 <= status_code < 600:
        return True
    return type(exc).__name__ in ("RateLimitError", "InternalServerError")


def _invoke_with_retry(
    request_payload: dict[str, Any],
    llm: Any,
    budget: ClueCallBudget | None,
    *,
    provider: str = "groq",
) -> str:
    delay = INITIAL_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        if budget is not None:
            budget.consume()
        try:
            return llm_client.generate(provider, request_payload, client=llm)
        except ClueCallBudgetExceeded:
            raise
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt >= MAX_RETRY_ATTEMPTS:
                raise
            wait = min(delay, MAX_BACKOFF_SECONDS)
            print(
                f"LLM request retry {attempt}/{MAX_RETRY_ATTEMPTS} ({provider}) after {type(exc).__name__}; waiting {wait}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait)
            delay = min(delay * 2, MAX_BACKOFF_SECONDS)

    raise RuntimeError("Exhausted LLM retry attempts")


def write_clue(
    candidate: dict,
    article: dict,
    llm: Any = None,
    *,
    cache_dir: Path | str | None = None,
    provider: str | None = None,
    model: str | None = None,
    budget: ClueCallBudget | None = None,
) -> str:
    """Return one story-grounded clue cached by (answer, article_url, provider, model)."""
    resolved_provider, resolved_model = llm_client.resolve_provider_and_model(
        "clues", provider=provider, model=model
    )
    resolved_cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    answer = str(candidate["answer"])
    article_url = str(article.get("url") or candidate.get("article_url") or "")

    key_obj, path = _cache_path(
        resolved_cache, answer, article_url, resolved_provider, resolved_model
    )
    read_paths = [path]
    if resolved_provider == "groq":
        read_paths.append(
            _legacy_groq_cache_path(resolved_cache, answer, article_url, resolved_model)
        )
    for read_path in read_paths:
        if read_path.exists():
            cached = json.loads(read_path.read_text(encoding="utf-8"))
            cached_clue = _clean_single_sentence(str(cached.get("response") or ""))
            if cached_clue and not clue_contains_answer(cached_clue, answer):
                return cached_clue

    last_clue = ""
    for strict in (False, True):
        payload = {
            "model": resolved_model,
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "messages": _build_messages(candidate, article, strict=strict),
        }
        raw = _invoke_with_retry(payload, llm, budget, provider=resolved_provider)
        clue = _clean_single_sentence(raw)
        last_clue = clue
        if clue and not clue_contains_answer(clue, answer):
            atomic_write_text(
                path,
                json.dumps(
                    {"key": key_obj, "request": payload, "response": clue},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )
            return clue

    if not last_clue:
        raise ValueError(f"Empty clue returned for {answer!r}")
    raise ValueError(
        f"Could not produce a valid clue for {answer!r} without leaking the answer (got: {last_clue!r})"
    )
