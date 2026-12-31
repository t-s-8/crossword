"""Generate and cache grounded single-sentence crossword clues via Groq."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

CACHE_DIR = Path("cache")
DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_COMPLETION_TOKENS = 1024
MAX_RATE_LIMIT_RETRIES = 4


def _load_dotenv(path: Path = Path(".env")) -> None:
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


def _build_messages(candidate: dict, article: dict, *, strict: bool = False) -> list[dict[str, str]]:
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


def _call_llm_cached(
    request_payload: dict[str, Any],
    llm: Any,
    cache_dir: Path,
) -> str:
    canonical = json.dumps(request_payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{digest}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return str(cached["response"])

    if callable(llm):
        text = str(llm(request_payload))
    else:
        client = llm
        if client is None:
            _load_dotenv()
            api_key = os.environ.get("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to .env or your environment before generating clues."
                )
            import groq

            client = groq.Groq(api_key=api_key)

        text = ""
        for attempt in range(MAX_RATE_LIMIT_RETRIES):
            try:
                completion = client.chat.completions.create(
                    messages=request_payload["messages"],
                    model=request_payload["model"],
                    temperature=request_payload["temperature"],
                    max_completion_tokens=request_payload["max_completion_tokens"],
                )
                text = str(completion.choices[0].message.content or "")
                break
            except Exception as exc:
                if type(exc).__name__ == "RateLimitError" and attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {"request": request_payload, "response": text},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return text


def write_clue(
    candidate: dict,
    article: dict,
    llm: Any = None,
    *,
    cache_dir: Path | str | None = None,
    model: str | None = None,
) -> str:
    """Return one story-grounded clue that never contains the answer."""
    _load_dotenv()
    resolved_model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
    resolved_cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    answer = str(candidate["answer"])

    last_clue = ""
    for strict in (False, True):
        payload = {
            "model": resolved_model,
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "messages": _build_messages(candidate, article, strict=strict),
        }
        raw = _call_llm_cached(payload, llm, resolved_cache)
        clue = _clean_single_sentence(raw)
        last_clue = clue
        if clue and not clue_contains_answer(clue, answer):
            return clue

    if not last_clue:
        raise ValueError(f"Empty clue returned for {answer!r}")
    raise ValueError(
        f"Could not produce a valid clue for {answer!r} without leaking the answer (got: {last_clue!r})"
    )
