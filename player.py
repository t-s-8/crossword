"""Real crossword player agent with strict redaction and per-persona knowledge boundaries."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import check_puzzle
import clues
import llm as llm_client
from news import atomic_write_text

PERSONAS = ("sports_fan", "entertainment_fan", "current_affairs_fan")
PERSONA_BEATS = {
    "sports_fan": "sports",
    "entertainment_fan": "entertainment",
    "current_affairs_fan": "current_affairs",
}
CACHE_DIR = Path("cache")
MAX_COMPLETION_TOKENS = 1024
_SINGLE_TOKEN_RE = re.compile(r"^[A-Z]+$")


def _word_cells(word: dict) -> list[tuple[int, int]]:
    dr, dc = (0, 1) if word["direction"] == "across" else (1, 0)
    r0, c0 = int(word["row"]) - 1, int(word["col"]) - 1
    length = len(word["answer"])
    return [(r0 + dr * i, c0 + dc * i) for i in range(length)]


def build_redacted_puzzle(puzzle: dict, solved_ids: set[str]) -> dict:
    """Build a puzzle view with all unsolved answers stripped.

    Only letters from words in `solved_ids` appear in `grid` and in each
    unsolved word's `pattern`. No `answer` field is ever included.
    """
    raw_grid = puzzle["grid"]
    size = len(raw_grid)
    word_spans = {w["id"]: _word_cells(w) for w in puzzle["words"]}
    solved_cells = {
        cell
        for wid in solved_ids
        if wid in word_spans
        for cell in word_spans[wid]
    }

    masked_grid: list[str] = []
    for r in range(size):
        row_chars = []
        for c in range(size):
            ch = raw_grid[r][c]
            if ch == "#":
                row_chars.append("#")
            elif (r, c) in solved_cells:
                row_chars.append(ch)
            else:
                row_chars.append(".")
        masked_grid.append("".join(row_chars))

    unsolved_words = []
    for w in puzzle["words"]:
        wid = w["id"]
        if wid in solved_ids:
            continue
        cells = word_spans[wid]
        pattern = "".join(
            masked_grid[r][c] if masked_grid[r][c] != "." else "_"
            for r, c in cells
        )
        unsolved_words.append(
            {
                "id": wid,
                "direction": w["direction"],
                "length": len(cells),
                "clue": w["clue"],
                "pattern": pattern,
            }
        )

    return {
        "puzzle_id": puzzle["puzzle_id"],
        "news_date": puzzle["news_date"],
        "grid": masked_grid,
        "words": unsolved_words,
    }


def build_context(puzzle: dict, persona: str, day: list[dict]) -> str:
    """Build the knowledge-bounded context block for a persona.

    Includes full article body only when the article's topic matches the
    persona's beat. Every other article cited by the puzzle receives title only.
    """
    if persona not in PERSONA_BEATS:
        raise ValueError(f"Unknown persona: {persona}")
    beat = PERSONA_BEATS[persona]
    articles_by_url = {str(a["url"]): a for a in day}

    blocks: list[str] = []
    seen_urls: set[str] = set()
    for w in puzzle["words"]:
        source = w.get("source") or {}
        url = str(source.get("url") or "")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        article = articles_by_url.get(url)
        topic = str(w.get("topic") or (article.get("topic") if article else "other"))
        title = str(
            (article.get("title") if article else None)
            or source.get("title")
            or ""
        )
        if topic == beat and article is not None:
            body = str(article.get("body") or "")
            blocks.append(f"[{topic}] TITLE: {title}\nBODY: {body}")
        else:
            blocks.append(f"[{topic}] TITLE: {title}")

    return "\n\n".join(blocks)


def _shared_letter_counts(puzzle: dict) -> dict[str, int]:
    spans = {w["id"]: set(_word_cells(w)) for w in puzzle["words"]}
    counts: dict[str, int] = {}
    for wid, cells in spans.items():
        counts[wid] = sum(
            1 for other_id, other_cells in spans.items() if other_id != wid and cells & other_cells
        )
    return counts


def _build_messages(
    persona: str,
    context: str,
    entry: dict,
) -> list[dict[str, str]]:
    system = (
        f"You are solving a 9x9 news crossword as {persona}. "
        "Use only the provided news briefing and the clue/pattern to answer. "
        "If you can determine the answer with reasonable confidence, reply with "
        "EXACTLY ONE uppercase A-Z word matching the pattern and length. "
        "If you cannot determine the answer, reply with literally NO_ANSWER. "
        "Never include punctuation, quotes, or explanations."
    )
    user = (
        f"News briefing:\n{context}\n\n"
        f"Clue: {entry['clue']}\n"
        f"Direction: {entry['direction']}\n"
        f"Length: {entry['length']}\n"
        f"Pattern: {entry['pattern']} (_ is unknown)\n\n"
        "Answer (single A-Z word or NO_ANSWER):"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _cache_path(
    cache_dir: Path,
    persona: str,
    clue: str,
    pattern: str,
    context_sha256: str,
    provider: str,
    model: str,
) -> tuple[dict[str, str], Path]:
    key_obj = {
        "kind": "player",
        "persona": persona,
        "clue": clue,
        "pattern": pattern,
        "context_sha256": context_sha256,
        "provider": provider,
        "model": model,
    }
    canonical = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return key_obj, cache_dir / f"{digest}.json"


def _parse_guess(raw: str) -> str | None:
    cleaned = raw.strip().strip('"\'`').rstrip(".").strip().upper()
    if cleaned == "NO_ANSWER":
        return None
    if _SINGLE_TOKEN_RE.fullmatch(cleaned):
        return cleaned
    return None


def _ask_player_cached(
    persona: str,
    entry: dict,
    context: str,
    context_sha256: str,
    provider: str,
    model: str,
    cache_dir: Path,
    llm: Any,
    budget: clues.ClueCallBudget | None,
) -> str:
    key_obj, path = _cache_path(
        cache_dir, persona, entry["clue"], entry["pattern"], context_sha256, provider, model
    )
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        return str(cached.get("response") or "")

    payload = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "messages": _build_messages(persona, context, entry),
    }
    raw = clues._invoke_with_retry(payload, llm, budget, provider=provider)
    atomic_write_text(
        path,
        json.dumps(
            {"key": key_obj, "request": payload, "response": raw},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    return raw


def play(
    puzzle: dict,
    persona: str,
    day: list[dict],
    *,
    llm: Any = None,
    cache_dir: Path | str | None = None,
    provider: str | None = None,
    model: str | None = None,
    budget: clues.ClueCallBudget | None = None,
) -> dict:
    """Play a puzzle as `persona` with strict redaction and knowledge boundaries."""
    if persona not in check_puzzle.LIMIT:
        raise ValueError(f"Unknown persona: {persona}")

    resolved_provider, resolved_model = llm_client.resolve_provider_and_model(
        "player", provider=provider, model=model
    )
    resolved_cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    limit = check_puzzle.LIMIT[persona]

    answers_by_id = {w["id"]: w["answer"] for w in puzzle["words"]}
    word_order = {w["id"]: idx for idx, w in enumerate(puzzle["words"])}
    shared_counts = _shared_letter_counts(puzzle)
    context = build_context(puzzle, persona, day)
    context_sha256 = hashlib.sha256(context.encode("utf-8")).hexdigest()

    solved_ids: set[str] = set()
    skipped_ids: set[str] = set()
    attempted_ids: set[str] = set()
    attempts: list[dict] = []
    streak = 0

    while streak < limit:
        redacted = build_redacted_puzzle(puzzle, solved_ids)
        attemptable = [
            entry
            for entry in redacted["words"]
            if entry["id"] not in skipped_ids and entry["id"] not in attempted_ids
        ]
        if not attemptable:
            break

        attemptable.sort(
            key=lambda e: (
                -sum(1 for ch in e["pattern"] if ch != "_"),
                shared_counts[e["id"]],
                word_order[e["id"]],
            )
        )
        entry = attemptable[0]
        raw = _ask_player_cached(
            persona,
            entry,
            context,
            context_sha256,
            resolved_provider,
            resolved_model,
            resolved_cache,
            llm,
            budget,
        )
        guess = _parse_guess(raw)
        if guess is None:
            skipped_ids.add(entry["id"])
            continue

        attempted_ids.add(entry["id"])
        attempts.append({"word": entry["id"], "guess": guess})
        if guess == answers_by_id[entry["id"]]:
            solved_ids.add(entry["id"])
            streak = 0
        else:
            streak += 1

    return {
        "persona": persona,
        "attempts": attempts,
        "gave_up": streak >= limit,
        "words_solved": len(solved_ids),
    }
