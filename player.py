"""Crossword player agent with redacted titles, beat-scoped bodies, and cross-beat answer redaction."""

from __future__ import annotations

import hashlib
import json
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
PROMPT_VERSION = "v4"
MAX_FORMAT_RETRIES = 2
MAX_DECLINES_PER_PLAY = 2
_SINGLE_TOKEN_RE = re.compile(r"^[A-Z]+$")


def _word_cells(word: dict) -> list[tuple[int, int]]:
    dr, dc = (0, 1) if word["direction"] == "across" else (1, 0)
    r0, c0 = int(word["row"]) - 1, int(word["col"]) - 1
    length = len(word["answer"])
    return [(r0 + dr * i, c0 + dc * i) for i in range(length)]


def _inflection_pattern(answer: str) -> re.Pattern[str]:
    word = answer.strip().upper()
    escaped = re.escape(word)
    stems = [escaped]
    if word.endswith("Y") and len(word) >= 4:
        stems.append(re.escape(word[:-1]) + r"(?:IES|IED|IER|IEST|IAN|IANS|IC|ICAL)")
    if word.endswith("E") and len(word) >= 4:
        stems.append(re.escape(word[:-1]) + r"(?:ING|ED|ER|ERS|ES|ATION|ATIONS)")
    joined = "|".join(stems)
    return re.compile(
        rf"\b(?:{joined})(?:S|ES|ED|D|ING|ER|ERS|OR|ORS|Y|IES|IC|ICAL|IAN|IANS|LY|'S)?\b",
        re.IGNORECASE,
    )


def redact_text(text: str, answers: list[str]) -> str:
    """Redact answer tokens and obvious inflected forms from text."""
    redacted = text
    for ans in sorted(set(answers), key=len, reverse=True):
        if not ans:
            continue
        redacted = _inflection_pattern(ans).sub("[REDACTED]", redacted)
    return redacted


def redact_title(title: str, answers: list[str]) -> str:
    """Redact answer tokens and obvious inflected forms from a title."""
    return redact_text(title, answers)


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
    """Build the per-persona briefing.

    Titles are redacted for every article cited by the puzzle. Full bodies are
    included only for articles matching the persona's beat, with any answers
    belonging to other beats redacted from those bodies (own-beat answers remain
    unredacted inside own-beat bodies).
    """
    if persona not in PERSONA_BEATS:
        raise ValueError(f"Unknown persona: {persona}")
    beat = PERSONA_BEATS[persona]
    articles_by_url = {str(a["url"]): a for a in day}
    all_answers = [str(w["answer"]) for w in puzzle["words"]]
    cross_beat_answers = [
        str(w["answer"])
        for w in puzzle["words"]
        if str(w.get("topic") or "other") != beat
    ]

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
        raw_title = str(
            (article.get("title") if article else None)
            or source.get("title")
            or ""
        )
        safe_title = redact_title(raw_title, all_answers)
        if topic == beat and article is not None:
            raw_body = str(article.get("body") or "")
            safe_body = redact_text(raw_body, cross_beat_answers)
            blocks.append(f"[{topic}] TITLE: {safe_title}\nBODY: {safe_body}")
        else:
            blocks.append(f"[{topic}] TITLE: {safe_title}")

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
    *,
    must_guess: bool = False,
    format_feedback: str = "",
) -> list[dict[str, str]]:
    feedback_note = f"\nCorrection required: {format_feedback}\n" if format_feedback else ""
    briefing = context if context else "(No articles available for today's puzzle.)"
    if must_guess:
        rule_line = (
            "You have used your 2 allowed declines for this puzzle. "
            "You MUST reply with your best single uppercase A-Z word matching the exact pattern and length. "
            "Do NOT reply NO_ANSWER."
        )
        prompt_tail = "Answer (single A-Z word matching pattern):"
    else:
        rule_line = (
            "If you can determine the answer with reasonable confidence, reply with "
            "EXACTLY ONE uppercase A-Z word matching the pattern and length. "
            "If you cannot determine the answer, reply with literally NO_ANSWER."
        )
        prompt_tail = "Answer (single A-Z word or NO_ANSWER):"
    system = (
        f"You are solving a 9x9 news crossword as {persona}. "
        "Use only the provided news briefing and the clue/pattern to answer. "
        f"{rule_line} "
        "Never include punctuation, quotes, or explanations."
    )
    user = (
        f"News briefing:\n{briefing}\n\n"
        f"Clue: {entry['clue']}\n"
        f"Direction: {entry['direction']}\n"
        f"Length: {entry['length']}\n"
        f"Pattern: {entry['pattern']} (_ is unknown)"
        f"{feedback_note}\n\n"
        f"{prompt_tail}"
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
    retry_idx: int,
    must_guess: bool,
) -> tuple[dict[str, Any], Path]:
    key_obj: dict[str, Any] = {
        "kind": "player",
        "prompt_version": PROMPT_VERSION,
        "persona": persona,
        "clue": clue,
        "pattern": pattern,
        "context_sha256": context_sha256,
        "provider": provider,
        "model": model,
        "retry": retry_idx,
        "must_guess": must_guess,
    }
    canonical = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return key_obj, cache_dir / f"{digest}.json"


def _parse_guess(raw: str, pattern: str) -> tuple[str, str | None]:
    """Validate response against pattern length and fixed letters.

    Returns ("guess", WORD), ("no_answer", None), or ("invalid", None).
    """
    cleaned = raw.strip().strip('"\'`').rstrip(".").strip().upper()
    if cleaned == "NO_ANSWER":
        return "no_answer", None
    if not _SINGLE_TOKEN_RE.fullmatch(cleaned):
        return "invalid", None
    if len(cleaned) != len(pattern):
        return "invalid", None
    for g_ch, p_ch in zip(cleaned, pattern):
        if p_ch != "_" and g_ch != p_ch:
            return "invalid", None
    return "guess", cleaned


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
    *,
    retry_idx: int = 0,
    must_guess: bool = False,
    format_feedback: str = "",
) -> str:
    key_obj, path = _cache_path(
        cache_dir,
        persona,
        entry["clue"],
        entry["pattern"],
        context_sha256,
        provider,
        model,
        retry_idx,
        must_guess,
    )
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        return str(cached.get("response") or "")

    payload = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "messages": _build_messages(
            persona,
            context,
            entry,
            must_guess=must_guess,
            format_feedback=format_feedback,
        ),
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


def _ask_valid_response(
    persona: str,
    entry: dict,
    context: str,
    context_sha256: str,
    provider: str,
    model: str,
    cache_dir: Path,
    llm: Any,
    budget: clues.ClueCallBudget | None,
    *,
    must_guess: bool = False,
) -> tuple[str, str | None]:
    pattern = entry["pattern"]
    feedback = ""
    for fmt_try in range(MAX_FORMAT_RETRIES + 1):
        raw = _ask_player_cached(
            persona,
            entry,
            context,
            context_sha256,
            provider,
            model,
            cache_dir,
            llm,
            budget,
            retry_idx=fmt_try,
            must_guess=must_guess,
            format_feedback=feedback,
        )
        kind, value = _parse_guess(raw, pattern)
        if kind == "guess":
            return kind, value
        if kind == "no_answer" and not must_guess:
            return kind, value
        if kind == "no_answer" and must_guess:
            feedback = (
                f"Declines are capped at {MAX_DECLINES_PER_PLAY} per play and you have used them all. "
                f"Reply with ONE uppercase A-Z word matching length {len(pattern)} and pattern {pattern}."
            )
        else:
            feedback = (
                f"Your previous reply {raw.strip()!r} did not match length {len(pattern)} "
                f"and pattern {pattern}. Reply with ONE uppercase A-Z word matching {pattern}"
                + ("." if must_guess else " or literally NO_ANSWER.")
            )
    return "no_answer", None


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
    """Play a puzzle as `persona` with strict redaction, beat boundaries, and outcomes."""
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
    wrong_ids: set[str] = set()
    skipped_ids: set[str] = set()
    no_answer_counts: dict[str, int] = {}
    total_declines = 0
    attempts: list[dict] = []
    streak = 0

    while streak < limit:
        redacted = build_redacted_puzzle(puzzle, solved_ids)
        attemptable = [
            entry
            for entry in redacted["words"]
            if entry["id"] not in skipped_ids and entry["id"] not in wrong_ids
        ]
        if not attemptable:
            break

        # Most filled crossings first, then MOST-crossed word, then fresh before retried, then word order.
        attemptable.sort(
            key=lambda e: (
                -sum(1 for ch in e["pattern"] if ch != "_"),
                -shared_counts[e["id"]],
                no_answer_counts.get(e["id"], 0),
                word_order[e["id"]],
            )
        )
        entry = attemptable[0]
        wid = entry["id"]
        must_guess = total_declines >= MAX_DECLINES_PER_PLAY
        kind, guess = _ask_valid_response(
            persona,
            entry,
            context,
            context_sha256,
            resolved_provider,
            resolved_model,
            resolved_cache,
            llm,
            budget,
            must_guess=must_guess,
        )

        if kind == "no_answer" or guess is None:
            # Decline costs the streak (empty guess recorded for checker consistency),
            # capped at MAX_DECLINES_PER_PLAY per play, with one retry allowed per word.
            attempts.append({"word": wid, "guess": ""})
            streak += 1
            total_declines += 1
            count = no_answer_counts.get(wid, 0) + 1
            no_answer_counts[wid] = count
            if count >= 2:
                skipped_ids.add(wid)
            continue

        attempts.append({"word": wid, "guess": guess})
        if guess == answers_by_id[wid]:
            solved_ids.add(wid)
            streak = 0
        else:
            wrong_ids.add(wid)
            streak += 1

    outcomes = []
    for w in puzzle["words"]:
        wid = w["id"]
        if wid in solved_ids:
            result = "solved"
        elif wid in wrong_ids:
            result = "wrong"
        else:
            result = "no_answer"
        outcomes.append({"word": wid, "result": result})

    return {
        "persona": persona,
        "provider": resolved_provider,
        "model": resolved_model,
        "attempts": attempts,
        "gave_up": streak >= limit,
        "words_solved": len(solved_ids),
        "outcomes": outcomes,
    }
