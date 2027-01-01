"""Build real daily crossword puzzles from fetched news and candidates."""

from __future__ import annotations

from datetime import date as date_cls
from pathlib import Path
from typing import Any

import check_puzzle
import clues
import grid

MAX_GRID_ATTEMPTS = 20
WORDS_NEEDED = check_puzzle.WORDS
GRID_MIN_LEN = 4
GRID_MAX_LEN = check_puzzle.SIZE


def _select_initial_pool(eligible: list[dict]) -> list[dict]:
    """Order eligible candidates preferring topic variety and strong salience."""
    by_topic: dict[str, list[dict]] = {}
    for cand in eligible:
        by_topic.setdefault(cand["topic"], []).append(cand)

    # Round-robin across topics so the first 8 cover multiple beats when available.
    ordered: list[dict] = []
    topic_order = ("sports", "entertainment", "current_affairs", "other")
    idx = 0
    while True:
        added = False
        for topic in topic_order:
            bucket = by_topic.get(topic)
            if bucket and idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def _weakest_index(chosen: list[dict], pool_rank: dict[str, int]) -> int:
    """Pick the weakest slot to drop when a grid fails to pack."""
    # Drop longest words first (hardest to pack in 9x9), breaking ties by lowest rank.
    return max(
        range(len(chosen)),
        key=lambda i: (chosen[i]["length"] > 7, chosen[i]["length"], pool_rank[chosen[i]["answer"]]),
    )


def write_puzzle(
    date: str,
    day: list[dict],
    candidates: list[dict],
    *,
    llm: Any = None,
    puzzle_id: str | None = None,
    cache_dir: Path | str | None = None,
    model: str | None = None,
    budget: clues.ClueCallBudget | None = None,
    max_attempts: int = MAX_GRID_ATTEMPTS,
) -> dict:
    """Select 8 candidates, build a valid 9x9 grid, write grounded clues, and check."""
    date_cls.fromisoformat(date)
    articles_by_url = {str(a["url"]): a for a in day}

    eligible = [
        c
        for c in candidates
        if GRID_MIN_LEN <= int(c["length"]) <= GRID_MAX_LEN
        and int(c["paragraph_index"]) >= 0
        and str(c["article_url"]) in articles_by_url
        and str(c["published_date"]) == date
    ]
    if len(eligible) < WORDS_NEEDED:
        raise ValueError(
            f"Need at least {WORDS_NEEDED} grid-eligible candidates for {date}, found {len(eligible)}"
        )

    ordered = _select_initial_pool(eligible)
    pool_rank = {c["answer"]: i for i, c in enumerate(ordered)}
    chosen = ordered[:WORDS_NEEDED]
    cursor = WORDS_NEEDED

    last_error = "no attempts executed"
    for attempt in range(1, max_attempts + 1):
        answers = [c["answer"] for c in chosen]
        placement = grid.build_grid(answers)
        if placement is None:
            last_error = f"build_grid failed on attempt {attempt}: {answers}"
            if cursor >= len(ordered):
                break
            drop_idx = _weakest_index(chosen, pool_rank)
            chosen[drop_idx] = ordered[cursor]
            cursor += 1
            continue

        cand_by_answer = {c["answer"]: c for c in chosen}
        words = []
        clue_failed_answer: str | None = None
        for w in placement["words"]:
            ans = w["answer"]
            cand = cand_by_answer[ans]
            article = articles_by_url[cand["article_url"]]
            try:
                clue = clues.write_clue(
                    cand,
                    article,
                    llm=llm,
                    cache_dir=cache_dir,
                    model=model,
                    budget=budget,
                )
            except ValueError as exc:
                last_error = str(exc)
                clue_failed_answer = ans
                break

            words.append(
                {
                    **w,
                    "clue": clue,
                    "topic": cand["topic"],
                    "source": {
                        "title": article["title"],
                        "url": article["url"],
                        "published_date": article["published_date"],
                    },
                }
            )

        if clue_failed_answer is not None:
            if cursor >= len(ordered):
                break
            drop_idx = next(
                i for i, c in enumerate(chosen) if c["answer"] == clue_failed_answer
            )
            chosen[drop_idx] = ordered[cursor]
            cursor += 1
            continue

        puzzle = {
            "puzzle_id": puzzle_id or f"day-{date}",
            "news_date": date,
            "grid": placement["grid"],
            "words": words,
            "plays": [],
        }
        non_play_errors = [
            err for err in check_puzzle.check(puzzle) if err != "need one play per persona"
        ]
        if non_play_errors:
            raise ValueError(
                f"Generated puzzle for {date} failed checker: {non_play_errors}"
            )
        return puzzle

    raise RuntimeError(
        f"Could not build a valid puzzle for {date} after {max_attempts} attempts: {last_error}"
    )
