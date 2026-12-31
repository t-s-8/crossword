"""Stub puzzle creator using a small built-in seed list."""

from __future__ import annotations

import re
from datetime import date as date_cls

import grid
import player_stub

SEED_WORDS: list[tuple[str, str]] = [
    ("WICKET", "sports"),
    ("MEDAL", "sports"),
    ("GOAL", "sports"),
    ("TEAM", "sports"),
    ("COACH", "sports"),
    ("RACE", "sports"),
    ("TRAILER", "entertainment"),
    ("ALBUM", "entertainment"),
    ("ACTOR", "entertainment"),
    ("SINGER", "entertainment"),
    ("FILM", "entertainment"),
    ("STAGE", "entertainment"),
    ("BUDGET", "current_affairs"),
    ("MERGER", "current_affairs"),
    ("SENATE", "current_affairs"),
    ("VOTE", "current_affairs"),
    ("RATE", "current_affairs"),
    ("PLAN", "current_affairs"),
    ("ROBOT", "other"),
    ("DATA", "other"),
    ("CHIP", "other"),
    ("GRID", "other"),
    ("SOLAR", "other"),
    ("PORT", "other"),
]

TOPIC_BY_WORD: dict[str, str] = dict(SEED_WORDS)

SEED_SETS: list[list[str]] = [
    ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"],
    ["COACH", "SENATE", "STAGE", "SOLAR", "TEAM", "VOTE", "ROBOT", "FILM"],
    ["TRAILER", "GOAL", "CHIP", "RATE", "PLAN", "DATA", "GRID", "PORT"],
    ["MERGER", "ACTOR", "RACE", "BUDGET", "FILM", "TEAM", "SOLAR", "DATA"],
    ["SINGER", "MEDAL", "WICKET", "PLAN", "VOTE", "PORT", "STAGE", "ROBOT"],
]


def _safe_placeholder_clue(answer: str, index: int) -> str:
    clue = f"Placeholder prompt #{index} for daily edition."
    if answer.lower() in re.sub(r"[^a-z]", "", clue.lower()):
        return f"Daily prompt #{index}."
    return clue


def write_puzzle(
    date: str,
    answers: list[str] | None = None,
    puzzle_id: str | None = None,
) -> dict:
    """Build a valid puzzle dict using built-in seed words and placeholders."""
    date_cls.fromisoformat(date)
    chosen = list(answers) if answers is not None else list(SEED_SETS[0])
    placement = grid.build_grid(chosen)
    if placement is None:
        raise RuntimeError(f"Could not build a valid grid for answers: {chosen}")

    words = []
    for idx, w in enumerate(placement["words"], start=1):
        ans = w["answer"]
        topic = TOPIC_BY_WORD.get(ans, "other")
        words.append(
            {
                **w,
                "clue": _safe_placeholder_clue(ans, idx),
                "topic": topic,
                "source": {
                    "title": f"Placeholder story {idx} ({date})",
                    "url": f"https://example.com/stub/{date}/{w['id'].lower()}",
                    "published_date": date,
                },
            }
        )

    puzzle = {
        "puzzle_id": puzzle_id or f"stub-{date}",
        "news_date": date,
        "grid": placement["grid"],
        "words": words,
        "plays": [],
    }
    puzzle["plays"] = [
        player_stub.play(puzzle, persona) for persona in player_stub.PERSONAS
    ]
    return puzzle
