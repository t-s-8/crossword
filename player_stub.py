"""Stub player that submits empty guesses until each persona's miss limit."""

from __future__ import annotations

import check_puzzle

PERSONAS = ("sports_fan", "entertainment_fan", "current_affairs_fan")


def play(puzzle: dict, persona: str) -> dict:
    """Return a valid play dict for a persona submitting empty guesses."""
    if persona not in check_puzzle.LIMIT:
        raise ValueError(f"Unknown persona: {persona}")

    limit = check_puzzle.LIMIT[persona]
    attempts = []
    misses = 0
    for word in puzzle["words"]:
        if misses >= limit:
            break
        attempts.append({"word": word["id"], "guess": ""})
        misses += 1

    return {
        "persona": persona,
        "attempts": attempts,
        "gave_up": misses >= limit,
        "words_solved": 0,
    }
