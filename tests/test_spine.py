"""Tests for the crossword engine spine."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

import check_puzzle
import creator_stub
import grid
import player_stub


def _wrap_for_check(placement: dict, news_date: str = "2026-12-31") -> dict:
    words = [
        {
            **w,
            "clue": f"Entry #{i} note.",
            "topic": creator_stub.TOPIC_BY_WORD.get(w["answer"], "other"),
            "source": {
                "title": f"Story #{i}",
                "url": f"https://example.com/{news_date}/{w['id'].lower()}",
                "published_date": news_date,
            },
        }
        for i, w in enumerate(placement["words"], start=1)
    ]
    puzzle = {
        "puzzle_id": "test-grid",
        "news_date": news_date,
        "grid": placement["grid"],
        "words": words,
        "plays": [],
    }
    puzzle["plays"] = [player_stub.play(puzzle, p) for p in player_stub.PERSONAS]
    return puzzle


def test_sample_puzzle_passes_checker() -> None:
    sample = json.loads(Path("sample_puzzle.json").read_text(encoding="utf-8"))
    assert check_puzzle.check(sample) == []


def test_twenty_random_seed_sets_pass_checker() -> None:
    rng = random.Random(42)
    all_words = [word for word, _ in creator_stub.SEED_WORDS]
    for trial in range(20):
        chosen = rng.sample(all_words, 8)
        placement = grid.build_grid(chosen)
        assert placement is not None, f"trial {trial} failed for {chosen}"
        assert len(placement["grid"]) == 9
        assert all(len(row) == 9 for row in placement["grid"])
        assert sorted(w["answer"] for w in placement["words"]) == sorted(chosen)
        assert check_puzzle.check(_wrap_for_check(placement)) == []


def test_build_grid_rejects_invalid_inputs() -> None:
    assert grid.build_grid([]) is None
    assert grid.build_grid(["ALPHA", "ALPHA", "BETAS", "GAMMA", "DELTA", "OMEGA", "SIGMA", "THETA"]) is None
    assert grid.build_grid(["AB", "ALPHA", "BETAS", "GAMMA", "DELTA", "OMEGA", "SIGMA", "THETA"]) is None
    assert grid.build_grid(["ABCDEFGHIJ", "ALPHA", "BETAS", "GAMMA", "DELTA", "OMEGA", "SIGMA", "THETA"]) is None
    assert grid.build_grid(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]) is None


def test_creator_stub_produces_valid_puzzle() -> None:
    puzzle = creator_stub.write_puzzle("2026-12-30")
    assert check_puzzle.check(puzzle) == []
    assert puzzle["news_date"] == "2026-12-30"
    assert len(puzzle["words"]) == 8
    for w in puzzle["words"]:
        assert w["answer"].lower() not in re.sub(r"[^a-z]", "", w["clue"].lower())
        assert w["topic"] in check_puzzle.TOPICS
        assert w["source"]["url"].startswith("http")
        assert w["source"]["published_date"] == puzzle["news_date"]


def test_player_stub_hits_exact_miss_limits() -> None:
    puzzle = creator_stub.write_puzzle("2026-12-30")
    word_ids = [w["id"] for w in puzzle["words"]]
    assert [p["persona"] for p in puzzle["plays"]] == list(player_stub.PERSONAS)
    for persona, limit in check_puzzle.LIMIT.items():
        play = player_stub.play(puzzle, persona)
        assert play["persona"] == persona
        assert play["attempts"] == [{"word": wid, "guess": ""} for wid in word_ids[:limit]]
        assert play["gave_up"] is True
        assert play["words_solved"] == 0
    with pytest.raises(ValueError):
        player_stub.play(puzzle, "unknown_persona")


def test_round_puzzles_pass_checker() -> None:
    paths = sorted(Path("puzzles").glob("*.json"))
    assert len(paths) == 5
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem == data["news_date"]
        assert check_puzzle.check(data) == [], f"{path} failed checker"
