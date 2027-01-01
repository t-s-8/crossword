"""Tests for Part B (optional outcomes validation) and Part C (self-improving creator)."""

from __future__ import annotations

import json
from pathlib import Path

import check_puzzle
import clues
import creator
import improvement_log


def _make_day_and_cands(words: list[str], date: str = "2026-12-30") -> tuple[list[dict], list[dict]]:
    day = [
        {
            "title": f"{w} headline",
            "url": f"https://example.com/{date}/{w.lower()}",
            "published_date": date,
            "source_feed": "https://feeds.example.com/feed",
            "topic": "sports",
            "body": f"Detailed report about {w} from the event.",
        }
        for w in words
    ]
    cands = [
        {
            "answer": w,
            "topic": "sports",
            "article_url": f"https://example.com/{date}/{w.lower()}",
            "article_title": f"{w} headline",
            "published_date": date,
            "in_headline": True,
            "paragraph_index": 0,
            "freq": 2,
            "length": len(w),
        }
        for w in words
    ]
    return day, cands


def test_check_puzzle_validates_outcomes_when_present_only() -> None:
    sample = json.loads(Path("sample_puzzle.json").read_text(encoding="utf-8"))
    # Existing file without outcomes still validates cleanly.
    assert check_puzzle.check(sample) == []

    bad = json.loads(json.dumps(sample))
    bad["plays"][0]["outcomes"] = [{"word": "1D", "result": "solved"}]  # missing 7 words
    errs = check_puzzle.check(bad)
    assert any("outcomes" in e for e in errs)


def test_creator_never_reuses_prior_answers(tmp_path: Path) -> None:
    reusable = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
    fresh = ["GOAL", "TEAM", "COACH", "RACE", "FILM", "STAGE", "VOTE", "SOLAR"]
    day, cands = _make_day_and_cands(reusable + fresh)
    history = [
        {
            "news_date": "2026-12-26",
            "clue_variant": "role_context",
            "words": [{"answer": w, "clue": "Old clue.", "outcomes": {"sports_fan": "solved"}} for w in reusable],
            "defective_answers": [],
            "banned_shapes": [],
        }
    ]
    counter = 0

    def fake_llm(_p: dict) -> str:
        nonlocal counter
        counter += 1
        return f"Fresh grounded detail #{counter} describing the story event."

    puzzle = creator.write_puzzle(
        "2026-12-30",
        day=day,
        candidates=cands,
        history=history,
        llm=fake_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    chosen = {w["answer"] for w in puzzle["words"]}
    assert chosen.isdisjoint(set(reusable))


def test_creator_bans_all_declined_clue_shapes_and_weights_variants(tmp_path: Path) -> None:
    declined_clue = "Vague opener referring to an item."
    declined_shape = clues.clue_shape(declined_clue)
    history = [
        {
            "news_date": "2026-12-26",
            "clue_variant": "role_context",
            "words": [
                {
                    "answer": "OLDWORD",
                    "clue": declined_clue,
                    "clue_variant": "role_context",
                    "outcomes": {
                        "sports_fan": "no_answer",
                        "entertainment_fan": "no_answer",
                        "current_affairs_fan": "no_answer",
                    },
                }
            ],
            "defective_answers": [],
            "banned_shapes": [],
        },
        {
            "news_date": "2026-12-27",
            "clue_variant": "fact_action",
            "words": [
                {
                    "answer": "WINWORD",
                    "clue": "Direct action that won the trophy.",
                    "clue_variant": "fact_action",
                    "outcomes": {
                        "sports_fan": "solved",
                        "entertainment_fan": "solved",
                        "current_affairs_fan": "solved",
                    },
                }
            ],
            "defective_answers": [],
            "banned_shapes": [],
        },
    ]
    plan = creator.analyze_history(history)
    assert declined_shape in plan["banned_shapes"]
    assert plan["selected_variant"] == "fact_action"
    # Relative weighting: best variant stays at 1.0 and strictly exceeds worse variant.
    assert plan["variant_weights"]["fact_action"] == 1.0
    assert plan["variant_weights"]["fact_action"] > plan["variant_weights"]["role_context"]
    assert plan["variant_weights"]["role_context"] > 0.05

    # write_clue rejects the banned clue shape on first attempt and retries.
    calls = 0

    def fake_llm(_p: dict) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return declined_clue
        return "Specific action reported during the championship final yesterday."

    got = clues.write_clue(
        {"answer": "TROPHY", "article_url": "https://example.com/t"},
        {"url": "https://example.com/t", "title": "Final", "body": "Championship final."},
        llm=fake_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
        variant="fact_action",
        banned_shapes=plan["banned_shapes"],
    )
    assert calls == 2
    assert clues.clue_shape(got) != declined_shape


def test_defective_answer_detected_and_excluded_and_log_generated(tmp_path: Path) -> None:
    body = (
        "Hidden camera footage reportedly shows feed being sprayed across a track "
        "at the 1,100-acre Ashcombe Estate, on the Wiltshire-Dorset border, in December."
    )
    clue = "Location of the 1,100-acre property under investigation for bird-flu feed violations."
    assert creator.is_guess_closer_to_clue("ASHCOMBE", "ESTATE", clue, body) is True
    assert creator.is_guess_closer_to_clue("ZZZZ", "ESTATE", clue, body) is False

    # Verify excluded when listed as defective in history.
    words = ["ESTATE", "GOAL", "TEAM", "COACH", "RACE", "FILM", "STAGE", "VOTE", "SOLAR"]
    day, cands = _make_day_and_cands(words)
    history = [
        {
            "news_date": "2026-12-26",
            "clue_variant": "role_context",
            "words": [],
            "defective_answers": [{"answer": "ESTATE", "reason": "ASHCOMBE closer"}],
            "banned_shapes": [],
        }
    ]
    counter = 0

    def fake_llm(_p: dict) -> str:
        nonlocal counter
        counter += 1
        return f"Event detail #{counter} anchored in the story."

    puzzle = creator.write_puzzle(
        "2026-12-30",
        day=day,
        candidates=cands,
        history=history,
        llm=fake_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    assert "ESTATE" not in {w["answer"] for w in puzzle["words"]}

    # Verify improvement_log.py generates markdown from feedback JSON.
    fb_dir = tmp_path / "feedback"
    fb_dir.mkdir()
    (fb_dir / "2026-12-26.json").write_text(
        json.dumps(
            {
                "news_date": "2026-12-26",
                "clue_variant": "role_context",
                "personas": {
                    "sports_fan": {"words_solved": 5},
                    "entertainment_fan": {"words_solved": 4},
                    "current_affairs_fan": {"words_solved": 3},
                },
                "words": [{"answer": "ESTATE"}],
                "defective_answers": [{"answer": "ESTATE", "reason": "ASHCOMBE closer"}],
                "banned_shapes": ["vague opener|short"],
                "changes_applied": ["Baseline round (no history); selected 'role_context'"],
            }
        ),
        encoding="utf-8",
    )
    out_md = improvement_log.generate_log(fb_dir, tmp_path / "improvement_log.md")
    text = out_md.read_text(encoding="utf-8")
    assert "| 2026-12-26 | `role_context` | 5/8 | 4/8 | 3/8 |" in text
    assert "`ESTATE`" in text
    assert "`vague opener|short`" in text
