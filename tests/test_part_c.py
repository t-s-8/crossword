"""Tests for Part B (optional outcomes validation) and Parts C/F (self-improving creator)."""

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
    assert check_puzzle.check(sample) == []

    bad = json.loads(json.dumps(sample))
    bad["plays"][0]["outcomes"] = [{"word": "1D", "result": "solved"}]
    errs = check_puzzle.check(bad)
    assert any("outcomes" in e for e in errs)


def test_creator_never_reuses_prior_answers(tmp_path: Path) -> None:
    reusable = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
    fresh = ["GOAL", "TEAM", "COACH", "RACE", "FILM", "STAGE", "VOTE", "SOLAR"]
    day, cands = _make_day_and_cands(reusable + fresh)
    history = [
        {
            "news_date": "2026-12-26",
            "clue_variant": "fact_action",
            "words": [{"answer": w, "clue": "Old clue.", "outcomes": {"sports_fan": "solved"}} for w in reusable],
            "clue_defects": [],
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


def test_forced_exploration_tries_all_three_before_exploiting(tmp_path: Path) -> None:
    declined_clue = "Vague opener referring to an item."
    declined_shape = clues.clue_shape(declined_clue)

    p0 = creator.analyze_history([])
    assert p0["selection_mode"] == "explore"
    assert p0["selected_variant"] == "fact_action"

    h1 = [
        {
            "news_date": "2026-12-26",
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
            "clue_defects": [],
            "banned_shapes": [],
        }
    ]
    p1 = creator.analyze_history(h1)
    assert p1["selection_mode"] == "explore"
    assert p1["selected_variant"] == "role_context"

    h2 = h1 + [
        {
            "news_date": "2026-12-27",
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
            "clue_defects": [],
            "banned_shapes": [],
        }
    ]
    p2 = creator.analyze_history(h2)
    assert p2["selection_mode"] == "explore"
    assert p2["selected_variant"] == "number_detail"
    assert declined_shape in p2["banned_shapes"]

    h3 = h2 + [
        {
            "news_date": "2026-12-28",
            "clue_variant": "number_detail",
            "words": [
                {
                    "answer": "MIDWORD",
                    "clue": "Figure cited in the second quarter report.",
                    "clue_variant": "number_detail",
                    "outcomes": {
                        "sports_fan": "solved",
                        "entertainment_fan": "wrong",
                        "current_affairs_fan": "wrong",
                    },
                }
            ],
            "clue_defects": [],
            "banned_shapes": [],
        }
    ]
    p3 = creator.analyze_history(h3)
    assert p3["selection_mode"] == "exploit"
    assert p3["selected_variant"] == "fact_action"
    assert p3["variant_weights"]["fact_action"] == 1.0
    assert p3["variant_weights"]["fact_action"] > p3["variant_weights"]["role_context"] > 0.05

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
        banned_shapes=p3["banned_shapes"],
    )
    assert calls == 2
    assert clues.clue_shape(got) != declined_shape


def test_clue_defect_keeps_answer_in_pool_and_logs_word_clue_guess(tmp_path: Path) -> None:
    body = (
        "Hidden camera footage reportedly shows feed being sprayed across a track "
        "at the 1,100-acre Ashcombe Estate, on the Wiltshire-Dorset border, in December."
    )
    clue = "Location of the 1,100-acre property under investigation for bird-flu feed violations."
    assert creator.is_guess_closer_to_clue("ASHCOMBE", "ESTATE", clue, body) is True
    assert creator.is_guess_closer_to_clue("ZZZZ", "ESTATE", clue, body) is False

    # Answer flagged with a clue defect stays in the candidate pool (not excluded).
    words = ["ESTATE", "GOAL", "TEAM", "COACH", "RACE", "FILM", "STAGE", "VOTE"]
    day, cands = _make_day_and_cands(words)
    history = [
        {
            "news_date": "2026-12-26",
            "clue_variant": "fact_action",
            "words": [],
            "clue_defects": [
                {"word": "ESTATE", "clue": clue, "guess": "ASHCOMBE", "reason": "closer"}
            ],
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
    assert "ESTATE" in {w["answer"] for w in puzzle["words"]}

    fb_dir = tmp_path / "feedback"
    fb_dir.mkdir()
    (fb_dir / "2026-12-26.json").write_text(
        json.dumps(
            {
                "news_date": "2026-12-26",
                "clue_variant": "fact_action",
                "selection_mode": "explore",
                "personas": {
                    "sports_fan": {"words_solved": 5},
                    "entertainment_fan": {"words_solved": 4},
                    "current_affairs_fan": {"words_solved": 3},
                },
                "words": [{"answer": "ESTATE", "outcomes": {"sports_fan": "wrong"}}],
                "clue_defects": [
                    {"word": "ESTATE", "clue": clue, "guess": "ASHCOMBE", "reason": "closer"}
                ],
                "banned_shapes": ["location of|mid"],
                "changes_applied": ["Baseline"],
            }
        ),
        encoding="utf-8",
    )
    out_md = improvement_log.generate_log(fb_dir, tmp_path / "improvement_log.md")
    text = out_md.read_text(encoding="utf-8")
    assert "| 2026-12-26 | `fact_action` | explore | 5/8 | 4/8 | 3/8 |" in text
    assert "`ESTATE`" in text and "`ASHCOMBE`" in text
    assert "Variant exploration summary" in text
