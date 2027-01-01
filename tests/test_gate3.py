"""Tests for Gate 3 & Part A/B: redaction, title leak fix, selection, NO_ANSWER, parsing, outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import check_puzzle
import clues
import llm as llm_client
import player


def _sample_and_day() -> tuple[dict, list[dict]]:
    puzzle = json.loads(Path("sample_puzzle.json").read_text(encoding="utf-8"))
    day = []
    seen = set()
    for w in puzzle["words"]:
        url = w["source"]["url"]
        if url in seen:
            continue
        seen.add(url)
        day.append(
            {
                "title": f"{w['answer'].title()}s and {w['source']['title']}",
                "url": url,
                "published_date": w["source"]["published_date"],
                "source_feed": "https://feeds.example.com/test",
                "topic": w["topic"],
                "body": f"SECRET_BODY_{w['topic'].upper()}_{w['answer']} full article text.",
            }
        )
    return puzzle, day


def test_knowledge_boundary_redacts_cross_beat_body_answers_and_all_titles() -> None:
    puzzle, day = _sample_and_day()
    # Inject a cross-beat answer ("ALBUM", entertainment) into a sports body.
    sports_art = next(a for a in day if a["topic"] == "sports")
    sports_art["body"] += " Mentions ALBUM in passing."
    for persona, beat in player.PERSONA_BEATS.items():
        ctx = player.build_context(puzzle, persona, day)
        for article in day:
            assert "[REDACTED]" in ctx
            if article["topic"] == beat:
                if beat == "sports":
                    assert "Mentions [REDACTED] in passing." in ctx
                    assert "ALBUM" not in ctx
                else:
                    assert article["body"] in ctx
            else:
                assert article["body"] not in ctx
                assert f"SECRET_BODY_{article['topic'].upper()}" not in ctx
                assert f"[{article['topic']}] TITLE:" in ctx
                assert article["title"] not in ctx


def test_redact_title_removes_answer_and_inflections() -> None:
    assert "[REDACTED]" in player.redact_title("German voice actors protest", ["GERMAN"])
    assert "German" not in player.redact_title("German voice actors protest", ["GERMAN"])
    assert "historical" not in player.redact_title("A historical moment", ["HISTORY"]).lower()
    assert "estates" not in player.redact_title("Shooting estates inspected", ["ESTATE"]).lower()


def test_redacted_view_never_exposes_answers() -> None:
    puzzle, _day = _sample_and_day()
    redacted_empty = player.build_redacted_puzzle(puzzle, set())
    for entry in redacted_empty["words"]:
        assert "answer" not in entry
        assert set(entry.keys()) == {"id", "direction", "length", "clue", "pattern"}
        assert set(entry["pattern"]) == {"_"}
    assert not any("A" <= ch <= "Z" for row in redacted_empty["grid"] for ch in row)

    redacted_after = player.build_redacted_puzzle(puzzle, {"3A"})
    assert all("answer" not in entry for entry in redacted_after["words"])
    by_id = {e["id"]: e for e in redacted_after["words"]}
    assert "3A" not in by_id
    assert by_id["1D"]["pattern"] == "__A____"
    assert by_id["4D"]["pattern"] == "B_____"
    assert by_id["5D"]["pattern"] == "M____"
    assert by_id["2D"]["pattern"] == "______"


def test_selection_rule_picks_most_crossed_word_first(tmp_path: Path) -> None:
    puzzle, day = _sample_and_day()
    shared = player._shared_letter_counts(puzzle)
    max_cross = max(shared.values())
    most_crossed_ids = [w["id"] for w in puzzle["words"] if shared[w["id"]] == max_cross]
    seen_must_guess: list[bool] = []

    def always_decline(payload: dict) -> str:
        prompt = payload["messages"][0]["content"]
        seen_must_guess.append("MUST reply with your best single uppercase" in prompt)
        return "NO_ANSWER"

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=always_decline,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    # First picked word must be the MOST-crossed word (3A "ALBUM", 3 crossings in sample_puzzle.json).
    assert res["attempts"][0]["word"] == most_crossed_ids[0]
    # After 2 declines, the 3rd attempt switches to must_guess=True.
    assert seen_must_guess[:2] == [False, False]
    assert seen_must_guess[2] is True
    # All-decline play still hits sports_fan's limit (3) with gave_up=True.
    assert len(res["attempts"]) == check_puzzle.LIMIT["sports_fan"]
    assert all(a["guess"] == "" for a in res["attempts"])
    assert res["gave_up"] is True
    assert res["words_solved"] == 0
    assert res["provider"] == "groq"
    assert res["model"] == "test-m"
    assert len(res["outcomes"]) == 8
    assert all(o["result"] == "no_answer" for o in res["outcomes"])


def test_no_answer_costs_streak_and_allows_one_retry(tmp_path: Path) -> None:
    puzzle, day = _sample_and_day()
    by_id = {w["id"]: w for w in puzzle["words"]}
    seen_counts: dict[str, int] = {}

    def scripted_llm(payload: dict) -> str:
        prompt = payload["messages"][1]["content"]
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        wid = matched["id"]
        seen_counts[wid] = seen_counts.get(wid, 0) + 1
        # Decline 3A on first try; solve it on its one allowed retry!
        if wid == "3A" and seen_counts[wid] == 1:
            return "NO_ANSWER"
        return matched["answer"]

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=scripted_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    assert seen_counts["3A"] == 2
    assert res["words_solved"] == 8
    assert res["gave_up"] is False
    assert res["attempts"][0] == {"word": "3A", "guess": ""}
    assert any(a == {"word": "3A", "guess": by_id["3A"]["answer"]} for a in res["attempts"])
    assert all(o["result"] == "solved" for o in res["outcomes"])


def test_parse_guess_rejects_bad_length_and_pattern_contradiction_with_two_retries(
    tmp_path: Path,
) -> None:
    assert player._parse_guess("CAT", "____") == ("invalid", None)
    assert player._parse_guess("CART", "B___") == ("invalid", None)
    assert player._parse_guess("BARK", "B___") == ("guess", "BARK")
    assert player._parse_guess("NO_ANSWER", "B___") == ("no_answer", None)

    puzzle, day = _sample_and_day()
    calls_for_3a = 0

    def bad_then_good_llm(payload: dict) -> str:
        nonlocal calls_for_3a
        prompt = payload["messages"][1]["content"]
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        if matched["id"] == "3A":
            calls_for_3a += 1
            if calls_for_3a == 1:
                return "TOOLONGWORD"
            if calls_for_3a == 2:
                return "ZZZZ"  # wrong length (4 != 5)
            return "ALBUM"  # succeeds on 2nd retry (3rd call)
        return matched["answer"]

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=bad_then_good_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    assert calls_for_3a == 3
    assert res["words_solved"] == 8
    assert res["gave_up"] is False


def test_correct_guess_resets_miss_streak_and_fills_crossing_pattern(
    tmp_path: Path,
) -> None:
    puzzle, day = _sample_and_day()
    seen_patterns: dict[str, str] = {}
    first_two: list[str] = []

    def scripted_llm(payload: dict) -> str:
        prompt = payload["messages"][1]["content"]
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        wid = matched["id"]
        for line in prompt.splitlines():
            if line.startswith("Pattern: "):
                seen_patterns[wid] = line.split()[1]
        # Miss the first two words picked (most-crossed first: 3A then 7A), then solve
        # the remaining words to reset the streak without giving up.
        if len(first_two) < 2 and wid not in first_two:
            first_two.append(wid)
            return "WRONG" if len(matched["answer"]) == 5 else "WRONGG"
        return matched["answer"]

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=scripted_llm,
        cache_dir=tmp_path,
        provider="groq",
        model="test-m",
    )
    assert res["gave_up"] is False
    assert res["words_solved"] == 6
    assert any(ch != "_" for p in seen_patterns.values() for ch in p)
    by_o = {o["word"]: o["result"] for o in res["outcomes"]}
    assert sum(1 for v in by_o.values() if v == "solved") == 6
    assert sum(1 for v in by_o.values() if v == "wrong") == 2


def test_player_determinism_and_cache_reuse(tmp_path: Path) -> None:
    puzzle, day = _sample_and_day()
    llm_calls = 0

    def fake_llm(payload: dict) -> str:
        nonlocal llm_calls
        llm_calls += 1
        prompt = payload["messages"][1]["content"]
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        return matched["answer"] if matched["topic"] == "sports" else "NO_ANSWER"

    first = player.play(
        puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path, provider="groq", model="test-m"
    )
    calls_after_first = llm_calls
    second = player.play(
        puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path, provider="groq", model="test-m"
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert llm_calls == calls_after_first

    # Validate outcomes with official checker when all three personas are present.
    puzzle["plays"] = [
        first,
        player.play(puzzle, "entertainment_fan", day, llm=fake_llm, cache_dir=tmp_path, provider="groq", model="test-m"),
        player.play(puzzle, "current_affairs_fan", day, llm=fake_llm, cache_dir=tmp_path, provider="groq", model="test-m"),
    ]
    assert check_puzzle.check(puzzle) == []


def test_player_budget_fails_loudly(tmp_path: Path) -> None:
    puzzle, day = _sample_and_day()
    budget = clues.ClueCallBudget(1)
    with pytest.raises(clues.ClueCallBudgetExceeded, match="Clue call limit reached"):
        player.play(
            puzzle,
            "sports_fan",
            day,
            llm=lambda _p: "NO_ANSWER",
            cache_dir=tmp_path,
            provider="groq",
            model="test-m",
            budget=budget,
        )


def test_player_uses_groq_player_model_env_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    puzzle, day = _sample_and_day()
    seen_models: list[str] = []

    def fake_llm(payload: dict) -> str:
        seen_models.append(payload["model"])
        return "NO_ANSWER"

    monkeypatch.setattr(llm_client, "load_dotenv", lambda *_a, **_kw: None)
    monkeypatch.setenv("LLM_PROVIDER_CLUES", "groq")
    monkeypatch.delenv("LLM_PROVIDER_PLAYER", raising=False)
    monkeypatch.delenv("LLM_MODEL_CLUES", raising=False)
    monkeypatch.delenv("LLM_MODEL_PLAYER", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "clue-model-a")
    monkeypatch.setenv("GROQ_PLAYER_MODEL", "player-model-b")
    player.play(puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path)
    assert seen_models and all(m == "player-model-b" for m in seen_models)

    seen_models.clear()
    monkeypatch.delenv("GROQ_PLAYER_MODEL", raising=False)
    player.play(puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path)
    assert seen_models and all(m == "clue-model-a" for m in seen_models)


def test_provider_agnostic_client_and_cache_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_client, "load_dotenv", lambda *_a, **_kw: None)
    monkeypatch.setenv("LLM_PROVIDER_CLUES", "groq")
    monkeypatch.setenv("GROQ_MODEL", "clue-m")
    monkeypatch.setenv("LLM_PROVIDER_PLAYER", "google")
    monkeypatch.setenv("LLM_MODEL_PLAYER", "gemini-test-model")
    assert llm_client.resolve_provider_and_model("clues") == ("groq", "clue-m")
    assert llm_client.resolve_provider_and_model("player") == ("google", "gemini-test-model")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    captured: dict = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self) -> dict:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal", "thought": True},
                                {"text": "NO_ANSWER"},
                            ]
                        }
                    }
                ]
            }

    def fake_post(url: str, headers: dict, json: dict, timeout: int):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    out = llm_client.generate(
        "google",
        {
            "model": "gemini-test-model",
            "temperature": 0,
            "max_completion_tokens": 256,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
            ],
        },
    )
    assert out == "NO_ANSWER"
    assert "gemini-test-model:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "fake-test-key"
    assert captured["json"]["systemInstruction"]["parts"] == [{"text": "sys"}]

    puzzle, day = _sample_and_day()
    calls: list[str] = []

    def fake_player_llm(payload: dict) -> str:
        calls.append(payload["model"])
        return "NO_ANSWER"

    player.play(
        puzzle, "sports_fan", day, llm=fake_player_llm, cache_dir=tmp_path, provider="groq", model="same-m"
    )
    first_count = len(calls)
    player.play(
        puzzle, "sports_fan", day, llm=fake_player_llm, cache_dir=tmp_path, provider="google", model="same-m"
    )
    assert len(calls) == first_count * 2
