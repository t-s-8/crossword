"""Tests for Gate 3: real player redaction, knowledge boundaries, loop, and caching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import check_puzzle
import clues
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
                "title": w["source"]["title"],
                "url": url,
                "published_date": w["source"]["published_date"],
                "source_feed": "https://feeds.example.com/test",
                "topic": w["topic"],
                "body": f"SECRET_BODY_{w['topic'].upper()}_{w['answer']} full article text.",
            }
        )
    return puzzle, day


def test_knowledge_boundary_excludes_out_of_beat_bodies() -> None:
    puzzle, day = _sample_and_day()
    for persona, beat in player.PERSONA_BEATS.items():
        ctx = player.build_context(puzzle, persona, day)
        for article in day:
            assert article["title"] in ctx
            if article["topic"] == beat:
                assert article["body"] in ctx
            else:
                assert article["body"] not in ctx
                assert f"SECRET_BODY_{article['topic'].upper()}" not in ctx


def test_redacted_view_never_exposes_answers() -> None:
    puzzle, _day = _sample_and_day()
    redacted_empty = player.build_redacted_puzzle(puzzle, set())
    for entry in redacted_empty["words"]:
        assert "answer" not in entry
        assert set(entry.keys()) == {"id", "direction", "length", "clue", "pattern"}
        assert set(entry["pattern"]) == {"_"}
    assert not any("A" <= ch <= "Z" for row in redacted_empty["grid"] for ch in row)

    # Solving 3A ("ALBUM") reveals only ALBUM's cells and its crossings on 1D, 4D, 5D.
    redacted_after = player.build_redacted_puzzle(puzzle, {"3A"})
    assert all("answer" not in entry for entry in redacted_after["words"])
    by_id = {e["id"]: e for e in redacted_after["words"]}
    assert "3A" not in by_id
    assert by_id["1D"]["pattern"] == "__A____"  # TRAILER intersects ALBUM at row 3
    assert by_id["4D"]["pattern"] == "B_____"  # BUDGET starts with ALBUM's B
    assert by_id["5D"]["pattern"] == "M____"  # MEDAL starts with ALBUM's M
    assert by_id["2D"]["pattern"] == "______"


def test_play_loop_correct_resets_streak_wrong_gives_up_and_skip_omits_attempt(
    tmp_path: Path,
) -> None:
    puzzle, day = _sample_and_day()
    by_id = {w["id"]: w for w in puzzle["words"]}
    answers_given = []

    def scripted_llm(payload: dict) -> str:
        prompt = payload["messages"][1]["content"]
        # Identify word by its clue text.
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        answers_given.append((matched["id"], prompt))
        if matched["id"] == "1D":
            return "NO_ANSWER"
        if len([a for a in answers_given if a[0] != "1D"]) == 1:
            return matched["answer"]  # 1st attempt correct
        if matched["id"] in ("4D", "5D") and "B_____" in prompt:
            return "WRONGX"
        return "BADGUESS"

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=scripted_llm,
        cache_dir=tmp_path,
        model="test-m",
    )
    # 1D was skipped and never recorded.
    assert all(a["word"] != "1D" for a in res["attempts"])
    # 1st real attempt correct, then 3 consecutive misses -> gave_up True, solved 1.
    assert res["words_solved"] == 1
    assert res["gave_up"] is True
    assert len(res["attempts"]) == 4
    first_word = res["attempts"][0]["word"]
    assert res["attempts"][0]["guess"] == by_id[first_word]["answer"]
    # Confirm puzzle passes checker when all 3 personas have scripted valid plays.
    puzzle["plays"] = [
        res,
        player.play(puzzle, "entertainment_fan", day, llm=lambda _p: "NO_ANSWER", cache_dir=tmp_path, model="test-m"),
        player.play(puzzle, "current_affairs_fan", day, llm=lambda _p: "NO_ANSWER", cache_dir=tmp_path, model="test-m"),
    ]
    assert check_puzzle.check(puzzle) == []


def test_correct_guess_resets_miss_streak_and_fills_crossing_pattern(
    tmp_path: Path,
) -> None:
    puzzle, day = _sample_and_day()
    seen_patterns: dict[str, str] = {}
    calls = 0

    def scripted_llm(payload: dict) -> str:
        nonlocal calls
        calls += 1
        prompt = payload["messages"][1]["content"]
        matched = next(w for w in puzzle["words"] if f"Clue: {w['clue']}" in prompt)
        for line in prompt.splitlines():
            if line.startswith("Pattern: "):
                seen_patterns[matched["id"]] = line.split()[1]
        # Miss twice on 1D and 2D (fewest crossings, earliest order), then solve 4D ("BUDGET")
        # to reset the streak and fill crossing letters into 3A ("ALBUM").
        if matched["id"] in ("1D", "2D"):
            return "WRONGG"
        return matched["answer"]

    res = player.play(
        puzzle,
        "sports_fan",
        day,
        llm=scripted_llm,
        cache_dir=tmp_path,
        model="test-m",
    )
    assert res["gave_up"] is False
    assert res["words_solved"] == 6
    assert "B" in seen_patterns["3A"]
    assert res["attempts"][0]["word"] == "1D"
    assert res["attempts"][1]["word"] == "2D"
    assert res["attempts"][2]["word"] == "4D"
    assert res["attempts"][2]["guess"] == "BUDGET"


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
        puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path, model="test-m"
    )
    calls_after_first = llm_calls
    second = player.play(
        puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path, model="test-m"
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert llm_calls == calls_after_first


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

    import llm as llm_client

    monkeypatch.setattr(llm_client, "load_dotenv", lambda *_a, **_kw: None)
    monkeypatch.setenv("LLM_PROVIDER_CLUES", "groq")
    monkeypatch.delenv("LLM_PROVIDER_PLAYER", raising=False)
    monkeypatch.delenv("LLM_MODEL_CLUES", raising=False)
    monkeypatch.delenv("LLM_MODEL_PLAYER", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "clue-model-a")
    monkeypatch.setenv("GROQ_PLAYER_MODEL", "player-model-b")
    player.play(puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path)
    assert seen_models and all(m == "player-model-b" for m in seen_models)

    # Unset GROQ_PLAYER_MODEL falls back to GROQ_MODEL and uses a separate cache entry.
    seen_models.clear()
    monkeypatch.delenv("GROQ_PLAYER_MODEL", raising=False)
    player.play(puzzle, "sports_fan", day, llm=fake_llm, cache_dir=tmp_path)
    assert seen_models and all(m == "clue-model-a" for m in seen_models)


def test_provider_agnostic_client_and_cache_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import llm as llm_client

    monkeypatch.setattr(llm_client, "load_dotenv", lambda *_a, **_kw: None)
    monkeypatch.setenv("LLM_PROVIDER_CLUES", "groq")
    monkeypatch.setenv("GROQ_MODEL", "clue-m")
    monkeypatch.setenv("LLM_PROVIDER_PLAYER", "google")
    monkeypatch.setenv("LLM_MODEL_PLAYER", "gemini-test-model")
    assert llm_client.resolve_provider_and_model("clues") == ("groq", "clue-m")
    assert llm_client.resolve_provider_and_model("player") == ("google", "gemini-test-model")

    # Mock Google REST call and verify systemInstruction + x-goog-api-key + thought filtering.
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

    # Same model name on groq vs google produces distinct cache keys.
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
