"""Tests for Gate 2: news, terms, clues, creator, and run validation."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

import check_puzzle
import clues
import creator
import news
import run
import terms


def test_normalise_date_to_ist_multiple_formats() -> None:
    # 1. RFC 2822 GMT late evening -> rolls into next day in IST (+05:30)
    assert news.normalise_date_to_ist("Wed, 30 Dec 2026 20:00:00 GMT") == "2026-12-31"
    # 2. ISO 8601 UTC early afternoon -> same day in IST
    assert news.normalise_date_to_ist("2026-12-29T14:30:00Z") == "2026-12-29"
    # 3. ISO 8601 with explicit offset crossing midnight in IST
    assert news.normalise_date_to_ist("2026-12-28T23:00:00+02:00") == "2026-12-29"
    # 4. Slash format + struct_time fallback
    assert news.normalise_date_to_ist("2026/12/27 10:00:00") == "2026-12-27"
    parsed_utc = time.strptime("2026-12-26 22:00:00", "%Y-%m-%d %H:%M:%S")
    assert news.normalise_date_to_ist("", parsed_struct=parsed_utc) == "2026-12-27"


def test_fetch_day_falls_back_to_rss_description_on_failure_and_short_body(
    tmp_path: Path,
) -> None:
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test</title>
      <item>
        <title>Fetch Error Story</title>
        <link>https://example.com/fail-story</link>
        <pubDate>Wed, 30 Dec 2026 10:00:00 GMT</pubDate>
        <description>&lt;p&gt;Fallback summary kept when body fetch raises.&lt;/p&gt;</description>
      </item>
      <item>
        <title>Short Body Story</title>
        <link>https://example.com/short-story</link>
        <pubDate>Wed, 30 Dec 2026 11:00:00 GMT</pubDate>
        <description>&lt;p&gt;RSS summary kept when fetched body is too short.&lt;/p&gt;</description>
      </item>
      <item>
        <title>Wrong Day Story</title>
        <link>https://example.com/other-day</link>
        <pubDate>Tue, 29 Dec 2026 10:00:00 GMT</pubDate>
        <description>Should be filtered out.</description>
      </item>
    </channel></rss>"""

    def fake_get(url: str, timeout: int = 10, headers: dict | None = None):
        if url == "https://feeds.example.com/sports.xml":
            resp = MagicMock()
            resp.status_code = 200
            resp.content = rss_xml
            return resp
        if url == "https://example.com/fail-story":
            raise requests.ConnectionError("boom")
        if url == "https://example.com/short-story":
            resp = MagicMock()
            resp.status_code = 200
            resp.text = "<html><body><p>Too short.</p></body></html>"
            return resp
        raise AssertionError(f"unexpected URL: {url}")

    session = MagicMock()
    session.get.side_effect = fake_get

    articles = news.fetch_day(
        "2026-12-30",
        feeds={"sports": ("https://feeds.example.com/sports.xml",)},
        cache_dir=tmp_path,
        session=session,
    )
    assert len(articles) == 2
    by_url = {a["url"]: a for a in articles}
    assert by_url["https://example.com/fail-story"]["body"] == (
        "Fallback summary kept when body fetch raises."
    )
    assert by_url["https://example.com/short-story"]["body"] == (
        "RSS summary kept when fetched body is too short."
    )
    assert all(a["topic"] == "sports" for a in articles)
    assert (tmp_path / "2026-12-30.json").exists()

    # Second call reads from cache without touching session.
    session.get.reset_mock()
    cached = news.fetch_day(
        "2026-12-30",
        feeds={"sports": ("https://feeds.example.com/sports.xml",)},
        cache_dir=tmp_path,
        session=session,
    )
    assert cached == articles
    session.get.assert_not_called()


def test_extract_candidates_rules_and_deduplication() -> None:
    day = [
        {
            "title": "Arsenal wins Derby match in London 2026",
            "url": "https://example.com/a1",
            "published_date": "2026-12-30",
            "source_feed": "https://feeds.example.com/s",
            "topic": "sports",
            "body": (
                "The club celebrated after a thrilling match.\n\n"
                "Captain Bukayo Saka scored as Arsenal dominated late."
            ),
        },
        {
            "title": "Arsenal announces stadium upgrade",
            "url": "https://example.com/a2",
            "published_date": "2026-12-30",
            "source_feed": "https://feeds.example.com/s",
            "topic": "sports",
            "body": "Arsenal plans new seating for the stadium.",
        },
    ]
    cands = terms.extract_candidates(day)
    by_ans = {c["answer"]: c for c in cands}

    assert "ARSENAL" in by_ans
    assert by_ans["ARSENAL"]["article_url"] == "https://example.com/a1"
    assert by_ans["ARSENAL"]["in_headline"] is True
    assert by_ans["ARSENAL"]["paragraph_index"] == 1
    assert "THE" not in by_ans
    assert "2026" not in by_ans
    assert all(re.fullmatch(r"[A-Z]{4,12}", c["answer"]) for c in cands)
    assert all(c["paragraph_index"] >= 0 for c in cands)
    assert len(cands) == len(by_ans)


def test_extract_candidates_rejects_headline_only_short_and_fragments() -> None:
    day = [
        {
            "title": "HeadlineOnly BHV ISS TVS Indo-Pacific update",
            "url": "https://example.com/h1",
            "published_date": "2026-12-30",
            "source_feed": "https://feeds.example.com/s",
            "topic": "current_affairs",
            "body": (
                "Officials met during the Indo-Pacific summit in Geneva.\n\n"
                "Delegates discussed regional stability and trade."
            ),
        }
    ]
    cands = terms.extract_candidates(day)
    answers = {c["answer"] for c in cands}
    assert "HEADLINEONLY" not in answers
    assert "BHV" not in answers
    assert "ISS" not in answers
    assert "TVS" not in answers
    assert "INDO" not in answers
    assert "PACIFIC" not in answers
    assert "GENEVA" in answers


def test_encoding_and_chrome_cleanup() -> None:
    raw_html = (
        "<html><body>"
        "<p>Image source, Getty Images</p>"
        "<p>Image caption, Crowd outside stadium</p>"
        "<p>Share page</p>"
        "<p>Related topics</p>"
        "<p>Published 2 days ago</p>"
        "<p>Short menu item</p>"
        "<p>Cuban President Miguel D\u00edaz-Canel spoke in\u00a0Havana\u200b today about the strike.</p>"
        "</body></html>"
    )
    resp = MagicMock()
    resp.headers = {"content-type": "text/html"}
    resp.content = raw_html.encode("utf-8")
    decoded = news._decode_response(resp)
    cleaned = news.strip_html(decoded, filter_chrome=True)
    assert "Â" not in cleaned
    assert "\u00a0" not in cleaned
    assert "\u200b" not in cleaned
    assert "Image source" not in cleaned
    assert "Image caption" not in cleaned
    assert "Share page" not in cleaned
    assert "Related topics" not in cleaned
    assert "Published 2 days ago" not in cleaned
    assert "Short menu item" not in cleaned
    assert "Cuban President Miguel Díaz-Canel spoke in Havana today about the strike." == cleaned


def test_write_clue_retries_on_leak_and_uses_cache(tmp_path: Path) -> None:
    cand = {"answer": "ARSENAL", "topic": "sports", "article_url": "https://example.com/arsenal"}
    article = {
        "url": "https://example.com/arsenal",
        "title": "North London club wins late",
        "body": "The team scored in stoppage time to win 2-1 at home.",
    }
    calls: list[dict] = []

    def fake_llm(payload: dict) -> str:
        calls.append(payload)
        if len(calls) == 1:
            return "Ar-se-nal scored in stoppage time to win 2-1."
        return "North London club that scored in stoppage time to win 2-1."

    clue = clues.write_clue(cand, article, llm=fake_llm, cache_dir=tmp_path, model="test-m")
    assert clue == "North London club that scored in stoppage time to win 2-1."
    assert len(calls) == 2
    assert all(c["temperature"] == 0 for c in calls)

    # Changing title/body still hits the cache because cache key is (answer, article_url, model).
    edited_article = {
        "url": "https://example.com/arsenal",
        "title": "Completely different headline text",
        "body": "Completely different body text after cleanup.",
    }
    clue2 = clues.write_clue(
        cand, edited_article, llm=fake_llm, cache_dir=tmp_path, model="test-m"
    )
    assert clue2 == clue
    assert len(calls) == 2


def test_write_clue_retries_on_429_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeRateLimitError(Exception):
        status_code = 429

    class FakeServerError(Exception):
        status_code = 503

    waits: list[int] = []
    monkeypatch.setattr(clues.time, "sleep", lambda seconds: waits.append(seconds))

    attempts = 0

    def flaky_llm(_payload: dict) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FakeRateLimitError("rate limited")
        if attempts == 2:
            raise FakeServerError("transient outage")
        return "North London club that scored in stoppage time to win 2-1."

    cand = {"answer": "ARSENAL", "topic": "sports", "article_url": "https://example.com/429"}
    article = {
        "url": "https://example.com/429",
        "title": "Late winner",
        "body": "North London club scored in stoppage time.",
    }
    clue = clues.write_clue(cand, article, llm=flaky_llm, cache_dir=tmp_path, model="test-m")
    assert clue == "North London club that scored in stoppage time to win 2-1."
    assert attempts == 3
    assert waits == [2, 4]
    stderr = capsys.readouterr().err
    assert "retry 1/6" in stderr and "2s" in stderr
    assert "retry 2/6" in stderr and "4s" in stderr


def test_write_clue_exhausts_backoff_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeRateLimitError(Exception):
        status_code = 429

    waits: list[int] = []
    monkeypatch.setattr(clues.time, "sleep", lambda seconds: waits.append(seconds))

    def always_429(_payload: dict) -> str:
        raise FakeRateLimitError("still limited")

    cand = {"answer": "ARSENAL", "topic": "sports", "article_url": "https://example.com/429x"}
    article = {"url": "https://example.com/429x", "title": "Title", "body": "Body text."}
    with pytest.raises(FakeRateLimitError):
        clues.write_clue(cand, article, llm=always_429, cache_dir=tmp_path, model="test-m")
    assert waits == [2, 4, 8, 16, 32]


def test_max_clue_calls_guard_stops_early(tmp_path: Path) -> None:
    budget = clues.ClueCallBudget(1)
    cand = {"answer": "ARSENAL", "topic": "sports", "article_url": "https://example.com/b1"}
    article = {"url": "https://example.com/b1", "title": "Title", "body": "Body text."}
    clues.write_clue(
        cand,
        article,
        llm=lambda _p: "First valid clue for the match.",
        cache_dir=tmp_path,
        model="test-m",
        budget=budget,
    )
    cand2 = {"answer": "CHELSEA", "topic": "sports", "article_url": "https://example.com/b2"}
    article2 = {"url": "https://example.com/b2", "title": "Title", "body": "Body text."}
    with pytest.raises(clues.ClueCallBudgetExceeded, match="Clue call limit reached"):
        clues.write_clue(
            cand2,
            article2,
            llm=lambda _p: "Second valid clue for the match.",
            cache_dir=tmp_path,
            model="test-m",
            budget=budget,
        )


def test_write_clue_raises_if_retry_still_leaks(tmp_path: Path) -> None:
    cand = {"answer": "BUDGET", "topic": "current_affairs"}
    article = {"title": "Annual plan", "body": "Lawmakers passed the annual budget."}

    def leaking_llm(_payload: dict) -> str:
        return "Annual b.u.d.g.e.t passed by lawmakers."

    with pytest.raises(ValueError, match="leaking"):
        clues.write_clue(cand, article, llm=leaking_llm, cache_dir=tmp_path, model="test-m")


def test_fewer_than_eight_candidates_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_day = [
        {
            "title": "Short note",
            "url": "https://example.com/tiny",
            "published_date": "2026-12-30",
            "source_feed": "https://feeds.example.com/o",
            "topic": "other",
            "body": "Only Arsenal appeared here.",
        }
    ]
    tiny_cands = terms.extract_candidates(tiny_day)
    assert len(tiny_cands) < 8

    with pytest.raises(ValueError, match="at least 8"):
        creator.write_puzzle("2026-12-30", day=tiny_day, candidates=tiny_cands)

    monkeypatch.setattr(news, "fetch_day", lambda _d: tiny_day)
    monkeypatch.setattr(terms, "extract_candidates", lambda _day: tiny_cands)
    out_dir = tmp_path / "puzzles"
    exit_code = run.main(["--dates", "2026-12-30", "--out-dir", str(out_dir)])
    assert exit_code != 0
    assert list(out_dir.glob("*.json")) == []


def test_creator_builds_valid_puzzle_with_mock_llm(tmp_path: Path) -> None:
    words = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
    day = [
        {
            "title": f"{w} headline story",
            "url": f"https://example.com/{w.lower()}",
            "published_date": "2026-12-30",
            "source_feed": "https://feeds.example.com/feed",
            "topic": "sports",
            "body": f"Story about {w} happening yesterday.",
        }
        for w in words
    ]
    cands = [
        {
            "answer": w,
            "topic": "sports",
            "article_url": f"https://example.com/{w.lower()}",
            "article_title": f"{w} headline story",
            "published_date": "2026-12-30",
            "in_headline": True,
            "paragraph_index": 0,
            "freq": 2,
            "length": len(w),
        }
        for w in words
    ]
    counter = 0

    def fake_llm(_payload: dict) -> str:
        nonlocal counter
        counter += 1
        return f"Factual story detail #{counter} reported yesterday."

    puzzle = creator.write_puzzle(
        "2026-12-30",
        day=day,
        candidates=cands,
        llm=fake_llm,
        puzzle_id="2026-12-30",
        cache_dir=tmp_path,
        model="test-m",
    )
    assert puzzle["plays"] == []
    assert check_puzzle.check(puzzle) == ["need one play per persona"]
    assert all(w["source"]["published_date"] == "2026-12-30" for w in puzzle["words"])
    assert len(list(tmp_path.glob("*.json"))) == 8
