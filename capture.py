"""Capture and validate daily RSS news snapshots before they age out of live feeds."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import date as date_cls
from pathlib import Path

import news
import terms

REQUIRED_TOPICS = ("sports", "entertainment", "current_affairs")
ALL_TOPICS = ("sports", "entertainment", "current_affairs", "other")
MIN_CANDIDATES = 8
MAX_RETRIES = 3
RETRY_PAUSE_SECONDS = 5


def _topic_counts(articles: list[dict]) -> dict[str, int]:
    counts = {topic: 0 for topic in ALL_TOPICS}
    for article in articles:
        topic = str(article.get("topic") or "other")
        counts[topic] = counts.get(topic, 0) + 1
    return counts


def _shortfalls(articles: list[dict], candidates: list[dict]) -> list[str]:
    counts = _topic_counts(articles)
    issues: list[str] = []
    if len(candidates) < MIN_CANDIDATES:
        issues.append(
            f"candidates short by {MIN_CANDIDATES - len(candidates)} "
            f"(have {len(candidates)}, need {MIN_CANDIDATES})"
        )
    for topic in REQUIRED_TOPICS:
        have = counts.get(topic, 0)
        if have < 1:
            issues.append(f"topic '{topic}' short by {1 - have} (have {have}, need 1)")
    return issues


def capture_date(news_date: str) -> tuple[bool, dict[str, int], int, list[str]]:
    """Refetch and validate one day's news; write data/days/<date>.json only if valid."""
    date_cls.fromisoformat(news_date)
    target = news.DATA_DIR / f"{news_date}.json"
    if target.exists():
        target.unlink()

    last_articles: list[dict] = []
    last_candidates: list[dict] = []
    last_issues: list[str] = []

    for attempt in range(MAX_RETRIES + 1):
        with tempfile.TemporaryDirectory() as tmp_dir:
            articles = news.fetch_day(news_date, cache_dir=tmp_dir)
        candidates = terms.extract_candidates(articles)
        issues = _shortfalls(articles, candidates)
        last_articles = articles
        last_candidates = candidates
        last_issues = issues
        if not issues:
            news.atomic_write_text(
                target,
                json.dumps(articles, indent=2, ensure_ascii=False) + "\n",
            )
            return True, _topic_counts(articles), len(candidates), []
        if attempt < MAX_RETRIES:
            print(
                f"{news_date}: attempt {attempt + 1} incomplete ({'; '.join(issues)}); "
                f"retrying in {RETRY_PAUSE_SECONDS}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(RETRY_PAUSE_SECONDS)

    return False, _topic_counts(last_articles), len(last_candidates), last_issues


def main(argv: list[str] | None = None) -> int:
    dates = list(sys.argv[1:] if argv is None else argv)
    if not dates:
        print("Usage: uv run python capture.py YYYY-MM-DD [YYYY-MM-DD ...]", file=sys.stderr)
        return 2

    rows: list[tuple[str, str, dict[str, int], int, list[str]]] = []
    all_ok = True
    for d in dates:
        ok, counts, cand_count, issues = capture_date(d)
        all_ok &= ok
        rows.append((d, "OK" if ok else "FAIL", counts, cand_count, issues))

    print("\n| Date | Status | sports | entertainment | current_affairs | other | total | candidates |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for d, status, counts, cand_count, issues in rows:
        total = sum(counts.values())
        print(
            f"| {d} | {status} | {counts['sports']} | {counts['entertainment']} | "
            f"{counts['current_affairs']} | {counts['other']} | {total} | {cand_count} |"
        )
        for issue in issues:
            print(f"  SHORTFALL {d}: {issue}", file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
