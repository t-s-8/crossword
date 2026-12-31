"""Run Gate 2 crossword generation from real news, candidates, and Groq clues."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import check_puzzle
import creator
import news
import terms


def _resolve_dates(rounds: int | None, dates_arg: str | None) -> list[str]:
    if dates_arg:
        parsed = [item.strip() for item in dates_arg.split(",") if item.strip()]
        if not parsed:
            raise SystemExit("--dates must contain at least one YYYY-MM-DD date")
        return parsed

    count = rounds if rounds is not None else 5
    if count < 1:
        raise SystemExit("--rounds must be >= 1")
    yesterday = datetime.now(news.IST).date() - timedelta(days=1)
    return [
        (yesterday - timedelta(days=offset)).isoformat()
        for offset in range(count - 1, -1, -1)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate daily crossword puzzles.")
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Generate the N most recent days ending yesterday (IST).",
    )
    parser.add_argument(
        "--dates",
        type=str,
        default=None,
        help="Comma-separated list of ISO dates (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="puzzles",
        help="Output directory for round JSON files.",
    )
    args = parser.parse_args(argv)

    dates = _resolve_dates(args.rounds, args.dates)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, news_date in enumerate(dates, start=1):
        try:
            day = news.fetch_day(news_date)
            candidates = terms.extract_candidates(day)
            print(
                f"round-{idx} ({news_date}): {len(day)} articles, {len(candidates)} candidates"
            )
            puzzle = creator.write_puzzle(
                news_date,
                day=day,
                candidates=candidates,
                puzzle_id=f"round-{idx}",
            )
            errors = check_puzzle.check(puzzle)
            if errors:
                print(f"FAIL round-{idx}: {errors}", file=sys.stderr)
                return 1
        except Exception as exc:
            print(f"ERROR round-{idx} ({news_date}): {exc}", file=sys.stderr)
            return 1

        out_path = out_dir / f"round-{idx}.json"
        out_path.write_text(json.dumps(puzzle, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
