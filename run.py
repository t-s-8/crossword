"""Run daily crossword generation with feedback history, atomic writes, and real plays."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import check_puzzle
import clues
import creator
import improvement_log
import llm
import news
import player
import terms

FEEDBACK_DIR = Path("data/feedback")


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


def _load_prior_feedback(feedback_dir: Path, before_date: str) -> list[dict]:
    if not feedback_dir.exists():
        return []
    items = []
    for path in sorted(feedback_dir.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if str(entry.get("news_date") or "") < before_date:
            items.append(entry)
    items.sort(key=lambda e: str(e.get("news_date") or ""))
    return items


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
        help="Output directory for date-named puzzle JSON files.",
    )
    parser.add_argument(
        "--feedback-dir",
        type=str,
        default=str(FEEDBACK_DIR),
        help="Directory for per-round feedback JSON files.",
    )
    parser.add_argument(
        "--max-clue-calls",
        type=int,
        default=80,
        help="Maximum uncached clue LLM calls allowed for this run.",
    )
    parser.add_argument(
        "--max-player-calls",
        type=int,
        default=200,
        help="Maximum uncached player LLM calls allowed for this run.",
    )
    args = parser.parse_args(argv)

    if args.max_clue_calls < 0:
        raise SystemExit("--max-clue-calls must be >= 0")
    if args.max_player_calls < 0:
        raise SystemExit("--max-player-calls must be >= 0")

    dates = _resolve_dates(args.rounds, args.dates)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fb_dir = Path(args.feedback_dir)
    fb_dir.mkdir(parents=True, exist_ok=True)

    clue_budget = clues.ClueCallBudget(args.max_clue_calls)
    player_budget = clues.ClueCallBudget(args.max_player_calls)
    player_provider, player_model = llm.resolve_provider_and_model("player")
    print(f"Player: provider={player_provider}, model={player_model}")

    for news_date in dates:
        out_path = out_dir / f"{news_date}.json"
        try:
            history = _load_prior_feedback(fb_dir, news_date)
            plan = creator.analyze_history(history)
            day = news.fetch_day(news_date)
            candidates = terms.extract_candidates(day)
            print(
                f"{news_date}: {len(day)} articles, {len(candidates)} candidates, "
                f"variant={plan['selected_variant']}"
            )
            puzzle = creator.write_puzzle(
                news_date,
                day=day,
                candidates=candidates,
                history=history,
                puzzle_id=news_date,
                budget=clue_budget,
            )
            non_play_errors = [
                err for err in check_puzzle.check(puzzle) if err != "need one play per persona"
            ]
            if non_play_errors:
                print(f"FAIL {news_date}: {non_play_errors}", file=sys.stderr)
                return 1

            # Write validated puzzle (without plays) first, then record plays.
            news.atomic_write_text(out_path, json.dumps(puzzle, indent=2) + "\n")

            puzzle["plays"] = [
                player.play(puzzle, persona, day, budget=player_budget)
                for persona in player.PERSONAS
            ]
            errors = check_puzzle.check(puzzle)
            if errors:
                print(f"FAIL {news_date}: {errors}", file=sys.stderr)
                return 1
            news.atomic_write_text(out_path, json.dumps(puzzle, indent=2) + "\n")

            fb = creator.build_feedback(
                puzzle,
                day,
                clue_variant=plan["selected_variant"],
                variant_weights=plan["variant_weights"],
                selection_mode=plan["selection_mode"],
                changes_applied=plan["changes"],
            )
            news.atomic_write_text(
                fb_dir / f"{news_date}.json",
                json.dumps(fb, indent=2, ensure_ascii=False) + "\n",
            )

            summary = ", ".join(
                f"{p['persona']}={p['words_solved']}/8{'(G)' if p['gave_up'] else ''}"
                for p in puzzle["plays"]
            )
            print(f"  plays: {summary}")
        except Exception as exc:
            print(f"ERROR {news_date}: {exc}", file=sys.stderr)
            return 1

    log_path = improvement_log.generate_log(fb_dir)
    print(f"Updated {log_path}")
    print(f"Clue calls used: {clue_budget.used}/{clue_budget.limit}")
    print(f"Player calls used: {player_budget.used}/{player_budget.limit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
