"""Run stub puzzle generation rounds and write puzzles/round-N.json."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import check_puzzle
import creator_stub
import player_stub


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate crossword stub rounds.")
    parser.add_argument("--rounds", type=int, default=5, help="Number of rounds to run.")
    parser.add_argument(
        "--start-date",
        type=str,
        default="2026-12-26",
        help="ISO date for round 1 (incremented by 1 day per round).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="puzzles",
        help="Output directory for round JSON files.",
    )
    args = parser.parse_args()

    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    start = date.fromisoformat(args.start_date)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(1, args.rounds + 1):
        round_date = (start + timedelta(days=i - 1)).isoformat()
        seed_set = creator_stub.SEED_SETS[(i - 1) % len(creator_stub.SEED_SETS)]
        puzzle = creator_stub.write_puzzle(
            round_date,
            answers=seed_set,
            puzzle_id=f"round-{i}",
        )
        puzzle["plays"] = [
            player_stub.play(puzzle, persona) for persona in player_stub.PERSONAS
        ]
        errors = check_puzzle.check(puzzle)
        if errors:
            print(f"FAIL round-{i}: {errors}", file=sys.stderr)
            return 1
        out_path = out_dir / f"round-{i}.json"
        out_path.write_text(json.dumps(puzzle, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
