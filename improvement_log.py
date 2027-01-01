"""Generate improvement_log.md directly from data/feedback/*.json."""

from __future__ import annotations

import json
from pathlib import Path

from news import atomic_write_text

FEEDBACK_DIR = Path("data/feedback")
OUTPUT_PATH = Path("improvement_log.md")


def generate_log(
    feedback_dir: Path | str = FEEDBACK_DIR,
    output_path: Path | str = OUTPUT_PATH,
) -> Path:
    """Read feedback JSON files in date order and write improvement_log.md atomically."""
    fb_dir = Path(feedback_dir)
    out = Path(output_path)
    entries = []
    if fb_dir.exists():
        for path in sorted(fb_dir.glob("*.json")):
            entries.append(json.loads(path.read_text(encoding="utf-8")))
    entries.sort(key=lambda e: str(e.get("news_date") or ""))

    lines = [
        "# Improvement Log",
        "",
        "Generated automatically by `uv run python improvement_log.py` from `data/feedback/*.json`.",
        "",
        "| Date | Clue variant | sports_fan | entertainment_fan | current_affairs_fan | Changes applied from prior rounds |",
        "|---|---|---:|---:|---:|---|",
    ]

    all_used: set[str] = set()
    all_defective: list[str] = []
    all_banned: set[str] = set()

    for entry in entries:
        news_date = str(entry.get("news_date") or "")
        variant = str(entry.get("clue_variant") or "")
        personas = entry.get("personas") or {}
        sf = personas.get("sports_fan", {}).get("words_solved", 0)
        ef = personas.get("entertainment_fan", {}).get("words_solved", 0)
        cf = personas.get("current_affairs_fan", {}).get("words_solved", 0)
        changes = "; ".join(entry.get("changes_applied") or ["none"])
        lines.append(
            f"| {news_date} | `{variant}` | {sf}/8 | {ef}/8 | {cf}/8 | {changes} |"
        )
        for w in entry.get("words") or []:
            all_used.add(str(w.get("answer") or "").upper())
        for d in entry.get("defective_answers") or []:
            if isinstance(d, dict):
                all_defective.append(f"`{d.get('answer')}` ({d.get('reason')})")
            else:
                all_defective.append(f"`{d}`")
        for s in entry.get("banned_shapes") or []:
            all_banned.add(str(s))

    lines.extend(
        [
            "",
            "## Cumulative feedback signals",
            "",
            f"- Unique answers used: **{len(all_used)}**",
            f"- Defective answers flagged: {', '.join(all_defective) if all_defective else 'none'}",
            f"- Banned clue shapes (all 3 personas declined): {', '.join(f'`{s}`' for s in sorted(all_banned)) if all_banned else 'none'}",
            "",
        ]
    )

    atomic_write_text(out, "\n".join(lines))
    return out


def main() -> int:
    path = generate_log()
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
