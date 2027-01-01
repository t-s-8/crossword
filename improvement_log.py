"""Generate improvement_log.md directly from data/feedback/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import creator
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
        "| Date | Clue variant | Mode | sports_fan | entertainment_fan | current_affairs_fan | Changes applied from prior rounds |",
        "|---|---|---|---:|---:|---:|---|",
    ]

    all_used: set[str] = set()
    all_defects: list[str] = []
    all_banned: set[str] = set()

    for entry in entries:
        news_date = str(entry.get("news_date") or "")
        variant = str(entry.get("clue_variant") or "")
        mode = str(entry.get("selection_mode") or "explore")
        personas = entry.get("personas") or {}
        sf = personas.get("sports_fan", {}).get("words_solved", 0)
        ef = personas.get("entertainment_fan", {}).get("words_solved", 0)
        cf = personas.get("current_affairs_fan", {}).get("words_solved", 0)
        changes = "; ".join(entry.get("changes_applied") or ["none"])
        lines.append(
            f"| {news_date} | `{variant}` | {mode} | {sf}/8 | {ef}/8 | {cf}/8 | {changes} |"
        )
        for w in entry.get("words") or []:
            all_used.add(str(w.get("answer") or "").upper())
        for d in entry.get("clue_defects") or []:
            if isinstance(d, dict):
                all_defects.append(
                    f"`{d.get('word')}`: clue {d.get('clue')!r} drew wrong guess `{d.get('guess')}`"
                )
        for s in entry.get("banned_shapes") or []:
            all_banned.add(str(s))

    summary_plan = creator.analyze_history(entries)
    stats = summary_plan["variant_stats"]

    lines.extend(
        [
            "",
            "## Variant exploration summary",
            "",
            "| Variant | Rounds run | Solves / Attempts | Solve rate | All-3 declined | Relative weight |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for variant, st in stats.items():
        rate = f"{100.0 * st['solves'] / st['total']:.1f}%" if st["total"] else "n/a"
        lines.append(
            f"| `{variant}` | {st['rounds']} | {st['solves']}/{st['total']} | {rate} | "
            f"{st['all_declined']} | {st['weight']} |"
        )

    lines.extend(
        [
            "",
            f"Next selected variant: **`{summary_plan['selected_variant']}`** ({summary_plan['selection_mode']}).",
            "",
            "## Cumulative feedback signals",
            "",
            f"- Unique answers used: **{len(all_used)}**",
            "- Clue defects flagged (answers kept in pool, clue shape rewritten):",
        ]
    )
    if all_defects:
        for item in all_defects:
            lines.append(f"  - {item}")
    else:
        lines.append("  - none")
    lines.append(
        f"- Banned clue shapes: {', '.join(f'`{s}`' for s in sorted(all_banned)) if all_banned else 'none'}"
    )
    lines.append("")

    atomic_write_text(out, "\n".join(lines))
    return out


def main() -> int:
    path = generate_log()
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
