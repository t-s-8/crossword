"""Build real daily crossword puzzles with forced-exploration history adaptation."""

from __future__ import annotations

import math
import re
from datetime import date as date_cls
from pathlib import Path
from typing import Any

import check_puzzle
import clues
import grid

MAX_GRID_ATTEMPTS = 20
WORDS_NEEDED = check_puzzle.WORDS
GRID_MIN_LEN = 4
GRID_MAX_LEN = check_puzzle.SIZE
VARIANT_ORDER = tuple(clues.CLUE_VARIANTS.keys())

_CLUE_STOP = frozenset(
    {
        "THE", "AND", "FOR", "WITH", "FROM", "THAT", "THIS", "OVER", "INTO",
        "WHAT", "WHO", "WHOSE", "WHERE", "WHEN", "TYPE", "MADE", "UNDER",
        "ABOUT", "AFTER", "BEFORE", "WERE", "WAS", "ARE", "HIS", "HER",
        "THEIR", "ITS", "OWNED", "USED", "THAT", "WHICH", "ONLY", "MOST",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok.upper()
        for tok in re.findall(r"[A-Za-z0-9]{3,}", text)
        if tok.upper() not in _CLUE_STOP
    }


def _sentence_clue_score(word: str, clue: str, body: str) -> float:
    """Measure how tightly `word` aligns with the clue and matching article sentence."""
    target = word.upper()
    clue_tokens = _content_tokens(clue)
    if not clue_tokens:
        return 0.0

    direct = 2.0 if target in clue_tokens else 0.0

    best_sentence_score = 0.0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body or ""):
        raw_tokens = [tok.upper() for tok in re.findall(r"[A-Za-z0-9]{3,}", sentence)]
        sent_tokens = {t for t in raw_tokens if t not in _CLUE_STOP}
        shared = clue_tokens & sent_tokens
        if not shared or target not in sent_tokens:
            continue

        score = float(len(shared))
        if re.search(rf"(?<!^)(?<![.!?]\s)\b{re.escape(word.title())}\b", sentence):
            score += 1.0

        target_idxs = [i for i, t in enumerate(raw_tokens) if t == target]
        anchor_idxs = [i for i, t in enumerate(raw_tokens) if t in shared]
        if target_idxs and anchor_idxs:
            min_dist = min(abs(ti - ai) for ti in target_idxs for ai in anchor_idxs)
            score += 1.0 / (1.0 + min_dist)

        best_sentence_score = max(best_sentence_score, score)
    return direct + best_sentence_score


def is_guess_closer_to_clue(
    guess: str,
    answer: str,
    clue: str,
    article_body: str = "",
) -> bool:
    """Return True when a wrong guess matches the clue/story more closely than answer."""
    g = guess.strip().upper()
    a = answer.strip().upper()
    if not g or g == a or len(g) < 4:
        return False
    g_score = _sentence_clue_score(g, clue, article_body)
    a_score = _sentence_clue_score(a, clue, article_body)
    return g_score > a_score + 0.1


def analyze_history(history: list[dict] | None) -> dict[str, Any]:
    """Summarize prior rounds' feedback into concrete creator constraints and weights.

    - Prior answers are excluded from future rounds.
    - Clue defects (wrong guess scored closer than stored answer) ban that clue
      shape so the clue is rewritten rather than dropping the answer word.
    - Forced exploration runs each clue variant at least once in fixed order
      before exploiting the highest-scoring variant.
    """
    rows = list(history or [])
    used_answers: set[str] = set()
    clue_defects: list[dict[str, str]] = []
    banned_shapes: set[str] = set()
    variant_rounds: dict[str, int] = {v: 0 for v in VARIANT_ORDER}
    variant_solves: dict[str, int] = {v: 0 for v in VARIANT_ORDER}
    variant_total: dict[str, int] = {v: 0 for v in VARIANT_ORDER}
    variant_words: dict[str, int] = {v: 0 for v in VARIANT_ORDER}
    variant_all_declined: dict[str, int] = {v: 0 for v in VARIANT_ORDER}

    for entry in rows:
        round_variant = str(entry.get("clue_variant") or clues.DEFAULT_CLUE_VARIANT)
        if round_variant in variant_rounds:
            variant_rounds[round_variant] += 1

        for defect in entry.get("clue_defects") or []:
            if isinstance(defect, dict):
                clue_defects.append(defect)
                d_clue = str(defect.get("clue") or "")
                if d_clue:
                    banned_shapes.add(clues.clue_shape(d_clue))

        for shape in entry.get("banned_shapes") or []:
            banned_shapes.add(str(shape))

        for w in entry.get("words") or []:
            ans = str(w.get("answer") or "").upper()
            if ans:
                used_answers.add(ans)
            v = str(w.get("clue_variant") or round_variant)
            if v not in variant_total:
                variant_rounds[v] = 0
                variant_solves[v] = 0
                variant_total[v] = 0
                variant_words[v] = 0
                variant_all_declined[v] = 0

            outcomes = w.get("outcomes") or {}
            vals = list(outcomes.values())
            if vals:
                solves = sum(1 for r in vals if r == "solved")
                variant_solves[v] += solves
                variant_total[v] += len(vals)
                variant_words[v] += 1
                if all(r == "no_answer" for r in vals):
                    variant_all_declined[v] += 1
                    clue_text = str(w.get("clue") or "")
                    if clue_text:
                        banned_shapes.add(clues.clue_shape(clue_text))

    raw_scores: dict[str, float] = {}
    for v in VARIANT_ORDER:
        solve_rate = (variant_solves[v] + 1.0) / (variant_total[v] + 2.0)
        decline_rate = variant_all_declined[v] / max(1, variant_words[v])
        raw_scores[v] = solve_rate - 0.15 * decline_rate

    best_raw = max(raw_scores.values())
    weights: dict[str, float] = {
        v: round(math.exp(2.0 * (raw_scores[v] - best_raw)), 3)
        for v in VARIANT_ORDER
    }

    untried = [v for v in VARIANT_ORDER if variant_rounds[v] == 0]
    if untried:
        selection_mode = "explore"
        selected_variant = untried[0]
        tried_n = len(VARIANT_ORDER) - len(untried)
        mode_note = (
            f"Forced exploration ({tried_n + 1}/{len(VARIANT_ORDER)}): "
            f"trying '{selected_variant}' before exploiting"
        )
    else:
        selection_mode = "exploit"
        ranked = sorted(
            VARIANT_ORDER,
            key=lambda v: (-raw_scores[v], variant_total[v], VARIANT_ORDER.index(v)),
        )
        selected_variant = ranked[0]
        best_s = variant_solves[selected_variant]
        best_t = variant_total[selected_variant]
        rate_pct = (100.0 * best_s / best_t) if best_t else 0.0
        mode_note = (
            f"Exploiting '{selected_variant}' ({best_s}/{best_t}, {rate_pct:.1f}% solve rate, "
            f"weights {weights}) after exploring all {len(VARIANT_ORDER)} variants"
        )

    changes: list[str] = []
    if used_answers:
        changes.append(f"Excluded {len(used_answers)} previously used answer(s)")
    if clue_defects:
        summary = ", ".join(
            f"{d.get('word')}->{d.get('guess')}" for d in clue_defects[:5]
        )
        changes.append(
            f"Logged {len(clue_defects)} clue defect(s) for rewrite ({summary}); kept answers in pool"
        )
    if banned_shapes:
        openers = sorted({s.split("|", 1)[0] for s in banned_shapes if "|" in s})
        changes.append(
            f"Banned {len(banned_shapes)} clue shape(s) ({', '.join(openers[:4])})"
        )
    changes.append(mode_note)

    return {
        "used_answers": used_answers,
        "clue_defects": clue_defects,
        "banned_shapes": banned_shapes,
        "variant_weights": weights,
        "variant_stats": {
            v: {
                "rounds": variant_rounds[v],
                "solves": variant_solves[v],
                "total": variant_total[v],
                "all_declined": variant_all_declined[v],
                "weight": weights[v],
            }
            for v in VARIANT_ORDER
        },
        "selection_mode": selection_mode,
        "selected_variant": selected_variant,
        "changes": changes,
    }


def build_feedback(
    puzzle: dict,
    day: list[dict],
    *,
    clue_variant: str,
    variant_weights: dict[str, float],
    selection_mode: str,
    changes_applied: list[str],
) -> dict[str, Any]:
    """Build the data/feedback/<date>.json record after a round completes."""
    articles_by_url = {str(a["url"]): a for a in day}
    plays = puzzle.get("plays") or []

    personas_summary = {
        p["persona"]: {
            "words_solved": p["words_solved"],
            "gave_up": p["gave_up"],
        }
        for p in plays
    }

    words_feedback: list[dict[str, Any]] = []
    newly_defective_clues: list[dict[str, str]] = []
    newly_banned_shapes: list[str] = []

    for w in puzzle["words"]:
        wid = w["id"]
        ans = str(w["answer"]).upper()
        clue_text = str(w["clue"])
        src_url = str((w.get("source") or {}).get("url") or "")
        body = str((articles_by_url.get(src_url) or {}).get("body") or "")

        word_outcomes: dict[str, str] = {}
        wrong_guesses: dict[str, list[str]] = {}
        for p in plays:
            who = p["persona"]
            outcome_entry = next(
                (o for o in p.get("outcomes") or [] if o["word"] == wid),
                None,
            )
            word_outcomes[who] = outcome_entry["result"] if outcome_entry else "no_answer"
            misses = [
                a["guess"]
                for a in p.get("attempts") or []
                if a["word"] == wid and a["guess"] and a["guess"] != ans
            ]
            if misses:
                wrong_guesses[who] = misses
                for g in misses:
                    if is_guess_closer_to_clue(g, ans, clue_text, body):
                        if not any(
                            d["word"] == ans and d["guess"] == g
                            for d in newly_defective_clues
                        ):
                            newly_defective_clues.append(
                                {
                                    "word": ans,
                                    "clue": clue_text,
                                    "guess": g,
                                    "persona": who,
                                    "reason": f"wrong guess '{g}' matched clue/article closer than '{ans}'",
                                }
                            )
                        shape = clues.clue_shape(clue_text)
                        if shape not in newly_banned_shapes:
                            newly_banned_shapes.append(shape)

        if word_outcomes and all(r == "no_answer" for r in word_outcomes.values()):
            shape = clues.clue_shape(clue_text)
            if shape not in newly_banned_shapes:
                newly_banned_shapes.append(shape)

        words_feedback.append(
            {
                "id": wid,
                "answer": ans,
                "topic": w["topic"],
                "clue": clue_text,
                "clue_variant": clue_variant,
                "outcomes": word_outcomes,
                "wrong_guesses": wrong_guesses,
            }
        )

    return {
        "news_date": puzzle["news_date"],
        "clue_variant": clue_variant,
        "selection_mode": selection_mode,
        "clue_variant_weights": variant_weights,
        "personas": personas_summary,
        "words": words_feedback,
        "clue_defects": newly_defective_clues,
        "banned_shapes": newly_banned_shapes,
        "changes_applied": changes_applied,
    }


def _select_initial_pool(eligible: list[dict]) -> list[dict]:
    """Order eligible candidates preferring topic variety (including `other`)."""
    by_topic: dict[str, list[dict]] = {}
    for cand in eligible:
        by_topic.setdefault(cand["topic"], []).append(cand)

    ordered: list[dict] = []
    topic_order = ("sports", "entertainment", "current_affairs", "other")
    idx = 0
    while True:
        added = False
        for topic in topic_order:
            bucket = by_topic.get(topic)
            if bucket and idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def _weakest_index(chosen: list[dict], pool_rank: dict[str, int]) -> int:
    """Pick the weakest slot to drop when a grid fails to pack."""
    return max(
        range(len(chosen)),
        key=lambda i: (chosen[i]["length"] > 7, chosen[i]["length"], pool_rank[chosen[i]["answer"]]),
    )


def write_puzzle(
    date: str,
    day: list[dict],
    candidates: list[dict],
    *,
    history: list[dict] | None = None,
    llm: Any = None,
    puzzle_id: str | None = None,
    cache_dir: Path | str | None = None,
    provider: str | None = None,
    model: str | None = None,
    budget: clues.ClueCallBudget | None = None,
    max_attempts: int = MAX_GRID_ATTEMPTS,
) -> dict:
    """Select 8 unused candidates (including `other`), pack a 9x9 grid, and write clues."""
    date_cls.fromisoformat(date)
    articles_by_url = {str(a["url"]): a for a in day}
    plan = analyze_history(history)
    excluded = plan["used_answers"]
    selected_variant = plan["selected_variant"]
    banned_shapes = plan["banned_shapes"]

    eligible = [
        c
        for c in candidates
        if GRID_MIN_LEN <= int(c["length"]) <= GRID_MAX_LEN
        and int(c["paragraph_index"]) >= 0
        and str(c["article_url"]) in articles_by_url
        and str(c["published_date"]) == date
        and str(c["answer"]).upper() not in excluded
    ]
    if len(eligible) < WORDS_NEEDED:
        raise ValueError(
            f"Need at least {WORDS_NEEDED} grid-eligible candidates for {date}, found {len(eligible)}"
        )

    ordered = _select_initial_pool(eligible)
    pool_rank = {c["answer"]: i for i, c in enumerate(ordered)}
    chosen = ordered[:WORDS_NEEDED]
    cursor = WORDS_NEEDED

    last_error = "no attempts executed"
    for attempt in range(1, max_attempts + 1):
        answers = [c["answer"] for c in chosen]
        placement = grid.build_grid(answers)
        if placement is None:
            last_error = f"build_grid failed on attempt {attempt}: {answers}"
            if cursor >= len(ordered):
                break
            drop_idx = _weakest_index(chosen, pool_rank)
            chosen[drop_idx] = ordered[cursor]
            cursor += 1
            continue

        cand_by_answer = {c["answer"]: c for c in chosen}
        words = []
        clue_failed_answer: str | None = None
        for w in placement["words"]:
            ans = w["answer"]
            cand = cand_by_answer[ans]
            article = articles_by_url[cand["article_url"]]
            try:
                clue = clues.write_clue(
                    cand,
                    article,
                    llm=llm,
                    cache_dir=cache_dir,
                    provider=provider,
                    model=model,
                    variant=selected_variant,
                    banned_shapes=banned_shapes,
                    budget=budget,
                )
            except ValueError as exc:
                last_error = str(exc)
                clue_failed_answer = ans
                break

            words.append(
                {
                    **w,
                    "clue": clue,
                    "topic": cand["topic"],
                    "source": {
                        "title": article["title"],
                        "url": article["url"],
                        "published_date": article["published_date"],
                    },
                }
            )

        if clue_failed_answer is not None:
            if cursor >= len(ordered):
                break
            drop_idx = next(
                i for i, c in enumerate(chosen) if c["answer"] == clue_failed_answer
            )
            chosen[drop_idx] = ordered[cursor]
            cursor += 1
            continue

        puzzle = {
            "puzzle_id": puzzle_id or f"day-{date}",
            "news_date": date,
            "grid": placement["grid"],
            "words": words,
            "plays": [],
        }
        non_play_errors = [
            err for err in check_puzzle.check(puzzle) if err != "need one play per persona"
        ]
        if non_play_errors:
            raise ValueError(
                f"Generated puzzle for {date} failed checker: {non_play_errors}"
            )
        return puzzle

    raise RuntimeError(
        f"Could not build a valid puzzle for {date} after {max_attempts} attempts: {last_error}"
    )
