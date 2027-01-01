# Improvement Log

Generated automatically by `uv run python improvement_log.py` from `data/feedback/*.json`.

| Date | Clue variant | Mode | sports_fan | entertainment_fan | current_affairs_fan | Changes applied from prior rounds |
|---|---|---|---:|---:|---:|---|
| 2026-12-26 | `fact_action` | explore | 5/8 | 6/8 | 4/8 | Forced exploration (1/3): trying 'fact_action' before exploiting |
| 2026-12-27 | `role_context` | explore | 6/8 | 6/8 | 5/8 | Excluded 8 previously used answer(s); Forced exploration (2/3): trying 'role_context' before exploiting |
| 2026-12-28 | `number_detail` | explore | 7/8 | 6/8 | 6/8 | Excluded 16 previously used answer(s); Logged 2 clue defect(s) for rewrite (ALBUMS->DELUXE, NATIVE->BATTLE); kept answers in pool; Banned 3 clue shape(s) (concept a, deluxe musical, native american); Forced exploration (3/3): trying 'number_detail' before exploiting |
| 2026-12-29 | `number_detail` | exploit | 7/8 | 7/8 | 7/8 | Excluded 24 previously used answer(s); Logged 3 clue defect(s) for rewrite (ALBUMS->DELUXE, NATIVE->BATTLE, HISTORY->SECONDS); kept answers in pool; Banned 4 clue shape(s) (concept a, deluxe musical, native american, the label); Exploiting 'number_detail' (19/24, 79.2% solve rate, weights {'fact_action': 0.735, 'role_context': 0.826, 'number_detail': 1.0}) after exploring all 3 variants |
| 2026-12-30 | `number_detail` | exploit | 7/8 | 7/8 | 8/8 | Excluded 32 previously used answer(s); Logged 3 clue defect(s) for rewrite (ALBUMS->DELUXE, NATIVE->BATTLE, HISTORY->SECONDS); kept answers in pool; Banned 4 clue shape(s) (concept a, deluxe musical, native american, the label); Exploiting 'number_detail' (40/48, 83.3% solve rate, weights {'fact_action': 0.664, 'role_context': 0.746, 'number_detail': 1.0}) after exploring all 3 variants |

## Variant exploration summary

| Variant | Rounds run | Solves / Attempts | Solve rate | All-3 declined | Relative weight |
|---|---:|---:|---:|---:|---:|
| `fact_action` | 1 | 15/24 | 62.5% | 0 | 0.624 |
| `role_context` | 1 | 17/24 | 70.8% | 1 | 0.701 |
| `number_detail` | 3 | 62/72 | 86.1% | 0 | 1.0 |

Next selected variant: **`number_detail`** (exploit).

## Cumulative feedback signals

- Unique answers used: **40**
- Clue defects flagged (answers kept in pool, clue shape rewritten):
  - `ALBUMS`: clue "Deluxe musical releases that can boost chart positions, as seen with Taylor Swift's 2025 follow‑up." drew wrong guess `DELUXE`
  - `NATIVE`: clue 'Concept: a person belonging to the Tulalip tribe highlighted as the first to earn an NCAA Division I basketball scholarship.' drew wrong guess `BATTLE`
  - `HISTORY`: clue 'The label given to the athlete’s under‑two‑hour marathon, despite finishing second by 11 seconds.' drew wrong guess `SECONDS`
- Banned clue shapes: `concept a|long`, `deluxe musical|long`, `native american|long`, `the label|long`
