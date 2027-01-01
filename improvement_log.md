# Improvement Log

Generated automatically by `uv run python improvement_log.py` from `data/feedback/*.json`.

| Date | Clue variant | sports_fan | entertainment_fan | current_affairs_fan | Changes applied from prior rounds |
|---|---|---:|---:|---:|---|
| 2026-12-26 | `fact_action` | 6/8 | 6/8 | 6/8 | Baseline round (no history); selected 'fact_action' |
| 2026-12-27 | `fact_action` | 1/8 | 5/8 | 4/8 | Excluded 8 previously used answer(s); Weighted clue variants {'fact_action': 1.0, 'role_context': 0.63, 'number_detail': 0.63}; selected 'fact_action' |
| 2026-12-28 | `fact_action` | 8/8 | 6/8 | 6/8 | Excluded 16 previously used answer(s); Excluded defective answer(s): NATIVE, STORE; Weighted clue variants {'fact_action': 1.0, 'role_context': 0.852, 'number_detail': 0.852}; selected 'fact_action' |
| 2026-12-29 | `fact_action` | 0/8 | 4/8 | 0/8 | Excluded 24 previously used answer(s); Excluded defective answer(s): NATIVE, STORE; Weighted clue variants {'fact_action': 1.0, 'role_context': 0.723, 'number_detail': 0.723}; selected 'fact_action' |
| 2026-12-30 | `fact_action` | 8/8 | 8/8 | 5/8 | Excluded 32 previously used answer(s); Excluded defective answer(s): NATIVE, STORE; Weighted clue variants {'fact_action': 1.0, 'role_context': 0.922, 'number_detail': 0.922}; selected 'fact_action' |

## Cumulative feedback signals

- Unique answers used: **40**
- Defective answers flagged: `STORE` (wrong guess 'PARIS' matched clue/article closer than 'STORE'), `NATIVE` (wrong guess 'BATTLE' matched clue/article closer than 'NATIVE')
- Banned clue shapes (all 3 personas declined): none
