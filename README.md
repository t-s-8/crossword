# crossword-engine

Daily 9×9 news crossword generator, multi-persona evaluator, and feedback-driven clue selector built in Python with `requests`, `feedparser`, `groq`, and `pytest`.

## What the assignment asked for

Turn one day of live RSS news into a valid 9×9 crossword (8 connected answers, no 2-letter runs, grounded non-leaking clues, exact source provenance), evaluate it across three fixed personas (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) with different beat access and miss limits (3, 4, 6), log every round's outcomes, and use feedback from earlier rounds to adjust future rounds before a final run on three unseen days.

## How to run

```bash
# Install dependencies (Python >= 3.11)
uv sync

# Configure environment (copy template; never commit .env)
cp .env.example .env
```

Required / supported `.env` keys:

| Key | Purpose | Example |
|---|---|---|
| `GROQ_API_KEY` | API key for Groq clue generation | *(secret)* |
| `GEMINI_API_KEY` | API key for Google Gemini player (`GOOGLE_API_KEY` also accepted) | *(secret)* |
| `LLM_PROVIDER_CLUES` | Provider for clue generation (`groq` or `google`) | `groq` |
| `LLM_PROVIDER_PLAYER` | Provider for player (`groq` or `google`) | `google` |
| `LLM_MODEL_CLUES` / `GROQ_MODEL` | Model ID for clue generation | `openai/gpt-oss-120b` |
| `LLM_MODEL_PLAYER` / `GROQ_PLAYER_MODEL` / `GOOGLE_PLAYER_MODEL` | Model ID for player (falls back to clue model if unset) | `gemini-3.5-flash-lite` |

Common commands:

```bash
# Capture and validate live RSS snapshots before feeds age out
uv run python capture.py 2026-12-31 2027-01-01

# Generate and play the N most recent days ending yesterday (IST)
uv run python run.py --rounds 5 --max-clue-calls 80 --max-player-calls 240

# Or run explicit dates
uv run python run.py --dates 2026-12-26,2026-12-27,2026-12-28,2026-12-29,2026-12-30

# Validate generated puzzles with the official checker
uv run python check_puzzle.py puzzles/*.json

# Regenerate the improvement log from data/feedback/*.json
uv run python improvement_log.py

# Run the test suite
uv run pytest -v
```

Output files are named by news date (`puzzles/<YYYY-MM-DD>.json`), written atomically (`tempfile` + `fsync` + `os.replace`). Daily news snapshots are cached in `data/days/<YYYY-MM-DD>.json`, feedback records in `data/feedback/<YYYY-MM-DD>.json`, and LLM responses in `cache/` (gitignored; kept locally so reruns reuse cached responses).

## Models and why they are different families

- **Creator (clues):** `groq` / `openai/gpt-oss-120b` (temperature `0`)
- **Player:** `google` / `gemini-3.5-flash-lite` (temperature `0`)

Using separate model families avoids self-recognition/self-preference bias between clue writer and solver, and keeps free-tier rate-limit buckets independent. Every call runs through `llm.py` with retry and exponential backoff on `429`, `5xx`, and transient connection/SSL/timeout errors (up to 6 attempts: 2s, 4s, 8s, 16s, 32s, capped at 60s).

The player cache key includes `prompt_version` (`PROMPT_VERSION = "v4"` in `player.py`), `provider`, `model`, `persona`, `clue`, `pattern`, `context_sha256`, `retry`, and `must_guess`, so prompt, template, or model changes never silently replay old cached answers.

## Knowledge boundary and redaction (what the code actually does)

- **Answer field:** stripped before the player sees any puzzle (`build_redacted_puzzle`).
- **Titles:** redacted of all puzzle answers and obvious inflected forms for every article cited by the puzzle.
- **Bodies:** included only for articles matching the persona's beat (`sports`, `entertainment`, or `current_affairs`). Cross-beat answers appearing inside those bodies are redacted; answers belonging to the persona's own beat remain unredacted inside own-beat bodies.
- **Other topic:** kept in the candidate pool (not filtered out).

## How to read the numbers

Each play reports `words_solved` out of 8, `gave_up` (true when consecutive misses reach the persona's limit: `sports_fan=3`, `entertainment_fan=4`, `current_affairs_fan=6`), and `outcomes` covering all 8 words (`solved`, `wrong`, `no_answer`). Declines (`NO_ANSWER`) are capped at 2 per play, record `guess: ""` in `attempts`, and count toward the miss streak rather than being hidden; after 2 declines, the player must submit a pattern-matching guess.

## Improvement log

`improvement_log.md` is generated directly from `data/feedback/*.json` by:

```bash
uv run python improvement_log.py
```

Across rounds, `creator.py` excludes previously used answers, logs clue defects when a wrong guess matches the clue/article closer than the stored answer (keeping the answer in the pool and banning the clue shape), bans clue shapes declined by all three personas, and forces exploration across all three clue variants (`fact_action`, `role_context`, `number_detail`) once each before exploiting the highest-scoring variant.

## Known limits

- **`fact_action` and `role_context` each ran once:** with 5 rounds total and forced exploration across 3 variants, only `number_detail` was run more than once (3 rounds). Day difficulty varies with article count (5 articles on 26–27 Dec vs 40 on 30 Dec), so the variant score jump cannot be attributed solely to the clue variant.
- **No logistic-regression difficulty model (`model.py`) yet:** the creator currently adapts via answer non-reuse, clue-defect/all-declined shape banning, and explore-then-exploit variant selection, not fitted per-persona feature weights.
- **Calibration target vs. live scores:** the brief targets 5–6 solved out of 8 per persona; the 5 completed rounds averaged 6.4 (`sports_fan`), 6.4 (`entertainment_fan`), and 6.0 (`current_affairs_fan`), sitting slightly above the target on rounds 3–5. Puzzles were not tuned to force scores into range.
- **Clue-defect detection is a lexical heuristic:** `is_guess_closer_to_clue()` uses sentence token overlap, capitalization, and token distance, which can miss subtle factual mismatches and can occasionally flag valid guesses on loosely phrased clues.
- **Cross-beat body redaction is token-based:** it redacts exact answers and common English inflections (`s`/`es`/`ed`/`ing`/`er`/`ic`/`ical`/`ian`/`ly`/`'s`), not paraphrases or synonyms.
- **Free-tier quotas and latency:** Groq free tier caps models at 100 RPD; Gemini free tier throttles bursts via RPM 429s handled by exponential backoff. `cache/` is gitignored, so a fresh clone requires API keys to regenerate responses.
- **No web UI or final unseen-day run yet:** `2026-12-31` and `2027-01-01` news snapshots are already captured in `data/days/`; `2027-01-02` still needs to be captured before the 3-day final run.
