"""Bounded backtracking 9x9 crossword grid builder."""

from __future__ import annotations

import random
import re

import check_puzzle

SIZE = check_puzzle.SIZE
WORDS = check_puzzle.WORDS
DIRECTIONS = (("across", 0, 1), ("down", 1, 0))
STAGE1_RESTARTS = 40
STAGE1_NODES = 40_000
STAGE2_RESTARTS = 40
STAGE2_NODES = 80_000


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < SIZE and 0 <= c < SIZE


def _is_empty(board: list[list[str]], r: int, c: int) -> bool:
    return not _in_bounds(r, c) or board[r][c] == "#"


def _is_connected(board: list[list[str]]) -> bool:
    cells = {
        (r, c)
        for r in range(SIZE)
        for c in range(SIZE)
        if board[r][c] != "#"
    }
    if not cells:
        return False
    seen: set[tuple[int, int]] = set()
    todo = [next(iter(cells))]
    while todo:
        r, c = todo.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        todo.extend(((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)))
    return seen == cells


def _has_only_valid_runs(board: list[list[str]], word_set: set[str]) -> bool:
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == "#":
                continue
            for _, dr, dc in DIRECTIONS:
                if _is_empty(board, r - dr, c - dc) and not _is_empty(
                    board, r + dr, c + dc
                ):
                    chars = []
                    y, x = r, c
                    while not _is_empty(board, y, x):
                        chars.append(board[y][x])
                        y += dr
                        x += dc
                    if len(chars) == 2 or "".join(chars) not in word_set:
                        return False
    return True


def _extract_grid_words(board: list[list[str]]) -> list[dict]:
    words: list[dict] = []
    n = 0
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == "#":
                continue
            starts = []
            for d, dr, dc in DIRECTIONS:
                if _is_empty(board, r - dr, c - dc) and not _is_empty(
                    board, r + dr, c + dc
                ):
                    chars = []
                    y, x = r, c
                    while not _is_empty(board, y, x):
                        chars.append(board[y][x])
                        y += dr
                        x += dc
                    starts.append((d, "".join(chars)))
            if starts:
                n += 1
                for d, ans in starts:
                    words.append(
                        {
                            "id": f"{n}{d[0].upper()}",
                            "direction": d,
                            "row": r + 1,
                            "col": c + 1,
                            "answer": ans,
                        }
                    )
    return words


def _placeholder_clue(answer: str) -> str:
    clue = "Placeholder clue."
    if answer.lower() in re.sub(r"[^a-z]", "", clue.lower()):
        return "---"
    return clue


def _validate_with_checker(grid_strings: list[str], words: list[dict]) -> bool:
    dummy_words = [
        {
            **w,
            "clue": _placeholder_clue(w["answer"]),
            "topic": "other",
            "source": {
                "title": "Placeholder",
                "url": "https://example.com/placeholder",
                "published_date": "2026-12-31",
            },
        }
        for w in words
    ]
    dummy_plays = []
    for persona, limit in check_puzzle.LIMIT.items():
        attempts = [{"word": w["id"], "guess": ""} for w in words[:limit]]
        dummy_plays.append(
            {
                "persona": persona,
                "attempts": attempts,
                "gave_up": len(attempts) >= limit,
                "words_solved": 0,
            }
        )
    puzzle = {
        "puzzle_id": "grid-check",
        "news_date": "2026-12-31",
        "grid": grid_strings,
        "words": dummy_words,
        "plays": dummy_plays,
    }
    return check_puzzle.check(puzzle) == []


def _candidate_placements(
    board: dict[tuple[int, int], str],
    word: str,
    letter_positions: dict[str, list[int]],
    occupied: list[tuple[int, int, str]],
    min_r: int,
    max_r: int,
    min_c: int,
    max_c: int,
) -> list[tuple[int, int, list[tuple[int, int, str]], int, int, int, int]]:
    """Return legal crossing placements that fit within a 9x9 bounding box.

    Rejects placements that touch existing cells at either endpoint or
    orthogonally along newly written cells (which would create a 2-letter run
    or any maximal run not in the placed word list).
    """
    wlen = len(word)
    seen: set[tuple[str, int, int]] = set()
    moves: list[tuple[int, int, list[tuple[int, int, str]], int, int, int, int]] = []
    cur_span = (max_r - min_r) + (max_c - min_c)

    for oy, ox, letter in occupied:
        idxs = letter_positions.get(letter)
        if not idxs:
            continue
        for idx in idxs:
            for d, dr, dc in DIRECTIONS:
                r = oy - dr * idx
                c = ox - dc * idx
                key = (d, r, c)
                if key in seen:
                    continue
                seen.add(key)

                end_r = r + dr * (wlen - 1)
                end_c = c + dc * (wlen - 1)
                nmr = r if r < min_r else min_r
                nxr = end_r if end_r > max_r else max_r
                nmc = c if c < min_c else min_c
                nxc = end_c if end_c > max_c else max_c
                if nxr - nmr >= SIZE or nxc - nmc >= SIZE:
                    continue
                if (r - dr, c - dc) in board or (end_r + dr, end_c + dc) in board:
                    continue

                pdr, pdc = dc, dr
                ok = True
                written: list[tuple[int, int, str]] = []
                for i, ch in enumerate(word):
                    y, x = r + dr * i, c + dc * i
                    cur = board.get((y, x))
                    if cur is None:
                        if (y - pdr, x - pdc) in board or (y + pdr, x + pdc) in board:
                            ok = False
                            break
                        written.append((y, x, ch))
                    elif cur != ch:
                        ok = False
                        break

                if ok and written:
                    crossings = wlen - len(written)
                    bbox_add = (nxr - nmr) + (nxc - nmc) - cur_span
                    moves.append((-crossings, bbox_add, written, nmr, nxr, nmc, nxc))

    moves.sort(key=lambda item: (item[0], item[1]))
    return moves


def _search(
    ordered: list[str],
    letter_pos: dict[str, dict[str, list[int]]],
    max_restarts: int,
    node_budget: int,
    branch_all: bool,
) -> list[list[str]] | None:
    first = ordered[0]
    rest = ordered[1:]
    per_restart = max(500, node_budget // max_restarts)
    seed_prefix = "full" if branch_all else "fast"

    for restart in range(max_restarts):
        rng = random.Random(f"{seed_prefix}|{restart}|" + "|".join(ordered))
        board: dict[tuple[int, int], str] = {(0, i): ch for i, ch in enumerate(first)}
        occupied: list[tuple[int, int, str]] = [
            (0, i, ch) for i, ch in enumerate(first)
        ]
        nodes = 0

        def backtrack(
            remaining: list[str],
            min_r: int,
            max_r: int,
            min_c: int,
            max_c: int,
        ) -> bool:
            nonlocal nodes
            if not remaining:
                return True
            if nodes >= per_restart:
                return False

            options = []
            for wi, word in enumerate(remaining):
                moves = _candidate_placements(
                    board,
                    word,
                    letter_pos[word],
                    occupied,
                    min_r,
                    max_r,
                    min_c,
                    max_c,
                )
                if moves:
                    options.append((moves[0][0], moves[0][1], len(moves), wi, moves))

            if not options:
                return False

            if restart == 0:
                options.sort()
            elif restart % 3 == 0:
                options.sort(key=lambda item: (item[0], item[1], rng.random()))
            else:
                rng.shuffle(options)

            selected = options if (branch_all or len(remaining) <= 3) else options[:2]
            for _, _, _, wi, moves in selected:
                nxt = remaining[:wi] + remaining[wi + 1 :]
                if restart % 2 == 1:
                    moves = moves[:]
                    rng.shuffle(moves)
                for _, _, written, nmr, nxr, nmc, nxc in moves:
                    if nodes >= per_restart:
                        return False
                    nodes += 1
                    for y, x, ch in written:
                        board[(y, x)] = ch
                        occupied.append((y, x, ch))
                    if backtrack(nxt, nmr, nxr, nmc, nxc):
                        return True
                    for y, x, _ in written:
                        del board[(y, x)]
                        occupied.pop()
            return False

        if backtrack(list(rest), 0, 0, 0, len(first) - 1):
            min_r = min(y for y, _ in board)
            min_c = min(x for _, x in board)
            grid_board = [["#" for _ in range(SIZE)] for _ in range(SIZE)]
            for (y, x), ch in board.items():
                grid_board[y - min_r][x - min_c] = ch
            return grid_board

    return None


def build_grid(answers: list[str]) -> dict | None:
    """Build a valid 9x9 crossword grid for 8 unique answers, or return None."""
    if not isinstance(answers, list) or len(answers) != WORDS:
        return None
    normalized = []
    for raw in answers:
        if not isinstance(raw, str):
            return None
        w = raw.upper()
        if not re.fullmatch(r"[A-Z]+", w):
            return None
        if len(w) < 3 or len(w) > SIZE:
            return None
        normalized.append(w)
    if len(set(normalized)) != WORDS:
        return None

    ordered = sorted(normalized, key=lambda w: (-len(w), w))
    word_set = set(ordered)
    letter_pos: dict[str, dict[str, list[int]]] = {}
    for w in ordered:
        positions: dict[str, list[int]] = {}
        for idx, ch in enumerate(w):
            positions.setdefault(ch, []).append(idx)
        letter_pos[w] = positions

    board = _search(
        ordered, letter_pos, STAGE1_RESTARTS, STAGE1_NODES, branch_all=False
    )
    if board is None:
        board = _search(
            ordered, letter_pos, STAGE2_RESTARTS, STAGE2_NODES, branch_all=True
        )
    if board is None:
        return None
    if not _is_connected(board) or not _has_only_valid_runs(board, word_set):
        return None

    grid_strings = ["".join(row) for row in board]
    words = _extract_grid_words(board)
    if not _validate_with_checker(grid_strings, words):
        return None

    return {"grid": grid_strings, "words": words}
