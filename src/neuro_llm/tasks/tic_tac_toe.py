"""Tic-tac-toe move-quality task — the educational entry-point demo.

Each example is a board where it's X's turn. The LLM responds with one move;
the reward grades it on a tactical scale (winning > blocking > strategic >
legal > illegal > unparseable). Graded rather than win/loss because a small
base model rarely wins, leaving ES with no signal to optimize.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum

from neuro_llm.task import Example, PromptTask

_X = "X"
_O = "O"
_EMPTY = "."
_VALID_CELLS = frozenset({_X, _O, _EMPTY})
_BOARD_SIZE = 9
_CENTER = 4
_CORNERS = frozenset({0, 2, 6, 8})
_WINNING_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


class MoveQuality(StrEnum):
    """Tactical grade assigned to a candidate move."""

    WIN = "win"
    BLOCK = "block"
    STRATEGIC = "strategic"
    LEGAL = "legal"
    ILLEGAL = "illegal"
    UNPARSEABLE = "unparseable"


_REWARD_BY_QUALITY: dict[MoveQuality, float] = {
    MoveQuality.WIN: 1.0,
    MoveQuality.BLOCK: 0.7,
    MoveQuality.STRATEGIC: 0.3,
    MoveQuality.LEGAL: 0.1,
    MoveQuality.ILLEGAL: -0.5,
    MoveQuality.UNPARSEABLE: -1.0,
}


class Board:
    """Immutable 3×3 tic-tac-toe board with tactical analysis.

    Cells are encoded as a 9-character string in row-major order: 'X', 'O', '.'.
    """

    def __init__(self, cells: str) -> None:
        if len(cells) != _BOARD_SIZE or any(cell not in _VALID_CELLS for cell in cells):
            raise ValueError(f"invalid board {cells!r}: need 9 chars from X/O/.")
        self._cells = cells

    @property
    def cells(self) -> str:
        return self._cells

    def winner(self) -> str | None:
        """Return 'X', 'O', or ``None`` if no line is complete."""
        for a, b, c in _WINNING_LINES:
            if self._cells[a] != _EMPTY and self._cells[a] == self._cells[b] == self._cells[c]:
                return self._cells[a]
        return None

    def winning_moves(self, player: str) -> set[int]:
        """Cells where ``player`` placing a mark immediately completes three-in-a-row."""
        return {idx for idx in self._empty_cells() if self._completes_line(idx, player)}

    def classify_move(self, index: int | None) -> MoveQuality:
        if index is None:
            return MoveQuality.UNPARSEABLE
        if not (0 <= index < _BOARD_SIZE) or self._cells[index] != _EMPTY:
            return MoveQuality.ILLEGAL
        if index in self.winning_moves(_X):
            return MoveQuality.WIN
        if index in self.winning_moves(_O):
            return MoveQuality.BLOCK
        if self._has_obvious_tactic_available():
            return MoveQuality.LEGAL
        if index == _CENTER or index in _CORNERS:
            return MoveQuality.STRATEGIC
        return MoveQuality.LEGAL

    def best_quality(self) -> MoveQuality:
        """Highest-scoring move quality available on the current board."""
        candidate_qualities = [self.classify_move(idx) for idx in self._empty_cells()]
        return max(candidate_qualities, key=lambda quality: _REWARD_BY_QUALITY[quality])

    def render(self) -> str:
        rows = [
            f"  {row} | " + " | ".join(self._cells[row * 3 + col] for col in range(3))
            for row in range(3)
        ]
        body = "\n  ----+---+---\n".join(rows)
        return f"      0   1   2     <- col\n{body}\n  ^\n  row"

    def _empty_cells(self) -> Iterable[int]:
        return (idx for idx, cell in enumerate(self._cells) if cell == _EMPTY)

    def _completes_line(self, index: int, player: str) -> bool:
        candidate = self._cells[:index] + player + self._cells[index + 1:]
        for a, b, c in _WINNING_LINES:
            if candidate[a] == candidate[b] == candidate[c] == player:
                return True
        return False

    def _has_obvious_tactic_available(self) -> bool:
        return bool(self.winning_moves(_X)) or bool(self.winning_moves(_O))


class MoveParser:
    """Extracts a 0–8 board index from a free-form LLM response."""

    _PAIR_PATTERN = re.compile(r"[\(\[]?\s*([0-2])\s*[,\s]\s*([0-2])\s*[\)\]]?")

    @classmethod
    def parse(cls, response: str) -> int | None:
        """Return the *last* (row, col) coordinate found, or ``None`` if absent.

        The last match is preferred because chain-of-thought outputs typically
        discuss several candidates before committing to a final answer.
        """
        matches = cls._PAIR_PATTERN.findall(response)
        if not matches:
            return None
        row, col = matches[-1]
        return int(row) * 3 + int(col)


_PROMPT_TEMPLATE = """\
You are playing tic-tac-toe as X. The board:

{board}

X = your marks, O = opponent's marks, . = empty.
Respond with exactly one line in the form:
ANSWER: (row, col)
where row and col are each 0, 1, or 2."""

_DEFAULT_BOARDS: tuple[str, ...] = (
    "XX.O....O",
    "O...X...O",
    "O.XO.X...",
    "X..OO.X..",
    ".........",
    "X.O.X.O..",
    "OXOXX..O.",
    ".X.......",
)


class TicTacToeTask(PromptTask):
    """Score the LLM's chosen next move across a curated set of board positions."""

    def __init__(
        self,
        boards: Iterable[str] | None = None,
        max_new_tokens: int = 64,
    ) -> None:
        cell_sources = tuple(boards) if boards is not None else _DEFAULT_BOARDS
        self._boards = tuple(Board(cells) for cells in cell_sources)
        self._max_new_tokens = max_new_tokens

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    @property
    def system_prompt(self) -> str | None:
        return "You are an expert tic-tac-toe player. Respond with exactly one move."

    def examples(self) -> list[Example]:
        return [
            Example(prompt=_PROMPT_TEMPLATE.format(board=board.render()), target=board.cells)
            for board in self._boards
        ]

    def reward(self, example: Example, response: str) -> float:
        board = Board(example.target)
        return _REWARD_BY_QUALITY[board.classify_move(MoveParser.parse(response))]

    def best_possible_score(self) -> float:
        """Mean reward an oracle would achieve. Useful as a ceiling for plotting."""
        return sum(_REWARD_BY_QUALITY[board.best_quality()] for board in self._boards) / len(
            self._boards
        )
