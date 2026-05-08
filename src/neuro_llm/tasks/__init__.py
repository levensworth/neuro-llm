"""Bundled tasks. Each task module is self-contained and may be copied to start a new task."""

from neuro_llm.tasks.csp import CspLoader, CspProblem, CspTask, DomainValue
from neuro_llm.tasks.tic_tac_toe import (
    Board,
    MoveParser,
    MoveQuality,
    TicTacToeTask,
)

__all__ = [
    "Board",
    "CspLoader",
    "CspProblem",
    "CspTask",
    "DomainValue",
    "MoveParser",
    "MoveQuality",
    "TicTacToeTask",
]
