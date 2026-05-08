"""Constraint-satisfaction task: scheduling, assignment, and boolean SAT.

Problems are loaded from a YAML file (variable domains + symbolic constraints,
the natural shape for scheduling / staffing / resource problems) or from a
DIMACS CNF file (raw boolean SAT). Both feed into a single :class:`CspProblem`
schema and a single :class:`CspTask`. Users who want richer SAT authoring can
compile their constraint language with `cnfc <https://github.com/aaw/cnfc>`_
and load the resulting DIMACS file.

Reward shape is dense: a fully-satisfying valid assignment scores ``1.0``,
partial assignments score by fraction of constraints satisfied, malformed
assignments score ``invalid_reward``, and unparseable responses score
``unparseable_reward``. ES needs the partial-credit gradient — without it the
reward is mostly flat at the floor and the population provides no signal.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuro_llm.task import Example, PromptTask
from neuro_llm.tasks._expr import ExpressionError, SafeExpression

DomainValue = bool | int | float | str

_BUNDLED_PROBLEMS = Path(__file__).parent / "data" / "csp" / "examples.yaml"
_JSON_OBJECT_PATTERN = re.compile(r"\{[^{}]*\}", re.DOTALL)


class CspProblem(BaseModel):
    """A single constraint-satisfaction instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    description: str = ""
    variables: dict[str, list[DomainValue]] = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_constraints_compile(self) -> CspProblem:
        for raw in self.constraints:
            try:
                expression = SafeExpression(raw)
            except ExpressionError as exc:
                raise ValueError(f"problem {self.id!r}: {exc}") from None
            unknown = expression.variables() - self.variables.keys()
            if unknown:
                raise ValueError(
                    f"problem {self.id!r}: constraint {raw!r} references "
                    f"unknown variables {sorted(unknown)}"
                )
        for name, domain in self.variables.items():
            if not domain:
                raise ValueError(f"problem {self.id!r}: variable {name!r} has empty domain")
        return self


class CspLoader:
    """Loads :class:`CspProblem` lists from YAML or DIMACS files.

    DIMACS clauses are translated to symbolic ``or`` expressions over boolean
    variables ``x1..xN`` so the same evaluator handles both authoring routes.
    """

    @classmethod
    def from_yaml(cls, path: Path | str) -> list[CspProblem]:
        document = yaml.safe_load(Path(path).read_text())
        if not isinstance(document, list):
            raise ValueError(
                f"{path}: expected a YAML list of problems, got {type(document).__name__}"
            )
        return [CspProblem.model_validate(item) for item in document]

    @classmethod
    def from_dimacs(cls, path: Path | str) -> list[CspProblem]:
        path = Path(path)
        return [cls._parse_dimacs(path.read_text(), problem_id=path.stem)]

    @classmethod
    def auto(cls, path: Path | str) -> list[CspProblem]:
        suffix = Path(path).suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return cls.from_yaml(path)
        if suffix in {".cnf", ".dimacs"}:
            return cls.from_dimacs(path)
        raise ValueError(
            f"unrecognized problem file extension {Path(path).suffix!r}; "
            "expected .yaml, .yml, .cnf, or .dimacs"
        )

    @classmethod
    def bundled(cls) -> list[CspProblem]:
        return cls.from_yaml(_BUNDLED_PROBLEMS)

    @staticmethod
    def _parse_dimacs(text: str, problem_id: str) -> CspProblem:
        num_vars: int | None = None
        literals: list[int] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("c"):
                continue
            if line.startswith("p"):
                parts = line.split()
                if len(parts) < 4 or parts[1].lower() != "cnf":
                    raise ValueError(f"DIMACS header malformed: {line!r}")
                num_vars = int(parts[2])
                continue
            literals.extend(int(token) for token in line.split())
        if num_vars is None:
            raise ValueError("DIMACS file missing 'p cnf <vars> <clauses>' header")

        clauses: list[list[int]] = []
        current: list[int] = []
        for literal in literals:
            if literal == 0:
                clauses.append(current)
                current = []
            else:
                current.append(literal)
        if current:
            raise ValueError("DIMACS body ends without trailing 0")

        return CspProblem(
            id=problem_id,
            description=f"DIMACS CNF: {num_vars} variables, {len(clauses)} clauses",
            variables={f"x{i}": [True, False] for i in range(1, num_vars + 1)},
            constraints=[_clause_to_expression(clause) for clause in clauses],
        )


class CspTask(PromptTask):
    """LLM solves CSP / SAT problems by emitting a JSON variable assignment."""

    def __init__(
        self,
        problems: Sequence[CspProblem] | None = None,
        *,
        max_new_tokens: int = 256,
        invalid_reward: float = -0.5,
        unparseable_reward: float = -1.0,
    ) -> None:
        loaded = tuple(problems) if problems is not None else tuple(CspLoader.bundled())
        if not loaded:
            raise ValueError("CspTask requires at least one problem")
        self._problems = loaded
        self._compiled: dict[str, list[SafeExpression]] = {
            problem.id: [SafeExpression(c) for c in problem.constraints] for problem in loaded
        }
        self._max_new_tokens = max_new_tokens
        self._invalid_reward = invalid_reward
        self._unparseable_reward = unparseable_reward

    @property
    def problems(self) -> tuple[CspProblem, ...]:
        return self._problems

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    @property
    def system_prompt(self) -> str | None:
        return (
            "You are a constraint satisfaction solver. Given variables with allowed "
            "values and a list of constraints that must all be true simultaneously, "
            "return a JSON object mapping every variable to one of its allowed values. "
            "Output ONLY the JSON object — no prose, no markdown fences."
        )

    def examples(self) -> list[Example]:
        return [
            Example(prompt=self._render_prompt(p), target=p.id, meta={"problem_id": p.id})
            for p in self._problems
        ]

    def reward(self, example: Example, response: str) -> float:
        problem = self._problem_by_id(example.meta["problem_id"])
        assignment = self._extract_assignment(response)
        if assignment is None:
            return self._unparseable_reward
        if not self._is_in_domain(assignment, problem):
            return self._invalid_reward
        constraints = self._compiled[problem.id]
        if not constraints:
            return 1.0
        satisfied = sum(1 for c in constraints if self._is_truthy(c, assignment))
        return satisfied / len(constraints)

    def best_possible_score(self) -> float:
        return 1.0

    def _problem_by_id(self, pid: str) -> CspProblem:
        for problem in self._problems:
            if problem.id == pid:
                return problem
        raise KeyError(pid)

    def _render_prompt(self, problem: CspProblem) -> str:
        lines: list[str] = []
        if problem.description:
            lines.append(f"Problem: {problem.description}")
            lines.append("")
        lines.append("Variables (each must take exactly one of its allowed values):")
        for name, domain in problem.variables.items():
            domain_str = ", ".join(json.dumps(v) for v in domain)
            lines.append(f"  {name}: [{domain_str}]")
        lines.append("")
        lines.append("Constraints (every one must hold simultaneously):")
        for index, constraint in enumerate(problem.constraints, start=1):
            lines.append(f"  {index}. {constraint}")
        lines.append("")
        sample = {name: domain[0] for name, domain in problem.variables.items()}
        lines.append(f"Reply with ONLY a JSON object, for example: {json.dumps(sample)}")
        return "\n".join(lines)

    @staticmethod
    def _extract_assignment(response: str) -> dict[str, Any] | None:
        for raw in reversed(_JSON_OBJECT_PATTERN.findall(response)):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _is_in_domain(assignment: Mapping[str, Any], problem: CspProblem) -> bool:
        if assignment.keys() != problem.variables.keys():
            return False
        return all(value in problem.variables[name] for name, value in assignment.items())

    @staticmethod
    def _is_truthy(constraint: SafeExpression, env: Mapping[str, Any]) -> bool:
        try:
            return bool(constraint.evaluate(env))
        except ExpressionError:
            return False


def _clause_to_expression(literals: list[int]) -> str:
    if not literals:
        return "False"
    parts = [f"x{abs(literal)}" if literal > 0 else f"not x{abs(literal)}" for literal in literals]
    return " or ".join(parts)


__all__ = ["CspLoader", "CspProblem", "CspTask", "DomainValue"]
