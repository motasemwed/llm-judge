from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Any


# -----------------------------
# Evaluation Modes
# -----------------------------
EvalMode = Literal["pointwise", "pairwise", "ranking"]


# -----------------------------
# Rubric Definitions
# -----------------------------
@dataclass(frozen=True)
class RubricCriterion:
    key: str
    description: str
    scale_min: int = 1
    scale_max: int = 5
    weight: float = 1.0


@dataclass(frozen=True)
class Rubric:
    name: str
    criteria: List[RubricCriterion]

    def validate(self) -> None:
        if not self.criteria:
            raise ValueError("Rubric must contain at least one criterion.")

        keys = [c.key for c in self.criteria]
        if len(keys) != len(set(keys)):
            raise ValueError("Rubric criterion keys must be unique.")

        for c in self.criteria:
            if c.scale_min >= c.scale_max:
                raise ValueError(f"Invalid scale for criterion '{c.key}'.")
            if c.weight <= 0:
                raise ValueError(f"Weight must be positive for '{c.key}'.")


# -----------------------------
# Task & Model Output
# -----------------------------
@dataclass(frozen=True)
class Task:
    task_id: str
    task_type: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelOutput:
    task_id: str
    model_id: str
    answer: str
    generation_params: Dict[str, Any] = field(default_factory=dict)


# -----------------------------
# Judge Results
# -----------------------------
@dataclass(frozen=True)
class JudgeScore:
    scores: Dict[str, float]
    final_score: float
    justification: str


@dataclass(frozen=True)
class PointwiseJudgeResult:
    task_id: str
    model_id: str
    mode: EvalMode
    score: JudgeScore
    raw_output: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PairwiseJudgeResult:
    task_id: str
    mode: EvalMode
    winner_model_id: str
    loser_model_id: str
    reason: str
    raw_output: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankingJudgeResult:
    task_id: str
    mode: EvalMode
    ranking: List[str]
    rationale: str
    raw_output: str
    metadata: Dict[str, Any] = field(default_factory=dict)
