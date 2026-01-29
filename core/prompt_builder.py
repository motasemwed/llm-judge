from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .schemas import (
    EvalMode,
    ModelOutput,
    Rubric,
    Task,
)


# -------------------------------------------------
# Prompt Builder Configuration
# -------------------------------------------------
@dataclass
class PromptBuilderConfig:
    system_role: str = (
        "You are a strict, fair, and unbiased evaluator (LLM-Judge). "
        "You must follow the rubric exactly. "
        "Do not reveal chain-of-thought or hidden reasoning. "
        "Return ONLY valid JSON that matches the required schema."
    )
    language: str = "en"


# -------------------------------------------------
# Prompt Builder
# -------------------------------------------------
class PromptBuilder:
    """
    Builds prompts for the LLM-Judge in three evaluation modes:
    - pointwise: score one model answer
    - pairwise: choose the better of two answers
    - ranking: rank multiple answers
    """

    def __init__(self, rubric: Rubric, config: Optional[PromptBuilderConfig] = None):
        rubric.validate()
        self.rubric = rubric
        self.config = config or PromptBuilderConfig()

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _rubric_text(self) -> str:
        lines = [
            f"Rubric Name: {self.rubric.name}",
            "Evaluation Criteria:"
        ]
        for c in self.rubric.criteria:
            lines.append(
                f"- {c.key}: {c.description} "
                f"(scale {c.scale_min}-{c.scale_max}, weight={c.weight})"
            )
        return "\n".join(lines)

    # -----------------------------
    # Pointwise Evaluation
    # -----------------------------
    def build_pointwise(
        self,
        task: Task,
        output: ModelOutput
    ) -> Dict[str, str]:
        mode: EvalMode = "pointwise"

        schema_description = {
            "task_id": "string",
            "model_id": "string",
            "scores": {c.key: "number" for c in self.rubric.criteria},
            "final_score": "number",
            "justification": "string"
        }

        user_prompt = f"""
MODE: {mode}

TASK_ID: {task.task_id}
TASK_TYPE: {task.task_type}

TASK PROMPT:
{task.prompt}

MODEL_ID: {output.model_id}
MODEL ANSWER:
{output.answer}

{self._rubric_text()}

Rules:
- Score EACH criterion using its numeric scale.
- final_score must be a weighted average based on rubric weights.
- Do not favor answer length unless justified by rubric criteria.
- justification must be short and reference the rubric.
- Do NOT include extra fields.

Return JSON with this exact schema:
{schema_description}
"""

        return {
            "system": self.config.system_role,
            "user": user_prompt.strip()
        }

    # -----------------------------
    # Pairwise Evaluation
    # -----------------------------
    def build_pairwise(
        self,
        task: Task,
        a: ModelOutput,
        b: ModelOutput
    ) -> Dict[str, str]:
        mode: EvalMode = "pairwise"

        schema_description = {
            "task_id": "string",
            "winner_model_id": "string",
            "loser_model_id": "string",
            "reason": "string"
        }

        user_prompt = f"""
MODE: {mode}

TASK_ID: {task.task_id}
TASK_TYPE: {task.task_type}

TASK PROMPT:
{task.prompt}

ANSWER A (model_id={a.model_id}):
{a.answer}

ANSWER B (model_id={b.model_id}):
{b.answer}

{self._rubric_text()}

Rules:
- Select EXACTLY ONE winner.
- Base the decision strictly on the rubric.
- Be robust to answer order and length.
- reason must briefly cite the most important criteria.
- Do NOT include extra fields.

Return JSON with this exact schema:
{schema_description}
"""

        return {
            "system": self.config.system_role,
            "user": user_prompt.strip()
        }

    # -----------------------------
    # Ranking Evaluation
    # -----------------------------
    def build_ranking(
        self,
        task: Task,
        outputs: List[ModelOutput]
    ) -> Dict[str, str]:
        if len(outputs) < 2:
            raise ValueError("Ranking evaluation requires at least two model outputs.")

        mode: EvalMode = "ranking"

        schema_description = {
            "task_id": "string",
            "ranking": ["model_id_1", "model_id_2", "..."],
            "rationale": "string"
        }

        answers_block = []
        for idx, out in enumerate(outputs, start=1):
            answers_block.append(
                f"ANSWER {idx} (model_id={out.model_id}):\n{out.answer}"
            )

        # ✅ FIX: no backslash inside f-string expression
        answers_text = "\n\n".join(answers_block)

        user_prompt = f"""
MODE: {mode}

TASK_ID: {task.task_id}
TASK_TYPE: {task.task_type}

TASK PROMPT:
{task.prompt}

{answers_text}

{self._rubric_text()}

Rules:
- Produce a strict total order from BEST to WORST.
- Be robust to answer order and length.
- rationale should explain the top choice and key differences.
- Do NOT include extra fields.

Return JSON with this exact schema:
{schema_description}
"""

        return {
            "system": self.config.system_role,
            "user": user_prompt.strip()
        }
