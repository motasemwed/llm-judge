from typing import Dict, Tuple

from .schemas import Task, ModelOutput, JudgeScore
from .prompt_builder import PromptBuilder
from .judge_interface import LLMJudge
from .judge_parser import parse_pointwise_judge_output
from .rubric_loader import load_rubric_from_yaml


class JudgeService:
    """
    High-level service for running LLM-based evaluations
    (pointwise & pairwise).

    IMPORTANT:
    - Pairwise winner is computed from TWO independent pointwise evaluations.
    - This removes position bias (A vs B) completely.
    """

    def __init__(
        self,
        rubric_path: str = "configs/rubric.yaml",
        model_name: str = "gpt-4o-mini",
    ):
        self.rubric = load_rubric_from_yaml(rubric_path)
        self.builder = PromptBuilder(self.rubric)
        self.judge = LLMJudge(model_name=model_name)

        # Default weights (you can tune later)
        self.weights = {
            "correctness": 0.4,
            "clarity": 0.3,
            "instruction_following": 0.3,
        }

    # =================================================
    # POINTWISE
    # =================================================
    def judge_pointwise(
        self,
        task: Task,
        output: ModelOutput
    ) -> JudgeScore:
        """
        Run a full pointwise evaluation pipeline.
        """
        messages = self.builder.build_pointwise(task, output)
        result = self.judge.judge(messages)

        score = parse_pointwise_judge_output(result["raw_text"])
        return score

    # =================================================
    # INTERNAL: SCORING
    # =================================================
    def _weighted_score(self, scores: Dict[str, float]) -> float:
        """
        Compute weighted score from rubric dimensions.
        Missing keys default to 0.
        """
        total = 0.0
        for k, w in self.weights.items():
            total += float(scores.get(k, 0.0)) * float(w)
        return total

    def _format_reason(
        self,
        score_a: JudgeScore,
        score_b: JudgeScore,
        final_a: float,
        final_b: float,
        winner_id: str,
        loser_id: str
    ) -> str:
        """
        Build a human-readable reason based on numeric differences.
        """
        diffs = {}
        for k in self.weights.keys():
            diffs[k] = float(score_a.scores.get(k, 0.0)) - float(score_b.scores.get(k, 0.0))

        # Pick top 2 dimensions that helped the winner most
        if winner_id == "Model_A":
            sorted_dims = sorted(diffs.items(), key=lambda x: x[1], reverse=True)
        else:
            sorted_dims = sorted(diffs.items(), key=lambda x: x[1])

        top_dims = [d for d, v in sorted_dims[:2]]

        return (
            f"{winner_id} wins by weighted score. "
            f"{winner_id}={final_a:.2f}, {loser_id}={final_b:.2f}. "
            f"Key advantages: {top_dims[0]}, {top_dims[1]}."
        )

    # =================================================
    # PAIRWISE (FINAL, FAIR)
    # =================================================
    def judge_pairwise(
        self,
        task: Task,
        output_a: ModelOutput,
        output_b: ModelOutput
    ) -> Dict[str, str]:
        """
        Fair pairwise:
        - Evaluate A pointwise
        - Evaluate B pointwise
        - Compare numerically (weighted)
        - Return winner/loser/reason
        """

        score_a = self.judge_pointwise(task, output_a)
        score_b = self.judge_pointwise(task, output_b)

        final_a = self._weighted_score(score_a.scores)
        final_b = self._weighted_score(score_b.scores)

        if final_a > final_b:
            winner = output_a.model_id
            loser = output_b.model_id
            reason = self._format_reason(score_a, score_b, final_a, final_b, winner, loser)
        elif final_b > final_a:
            winner = output_b.model_id
            loser = output_a.model_id
            # swap for reason formatting so it describes winner properly
            reason = self._format_reason(score_b, score_a, final_b, final_a, winner, loser)
        else:
            # tie-breaker: higher correctness wins; if still tie -> A wins deterministically
            corr_a = float(score_a.scores.get("correctness", 0.0))
            corr_b = float(score_b.scores.get("correctness", 0.0))

            if corr_a > corr_b:
                winner = output_a.model_id
                loser = output_b.model_id
                reason = (
                    f"Tie on weighted score ({final_a:.2f}). "
                    f"Tie-breaker correctness favors {winner}."
                )
            elif corr_b > corr_a:
                winner = output_b.model_id
                loser = output_a.model_id
                reason = (
                    f"Tie on weighted score ({final_b:.2f}). "
                    f"Tie-breaker correctness favors {winner}."
                )
            else:
                winner = output_a.model_id
                loser = output_b.model_id
                reason = (
                    f"Exact tie on weighted score and correctness "
                    f"({final_a:.2f}). Defaulting to {winner}."
                )

        return {
            "winner_model_id": winner,
            "loser_model_id": loser,
            "reason": reason
        }
