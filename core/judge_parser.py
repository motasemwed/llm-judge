import json
from typing import Dict

from .schemas import JudgeScore


# =================================================
# POINTWISE PARSER
# =================================================
def parse_pointwise_judge_output(raw_text: str) -> JudgeScore:
    """
    Parse pointwise judge output from LLM into JudgeScore.
    Expected JSON format:
    {
        "scores": {
            "correctness": 4,
            "clarity": 5,
            "instruction_following": 4
        },
        "final_score": 4.3,
        "justification": "..."
    }
    """

    try:
        data = json.loads(raw_text)

        return JudgeScore(
            scores=data["scores"],
            final_score=float(data["final_score"]),
            justification=data["justification"],
        )

    except Exception as e:
        raise ValueError(
            f"Failed to parse pointwise judge output.\nRaw text:\n{raw_text}"
        ) from e


# =================================================
# PAIRWISE PARSER  ✅ (THIS WAS MISSING)
# =================================================
def parse_pairwise_judge_output(raw_text: str) -> Dict[str, str]:
    """
    Parse pairwise judge output from LLM.

    Expected JSON format:
    {
        "winner_model_id": "Model_A",
        "loser_model_id": "Model_B",
        "reason": "..."
    }
    """

    try:
        data = json.loads(raw_text)

        required_keys = {
            "winner_model_id",
            "loser_model_id",
            "reason",
        }

        if not required_keys.issubset(data.keys()):
            raise ValueError(
                f"Missing keys in pairwise judge output. Found keys: {data.keys()}"
            )

        return {
            "winner_model_id": data["winner_model_id"],
            "loser_model_id": data["loser_model_id"],
            "reason": data["reason"],
        }

    except Exception as e:
        raise ValueError(
            f"Failed to parse pairwise judge output.\nRaw text:\n{raw_text}"
        ) from e
