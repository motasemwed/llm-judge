from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict

from core.schemas import Task, ModelOutput
from core.judge_service import JudgeService


# -------------------------------------------------
# FastAPI App
# -------------------------------------------------
app = FastAPI(
    title="LLM Judge API",
    description="LLM-based evaluation service (pointwise & pairwise).",
    version="1.1.0"
)

# -------------------------------------------------
# CORS Middleware
# -------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------
# Initialize Judge Service
# -------------------------------------------------
judge_service = JudgeService()


# -------------------------------------------------
# Request / Response Models
# -------------------------------------------------
class TaskIn(BaseModel):
    task_id: str
    task_type: str
    prompt: str


class ModelOutputIn(BaseModel):
    task_id: str
    model_id: str
    answer: str


# ---------- Pointwise ----------
class JudgeRequest(BaseModel):
    task: TaskIn
    output: ModelOutputIn


class JudgeResponse(BaseModel):
    scores: Dict[str, float]
    final_score: float
    justification: str


# ---------- Pairwise ----------
class PairwiseRequest(BaseModel):
    task: TaskIn
    output_a: ModelOutputIn
    output_b: ModelOutputIn


class PairwiseResponse(BaseModel):
    winner_model_id: str
    loser_model_id: str
    reason: str


# -------------------------------------------------
# API Endpoints
# -------------------------------------------------
@app.post("/judge/pointwise", response_model=JudgeResponse)
def judge_pointwise(req: JudgeRequest):
    try:
        task = Task(
            task_id=req.task.task_id,
            task_type=req.task.task_type,
            prompt=req.task.prompt,
        )

        output = ModelOutput(
            task_id=req.output.task_id,
            model_id=req.output.model_id,
            answer=req.output.answer,
        )

        score = judge_service.judge_pointwise(task, output)

        return JudgeResponse(
            scores=score.scores,
            final_score=score.final_score,
            justification=score.justification,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/judge/pairwise", response_model=PairwiseResponse)
def judge_pairwise(req: PairwiseRequest):
    try:
        task = Task(
            task_id=req.task.task_id,
            task_type=req.task.task_type,
            prompt=req.task.prompt,
        )

        output_a = ModelOutput(
            task_id=req.output_a.task_id,
            model_id=req.output_a.model_id,
            answer=req.output_a.answer,
        )

        output_b = ModelOutput(
            task_id=req.output_b.task_id,
            model_id=req.output_b.model_id,
            answer=req.output_b.answer,
        )

        result = judge_service.judge_pairwise(task, output_a, output_b)

        return PairwiseResponse(
            winner_model_id=result["winner_model_id"],
            loser_model_id=result["loser_model_id"],
            reason=result["reason"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
