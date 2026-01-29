from core.schemas import Task, ModelOutput
from core.judge_service import JudgeService

service = JudgeService()

task = Task(
    task_id="t1",
    task_type="qa",
    prompt="Explain in simple terms why overfitting is harmful in machine learning."
)

output = ModelOutput(
    task_id="t1",
    model_id="Model_A",
    answer="Overfitting happens when a model memorizes training data instead of learning patterns, "
           "which makes it perform poorly on new data."
)

score = service.judge_pointwise(task, output)

print(score)
