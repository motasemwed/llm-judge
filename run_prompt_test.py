from core.schemas import Task, ModelOutput
from core.prompt_builder import PromptBuilder
from core.rubric_loader import load_rubric_from_yaml
from core.judge_interface import LLMJudge


# -------------------------------------------------
# Load Rubric
# -------------------------------------------------
rubric = load_rubric_from_yaml("configs/rubric.yaml")

# -------------------------------------------------
# Initialize Prompt Builder
# -------------------------------------------------
builder = PromptBuilder(rubric)

# -------------------------------------------------
# Define Task
# -------------------------------------------------
task = Task(
    task_id="t1",
    task_type="qa",
    prompt="Explain in simple terms why data leakage is dangerous in machine learning."
)

# -------------------------------------------------
# Simulated Model Output
# -------------------------------------------------
output = ModelOutput(
    task_id="t1",
    model_id="Model_A",
    answer=(
        "Data leakage happens when information from the test set "
        "is accidentally used during training, which makes the model "
        "appear more accurate than it really is and fail in real-world use."
    )
)

# -------------------------------------------------
# Build Judge Prompt
# -------------------------------------------------
messages = builder.build_pointwise(task, output)

print("===== SYSTEM PROMPT =====")
print(messages["system"])
print("\n===== USER PROMPT =====")
print(messages["user"])

# -------------------------------------------------
# Run LLM Judge (REAL API CALL)
# -------------------------------------------------
judge = LLMJudge()

result = judge.judge(messages)

print("\n===== JUDGE RAW OUTPUT =====")
print(result["raw_text"])

from core.judge_parser import parse_pointwise_judge_output

parsed = parse_pointwise_judge_output(result["raw_text"])

print("\n===== PARSED JUDGE SCORE =====")
print(parsed)
