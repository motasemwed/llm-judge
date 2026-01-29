import yaml
from typing import List

from .schemas import Rubric, RubricCriterion


def load_rubric_from_yaml(path: str) -> Rubric:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    criteria: List[RubricCriterion] = []
    for c in data["criteria"]:
        criteria.append(
            RubricCriterion(
                key=c["key"],
                description=c["description"],
                scale_min=c.get("scale_min", 1),
                scale_max=c.get("scale_max", 5),
                weight=c.get("weight", 1.0),
            )
        )

    rubric = Rubric(
        name=data["name"],
        criteria=criteria
    )
    rubric.validate()
    return rubric
