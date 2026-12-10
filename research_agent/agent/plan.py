"""Plan step validation and compatibility with earlier string-only checkpoints."""

from typing import NotRequired, TypedDict

ASSIGNEES = {"supervisor", "investigate", "deep_analysis", "review", "synthesize"}


class PlanStep(TypedDict):
    task: str
    assignee: str
    requires_user_input: NotRequired[bool]
    review_claims: NotRequired[list[dict]]
    deliverable: NotRequired[dict]


def plan_step(value) -> PlanStep:
    if isinstance(value, str):
        value = {"task": value, "assignee": "supervisor"}
    if not isinstance(value, dict):
        raise ValueError("Invalid plan step")
    task, assignee = value.get("task"), value.get("assignee")
    if (
        not isinstance(task, str) or not 1 <= len(task.strip()) <= 600
        or not isinstance(assignee, str) or assignee not in ASSIGNEES
    ):
        raise ValueError("Invalid plan step")
    step: PlanStep = {"task": task.strip(), "assignee": assignee}
    if value.get("requires_user_input") is True:
        step["assignee"] = "supervisor"
        step["requires_user_input"] = True
    if assignee == "review" and isinstance(value.get("review_claims"), list):
        step["review_claims"] = value["review_claims"]
    if assignee == "synthesize" and isinstance(value.get("deliverable"), dict):
        step["deliverable"] = value["deliverable"]
    return step


def unique_steps(steps: list[PlanStep]) -> list[PlanStep]:
    unique = {}
    for step in steps:
        unique.setdefault(step["task"].casefold(), step)
    return list(unique.values())
