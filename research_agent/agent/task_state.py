"""Durable state for the latest research task in a conversation."""

import re
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from research_agent.agent.plan import PlanStep, plan_step, unique_steps


def resume_requested(text: str) -> bool:
    text = text.strip().strip("。！？.!?").casefold()
    return bool(re.fullmatch(
        r"继续(?:吧|做|上次(?:的)?任务|执行|任务)?|接着(?:做|查|执行)?|resume|continue(?: the task)?",
        text,
    ))


@dataclass
class TaskState:
    goal: str
    id: str = field(default_factory=lambda: str(uuid4()))
    status: str = "running"
    requirements: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    reports: list[dict] = field(default_factory=list)
    pending: list[PlanStep] = field(default_factory=list)
    active_step: PlanStep | None = None
    sources: dict[str, dict] = field(default_factory=dict)
    source_number: int = 0
    artifacts: list[dict] = field(default_factory=list)
    profile: dict = field(default_factory=dict)
    document_ids: list[str] = field(default_factory=list)
    skill_ids: list[str] = field(default_factory=list)
    disabled_builtin_skill_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.active_step = plan_step(self.active_step) if self.active_step else None
        self.pending = [plan_step(step) for step in self.pending]

    def add_requirement(self, text: str) -> None:
        if not resume_requested(text) and text != self.goal and text not in self.requirements:
            self.requirements.append(text)

    def remaining(self) -> list[PlanStep]:
        return unique_steps(([self.active_step] if self.active_step else []) + self.pending)

    def record_constraints(self, candidates) -> None:
        if not isinstance(candidates, list):
            return
        originals = [self.goal, *self.requirements]
        for text in candidates[:12]:
            if (
                isinstance(text, str) and 2 <= len(text.strip()) <= 180
                and text not in self.constraints and any(text in original for original in originals)
            ):
                self.constraints.append(text)

    def context(self, *, compact: bool = False) -> dict:
        requirements = []
        budget = 1500 if compact else 6000
        for value in reversed(self.requirements):
            if budget <= 0:
                break
            requirements.append(value[:min(budget, 1800)])
            budget -= len(requirements[-1])
        goal_limit = 2000 if compact else 5000
        goal = self.goal
        if len(goal) > goal_limit:
            goal = goal[:goal_limit * 2 // 3] + "\n…\n" + goal[-(goal_limit // 3):]
        return {
            "goal": goal,
            "user_updates": list(reversed(requirements)),
            "user_constraints": self.constraints[-8 if compact else -24:],
            "status": self.status,
            "active_step": self.active_step,
            "pending": self.remaining()[:3 if compact else 12],
        }

    def snapshot(self) -> dict:
        return asdict(self)
