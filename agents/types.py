from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
import uuid


@dataclass
class AgentEvent:
    round: int
    agent: str
    status: str
    summary: str


@dataclass
class TaskContext:
    user_prompt: str
    input_image_path: str
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    round: int = 1
    retrieval: Dict[str, Any] = field(default_factory=dict)
    code: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    exec_result: Dict[str, Any] = field(default_factory=dict)
    eval_result: Dict[str, Any] = field(default_factory=dict)
    feedback: Dict[str, Any] = field(default_factory=dict)
    events: List[AgentEvent] = field(default_factory=list)
    system_context: Dict[str, Any] = field(default_factory=dict)
    output_image_path: str = ""

    def add_event(self, agent: str, status: str, summary: str) -> None:
        self.events.append(AgentEvent(round=self.round, agent=agent, status=status, summary=summary))


@dataclass
class AgentOutput:
    status: str
    payload: Dict[str, Any]
    error: Optional[str] = None


def context_to_dict(ctx: TaskContext) -> Dict[str, Any]:
    return asdict(ctx)

