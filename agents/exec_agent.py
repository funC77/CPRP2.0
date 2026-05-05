from __future__ import annotations

import os
import traceback
from typing import Dict

from .types import AgentOutput, TaskContext


class ExecAgent:
    def __init__(self, work_dir: str = "runs") -> None:
        self.work_dir = work_dir
        os.makedirs(self.work_dir, exist_ok=True)

    def run(self, ctx: TaskContext) -> AgentOutput:
        round_dir = os.path.join(self.work_dir, ctx.task_id, f"round_{ctx.round}")
        os.makedirs(round_dir, exist_ok=True)

        code_path = os.path.join(round_dir, "generated.py")
        output_path = os.path.join(round_dir, "output.png")

        with open(code_path, "w", encoding="utf-8") as f:
            f.write(ctx.code)

        scope: Dict[str, object] = {}
        try:
            exec(ctx.code, scope)
            fn = scope.get("transform")
            if not callable(fn):
                return AgentOutput(status="failed", payload={"code_path": code_path}, error="transform function not found")
            params = ctx.params or {}
            fn(ctx.input_image_path, output_path, params)
            if not os.path.exists(output_path):
                return AgentOutput(status="failed", payload={"code_path": code_path}, error="output image not generated")
            return AgentOutput(status="success", payload={"output_image": output_path, "code_path": code_path})
        except Exception as e:
            return AgentOutput(
                status="failed",
                payload={"code_path": code_path},
                error=f"{e}\n{traceback.format_exc()}",
            )
