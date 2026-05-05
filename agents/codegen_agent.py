from __future__ import annotations

import json
import os
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

from .types import AgentOutput, TaskContext


load_dotenv()

CODE_SYSTEM_PROMPT = """You are a code generation agent for image processing.
Return only valid JSON with keys: code, default_params, param_space.
Use only cv2, PIL, numpy unless requested otherwise.
Define function: transform(input_path: str, output_path: str, params: dict) -> None
"""


class CodegenAgent:
    def __init__(self, model: str | None = None) -> None:
        base_url = os.getenv("OPENROUTER_BASE_URL")
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not base_url or not api_key:
            self.client = None
        else:
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

    def run(self, ctx: TaskContext) -> AgentOutput:
        if self.client is None:
            return AgentOutput(status="failed", payload={}, error="OPENROUTER_BASE_URL or OPENROUTER_API_KEY missing")

        retrieval_hint = ctx.retrieval.get("result", {}).get("methods", [])
        repair_hint = ctx.exec_result.get("error", "")

        user_prompt = (
            f"User goal: {ctx.user_prompt}\n"
            f"Retrieved hints: {retrieval_hint}\n"
            f"Previous error: {repair_hint}\n"
            "Generate robust image transform code now."
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": CODE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            content = (resp.choices[0].message.content or "").strip()
            content = content.replace("```json", "").replace("```", "").strip()
            data = json.loads(content)
            return AgentOutput(status="success", payload=data)
        except Exception as e:
            return AgentOutput(status="failed", payload={}, error=str(e))
