from __future__ import annotations

import base64
import json
import mimetypes
import os
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

from .types import AgentOutput, TaskContext


load_dotenv()


def _content_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text", ""))
            else:
                parts.append(getattr(part, "text", ""))
        return "".join(parts).strip()
    if isinstance(content, str):
        return content.strip()
    return ""


def _fallback_payload(observation: str = "") -> Dict[str, Any]:
    return {
        "overall_score": 0.5,
        "goal_alignment": 0.5,
        "detail_preservation": 0.5,
        "artifact_penalty": 0.0,
        "observation": observation,
        "next_actions": ["Set OPENROUTER_BASE_URL and OPENROUTER_API_KEY for multimodal evaluation"],
    }


class EvalAgent:
    def __init__(self, text_model: str | None = None, image_model: str | None = None) -> None:
        base_url = os.getenv("OPENROUTER_BASE_URL")
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not base_url or not api_key:
            self.client = None
        else:
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.text_model = text_model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        self.image_model = image_model or os.getenv("OPENROUTER_IMAGE_MODEL", self.text_model)

    def _to_data_url(self, path: str) -> str:
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    def run(self, ctx: TaskContext) -> AgentOutput:
        if not ctx.exec_result.get("output_image"):
            return AgentOutput(status="failed", payload={}, error="No output image to evaluate")

        if self.client is None:
            return AgentOutput(status="success", payload=_fallback_payload())

        prompt = (
            f"Evaluate if generated image meets goal: {ctx.user_prompt}. "
            "Return ONLY valid JSON with keys: overall_score, goal_alignment, detail_preservation, artifact_penalty, observation, next_actions. "
            "Use numbers from 0 to 1 for scores. observation must be a short string. next_actions must be an array of strings."
        )
        image_path = ctx.exec_result.get("output_image")
        image_data_url = self._to_data_url(image_path)

        try:
            image_resp = self.client.chat.completions.create(
                model=self.image_model,
                messages=[
                    {"role": "system", "content": "You are an image quality evaluator. Return only JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                        ],
                    },
                ],
                temperature=0.1,
            )
            image_choice = image_resp.choices[0] if getattr(image_resp, "choices", None) else None
            content = _content_text(image_choice.message) if image_choice else ""
            if not content:
                return AgentOutput(status="success", payload=_fallback_payload())
            try:
                payload = json.loads(content)
            except Exception:
                return AgentOutput(status="success", payload=_fallback_payload(content))
            return AgentOutput(
                status="success",
                payload={
                    "overall_score": float(payload.get("overall_score", 0.5)),
                    "goal_alignment": float(payload.get("goal_alignment", 0.5)),
                    "detail_preservation": float(payload.get("detail_preservation", 0.5)),
                    "artifact_penalty": float(payload.get("artifact_penalty", 0.0)),
                    "observation": str(payload.get("observation", "")),
                    "next_actions": payload.get("next_actions", ["Tune edge strength", "Adjust color quantization levels"]),
                    "image_model": self.image_model,
                },
            )
        except Exception as e:
            return AgentOutput(status="failed", payload={}, error=str(e))
