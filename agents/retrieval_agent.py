from __future__ import annotations

import json
import os
from typing import Any, Dict

import requests

from .types import AgentOutput, TaskContext


class RetrievalAgent:
    def __init__(self, cache_path: str = "retrieval_cache.json") -> None:
        self.cache_path = cache_path
        self._cache: Dict[str, Any] = self._load_cache()

    def _load_cache(self) -> Dict[str, Any]:
        if not os.path.exists(self.cache_path):
            return {}
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_cache(self) -> None:
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)

    def run(self, ctx: TaskContext) -> AgentOutput:
        query = f"image algorithm for: {ctx.user_prompt}"
        if query in self._cache:
            result = self._cache[query]
            return AgentOutput(status="success", payload={"query": query, "result": result, "cached": True})

        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            return AgentOutput(status="failed", payload={}, error="TAVILY_API_KEY not set")

        url = "https://api.tavily.com/search"
        body = {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
        }
        try:
            r = requests.post(url, json=body, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            return AgentOutput(status="failed", payload={}, error=str(e))

        structured = {
            "methods": [item.get("title", "") for item in data.get("results", [])],
            "references": [item.get("url", "") for item in data.get("results", [])],
            "raw": data,
        }
        self._cache[query] = structured
        self._save_cache()
        return AgentOutput(status="success", payload={"query": query, "result": structured, "cached": False})
