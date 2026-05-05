from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List

from agents.codegen_agent import CodegenAgent
from agents.eval_agent import EvalAgent
from agents.exec_agent import ExecAgent
from agents.retrieval_agent import RetrievalAgent
from agents.types import TaskContext, context_to_dict


class ControllerAgent:
    def __init__(self) -> None:
        self.retrieval = RetrievalAgent()
        self.codegen = CodegenAgent()
        self.exec_agent = ExecAgent()
        self.eval_agent = EvalAgent()
        self.history_path = "task_history.json"
        self.tasks: Dict[str, TaskContext] = {}
        self._history: List[Dict[str, Any]] = self._load_history()

    def _load_history(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.history_path):
            return []
        try:
            with open(self.history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _save_history(self) -> None:
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self._history, f, ensure_ascii=False, indent=2)

    def _record(self, ctx: TaskContext) -> None:
        self.tasks[ctx.task_id] = ctx
        self._history.append(context_to_dict(ctx))
        self._save_history()

    def run_once(
        self,
        user_prompt: str,
        input_image_path: str,
        system_context: Dict[str, Any] | None = None,
        target_score: float = 0.85,
        max_rounds: int = 5,
        event_callback: Callable[[TaskContext], None] | None = None,
    ) -> TaskContext:
        ctx = TaskContext(
            user_prompt=user_prompt,
            input_image_path=input_image_path,
            system_context=system_context or {},
        )
        retrieval = self.retrieval.run(ctx)
        ctx.retrieval = retrieval.payload
        ctx.add_event("RetrievalAgent", retrieval.status, retrieval.error or "retrieved")
        if event_callback:
            event_callback(ctx)

        for round_idx in range(1, max_rounds + 1):
            ctx.round = round_idx
            ctx = self._run_round(ctx, event_callback)
            if ctx.eval_result:
                score = float(ctx.eval_result.get("overall_score", 0.0))
                if score >= target_score:
                    ctx.add_event("Controller", "success", f"target score {target_score} reached at round {round_idx}")
                    if event_callback:
                        event_callback(ctx)
                    break
                next_actions = ctx.eval_result.get("next_actions", [])
                if next_actions and round_idx < max_rounds:
                    ctx.user_prompt = f"{user_prompt}\nPrevious score: {score:.2f}\nSuggestions: {', '.join(next_actions)}"
            else:
                break
        self._record(ctx)
        return ctx

    def _run_round(self, ctx: TaskContext, event_callback: Callable[[TaskContext], None] | None = None) -> TaskContext:
        codegen = self.codegen.run(ctx)
        ctx.code = codegen.payload.get("code", "")
        ctx.params = codegen.payload.get("default_params", {})
        ctx.add_event("CodegenAgent", codegen.status, codegen.error or "code generated")
        if event_callback:
            event_callback(ctx)
        if codegen.status != "success":
            return ctx

        exec_result = self.exec_agent.run(ctx)
        ctx.exec_result = exec_result.payload | ({"error": exec_result.error} if exec_result.error else {})
        ctx.output_image_path = ctx.exec_result.get("output_image", "")
        ctx.add_event("ExecAgent", exec_result.status, exec_result.error or "executed")
        if event_callback:
            event_callback(ctx)
        if exec_result.status != "success":
            return ctx

        eval_result = self.eval_agent.run(ctx)
        ctx.eval_result = eval_result.payload
        ctx.add_event("EvalAgent", eval_result.status, eval_result.error or "evaluated")
        if event_callback:
            event_callback(ctx)
        return ctx

    def optimize(
        self,
        user_prompt: str,
        input_image_path: str,
        target_score: float = 0.85,
        max_rounds: int = 5,
        min_delta: float = 0.01,
        system_context: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        ctx = TaskContext(
            user_prompt=user_prompt,
            input_image_path=input_image_path,
            system_context=system_context or {},
        )
        best: Dict[str, Any] | None = None
        last_best = 0.0
        stagnant = 0
        results: List[Dict[str, Any]] = []

        retrieval = self.retrieval.run(ctx)
        ctx.retrieval = retrieval.payload
        ctx.add_event("RetrievalAgent", retrieval.status, retrieval.error or "retrieved")

        for round_idx in range(1, max_rounds + 1):
            ctx.round = round_idx
            codegen = self.codegen.run(ctx)
            ctx.code = codegen.payload.get("code", "")
            ctx.params = codegen.payload.get("default_params", {})
            ctx.add_event("CodegenAgent", codegen.status, codegen.error or "code generated")
            if codegen.status != "success":
                break

            exec_result = self.exec_agent.run(ctx)
            ctx.exec_result = exec_result.payload | ({"error": exec_result.error} if exec_result.error else {})
            ctx.output_image_path = ctx.exec_result.get("output_image", "")
            ctx.add_event("ExecAgent", exec_result.status, exec_result.error or "executed")
            if exec_result.status != "success":
                results.append({"round": round_idx, "status": "exec_failed", "error": exec_result.error})
                continue

            eval_result = self.eval_agent.run(ctx)
            ctx.eval_result = eval_result.payload
            score = float(eval_result.payload.get("overall_score", 0.0))
            ctx.add_event("EvalAgent", eval_result.status, eval_result.error or f"score={score}")

            candidate = {
                "round": round_idx,
                "score": score,
                "code": ctx.code,
                "params": ctx.params,
                "output_image": ctx.exec_result.get("output_image", ""),
                "eval_result": ctx.eval_result,
            }
            results.append(candidate)
            if best is None or score > float(best["score"]):
                best = candidate

            if score >= target_score:
                break

            improvement = score - last_best
            if improvement < min_delta:
                stagnant += 1
            else:
                stagnant = 0
            last_best = max(last_best, score)
            if stagnant >= 2:
                break

            ctx.user_prompt = f"{user_prompt}\nPrevious best score: {best['score']}\nSuggestions: {', '.join(eval_result.payload.get('next_actions', []))}"

        if best is None:
            best = {"round": 0, "score": 0.0, "code": "", "params": {}, "output_image": "", "eval_result": {}}

        self.tasks[ctx.task_id] = ctx
        self._history.append(context_to_dict(ctx))
        self._save_history()
        return {"task_id": ctx.task_id, "best": best, "history": results, "stop_reason": "target_or_limit"}

    def feedback(self, task_id: str, decision: str, suggestions: str = "") -> TaskContext:
        ctx = self.tasks[task_id]
        ctx.feedback = {"decision": decision, "suggestions": suggestions}
        if decision.lower().startswith("accept"):
            ctx.add_event("Controller", "success", "accepted")
            self._record(ctx)
            return ctx

        ctx.round += 1
        if suggestions:
            ctx.user_prompt = f"{ctx.user_prompt}\nUser suggestions: {suggestions}"
        ctx.exec_result = {"error": suggestions}
        ctx.add_event("Controller", "running", "retry requested")
        return self._run_round(ctx)

    def get_history(self) -> List[Dict[str, Any]]:
        return self._history

    def get_task(self, task_id: str) -> Dict[str, Any]:
        ctx = self.tasks[task_id]
        return context_to_dict(ctx)
