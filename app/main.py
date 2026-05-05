from __future__ import annotations

import os
import json
import asyncio
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import AsyncGenerator

from controller.controller_agent import ControllerAgent

load_dotenv()

app = FastAPI()
controller = ControllerAgent()
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 设置模板目录（禁用缓存确保开发时模板修改即时生效）
templates = Jinja2Templates(directory="app/templates")
templates.env.auto_reload = True
templates.env.cache.clear() if hasattr(templates.env.cache, 'clear') else None

class StartRequest(BaseModel):
    user_prompt: str
    input_image_path: str

class FeedbackRequest(BaseModel):
    task_id: str
    decision: str
    suggestions: str = ""

class AutoOptimizeRequest(BaseModel):
    user_prompt: str
    input_image_path: str
    target_score: float = 0.85
    max_rounds: int = 5

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.post("/chat/start")
def start(req: StartRequest):
    ctx = controller.run_once(req.user_prompt, req.input_image_path)
    return {
        "task_id": ctx.task_id,
        "round": ctx.round,
        "code": ctx.code,
        "exec_result": ctx.exec_result,
        "eval_result": ctx.eval_result,
        "events": [e.__dict__ for e in ctx.events],
    }

@app.post("/chat/start-upload")
async def start_upload(user_prompt: str = Form(...), image: UploadFile = File(...)):
    path = os.path.join(UPLOAD_DIR, image.filename)
    with open(path, "wb") as f:
        f.write(await image.read())

    async def event_stream() -> AsyncGenerator[str, None]:
        event_queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def callback(ctx):
            event_data = {
                "task_id": ctx.task_id,
                "round": ctx.round,
                "code": ctx.code,
                "exec_result": ctx.exec_result,
                "eval_result": ctx.eval_result,
                "events": [e.__dict__ for e in ctx.events],
                "input_image_path": path,
            }
            asyncio.run_coroutine_threadsafe(event_queue.put(event_data), loop)

        async def run_task():
            ctx = await asyncio.to_thread(controller.run_once, user_prompt, path, None, 0.85, 5, callback)
            final_data = {
                "task_id": ctx.task_id,
                "round": ctx.round,
                "code": ctx.code,
                "exec_result": ctx.exec_result,
                "eval_result": ctx.eval_result,
                "events": [e.__dict__ for e in ctx.events],
                "input_image_path": path,
                "done": True,
            }
            await event_queue.put(final_data)
            await event_queue.put(None)

        asyncio.create_task(run_task())

        while True:
            data = await event_queue.get()
            if data is None:
                break
            yield f"data: {json.dumps(data)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/chat/auto-optimize")
def auto_optimize(req: AutoOptimizeRequest):
    return controller.optimize(req.user_prompt, req.input_image_path, req.target_score, req.max_rounds)

@app.post("/chat/feedback")
def feedback(req: FeedbackRequest):
    ctx = controller.feedback(req.task_id, req.decision, req.suggestions)
    return {
        "task_id": ctx.task_id,
        "round": ctx.round,
        "code": ctx.code,
        "exec_result": ctx.exec_result,
        "eval_result": ctx.eval_result,
        "feedback": ctx.feedback,
        "events": [e.__dict__ for e in ctx.events],
    }

@app.get("/chat/history")
def history():
    return {"tasks": controller.get_history()}

@app.get("/chat/status/{task_id}")
def status(task_id: str):
    return controller.get_task(task_id)

@app.get("/chat/file")
def file(path: str):
    return FileResponse(path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
