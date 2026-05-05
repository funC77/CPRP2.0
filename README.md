# 多Agent图像算法自动化系统

一个基于多 Agent 协作的图像处理自动化系统：用户用自然语言描述需求并上传图像，系统会自动检索方法、生成代码、执行变换、评估结果，并在评分未达标时迭代优化，最终给出处理后的图像。

## 系统架构

系统由一个 **Controller** 编排四个专职 Agent，构成 `检索 → 生成 → 执行 → 评估 → 反馈` 的闭环。

```
                     ┌──────────────────┐
 user prompt + image │  ControllerAgent │  迭代调度 + 历史记录
                     └────────┬─────────┘
                              │
        ┌─────────────────────┼─────────────────────────┐
        ▼                     ▼                         ▼
 ┌──────────────┐    ┌────────────────┐         ┌──────────────┐
 │RetrievalAgent│ →  │  CodegenAgent  │  →  →   │  ExecAgent   │
 │  Tavily 检索 │    │ OpenRouter LLM │         │ 运行 transform│
 └──────────────┘    └────────────────┘         └──────┬───────┘
                                                       ▼
                                              ┌──────────────┐
                                              │  EvalAgent   │  多模态评分
                                              └──────┬───────┘
                                                     │ 未达标 → 反馈下一轮
                                                     ▼
                                                  最终结果
```

### 各模块职责

| 模块 | 文件 | 职责 |
| --- | --- | --- |
| ControllerAgent | [controller/controller_agent.py](controller/controller_agent.py) | 调度四个 Agent，控制迭代轮次、停滞检测、历史持久化 |
| RetrievalAgent | [agents/retrieval_agent.py](agents/retrieval_agent.py) | 调用 Tavily 搜索图像算法方法，结果落盘缓存到 `retrieval_cache.json` |
| CodegenAgent | [agents/codegen_agent.py](agents/codegen_agent.py) | 通过 OpenRouter 调用大模型，生成只依赖 cv2/PIL/numpy 的 `transform()` 函数 |
| ExecAgent | [agents/exec_agent.py](agents/exec_agent.py) | 在 `runs/<task_id>/round_<n>/` 下落盘代码并执行，产出 output 图像 |
| EvalAgent | [agents/eval_agent.py](agents/eval_agent.py) | 用多模态模型（默认 `bytedance-seed/seedream-4.5`）打分并给出改进建议 |
| Web | [app/main.py](app/main.py) | FastAPI 服务 + SSE 流式推送 + Jinja2 前端模板 |

## 环境要求

- Python 3.10+
- 操作系统：Windows / macOS / Linux

依赖见 [requirements.txt](requirements.txt)：
```
fastapi, uvicorn, openai, python-dotenv, requests, pillow, opencv-python, numpy
```

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env`：

```env
# OpenRouter 默认配置（用于代码生成与图像评估）
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=qwen/qwen-turbo
OPENROUTER_IMAGE_MODEL=bytedance-seed/seedream-4.5

# Tavily 配置（用于检索方法）
TAVILY_API_KEY=your_tavily_key
```

> 缺失 `OPENROUTER_*` 时 EvalAgent 会回退到默认评分（0.5）；缺失 `TAVILY_API_KEY` 时检索步骤会失败，但已缓存的查询仍可命中。

### 3. 启动服务
```bash
python -m app.main
# 或
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

打开浏览器访问 [http://localhost:8000](http://localhost:8000) 即可使用前端界面。

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 主交互页面 |
| POST | `/chat/start` | 用已有图像路径启动任务（JSON：`user_prompt`, `input_image_path`） |
| POST | `/chat/start-upload` | 上传图像 + 启动任务，**SSE 流式**推送每个 Agent 的实时进度 |
| POST | `/chat/auto-optimize` | 自动迭代优化（含连续 2 轮无显著提升则提前停止） |
| POST | `/chat/feedback` | 用户对结果反馈 `accept` / 重试建议 |
| GET | `/chat/history` | 历史任务列表（来自 `task_history.json`） |
| GET | `/chat/status/{task_id}` | 查询单个任务状态 |
| GET | `/chat/file?path=...` | 取回服务器上的图像文件 |


## 迭代逻辑

`run_once` / `optimize` 会按以下规则进行多轮：

1. 调用 `RetrievalAgent` 一次，结果在轮次间复用。
2. 每轮依次执行 `Codegen → Exec → Eval`，任一步失败则中止本轮。
3. 若 `overall_score >= target_score`（默认 0.85）则成功结束。
4. 否则把 `next_actions` 拼接到下一轮的 prompt 上，迭代直到达到 `max_rounds`（默认 5）。
5. `optimize` 额外做 **停滞检测**：连续 2 轮提升小于 `min_delta`（默认 0.01）即提前停止，并返回历史中最高分结果。

## 目录结构

```
mycprp/
├── agents/                  # 四个专职 Agent
│   ├── retrieval_agent.py
│   ├── codegen_agent.py
│   ├── exec_agent.py
│   ├── eval_agent.py
│   └── types.py             # TaskContext / AgentOutput / AgentEvent
├── controller/
│   └── controller_agent.py  # 调度核心
├── app/
│   ├── main.py              # FastAPI 入口
│   └── templates/
│       └── index.html
├── runs/                    # 每个任务每轮的代码与输出图像
├── uploads/                 # 用户上传的原图
├── state/                   # 预留状态目录
├── retrieval_cache.json     # Tavily 检索缓存
├── task_history.json        # 任务历史持久化
├── requirements.txt
└── .env                     # 
```
