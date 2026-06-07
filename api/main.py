"""
EchoMind 智能分诊系统 — FastAPI 主入口文件

本文件是整个系统的 HTTP 服务入口，承担以下职责：
  1. 在应用启动时（lifespan）初始化所有核心组件：
     - Agent 编排器（AgentOrchestrator）：多 Agent 调度大脑
     - 记忆管理器（MemoryManager）：维护用户对话历史与用户画像
     - MCP 工具管理器（MCPToolManager）：管理并调用知识库等外部工具
     - 性能监控器（PerformanceMonitor）：实时采集指标、触发告警
     - 端到端评测器（EndToEndEvaluator）：意图识别 + 对话质量评测
  2. 对外暴露 RESTful API（/chat、/chat/stream、/search、/knowledge/* 等）
  3. 提供一个交互式命令行（--cli 模式），方便本地调试

启动时会在控制台打印小熊饼干 ASCII 图案作为彩蛋。
"""

import asyncio
import logging
import os
import pathlib
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

# ── sys.path 修正 ──────────────────────────────────────────────────────────────
# 将项目根目录（即本文件的上一级目录）加入 Python 模块搜索路径。
# 原因：本文件位于 api/ 子目录，而 agents/、core/、memory/ 等包都在项目根目录下。
# 如果不做这一步，直接 `python api/main.py` 或通过 uvicorn 启动时，Python 找不到这些包。
# 必须在所有项目内部 import 之前执行，否则后续 import 会报 ModuleNotFoundError。
_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
import json
from fastapi import FastAPI, HTTPException, Response, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

# 加载 .env 文件中的环境变量（ANTHROPIC_API_KEY、REDIS_URL 等）
# 必须在读取 os.getenv() 之前调用，否则环境变量不生效
load_dotenv()

# 配置全局日志格式：时间戳 + 级别 + 模块名 + 消息
# LOG_LEVEL 默认 INFO，可通过环境变量调整（DEBUG/WARNING/ERROR）
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ASCII 艺术 Banner，应用启动时打印到控制台，增加辨识度
BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   EchoMind  v2.0     ║
   ║   智能分诊 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
# 这五个变量在模块加载时先设为 None，等 lifespan 启动后才真正赋值。
# 使用全局变量而非依赖注入，是为了让各路由函数能直接访问，避免每次请求重建对象。
# FastAPI 的路由函数是在 lifespan yield 之后才接收请求，所以此时这些变量已经初始化完毕。
_orchestrator = None   # Agent 编排器：接收请求、识别意图、路由到对应 Agent 执行
_memory       = None   # 记忆管理器：Redis 短期记忆 + ChromaDB 长期情景记忆/用户画像
_tool_manager = None   # MCP 工具管理器：封装知识库检索、查询改写、重排等能力
_monitor      = None   # 性能监控器：周期采集指标、对接 Prometheus、发送告警 Webhook
_evaluator    = None   # 端到端评测器：批量跑测试用例，输出通过率和优化建议


def _anthropic_cfg() -> Dict[str, Any]:
    """
    从环境变量读取 Anthropic API 的连接配置，返回配置字典。

    这里单独抽成函数而不是每次内联读取，是为了：
      1. 统一做必填项校验（ANTHROPIC_API_KEY 缺失时立刻报错，而不是等到第一次调用时才失败）
      2. 方便 lifespan 和 _cli() 两处复用，避免重复代码

    返回字段：
      - api_key (str)：Anthropic API 密钥，必填
      - model   (str)：使用的模型 ID，默认 claude-3-5-sonnet-20241022
      - base_url(str)：可选，用于对接代理或私有化部署；不设置则使用官方地址

    异常：
      - RuntimeError：ANTHROPIC_API_KEY 未设置时抛出
    """
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
    }
    # base_url 为可选项；strip() 过滤空白，防止环境变量设为空字符串时误传给 SDK
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 应用生命周期管理器（lifespan）。

    FastAPI 推荐用 lifespan 替代已废弃的 @app.on_event("startup/shutdown")，
    原因是 lifespan 基于 async with 语义，能保证启动失败时也会正确执行清理逻辑。

    执行顺序：
      1. yield 之前的代码：应用启动时执行（初始化所有组件）
      2. yield：FastAPI 开始接收 HTTP 请求
      3. yield 之后的代码：应用关闭时执行（释放资源）

    各组件为何在这里而不是模块顶层初始化？
      - 避免测试时自动触发真实的网络连接（Redis、ChromaDB、Anthropic API）
      - 支持通过环境变量灵活配置，而环境变量在 load_dotenv() 之后才确定
    """
    global _orchestrator, _memory, _tool_manager, _monitor, _evaluator

    # 打印启动 Banner，flush=True 确保在日志流之前立即输出到终端
    print(BANNER, flush=True)

    # 延迟 import：这些模块在 lifespan 之外不需要，放在这里可以加快冷启动时的模块加载速度，
    # 同时避免循环 import 问题（部分模块内部也会 import fastapi 相关内容）
    from agents.agent_orchestrator import AgentOrchestrator, Request
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.knowledge_base import KnowledgeBase
    from mcp.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # ── 意图识别器 ──────────────────────────────────────────────────────────────
    # AgentOrchestrator 内部也会自己创建一个 IntentRecognizer，
    # 这里单独实例化是为了传给 EndToEndEvaluator，让评测器能单独测试意图识别准确率，
    # 而不必每次都走完整的 Agent 流程。
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # ── Agent 编排器 ────────────────────────────────────────────────────────────
    # AgentOrchestrator 是整个对话流程的调度核心：
    #   接收用户消息 → 意图识别 → 选择合适的 Agent（症状/医保/转诊/人工...）→ 执行并返回结果
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # ── 记忆管理器 ──────────────────────────────────────────────────────────────
    # MemoryManager 管理两层记忆：
    #   - 工作记忆（Redis）：存储最近 N 条对话消息，TTL 短，读写快，用于上下文拼接
    #   - 情景记忆 + 用户画像（ChromaDB）：向量化存储历史对话摘要和用户偏好，TTL 长，
    #     用于跨会话的个性化回复（例如记住用户之前的投诉历史）
    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # ── MCP 工具管理器 + 知识库注册 ────────────────────────────────────────────
    # MCPToolManager 是工具调用的统一入口，封装了：
    #   - 查询改写（LLM 将用户原始问题改写为更适合向量检索的语义查询）
    #   - 并行召回（同时检索多个向量空间）
    #   - 重排（Reranker 对候选结果按相关度重新排序）
    #   - 降级（当工具调用失败时返回友好的兜底结果）
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # KnowledgeBase 封装了对 ChromaDB 的向量读写操作，负责文档切片、Embedding、检索
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
    )
    logger.info(f"知识库已加载: {kb.doc_count} 个文档片段")

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        """
        知识库工具的降级处理函数。

        当 ChromaDB 不可用（网络抖动、服务重启）时，此函数会被 MCPToolManager 自动调用，
        返回一个包含友好提示的占位结果，而不是让整个请求链路直接报错。
        这样可以保证即使知识库宕机，分诊对话仍能继续（只是无法给出精准的知识库答案）。

        参数：
          - params  (dict)：原始工具调用参数，包含 query 字段
          - context (dict)：调用时的上下文信息（可为 None）
          - error   (str) ：触发降级的原始错误信息，记录在结果中方便排查

        返回：
          - list：包含一条降级结果的列表，格式与正常结果一致，但 fallback=True 且 score=0.0
        """
        query = params.get("query", "")
        return [{
            "title": "知识库降级结果",
            "content": f"知识库暂时不可用，未能完成对'{query}'的语义检索。请稍后重试，或转接人工分诊确认。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    # 将 knowledge_search 工具注册到工具管理器
    # 这里采用"注册模式"而非硬编码，是为了方便将来扩展更多工具（如预约查询、报告跟踪等）
    # schema 描述了工具的入参结构，供 LLM 在 Function Calling 时理解参数含义
    # cache_ttl=300 表示同一个 query 的检索结果缓存 5 分钟，减少重复向量检索的开销
    # supports_rerank=True 表示此工具的结果支持重排，工具管理器会在召回后自动调用 Reranker
    _tool_manager.register(Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        supports_rerank=True,
        fallback=knowledge_fallback,
    ))

    # ── 性能监控器 ──────────────────────────────────────────────────────────────
    # PerformanceMonitor 以后台协程方式运行，每隔 interval_s 秒：
    #   1. 采集 Orchestrator 的请求成功率、平均延迟等指标
    #   2. 采集工具调用的命中率、失败率
    #   3. 如指标超阈值，向 ALERT_WEBHOOK_URL 发送告警（如企业微信/钉钉机器人）
    #   4. 如配置了 PROMETHEUS_PORT，同时在该端口暴露 Prometheus 指标
    # PROMETHEUS_PORT=0（默认）表示不启动独立的 Prometheus HTTP 服务，
    # 此时 Prometheus 指标通过 /metrics 路由暴露（见下方路由）
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # ── 评测器 ──────────────────────────────────────────────────────────────────
    # EndToEndEvaluator 封装了两类评测：
    #   1. 意图识别评测：给定消息和期望意图，测试 IntentRecognizer 的准确率
    #   2. 对话质量评测：跑完整对话链路，用 LLM 打分（相关性、准确性、友好度等）
    # baseline_path 指向历史基准数据文件，用于检测是否发生性能回归
    _evaluator = EndToEndEvaluator(
        orchestrator=_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/baseline.json"),
    )

    logger.info("EchoMind 已就绪")

    # yield 是 lifespan 的分割点：yield 之前 = 启动，yield 之后 = 关闭
    # FastAPI 在 yield 处开始接收 HTTP 请求，直到进程收到停止信号
    yield

    # ── 关闭清理 ────────────────────────────────────────────────────────────────
    # 停止后台监控协程，释放 Prometheus 端口等资源
    # 注意：Redis/ChromaDB 连接池由对应的库在 GC 时自动释放，不需要手动关闭
    await _monitor.stop()
    logger.info("EchoMind 已关闭")


# ── FastAPI 应用实例 ───────────────────────────────────────────────────────────
# lifespan 参数将上面的生命周期管理器绑定到这个 app 实例
# docs_url="/docs" 开启 Swagger UI，可在浏览器中直接测试所有接口
app = FastAPI(
    title="EchoMind 智能分诊",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

# 跨域中间件：允许前端页面（可能运行在不同域名/端口）直接调用本 API
# allow_origins=["*"] 在开发阶段方便调试；生产环境建议改为具体的前端域名
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型（Pydantic） ─────────────────────────────────────────────────
# 使用 Pydantic BaseModel 的好处：
#   1. FastAPI 自动做参数校验，类型不匹配时返回 422 而不是运行时崩溃
#   2. 自动生成 Swagger 文档中的请求/响应 Schema
#   3. IDE 有完整的类型提示支持

class ChatRequest(BaseModel):
    """
    对话请求体。

    字段说明：
      - message (str)：用户本轮发送的消息，必填
      - user_id (str)：用户唯一标识，用于隔离不同用户的记忆；默认 "anonymous"
      - conv_id (str)：会话 ID，用于关联同一轮对话的多条消息；
                       如果前端不传，服务端会自动生成一个 UUID，
                       前端应在后续请求中带上第一次响应返回的 conv_id 以保持上下文
    """
    message:     str
    user_id:     str = "anonymous"
    conv_id:     Optional[str] = None


class ChatResponse(BaseModel):
    """
    对话响应体。

    字段说明：
      - conv_id        (str)  ：会话 ID，前端应保存并在下次请求时回传
      - response       (str)  ：AI 回复的文本内容
      - intent         (str)  ：识别到的用户意图（如 symptom/billing/query/other 等）
      - agent_type     (str)  ：实际处理本次请求的 Agent 类型
      - escalated      (bool) ：是否已升级到人工医生（True 表示 AI 无法处理，需人工介入）
      - latency_ms     (float)：本次请求的端到端延迟（毫秒），含 LLM 推理时间
      - knowledge_used (bool) ：本次回复是否使用了知识库检索结果（用于监控 RAG 命中率）
    """
    conv_id:     str
    response:    str
    intent:      str
    agent_type:  str
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False


# ── 路由定义 ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    健康检查接口。

    用途：供 Kubernetes liveness probe、负载均衡器探活、运维监控脚本调用。
    逻辑：如果 Orchestrator 还未初始化（服务正在启动中），返回 503；
          否则返回 ok 以及各 Agent 的统计摘要。

    返回示例：
      {"status": "ok", "agents": {"general_0": {"success": 42, "fail": 1}, ...}}
    """
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": _orchestrator.get_stats()}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    主对话接口（同步模式，等待完整回复后一次性返回）。

    完整处理流程：
      1. 记忆读取：从 Redis/ChromaDB 拉取该用户该会话的最近 5 条消息 + 用户画像摘要
      2. 知识库检索（RAG）：判断是否为业务类问题，如是则调用向量检索获取相关文档片段
      3. 上下文拼接：将记忆摘要 + 知识库结果合并为 context 字符串，注入到 LLM prompt 中
      4. Agent 执行：Orchestrator 识别意图 → 路由到对应 Agent → 调用 LLM 生成回复
      5. 记忆写入：将本轮用户消息和 AI 回复写入记忆（Redis 工作记忆）
      6. 异步画像更新：后台异步触发用户画像重建（不阻塞当前响应，避免增加延迟）

    入参：ChatRequest（见上方定义）
    出参：ChatResponse（见上方定义）

    异常：
      - 503：服务未就绪（组件未初始化完成）
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    # 延迟 import，避免在服务器启动前就执行（与 lifespan 保持一致的 import 策略）
    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    # 如果前端没有传 conv_id，自动生成一个新的会话 ID（UUID4 保证全局唯一）
    conv_id = req.conv_id or str(uuid.uuid4())

    # ── 第 1 步：读取记忆上下文 ────────────────────────────────────────────────
    # get_context 会同时查 Redis（最近消息）和 ChromaDB（用户画像、相关历史片段）
    # query 参数用于在 ChromaDB 中做相似度检索，找出与当前问题最相关的历史记忆
    mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)

    # ── 第 2 步：构建对话历史列表 ──────────────────────────────────────────────
    # 只取最近 5 条，避免 token 超限；格式 {"role": "user/assistant", "content": "..."}
    # 这个 history 列表会传给 Orchestrator 中的意图识别器，
    # 让其在多轮对话中理解上下文（如用户说"那转诊呢"，需要知道前面说的是什么科室）
    history = [
        {"role": m.role.value, "content": m.content}
        for m in mem_ctx.recent_messages[-5:]
    ] if mem_ctx.recent_messages else None

    # ── 第 3 步：构建知识库上下文（RAG） ──────────────────────────────────────
    knowledge_text, knowledge_used = await _build_knowledge_context(req.message)

    # 将记忆摘要文本和知识库检索结果合并为一个完整的 context 字符串
    # 两部分都可能为空（无历史记忆 or 不需要检索知识库），用换行符安全拼接
    context_parts = [mem_ctx.to_prompt_text()]
    if knowledge_text:
        context_parts.append(knowledge_text)
    full_context = "\n\n".join(part for part in context_parts if part)

    # ── 第 4 步：构建编排请求并执行 ───────────────────────────────────────────
    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        context=full_context,   # 注入 RAG + 记忆上下文
        history=history,         # 注入对话历史（用于意图识别）
    )
    result = await _orchestrator.run(orch_req)

    # ── 第 5 步：写入本轮对话到记忆 ───────────────────────────────────────────
    # 先写用户消息，再写 AI 回复，保证顺序正确
    await _memory.add_message(req.user_id, conv_id, MsgRole.USER, req.message)
    await _memory.add_message(req.user_id, conv_id, MsgRole.ASSISTANT, result.response)

    # ── 第 6 步：异步触发用户画像更新 ─────────────────────────────────────────
    # create_task 将画像更新任务放入事件循环后台执行，不等待其完成就返回响应。
    # 原因：画像更新需要调用 LLM 对对话进行摘要，耗时较长（几百毫秒到数秒），
    # 不应该让用户等待这个非关键路径操作。
    asyncio.create_task(_memory.update_profile(req.user_id, conv_id))

    return ChatResponse(
        conv_id=conv_id,
        response=result.response,
        # intent 是枚举类型，需要取 .value 转成字符串；如果为 None 则兜底为 "other"
        intent=result.intent.value if result.intent else "other",
        agent_type=result.agent_type.value,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),
        knowledge_used=knowledge_used,
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    流式对话接口（Server-Sent Events 模式，逐 token 推送 LLM 输出）。

    与 /chat 的区别：
      - /chat：等待 LLM 生成完整回复后一次性返回，适合对延迟不敏感的场景
      - /chat/stream：LLM 每生成一个 token 就立即推送给前端，用户能看到"打字"效果，
        适合需要即时反馈的聊天 UI，可以显著降低用户感知到的等待时间

    技术实现：
      使用 FastAPI 的 StreamingResponse + Python async generator 实现 SSE（Server-Sent Events）。
      每个事件格式为 "data: {json}\n\n"，符合 SSE 协议规范，前端可用 EventSource API 接收。

    事件类型（event["type"]）：
      - "token"：增量 token，event["delta"] 为本次新增的文本
      - "done" ：流结束，event["full_response"] 为完整回复文本

    记忆写入时机：
      流结束后（收到 "done" 事件后）写入记忆，而不是每个 token 都写，
      原因是只有完整回复才有意义，中途截断的回复不应该被记录。

    入参：ChatRequest（同 /chat）
    出参：text/event-stream 格式的 SSE 流
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    # 以下上下文构建逻辑与 /chat 完全一致，可参考 /chat 的注释
    conv_id = req.conv_id or str(uuid.uuid4())
    mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)
    history = [
        {"role": m.role.value, "content": m.content}
        for m in mem_ctx.recent_messages[-5:]
    ] if mem_ctx.recent_messages else None

    knowledge_text, knowledge_used = await _build_knowledge_context(req.message)
    context_parts = [mem_ctx.to_prompt_text()]
    if knowledge_text:
        context_parts.append(knowledge_text)
    full_context = "\n\n".join(part for part in context_parts if part)

    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        context=full_context,
        history=history,
    )

    async def event_generator():
        """
        异步生成器：从 Orchestrator 获取流式事件，格式化为 SSE 数据帧后 yield 给 StreamingResponse。

        full_response 用于在流结束后写入记忆。之所以在这里而不是外层函数中写记忆，
        是因为 StreamingResponse 的 body 是惰性求值的（只有客户端读取时才真正执行），
        所以记忆写入必须在生成器内部、流结束后执行。
        """
        full_response = ""
        async for event in _orchestrator.run_stream(orch_req):
            # 当收到 "done" 事件时，记录完整回复文本（用于后续写入记忆）
            if event["type"] == "done":
                full_response = event.get("full_response", "")
            # SSE 协议要求每条事件以 "\n\n" 结尾
            # ensure_ascii=False 保证中文字符不被转义为 \uXXXX
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        # 流结束后写入完整对话到记忆（与 /chat 保持一致）
        await _memory.add_message(req.user_id, conv_id, MsgRole.USER, req.message)
        await _memory.add_message(req.user_id, conv_id, MsgRole.ASSISTANT, full_response)
        asyncio.create_task(_memory.update_profile(req.user_id, conv_id))

    return StreamingResponse(event_generator(), media_type="text/event-stream")


async def _build_knowledge_context(message: str, top_k: int = 3) -> tuple[str, bool]:
    """
    为对话主链路构建 RAG（检索增强生成）知识库上下文。

    本函数是知识库检索的统一入口，复用了 MCPToolManager 提供的高级检索能力：
      - 查询改写：用 LLM 将口语化的用户问题改写为更适合向量检索的语义查询
      - 并行召回：同时检索多个候选结果
      - 重排（Reranker）：对召回结果按语义相关度重新排序，提升 Top-K 精度
      - 降级兜底：知识库不可用时返回空结果而不是抛出异常，不影响主链路

    参数：
      - message (str)：用户原始消息
      - top_k   (int)：返回的最相关文档片段数量，默认 3，避免 context 过长

    返回：
      - tuple[str, bool]：
          第一个元素：格式化后的知识库上下文字符串（若无相关结果则为空字符串）
          第二个元素：是否实际使用了知识库（True=有有效结果注入了 prompt）

    设计决策：
      - 知识库检索放在 Agent 执行之前，而不是由 Agent 内部触发，
        原因是主链路需要知道 knowledge_used 字段，以便在响应中返回给前端做监控统计。
      - 如果改为 Agent 内部触发，主链路就无法感知到是否使用了知识库。
    """
    # 如果工具管理器未初始化（极少数情况），直接跳过，不影响对话
    if _tool_manager is None:
        return "", False
    # 寒暄类消息不需要检索知识库，避免无关的 RAG 结果干扰回复质量
    if not _should_use_knowledge(message):
        return "", False
    try:
        # search_with_rewrite 封装了：查询改写 → 并行召回 → 重排 → 返回 Top-K
        result = await _tool_manager.search_with_rewrite("knowledge_search", message, top_k=top_k)
        if not result.success or not isinstance(result.data, list) or not result.data:
            return "", False

        # 格式化检索结果为易于 LLM 理解的文本形式
        parts = ["[知识库检索结果]"]
        used = False
        for i, item in enumerate(result.data[:top_k], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "未命名文档"))
            content = str(item.get("content", "")).strip()
            score = item.get("score", "")
            if not content:
                continue
            used = True
            # content[:600]：截断过长文档片段，防止单条 context 太长导致 token 超限
            parts.append(f"{i}. 标题: {title}\n   相关度: {score}\n   内容: {content[:600]}")

        if not used:
            return "", False

        # 在知识库结果末尾加一条指令，引导 LLM 优先使用知识库内容回答
        parts.append("请优先依据以上知识库内容回答；如果知识库内容不足，再结合通用分诊能力说明。")
        return "\n".join(parts), True
    except Exception as ex:
        # 知识库检索失败时，记录警告日志但不抛出异常，保证主链路不受影响
        logger.warning(f"构建知识库上下文失败: {ex}")
        return "", False


def _should_use_knowledge(message: str) -> bool:
    """
    判断当前消息是否需要检索知识库。

    设计动机：
      并非所有消息都需要走 RAG 流程，例如用户说"你好"，知识库检索不仅无用，
      还会引入无关的文档结果，反而干扰 LLM 生成简洁的问候回复。
      此函数通过两层过滤来决定是否触发知识库检索：
        1. 快速排除：消息属于已知寒暄词汇列表，直接跳过
        2. 正向触发：消息长度 >= 4 个字符（通常意味着有实质性问题），
                     或包含业务关键词（症状/预约/医保等），则触发检索

    参数：
      - message (str)：用户原始消息

    返回：
      - bool：True 表示需要检索知识库，False 表示不需要
    """
    msg = (message or "").strip().lower()
    if not msg:
        return False

    # 寒暄词白名单：这些词单独出现时，直接返回 False，跳过知识库检索
    greetings = {"你好", "您好", "嗨", "hi", "hello", "hey", "早上好", "晚上好"}
    if msg in greetings:
        return False

    # 业务关键词列表：命中任意一个关键词，触发知识库检索
    # 同时，长度 >= 4 的消息通常包含实质性问题，也触发检索
    business_keywords = [
        "转诊", "预约", "报告", "检查", "医保", "报销", "发票", "费用", "挂号",
        "疼", "发烧", "咳嗽", "头晕", "恶心", "症状", "随访", "档案", "联系方式",
        "symptom", "appointment", "insurance", "invoice", "fever", "pain",
    ]
    return len(msg) >= 4 or any(kw in msg for kw in business_keywords)


@app.get("/monitor")
async def monitor_summary():
    """
    实时监控摘要接口。

    返回当前系统的运行状态快照，包括：
      - 各 Agent 的请求成功率、平均延迟、总请求数
      - 工具调用统计（命中率、失败次数、缓存命中率）
      - 近期告警列表
      - 性能优化建议（由监控器根据当前指标自动生成）

    用途：供运维大屏、内部监控页面调用，也可接入告警系统做周期性巡检。

    返回：dict，具体格式由 PerformanceMonitor.summary() 决定

    异常：
      - 503：监控器未初始化
    """
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/metrics")
async def prometheus_metrics():
    """
    Prometheus 指标暴露接口。

    Prometheus 服务器会定期 GET 此端口，拉取所有指标数据。
    指标内容由 prometheus_client 库维护，PerformanceMonitor 在采集周期内更新各指标值。

    使用 prometheus_client.generate_latest() 将内存中的指标序列化为 Prometheus 文本格式，
    Content-Type 设置为 CONTENT_TYPE_LATEST，告知 Prometheus 客户端数据格式版本。

    此接口通常不对外暴露，只允许内网 Prometheus 服务器访问。
    """
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(query: str, top_k: int = 5):
    """
    知识库检索演示接口（展示 MCP 工具链的核心能力）。

    与 /chat 内部的知识库检索不同，此接口直接暴露检索链路，
    适用于：
      - 前端独立展示"相关文档"功能
      - 开发调试时验证检索质量
      - 演示查询改写 + 重排的效果

    处理流程：
      查询改写（LLM 优化原始 query）→ 并行向量召回 → Reranker 重排 → 返回 Top-K

    入参：
      - query  (str)：检索关键词，通过 URL query string 传入（如 ?query=转诊流程）
      - top_k  (int)：返回结果数量，默认 5，通过 URL query string 传入

    出参：
      {
        "query":    "原始查询词",
        "results":  [...],   // 检索结果列表，每项含 title/content/score
        "reranked": true     // 是否经过重排
      }

    异常：
      - 503：工具管理器未初始化
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    result = await _tool_manager.search_with_rewrite("knowledge_search", query, top_k=top_k)
    return {"query": query, "results": result.data, "reranked": result.reranked}


class DocInput(BaseModel):
    """
    单篇文档输入模型。

    字段：
      - title   (str)：文档标题，作为检索结果的显示名称和元数据
      - content (str)：文档正文，会被自动切片并向量化存入 ChromaDB
    """
    title:   str
    content: str


class BatchDocInput(BaseModel):
    """
    批量文档导入请求体。

    字段：
      - documents (List[DocInput])：待导入的文档列表，一次可导入多篇
    """
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    """
    意图识别评测用例。

    字段：
      - message         (str) ：用户输入消息
      - expected_intent (str) ：期望的意图标签（如 "symptom"/"billing"/"query"）
      - context         (dict)：可选，对话上下文（用于测试多轮场景下的意图识别）
    """
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """
    对话质量评测用例。

    支持两种模式：
      - 单轮：设置 question 字段，评测单条消息的回复质量
      - 多轮：设置 turns 字段（消息列表），按顺序模拟多轮对话并评测最终回复

    字段：
      - question (str)       ：单轮评测的用户问题
      - turns    (List[str]) ：多轮评测的对话轮次列表
      - user_id  (str)       ：评测时使用的模拟用户 ID，不设置则自动生成
      - conv_id  (str)       ：评测时使用的模拟会话 ID，不设置则自动生成
    """
    question: Optional[str] = None
    turns: Optional[List[str]] = None
    user_id: Optional[str] = None
    conv_id: Optional[str] = None


class EvalRunInput(BaseModel):
    """
    评测请求体。

    字段：
      - intent_cases (List[EvalIntentInput])：自定义意图识别评测用例，为空时使用内置默认用例
      - dialog_cases (List[EvalDialogInput])：自定义对话质量评测用例，为空时使用内置默认用例
    """
    intent_cases: Optional[List[EvalIntentInput]] = None
    dialog_cases: Optional[List[EvalDialogInput]] = None


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库（JSON 格式）。

    处理流程：
      1. 接收文档列表（title + content）
      2. 每篇文档自动按 500 字切片（避免单个向量携带信息过多，影响检索精度）
      3. 每个切片调用 ChromaDB 内置 Embedding 模型向量化并存储

    入参：BatchDocInput（包含 documents 列表）

    出参：
      {
        "message":      "成功导入 N 个文档片段",
        "added_chunks": N,    // 本次新增的切片数
        "total_chunks": M     // 知识库当前总切片数
      }

    注意：
      - 重复导入相同内容的文档不会自动去重，建议导入前检查知识库
      - 大批量导入时建议分批调用，避免单次请求超时

    异常：
      - 503：知识库未初始化
    """
    # 通过工具管理器的内部字典拿到 KnowledgeBase 实例
    # handler 是 kb.search_handler 这个绑定方法，__self__ 就是 kb 实例本身
    # 这种方式避免了在全局维护一个单独的 kb 变量，保持单一数据源原则
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    count = kb.add_documents([{"title": d.title, "content": d.content} for d in body.documents])
    return {"message": f"成功导入 {count} 个文档片段", "added_chunks": count, "total_chunks": kb.doc_count}


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(file: UploadFile = File(...)):
    """
    通过文件上传导入知识库。

    支持的文件格式：
      - .txt / .md：整个文件作为一篇文档，文件名（去掉扩展名）作为标题
      - .json：数组格式，每个元素为 {"title": "...", "content": "..."}

    文件大小限制：10MB（避免单次请求占用过多内存）

    处理流程：
      1. 读取上传文件的字节内容，检查大小限制
      2. UTF-8 解码（errors="ignore" 跳过无效字符，提高兼容性）
      3. 根据文件扩展名决定解析方式
      4. 调用 KnowledgeBase.add_documents() 切片并向量化存储

    入参：multipart/form-data，字段名 "file"

    出参：
      {
        "message":      "文件 xxx.txt 导入成功",
        "added_chunks": N,
        "total_chunks": M
      }

    异常：
      - 400：JSON 格式错误或不是数组格式
      - 413：文件大小超过 10MB
      - 503：知识库未初始化
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    # 读取完整文件内容（UploadFile 是流式的，read() 会把所有字节读入内存）
    content = await file.read()

    # 文件大小检查：10MB 上限，防止超大文件耗尽服务器内存
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    # errors="ignore" 跳过无法用 UTF-8 解码的字节，兼容部分非标准编码文件
    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.endswith(".json"):
        # JSON 格式：期望是 [{"title": "...", "content": "..."}, ...] 的数组
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
    else:
        # txt / md 或其他文本格式：整个文件视为一篇文档
        # rsplit(".", 1)[0] 取文件名去掉最后一个扩展名部分（如 "policy.md" → "policy"）
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text}]

    count = kb.add_documents(docs)
    return {
        "message": f"文件 {filename} 导入成功",
        "added_chunks": count,
        "total_chunks": kb.doc_count,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """
    查看知识库当前统计信息。

    用途：运维人员确认知识库是否正常加载，以及当前存储了多少文档片段。

    出参：
      {"total_chunks": N}   // N 为 ChromaDB 中存储的向量片段总数

    异常：
      - 503：知识库未初始化
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {"total_chunks": kb.doc_count}


@app.post("/eval/run")
async def run_eval(body: Optional[EvalRunInput] = None):
    """
    运行端到端评测，返回完整评测报告。

    评测包含两个维度：
      1. 意图识别准确率：对比预测意图与期望意图，统计 accuracy
      2. 对话质量评分：用 LLM 对回复进行多维度打分（相关性、准确性、友好度、完整性等）

    使用场景：
      - 发布前回归测试：确保新版本没有降低意图识别准确率
      - A/B 测试：对比不同 prompt 策略的对话质量
      - 持续集成：接入 CI/CD 流程，自动跑评测并检查是否低于基线

    入参：
      - body.intent_cases：自定义意图评测用例列表；为 None 时使用内置默认用例
      - body.dialog_cases：自定义对话评测用例列表；为 None 时使用内置默认用例

    出参：
      {
        "pass_rate":       0.85,        // 整体通过率（0~1）
        "total":           20,          // 总用例数
        "passed":          17,          // 通过用例数
        "avg_scores":      {"relevance": 4.2, "accuracy": 4.0, ...},
        "regressions":     [...],       // 相比基线出现回退的用例列表
        "recommendations": [...],       // 评测器给出的改进建议
        "results":         [...]        // 每条用例的详细评测结果
      }

    异常：
      - 503：评测器未初始化
    """
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")

    # 导入评测器内置的默认用例和测试用例数据类
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    # ── 处理意图评测用例 ────────────────────────────────────────────────────────
    # 如果调用方传入了自定义用例，将 Pydantic 模型转换为评测器内部的 IntentTestCase 对象；
    # 否则使用评测器中预定义的默认用例（覆盖常见的症状、预约、档案等意图场景）
    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    # ── 处理对话评测用例 ────────────────────────────────────────────────────────
    # model_dump(exclude_none=True) 将 Pydantic 模型转为字典，并排除 None 值字段，
    # 避免将 None 传给评测器内部逻辑造成意外行为
    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    # 执行评测（异步，内部并发跑多个用例以提速）
    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
    )

    # 将评测报告序列化为 JSON 可序列化的字典格式返回
    return {
        "pass_rate":       report.pass_rate,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed":  r.passed,
                "scores":  r.scores,
                "detail":  r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


# ── 交互式命令行（CLI 模式）──────────────────────────────────────────────────
async def _cli():
    """
    本地交互式对话客户端（通过 python api/main.py --cli 启动）。

    与 HTTP API 的区别：
      - 不启动 FastAPI HTTP 服务器，直接在终端交互
      - 适合开发调试：快速验证 Agent 回复、记忆效果，无需发 HTTP 请求

    特点：
      - 使用与 HTTP 接口相同的 AgentOrchestrator 和 MemoryManager，保证行为一致
      - 会话 ID 每次启动时重新生成（conv_id = 新 UUID），但 user_id 固定为 "cli_user"
      - 输入 quit / exit / 退出 或按 Ctrl+C 可退出
      - 每次回复显示实际处理该请求的 Agent 类型，方便调试路由逻辑

    注意：
      - CLI 模式下 Redis 和 ChromaDB 默认连接 localhost，而不是 Docker 网络中的容器名，
        适合本地开发环境，不适合在 Docker 容器内使用
    """
    print(BANNER)
    print("EchoMind CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole

    cfg = _anthropic_cfg()
    orch = AgentOrchestrator(api_key=cfg["api_key"], base_url=cfg.get("base_url"), model=cfg["model"])
    # CLI 模式使用 localhost 地址，因为在本地直接运行而非 Docker 容器内
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    user_id = "cli_user"
    conv_id = str(uuid.uuid4())  # 每次 CLI 会话使用独立的 conv_id，不与历史会话混淆

    while True:
        try:
            msg = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            # EOF（如管道输入结束）和 Ctrl+C 均正常退出，不打印错误堆栈
            print("\n再见 ʕ•ᴥ•ʔ")
            break

        # 空输入跳过，退出指令退出循环
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("再见 ʕ•ᴥ•ʔ")
            break

        # 获取记忆上下文（与 HTTP 接口逻辑一致）
        ctx = await mem.get_context(user_id, conv_id, query=msg)
        history = [
            {"role": m.role.value, "content": m.content}
            for m in ctx.recent_messages[-5:]
        ] if ctx.recent_messages else None

        req = Request(
            message=msg,
            user_id=user_id,
            conv_id=conv_id,
            context=ctx.to_prompt_text(),
            history=history,
        )
        result = await orch.run(req)

        # 写入本轮对话到记忆，保证下一轮能看到历史
        await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
        await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

        # 在回复前显示实际处理的 Agent 类型（方括号），方便调试路由逻辑
        print(f"\nEchoMind [{result.agent_type.value}]: {result.response}\n")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        # --cli 模式：启动交互式命令行，不启动 HTTP 服务器
        asyncio.run(_cli())
    else:
        # 默认模式：启动 FastAPI HTTP 服务器
        # APP_ENV=development 时开启热重载（文件修改后自动重启），生产环境应关闭
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
