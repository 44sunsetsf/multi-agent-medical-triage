"""
亮点：多 Agent 路由与编排

核心问题：多 Agent 情况下如何做 Routing？

路由策略（三层决策）：
  1. 意图路由 —— 根据 IntentCategory 直接映射到专属 Agent
  2. 性能路由 —— 同类 Agent 有多个时，选成功率最高、延迟最低的
  3. 降级路由 —— 专属 Agent 不可用时，自动降级到 GeneralAgent

并行协作：
  - 复杂问题（如"症状描述 + 费用问题"）可同时派发给多个 Agent
  - 结果由 Orchestrator 合并后返回

升级机制：
  - Agent 置信度低于阈值 → 自动升级到更高级 Agent 或转诊人工
"""
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel

# 使用模块级 logger，方便运行时按模块过滤日志
logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class AgentType(Enum):
    """
    Agent 类型枚举，代表系统中不同职能的分诊角色。

    设计思路：用枚举而非字符串常量，既能防止拼写错误，
    也方便在路由表（_INTENT_ROUTING）中做 O(1) 映射。
    """
    GENERAL    = "general"    # 通用导诊：兜底处理所有无法精确路由的问题
    SYMPTOM    = "symptom"    # 症状评估：专注症状分析、科室指引
    BILLING    = "billing"    # 医保/费用：处理报销、缴费相关问题
    ESCALATION = "escalation" # 转诊升级（占位）：当前仅作标记，生产环境对接分诊系统


@dataclass
class AgentStats:
    """
    Agent 运行时统计数据，同时服务于两个用途：
      1. 供 Monitor/运维大盘读取（暴露成功率、延迟等指标）
      2. 供路由决策使用（通过 routing_score() 动态选择最优实例）

    使用 dataclass 而非普通 class，省去 __init__ 样板代码，
    同时字段默认值清晰可见。
    """
    total:            int   = 0     # 累计请求次数（包含失败）
    success:          int   = 0     # 成功次数（LLM 调用未抛异常）
    total_ms:         float = 0.0   # 累计耗时（毫秒），用于计算平均延迟
    monitor_penalty:  float = 0.0   # Monitor 下发的惩罚系数，范围 [0, 0.9]
                                    # 例如：告警触发时临时调高惩罚，使该实例被降权路由

    @property
    def success_rate(self) -> float:
        """
        成功率 = 成功次数 / 总次数。
        当 total=0（Agent 刚启动、还没处理过请求）时返回 1.0，
        避免新实例因"零分"而从不被选中的冷启动问题。
        """
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        """
        平均延迟（毫秒）。
        total=0 时返回 0.0，表示"尚无数据"，在评分公式中对应最优延迟分。
        """
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        """
        综合路由评分，值域 [0, 1]，越高越优先被选中。

        计算逻辑分三步：

        步骤 1 —— 延迟分（latency_score）：
            latency_score = 1 / (1 + avg_ms / 1000)
            这是一个 Sigmoid 形衰减函数：
              - avg_ms=0ms   → latency_score=1.0（满分）
              - avg_ms=1000ms → latency_score=0.5（1 秒延迟得 0.5 分）
              - avg_ms=9000ms → latency_score≈0.1（9 秒延迟仅 0.1 分）
            除以 1000 是将毫秒换算到秒量级，让曲线在 0~5 秒区间有明显梯度。

        步骤 2 —— 基础分（base_score）：
            base_score = success_rate × 0.7 + latency_score × 0.3
            成功率权重（0.7）> 延迟权重（0.3），体现"宁可慢一点也要答对"的设计取向。

        步骤 3 —— 惩罚项（monitor_penalty）：
            final = base_score × max(0, 1 - monitor_penalty)
            Monitor 检测到问题（如 P99 超时、错误率飙升）后，
            调用 update_routing_penalties() 设置 penalty∈[0,0.9]，
            最多将得分压低 90%，实现"软下线"而不是强制摘除实例。
        """
        # 延迟越低，latency_score 越接近 1.0
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        # 成功率占 70%，延迟占 30%
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        # 乘以惩罚折扣，penalty=0 时无影响，penalty=0.9 时得分缩减到 10%
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    """
    单个 Agent 执行结果的数据载体。

    将响应内容和元数据（延迟、是否升级等）打包在一起，
    方便 Orchestrator 在合并多路响应时统一处理。
    """
    agent_type:  AgentType         # 实际处理该请求的 Agent 类型
    content:     str               # LLM 生成的回复文本
    success:     bool              # False 表示 LLM 调用抛异常，内容为降级回复
    confidence:  float = 1.0       # 预留字段，供未来接入置信度评估使用
    latency_ms:  float = 0.0       # 本次调用耗时（毫秒）
    escalate:    bool  = False     # True 表示 Agent 建议将对话升级到人工


@dataclass
class Request:
    """
    进入 Orchestrator 的请求对象，聚合了一次对话所需的全部上下文。

    字段说明：
      - message:    本轮用户输入的原始文本
      - user_id:    用户唯一标识（用于日志溯源、个性化）
      - conv_id:    会话唯一标识（用于多轮对话关联）
      - context:    由 MemoryManager 格式化的历史摘要，以 [背景信息] 注入 LLM
      - history:    完整对话历史列表，传给意图识别器做上下文理解
      - intent:     调用方可提前识别并填入，Orchestrator 会跳过再次识别（节省一次 LLM 调用）
      - urgency:    紧急程度，CRITICAL 时直接触发升级路由
      - request_id: 8 位随机 ID，用于日志追踪；不传时自动生成
    """
    message:     str
    user_id:     str
    conv_id:     str
    context:     str = ""                                    # 来自 MemoryManager 的格式化上下文
    history:     Optional[List[Dict[str, str]]] = None       # 对话历史，传给意图识别
    intent:      Optional[IntentCategory] = None
    urgency:     Optional[UrgencyLevel]   = None
    request_id:  str = field(default_factory=lambda: str(uuid.uuid4())[:8])  # 自动生成短 ID


@dataclass
class OrchestratorResult:
    """
    Orchestrator 处理完一次请求后向上层返回的结果。

    包含最终回复文本和路由决策的元数据，方便上层（API 层）记录日志、
    埋点统计，以及决定是否在 UI 层提示"正在转接人工"。
    """
    request_id:  str
    response:    str
    agent_type:  AgentType                  # 实际处理请求的 Agent 类型（并行时取第一个）
    intent:      Optional[IntentCategory]   # 识别到的用户意图
    escalated:   bool  = False              # 是否已触发升级流程
    latency_ms:  float = 0.0               # 端到端总耗时（含意图识别）


# ── 基础 Agent ────────────────────────────────────────────────────────────────

class BaseAgent:
    """
    所有具体 Agent 的抽象基类，封装了三个公共能力：
      1. LLM 调用（非流式 + 流式两种模式）
      2. 运行时统计（total/success/total_ms 累加）
      3. 升级信号检测（检查回复文本中是否含有升级关键词）

    具体 Agent 只需声明类变量 agent_type 和 system_prompt，
    不需要重写任何方法，降低了新增 Agent 类型的成本。
    """

    # 子类必须覆盖这两个类变量
    agent_type:    AgentType    # Agent 类型标识
    system_prompt: str          # 注入 LLM 的系统提示词，定义 Agent 的角色和能力边界

    def __init__(self, client: AsyncAnthropic, model: str):
        """
        参数：
          client: 共享的 AsyncAnthropic 客户端实例（由 Orchestrator 统一创建并注入，
                  避免每个 Agent 单独持有连接，节省资源）
          model:  使用的 Claude 模型 ID
        """
        self._client = client
        self._model  = model
        self.stats   = AgentStats()  # 每个 Agent 实例独立维护自己的统计数据

    async def handle(self, req: Request) -> AgentResponse:
        """
        处理一次请求的完整生命周期：计时 → LLM 调用 → 统计更新 → 返回结果。

        将统计和错误处理集中在基类，子类只关心 system_prompt 的定义，
        符合"单一职责"原则。

        成功路径：调用 _call_llm，更新 success 和 total_ms，检测是否需要升级。
        失败路径：捕获所有异常，返回用户友好的降级回复（而非抛出异常）；
                  这样 Orchestrator 可以继续执行降级逻辑，而不会因单个 Agent 报错崩溃。
        """
        t0 = time.monotonic()
        # 无论成功失败，总请求数都要累加（用于分母计算成功率）
        self.stats.total += 1
        try:
            content = await self._call_llm(req)
            ms = (time.monotonic() - t0) * 1000
            # 只有 LLM 调用成功才累加 success，保证成功率统计的准确性
            self.stats.success += 1
            self.stats.total_ms += ms
            # 检测回复文本中是否有升级信号关键词
            escalate = self._needs_escalation(content)
            return AgentResponse(
                agent_type=self.agent_type,
                content=content,
                success=True,
                latency_ms=ms,
                escalate=escalate,
            )
        except Exception as ex:
            # 失败时仍然记录耗时，保证 avg_ms 能反映真实延迟（包括超时场景）
            ms = (time.monotonic() - t0) * 1000
            self.stats.total_ms += ms
            logger.error(f"{self.agent_type.value} 处理失败: {ex}")
            # 返回降级回复而非抛异常，让 Orchestrator 层决定是否进一步降级
            return AgentResponse(
                agent_type=self.agent_type,
                content="抱歉，处理您的请求时出现问题，请稍后重试。",
                success=False,
                latency_ms=ms,
            )

    async def _call_llm(self, req: Request) -> str:
        """
        非流式 LLM 调用，等待完整回复后一次性返回。

        消息构造策略：
          - 若有背景上下文（req.context），先以 user/assistant 对话形式注入，
            让 LLM 知晓用户历史信息，但不会与当前问题混淆。
          - 再追加本轮用户消息。

        为什么用 user/assistant 对话对注入上下文，而不是直接放在 system prompt 里？
          因为 system prompt 是静态的（类变量），而上下文是每次请求动态变化的。
          将动态内容放进 messages 列表更灵活，也更符合 Claude API 的使用规范。

        _clean 函数：过滤掉 Unicode 代理字符（surrogate），
        防止某些用户输入（如残缺的 emoji）导致 HTTP 编码崩溃。
        """
        def _clean(s: str) -> str:
            return s.encode("utf-8", errors="ignore").decode("utf-8")

        messages = []
        # 如果有历史背景信息，以虚拟对话对的形式注入，模拟"Agent 已阅读背景"
        if req.context:
            messages.append({"role": "user", "content": f"[背景信息]\n{_clean(req.context)}"})
            messages.append({"role": "assistant", "content": "好的，我已了解背景信息。"})
        # 追加本轮用户的实际问题
        messages.append({"role": "user", "content": _clean(req.message)})

        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=self.system_prompt,   # 角色定义，来自子类的类变量
            messages=messages,
        )
        return resp.content[0].text

    async def _call_llm_stream(self, req: Request):
        """
        流式 LLM 调用，逐块 yield 文本片段，供 run_stream() 使用。

        与非流式调用的消息构造逻辑完全一致，区别在于：
          - 使用 self._client.messages.stream() 上下文管理器
          - 通过 stream.text_stream 异步迭代，每收到一个 token 就 yield 出去
          - 这样 API 层可以立即将内容推送给前端，降低用户感知延迟

        注意：流式模式下统计更新（total/success/total_ms）在调用方（run_stream）完成，
        因为需要等到 async for 结束才能判断是否成功。
        """
        def _clean(s: str) -> str:
            return s.encode("utf-8", errors="ignore").decode("utf-8")

        messages = []
        if req.context:
            messages.append({"role": "user", "content": f"[背景信息]\n{_clean(req.context)}"})
            messages.append({"role": "assistant", "content": "好的，我已了解背景信息。"})
        messages.append({"role": "user", "content": _clean(req.message)})

        # 使用 async with 确保流连接正常关闭
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            system=self.system_prompt,
            messages=messages,
        ) as stream:
            # text_stream 是 Anthropic SDK 提供的便利迭代器，每次 yield 一个文本片段
            async for text in stream.text_stream:
                yield text

    def _needs_escalation(self, content: str) -> bool:
        """
        检测 Agent 回复中是否包含升级信号关键词。

        为什么用关键词检测而非 LLM 判断？
          - 零延迟：在回复文本已生成的情况下，关键词检测不增加额外 LLM 调用
          - 可控性：升级是高优先级操作，用确定性规则更安全，避免 LLM 误判

        已知局限：LLM 可能用同义词表达"需要升级"但未命中列表，
        生产环境可结合置信度分数进一步优化。
        """
        keywords = ["转诊", "转人工", "急诊", "escalate", "emergency", "无法处理"]
        return any(kw in content for kw in keywords)


class GeneralAgent(BaseAgent):
    """
    通用导诊 Agent，作为整个系统的"兜底"角色。

    当意图无法精确路由，或专属 Agent 全部失败时，
    请求最终都会落到 GeneralAgent，保证用户始终能得到响应。
    """
    agent_type    = AgentType.GENERAL
    system_prompt = (
        "你是 EchoMind 智能分诊助手。友好、简洁地回答患者的咨询。"
        "如果问题超出你的判断范围，明确说明并建议转诊专科或人工医生。"
    )


class SymptomAgent(BaseAgent):
    """
    症状评估 Agent，专门处理与症状描述、检查建议、科室指引相关的问题。

    系统提示词引导 LLM 给出"步骤化"的评估建议，
    而非泛泛的安慰，提升症状咨询的解决率。
    遇到需要专业检查或诊断（如开具检查单、调取病历）的问题，
    Agent 会主动说明需要升级，触发 _needs_escalation() 检测。
    """
    agent_type    = AgentType.SYMPTOM
    system_prompt = (
        "你是症状评估专家。专注于：症状分析、检查建议、科室指引。"
        "提供清晰的步骤化评估建议。遇到需要专业诊断的问题，说明需要升级处理。"
    )


class BillingAgent(BaseAgent):
    """
    医保/费用 Agent，处理所有涉及费用、报销和缴费的问题。

    系统提示词强调"准确和专业"，避免因回答不严谨造成费用纠纷。
    涉及实际报销操作时，Agent 被要求主动说明需要人工审核，
    防止 LLM 承诺无法兑现的操作。
    """
    agent_type    = AgentType.BILLING
    system_prompt = (
        "你是医保/费用专家。专注于：费用查询、报销咨询、发票问题、医保政策。"
        "对费用问题保持准确和专业。涉及实际报销操作时，说明需要人工审核。"
    )


# ── 编排器 ────────────────────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    多 Agent 编排器，是整个路由系统的核心控制器。

    职责：
      - 接收来自 API 层的请求（Request 对象）
      - 调用 IntentRecognizer 识别用户意图（如未提前识别）
      - 根据三层路由逻辑选择最合适的 Agent
      - 执行 Agent 调用并处理失败降级
      - 检测是否需要升级到人工医生
      - 返回统一格式的 OrchestratorResult

    三层路由逻辑（见 _route 和 _best_agent）：
      1. 意图路由：意图 → Agent 类型（静态映射表 _INTENT_ROUTING）
      2. 性能路由：同类多实例时按 routing_score() 动态选最优
      3. 降级路由：专属 Agent 失败时自动降级到 GeneralAgent
    """

    # 意图 → Agent 类型的静态映射表（路由表）
    # 使用类变量而非实例变量，因为映射规则是全局固定的，无需每个实例单独存储。
    # 未在此表中的意图（如 GREETING、QUERY、OTHER 等）默认路由到 GENERAL。
    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.SYMPTOM:    AgentType.SYMPTOM,
        IntentCategory.BILLING:    AgentType.BILLING,
        IntentCategory.ACCOUNT:    AgentType.BILLING,   # 账户问题也由 BillingAgent 处理
        IntentCategory.ESCALATION: AgentType.ESCALATION,
        # 其余意图 → GENERAL（默认兜底）
    }

    def __init__(
        self,
        api_key:  str,
        base_url: Optional[str] = None,  # 兼容代理 / 私有部署的 API 地址
        model:    str = "claude-3-5-sonnet-20241022",
    ):
        """
        初始化编排器：创建共享 LLM 客户端、意图识别器和 Agent 池。

        所有 Agent 共享同一个 AsyncAnthropic 客户端实例，
        避免每个 Agent 创建独立的 HTTP 连接池，节省资源。

        Agent 池（self._pool）使用列表存储同类 Agent，支持水平扩展：
          - 当单个 Agent 实例成为性能瓶颈时，可以向列表中追加更多实例
          - _best_agent() 会自动从列表中挑选 routing_score 最高的实例
          - 当前每类只有 1 个实例，扩展时只需 append 即可，不改路由逻辑
        """
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)

        # 意图识别器：负责将用户自然语言映射为结构化的 IntentCategory
        self._intent_recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=model)

        # Agent 池：每种类型可有多个实例（水平扩展用），当前各一个
        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.GENERAL: [GeneralAgent(client, model)],
            AgentType.SYMPTOM: [SymptomAgent(client, model)],
            AgentType.BILLING: [BillingAgent(client, model)],
        }
        # 注意：ESCALATION 类型没有对应的 Agent 实例，
        # 因为"升级到人工"不需要 LLM 处理，而是触发分诊记录/通知流程（见 run() 方法）

    # ── 主入口 ────────────────────────────────────────────────────────────────

    async def run(self, req: Request) -> OrchestratorResult:
        """
        处理一次请求的完整流程（非流式）：
          1. 意图识别（如调用方已填充则跳过，节省一次 LLM 调用）
          2. 判断是否需要多 Agent 并行协作（复合问题）
          3. 路由选 Agent 类型
          4. 执行 Agent（含失败降级）
          5. 检查升级条件
          6. 返回 OrchestratorResult

        这是 API 层最常用的调用入口，适合大多数场景。
        需要实时流式推送时使用 run_stream()。
        """
        t0 = time.monotonic()

        # 步骤 1：意图识别
        # 调用方（如 API 路由层）可以提前识别意图并填入 req.intent，
        # 避免在同一请求中做两次 LLM 调用（先识别再处理）。
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(req.message, history=req.history)
            req.intent  = intent_result.intent
            req.urgency = intent_result.urgency

        # 步骤 2：检测是否为复合问题，需要多 Agent 并行协作
        # 例如："最近一直头晕乏力，而且这次检查的费用是不是算错了"
        # → 同时需要 SymptomAgent（头晕乏力）和 BillingAgent（费用问题）
        collaboration = self._collaboration_targets(req)
        if len(collaboration) > 1:
            # 并行模式：直接交给 run_parallel，跳过后续单 Agent 流程
            return await self.run_parallel(req, collaboration)

        # 步骤 3：路由——根据意图和紧急度选择 Agent 类型
        agent_type = self._route(req.intent, req.urgency)

        # 步骤 4：执行（_execute 内部包含失败降级逻辑）
        response = await self._execute(req, agent_type)

        # 步骤 5：升级检查
        # 三种情况任一满足即触发升级：
        #   a) Agent 回复中含有升级关键词（response.escalate）
        #   b) 用户消息被识别为 CRITICAL 紧急级别
        #   c) 用户意图本身就是"要求升级/转人工"
        escalated = False
        if response.escalate or req.urgency == UrgencyLevel.CRITICAL or req.intent == IntentCategory.ESCALATION:
            escalated = True
            logger.warning(f"请求 {req.request_id} 触发升级: urgency={req.urgency}")
            # 生产环境：此处创建分诊记录、通知值班医生（如接入 HIS 系统、发送钉钉/飞书通知）

        return OrchestratorResult(
            request_id=req.request_id,
            response=response.content,
            agent_type=response.agent_type,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    async def run_stream(self, req: Request):
        """
        流式执行入口：意图识别和路由完成后，逐块 yield LLM 输出。

        与 run() 的主要区别：
          - 不等待完整回复，每收到一个 token 立即向上层 yield
          - 上层（SSE/WebSocket 层）可以实时推送给前端，降低首字延迟

        yield 的数据格式（字典）：
          {"type": "meta",  "conv_id": ..., "intent": ..., "agent_type": ...}
            → 流式开头发送一次，让前端知道本次请求的路由元信息

          {"type": "delta", "content": "...chunk..."}
            → 每收到一个 LLM token 发送一次，内容是该 token 的文本

          {"type": "done",  "latency_ms": 1234.5, "escalated": bool, "full_response": str}
            → 流结束后发送一次，包含完整回复（用于服务端存储）和升级标志

        注意：流式模式不支持多 Agent 并行协作（_collaboration_targets 逻辑未接入），
        如有需要可后续扩展。
        """
        t0 = time.monotonic()

        # 意图识别必须在流式输出前完成，因为 meta 帧需要包含 intent 和 agent_type
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(req.message, history=req.history)
            req.intent  = intent_result.intent
            req.urgency = intent_result.urgency

        # 路由选 Agent（流式模式直接取最优实例，不走 _execute 的降级逻辑）
        agent_type = self._route(req.intent, req.urgency)
        agent = self._best_agent(agent_type) or self._best_agent(AgentType.GENERAL)

        # 先 yield meta 帧，让前端可以立即展示"正在由 symptom Agent 处理..."
        yield {"type": "meta", "conv_id": req.conv_id, "intent": req.intent.value if req.intent else "other", "agent_type": agent.agent_type.value}

        # 开始流式输出，同时累积完整回复用于后续升级检测和存储
        full_response = ""
        agent.stats.total += 1  # 提前累加，保证即使中途失败也有记录
        try:
            async for chunk in agent._call_llm_stream(req):
                full_response += chunk
                yield {"type": "delta", "content": chunk}
            # 所有 token 都收到后，才算成功
            agent.stats.success += 1
        except Exception as ex:
            logger.error(f"流式 LLM 调用失败: {ex}")
            # 流式失败时也发送一个 delta，保证前端有内容展示而不是空白
            yield {"type": "delta", "content": "抱歉，处理您的请求时出现问题，请稍后重试。"}

        # 更新延迟统计（含失败耗时）
        ms = (time.monotonic() - t0) * 1000
        agent.stats.total_ms += ms
        # 升级检测：基于完整回复文本 + 紧急度
        escalated = self._needs_escalation_text(full_response) or req.urgency == UrgencyLevel.CRITICAL
        # 发送结束帧，full_response 供上层写入数据库或记忆系统
        yield {"type": "done", "latency_ms": round(ms, 1), "escalated": escalated, "full_response": full_response}

    def _needs_escalation_text(self, content: str) -> bool:
        """
        流式模式专用的升级关键词检测（功能与 BaseAgent._needs_escalation 相同）。

        单独实现是因为流式模式下 Orchestrator 直接持有回复文本，
        不经过 AgentResponse 对象，所以不能复用 BaseAgent 的方法。
        """
        keywords = ["转诊", "转人工", "急诊", "escalate", "emergency", "无法处理"]
        return any(kw in content for kw in keywords)

    async def run_parallel(self, req: Request, agent_types: List[AgentType]) -> OrchestratorResult:
        """
        并行派发给多个 Agent，合并结果后返回。

        适用场景：用户的一句话同时涉及多个领域（症状 + 费用）。
        并行而非串行的原因：两个 Agent 的 LLM 调用相互独立，
        并行可以将总延迟控制在 max(单个延迟) 而非 sum(所有延迟)。

        合并策略：
          - 只取成功的响应，用 Agent 类型名称作为区分标头拼接
          - 若所有 Agent 都失败，返回统一的降级提示
          - escalated 只要有一个 Agent 建议升级就触发（OR 逻辑）

        结果格式示例：
          [symptom]
          建议您先到内科就诊，注意事项如下...

          [billing]
          根据费用记录，您本次就诊的报销比例为...
        """
        t0 = time.monotonic()
        # asyncio.gather 并发执行所有 Agent，return_exceptions=True 确保
        # 单个 Agent 抛异常不会取消其他 Agent 的执行
        tasks = [self._execute(req, at) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # 合并：只取成功响应，每段加上 Agent 类型标头方便用户区分来源
        parts = []
        for r in responses:
            if isinstance(r, AgentResponse) and r.success:
                parts.append(f"[{r.agent_type.value}]\n{r.content}")

        combined = "\n\n".join(parts) if parts else "抱歉，所有 Agent 均处理失败。"
        # 任一 Agent 建议升级，则整体结果标记为需升级
        escalated = any(isinstance(r, AgentResponse) and r.escalate for r in responses)

        return OrchestratorResult(
            request_id=req.request_id,
            response=combined,
            agent_type=agent_types[0],  # 代表性 Agent 类型取第一个，仅用于日志记录
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]) -> AgentType:
        """
        三层路由决策，返回应该处理本次请求的 Agent 类型：

        第一层 —— 紧急度覆盖：
          CRITICAL 紧急度直接路由到 ESCALATION，跳过意图匹配。
          这是最高优先级，因为用户处于紧急状态时，再精确的意图路由也不如
          快速升级人工来得重要。

        第二层 —— 意图映射：
          查询 _INTENT_ROUTING 静态表，找到意图对应的 Agent 类型。
          同时验证 Agent 池中该类型确实有实例可用（防止映射到空池）。

        第三层 —— 默认 GENERAL：
          意图未命中路由表，或目标 Agent 池为空时，降级到通用 Agent。
          这保证了每次请求都能得到响应，而不是返回 404。
        """
        # 第一层：紧急度覆盖——CRITICAL 直接升级，不再做意图匹配
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION

        # 第二层：意图静态映射
        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            # 双重检查：映射目标在池中存在，且池不为空（防御性编程）
            if target in self._pool and self._pool[target]:
                return target

        # 第三层：默认兜底到 GeneralAgent
        return AgentType.GENERAL

    def _collaboration_targets(self, req: Request) -> List[AgentType]:
        """
        判断请求是否需要多个 Agent 并行协作，返回需要协作的 Agent 类型列表。

        为什么需要这个方法？
          意图识别通常只返回一个主意图（如 SYMPTOM）。
          但现实场景中，用户的一句话可能跨越多个领域：
          "我最近一直胸闷气短，而且这次检查的费用怎么算的？"
          → 既需要症状评估（胸闷气短），又需要费用咨询（检查费用）。
          单一主意图路由会导致其中一个问题被忽略。

        检测策略：
          - 用领域关键词列表补充检测，弥补意图识别的"单意图"局限
          - 意图匹配和关键词匹配取 OR（任一命中即加入协作列表）

        去重逻辑：
          - dict.fromkeys() 保持插入顺序去重（Python 3.7+ 字典有序）
          - 只保留 Agent 池中存在的类型（防止路由到不存在的 Agent）

        返回 1 个元素时：调用方（run()）走正常单 Agent 流程
        返回 2+ 个元素时：调用方走并行协作流程（run_parallel()）
        """
        msg = req.message.lower()  # 统一小写，简化关键词匹配
        targets: List[AgentType] = []

        # 症状问题关键词：涵盖中英文常见表达
        symptom_kws = ["疼", "发烧", "咳嗽", "头晕", "恶心", "fever", "pain", "头痛", "呕吐"]
        # 费用问题关键词：涵盖报销、医保、发票等常见场景
        billing_kws = ["报销", "医保", "发票", "费用", "缴费", "挂号费", "insurance", "invoice"]

        # 意图命中 OR 关键词命中，任一满足即加入协作目标
        if req.intent == IntentCategory.SYMPTOM or any(kw in msg for kw in symptom_kws):
            targets.append(AgentType.SYMPTOM)
        if req.intent in (IntentCategory.BILLING, IntentCategory.ACCOUNT) or any(kw in msg for kw in billing_kws):
            targets.append(AgentType.BILLING)

        # 保持顺序去重（避免同一类型被添加两次），并过滤掉没有可用实例的类型
        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        """
        性能路由：从同类 Agent 实例中选 routing_score() 最高的。

        这是"基于在线表现动态调整路由"的核心方法。
        当同一类型有多个 Agent 实例时（水平扩展场景），
        不是简单轮询（round-robin）或随机选择，
        而是实时比较各实例的综合得分，选最优的那个。

        routing_score() 综合了：成功率（70%）+ 延迟（30%）- 监控惩罚
        这意味着：性能更好的实例会处理更多请求，形成正向反馈；
        出问题的实例（被 Monitor 设置高 penalty）会自动被降权，减少流量。

        返回 None 表示该类型没有可用实例，调用方需要降级处理。
        """
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        # max() + key=lambda 选出得分最高的实例
        return max(agents, key=lambda a: a.stats.routing_score())

    async def _execute(self, req: Request, agent_type: AgentType) -> AgentResponse:
        """
        执行 Agent 调用，内置两级降级保护：

        第一级 —— 空池保护：
          如果目标类型没有可用实例（agent=None），直接降级到 GeneralAgent。
          通常发生在路由到 ESCALATION 类型（该类型没有 Agent 实例）时。

        第二级 —— 失败降级：
          专属 Agent（非 GENERAL）调用失败（LLM 报错、超时等）时，
          自动改用 GeneralAgent 重试，避免用户看到纯粹的错误提示。
          注意：GeneralAgent 自身失败时不再降级（防止无限递归）。

        这种两级降级保证了系统的高可用性：
          专属 Agent 集群全挂 → 还有 GeneralAgent 兜底
          GeneralAgent 也挂 → 返回静态降级文本（最后一道防线）
        """
        # 第一级：从池中选最优实例
        agent = self._best_agent(agent_type)
        if agent is None:
            # 目标类型无实例，直接降级到 GENERAL（如 ESCALATION 类型）
            agent = self._best_agent(AgentType.GENERAL)
        if agent is None:
            # 连 GeneralAgent 都没有（极端情况），返回静态降级响应
            return AgentResponse(
                agent_type=AgentType.GENERAL,
                content="服务暂时不可用，请稍后重试。",
                success=False,
            )

        response = await agent.handle(req)

        # 第二级：专属 Agent 失败时降级到 GeneralAgent
        if not response.success and agent_type != AgentType.GENERAL:
            logger.warning(f"{agent_type.value} 失败，降级到 GeneralAgent")
            fallback = self._best_agent(AgentType.GENERAL)
            if fallback:
                response = await fallback.handle(req)

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """
        返回所有 Agent 实例的运行时统计数据，供 Monitor/运维大盘拉取。

        Key 格式：{agent_type}_{index}，例如 symptom_0、billing_1。
        使用序号而非 UUID 是为了让 update_routing_penalties() 中的 key 对齐。

        包含字段：
          - total:          累计请求数
          - success_rate:   成功率（保留 3 位小数）
          - avg_ms:         平均延迟（保留 1 位小数）
          - monitor_penalty: 当前惩罚系数（0 表示正常）
          - routing_score:  综合路由评分（可用于大盘可视化流量分配）
        """
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total":           agent.stats.total,
                    "success_rate":    round(agent.stats.success_rate, 3),
                    "avg_ms":          round(agent.stats.avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "routing_score":   round(agent.stats.routing_score(), 3),
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        """
        接收 Monitor 的在线表现反馈，动态调整各 Agent 实例的路由惩罚项。

        这是"闭环路由"的关键接口：
          Monitor（外部监控系统）检测到某个实例性能异常
          → 调用此方法设置较高的 penalty 值
          → routing_score() 计算时自动降低该实例的得分
          → _best_agent() 优先选其他实例
          → 问题实例流量减少，有机会恢复

        penalties 参数格式：{"symptom_0": 0.5, "billing_1": 0.0, ...}
          - key 与 get_stats() 返回的 key 一致，保证接口对齐
          - 未出现在 penalties 中的实例惩罚值不变（默认 0.0）

        clamp 到 [0, 0.9]：
          - 最小 0.0：不允许负惩罚（不能人为"加分"，防止绕过正常评分机制）
          - 最大 0.9：保留 10% 的最低得分，确保即使"被惩罚"的实例
            在所有其他实例都不可用时，仍然可以作为最后备选
        """
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = penalties.get(key, 0.0)
                # clamp 到合法范围，防止外部传入异常值
                agent.stats.monitor_penalty = min(max(penalty, 0.0), 0.9)
