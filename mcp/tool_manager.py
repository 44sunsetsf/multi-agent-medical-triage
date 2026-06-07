"""
亮点：MCP 工具调用框架

核心问题：工具调用出错（检索不全、召回不好）怎么优化？

本模块的答案：
  1. 查询改写（Query Rewriting）—— 用 LLM 把用户原始问题扩写成多个角度的子查询，
     再合并去重，解决"召回不全"问题。
  2. 结果重排（Reranking）—— 对召回结果用 LLM 打分，按相关性重新排序，
     解决"召回不好/排序差"问题。
  3. 熔断器（Circuit Breaker）—— 连续失败超阈值时自动断开，防止雪崩。
  4. 结果缓存（TTL Cache）—— 相同参数直接返回缓存，减少重复调用。
  5. 降级策略（Fallback）—— 工具不可用时返回有意义的降级结果。
"""
import asyncio   # 异步并发：并行召回多个子查询时用 gather，超时控制用 wait_for
import hashlib   # MD5 哈希：生成缓存 Key（参数指纹），去重时生成内容 ID
import json      # 参数序列化/反序列化：缓存 Key 生成、LLM 返回 JSON 解析
import logging   # 日志记录：工具注册、熔断、超时、降级等关键事件
import time      # 单调时钟：计算工具调用耗时（latency_ms）、缓存过期时间、熔断恢复时间
from dataclasses import dataclass, field   # 数据类：简化结构体定义
from enum import Enum                      # 枚举：约束熔断器状态的取值范围
from typing import Any, Callable, Dict, List, Optional  # 类型注解

from anthropic import AsyncAnthropic  # Anthropic 异步客户端：查询改写和结果重排调用 LLM

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class CircuitState(Enum):
    """
    熔断器的三种状态，对应经典的"三态熔断"模式。

    状态转换路径：CLOSED（正常）→ OPEN（熔断）→ HALF_OPEN（探测）→ CLOSED（恢复）
    """
    CLOSED    = "closed"     # 正常状态：所有请求都放行
    OPEN      = "open"       # 熔断状态：所有请求被拒绝，防止雪崩
    HALF_OPEN = "half_open"  # 半开状态：放行一次探测请求，成功则恢复，失败则重新熔断


@dataclass
class ToolResult:
    """
    工具调用的统一返回结构。

    为什么要封装成统一结构：
      - 调用方不需要区分"工具成功"、"缓存命中"、"降级结果"等情况，
        只需检查 success 字段，业务逻辑更简洁。
      - latency_ms 和 reranked 字段为监控和调试提供额外信息，
        不影响正常使用，但在排查问题时很有价值。
    """
    success:        bool             # 调用是否成功（True=成功，False=失败或降级）
    data:           Any              # 工具返回的数据（成功时有值，失败时为 None）
    tool_name:      str              # 工具名称，方便调用方知道是哪个工具的结果
    error:          Optional[str] = None   # 错误信息（失败时有值）
    cached:         bool = False           # 是否命中缓存（True=缓存命中，False=实际调用）
    latency_ms:     float = 0.0            # 工具实际执行耗时（毫秒），缓存命中时为 0
    reranked:       bool = False           # 结果是否经过 LLM 重排（影响数据顺序）


@dataclass
class ToolStats:
    """
    工具运行时统计信息，供监控系统（Monitor）读取。

    为什么单独维护统计：
      - 生产环境需要实时了解每个工具的健康状态（成功率、延迟、连续失败次数）
      - 这些指标可以触发告警、自动扩容、熔断等决策
      - 与业务逻辑解耦，不影响工具的正常调用流程
    """
    total:              int = 0          # 总调用次数（包含缓存命中、成功、失败）
    success:            int = 0          # 成功次数（不含缓存命中，因为缓存命中不需要真正调用）
    failed:             int = 0          # 失败次数（超时、异常都算失败）
    total_latency_ms:   float = 0.0      # 累计延迟毫秒数（用于计算平均延迟）
    consecutive_fails:  int = 0          # 连续失败次数（熔断器依赖此值判断是否打开）

    @property
    def success_rate(self) -> float:
        """
        成功率 = 成功次数 / 总次数。

        为什么用 property：每次读取时动态计算，避免状态不同步。
        总次数为 0 时返回 1.0（初始状态视为"健康"，避免误触熔断）。
        """
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        """
        平均延迟 = 累计延迟 / 总次数。

        总次数为 0 时返回 0.0，表示还没有调用记录。
        """
        return self.total_latency_ms / self.total if self.total else 0.0


# ── 熔断器 ────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    三态熔断器：CLOSED → OPEN → HALF_OPEN → CLOSED

    为什么需要熔断器：
      当某个工具（如外部 API）持续报错时，如果每次调用都等待超时，
      会导致整个系统的响应时间变长，甚至"雪崩"（一个工具拖慢所有请求）。
      熔断器在连续失败超过阈值后直接拒绝请求，快速失败（fail fast），
      保护系统资源，同时给故障服务一段时间恢复。

    状态转换逻辑：
      - CLOSED  → OPEN：     连续失败次数达到 failure_threshold
      - OPEN    → HALF_OPEN：熔断后经过 recovery_s 秒，进入探测阶段
      - HALF_OPEN → CLOSED：  探测请求成功，恢复正常
      - HALF_OPEN → OPEN：    探测请求失败，重新熔断
    """

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        """
        初始化熔断器参数。

        failure_threshold：触发熔断的连续失败次数阈值（默认 5 次）
        recovery_s：熔断后等待多少秒才进入半开探测阶段（默认 60 秒）
        """
        self.threshold   = failure_threshold
        self.recovery_s  = recovery_s
        self.state       = CircuitState.CLOSED   # 初始状态：正常
        self.fail_count  = 0                     # 当前连续失败次数
        self.opened_at:  Optional[float] = None  # 熔断打开的时间（单调时钟，秒）

    def allow(self) -> bool:
        """
        判断是否允许此次请求通过。

        CLOSED：全部放行。
        OPEN：检查是否超过恢复时间，未超过则拒绝；超过则切换到 HALF_OPEN 并放行一次。
        HALF_OPEN：放行一次探测请求（后续由 record_success/record_failure 决定状态）。

        使用 time.monotonic() 而非 time.time()：
          - monotonic 是单调递增的，不受系统时钟调整（NTP、夏令时）影响
          - 用来计算时间差更准确
        """
        if self.state == CircuitState.CLOSED:
            return True  # 正常状态：直接放行
        if self.state == CircuitState.OPEN:
            # 检查是否已经过了恢复等待时间
            if time.monotonic() - self.opened_at >= self.recovery_s:  # type: ignore
                # 超过恢复时间，切换到半开状态，放行一次探测
                self.state = CircuitState.HALF_OPEN
                return True
            return False  # 还在熔断期内，拒绝请求
        return True  # HALF_OPEN：放行一次探测请求

    def record_success(self) -> None:
        """
        记录一次成功调用。

        无论当前处于哪个状态，成功后都重置为 CLOSED 并清零失败计数。
        这是从 HALF_OPEN 恢复到 CLOSED 的关键路径。
        """
        self.fail_count = 0
        self.state = CircuitState.CLOSED  # 恢复正常

    def record_failure(self) -> None:
        """
        记录一次失败调用。

        累加失败计数，达到阈值后打开熔断器（切换到 OPEN 状态）并记录打开时间。
        HALF_OPEN 状态下的失败也会触发此方法，重新进入 OPEN 状态。
        """
        self.fail_count += 1
        if self.fail_count >= self.threshold:
            self.state     = CircuitState.OPEN
            self.opened_at = time.monotonic()  # 记录熔断打开时间，用于计算恢复时间
            logger.warning(f"熔断器打开（连续失败 {self.fail_count} 次）")


# ── 工具定义 ──────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    """
    工具的完整定义，包含业务属性和运行时状态。

    设计思路：将"工具是什么"（name、description、schema）和
    "工具怎么运行"（handler、timeout_s、cache_ttl）以及
    "工具当前状态"（stats、breaker）统一放在一个对象中，
    MCPToolManager 通过 Tool 对象完成所有操作，无需外部状态管理。

    handler 必须是 async 函数，签名为 async (params: Dict, context: Optional[Dict]) -> Any。
    fallback 可以是 sync 或 async 函数，签名为 (params, context, error) -> Any。
    """
    name:        str                           # 工具唯一名称（注册和调用时使用）
    description: str                           # 工具功能描述（供 LLM 理解用途）
    handler:     Callable                      # 工具的实际执行函数（async）
    schema:      Dict[str, Any]               # JSON Schema：定义参数类型和必填字段
    cache_ttl:   float = 0.0                  # 缓存有效期（秒），0 表示不缓存
    timeout_s:   float = 30.0                 # 单次调用超时时间（秒）
    supports_rerank: bool = False             # 是否支持 LLM 结果重排（返回列表的检索类工具才有意义）
    fallback:    Optional[Callable] = None    # 降级函数（工具失败时调用，可选）

    # 运行时状态字段（init=False：不通过构造函数传入，由框架自动初始化）
    # 每个工具实例拥有独立的统计和熔断器，互不干扰
    stats:   ToolStats    = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


# ── MCP 工具管理器 ────────────────────────────────────────────────────────────

class MCPToolManager:
    """
    MCP（Model Context Protocol）工具调用框架。

    职责：
      1. 管理工具的注册与注销
      2. 为每次工具调用提供完整的质量保障（缓存、熔断、超时、降级）
      3. 针对检索类工具提供优化链路（查询改写 + 并行召回 + 重排）

    核心优化链路（针对检索类工具）：
      用户查询 → 查询改写（多角度子查询）→ 并行召回 → 结果重排 → 返回 Top-K

    为什么需要这套优化：
      - 用户的原始查询往往表达不全（如"转诊"可能涉及申请、时效、政策多个维度）
      - 单次向量检索只能捕捉一个角度，召回率低
      - LLM 重排能理解语义相关性，修正向量相似度排序的偏差
    """

    def __init__(self, api_key: str, base_url: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        """
        初始化工具管理器。

        api_key：Anthropic API Key，用于查询改写和结果重排时调用 LLM。
        base_url：自定义 API 地址，代理或私有部署时使用。
        model：执行查询改写和重排的 LLM 模型，建议用 Sonnet 系列（速度和质量均衡）。
        """
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model
        self._tools: Dict[str, Tool] = {}         # 工具注册表：name → Tool 对象
        self._cache: Dict[str, tuple] = {}        # 内存缓存：cache_key → (data, expire_at)

    # ── 注册 / 注销 ───────────────────────────────────────────────────────────

    def register(self, tool: Tool) -> None:
        """
        注册一个工具到管理器。

        同名工具会被覆盖（后注册的优先），适合热更新场景（如动态替换工具实现）。
        """
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def unregister(self, name: str) -> None:
        """
        注销一个工具。

        使用 pop(name, None) 而非 del，防止工具不存在时抛 KeyError。
        """
        self._tools.pop(name, None)

    # ── 核心调用接口 ──────────────────────────────────────────────────────────

    async def call(
        self,
        name: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        *,
        use_cache: bool = True,     # 是否使用缓存（默认开启）
        rerank_top_k: int = 0,      # 重排并取 Top-K（0 表示不重排，直接返回原始结果）
    ) -> ToolResult:
        """
        调用工具，完整执行链路：
          缓存检查 → 熔断检查 → 参数校验 → 执行（含超时）→ 统计更新 → 缓存写入 → 可选重排

        参数说明：
          name：工具名称（必须已注册）
          params：工具调用参数（会根据 schema 校验）
          context：调用上下文（用户信息、会话信息等，透传给 handler）
          use_cache：是否检查/写入缓存（幂等查询类工具建议开启，写操作建议关闭）
          rerank_top_k：重排并只返回前 K 个结果（针对返回列表的检索工具）
        """
        # 查找工具，不存在则立即返回错误（快速失败）
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(success=False, data=None, tool_name=name, error=f"工具不存在: {name}")

        # ── 第一步：缓存检查 ──────────────────────────────────────────────────
        # 缓存命中时直接返回，跳过所有后续步骤（包括熔断检查、实际调用）
        # 适合幂等的查询类工具，避免重复调用外部 API
        if use_cache and tool.cache_ttl > 0:
            cached = self._get_cache(name, params)
            if cached is not None:
                tool.stats.total += 1    # 缓存命中也计入总调用次数，统计准确
                tool.stats.success += 1
                return ToolResult(success=True, data=cached, tool_name=name, cached=True)

        # ── 第二步：熔断检查 ──────────────────────────────────────────────────
        # 熔断器拒绝请求时，尝试返回降级结果（而非直接报错）
        # 这样调用方仍然能得到一个"有意义"的响应，而不是 500 错误
        if not tool.breaker.allow():
            error = f"工具熔断中: {name}，请稍后重试"
            return await self._fallback_result(tool, params, context, error)

        # 记录调用开始时间（用单调时钟，不受系统时间影响）
        t0 = time.monotonic()
        tool.stats.total += 1  # 每次实际调用都计入总次数
        try:
            # ── 第三步：参数校验 ──────────────────────────────────────────────
            # 在实际调用前校验参数，快速暴露参数问题（比让 handler 内部报错更清晰）
            self._validate_params(tool, params)

            # ── 第四步：执行工具（含超时控制）────────────────────────────────
            # asyncio.wait_for 实现超时：超过 timeout_s 秒则抛 asyncio.TimeoutError
            # 这比在 handler 内部实现超时更统一，所有工具都受同样的超时保护
            data = await asyncio.wait_for(tool.handler(params, context), timeout=tool.timeout_s)
            latency = (time.monotonic() - t0) * 1000  # 转换为毫秒

            # ── 第五步：更新统计 ──────────────────────────────────────────────
            tool.stats.success += 1
            tool.stats.consecutive_fails = 0  # 成功则重置连续失败计数
            tool.stats.total_latency_ms += latency
            tool.breaker.record_success()      # 通知熔断器：此次调用成功

            # ── 第六步：写入缓存 ──────────────────────────────────────────────
            # 只有成功的结果才写入缓存（避免缓存错误数据）
            if tool.cache_ttl > 0:
                self._set_cache(name, params, data, tool.cache_ttl)

            # ── 第七步：可选重排 ──────────────────────────────────────────────
            # 只有同时满足三个条件才触发重排：
            #   1. rerank_top_k > 0（调用方明确要求重排）
            #   2. tool.supports_rerank（工具声明支持重排）
            #   3. isinstance(data, list)（结果是列表，才有重排意义）
            reranked = False
            if rerank_top_k > 0 and tool.supports_rerank and isinstance(data, list):
                query = params.get("query", "")  # 用 query 参数作为重排的参考问题
                data, reranked = await self._rerank(query, data, rerank_top_k), True

            return ToolResult(success=True, data=data, tool_name=name,
                              latency_ms=latency, reranked=reranked)

        except asyncio.TimeoutError:
            # 超时：记录失败统计并尝试降级
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()  # 通知熔断器：此次调用失败
            logger.error(f"工具超时: {name} ({tool.timeout_s}s)")
            return await self._fallback_result(tool, params, context, "执行超时")

        except Exception as ex:
            # 其他异常：同样记录失败统计并尝试降级
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            logger.error(f"工具异常: {name} — {ex}")
            return await self._fallback_result(tool, params, context, str(ex))

    async def _fallback_result(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
        error: str,
    ) -> ToolResult:
        """
        工具不可用时执行降级逻辑，返回有意义的降级结果。

        为什么需要降级而不是直接报错：
          - 直接暴露底层错误对用户体验很差（"工具超时"对用户没有意义）
          - 降级函数可以返回缓存的旧数据、静态默认值或友好的提示文案
          - 调用方代码不需要处理"降级"这种特殊状态，统一通过 ToolResult 消费

        如果工具没有定义 fallback，则直接返回失败结果。
        fallback 支持同步和异步两种形式（通过 asyncio.iscoroutine 判断）。
        """
        if tool.fallback is None:
            # 没有降级函数，直接返回失败
            return ToolResult(success=False, data=None, tool_name=tool.name, error=error)
        try:
            # 调用降级函数，支持 sync 和 async 两种写法
            data = tool.fallback(params, context, error)
            if asyncio.iscoroutine(data):
                data = await data  # 如果是协程（async），则 await 等待结果
            return ToolResult(
                success=True,      # 降级成功，视为一次"成功"（有数据返回）
                data=data,
                tool_name=tool.name,
                error=error,       # 保留原始错误信息，方便调用方知道是降级结果
            )
        except Exception as ex:
            # 降级函数本身也失败了，记录错误并返回彻底失败
            logger.error(f"工具降级失败: {tool.name} — {ex}")
            return ToolResult(success=False, data=None, tool_name=tool.name, error=f"{error}; fallback失败: {ex}")

    # ── 查询改写（解决召回不全）────────────────────────────────────────────────

    async def rewrite_query(self, query: str, n: int = 3) -> List[str]:
        """
        用 LLM 将原始查询改写为 n 个不同角度的子查询（Query Rewriting）。

        核心思路：
          单一查询词往往只能召回某一个语义角度的文档，导致召回率低。
          通过 LLM 的语言理解能力，把原始查询扩展为多个角度的子查询，
          每个子查询检索一批结果，合并后去重，显著提升召回覆盖率。

        示例：
          原始: "转诊流程"
          改写: ["如何申请转诊", "转诊需要多少天", "转诊政策是什么"]
          → 三个子查询分别召回不同文档，合并后覆盖了转诊话题的多个方面

        参数：
          query：原始用户查询
          n：生成子查询的数量（默认 3，太多会增加 LLM 调用成本和延迟）

        返回：
          包含原始查询和所有子查询的去重列表（原始查询排在第一位）
          失败时返回只含原始查询的列表（安全降级）
        """
        # 构建提示词，明确要求返回 JSON 数组格式，便于解析
        prompt = f"""将以下用户查询改写为 {n} 个不同角度的搜索子查询，用于检索知识库。
要求：每个子查询角度不同，覆盖原始问题的不同方面。
原始查询: "{query}"
返回 JSON 数组，例如: ["子查询1", "子查询2", "子查询3"]"""
        prompt = self._clean_text(prompt)
        try:
            # temperature=0.3：比 0.0 稍高，鼓励 LLM 生成多样化的子查询（而非重复表达）
            resp = await self._client.messages.create(
                model=self._model, max_tokens=256, temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 从返回文本中提取 JSON 数组部分（LLM 可能在数组前后带有说明文字）
            s, e = raw.find("["), raw.rfind("]") + 1
            queries = json.loads(raw[s:e])
            # dict.fromkeys 实现有序去重：保持顺序的同时去除重复项
            # 原始查询放在最前，确保其始终被检索到
            return list(dict.fromkeys([query] + queries))
        except Exception as ex:
            # LLM 改写失败时安全降级：只用原始查询，不影响主流程
            logger.warning(f"查询改写失败，使用原始查询: {ex}")
            return [query]

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        完整的检索优化链路：查询改写 → 并行召回 → 去重 → 重排 → Top-K

        这是本模块解决"检索不全、召回不好"问题的完整方案，
        整合了查询改写（rewrite_query）和结果重排（_rerank）两个优化手段。

        执行步骤详解：
          1. 查询改写：将原始查询扩展为 3 个子查询（覆盖不同角度）
          2. 并行召回：用 asyncio.gather 同时调用工具执行所有子查询（时间 = 最慢的那个）
          3. 合并去重：按内容 MD5 哈希去重，防止不同子查询召回同一条数据
          4. LLM 重排：对合并结果按相关性打分，取 Top-K

        参数：
          tool_name：检索工具的名称（工具必须支持 query 和 top_k 参数）
          query：原始用户查询
          top_k：最终返回的结果数量
          context：透传给工具的调用上下文
        """
        # ── 步骤 1：查询改写 ──────────────────────────────────────────────────
        sub_queries = await self.rewrite_query(query, n=3)
        logger.info(f"查询改写: {query!r} → {sub_queries}")

        # ── 步骤 2：并行召回 ──────────────────────────────────────────────────
        # 每个子查询多召回一些（max(top_k, 5)），合并后才有足够数量供重排
        # 用 asyncio.gather 并行执行所有子查询，总时间 = 最慢子查询的时间（而非累加）
        recall_k = max(top_k, 5)  # 确保每个子查询至少召回 5 条，避免合并后数量不足
        tasks = [
            self.call(tool_name, {"query": q, "top_k": recall_k}, context, use_cache=True)
            for q in sub_queries
        ]
        # return_exceptions=True：某个子查询失败时不影响其他子查询的结果
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # ── 步骤 3：合并去重 ──────────────────────────────────────────────────
        # 按内容 MD5 哈希去重：相同内容的文档（无论来自哪个子查询）只保留一份
        # 使用 dict.fromkeys 风格的 seen 集合，保持首次出现的顺序
        seen, merged = set(), []
        for r in results:
            # 跳过异常结果（return_exceptions=True 时失败的 task 返回 Exception 对象）
            if isinstance(r, ToolResult) and r.success and isinstance(r.data, list):
                for item in r.data:
                    # 将 item 序列化为字符串再哈希，作为去重 Key
                    key = hashlib.md5(str(item).encode()).hexdigest()
                    if key not in seen:
                        seen.add(key)
                        merged.append(item)

        # 所有子查询均无结果时，返回失败（data=[] 而非 None，便于调用方处理空列表）
        if not merged:
            return ToolResult(success=False, data=[], tool_name=tool_name, error="所有子查询均无结果")

        # ── 步骤 4：LLM 重排 + 取 Top-K ─────────────────────────────────────
        # _rerank 会用 LLM 对 merged 列表按相关性打分，返回排序后的 Top-K 结果
        reranked = await self._rerank(query, merged, top_k)
        return ToolResult(success=True, data=reranked, tool_name=tool_name, reranked=True)

    # ── 结果重排（解决召回不好）──────────────────────────────────────────────

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        """
        用 LLM 对召回结果重新打分排序（Reranking）。

        为什么需要重排：
          向量检索的余弦相似度分数衡量的是"语义相近"，
          但"语义相近"不等于"对用户有用"（比如相近的答案可能不够具体）。
          LLM 能理解语义细节和用户意图，用其对结果排序，
          重排后 Top-K 的质量（准确性、完整性）显著优于原始顺序。

        实现方式：
          将所有结果序列化后放入提示词，让 LLM 返回一个按相关性降序排列的索引列表，
          再按此索引重排原始 items，取前 top_k 个。

        失败处理：
          LLM 调用失败时，退化为直接截断原始列表（items[:top_k]），保证有结果返回。

        注意：
          items 数量已经超过 top_k 才会重排（否则直接返回），节省不必要的 LLM 调用。
        """
        # 数量不超过 top_k 时无需重排，直接返回（优化：避免浪费 LLM 调用）
        if len(items) <= top_k:
            return items

        # 将每个结果序列化为"序号. 内容"格式，限制每条最多 200 字符（避免超出 context）
        items_text = "\n".join(f"{i}. {json.dumps(item, ensure_ascii=False)[:200]}"
                               for i, item in enumerate(items))
        # 提示词要求 LLM 返回按相关性降序排列的索引列表（不是分数，而是索引，方便直接用于排序）
        prompt = f"""根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。
用户查询: "{query}"
检索结果:
{items_text}

返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
        prompt = self._clean_text(prompt)

        try:
            # temperature=0.0：排序任务要求确定性输出，关闭随机性
            resp = await self._client.messages.create(
                model=self._model, max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 从返回文本中提取 JSON 数组部分
            s, e = raw.find("["), raw.rfind("]") + 1
            order: List[int] = json.loads(raw[s:e])
            # 按 LLM 给出的索引顺序重排结果，同时过滤越界索引（防御 LLM 返回非法索引）
            reranked = [items[i] for i in order if 0 <= i < len(items)]
            return reranked[:top_k]  # 只取前 top_k 个
        except Exception as ex:
            # 重排失败时退化为截断原始列表（确保调用方有结果可用）
            logger.warning(f"重排失败，返回原始顺序: {ex}")
            return items[:top_k]

    # ── 缓存管理 ──────────────────────────────────────────────────────────────

    def _cache_key(self, name: str, params: Dict) -> str:
        """
        生成缓存 Key。

        格式："{tool_name}:{params_md5}"
        sort_keys=True 确保参数顺序不影响 Key（{"a":1,"b":2} 和 {"b":2,"a":1} 视为同一个请求）。
        """
        return f"{name}:{hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()}"

    def _get_cache(self, name: str, params: Dict) -> Optional[Any]:
        """
        读取缓存，命中且未过期时返回数据，否则返回 None。

        为什么用 time.monotonic() 而非 time.time()：
          - 缓存过期是基于"经过了多少时间"，而非"现在是几点"
          - monotonic 不受系统时钟调整影响，更适合计算时间差
        过期的缓存会被立即删除（惰性清理），避免积累无效条目。
        """
        key = self._cache_key(name, params)
        if key in self._cache:
            data, expire_at = self._cache[key]
            if time.monotonic() < expire_at:
                return data  # 未过期：返回缓存数据
            del self._cache[key]  # 已过期：删除条目（惰性清理）
        return None

    def _set_cache(self, name: str, params: Dict, data: Any, ttl: float) -> None:
        """
        写入缓存，同时执行容量控制（最多 5000 条）。

        容量控制策略：超过 5000 条时删除最旧的 1/4（1250 条）。
        这是一种简单的"近似 LRU"：因为字典（Python 3.7+ 保证插入顺序），
        最旧的 Key 在字典最前面，直接取前 1250 个删除即可。
        为什么不用真正的 LRU：内存缓存场景下，简单截断已够用，
        实现真正的 LRU 需要额外数据结构，复杂度不值得。
        """
        if len(self._cache) >= 5000:
            # 删除最旧的 1/4 条目（字典遍历顺序即插入顺序，最旧的在最前面）
            for k in list(self._cache)[:1250]:
                del self._cache[k]
        # 存入数据，过期时间 = 当前单调时间 + TTL
        self._cache[self._cache_key(name, params)] = (data, time.monotonic() + ttl)

    # ── 参数校验 ──────────────────────────────────────────────────────────────

    # 类型映射表：JSON Schema 类型名 → Python 内置类型
    # 在 _validate_params 中用于判断参数值类型是否符合 schema 定义
    _TYPE_MAP = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}

    def _validate_params(self, tool: Tool, params: Dict[str, Any]) -> None:
        """
        根据工具的 JSON Schema 校验参数合法性。

        校验内容：
          1. 必填字段检查：schema.required 中列出的字段必须在 params 中存在
          2. 类型检查：params 中的值类型必须符合 schema.properties 中的 type 定义

        为什么在这里校验而不在 handler 内部：
          - 统一的校验逻辑，所有工具都受同样的约束，不需要每个工具自己实现
          - 校验在实际调用前执行，参数不合法时直接报 ValueError（快速失败）
          - 错误信息统一，便于调用方处理

        注意：这里只做基础校验（必填 + 类型），不校验值的范围、枚举等复杂约束。
        """
        schema = tool.schema
        required = schema.get("required", [])       # 必填字段列表
        properties = schema.get("properties", {})   # 字段定义（包含 type 等信息）

        # 检查所有必填字段是否存在
        for field in required:
            if field not in params:
                raise ValueError(f"工具 {tool.name} 缺少必需参数: {field}")

        # 检查已传入参数的类型是否符合 schema 定义
        for key, value in params.items():
            if key in properties:
                expected_type = properties[key].get("type")
                # 只校验 _TYPE_MAP 中有对应 Python 类型的情况（未知类型跳过）
                if expected_type and expected_type in self._TYPE_MAP:
                    if not isinstance(value, self._TYPE_MAP[expected_type]):
                        raise ValueError(
                            f"工具 {tool.name} 参数 {key} 类型错误: 期望 {expected_type}，实际 {type(value).__name__}"
                        )

    @staticmethod
    def _clean_text(value: Any) -> str:
        """
        移除 Unicode 代理字符，避免 LLM 请求因编码问题失败。

        与 MemoryManager._safe_text 逻辑相同，但作为静态方法独立存在，
        避免两个模块之间产生不必要的依赖关系。
        """
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    # ── 统计信息导出 ──────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """
        导出所有已注册工具的运行时统计信息。

        返回格式为字典，Key 为工具名称，Value 为该工具的统计摘要：
          - total：总调用次数
          - success_rate：成功率（0.0 ~ 1.0）
          - avg_latency_ms：平均延迟（毫秒）
          - consecutive_fails：当前连续失败次数
          - circuit_state：熔断器状态（closed/open/half_open）

        这些数据可以接入 Prometheus、Grafana 等监控系统，实现工具健康度可视化。
        round() 处理浮点数精度，避免输出过长的小数。
        """
        return {
            name: {
                "total": t.stats.total,
                "success_rate": round(t.stats.success_rate, 3),       # 保留 3 位小数
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),   # 保留 1 位小数（毫秒级精度足够）
                "consecutive_fails": t.stats.consecutive_fails,
                "circuit_state": t.breaker.state.value,               # 枚举转字符串
            }
            for name, t in self._tools.items()
        }
