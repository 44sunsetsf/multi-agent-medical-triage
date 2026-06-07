"""
亮点：利用 Monitor 监控 Agent 在线表现

核心问题：如何利用 Monitor 监控 Agent 的在线表现？

本模块的答案：
  1. 实时采集 —— 每隔 N 秒从 Orchestrator 和 ToolManager 拉取最新统计
  2. 异常检测 —— Z-score 统计方法，自动发现指标突变
  3. 路由反馈 —— 将 Agent 成功率/延迟写回 Orchestrator，
     Orchestrator 的 _best_agent() 会据此动态调整路由权重
  4. 优化建议 —— 基于规则生成可操作的优化建议（不是空话）
  5. 告警 —— 超阈值时打日志 + 可选 Webhook

整体架构（闭环反馈）：
  Orchestrator/ToolManager → 记录请求统计
       ↓（每 N 秒）
  PerformanceMonitor._collect() 拉取统计
       ↓
  AnomalyDetector 检测指标突变
       ↓
  _routing_penalty() 计算降权系数
       ↓（写回）
  Orchestrator.update_routing_penalties() 更新路由权重
       ↓
  _best_agent() 在下次路由时自动绕开表现差的 Agent
"""
import asyncio  # 异步事件循环，用于周期性采集任务
import logging
import statistics  # 标准库统计模块，用于计算均值和标准差
import time
from collections import defaultdict, deque  # defaultdict 自动初始化字典，deque 用于滑动窗口
from dataclasses import asdict, dataclass, field  # 轻量级数据类，asdict 用于序列化
from datetime import datetime
from enum import Enum
from typing import Any, Deque, Dict, List, Optional

import httpx  # 异步 HTTP 客户端，用于发送告警 Webhook
from prometheus_client import Counter, Gauge, Histogram, start_http_server  # 可观测性指标

# 获取本模块日志记录器
logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class Severity(Enum):
    """
    告警严重程度枚举。

    级别从低到高：INFO < WARNING < ERROR < CRITICAL
    不同级别对应不同的处理优先级：
      INFO     - 仅记录，不需要立即处理
      WARNING  - 需要关注，可能即将出现问题
      ERROR    - 服务质量下降，需要尽快处理
      CRITICAL - 严重故障，需要立即处理
    """
    INFO     = "info"
    WARNING  = "warning"
    ERROR    = "error"
    CRITICAL = "critical"


@dataclass
class Alert:
    """
    告警记录，描述一次指标超阈值事件。

    使用 dataclass 而非普通类的原因：
      - 自动生成 __init__、__repr__ 等方法，减少样板代码
      - asdict() 可以直接序列化为 dict，方便通过 Webhook 发送 JSON
    """
    severity:    Severity   # 告警严重级别
    metric:      str        # 触发告警的指标名称（如 "agent_success_rate:general_agent"）
    message:     str        # 人类可读的告警描述
    value:       float      # 触发告警时的指标实际值
    threshold:   float      # 告警阈值
    # 告警发生时间，默认为当前时间的 ISO 格式字符串
    ts:          str = field(default_factory=lambda: datetime.now().isoformat())
    resolved:    bool = False  # 告警是否已恢复（用于告警收敛，避免重复通知）


@dataclass
class Suggestion:
    """
    可操作的优化建议。

    区别于普通告警的关键：不只告诉你"出了什么问题"，还告诉你"该怎么做"。
    action 字段包含具体的操作步骤，避免模糊的"请检查系统"这类无效建议。
    """
    title:       str    # 建议标题（简洁描述问题）
    detail:      str    # 问题详情（当前指标数值、状态等）
    action:      str    # 具体操作步骤（可执行的行动指南）
    priority:    int    # 优先级 1-10，数字越大越紧急，用于排序展示


# ── 异常检测 ──────────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    基于滑动窗口 Z-score 的异常检测器。

    核心算法：Z-score（标准分数）
      Z-score = |当前值 - 历史均值| / 历史标准差
      超过 sensitivity 倍标准差则判定为异常。

    为什么用 Z-score 而不是固定阈值？
      固定阈值（如"成功率 < 0.9 则告警"）无法感知指标的"正常波动范围"。
      例如某工具的成功率历史上稳定在 99.5%，突然降到 95% 就是异常；
      但另一工具历史上就只有 80-85%，降到 78% 未必是真正的异常突变。
      Z-score 基于历史统计自动适应每个指标的正常范围，更智能。

    滑动窗口（deque）的作用：
      只保留最近 window 个数据点，避免历史数据无限增长，
      同时让统计结果能反映近期趋势而非全局历史。
    """

    def __init__(self, window: int = 60, sensitivity: float = 2.5):
        """
        参数：
          window      - 滑动窗口大小，保留最近 N 个数据点（默认 60 个采集周期，即约 10 分钟）
          sensitivity - Z-score 阈值，超过此值判定为异常（默认 2.5 倍标准差）
                        值越小越敏感（更多告警），值越大越宽松（更少误报）
        """
        self._window      = window
        self._sensitivity = sensitivity
        # 每个指标维护独立的滑动窗口（历史数据缓冲区）
        # defaultdict 确保访问不存在的 key 时自动创建空 deque，无需手动初始化
        # deque(maxlen=window) 是循环缓冲区，超出容量时自动丢弃最旧的数据
        self._history: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window))

    def record(self, metric: str, value: float) -> Optional[Dict[str, Any]]:
        """
        记录一个指标的新数据点，并检测是否为异常。

        算法步骤：
          1. 将新值加入该指标的历史缓冲区
          2. 数据不足（< 窗口一半）时跳过检测，避免误报
          3. 计算历史均值和标准差
          4. 计算 Z-score = |当前值 - 均值| / 标准差
          5. Z-score > sensitivity 时返回异常信息

        参数：
          metric - 指标名称（如 "agent_success_rate:general_agent"）
          value  - 当前指标值

        返回：
          异常时返回包含 z_score、severity 等信息的 dict；
          正常时返回 None
        """
        buf = self._history[metric]
        buf.append(value)  # 将新值加入滑动窗口（超出 maxlen 时自动移除最旧值）

        # 数据不足时不检测：统计意义不足，容易误报
        # 要求至少有一半窗口的数据才开始检测（如 window=60，至少需要 30 个点）
        if len(buf) < self._window // 2:
            return None  # 数据不足，跳过检测

        mean  = statistics.mean(buf)
        # stdev() 计算样本标准差（除以 N-1），需要至少 2 个数据点
        stdev = statistics.stdev(buf) if len(buf) > 1 else 0.0
        if stdev == 0:
            # 标准差为 0 意味着所有历史值完全相同，无法计算 Z-score
            # 此时当前值如果也等于历史值，则不是异常；如果不同，是明显突变（但本方法不处理）
            return None

        # 计算 Z-score：当前值偏离均值多少个标准差（取绝对值，不区分方向）
        z = abs(value - mean) / stdev

        if z > self._sensitivity:
            return {
                "metric":   metric,
                "value":    value,
                "mean":     mean,
                "z_score":  round(z, 2),
                # 严重度分级：超过 1.5 倍 sensitivity 为 high，否则为 medium
                # 例如 sensitivity=2.5，z>3.75 为 high，2.5<z<=3.75 为 medium
                "severity": "high" if z > self._sensitivity * 1.5 else "medium",
            }
        return None  # 正常范围内，返回 None


# ── 性能监控器 ────────────────────────────────────────────────────────────────

class PerformanceMonitor:
    """
    Agent 在线表现监控器。

    与 Orchestrator 的联动（闭环反馈）：
      Monitor 采集 → 发现某 Agent 成功率下降 →
      Orchestrator.get_stats() 中该 Agent 的 routing_score 自动降低 →
      _best_agent() 路由时自动绕开该 Agent

    这就是"利用 Monitor 监控在线表现"的闭环：
    不只是监控告警，而是让监控结果直接影响路由决策，实现自动降级。

    Prometheus 集成（可选）：
      如果传入 prometheus_port，会启动一个 HTTP 服务暴露 /metrics 端点，
      可以被 Prometheus 抓取，在 Grafana 中可视化实时指标。
      如果不传，则只有内存中的统计数据（适合开发/测试环境）。
    """

    # 各指标的告警阈值配置
    # 格式：指标名 -> (阈值, 严重级别, 比较方向)
    # "less_than" 表示值低于阈值时告警（如成功率），"greater_than" 表示值高于阈值时告警（如延迟）
    THRESHOLDS = {
        "agent_success_rate":  (0.90, Severity.ERROR,   "less_than"),    # Agent 成功率低于 90% 报错
        "tool_success_rate":   (0.95, Severity.WARNING,  "less_than"),   # 工具成功率低于 95% 预警
        "agent_avg_ms":        (3000, Severity.WARNING,  "greater_than"), # Agent 平均延迟超过 3 秒预警
        "tool_avg_ms":         (5000, Severity.ERROR,    "greater_than"), # 工具平均延迟超过 5 秒报错
    }

    def __init__(
        self,
        orchestrator,
        tool_manager,
        interval_s:       float = 10.0,
        webhook_url:      Optional[str] = None,
        prometheus_port:  Optional[int] = None,   # None = 不启动 Prometheus 服务
    ):
        """
        初始化性能监控器。

        参数：
          orchestrator     - Agent 编排器实例，提供 get_stats() 和 update_routing_penalties()
          tool_manager     - MCP 工具管理器实例，提供 get_stats()
          interval_s       - 采集间隔（秒），默认每 10 秒采集一次
          webhook_url      - 告警 Webhook 地址（可选），告警时发送 POST 请求
          prometheus_port  - Prometheus 指标服务端口（可选），None 表示不启动
        """
        self._orchestrator = orchestrator
        self._tool_manager = tool_manager
        self._interval     = interval_s
        self._webhook      = webhook_url
        # 异常检测器，维护各指标的历史数据并执行 Z-score 检测
        self._detector     = AnomalyDetector()

        self._alerts:      List[Alert]      = []   # 告警历史记录（累积，不清空）
        self._suggestions: List[Suggestion] = []   # 优化建议列表（去重后累积）
        self._active       = False                  # 监控循环是否正在运行
        self._task:        Optional[asyncio.Task] = None  # 后台采集任务

        # Prometheus 指标对象字典，key 为指标名
        self._prom: Dict[str, Any] = {}
        if prometheus_port:
            self._setup_prometheus(prometheus_port)

    def _setup_prometheus(self, port: int) -> None:
        """
        初始化 Prometheus 指标并启动 HTTP 服务。

        Prometheus 指标类型说明：
          - Gauge   : 当前值（可升可降），适合成功率、在线连接数等
          - Histogram: 分布统计（自动统计 p50/p95/p99），适合延迟
          - Counter : 单调递增计数器，适合总请求数、错误数等

        labels 参数定义维度标签，使单个指标可以按 agent/tool 维度细分查询。
        例如 agent_success_rate{agent="general_agent"} 可以单独查看某个 Agent 的成功率。
        """
        self._prom = {
            "agent_success_rate": Gauge("agent_success_rate", "Agent 成功率", ["agent"]),
            "agent_latency_ms":   Histogram("agent_latency_ms", "Agent 延迟", ["agent"]),
            "tool_success_rate":  Gauge("tool_success_rate", "工具成功率", ["tool"]),
            "requests_total":     Counter("requests_total", "总请求数"),
        }
        # 启动 HTTP 服务，Prometheus 会定期抓取 http://host:port/metrics
        start_http_server(port)
        logger.info(f"Prometheus 已启动: :{port}")

    # ── 生命周期 ──────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        启动后台采集循环（异步任务）。

        使用 asyncio.create_task() 在事件循环中创建后台任务，
        这样采集过程不会阻塞主业务逻辑（处理用户请求）。
        幂等性：如果已经启动，重复调用不会创建重复任务。
        """
        if self._active:
            return  # 防止重复启动，确保只有一个采集循环在运行
        self._active = True
        # create_task() 将 _loop 协程提交到事件循环，立即返回（不等待完成）
        self._task   = asyncio.create_task(self._loop())
        logger.info(f"Monitor 已启动，采集间隔 {self._interval}s")

    async def stop(self) -> None:
        """
        停止后台采集循环。

        cancel() 会向任务发送取消信号，任务在下次 await 时抛出 CancelledError。
        await self._task 等待任务真正结束，避免任务还在运行就释放资源。
        try/except CancelledError 是 asyncio 的标准取消处理模式。
        """
        self._active = False
        if self._task:
            self._task.cancel()
            try:
                await self._task  # 等待任务响应取消信号并完全停止
            except asyncio.CancelledError:
                pass  # 取消成功，CancelledError 是预期异常，忽略即可

    # ── 采集循环 ──────────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        """
        周期性采集的主循环。

        使用 while + asyncio.sleep() 而不是定时器的原因：
          - 简单直观，易于理解和调试
          - asyncio.sleep() 不会阻塞事件循环（其他协程可以在此期间运行）
          - try/except 包裹 _collect() 确保单次采集失败不会中断整个监控服务
        """
        while self._active:
            try:
                await self._collect()  # 执行一次采集
            except Exception as ex:
                # 捕获所有异常，记录日志后继续循环
                # 如果不捕获，一次采集异常会导致整个监控停止
                logger.error(f"Monitor 采集异常: {ex}")
            await asyncio.sleep(self._interval)  # 等待下一个采集周期

    async def _collect(self) -> None:
        """
        核心方法：采集一次 Agent 和工具的实时统计，完成检测、告警、反馈。

        关键设计：
          这里读取的 stats 是 Orchestrator/ToolManager 在处理每个请求时实时更新的，
          Monitor 不需要在业务代码中额外埋点，只需在这里定期拉取统计快照。
          这种"拉取"而非"推送"的设计，降低了业务代码的复杂度。

        执行步骤：
          1. 从 Orchestrator 获取各 Agent 的成功率、平均延迟等统计
          2. 对每个 Agent 的指标执行 Z-score 异常检测
          3. 对每个 Agent 的指标执行阈值告警检查
          4. 将指标写入 Prometheus（如已启用）
          5. 计算每个 Agent 的路由降权系数
          6. 从 ToolManager 获取各工具的统计并执行同样流程
          7. 将路由降权系数写回 Orchestrator（闭环反馈的关键步骤）
          8. 根据 Agent 成功率生成路由优化建议
        """
        # 获取 Orchestrator 和 ToolManager 的最新统计快照
        agent_stats = self._orchestrator.get_stats()
        tool_stats  = self._tool_manager.get_stats()
        # 收集每个 Agent 的路由降权系数，最后批量写回 Orchestrator
        routing_penalties: Dict[str, float] = {}

        # ── Agent 指标处理 ────────────────────────────────────────────────────
        for agent_key, s in agent_stats.items():
            sr  = s["success_rate"]   # 成功率（0.0-1.0）
            ms  = s["avg_ms"]          # 平均延迟（毫秒）

            # Z-score 异常检测：检测指标是否突然偏离历史正常范围
            # metric 名称加上 agent_key 作为前缀，确保不同 Agent 的指标独立统计
            for metric, value in [("agent_success_rate", sr), ("agent_avg_ms", ms)]:
                anomaly = self._detector.record(f"{metric}:{agent_key}", value)
                if anomaly:
                    # 检测到异常（Z-score 超阈值），打告警日志
                    logger.warning(f"异常检测 [{agent_key}] {metric}={value:.3f} z={anomaly['z_score']}")

            # 固定阈值告警（与 Z-score 异常检测并行，互补）
            # 异常检测关注"突变"，固定阈值关注"绝对值是否合格"
            self._check_threshold("agent_success_rate", sr, agent_key)
            self._check_threshold("agent_avg_ms", ms, agent_key)

            # 更新 Prometheus 指标（仅在已启用 Prometheus 时执行）
            if "agent_success_rate" in self._prom:
                # labels(agent=agent_key) 设置维度标签，使指标可以按 Agent 分别查询
                self._prom["agent_success_rate"].labels(agent=agent_key).set(sr)
                # observe() 将延迟值记录到直方图，Prometheus 会自动统计分位数
                self._prom["agent_latency_ms"].labels(agent=agent_key).observe(ms)

            # 根据成功率和延迟计算该 Agent 的路由降权系数（0=不降权，0.9=严重降权）
            routing_penalties[agent_key] = self._routing_penalty(sr, ms)

        # ── 工具指标处理 ──────────────────────────────────────────────────────
        for tool_name, s in tool_stats.items():
            sr = s["success_rate"]        # 工具成功率
            ms = s["avg_latency_ms"]      # 工具平均延迟
            cf = s["consecutive_fails"]   # 连续失败次数（熔断相关）

            # 工具的阈值告警（标准与 Agent 类似）
            self._check_threshold("tool_success_rate", sr, tool_name)
            self._check_threshold("tool_avg_ms", ms, tool_name)

            if "tool_success_rate" in self._prom:
                self._prom["tool_success_rate"].labels(tool=tool_name).set(sr)

            # 连续失败 3 次以上，生成高优先级优化建议
            # 连续失败是熔断器触发的前兆，需要及时干预
            if cf >= 3:
                self._add_suggestion(Suggestion(
                    title=f"工具 {tool_name} 连续失败 {cf} 次",
                    detail=f"成功率 {sr:.1%}，平均延迟 {ms:.0f}ms，熔断状态: {s['circuit_state']}",
                    action="1. 检查工具依赖服务是否正常\n2. 查看错误日志\n3. 考虑增加超时时间或降级策略",
                    priority=9,  # 优先级 9/10，非常紧急
                ))

        # ── 路由反馈闭环 ──────────────────────────────────────────────────────
        # 使用 getattr 安全获取方法（防止 Orchestrator 没有实现该方法时崩溃）
        # 这是"防御性编程"，确保 Monitor 即使在 Orchestrator 版本不匹配时也能正常运行
        updater = getattr(self._orchestrator, "update_routing_penalties", None)
        if updater:
            # 将采集到的表现数据写回 Orchestrator，影响后续路由决策
            # 这是监控 → 路由的闭环反馈，是本模块最核心的功能
            updater(routing_penalties)
        # 生成基于 Agent 成功率的路由优化建议
        self._generate_routing_suggestions(agent_stats)

    @staticmethod
    def _routing_penalty(success_rate: float, avg_ms: float) -> float:
        """
        将 Agent 在线表现（成功率 + 延迟）转换为路由降权系数。

        降权系数（penalty）含义：
          0.0 = 表现完美，不降权
          0.9 = 表现极差，降权到几乎不被路由选中

        计算规则：
          1. 成功率低于 90%：每低 1% 增加 0.02 的降权，最多增加 0.5
          2. 平均延迟超过 3000ms：每超出 10000ms 增加 0.1 的降权，最多增加 0.4
          3. 两项之和上限为 0.9（保留 10% 机会，避免完全饥饿某个 Agent）

        这个计算是 Monitor 影响 Orchestrator 路由的核心机制：
        性能越差的 Agent，routing_score 越低，被路由选中的概率越小。
        """
        penalty = 0.0
        # 成功率低于 90% 时计算成功率惩罚
        # (0.90 - success_rate) * 2 将差距放大：每低 1% 增加 0.02 的 penalty
        if success_rate < 0.90:
            penalty += min(0.5, (0.90 - success_rate) * 2)
        # 延迟超过 3000ms 时计算延迟惩罚
        # (avg_ms - 3000) / 10000 将延迟转换为 penalty：超出 10 秒增加 0.1
        if avg_ms > 3000:
            penalty += min(0.4, (avg_ms - 3000) / 10000)
        # 上限 0.9，确保即使表现极差的 Agent 也有 10% 的机会被选中（避免完全饿死）
        return min(penalty, 0.9)

    def _check_threshold(self, metric: str, value: float, label: str) -> None:
        """
        检查单个指标是否超过预设阈值，超过则创建告警并可选发送 Webhook。

        参数：
          metric - 指标名称（必须在 THRESHOLDS 中定义）
          value  - 当前指标值
          label  - 关联的 Agent 或工具名称（用于告警消息的可读性）
        """
        if metric not in self.THRESHOLDS:
            return  # 未配置阈值的指标直接跳过
        threshold, severity, operator = self.THRESHOLDS[metric]
        # 根据比较方向判断是否触发告警
        triggered = (operator == "less_than" and value < threshold) or \
                    (operator == "greater_than" and value > threshold)
        if triggered:
            alert = Alert(
                severity=severity,
                metric=f"{metric}:{label}",  # 指标名+标签，便于识别是哪个 Agent/工具的问题
                message=f"{label} 的 {metric} = {value:.3f}，阈值 {threshold}",
                value=value,
                threshold=threshold,
            )
            self._alerts.append(alert)
            # 告警打到日志，运维人员可以通过日志监控系统（如 ELK）收到通知
            logger.warning(f"[{severity.value.upper()}] {alert.message}")
            # 如果配置了 Webhook（如飞书机器人、PagerDuty 等），异步发送通知
            # 使用 create_task() 异步发送，不阻塞当前采集循环
            if self._webhook:
                asyncio.create_task(self._send_webhook(alert))

    def _generate_routing_suggestions(self, agent_stats: Dict[str, Any]) -> None:
        """
        根据 Agent 成功率生成路由优化建议。

        这是 Monitor → Orchestrator 反馈闭环的体现：
          Monitor 不只是"发现问题"，还要给出"如何解决"的具体建议，
          指导运维人员优化 Agent 配置或调整路由策略。

        触发条件：成功率 < 85% 且累计请求数 > 10（排除样本过少的误判）
        """
        for agent_key, s in agent_stats.items():
            # 两个条件并用：
            # 1. success_rate < 0.85 确保问题真实存在
            # 2. s["total"] > 10 确保有足够样本，排除刚启动时少量请求导致的误判
            if s["success_rate"] < 0.85 and s["total"] > 10:
                self._add_suggestion(Suggestion(
                    title=f"Agent {agent_key} 成功率偏低",
                    detail=f"成功率 {s['success_rate']:.1%}，路由评分 {s['routing_score']:.3f}",
                    action=(
                        "Orchestrator 的 _best_agent() 已自动降低该 Agent 的路由权重。\n"
                        "建议：1. 检查 system_prompt 是否需要优化\n"
                        "      2. 检查该类型问题的复杂度是否超出 Agent 能力\n"
                        "      3. 考虑增加同类型 Agent 实例"
                    ),
                    priority=8,  # 优先级 8/10，较紧急
                ))

    def _add_suggestion(self, s: Suggestion) -> None:
        """
        添加优化建议，自动去重（相同 title 不重复添加）。

        去重的必要性：
          Monitor 每隔 N 秒采集一次，如果某问题持续存在，
          每次采集都会生成相同的建议，导致建议列表中出现大量重复项。
          通过 title 去重，确保同一问题只出现一条建议。
        """
        # any() 遍历现有建议，如果已有相同 title 则跳过
        if not any(x.title == s.title for x in self._suggestions):
            self._suggestions.append(s)
            logger.info(f"优化建议 [P{s.priority}]: {s.title}")

    async def _send_webhook(self, alert: Alert) -> None:
        """
        异步发送告警 Webhook 通知。

        使用 httpx.AsyncClient 而非 requests 的原因：
          requests 是同步库，在异步事件循环中会阻塞其他协程。
          httpx 原生支持异步，timeout=5.0 防止因 Webhook 服务不可用而导致长时间阻塞。

        asdict(alert) 将 Alert dataclass 转为普通 dict，确保 JSON 序列化成功。
        注意：Severity 枚举值也会被正确转换（asdict 递归处理嵌套对象）。
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                await c.post(self._webhook, json=asdict(alert))  # type: ignore
        except Exception as ex:
            # Webhook 发送失败不应影响监控功能，只记录日志
            logger.error(f"Webhook 发送失败: {ex}")

    # ── 查询接口 ──────────────────────────────────────────────────────────────

    def summary(self) -> Dict[str, Any]:
        """
        返回当前监控摘要，供 API 层暴露给前端或其他服务。

        返回内容：
          agent_stats   - 各 Agent 的实时统计（直接来自 Orchestrator）
          tool_stats    - 各工具的实时统计（直接来自 ToolManager）
          active_alerts - 未恢复的告警（最近 10 条），resolved=True 的已过滤掉
          suggestions   - 优先级最高的 5 条优化建议（按 priority 降序）

        设计考虑：
          - 只返回最近 10 条未恢复告警，避免历史告警淹没当前问题
          - 只返回前 5 条建议，按优先级排序，确保最紧急的问题排在最前面
        """
        return {
            "agent_stats":   self._orchestrator.get_stats(),
            "tool_stats":    self._tool_manager.get_stats(),
            # 过滤掉已恢复的告警，取最近 10 条，[-10:] 保证最多返回 10 条
            "active_alerts": [asdict(a) for a in self._alerts if not a.resolved][-10:],
            # 按优先级降序排列，只返回前 5 条最重要的建议
            "suggestions":   [
                {"title": s.title, "action": s.action, "priority": s.priority}
                for s in sorted(self._suggestions, key=lambda x: -x.priority)[:5]
            ],
        }
