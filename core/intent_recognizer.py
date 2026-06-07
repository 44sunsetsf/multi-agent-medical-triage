"""
亮点：端到端意图识别

三路融合策略：
  1. LLM 语义理解（权重 70%）—— 主力，理解复杂语义和上下文
  2. Embedding 向量相似度（权重 20%）—— 快速匹配常见表达
  3. 关键词模式匹配（权重 10%）—— 零延迟兜底

三路结果通过加权投票合并，置信度低于阈值时降级为 OTHER。
LLM 和 Embedding 并行调用，不串行等待。
"""
import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

# 使用模块级 logger，方便运行时按模块名过滤日志
logger = logging.getLogger(__name__)


class IntentCategory(Enum):
    """
    用户意图的分类枚举，覆盖医疗分诊场景中最常见的意图类型。

    设计原则：
      - 每个值对应一类语义上内聚的用户需求，不过细也不过粗
      - 枚举值（字符串）与 LLM prompt 中的"可选意图"列表保持一致，
        方便直接用 IntentCategory(data["intent"]) 做类型转换
      - OTHER 作为兜底，当三路识别都不确定时使用，避免强行分类出错
    """
    QUERY      = "query"       # 查询信息（检查报告、预约进度等）
    COMPLAINT  = "complaint"   # 投诉不满（等待太久、服务差等）
    REQUEST    = "request"     # 请求操作（取消预约、转诊申请等）
    GREETING   = "greeting"    # 问候（对话开场白）
    ESCALATION = "escalation"  # 要求升级/转诊（病情加重、紧急情况等）
    SYMPTOM    = "symptom"     # 症状咨询（疼痛、发烧、不适描述等）
    BILLING    = "billing"     # 医保/费用（报销咨询、发票申请等）
    ACCOUNT    = "account"     # 档案管理（联系方式修改、注销等）
    FEEDBACK   = "feedback"    # 正面反馈（好评、表扬等）
    OTHER      = "other"       # 无法归类的意图，作为安全兜底


class UrgencyLevel(Enum):
    """
    用户消息的紧急程度枚举，用整数值表示级别高低（值越大越紧急）。

    之所以用整数值而非字符串，是因为这样可以直接做大小比较（level >= HIGH）；
    但当前代码中主要通过枚举成员直接比较，整数值目前主要起语义标注作用。
    """
    LOW      = 1   # 低优先级，正常响应时间即可
    MEDIUM   = 2   # 中等优先级，用户有一定时间期待
    HIGH     = 3   # 高优先级，用户希望尽快处理
    CRITICAL = 4   # 紧急，触发后直接走升级路由，绕过普通 Agent


@dataclass
class IntentResult:
    """
    意图识别的完整结果，包含主意图和所有辅助信息。

    将所有字段打包成 dataclass 而非裸字典，好处是：
      - 类型安全（IDE 可以检查字段访问）
      - 自文档化（字段名即说明）
      - 方便序列化（可用 dataclasses.asdict() 转为字典）
    """
    intent:     IntentCategory            # 识别出的主意图类别
    confidence: float                     # LLM 给出的置信度（0~1），来自 LLM 路径
    urgency:    UrgencyLevel              # 紧急程度，基于关键词规则判断
    entities:   Dict[str, List[str]]      # 从消息中提取的结构化实体（科室、症状等）
    reasoning:  str                       # LLM 的一句话说明，方便调试和日志追踪
    latency_ms: float                     # 整个识别流程的端到端耗时（毫秒）


# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────

# 每个意图类别对应若干典型用户消息示例。
# 这份数据承担双重职责：
#   1. 在 _llm_recognize() 中作为 Few-shot 示例注入 LLM prompt，
#      引导 LLM 按照一致的格式和语义理解意图
#   2. 在 _embedding_recognize() 中作为向量检索的"参考库"，
#      计算用户消息与每类意图的语义相似度
# 所以模板质量直接影响两种识别策略的效果，应当覆盖真实用户表达的多样性。
_TEMPLATES: Dict[IntentCategory, List[str]] = {
    IntentCategory.QUERY:      ["我的检查报告出来了吗？", "我预约的科室在哪里？", "下次复诊是什么时候？"],
    IntentCategory.COMPLAINT:  ["排队等了好几个小时！", "服务太差了！", "一直没人处理！"],
    IntentCategory.REQUEST:    ["帮我取消预约", "我想转诊到其他科室", "请协助改签时间"],
    IntentCategory.GREETING:   ["你好", "嗨，有人吗", "早上好"],
    IntentCategory.ESCALATION: ["我现在很难受，需要马上看医生！", "转诊到上级医院", "情况紧急，请立刻处理"],
    IntentCategory.SYMPTOM:    ["我最近一直头疼、发烧", "咳嗽好几天了，怎么办", "肚子疼得厉害"],
    IntentCategory.BILLING:    ["这次检查能报销吗？", "申请医保报销", "发票问题"],
    IntentCategory.ACCOUNT:    ["修改联系电话", "注销账户", "更新就诊档案信息"],
    IntentCategory.FEEDBACK:   ["医生很专业，谢谢！", "非常满意", "给医生点个赞"],
}

# 紧急关键词字典，按级别从高到低定义触发词。
# 使用字典而非列表的原因：可以直接迭代 level 和 kws，
# 在 _urgency() 中一旦命中就立即返回对应级别，不再检查更低级别。
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["紧急", "emergency", "urgent", "asap", "立刻"],
    UrgencyLevel.HIGH:     ["今天", "马上", "尽快", "hurry", "now"],
    UrgencyLevel.MEDIUM:   ["这周", "soon", "快点"],
    # LOW 不需要关键词，是默认兜底级别
}


def _cosine(a: List[float], b: List[float]) -> float:
    """
    计算两个向量的余弦相似度，不依赖 numpy，纯 Python 实现。

    余弦相似度 = (a·b) / (|a| × |b|)
      - 值域 [-1, 1]，越接近 1 表示越相似
      - 对向量的模（长度）不敏感，只关注方向，适合文本语义比较

    为什么不用 numpy？
      - 避免引入额外依赖，减少部署包体积
      - 模板向量维度较低（256 维），Python 列表推导式的性能足够
      - 如果未来性能成为瓶颈，可以无缝替换为 numpy.dot / numpy.linalg.norm

    na 或 nb 为 0（零向量）时返回 0，防止除以零。
    """
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class IntentRecognizer:
    """
    端到端意图识别器，实现三路融合策略。

    设计决策：
      - 不加载任何本地 ML 模型（无 PyTorch/TF 依赖），所有 AI 能力通过 API 调用
      - 三路策略互为备份：LLM 失败时 Embedding + Pattern 兜底；
        Embedding 不可用（兼容 API 无该接口）时权重自动转移到 LLM 和 Pattern
      - 模板 Embedding 懒加载并缓存：首次请求时计算一次，后续请求复用，
        避免每次请求都重新计算固定数据的向量
      - 结果缓存（LRU 简化版）：相同消息不重复调用 LLM，节省 API 费用

    并发模型：
      LLM 识别和 Embedding 识别用 asyncio.create_task() 并行启动，
      Pattern 识别是同步操作（无 IO），在并发任务等待期间即可完成。
      总延迟 ≈ max(LLM 延迟, Embedding 延迟)，而非两者之和。
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,     # 兼容代理 / 私有部署地址
        model: str = "claude-3-5-sonnet-20241022",
        confidence_threshold: float = 0.5,  # 低于此置信度时，最终意图降级为 OTHER
    ):
        """
        参数说明：
          api_key:              Anthropic API 密钥
          base_url:             若填写，表示使用第三方兼容 API（如 DeepSeek、Azure）。
                                此时 Embedding 策略会被禁用，因为大多数兼容 API 不实现该接口。
          model:                LLM 识别使用的模型，越强的模型准确率越高但延迟越大。
          confidence_threshold: 加权投票后的最低置信度门槛，低于此值则归为 OTHER，
                                防止低置信度的强行分类导致路由错误。
        """
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client    = AsyncAnthropic(**kwargs)
        self.model     = model
        self.threshold = confidence_threshold

        # 判断是否启用 Embedding 策略：
        # 有 base_url 说明使用第三方 API，通常不支持 Embedding 接口，直接禁用。
        # 官方 Anthropic API 同样暂无 embeddings 资源，会退化为本地 n-gram 向量。
        self._embedding_enabled = not bool(base_url)

        # 模板 Embedding 缓存：{意图类别 → [向量1, 向量2, ...]}
        # 首次调用 _load_template_embeddings() 时填充，之后不再重新计算
        self._tpl_embeddings: Dict[IntentCategory, List[List[float]]] = {}

        # 结果缓存（简化版 LRU）：{消息文本 → IntentResult}
        # 相同的用户消息直接返回缓存结果，节省 LLM API 调用费用
        self._cache: Dict[str, IntentResult] = {}
        self.cache_hits   = 0   # 缓存命中次数（用于监控命中率）
        self.cache_misses = 0   # 缓存未命中次数

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    async def recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> IntentResult:
        """
        识别用户消息的意图，返回 IntentResult。

        这是本类最核心的公开接口，外部（AgentOrchestrator）只需调用这一个方法。

        参数：
          message: 当前用户输入的原始文本
          history: 对话历史列表，格式为 [{"role": "user"/"assistant", "content": "..."}]
                   传入历史可以让 LLM 理解上下文（如"帮我退一下"需要知道"退什么"）

        执行流程：
          1. 查缓存（命中则立即返回，跳过所有 LLM 调用）
          2. 并行启动 LLM 识别和 Embedding 识别任务
          3. 同步执行 Pattern 关键词匹配（无 IO，不阻塞并发任务）
          4. 等待并行任务完成，进行三路加权投票
          5. 异步提取实体、判断紧急度
          6. 写入缓存并返回

        缓存策略（简化 LRU）：
          最多缓存 1000 条结果；超过时删除最早加入的 500 条（FIFO 近似 LRU）。
          这里用简化策略而非标准 LRU，是因为意图识别的消息通常是短期热点，
          完整 LRU 的实现复杂度（OrderedDict + 锁）不值得引入。
        """
        # 步骤 1：查缓存
        key = self._cache_key(message)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        self.cache_misses += 1

        t0 = time.monotonic()

        # 步骤 2：并行启动 LLM 和 Embedding 任务
        # create_task 立即将协程提交到事件循环，不等待结果，实现并发
        llm_task = asyncio.create_task(self._llm_recognize(message, history))
        emb_task = asyncio.create_task(self._embedding_recognize(message)) if self._embedding_enabled else None

        # 步骤 3：同步执行 Pattern 匹配（CPU 密集，不需要 await）
        pat = self._pattern_recognize(message)

        # 步骤 4：等待并行任务完成
        if emb_task:
            # gather 等待两个任务都完成，总耗时 ≈ max(LLM, Embedding)
            llm, emb = await asyncio.gather(llm_task, emb_task)
        else:
            # Embedding 未启用时，emb 赋予"零分 OTHER"，在投票中不产生影响
            llm = await llm_task
            emb = {"intent": IntentCategory.OTHER, "confidence": 0.0}

        # 步骤 5a：三路加权投票，得出最终意图
        intent = self._vote(llm, emb, pat)

        # 步骤 5b：用 LLM 从消息中提取结构化实体（科室、症状等）
        entities = await self._extract_entities(message)

        # 步骤 5c：基于关键词规则判断紧急程度
        urgency  = self._urgency(message, intent)

        result = IntentResult(
            intent=intent,
            confidence=llm["confidence"],   # 置信度以 LLM 结果为准（最可靠）
            urgency=urgency,
            entities=entities,
            reasoning=llm.get("reasoning", ""),  # LLM 的推理说明，方便调试
            latency_ms=(time.monotonic() - t0) * 1000,
        )

        # 步骤 6：写入缓存（超出容量时先清理一半旧条目）
        if len(self._cache) >= 1000:
            # 删除最早加入的 500 条（利用 Python dict 的插入顺序）
            for k in list(self._cache)[:500]:
                del self._cache[k]
        self._cache[key] = result
        return result

    def learn(self, message: str, correct: IntentCategory) -> None:
        """
        在线学习接口：将人工纠正的样本加入模板库，并清除对应的 Embedding 缓存。

        使用场景：
          - 分诊人员发现某条对话的意图被识别错误
          - 通过后台界面提交"正确意图"标注
          - 系统调用此方法将标注样本注入模板，下次同类消息的 Embedding 相似度会提升

        为什么清除 Embedding 缓存？
          模板内容变了，旧的向量缓存已经过时，必须在下次请求时重新计算。
          pop(correct, None) 安全删除，不存在时不报错。

        局限性：
          - 当前实现是内存级别的在线学习，重启后数据丢失
          - 生产环境应持久化到数据库，并在服务启动时加载
        """
        tpls = _TEMPLATES.setdefault(correct, [])
        if message not in tpls:
            tpls.append(message)
            # 清除该类别的向量缓存，强制下次重新计算（包含新样本）
            self._tpl_embeddings.pop(correct, None)
            logger.info(f"学习新样本 → {correct.value}: {message[:40]}")

    # ── 三路识别策略 ──────────────────────────────────────────────────────────

    async def _llm_recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """
        策略 1：LLM 语义理解（权重最高，70%）。

        核心优势：能理解复杂语义、隐喻、多义词，以及上下文依赖的表达。
        例如："帮我退一下"在有对话历史的情况下能理解为"退诊"而非"退出"。

        Prompt 构造策略：
          Few-shot 示例：每类意图取 1 条模板，控制 prompt 长度（避免超出 token 限制）。
          最近 3 轮对话：取 history[-3:]，平衡上下文理解和 token 消耗。
          输出格式：强制要求返回 JSON，便于程序解析，避免 LLM 输出自然语言。

        温度（temperature=0.1）：
          接近 0 使 LLM 输出更确定性，减少因随机采样导致的意图漂移；
          略高于 0 是为了避免完全退化为 greedy decoding 时偶发的重复输出。

        JSON 提取策略：
          raw.find("{") 和 raw.rfind("}") 提取第一个完整 JSON 对象，
          即使 LLM 在 JSON 前后输出了多余文字也能正确解析。
          这是因为 LLM 有时会在 JSON 前加"```json"等 Markdown 标记。

        失败处理：
          返回 {"failed": True, "confidence": 0.0}，
          _vote() 检测到 failed 标志后会降级使用其他两路的结果。
        """
        message = self._clean_text(message)
        # 构建 Few-shot 示例：每类取第 1 条模板，格式为"消息 → 意图"
        examples = "\n".join(
            f'  消息: "{t}" → 意图: {cat.value}'
            for cat, tpls in _TEMPLATES.items()
            for t in tpls[:1]   # 每类只取 1 条，控制 prompt token 数
        )
        # 构建最近对话上下文（最多 3 轮，避免 token 溢出）
        ctx = ""
        if history:
            ctx = "\n最近对话:\n" + "\n".join(
                f"  {self._clean_text(m.get('role', 'user'))}: {self._clean_text(m.get('content', ''))}"
                for m in history[-3:]   # 取最后 3 条，覆盖最近的上下文
            )

        # 构造完整 prompt：Few-shot + 上下文 + 当前消息 + 输出格式说明
        prompt = f"""你是医疗分诊意图分析专家。根据示例判断患者意图，返回 JSON。

示例:
{examples}

{ctx}
用户消息: "{message}"

返回格式（仅 JSON，不要其他文字）:
{{"intent": "<意图值>", "confidence": <0-1>, "reasoning": "<一句话说明>"}}

可选意图: {", ".join(c.value for c in IntentCategory)}"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=256,       # 意图识别结果很短，256 token 足够
                temperature=0.1,      # 接近确定性输出，减少随机漂移
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 健壮的 JSON 提取：找到第一个 { 和最后一个 }，截取中间部分
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            # 将字符串意图值转换为枚举类型（LLM 返回的是字符串 "symptom"）
            try:
                data["intent"] = IntentCategory(data["intent"])
            except ValueError:
                # LLM 返回了不在枚举中的值（如 "unknown"），降级为 OTHER
                data["intent"] = IntentCategory.OTHER
            return data
        except Exception as ex:
            logger.warning(f"LLM 识别失败: {ex}")
            # 返回失败标志，供 _vote() 识别并降级处理
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "LLM 失败", "failed": True}

    async def _embedding_recognize(self, message: str) -> Dict[str, Any]:
        """
        策略 2：Embedding 向量相似度匹配（权重 20%）。

        核心优势：对字面相似的表达识别准确率高，且比 LLM 更快（向量计算 vs 推理生成）。
        核心劣势：依赖模板覆盖度，对模板中没有的表达泛化能力弱。

        流程：
          1. 懒加载所有模板的 Embedding 向量（_load_template_embeddings）
          2. 计算用户消息的 Embedding 向量
          3. 对每个意图类别，取该类别所有模板向量中与消息向量余弦相似度最高的值
          4. 跨类别取最高分的类别作为识别结果

        为什么用 max 而不是平均？
          一个类别的模板中，只要有一条与用户消息相似，就应该认为意图匹配，
          而不要求所有模板都相似（用户表达多样，平均值会被不相关模板拉低）。

        失败时返回零分 OTHER，保证投票流程不中断。
        """
        try:
            # 懒加载模板向量（首次调用时计算，后续复用缓存）
            await self._load_template_embeddings()
            # 获取用户消息的向量表示
            msg_vec = await self._embed_text(message)

            best_cat, best_score = IntentCategory.OTHER, 0.0
            for cat, vecs in self._tpl_embeddings.items():
                # 取该类别下所有模板向量与消息向量的最大余弦相似度
                score = max(_cosine(msg_vec, v) for v in vecs)
                if score > best_score:
                    best_score, best_cat = score, cat

            return {"intent": best_cat, "confidence": best_score}
        except Exception as ex:
            logger.warning(f"Embedding 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0}

    def _pattern_recognize(self, message: str) -> Dict[str, Any]:
        """
        策略 3：关键词模式匹配（权重 10%，零延迟兜底）。

        核心优势：同步执行，无 IO，不增加任何延迟；
                  是三路中最快的策略，在 LLM/Embedding 等待期间就能完成。
        核心劣势：覆盖面有限，只能匹配预设关键词，对变体表达无能为力。

        评分方式：
          score = 命中关键词数 / 该类别总关键词数
          例如：ESCALATION 类别有 4 个关键词，用户消息命中 2 个，score=0.5
          这比"只要命中就给 1.0"更细腻，有多个关键词命中时置信度更高。

        所有类别共享同一套评分逻辑，取最高分的类别作为结果。
        消息统一转为小写后匹配，避免大小写差异导致漏匹配。
        """
        msg = message.lower()   # 统一小写，简化匹配（中文不受影响）
        patterns = {
            IntentCategory.ESCALATION: ["紧急", "急诊", "转诊", "supervisor", "emergency"],
            IntentCategory.COMPLAINT:  ["太差", "糟糕", "horrible", "等了很久"],
            IntentCategory.QUERY:      ["?", "？", "怎么", "什么", "status"],
            IntentCategory.REQUEST:    ["帮我", "需要", "please", "help"],
            IntentCategory.GREETING:   ["你好", "嗨", "hello", "hi"],
            IntentCategory.BILLING:    ["报销", "医保", "发票", "insurance"],
            IntentCategory.SYMPTOM:    ["疼", "发烧", "咳嗽", "fever", "pain"],
            IntentCategory.ACCOUNT:    ["密码", "联系方式", "账户", "password"],
        }
        best_cat, best_score = IntentCategory.OTHER, 0.0
        for cat, kws in patterns.items():
            # 统计命中的关键词数量
            hits = sum(1 for kw in kws if kw in msg)
            if hits:
                # 命中率 = 命中数 / 总关键词数，作为该类别的置信度
                score = hits / len(kws)
                if score > best_score:
                    best_score, best_cat = score, cat
        return {"intent": best_cat, "confidence": best_score}

    # ── 投票合并 ──────────────────────────────────────────────────────────────

    def _vote(self, llm: Dict, emb: Dict, pat: Dict) -> IntentCategory:
        """
        三路加权投票，合并三种识别策略的结果，得出最终意图。

        投票逻辑分三个层次：

        层次 1 —— LLM 失败处理：
          LLM 是主力（权重 70%），若 LLM 失败（failed=True），
          三路融合的权重分配就失去了主心骨，不如直接退化为"谁有结果用谁"：
            - Embedding 有结果 → 用 Embedding
            - 否则 Pattern 有结果 → 用 Pattern
            - 都没有 → OTHER

        层次 2 —— 正常加权投票：
          Embedding 可用时权重：LLM 70%、Embedding 20%、Pattern 10%
          Embedding 禁用时权重：LLM 85%、Pattern 15%（总权重保持 100%）

          投票计算方式：
            对每种意图类别，累加"各路识别为该类别时的 (weight × confidence)"
            最终选得分最高的类别。

          例：LLM 认为是 SYMPTOM（置信 0.9），Pattern 认为是 QUERY（置信 0.5）
            SYMPTOM 得分 = 0.7 × 0.9 = 0.63
            QUERY 得分   = 0.1 × 0.5 = 0.05
            结果：SYMPTOM 胜出

        层次 3 —— 置信度门槛：
          最终得分低于 self.threshold（默认 0.5）时，降级为 OTHER，
          防止低置信度的强行分类导致路由到错误的 Agent。
        """
        # 层次 1：LLM 失败时的降级处理
        if llm.get("failed"):
            if emb.get("intent") != IntentCategory.OTHER and emb.get("confidence", 0.0) > 0:
                return emb["intent"]
            if pat.get("intent") != IntentCategory.OTHER and pat.get("confidence", 0.0) > 0:
                return pat["intent"]
            return IntentCategory.OTHER

        # 层次 2：确定权重分配（Embedding 是否可用）
        if self._embedding_enabled:
            # 三路融合：LLM 70%，Embedding 20%，Pattern 10%
            weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
        else:
            # 两路融合：LLM 85%，Pattern 15%
            weights = [(llm, 0.85), (pat, 0.15)]

        # 加权累加：每个意图类别的总得分 = sum(weight × confidence) for each path that voted for it
        scores: Dict[IntentCategory, float] = {}
        for result, w in weights:
            cat  = result.get("intent", IntentCategory.OTHER)
            conf = result.get("confidence", 0.0)
            # 累加到对应类别的得分桶（同一类别可能被多路投票，需要累加）
            scores[cat] = scores.get(cat, 0.0) + w * conf

        # 选得分最高的类别
        best = max(scores, key=scores.get)  # type: ignore

        # 层次 3：置信度门槛检查（低于阈值则归为 OTHER）
        return best if scores[best] >= self.threshold else IntentCategory.OTHER

    # ── 实体提取 ──────────────────────────────────────────────────────────────

    async def _extract_entities(self, message: str) -> Dict[str, List[str]]:
        """
        用 LLM 从用户消息中提取结构化实体，辅助后续处理流程。

        为什么要提取实体？
          意图告诉我们"用户想做什么"，实体告诉我们"针对什么做"。
          例如：意图=REQUEST，实体={"department": ["心内科"], "date": ["明天上午"]}
          有了实体，Agent 可以直接调用预约系统 API，不需要再追问用户。

        使用固定的 JSON Schema 格式要求 LLM 输出，好处是：
          - 字段集合确定，方便下游代码访问（无需处理未知字段）
          - temperature=0.0 使输出完全确定性，实体提取是事实性任务不需要创造性

        失败处理：返回所有字段为空列表的默认结构，
        保证调用方无论如何都能访问 entities["department"] 等字段，不会 KeyError。
        """
        message = self._clean_text(message)
        prompt = f"""从分诊消息中提取实体，返回 JSON（字段值为列表，没有则为空列表）:
消息: "{message}"
格式: {{"symptom":[],"department":[],"date":[],"amount":[],"medication":[]}}"""
        prompt = self._clean_text(prompt)
        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=256,
                temperature=0.0,    # 完全确定性输出，实体提取是事实任务
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 提取 JSON 对象（同 _llm_recognize 的健壮解析策略）
            s, e = raw.find("{"), raw.rfind("}") + 1
            return json.loads(raw[s:e])
        except Exception:
            # 提取失败时返回安全的空结构，不向上传递异常
            return {"symptom": [], "department": [], "date": [], "amount": [], "medication": []}

    # ── 辅助 ──────────────────────────────────────────────────────────────────

    async def _load_template_embeddings(self) -> None:
        """
        懒加载所有意图模板的 Embedding 向量，结果缓存在 self._tpl_embeddings。

        "懒加载"的含义：不在 __init__ 时预计算，而是在第一次调用 _embedding_recognize
        时触发。这样做的好处：
          - 避免服务启动时因 Embedding API 调用增加启动延迟
          - 如果从未触发 Embedding 策略（如 base_url 模式），则完全不会计算

        增量加载：只计算 self._tpl_embeddings 中缺失的类别，
        这样 learn() 新增样本后清除某类别的缓存，下次只重算该类别，其他类别复用。

        批量获取向量：将所有待计算文本一次性收集，顺序 await（简化逻辑）；
        如果网络延迟成为瓶颈，可以改为 asyncio.gather 并发请求。
        """
        # 只计算尚未缓存的类别（增量加载）
        missing = [cat for cat in _TEMPLATES if cat not in self._tpl_embeddings]
        if not missing:
            return  # 所有类别已缓存，直接返回

        # 收集所有待计算的文本（保持顺序，便于后续按数量切分）
        all_texts = [t for cat in missing for t in _TEMPLATES[cat]]
        # 逐一计算向量（await 串行；若需并发可改为 asyncio.gather）
        vecs = [await self._embed_text(text) for text in all_texts]

        # 按每个类别的模板数量切分向量列表，存入缓存
        idx = 0
        for cat in missing:
            n = len(_TEMPLATES[cat])
            self._tpl_embeddings[cat] = vecs[idx: idx + n]
            idx += n

    async def _embed_text(self, text: str) -> List[float]:
        """
        生成文本的 Embedding 向量，支持远端 API 和本地 n-gram 两种模式。

        远端优先策略：
          先检查 self.client 是否有 embeddings 属性（hasattr 通过 getattr 实现），
          有则调用远端 Embedding API（如 Voyage-3-lite）获取高质量语义向量；
          失败（API 不支持或网络错误）时，记录警告并退化到本地向量。

        本地兜底（_local_embedding）：
          用字符 n-gram 哈希生成向量，不依赖任何外部服务，保证三路融合始终可跑。
          精度低于真实语义向量，但对于简单意图匹配已经足够。

        这种设计体现了"渐进增强"原则：
          有条件就用好的，没条件也能跑，而非强依赖外部服务。
        """
        # 尝试使用远端 Embedding 接口（当前 Anthropic SDK 无该资源，会直接跳过）
        embeddings = getattr(self.client, "embeddings", None)
        if embeddings is not None:
            try:
                resp = await embeddings.create(model="voyage-3-lite", input=[text])
                return list(resp.data[0].embedding)
            except Exception as ex:
                logger.warning(f"远端 Embedding 失败，使用本地向量兜底: {ex}")

        # 降级到本地 n-gram 哈希向量
        return self._local_embedding(text)

    @staticmethod
    def _local_embedding(text: str, dims: int = 256) -> List[float]:
        """
        稳定的字符 n-gram 哈希向量，在无远端 Embedding 时提供语义近似表示。

        算法步骤：
          1. 归一化：文本转小写 + 去首尾空格，减少无意义差异
          2. 提取 n-gram：遍历 n=1,2,3，提取所有字符级别的 n-gram
             例如 "hello" 的 2-gram：{"he", "el", "ll", "lo"}
             多种 n 组合可以同时捕捉单字特征（1-gram）和相邻字符模式（2-gram、3-gram）
          3. 哈希映射到向量维度：对每个 n-gram 取 MD5 哈希，
             用前 4 字节计算在 dims=256 维向量中的位置（idx），
             用第 5 字节决定符号（+1 或 -1），累加到向量对应位置
          4. 结果是一个 256 维的稀疏-ish 实数向量，相似文本的向量也相似

        为什么用 MD5 而非更简单的哈希？
          MD5 的雪崩效应好（输入微小变化导致哈希大幅变化），
          能均匀分布 n-gram 到向量空间，减少碰撞集中在少数维度。

        为什么维度选 256？
          在内存效率和向量表达能力之间取平衡：
          - 太低（如 32）：碰撞率高，不同 n-gram 映射到同一维度，精度下降
          - 太高（如 4096）：内存占用大，但对余弦相似度计算没有本质提升

        边界情况：文本为空时 tokens 集合为空，加入文本本身（normalized）作为最小表示。
        """
        normalized = text.lower().strip()
        vec = [0.0] * dims          # 初始化全零向量
        tokens = set()

        # 提取 1-gram、2-gram、3-gram（如果文本长度足够）
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i:i + n] for i in range(len(normalized) - n + 1))

        if not tokens:
            # 极端情况：文本只有空白，归一化后为空，用原文本本身兜底
            tokens.add(normalized)

        for token in tokens:
            # MD5 哈希，取字节结果
            digest = hashlib.md5(token.encode("utf-8")).digest()
            # 前 4 字节（大端序整数）取模 dims，决定向量位置
            idx = int.from_bytes(digest[:4], "big") % dims
            # 第 5 字节的奇偶性决定符号（+1 或 -1），实现正负两方向累加
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        return vec

    def _urgency(self, message: str, intent: IntentCategory) -> UrgencyLevel:
        """
        基于关键词规则判断用户消息的紧急程度。

        两阶段判断：
          阶段 1 —— 关键词匹配：
            按 CRITICAL → HIGH → MEDIUM 顺序遍历，一旦命中立即返回，
            不再检查更低级别（高紧急词优先于低紧急词）。
            _URGENCY_KEYWORDS 字典中故意没有 LOW，LOW 是默认值（兜底）。

          阶段 2 —— 意图兜底：
            没有命中任何关键词时，根据意图类别赋予基础紧急度：
            - ESCALATION（要求升级）→ HIGH（用户已经失去耐心，需要优先响应）
            - COMPLAINT（投诉）→ MEDIUM（不满意但还未到要求升级的程度）
            - 其他 → LOW（正常处理）

        为什么不用 LLM 判断紧急度？
          紧急度是明确的规则型判断，LLM 推理在这里性价比低：
          增加一次 API 调用的延迟和费用，而规则可以覆盖绝大多数真实场景。
        """
        msg = message.lower()
        # 阶段 1：关键词优先（按级别从高到低，命中即返回）
        for level, kws in _URGENCY_KEYWORDS.items():
            if any(kw in msg for kw in kws):
                return level
        # 阶段 2：意图兜底（没有紧急关键词时，根据意图推断）
        if intent == IntentCategory.ESCALATION:
            return UrgencyLevel.HIGH
        if intent == IntentCategory.COMPLAINT:
            return UrgencyLevel.MEDIUM
        return UrgencyLevel.LOW

    def _cache_key(self, message: str) -> str:
        """
        生成缓存键：取清理后文本的前 200 个字符。

        为什么截取 200 字符？
          - 字典键过长会占用更多内存，且哈希计算也更慢
          - 用户意图通常在前 200 个字符内即可确定，超长内容的末尾部分影响不大
          - 截断而非哈希，方便调试时直接观察缓存键内容

        先 _clean_text 是为了让编码不同但内容相同的字符串映射到同一个 key，
        避免因 Unicode 代理字符的差异导致缓存失效。
        """
        return self._clean_text(message)[:200]

    @staticmethod
    def _clean_text(value: Any) -> str:
        """
        清理文本中的非法 Unicode 字符，防止 HTTP 客户端在编码 prompt 时崩溃。

        问题背景：
          Python 的 str 可以包含 Unicode 代理对（surrogate pairs，U+D800~U+DFFF），
          但 UTF-8 编码不支持代理字符。当这样的字符串被序列化为 JSON 发送给 API 时，
          HTTP 客户端（如 httpx）会因编码失败而抛出异常。

        解决方案：
          encode("utf-8", errors="ignore") 静默丢弃无法编码的字符，
          decode("utf-8") 将结果还原为 str。
          这样任何无法编码的代理字符都会被无声地删除，不影响正常内容。

        兼容性处理：
          非 str 类型（int、None 等）先转为 str，避免 encode 调用失败。
          None 值安全转为空字符串，防止 "None" 字符串出现在 prompt 中。
        """
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @property
    def cache_stats(self) -> Dict[str, Any]:
        """
        返回缓存的统计数据，供运维监控和性能分析使用。

        hit_rate（命中率）是缓存有效性的核心指标：
          - 命中率高 → 缓存节省了大量 LLM 调用费用
          - 命中率低 → 用户问题多样性高，或缓存容量不足

        total=0 时命中率返回 0.0，避免除零错误。
        """
        total = self.cache_hits + self.cache_misses
        return {
            "size":     len(self._cache),          # 当前缓存条目数
            "hits":     self.cache_hits,            # 历史命中次数
            "misses":   self.cache_misses,          # 历史未命中次数
            "hit_rate": self.cache_hits / total if total else 0.0,  # 命中率 [0, 1]
        }
