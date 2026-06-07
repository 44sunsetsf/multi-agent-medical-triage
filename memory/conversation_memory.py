"""
亮点：多轮对话记忆管理

三级记忆架构，模拟人类记忆机制：
  1. 工作记忆（Redis）—— 当前会话的最近 N 条消息，毫秒级读写
  2. 情景记忆（ChromaDB）—— 跨会话的历史对话，按语义相似度检索
  3. 用户画像（ChromaDB）—— 从对话中提炼的长期偏好和实体

关键设计：
  - 上下文构建时三级记忆融合，按重要性 + 时效性排序
  - 工作记忆超过阈值时自动压缩（LLM 摘要），防止 context 爆炸
  - 所有 Embedding 通过 Anthropic API 生成，无本地模型
"""
import hashlib      # 用于生成情景记忆的唯一 ID（MD5 哈希）
import json         # 消息序列化/反序列化，存入 Redis 和 ChromaDB 时用
import logging      # 记录运行日志，方便排查问题
import time         # 生成时间戳，用于 MD5 哈希和 TTL 计算
from dataclasses import dataclass, field    # 简化数据类定义，field 用于设置默认工厂
from datetime import datetime, timedelta    # 时间处理：消息时间戳、TTL 过期计算
from enum import Enum                       # 枚举类型，约束消息角色的取值范围
from typing import Any, Dict, List, Optional  # 类型注解，增强代码可读性和 IDE 提示

import chromadb                 # 向量数据库，用于语义检索历史对话和用户画像
import redis                    # 高性能 KV 存储，用于存放当前会话的工作记忆
from anthropic import AsyncAnthropic  # Anthropic 异步客户端，用于调用 LLM 生成摘要和提炼画像

logger = logging.getLogger(__name__)


# ── 枚举：消息角色 ────────────────────────────────────────────────────────────
# 用枚举约束角色取值，避免业务代码中出现裸字符串（"user"/"assistant"），
# 减少拼写错误导致的 bug
class MsgRole(Enum):
    USER      = "user"       # 用户发送的消息
    ASSISTANT = "assistant"  # AI 助手回复的消息
    SYSTEM    = "system"     # 系统级提示词（一般在会话开头注入背景信息）


# ── 数据类：单条消息 ──────────────────────────────────────────────────────────
# 用 dataclass 代替手写 __init__，自动生成构造函数、repr 等
@dataclass
class Message:
    role:       MsgRole                          # 消息角色（USER/ASSISTANT/SYSTEM）
    content:    str                              # 消息正文
    timestamp:  datetime = field(default_factory=datetime.now)  # 消息创建时间，默认为当前时刻
    metadata:   Dict[str, Any] = field(default_factory=dict)    # 附加元数据（如意图标签、工具调用结果等）


# ── 数据类：完整记忆上下文 ────────────────────────────────────────────────────
@dataclass
class MemoryContext:
    """
    传给 Agent 的完整上下文。

    设计思路：Agent 在生成回复前需要知道"当前对话内容"、"历史相关信息"、
    "用户是谁"三件事。这三件事分别由三级记忆提供，统一封装在此对象中，
    使 Agent 的上下文构建逻辑与记忆存储逻辑解耦。
    """
    recent_messages:  List[Message]   # 工作记忆：当前会话最近 N 条消息（最新鲜、最直接相关）
    relevant_history: List[str]       # 情景记忆：跨会话语义检索出的历史片段（补充长期知识）
    user_profile:     Dict[str, Any]  # 用户画像：偏好、常用实体（个性化回复的基础）
    summary:          str             # 当前会话摘要（工作记忆压缩后的精炼内容）

    @staticmethod
    def _clean(text: str) -> str:
        """
        移除 Unicode 代理字符，防止编码错误。

        为什么需要这个：Python 字符串内部允许存在代理对（surrogate pair），
        但 JSON 序列化、HTTP 请求、ChromaDB 写入等场景都要求合法 UTF-8，
        遇到代理字符会直接抛 UnicodeEncodeError。
        encode + ignore + decode 是最稳健的清洗方式。
        """
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def to_prompt_text(self) -> str:
        """
        将记忆上下文格式化为 LLM 可用的文本。

        为什么按此顺序排列：
          1. 会话摘要放最前 —— 让 LLM 先建立"本次会话背景"
          2. 相关历史次之  —— 补充跨会话的长期记忆
          3. 用户画像第三  —— 告知 LLM 用户偏好，便于个性化
          4. 最近对话最后  —— 时序上最近，自然衔接正在进行的对话

        注意：相关历史最多取前 3 条（[:3]），避免占用过多 context 窗口。
        """
        parts = []
        # 如果会话摘要存在（说明工作记忆曾经被压缩过），则将摘要放在最前面提供背景
        if self.summary:
            parts.append(f"[会话摘要]\n{self._clean(self.summary)}")
        # 从情景记忆中检索出的相关历史片段，最多取前 3 条避免占用太多 token
        if self.relevant_history:
            parts.append("[相关历史]\n" + "\n".join(f"- {self._clean(h)}" for h in self.relevant_history[:3]))
        # 用户画像序列化为 JSON，ensure_ascii=True 确保 LLM 请求体合法
        if self.user_profile:
            parts.append(f"[用户画像]\n{json.dumps(self.user_profile, ensure_ascii=True)}")
        # 最近对话放在最后，这样 LLM 在生成回复时"最后看到"的是最新对话，符合注意力机制
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        # 用双换行分隔各模块，视觉上清晰，便于 LLM 解析
        return "\n\n".join(parts)


# ── 核心类：三级记忆管理器 ────────────────────────────────────────────────────
class MemoryManager:
    """
    三级记忆管理器。

    工作记忆存 Redis（TTL 24h），情景记忆和用户画像存 ChromaDB（持久化）。

    三级记忆的分工逻辑：
      - Redis（工作记忆）：速度优先，毫秒级读写，只存当前会话最近消息；
        但 Redis 内存有限，消息量大时必须压缩，否则会撑爆内存。
      - ChromaDB（情景记忆）：持久化，支持语义向量检索，存储历史对话片段；
        即使用户跨天跨设备重新开会话，仍能检索到以前聊过的内容。
      - ChromaDB（用户画像）：持久化，存储从对话中提炼的用户偏好和实体；
        使 AI 回答越来越"懂"这个用户，实现个性化。
    """

    WORKING_MAX   = 20    # 工作记忆最大条数：Redis 列表最多取回 20 条，超出部分不读
    COMPRESS_AT   = 15    # 压缩触发阈值：工作记忆达到 15 条时触发压缩
                          # （设为 15 而非 20 是为了在超限前就处理，留有余量）
    HISTORY_TOP_K = 5     # 情景记忆检索时返回最多 5 条相关历史片段

    def __init__(
        self,
        redis_url:    str = "redis://localhost:6379/0",   # Redis 连接地址
        chroma_host:  str = "localhost",                  # ChromaDB HTTP 服务主机
        chroma_port:  int = 8000,                         # ChromaDB HTTP 服务端口
        chroma_path:  str = "./data/chroma",              # ChromaDB 嵌入式模式的本地路径（降级用）
        api_key:      str = "",                           # Anthropic API Key
        base_url:     Optional[str] = None,              # 自定义 API 地址（代理/私有部署时用）
        model:        str = "claude-3-5-sonnet-20241022", # 用于摘要压缩和画像提炼的 LLM 模型
    ):
        # 构建 Anthropic 客户端参数，base_url 仅在非空时传入（避免覆盖官方默认值）
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model

        # 初始化 Redis 连接，decode_responses=True 使返回值直接是 str 而非 bytes
        self._redis = redis.from_url(redis_url, decode_responses=True)

        # ChromaDB 初始化：优先连接独立 HTTP 服务（适合 docker compose 生产部署），
        # 连不上则降级为本地嵌入式（适合本地开发/单机测试）。
        # 这种"优先远端 + 降级本地"模式使代码在不同环境下都能跑起来。
        try:
            chroma = chromadb.HttpClient(host=chroma_host, port=chroma_port)
            chroma.heartbeat()  # 发一个心跳包测试连接是否真正可用
            logger.info(f"ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            # 连接失败时静默降级，不阻断启动流程
            logger.info(f"ChromaDB 服务不可用，使用本地嵌入式模式: {chroma_path}")
            chroma = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),  # 关闭遥测，保护隐私
            )

        # 获取或创建两个集合（Collection 相当于关系型数据库中的"表"）
        # get_or_create_collection：幂等操作，已存在则复用，不存在则新建
        self._episodic = chroma.get_or_create_collection("episodic")   # 情景记忆：历史对话片段
        self._profile  = chroma.get_or_create_collection("user_profile")  # 用户画像：偏好和实体

    # ── 写入接口 ──────────────────────────────────────────────────────────────

    async def add_message(
        self,
        user_id: str,         # 用户唯一标识符
        conv_id: str,         # 会话唯一标识符（同一用户可能有多个并发会话）
        role:    MsgRole,     # 消息角色
        content: str,         # 消息内容
        metadata: Optional[Dict[str, Any]] = None,  # 可选的附加元数据
    ) -> None:
        """
        将一条消息写入工作记忆，超阈值时自动压缩。

        写入流程：
          1. 清洗输入（移除非法 UTF-8 字符，防止后续序列化出错）
          2. 封装为 Message 对象
          3. 序列化为 JSON 写入 Redis 列表（lpush：新消息推到列表头部）
          4. 设置/刷新 TTL 为 24 小时（避免 Redis 内存永久占用）
          5. 若消息数量达到压缩阈值，触发异步压缩
        """
        # 先清洗 ID 和内容，避免非法字符污染存储
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        # 递归清洗 metadata 中的所有字符串值
        clean_metadata = {
            self._safe_text(k): self._safe_metadata_value(v)
            for k, v in (metadata or {}).items()
        }
        msg = Message(role=role, content=self._safe_text(content), metadata=clean_metadata)
        key = self._wm_key(user_id, conv_id)  # 生成 Redis Key，格式: "wm:{user_id}:{conv_id}"

        # lpush：将新消息推到列表头部（左端），读取时最新消息在前
        # 序列化为 JSON 字符串是因为 Redis 的 list 只支持字符串类型
        self._redis.lpush(key, json.dumps({
            "role":      msg.role.value,      # 枚举转字符串再存储
            "content":   msg.content,
            "ts":        msg.timestamp.isoformat(),  # datetime 转 ISO 格式字符串
            "metadata":  msg.metadata,
        }))
        self._redis.expire(key, 86400)  # 86400 秒 = 24 小时，每次写入都刷新 TTL

        # 超过压缩阈值时异步触发压缩，避免工作记忆无限增长
        # 在写入后检查（而非写入前），确保新消息已经被包含在压缩范围内
        if self._redis.llen(key) >= self.COMPRESS_AT:
            await self._compress(user_id, conv_id)

    async def update_profile(self, user_id: str, conv_id: str) -> None:
        """
        从当前工作记忆中提炼用户偏好，更新用户画像。

        为什么要提炼画像：
          - 对话内容随时间增长，不可能每次都全量传给 LLM（token 成本高）
          - 提炼出的偏好结构化，比原始对话更容易让 LLM "理解"这个用户
          - 画像持久化存储，跨会话生效（用户今天说的偏好，明天还能用）

        实现方式：用 LLM 提炼偏好，然后以 JSON 文档形式存入 ChromaDB，
        ChromaDB 内置的 embedding 模型会自动生成向量，不需要外部 API。
        """
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        # 获取工作记忆中最近的消息列表
        messages = await self._get_working_memory(user_id, conv_id)
        if not messages:
            return  # 没有消息则无需更新画像，直接返回

        # 只取最近 10 条消息用于提炼（过早的消息对偏好提炼意义不大，且节省 token）
        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in messages[-10:]))
        # 构建 LLM 提示词，要求返回结构化 JSON 格式的偏好数据
        prompt = f"""从以下对话中提炼用户偏好和关键实体，返回 JSON。
对话:
{text}

返回格式: {{"preferences": ["..."], "entities": {{"产品": [], "问题类型": []}}}}"""
        prompt = self._safe_text(prompt)

        try:
            # 调用 LLM 提炼偏好，temperature=0.0 保证输出稳定（降低随机性）
            resp = await self._client.messages.create(
                model=self._model, max_tokens=512, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 从 LLM 返回文本中提取 JSON 部分（LLM 可能在 JSON 前后带有说明文字）
            # find("{") 找第一个 { ，rfind("}") + 1 找最后一个 } 的下一位
            s, e = raw.find("{"), raw.rfind("}") + 1
            profile_data = json.loads(raw[s:e])

            # 以 user_id + conv_id 为文档 ID，同一用户同一会话的画像只保留最新版本
            doc_id = f"{user_id}_profile_{conv_id}"
            doc_text = self._safe_text(json.dumps(profile_data, ensure_ascii=False))

            # 先尝试删除旧画像（ChromaDB 不支持 upsert 自动覆盖，所以先删后加）
            try:
                self._profile.delete(ids=[doc_id])
            except Exception:
                pass  # 如果旧文档不存在，delete 会抛异常，静默忽略即可

            # 直接传 documents（文本），让 ChromaDB 内置的 all-MiniLM-L6-v2 模型
            # 自动生成 embedding 向量，这样不需要 Voyage API 也能实现语义检索
            self._profile.add(
                ids=[doc_id],
                documents=[doc_text],
                metadatas=[{"user_id": user_id, "conv_id": conv_id,
                            "ts": datetime.now().isoformat()}],
            )
            logger.info(f"用户画像已更新: {user_id}")
        except Exception as ex:
            # 画像更新失败不阻断主流程，只记录警告日志
            logger.warning(f"更新用户画像失败: {ex}")

    # ── 读取接口 ──────────────────────────────────────────────────────────────

    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        """
        构建完整的记忆上下文，供 Agent 在生成回复前调用。

        三级记忆融合逻辑：
          1. 工作记忆（Redis）：最直接的上下文，当前会话最近 N 条消息
          2. 情景记忆（ChromaDB）：用 query 做语义检索，找跨会话的相关历史
          3. 用户画像（ChromaDB）：直接按 user_id 查询，获取用户偏好
          4. 会话摘要（Redis）：工作记忆被压缩后，摘要存在 Redis 中，一并取出

        query 参数的作用：用于情景记忆的语义搜索。
        如果 query 为空，则用工作记忆中最后一条消息的内容代替（取最近的语境）。
        """
        # 先清洗入参
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        query = self._safe_text(query)

        # 第一级：从 Redis 取当前会话的最近消息
        recent = await self._get_working_memory(user_id, conv_id)

        # 第二级：从 ChromaDB 语义检索相关历史
        # 如果调用方没传 query，则用最后一条消息内容作为检索词（最贴近当前话题）
        history = await self._search_episodic(user_id, query or (recent[-1].content if recent else ""))

        # 第三级：从 ChromaDB 取用户画像
        profile = await self._get_profile(user_id)

        # 会话摘要：之前压缩工作记忆时生成的摘要（可能为空字符串）
        summary = self._redis.get(self._summary_key(user_id, conv_id)) or ""

        return MemoryContext(
            recent_messages=recent,
            relevant_history=history,
            user_profile=profile,
            summary=summary,
        )

    # ── 工作记忆压缩（防止 context 爆炸）─────────────────────────────────────

    async def _compress(self, user_id: str, conv_id: str) -> None:
        """
        工作记忆压缩，是防止 context 窗口爆炸的核心机制。

        为什么需要压缩：
          - LLM 的 context 窗口有限（即使 100k token 也有成本），不能无限累积
          - Redis 存储消息条数增多会降低读取效率
          - 用户长时间聊天时，早期消息已不重要，但摘要仍然有价值

        压缩策略（保留精华，丢弃细节）：
          1. 取出全部工作记忆，老消息用 LLM 生成摘要
          2. 摘要追加到 Redis 中的会话摘要（不覆盖，而是累积）
          3. 老消息原文存入情景记忆（ChromaDB），供未来跨会话语义检索
          4. Redis 中只保留最近 5 条消息（保持对话连续性），其余删除
        """
        messages = await self._get_working_memory(user_id, conv_id)
        # 二次检查：防止并发场景下重复触发压缩
        if len(messages) < self.COMPRESS_AT:
            return

        # 将消息分为"待压缩部分"（老消息）和"保留部分"（最近 5 条）
        # messages[-5:] 是最新的 5 条，messages[:-5] 是需要压缩的老消息
        to_compress = messages[:-5]   # 老消息：将被压缩为摘要
        keep        = messages[-5:]   # 最新 5 条：压缩后仍保留在工作记忆

        # 将待压缩消息拼接成文本，交给 LLM 生成 2-3 句话的摘要
        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in to_compress))
        prompt = self._safe_text(f"用 2-3 句话总结以下对话的关键信息：\n{text}")
        try:
            # temperature=0.0：摘要任务要求稳定输出，不需要创意性，关掉随机性
            resp = await self._client.messages.create(
                model=self._model, max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = self._safe_text(resp.content[0].text).strip()
        except Exception:
            # LLM 调用失败时生成一个保底摘要，确保压缩流程继续执行
            summary = f"对话包含 {len(to_compress)} 条消息（摘要生成失败）"

        # 取出已有摘要，将新摘要追加进去（不覆盖，而是累积历次压缩的摘要）
        # 这样多轮压缩后，用户可以看到整个会话的"摘要链"
        skey = self._summary_key(user_id, conv_id)
        old_summary = self._redis.get(skey) or ""
        new_summary = self._safe_text(f"{old_summary}\n{summary}").strip()
        # setex：设置值的同时设置过期时间（原子操作），覆盖旧摘要
        self._redis.setex(skey, 86400, new_summary)

        # 将老消息原文存入情景记忆（ChromaDB），以便未来跨会话的语义检索
        # 即使老消息被从 Redis 删除，在 ChromaDB 中仍然可以通过语义相似度找到
        await self._store_episodic(user_id, conv_id, text, summary)

        # 重置工作记忆：删除 Redis 中的旧 list，重新写入保留的 5 条消息
        # 注意：要用 reversed(keep) 逆序写入，因为 lpush 是"后进先出"，
        # 逆序 lpush 才能保证读出来的顺序是正向时序
        key = self._wm_key(user_id, conv_id)
        self._redis.delete(key)  # 先清空旧 list
        for m in reversed(keep):  # 逆序 lpush，确保最新消息在 list 头部
            self._redis.lpush(key, json.dumps({
                "role": m.role.value, "content": m.content,
                "ts": m.timestamp.isoformat(), "metadata": m.metadata,
            }))
        self._redis.expire(key, 86400)  # 重新设置 TTL
        logger.info(f"工作记忆压缩完成: {user_id}/{conv_id}，摘要 {len(summary)} 字")

    # ── 内部辅助方法 ──────────────────────────────────────────────────────────

    async def _get_working_memory(self, user_id: str, conv_id: str) -> List[Message]:
        """
        从 Redis 读取工作记忆并还原为 Message 列表（时序正向排列）。

        Redis lrange 读出的是 lpush 写入的结果，即最新消息在前（逆序）；
        通过 reversed() 还原为时间正序（最早消息在前），更符合对话阅读习惯。
        """
        key  = self._wm_key(user_id, conv_id)
        # lrange(key, 0, WORKING_MAX-1)：读取最多 WORKING_MAX 条消息
        # Redis 列表以 0 为起始索引，-1 表示最后一个元素
        raws = self._redis.lrange(key, 0, self.WORKING_MAX - 1)
        msgs = []
        for raw in reversed(raws):  # reversed：从最老到最新，还原时间正序
            d = json.loads(raw)
            msgs.append(Message(
                role=MsgRole(d["role"]),                         # 字符串还原为枚举
                content=d["content"],
                timestamp=datetime.fromisoformat(d["ts"]),       # ISO 字符串还原为 datetime
                metadata=d.get("metadata", {}),
            ))
        return msgs

    async def _search_episodic(self, user_id: str, query: str) -> List[str]:
        """
        用语义向量检索情景记忆（跨会话历史对话片段）。

        实现方式：直接传 query_texts 给 ChromaDB，
        ChromaDB 内置的 all-MiniLM-L6-v2 模型会自动生成查询向量，
        然后在集合中做余弦相似度搜索，返回最相似的 Top-K 文档。
        这样完全不依赖外部 Embedding API，降低了系统复杂度和成本。

        where 过滤器确保只检索当前用户的历史（不会混入其他用户的数据）。
        """
        query_text = self._safe_text(query).strip()
        if not query_text:
            return []  # 空查询没有语义，直接返回空列表
        try:
            # query_texts 传入文本列表，ChromaDB 内部自动转换为向量进行检索
            results = self._episodic.query(
                query_texts=[query_text],
                n_results=self.HISTORY_TOP_K,
                where={"user_id": self._safe_text(user_id)},  # 按用户 ID 过滤，保证数据隔离
            )
            # results["documents"] 是一个二维列表（每个查询对应一组结果）
            # 这里只有一个查询，所以取 [0]
            docs = results["documents"][0] if results["documents"] else []
            # 过滤空文档，只返回有效文本
            return [self._safe_text(doc) for doc in docs if isinstance(doc, str) and doc.strip()]
        except Exception as ex:
            # 检索失败不阻断主流程，只记录警告并返回空列表（降级处理）
            logger.warning(f"情景记忆检索失败: {ex}")
            return []

    async def _store_episodic(self, user_id: str, conv_id: str, text: str, summary: str) -> None:
        """
        将压缩后的对话片段存入情景记忆（ChromaDB）。

        存储策略：
          - 用 summary（摘要）作为向量化的主文档，使向量语义更精炼
          - 原始对话的前 500 字符作为 metadata 的 full_text 字段存储，
            方便未来需要查看原文时取用（但不影响语义检索）
          - doc_id 用 MD5 哈希生成，包含时间戳确保同一会话多次压缩不会 ID 冲突

        为什么存摘要而不存原文：
          - 摘要语义更集中，检索精度更高
          - 原文太长会影响 ChromaDB embedding 的质量
        """
        try:
            user_id = self._safe_text(user_id)
            conv_id = self._safe_text(conv_id)
            text = self._safe_text(text)
            summary = self._safe_text(summary)
            # 用 user_id + conv_id + 当前时间戳生成唯一 ID，防止同一会话多次压缩 ID 碰撞
            doc_id = hashlib.md5(f"{user_id}{conv_id}{time.time()}".encode()).hexdigest()
            # 直接传 documents（摘要文本），ChromaDB 内置模型自动生成 embedding
            # full_text 只取前 500 字符存为 metadata，节省存储空间
            self._episodic.add(
                ids=[doc_id],
                documents=[summary],   # 存摘要，用于语义检索
                metadatas=[{"user_id": user_id, "conv_id": conv_id,
                            "ts": datetime.now().isoformat(), "full_text": self._safe_text(text[:500])}],
            )
        except Exception as ex:
            # 存储失败不阻断主流程，只记录警告（情景记忆是"锦上添花"，失败不影响当前对话）
            logger.warning(f"存储情景记忆失败: {ex}")

    async def _get_profile(self, user_id: str) -> Dict[str, Any]:
        """
        获取用户画像（取最新一条）。

        为什么用 get 而不用 query：
          - 画像不需要语义检索，只需要按 user_id 精确匹配
          - get 是精确过滤查询，比向量检索更轻量
          - limit=1 只取一条，避免同一用户有多个版本画像时产生歧义
        """
        try:
            results = self._profile.get(where={"user_id": user_id}, limit=1)
            if results["documents"]:
                # 画像存储时是 JSON 字符串，取出后反序列化为字典
                return json.loads(results["documents"][0])
        except Exception:
            pass  # 获取失败（如用户是新用户，还没有画像）返回空字典
        return {}

    # ── 静态辅助方法：Redis Key 生成 ──────────────────────────────────────────

    @staticmethod
    def _wm_key(user_id: str, conv_id: str) -> str:
        """
        生成工作记忆在 Redis 中的 Key。

        格式："wm:{user_id}:{conv_id}"
        前缀 "wm:" 是 working memory 的缩写，方便 Redis 中按前缀区分不同类型的 Key。
        """
        return f"wm:{user_id}:{conv_id}"

    @staticmethod
    def _summary_key(user_id: str, conv_id: str) -> str:
        """
        生成会话摘要在 Redis 中的 Key。

        格式："summary:{user_id}:{conv_id}"
        与工作记忆 Key 分开存储，因为摘要是字符串而工作记忆是列表，
        用不同前缀便于区分数据类型和清理策略。
        """
        return f"summary:{user_id}:{conv_id}"

    @staticmethod
    def _safe_text(value: Any) -> str:
        """
        将任意值转成 ChromaDB 和 Redis 可接受的普通 UTF-8 字符串。

        为什么需要这个：
          - Python 字符串可能包含代理字符（surrogate characters），
            这类字符在 UTF-8 中是非法的，会导致 ChromaDB、Redis、
            JSON 序列化等多个环节抛出 UnicodeEncodeError。
          - encode("utf-8", errors="ignore") 会静默丢弃非法字符，
            然后 decode("utf-8") 还原为合法字符串。
          - 这是一个"防御性编程"措施，宁可丢失少量字符，
            也不让整个请求因一个非法字符而失败。
        """
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)  # 非字符串类型先转字符串（如 int、bool 等）
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """
        递归清洗 metadata 字典中的值，避免 Redis/ChromaDB 后续读写遇到非法 UTF-8。

        为什么需要递归清洗：
          - metadata 可能是嵌套结构（dict 中有 dict、list 中有 str）
          - 只清洗最外层不够，内层的非法字符同样会导致序列化失败
          - 递归处理确保所有层级的字符串都被清洗

        注意：非字符串的叶节点（int、float、bool、None）直接返回，不做处理。
        """
        if isinstance(value, str):
            return cls._safe_text(value)  # 字符串：清洗非法字符
        if isinstance(value, dict):
            # 字典：递归清洗 key 和 value
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            # 列表：递归清洗每个元素
            return [cls._safe_metadata_value(v) for v in value]
        return value  # 其他类型（int、float、bool 等）直接返回，不做修改
