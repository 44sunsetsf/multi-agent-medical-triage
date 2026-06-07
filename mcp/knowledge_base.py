"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。

RAG（Retrieval-Augmented Generation）核心思路：
  不把所有文档都塞进 LLM 的上下文（会超出 token 限制），
  而是先用向量检索找到最相关的几段文档，只把这几段传给 LLM，
  既节省 token，又让 LLM 能基于准确的知识库内容回答问题。
"""
import hashlib  # 用于生成文档片段的唯一 ID（MD5 哈希）
import logging
from typing import Any, Dict, List, Optional

import chromadb  # 向量数据库，负责存储文档向量并执行相似度检索

# 获取本模块的日志记录器，方便追踪导入/检索行为
logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    ChromaDB 内置了 Embedding 模型（all-MiniLM-L6-v2），
    调用 add() 时自动生成向量，query() 时自动做语义匹配。
    不需要额外调用 Anthropic Embeddings API。

    设计思路：
      - 优先连接远程 ChromaDB 服务（HTTP 模式），这样多个进程可以共享同一个知识库。
      - 如果远程服务不可用，则退回到本地文件持久化模式（PersistentClient），
        数据保存在磁盘上，进程重启后不会丢失。
    """

    # ChromaDB collection 的名称，用于区分知识库与对话记忆等其他 collection
    COLLECTION_NAME = "knowledge_base"

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
    ):
        """
        初始化知识库，建立与 ChromaDB 的连接。

        参数：
          chroma_host  - ChromaDB 服务的主机地址（默认本机）
          chroma_port  - ChromaDB 服务的端口（默认 8000）
          chroma_path  - 本地模式下数据的存储路径（服务不可用时使用）

        连接策略（优雅降级）：
          1. 先尝试连接 HTTP 服务端（适合生产环境，服务端统一管理 Embedding）
          2. 如果连接失败（heartbeat 超时或拒绝），自动切换到本地持久化模式
          这样开发环境不需要启动 ChromaDB 服务也能正常运行。
        """
        # 标记当前是否使用远程服务端模式（影响后续日志输出）
        self._use_server = False
        try:
            # 尝试连接远程 ChromaDB HTTP 服务
            self._client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
            # heartbeat() 会发送一个轻量级心跳请求，用于验证服务是否真正可达
            # 如果服务未启动，这里会抛出异常，跳转到 except 分支
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            # 服务不可用时，退回到本地文件模式，不会影响系统功能
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                # 关闭匿名遥测，避免向 ChromaDB 官方发送使用数据（隐私保护）
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 获取或创建知识库 collection
        # 使用服务端时不传 embedding_function，让服务端处理（避免客户端下载大模型）
        # 本地模式时也不传，使用 ChromaDB 默认的 all-MiniLM-L6-v2（首次使用会自动下载）
        # get_or_create_collection：如果 collection 已存在则复用，不存在则新建，确保幂等性
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"description": "EchoMind RAG 知识库"},
        )

        # 首次启动时知识库为空，自动导入默认文档
        # 这样系统开箱即用，不需要手动初始化数据
        if self._collection.count() == 0:
            self._load_default_docs()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        长文档会自动切片（每片 500 字）。

        为什么要切片（Chunking）？
          LLM 的 context window 有限，如果把整篇文档都检索出来传给 LLM 会超出 token 限制。
          将文档切成小块后，每次只检索最相关的几块，既控制了 token 用量，又保证了准确性。
          每片 500 字是经验值：足够包含完整语义，又不会过长。

        参数：
          documents - 文档列表，每条包含 title（标题）和 content（正文）

        返回：
          实际导入的文档片段数量（一篇文档可能被切成多个片段）
        """
        # 准备批量写入 ChromaDB 所需的三个并行列表
        ids   = []   # 每个片段的唯一 ID（用 MD5 生成，保证同一内容不重复导入）
        docs  = []   # 片段的文本内容（ChromaDB 会对这些内容自动生成向量）
        metas = []   # 片段的元数据（标题、片段索引等，检索结果中可读取）

        for doc in documents:
            title   = doc.get("title", "")
            content = doc.get("content", "")
            # 调用内部切片方法，将长文本按语义边界切成 500 字以内的小块
            chunks  = self._chunk_text(content, chunk_size=500)

            for i, chunk in enumerate(chunks):
                # 用 "标题_片段索引_内容前50字" 生成 MD5 哈希作为唯一 ID
                # 这样同一文档内容不会被重复导入（幂等性），但内容变化后会生成新 ID
                doc_id = hashlib.md5(f"{title}_{i}_{chunk[:50]}".encode()).hexdigest()
                ids.append(doc_id)
                docs.append(chunk)
                # 元数据中保存来源标题和片段位置，便于检索结果展示和溯源
                metas.append({"title": title, "chunk_index": i, "total_chunks": len(chunks)})

        if ids:
            # ChromaDB 的 add() 方法会自动调用 Embedding 模型，
            # 将每个文档片段转换为高维向量并持久化存储
            self._collection.add(ids=ids, documents=docs, metadatas=metas)
            logger.info(f"知识库导入 {len(ids)} 个文档片段")

        return len(ids)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        语义检索：根据 query 返回最相关的文档片段。

        工作原理（向量相似度检索）：
          1. ChromaDB 将 query 用同一个 Embedding 模型转为向量
          2. 计算 query 向量与库中所有文档片段向量的余弦距离
          3. 返回距离最小（即语义最相近）的 top_k 个片段

        为什么是语义检索而不是关键词匹配？
          关键词匹配（如 LIKE '%转诊%'）只能找到字面相同的词，
          而语义检索能理解"如何申请转科"和"转诊流程"在语义上是相近的，
          从而找到更相关的文档。

        参数：
          query  - 用户的问题或搜索词
          top_k  - 返回最相关的前 k 个片段（默认 5 个）

        返回：
          按相关度降序排列的文档片段列表，每条包含 title、content、score、chunk
        """
        # ChromaDB 的 query() 接受文本列表，这里只有一个 query 所以用 [query]
        # n_results 控制返回数量
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
        )

        items = []
        # results["documents"][0] 是第一个 query（即我们的 query）对应的结果列表
        # 外层列表是因为 query_texts 可以一次传多个 query
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],   # 文档文本
                results["metadatas"][0],   # 文档元数据（标题等）
                results["distances"][0],   # 余弦距离（0=完全相同，2=完全相反）
            ):
                items.append({
                    "title":    meta.get("title", ""),
                    "content":  doc,
                    # ChromaDB 返回的是余弦距离（值越小越相似），
                    # 转成相似度得分（1 - 距离），使得值越大表示越相关，更直观
                    "score":    round(1.0 - dist, 4),
                    "chunk":    meta.get("chunk_index", 0),  # 当前是该文档的第几个片段
                })

        return items

    @property
    def doc_count(self) -> int:
        """返回知识库中当前存储的文档片段总数，用于监控和调试。"""
        return self._collection.count()

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        将 search() 包装为 MCP 工具的异步 handler。

        为什么需要这个方法？
          MCP（Model Context Protocol）工具框架要求 handler 是异步函数，
          且接受标准化的 params/context 参数。这个方法充当适配器，
          让同步的 search() 方法能被 MCP 框架调用。

        注册方式（在其他地方调用）：
          MCPToolManager.register(Tool(
              name="knowledge_search",
              handler=kb.search_handler,
              ...
          ))

        当 LLM 决定调用 knowledge_search 工具时，MCP 框架会自动调用这个 handler。

        参数：
          params  - MCP 框架传入的工具参数，包含 query（查询词）和 top_k（返回数量）
          context - MCP 框架传入的上下文对象（本方法暂未使用，但接口规范要求保留）
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        # search() 是同步方法，直接调用即可
        # 虽然这个 handler 是 async def，但内部没有真正的异步操作，
        # 这是为了符合 MCP 框架的 handler 签名规范
        return self.search(query, top_k=top_k)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        将长文本切分为语义完整的小块（Chunking）。

        切分策略（按句子边界切分，而非机械截断）：
          - 按句号或换行符作为句子边界
          - 贪心地将句子合并到当前块，直到超出 chunk_size
          - 超出时保存当前块，从下一句开始新块

        为什么不直接按固定长度截断？
          机械截断会破坏句子完整性，导致向量无法准确表达语义。
          例如"复诊需要7天" 被截成 "复诊需要7" 和 "天..."，两个片段都失去了完整含义。
          按句子切分能保留每个片段的完整语义，提升检索质量。

        参数：
          text       - 待切分的原始文本
          chunk_size - 每个片段的最大字符数（默认 500）

        返回：
          切分后的文本片段列表（过滤掉空白内容）
        """
        # 文本本身不超过限制，直接返回（strip() 过滤纯空白文本）
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chunks  = []
        current = ""  # 当前正在构建的片段

        # 将换行符统一替换为句号，再按句号切分，使处理逻辑统一
        sentences = text.replace("\n", "。").split("。")

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue  # 跳过空句子（连续句号、末尾句号等产生的空字符串）

            # 判断把当前句子加入 current 后是否超出限制
            # +1 是因为拼接时要加一个句号分隔符
            if len(current) + len(sent) + 1 > chunk_size:
                # 超出限制：保存当前已积累的片段，开始新的片段
                if current:
                    chunks.append(current)
                current = sent  # 新片段从当前句子开始
            else:
                # 未超出：将当前句子追加到片段中，用句号连接保持可读性
                current = f"{current}。{sent}" if current else sent

        # 处理最后一个片段（循环结束时 current 中可能还有未保存的内容）
        if current:
            chunks.append(current)

        return chunks

    def _load_default_docs(self) -> None:
        """
        导入默认知识库文档（医疗分诊场景常见问题）。

        为什么需要默认文档？
          系统启动时知识库为空，Agent 无法利用 RAG 检索到任何信息。
          预置这些常见问题文档，让系统开箱即用，不需要额外的数据初始化步骤。
          这些文档覆盖了分诊最常见的几个场景：预约改签、报告查询、档案安全、症状自查、随访管理、检查等候。
        """
        default_docs = [
            {
                "title": "预约改签政策",
                "content": (
                    "预约取消与改签政策说明。"
                    "患者在就诊前 24 小时内可以免费申请取消或改签预约。"
                    "改签申请提交后，系统会在 1-3 个工作日内确认新的就诊时间。"
                    "确认通过后，新的就诊提醒将在 5-7 个工作日内同步到就诊档案。"
                    "如果已完成报到登记，需要先办理退号手续才能改签。"
                    "退号产生的检查取消费用由患者承担，除非是医院方面的原因。"
                    "超过 24 小时但未超过 30 天的预约，需要提供病情变化的说明才能免费改签。"
                ),
            },
            {
                "title": "检查报告查询",
                "content": (
                    "检查报告查询指南。"
                    "患者可以通过就诊号查询检查报告状态。"
                    "报告状态包括：待检查、检查中、已完成、报告生成中、已出具、已解读。"
                    "如果报告显示已完成但超过 7 天未能查看，可以联系分诊台申请协助。"
                    "检验结果通常在采样后 24 小时内更新。"
                    "如果报告显示异常，请提供就诊号联系分诊台安排复诊。"
                ),
            },
            {
                "title": "就诊档案与账户安全",
                "content": (
                    "就诊档案与账户安全说明。"
                    "建议患者定期修改登录密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现档案异常访问时，系统会自动锁定账户并发送通知。"
                    "患者可以在安全设置中开启两步验证，提高档案安全性。"
                    "不要将密码分享给他人，分诊人员不会索要患者密码。"
                ),
            },
            {
                "title": "常见症状自查指引",
                "content": (
                    "常见不适症状自查指引（仅供参考，不能替代医生诊断）。"
                    "持续发热：建议先物理降温观察，如体温超过 38.5℃ 或持续超过 3 天，请尽快就诊内科。"
                    "头晕、恶心：可能与血压、血糖或前庭功能有关，建议挂号神经内科或内科评估。"
                    "胸闷气短：属于需要重点关注的症状，如伴有持续胸痛请立即前往急诊。"
                    "皮肤红肿、瘙痒：建议避免抓挠，可先到皮肤科就诊。"
                    "持续咳嗽超过两周：建议尽快前往呼吸内科做进一步检查。"
                ),
            },
            {
                "title": "复诊随访与健康管理",
                "content": (
                    "复诊随访与健康管理计划说明。"
                    "每完成 1 次随访记录累积 1 点健康积分。"
                    "健康积分可以在下次预约挂号时抵扣，100 积分 = 1 元挂号费。"
                    "随访等级分为：普通随访、重点关注（累计就诊 10 次）、慢病管理（累计就诊 30 次）。"
                    "重点关注患者享受优先预约，慢病管理患者享受专属随访提醒。"
                    "健康积分有效期为 1 年，过期自动清零。"
                    "体检月完成随访可获得双倍健康积分。"
                ),
            },
            {
                "title": "检查预约与等候说明",
                "content": (
                    "检查预约与等候时间说明。"
                    "普通检查：3-5 个工作日内安排，无需加急费用（满足预约条件时）。"
                    "加急检查：1-2 个工作日内安排，需缴纳加急服务费 15 元。"
                    "当日检查：当日或次日完成，需缴纳当日服务费 10 元。"
                    "偏远地区分院可能需要额外 2-3 天协调。"
                    "检查时间为每天 9:00-18:00，节假日可能顺延。"
                    "如果需要修改检查时间，请在到院前联系分诊台。"
                ),
            },
        ]
        # 调用批量导入方法，将上面的默认文档写入 ChromaDB
        self.add_documents(default_docs)
        logger.info(f"已导入默认知识库: {len(default_docs)} 篇文档")
