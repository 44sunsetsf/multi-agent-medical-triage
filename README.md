# EchoMind · 多 Agent 智能分诊系统

EchoMind 是一个基于 Anthropic Claude（兼容 DeepSeek 等同协议模型）构建的多 Agent 智能分诊 / 客服系统。系统会先识别用户意图与紧急程度，再动态路由到擅长不同场景的专属 Agent（通用咨询、症状分诊、账单与售后），并结合检索增强、长短期记忆和实时监控，提供可持续优化的对话服务。

## 核心组件

- **AgentOrchestrator（多 Agent 编排器）**：调度大脑。根据意图识别结果动态路由到 `GeneralAgent`（通用咨询）、`SymptomAgent`（症状分诊/紧急升级）、`BillingAgent`（账单/退款/售后）等专属 Agent，支持多 Agent 并行协作，并基于成功率、响应时延等统计指标自适应调整路由权重。
- **IntentRecognizer（意图识别器）**：LLM + 本地 Embedding + 规则模式三路识别投票决策，支持识别结果学习、纠错与缓存加速。
- **MemoryManager（记忆管理器）**：三级记忆架构 —— Redis 承载短期工作记忆，ChromaDB 承载长期情景记忆与用户画像，超过阈值自动摘要压缩以控制上下文 Token 成本。
- **MCPToolManager / KnowledgeBase（工具与知识库）**：封装知识库检索、查询改写（Query Rewrite）、结果重排（Rerank）等能力；内置熔断器、限流、结果缓存与参数校验，外部依赖异常时自动降级。
- **PerformanceMonitor（性能监控器）**：周期采集关键指标，基于滑动窗口做异常检测，对接 Prometheus 暴露指标、通过 Webhook 发送告警，并据此生成 Agent 路由优化建议。
- **EndToEndEvaluator（端到端评测器）**：意图识别准确率/F1 评测 + LLM-as-Judge 对话质量打分（相关性/准确性/完整性/有用性四维度），自动检测指标回归并给出优化建议。

## 技术栈

| 分类 | 技术 |
| --- | --- |
| Web 框架 | FastAPI + Uvicorn（异步、支持 SSE 流式响应） |
| LLM | Anthropic Claude（可通过 `ANTHROPIC_BASE_URL` 切换兼容协议的第三方模型，如 DeepSeek） |
| 短期记忆 | Redis |
| 长期记忆 / 向量检索 | ChromaDB |
| 监控告警 | Prometheus + Webhook |
| 部署 | Docker / Docker Compose + Nginx |

## 快速开始

### 方式一：Docker Compose 一键部署（推荐）

```bash
# 1. 克隆仓库
git clone https://github.com/44sunsetsf/multi-agent-medical-triage.git
cd multi-agent-medical-triage

# 2. 准备环境变量（务必填写 ANTHROPIC_API_KEY 等真实配置，不要提交到仓库）
cp .env.example .env

# 3. 安装依赖、构建镜像、启动全部服务（API + Redis + ChromaDB + Prometheus + Nginx）
./docker-deploy.sh install
./docker-deploy.sh start

# 4. 健康检查
curl http://localhost:8000/health
```

`docker-deploy.sh` 还提供了 `status`（查看服务状态）、`logs [服务名]`（查看日志）、`health`（健康检查）、`restart`/`stop`、`backup`/`restore`（数据备份恢复）、`cleanup`（清理资源）等子命令，运行 `./docker-deploy.sh help` 查看完整说明。

### 方式二：本地开发模式

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 准备环境变量
cp .env.example .env   # 并填写 ANTHROPIC_API_KEY 等配置

# 3. 启动依赖服务（Redis、ChromaDB）
docker compose up -d redis chromadb

# 4. 启动 API 服务
python api/main.py
# 或：uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 也可以直接进入交互式命令行调试
python api/main.py --cli
```

### 主要 API

| 方法 & 路径 | 说明 |
| --- | --- |
| `POST /chat` | 对话接口（自动识别意图、路由到对应 Agent 并返回结构化结果） |
| `POST /chat/stream` | 流式对话（SSE） |
| `GET /health` | 健康检查 |
| `GET /monitor` | 性能监控摘要 |
| `GET /metrics` | Prometheus 指标 |
| `POST /search` | 知识库检索（支持查询改写与重排） |
| `POST /knowledge/add` `/knowledge/upload` `GET /knowledge/stats` | 知识库管理 |
| `POST /eval/run` | 触发端到端评测（意图识别 + 对话质量） |

## 技术亮点

1. **多 Agent 协同编排**：依据意图类别与紧急度将请求动态路由至专属 Agent，支持多 Agent 并行协作处理复合诉求，并基于成功率/平均时延等运行时统计自适应调整路由权重，让"表现好的 Agent 接更多活"。
2. **三路投票式意图识别**：融合 LLM 判断、本地 Embedding 相似度匹配与规则模式三种识别路径进行投票决策，兼顾准确率与响应速度，并支持在线学习纠错与结果缓存。
3. **三级记忆架构**：Redis 工作记忆 + ChromaDB 情景记忆/用户画像，对话超过阈值自动摘要压缩，在保留关键上下文的同时控制 Token 成本。
4. **检索增强（RAG）全链路优化**：查询改写生成多角度检索词 → 多路召回合并去重 → LLM 重排序，逐步解决"召回不全"和"排序差"的问题。
5. **健壮的工具调用层**：内置熔断器（Circuit Breaker）、限流、结果缓存与参数校验，外部依赖出现异常时自动降级，避免级联故障。
6. **实时性能监控与异常检测**：滑动窗口统计 + 敏感度阈值的异常检测算法，结合 Prometheus 指标采集与 Webhook 告警，并自动生成 Agent 路由优化建议形成闭环。
7. **端到端评测体系**：LLM-as-Judge 从相关性、准确性、完整性、有用性四个维度对真实多轮对话打分，叠加意图识别准确率/F1 指标，自动检测回归并给出优化建议，让模型/Prompt 调整有据可依。
8. **完整的容器化与运维工具链**：Docker Compose 编排 API/Redis/ChromaDB/Prometheus/Nginx，配套部署脚本支持一键安装、健康检查、数据备份与恢复；并提供独立的压测工具集（`loadtest/`，基于 Locust）用于获取真实的延迟/吞吐/成功率数据。

## 目录结构

```
.
├── api/                  # FastAPI 入口与路由
├── agents/               # Agent 编排器与各类专属 Agent
├── core/                 # 意图识别器
├── memory/               # 三级记忆管理（Redis + ChromaDB）
├── mcp/                  # 工具管理器与知识库
├── monitor/              # 性能监控、异常检测
├── evaluation/           # 端到端评测与 LLM-as-Judge
├── loadtest/             # 压力测试与质量评测脚本（Locust）
├── config/               # Nginx / Prometheus 配置
├── docker-compose.yml    # 容器编排
├── Dockerfile
└── docker-deploy.sh      # 一键部署/运维脚本
```

## 环境变量

复制 `.env.example` 为 `.env` 后按需填写，关键配置项包括：

- `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL`：LLM 调用配置（支持切换为 DeepSeek 等兼容协议服务）
- `REDIS_URL` / `REDIS_PASSWORD`：Redis 连接配置
- `CHROMA_HOST` / `CHROMA_PORT` / `CHROMA_PERSIST_DIRECTORY`：ChromaDB 配置
- `PROMETHEUS_PORT` / `ANOMALY_DETECTION_THRESHOLD`：监控与异常检测配置
- `EVAL_BASELINE_PATH`：评测基线数据路径

> ⚠️ `.env` 已在 `.gitignore` 中排除，请勿将真实密钥提交到仓库。
