# EchoMind /chat 接口压测脚本
#
# 用法：
#   ../loadtest_venv/bin/locust -f locustfile.py --host http://127.0.0.1:8000
#   然后打开 http://localhost:8089 设置并发数和爬升速率开始压测
#   （--host 用 127.0.0.1 而不是 localhost：macOS 上 localhost 可能解析到 ::1，
#    撞上系统其他监听同端口的服务，返回莫名其妙的 502）
#
# 注意：
#   /chat 会真实调用 Claude API，每个请求都产生计费。
#   先用小并发（5~10 users）摸清单实例延迟基线，再逐步加压看拐点，
#   不需要冲到很大的并发——曲线和瓶颈分析比单纯堆数字更有说服力。

import uuid

from locust import HttpUser, between, task

# 覆盖分诊系统常见的几类意图，让压测流量分布到不同 Agent（symptom/billing/general），
# 这样可以同时观察 Orchestrator 路由和 Monitor 闭环在压力下的表现
SAMPLE_MESSAGES = [
    "我预约的检查一直没收到确认通知，能帮我查一下吗？",
    "我最近一直头晕、恶心，应该挂哪个科？",
    "这次检查的费用能用医保报销吗？",
    "我想修改一下就诊档案里的联系电话。",
    "我想咨询一下转诊到其他医院大概需要多久。",
]


class ChatUser(HttpUser):
    # 模拟用户两次发消息之间的思考/打字间隔
    wait_time = between(1, 3)

    def on_start(self):
        # 每个虚拟用户固定一个 user_id / conv_id，模拟真实的多轮会话
        # （而不是每次请求都换会话，那样测不出 ConversationMemory 的效果）
        self.user_id = f"loadtest_{uuid.uuid4().hex[:8]}"
        self.conv_id = f"conv_{uuid.uuid4().hex[:8]}"
        self._turn = 0

    @task
    def chat(self):
        message = SAMPLE_MESSAGES[self._turn % len(SAMPLE_MESSAGES)]
        self._turn += 1
        with self.client.post(
            "/chat",
            json={
                "message": message,
                "user_id": self.user_id,
                "conv_id": self.conv_id,
            },
            catch_response=True,
            name="/chat",
        ) as resp:
            # 200 但 success=False（比如 Agent 内部失败被兜底）也应该算失败，
            # 单看 HTTP 状态码会掩盖真实的业务错误率
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                data = resp.json()
            except ValueError:
                resp.failure("响应不是合法 JSON")
                return
            if not data.get("response"):
                resp.failure("响应中缺少 response 字段")


class HealthCheckUser(HttpUser):
    """
    单独的轻量用户，持续探测 /health 和 /metrics。
    用于在压测过程中观察：高负载下系统自身的健康检查/指标接口是否依旧可用，
    这能帮你区分"LLM 调用慢"和"系统本身被打垮"两种情况。
    """

    wait_time = between(5, 10)
    weight = 1  # 相对 ChatUser 的权重很低，不会干扰主压测流量

    @task
    def health(self):
        self.client.get("/health", name="/health")
