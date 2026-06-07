# EchoMind 测试工具集

帮助拿到「简历可引用」的两类真实数字：**质量类**（准确率/评分）和**性能类**（延迟/吞吐/成功率）。

## 准备

独立的虚拟环境，不污染项目本身的依赖：

```bash
cd /Users/zhangyunfan/EchoMind
python3 -m venv loadtest_venv
./loadtest_venv/bin/pip install locust requests
```

确保服务已启动：`docker compose up -d`，并用 `curl http://127.0.0.1:8000/health` 确认健康。

> **macOS 提示**：访问服务请用 `127.0.0.1`，不要用 `localhost`——后者可能解析到 `::1`，
> 撞上系统其他监听同端口的服务，返回莫名其妙的 502。

## 一、功能/质量测试 —— `run_eval.py`

调用项目自带的 `/eval/run`，把结果存盘并和上一次自动对比。

```bash
# 第一次跑，作为基线
./loadtest_venv/bin/python loadtest/run_eval.py

# 之后每次改动后再跑，加 --compare 自动生成「改进前后」对比表
./loadtest_venv/bin/python loadtest/run_eval.py --compare
```

输出示例：
```
=== 指标对比（上一次 → 本次）===
指标                       上一次        本次          变化
accuracy               0.964     1.000  ↑ +0.036 (+3.7%)
helpfulness            0.900     0.886  ↓ -0.014 (-1.6%)
```

⚠️ 每次运行都会真实调用 Claude API（内置约 8 条意图用例 + 12 条对话用例，
每条对话用例要走完整 Orchestrator 链路 + LLM Judge 打分），有真实费用产生。

结果落盘在 `loadtest/results/eval_*.json`，可以直接喂给 `_detect_regressions` 类似的逻辑做长期跟踪。

## 二、压力测试 —— `locustfile.py`

```bash
# 交互模式：打开 http://localhost:8089 自己设置并发数和爬升速率
./loadtest_venv/bin/locust -f loadtest/locustfile.py --host http://127.0.0.1:8000

# 无头模式：50 并发，每秒新增 5 个，跑 5 分钟，结果落盘成 csv
./loadtest_venv/bin/locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
    --headless -u 50 -r 5 -t 5m --csv loadtest/results/run_u50
```

`locustfile.py` 模拟真实多轮对话（固定 user_id/conv_id），并且：
- 把 200 但业务字段缺失的响应也算失败（不只看 HTTP 状态码）
- 额外起一组低权重的 `/health` 探测，便于区分"LLM调用慢"还是"系统被打垮"

⚠️ `/chat` 真实调用 LLM，**先用小并发（5~10）摸清单实例延迟基线**，再逐步加压看延迟拐点——
曲线和瓶颈分析比单纯堆并发数更有说服力，也更省钱。必要时把 `ANTHROPIC_MODEL` 换成更便宜的模型再压测。

压测同时可以打开 Prometheus（`http://localhost:9090`）观察 `agent_success_rate` / `agent_avg_ms`，
验证 Monitor 闭环在压力下是否真的把流量调度到了表现更好的 Agent 实例。

## 三、把压测结果摘成简历数字 —— `summarize_loadtest.py`

```bash
./loadtest_venv/bin/python loadtest/summarize_loadtest.py loadtest/results/run_u50_stats.csv
```

直接输出 P50/P95/P99 延迟、RPS、失败率，以及一句可以直接抄进简历的句式：

```
「压测验证系统在 X.XX RPS 下 P95 延迟 XXXXms 以内，整体成功率 XX.X%」
```

## 数字 → 简历的对应关系

| 工具 | 拿到的数字 | 简历表述方向 |
|---|---|---|
| `run_eval.py` | 意图识别准确率、四维质量分（带前后对比） | 「Macro-F1 达到 X」「优化后 relevance 从 A 提升到 B」 |
| `locustfile.py` + `summarize_loadtest.py` | P95延迟、RPS、成功率 | 「支持 X 并发，P95延迟 Xms 以内，成功率 X%」 |
| Prometheus + `/monitor` | 闭环生效前后的路由分布变化 | 「Monitor闭环使异常实例流量降低 X%」 |
