#!/usr/bin/env python3
"""
EchoMind 评测结果采集与对比脚本。

用法：
  # 跑一次评测，结果存入 results/ 目录（带时间戳，不覆盖历史记录）
  python run_eval.py

  # 跑一次评测，并与上一次的结果对比，生成「改进前后」报告
  python run_eval.py --compare

为什么单独写这个脚本而不是直接 curl /eval/run？
  /eval/run 每次调用都会真实跑一遍 LLM，结果不存盘的话，
  没法在简历/面试里讲出「改了 XX 之后指标从 A 提升到 B」这种有说服力的故事。
  这个脚本负责把每次结果落盘、并自动算出与上一次的差值。
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import requests

RESULTS_DIR = Path(__file__).parent / "results"

# 关注的核心指标：意图识别准确率 + 对话质量四维评分
# 这些是 /eval/run 返回的 avg_scores 里实际存在的字段，
# 也是简历里可以直接引用的「质量类」数字
TRACKED_METRICS = [
    "intent_accuracy",
    "relevance",
    "accuracy",
    "completeness",
    "helpfulness",
]


def run_eval(base_url: str) -> dict:
    print(f"调用 {base_url}/eval/run ...（会真实消耗 LLM API，请稍候）")
    resp = requests.post(f"{base_url}/eval/run", json={}, timeout=600.0)
    resp.raise_for_status()
    return resp.json()


def extract_metrics(report: dict) -> dict:
    """从 /eval/run 的返回中摘出我们关心的核心指标，拍平成一个字典方便对比。"""
    metrics = {}
    avg_scores = report.get("avg_scores", {})
    for key in TRACKED_METRICS:
        if key in avg_scores:
            metrics[key] = avg_scores[key]
    metrics["pass_rate"] = report.get("pass_rate")
    return metrics


def save_result(report: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"eval_{timestamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {path}")
    return path


def find_previous_result(exclude: Path) -> Path | None:
    """找到 results/ 目录下，除了刚保存的这次以外，时间最近的一次结果。"""
    candidates = sorted(
        (p for p in RESULTS_DIR.glob("eval_*.json") if p != exclude),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def print_comparison(prev_metrics: dict, curr_metrics: dict) -> None:
    print("\n=== 指标对比（上一次 → 本次）===")
    print(f"{'指标':<18}{'上一次':>10}{'本次':>10}{'变化':>12}")
    print("-" * 50)
    for key in TRACKED_METRICS + ["pass_rate"]:
        prev = prev_metrics.get(key)
        curr = curr_metrics.get(key)
        if prev is None or curr is None:
            continue
        delta = curr - prev
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
        pct = f"({delta / prev:+.1%})" if prev else ""
        print(f"{key:<18}{prev:>10.3f}{curr:>10.3f}{f'  {arrow} {delta:+.3f} {pct}':>12}")
    print()
    print("把上面的「变化」列里有意义的提升，转成简历里的『改了 XX 之后，指标从 A 提升到 B』即可。")


def main() -> None:
    parser = argparse.ArgumentParser(description="跑一次 EchoMind 端到端评测，并可选与上一次对比")
    # 注意：用 127.0.0.1 而不是 localhost —— 在 macOS 上 localhost 可能解析到 ::1，
    # 撞上系统其他监听同端口的服务，返回莫名其妙的 502
    parser.add_argument("--host", default="http://127.0.0.1:8000", help="EchoMind 服务地址")
    parser.add_argument("--compare", action="store_true", help="跑完后与上一次结果对比")
    args = parser.parse_args()

    report = run_eval(args.host)
    curr_metrics = extract_metrics(report)
    saved_path = save_result(report)

    print("\n=== 本次评测核心指标 ===")
    for key, value in curr_metrics.items():
        if value is not None:
            print(f"  {key:<18}: {value:.3f}")

    if args.compare:
        prev_path = find_previous_result(exclude=saved_path)
        if prev_path is None:
            print("\n没有找到历史结果，本次将作为基线，下次跑 --compare 即可看到对比。")
            return
        with open(prev_path, encoding="utf-8") as f:
            prev_report = json.load(f)
        prev_metrics = extract_metrics(prev_report)
        print(f"\n（对比基准：{prev_path.name}）")
        print_comparison(prev_metrics, curr_metrics)


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as e:
        print(f"评测接口调用失败: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    except requests.ConnectionError:
        print("无法连接到 EchoMind 服务，请确认服务已启动（docker compose up -d）", file=sys.stderr)
        sys.exit(1)
