#!/usr/bin/env python3
"""
把 Locust 的 CSV 统计结果（--csv 参数生成的 *_stats.csv）
摘成「简历可以直接引用」的几行核心数字：P50/P95/P99 延迟、RPS、错误率。

用法：
  # 先用 --csv 跑一遍压测（headless 模式，跑 5 分钟，50 个并发用户）：
  ../loadtest_venv/bin/locust -f locustfile.py --host http://localhost:8000 \
      --headless -u 50 -r 5 -t 5m --csv results/loadtest_u50

  # 再摘要：
  python summarize_loadtest.py results/loadtest_u50_stats.csv
"""

import csv
import sys
from pathlib import Path


def summarize(csv_path: Path) -> None:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Locust 的 csv 里有一行 Name == "Aggregated"，是所有接口汇总后的统计
    agg = next((r for r in rows if r["Name"] == "Aggregated"), None)
    if agg is None:
        print("没有找到 Aggregated 汇总行，请确认 csv 路径正确（应为 *_stats.csv）")
        return

    total = int(agg["Request Count"])
    failures = int(agg["Failure Count"])
    fail_rate = failures / total if total else 0.0

    print("=== 压测结果摘要（可直接用于简历/报告）===")
    print(f"总请求数        : {total}")
    print(f"失败数 / 失败率 : {failures} / {fail_rate:.2%}")
    print(f"平均 RPS        : {float(agg['Requests/s']):.2f}")
    print(f"平均延迟        : {float(agg['Average Response Time']):.0f} ms")
    print(f"P50 延迟        : {float(agg['50%']):.0f} ms")
    print(f"P95 延迟        : {float(agg['95%']):.0f} ms")
    print(f"P99 延迟        : {float(agg['99%']):.0f} ms")
    print(f"最大延迟        : {float(agg['Max Response Time']):.0f} ms")
    print()
    print("简历句式参考：")
    print(
        f"  「压测验证系统在 {float(agg['Requests/s']):.2f} RPS 下 P95 延迟 "
        f"{float(agg['95%']):.0f}ms 以内，整体成功率 {1 - fail_rate:.1%}」"
    )
    print()
    print("分接口明细：")
    for r in rows:
        if r["Name"] == "Aggregated":
            continue
        print(
            f"  {r['Type']:<6} {r['Name']:<12} "
            f"count={r['Request Count']:>6} "
            f"P95={float(r['95%']):>6.0f}ms "
            f"fail={r['Failure Count']}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"用法: python {sys.argv[0]} <path/to/xxx_stats.csv>")
        sys.exit(1)
    summarize(Path(sys.argv[1]))
