"""
亮点：端到端 Agent 评测框架

核心问题：如何评测端到端 Agent？

评测维度：
  1. 意图识别准确率 —— 预测意图 vs 标注意图，计算 Accuracy / F1
  2. 响应质量评分 —— 用 LLM 作为评判者（LLM-as-Judge），
     从相关性、准确性、完整性、有用性四个维度打分
  3. 端到端对话评测 —— 模拟完整多轮对话，评估整体体验
  4. 回归测试 —— 与历史基线对比，防止性能退化

LLM-as-Judge 是评测 Agent 质量的关键技术：
  人工标注成本高、主观性强；用 LLM 评判可以规模化、可重复。

整体评测流程：
  准备测试用例（意图/对话）
       ↓
  EndToEndEvaluator.run()
       ├── IntentEvaluator.evaluate()  → 准确率/F1
       └── _evaluate_dialog_case()
               ├── orchestrator.run()  → 让 Agent 真实处理问题
               └── LLMJudge.judge()   → LLM 评判回答质量
       ↓
  _detect_regressions()  → 与历史基线对比
       ↓
  _recommendations()     → 生成可操作优化建议
       ↓
  EvalReport（评测报告）→ 保存为新基线
"""
import asyncio   # 用于并发执行多个评测请求
import json      # 用于读写基线文件、解析 LLM Judge 返回的 JSON
import logging
import pathlib   # 跨平台路径操作，处理基线文件路径
import statistics  # 计算均值等统计指标
import time
from dataclasses import asdict, dataclass, field  # 数据类，asdict 用于序列化为 dict
from datetime import datetime
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic  # 异步 Anthropic SDK，调用 Claude 作为评判者

from core.intent_recognizer import IntentCategory, IntentRecognizer  # 意图识别器

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

@dataclass
class IntentTestCase:
    """
    意图识别测试用例。

    每条用例包含一条用户消息和对应的正确意图标注。
    context 是可选的，用于测试带上下文情况下的意图识别。
    """
    message:          str                       # 用户发送的消息文本
    expected_intent:  str                       # 人工标注的正确意图（ground truth）
    context:          Optional[Dict[str, Any]] = None  # 可选的对话上下文


@dataclass
class QualityScores:
    """
    LLM-as-Judge 对单条对话的评分结果。

    四个维度的含义：
      relevance    - 回答是否针对用户问题（不偏题）
      accuracy     - 回答中的信息是否准确无误
      completeness - 是否完整解决了用户的需求（没有遗漏关键信息）
      helpfulness  - 用户能否根据这个回答采取具体行动

    所有维度均为 0.0-1.0 的浮点数，1.0 表示满分。
    overall 属性计算四个维度的算术平均值，作为综合质量评分。

    judge_failed 和 error 用于记录 LLM 评判失败的情况，
    失败时四个维度默认为 0.5（中性分），避免因评判失败导致整体分数偏低。
    """
    relevance:    float   # 相关性：回答是否针对问题（0=完全无关，1=完全相关）
    accuracy:     float   # 准确性：信息是否正确（0=明显错误，1=完全正确）
    completeness: float   # 完整性：是否完整解决问题（0=完全没解决，1=完全解决）
    helpfulness:  float   # 有用性：用户能否据此行动（0=毫无帮助，1=非常有帮助）
    judge_failed: bool = False       # LLM Judge 是否调用失败
    error: Optional[str] = None     # 失败原因（用于调试）

    @property
    def overall(self) -> float:
        """
        计算综合评分（四个维度的算术平均值）。

        使用 statistics.mean() 而不是手动求和的原因：
        代码更清晰，且如果将来增加新维度，只需修改列表，不需要更改计算逻辑。
        """
        return statistics.mean([self.relevance, self.accuracy, self.completeness, self.helpfulness])


@dataclass
class EvalResult:
    """
    单条测试用例的评测结果。

    test_id 用于唯一标识测试用例（如 "intent_recognition"、"dialog_0_turn_2"）。
    passed 是一个布尔值，基于综合评分是否达到及格线（PASS_THRESHOLD）。
    metadata 存储额外信息（问题、回答、Agent 类型等），便于结果分析和复现问题。
    """
    test_id:    str                               # 测试用例的唯一标识符
    passed:     bool                              # 是否通过（评分 >= PASS_THRESHOLD）
    scores:     Dict[str, float]                  # 各维度分数
    detail:     str = ""                          # 简短描述（用于报告展示）
    metadata:   Dict[str, Any] = field(default_factory=dict)  # 扩展元数据


@dataclass
class EvalReport:
    """
    完整评测报告，包含本次评测的所有统计信息。

    regressions  - 相比上次评测退化超过 5% 的指标列表
    recommendations - 基于评分生成的可操作优化建议
    results      - 所有测试用例的详细结果（用于问题复现和分析）

    报告在评测结束后会被持久化为 JSON 文件（基线文件），
    下次评测时加载此文件作为基准，用于回归检测。
    """
    timestamp:        str                   # 评测执行时间（ISO 格式）
    total:            int                   # 测试用例总数
    passed:           int                   # 通过的用例数
    pass_rate:        float                 # 通过率（passed / total）
    avg_scores:       Dict[str, float]      # 各维度平均分
    regressions:      List[str]             # 退化指标列表（相比基线）
    recommendations:  List[str]             # 优化建议列表
    results:          List[EvalResult]      # 所有用例的详细结果


# ── LLM-as-Judge ─────────────────────────────────────────────────────────────

class LLMJudge:
    """
    用 LLM 作为评判者，自动评估 Agent 的响应质量。

    为什么选择 LLM-as-Judge 而不是人工评判？
      - 规模化：数千条测试用例可以自动并发评测，人工无法做到
      - 可重复：相同输入得到一致的评分，消除评测者主观差异
      - 多维度：同时在相关性、准确性等多个维度给出量化评分
      - 成本低：相比人工标注，LLM 调用成本极低

    局限性（需要注意）：
      - LLM Judge 本身可能有偏差（如对自己生成的文本打高分）
      - 评分稳定性有限，同一输入多次调用可能得到略微不同的分数
      - 建议定期用人工标注结果校准 LLM Judge 的评分

    temperature=0.0 的作用：
      设为 0 使 LLM 以最确定的方式输出（接近贪心解码），
      减少随机性，让评分结果更稳定可重复。
    """

    # 评判提示词（Prompt）
    # 结构化为 JSON 输出格式，便于后续解析
    # 详细的评分标准说明帮助 LLM 理解每个维度的含义，提升评分一致性
    JUDGE_PROMPT = """你是一个医疗分诊质量评估专家。请对以下分诊响应进行评分。

用户问题: {question}
Agent 响应: {response}
{context_section}

请从以下四个维度评分（0.0-1.0），返回 JSON：
- relevance: 响应是否直接针对用户问题（0=完全无关，1=完全相关）
- accuracy: 信息是否准确无误（0=明显错误，1=完全正确）
- completeness: 是否完整解决了用户需求（0=完全没解决，1=完全解决）
- helpfulness: 用户能否据此采取行动（0=毫无帮助，1=非常有帮助）

只返回 JSON，例如: {{"relevance": 0.9, "accuracy": 0.8, "completeness": 0.7, "helpfulness": 0.85}}"""

    def __init__(self, client: AsyncAnthropic, model: str):
        """
        参数：
          client - 异步 Anthropic 客户端
          model  - 用于评判的模型 ID（建议使用高质量模型如 Claude 3.5 Sonnet）
        """
        self._client = client
        self._model  = model

    async def judge(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
    ) -> QualityScores:
        """
        调用 LLM 对一条 Agent 回答进行质量评分。

        解析逻辑（鲁棒性设计）：
          LLM 的输出可能包含 JSON 前后的额外文字（如"以下是评分："）。
          用 raw.find("{") 和 raw.rfind("}") 定位 JSON 的起止位置，
          只解析 JSON 部分，忽略其他文字，提升解析成功率。

        参数：
          question - 用户问题（评判依据）
          response - Agent 的回答（被评判对象）
          context  - 可选的对话历史，让评判者了解多轮对话上下文

        返回：
          QualityScores 对象，包含四个维度的分数
          如果 LLM 调用失败，返回各维度均为 0.5 的默认分数（中性分）
        """
        # 如果有对话上下文，在提示词中加上背景信息部分
        ctx_section = f"背景信息: {context}" if context else ""
        prompt = self.JUDGE_PROMPT.format(
            question=question,
            response=response,
            context_section=ctx_section,
        )
        # 清理可能导致编码问题的特殊字符（Unicode 代理字符）
        prompt = self._clean_text(prompt)
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,      # 评分结果很短，256 token 足够
                temperature=0.0,     # 温度设为 0，确保评分结果稳定可重复
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
            # 鲁棒性解析：找到响应中 JSON 对象的起始和结束位置
            # rfind 从右向左找最后一个 "}"，避免响应中包含多个 "}" 时解析错误
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])  # 只解析 JSON 部分
            return QualityScores(
                # data.get() 带默认值，防止 LLM 漏掉某个字段时抛出 KeyError
                relevance=float(data.get("relevance", 0.5)),
                accuracy=float(data.get("accuracy", 0.5)),
                completeness=float(data.get("completeness", 0.5)),
                helpfulness=float(data.get("helpfulness", 0.5)),
            )
        except Exception as ex:
            # 任何异常（网络错误、JSON 解析失败等）都返回默认分数，不中断评测
            logger.warning(f"LLM Judge 失败: {ex}")
            return QualityScores(
                0.5, 0.5, 0.5, 0.5,   # 中性分，不影响整体平均值太多
                judge_failed=True,
                error=str(ex),
            )

    @staticmethod
    def _clean_text(value: Any) -> str:
        """
        移除 Unicode 代理字符（Surrogate Characters），避免 LLM API 请求编码失败。

        为什么需要这个清理？
          用户输入或数据库中可能包含不合法的 Unicode 代理字符（U+D800 ~ U+DFFF）。
          这些字符无法被正确编码为 UTF-8，直接传给 API 会导致编码错误。
          通过 encode("utf-8", errors="ignore") 忽略非法字符，
          再 decode("utf-8") 还原为干净的字符串，实现安全过滤。

        参数：
          value - 任意类型的输入（会先转为字符串）

        返回：
          清理后的 UTF-8 安全字符串
        """
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        # encode 时遇到无法编码的字符直接忽略，再 decode 还原
        return value.encode("utf-8", errors="ignore").decode("utf-8")


# ── 意图识别评测 ──────────────────────────────────────────────────────────────

class IntentEvaluator:
    """
    评测意图识别模块的准确率和 F1 分数。

    为什么同时计算 Accuracy 和 F1？
      Accuracy（准确率）= 正确预测数 / 总预测数
        当各类别样本数量不均衡时，Accuracy 可能有误导性。
        例如 90% 是 "query" 类，如果模型全部预测为 "query"，Accuracy 也有 90%，
        但实际上对其他类别完全无法识别。

      Macro-F1 = 各类别 F1 的算术平均值
        对每个类别等权重计算，即使样本少的类别也同等重要。
        Macro-F1 低意味着某些意图类别被识别得很差，需要专项优化。
    """

    def __init__(self, recognizer: IntentRecognizer):
        """
        参数：
          recognizer - 意图识别器实例（被测对象）
        """
        self._recognizer = recognizer

    async def evaluate(self, cases: List[IntentTestCase]) -> Dict[str, Any]:
        """
        对所有测试用例执行意图识别，计算 Accuracy 和 Macro-F1。

        算法步骤：
          1. 对每个测试用例调用意图识别器，收集预测结果和真实标签
          2. 计算整体准确率（Accuracy）
          3. 对每个意图类别计算 Precision、Recall、F1
          4. 计算 Macro-F1（各类别 F1 的算术平均）

        参数：
          cases - 意图识别测试用例列表（每条包含消息和正确标注）

        返回：
          包含 accuracy、macro_f1、per_class、total、correct、cases 的字典
        """
        predictions  = []   # 模型预测的意图列表
        ground_truth = []   # 人工标注的正确意图列表
        case_details: List[Dict[str, Any]] = []  # 每条用例的详细预测结果

        for case in cases:
            # 调用真实的意图识别器处理消息
            result = await self._recognizer.recognize(case.message)
            predicted = result.intent.value  # 将枚举值转为字符串（如 "query"）
            predictions.append(predicted)
            ground_truth.append(case.expected_intent)
            # 保存详细结果，便于分析哪些用例预测错误
            case_details.append({
                "message":    case.message,
                "expected":   case.expected_intent,
                "predicted":  predicted,
                "confidence": result.confidence,  # 识别置信度，低置信度的预测更可能出错
                "reasoning":  result.reasoning,   # 模型的推理过程，有助于理解错误原因
            })

        # ── 计算 Accuracy ──────────────────────────────────────────────────────
        # 用 zip 同时遍历预测和真实标签，sum() 统计预测正确的数量
        correct  = sum(p == g for p, g in zip(predictions, ground_truth))
        accuracy = correct / len(predictions) if predictions else 0.0

        # ── 计算每类 F1 ────────────────────────────────────────────────────────
        # 取预测和真实标签的并集作为所有类别（排序保证结果确定性）
        labels = sorted(set(ground_truth + predictions))
        per_class: Dict[str, Dict[str, float]] = {}

        for label in labels:
            # TP（真正例）：正确预测为该类别的样本数
            tp = sum(p == label and g == label for p, g in zip(predictions, ground_truth))
            # FP（假正例）：错误地预测为该类别（实际不是该类别）的样本数
            fp = sum(p == label and g != label for p, g in zip(predictions, ground_truth))
            # FN（假负例）：实际是该类别但未被预测出来的样本数
            fn = sum(p != label and g == label for p, g in zip(predictions, ground_truth))

            # Precision（精确率）= TP / (TP + FP)
            # 含义：预测为该类别的样本中，有多少真的是该类别
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            # Recall（召回率）= TP / (TP + FN)
            # 含义：所有该类别的样本中，有多少被正确预测出来
            rec  = tp / (tp + fn) if (tp + fn) else 0.0
            # F1 = 2 * Precision * Recall / (Precision + Recall)
            # F1 是精确率和召回率的调和平均，综合衡量分类效果
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[label] = {"precision": prec, "recall": rec, "f1": f1}

        # Macro-F1：各类别 F1 的算术平均（对所有类别一视同仁）
        macro_f1 = statistics.mean(v["f1"] for v in per_class.values()) if per_class else 0.0

        return {
            "accuracy":   round(accuracy, 4),    # 保留 4 位小数
            "macro_f1":   round(macro_f1, 4),
            "per_class":  per_class,             # 每个类别的详细指标（用于定位哪个类别表现差）
            "total":      len(cases),
            "correct":    correct,
            "cases":      case_details,          # 每条用例的预测详情（用于错误分析）
        }


# ── 端到端评测器 ──────────────────────────────────────────────────────────────

class EndToEndEvaluator:
    """
    端到端 Agent 评测器，整合意图识别评测和对话质量评测。

    "端到端"的含义：
      不只测试某个单独模块，而是让 Orchestrator 真实地处理测试问题，
      评测整个 Agent 系统（意图识别 → 路由 → Agent 处理 → 响应生成）的综合表现。

    评测流程：
      1. 运行意图识别评测 → 得到 Accuracy / F1
      2. 运行对话质量评测 → 让 Agent 真实处理问题，LLM Judge 打分
      3. 回归检测 → 与历史基线对比，找出退化的指标
      4. 生成建议 → 基于评分生成可操作的优化建议
      5. 保存基线 → 将本次评测结果保存为下次对比的基准

    基线文件（baseline）的作用：
      防止代码改动无意中导致 Agent 性能退化（回归问题）。
      每次评测后自动更新基线，如果指标下降超过 5% 则报告回归。
    """

    # 质量及格线：综合评分低于此值则判定为不通过
    # 0.75 是一个较严格的标准，确保 Agent 回答的整体质量
    PASS_THRESHOLD = 0.75

    def __init__(
        self,
        orchestrator,
        recognizer: IntentRecognizer,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        baseline_path: Optional[str] = None,
    ):
        """
        初始化评测器，创建 LLM Judge 所需的 Anthropic 客户端。

        参数：
          orchestrator   - Agent 编排器（EndToEnd 评测时用来处理测试问题）
          recognizer     - 意图识别器（意图评测时使用）
          api_key        - Anthropic API 密钥
          base_url       - 可选的 API 代理地址（用于国内网络环境或私有部署）
          model          - LLM Judge 使用的模型（高质量模型评判更准确）
          baseline_path  - 基线文件路径（JSON），None 表示不保存/加载基线
        """
        # 构建 Anthropic 客户端的参数（base_url 为可选）
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)

        self._orchestrator     = orchestrator
        self._judge            = LLMJudge(client, model)          # LLM 评判器
        self._intent_evaluator = IntentEvaluator(recognizer)      # 意图识别评测器
        self._history:         List[EvalReport] = []              # 本次运行的历史报告（内存中）
        self._baseline_path = pathlib.Path(baseline_path) if baseline_path else None
        # 启动时加载历史基线文件（如果存在），用于第一次回归检测
        self._baseline: Optional[EvalReport] = self._load_baseline()

    async def run(
        self,
        intent_cases:    Optional[List[IntentTestCase]] = None,
        dialog_cases:    Optional[List[Dict[str, Any]]] = None,
    ) -> EvalReport:
        """
        运行完整的端到端评测，返回评测报告。

        参数：
          intent_cases  - 意图识别测试用例（可选），None 则跳过意图评测
          dialog_cases  - 对话质量测试用例（可选），None 则跳过对话评测
            格式支持两种：
              单轮: [{"question": "用户问题文本"}]
              多轮: [{"turns": ["第一轮问题", "第二轮问题", ...]}]

        返回：
          EvalReport 包含通过率、各维度平均分、回归情况、优化建议等完整信息
        """
        results: List[EvalResult] = []
        # 收集所有对话质量评测的分数，用于最终计算平均值
        all_scores: Dict[str, List[float]] = {
            "relevance": [], "accuracy": [], "completeness": [], "helpfulness": []
        }

        # 步骤 1：意图识别评测
        # 将意图评测结果包装为一个 EvalResult，与对话评测结果统一处理
        intent_metrics: Dict[str, Any] = {}
        if intent_cases:
            intent_metrics = await self._intent_evaluator.evaluate(intent_cases)
            # 以 PASS_THRESHOLD 为及格线，判断意图识别整体是否通过
            passed = intent_metrics["accuracy"] >= self.PASS_THRESHOLD
            results.append(EvalResult(
                test_id="intent_recognition",
                passed=passed,
                scores={"accuracy": intent_metrics["accuracy"], "macro_f1": intent_metrics["macro_f1"]},
                detail=f"准确率 {intent_metrics['accuracy']:.1%}，Macro-F1 {intent_metrics['macro_f1']:.3f}",
                metadata={
                    "total":   intent_metrics.get("total", 0),
                    "correct": intent_metrics.get("correct", 0),
                    "cases":   intent_metrics.get("cases", []),  # 每条用例的详细预测结果
                },
            ))

        # 步骤 2：对话质量评测
        # 每个对话用例可能包含多个轮次（多轮对话），每个轮次产生一个 EvalResult
        if dialog_cases:
            for i, case in enumerate(dialog_cases):
                # 评测单个对话用例（单轮或多轮），返回该用例所有轮次的结果
                case_results = await self._evaluate_dialog_case(case, i)
                results.extend(case_results)
                # 收集各维度分数，用于计算最终的平均分
                for r in case_results:
                    for k in all_scores:
                        if k in r.scores:
                            all_scores[k].append(r.scores[k])

        # 步骤 3：汇总各维度平均分
        avg_scores = {
            k: round(statistics.mean(v), 4) for k, v in all_scores.items() if v
        }
        # 将意图准确率也加入平均分字典，统一展示
        if intent_metrics:
            avg_scores["intent_accuracy"] = intent_metrics["accuracy"]

        # 计算整体通过率
        passed_count = sum(1 for r in results if r.passed)
        pass_rate    = passed_count / len(results) if results else 0.0

        # 步骤 4：回归检测 —— 与上次评测结果对比，找出退化的指标
        regressions = self._detect_regressions(avg_scores)

        # 步骤 5：生成优化建议 —— 基于当前评分给出具体的改进方向
        recommendations = self._recommendations(avg_scores, intent_metrics)

        # 构建完整的评测报告
        report = EvalReport(
            timestamp=datetime.now().isoformat(),
            total=len(results),
            passed=passed_count,
            pass_rate=round(pass_rate, 4),
            avg_scores=avg_scores,
            regressions=regressions,
            recommendations=recommendations,
            results=results,
        )
        # 保存到内存历史（用于后续调用时的回归检测）
        self._history.append(report)
        # 持久化为基线文件（供下次评测时比较）
        self._save_baseline(report)
        return report

    async def _evaluate_dialog_case(self, case: Dict[str, Any], case_idx: int) -> List[EvalResult]:
        """
        评测单个对话用例（支持单轮和多轮对话）。

        多轮对话的处理逻辑：
          - 维护一个 history 列表，记录已发生的对话
          - 每轮对话时，将历史对话传给 Orchestrator 作为上下文
          - LLM Judge 评判时也会看到历史对话，能评估上下文连贯性

        为什么要测多轮对话？
          分诊场景中，患者通常需要多轮交流才能说清楚病情。
          单轮评测无法发现 Agent 在"记住上文"、"追问澄清"等方面的不足。

        参数：
          case     - 单个对话用例（包含 turns 或 question）
          case_idx - 用例的序号（用于生成唯一的 test_id）

        返回：
          该用例所有轮次的 EvalResult 列表（单轮用例只有 1 个元素）
        """
        # 延迟导入避免循环依赖（agents 模块可能依赖 evaluator，所以不在顶层 import）
        from agents.agent_orchestrator import Request as OrcReq

        # 解析用例中的问题列表（支持单轮 question 和多轮 turns 两种格式）
        questions = self._dialog_turns(case)
        if not questions:
            return []  # 解析失败，返回空结果

        # 生成会话 ID 和用户 ID（用于 Orchestrator 维护对话状态）
        # 评测用的 ID 与真实用户 ID 隔离，避免污染生产数据
        conv_id = str(case.get("conv_id") or f"eval_{case_idx}")
        user_id = str(case.get("user_id") or "eval_user")
        history: List[Dict[str, str]] = []  # 对话历史（格式：[{"role": "...", "content": "..."}]）
        results: List[EvalResult] = []

        for turn_idx, question in enumerate(questions):
            # 将历史对话格式化为字符串，传给 Orchestrator 和 LLM Judge
            context = self._history_context(history)
            # 构建 Orchestrator 请求
            orch_req = OrcReq(
                message=question,
                user_id=user_id,
                conv_id=conv_id,
                context=context,
                # 只传最近 6 轮历史（3 问 3 答），避免过长的历史撑爆 context window
                history=history[-6:] if history else None,
            )
            # 让 Orchestrator 真实处理这条消息（会经过意图识别、路由、Agent 处理等完整流程）
            orch_result = await self._orchestrator.run(orch_req)
            actual_answer = orch_result.response

            # 调用 LLM Judge 评判 Agent 的回答质量
            scores = await self._judge.judge(question, actual_answer, context=context or None)
            passed = scores.overall >= self.PASS_THRESHOLD

            # 将这轮对话追加到历史，供下一轮使用
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": actual_answer})

            # 生成 test_id：单轮用 "dialog_N"，多轮用 "dialog_N_turn_M"
            test_id = f"dialog_{case_idx}" if len(questions) == 1 else f"dialog_{case_idx}_turn_{turn_idx}"
            results.append(EvalResult(
                test_id=test_id,
                passed=passed,
                scores={
                    "relevance":    scores.relevance,
                    "accuracy":     scores.accuracy,
                    "completeness": scores.completeness,
                    "helpfulness":  scores.helpfulness,
                    "overall":      scores.overall,
                },
                detail=f"Q: {question[:30]}... → 综合评分 {scores.overall:.3f}",
                metadata={
                    "question":     question,
                    "response":     actual_answer,
                    "agent_type":   orch_result.agent_type.value,
                    "intent":       orch_result.intent.value if orch_result.intent else None,
                    "turn":         turn_idx,
                    "conv_id":      conv_id,
                    "judge_failed": scores.judge_failed,   # 标记 Judge 是否正常工作
                    "judge_error":  scores.error,          # Judge 失败原因（用于调试）
                },
            ))

        return results

    @staticmethod
    def _dialog_turns(case: Dict[str, Any]) -> List[str]:
        """
        从用例字典中提取问题列表，统一处理单轮和多轮两种格式。

        支持两种格式：
          多轮: {"turns": ["问题1", "问题2", "问题3"]}
          单轮: {"question": "单个问题"}

        返回空列表表示用例格式不合法（既没有 turns 也没有 question）。
        """
        turns = case.get("turns")
        if isinstance(turns, list):
            # 过滤掉空字符串（防止 turns 中有空元素）
            return [str(t) for t in turns if str(t).strip()]
        question = case.get("question")
        return [str(question)] if question else []

    @staticmethod
    def _history_context(history: List[Dict[str, str]]) -> str:
        """
        将对话历史格式化为字符串，用于传给 Orchestrator 和 LLM Judge 作为上下文。

        只取最近 8 条消息（即最近 4 轮对话），原因：
          - 避免 context 过长，撑爆 Orchestrator 的 token 限制
          - 近期对话通常比远期更相关，截断影响不大

        格式示例：
          [评测多轮历史]
          user: 你好
          assistant: 您好，请问有什么可以帮您？
          user: 我想咨询一下转诊
        """
        if not history:
            return ""
        # 取最近 8 条消息，格式化为 "role: content" 字符串列表
        lines = [f"{m['role']}: {m['content']}" for m in history[-8:]]
        # 加上标识前缀，让 Orchestrator 知道这是评测上下文（而非真实用户历史）
        return "[评测多轮历史]\n" + "\n".join(lines)

    def _detect_regressions(self, current: Dict[str, float]) -> List[str]:
        """
        与上一次评测结果对比，找出退化超过 5% 的指标。

        比较逻辑：
          对每个指标计算相对变化量：delta = (当前值 - 历史值) / 历史值
          如果 delta < -0.05（即下降超过 5%），则判定为回归。

        为什么用相对变化量而非绝对变化量？
          不同指标的绝对值范围不同（准确率 0-1，延迟 0-5000ms），
          相对变化量能统一比较"下降了多少比例"，更公平。

        为什么阈值是 5%？
          太小（如 1%）会产生很多噪声报警（正常统计波动）。
          太大（如 20%）会漏掉真实的性能退化。
          5% 是经验值，平衡灵敏度和误报率。

        基准来源（优先级）：
          1. self._history[-1]：本次运行中上一次的评测报告（连续评测时使用）
          2. self._baseline：从文件加载的历史基线（首次评测时使用）
          3. None：没有基准，跳过回归检测（首次评测）
        """
        # 优先与当前运行历史中的上一次结果比较（self._history 是本次 run 过程中积累的）
        # 如果没有运行历史，再与文件基线比较
        prev_report = self._history[-1] if self._history else self._baseline
        if prev_report is None:
            return []  # 没有历史基线，无法做回归检测
        prev = prev_report.avg_scores
        regressions = []
        for metric, value in current.items():
            if metric in prev and prev[metric] > 0:
                # 计算相对变化量（负值表示下降）
                delta = (value - prev[metric]) / prev[metric]
                if delta < -0.05:  # 下降超过 5%，判定为回归
                    regressions.append(
                        f"{metric}: {prev[metric]:.3f} → {value:.3f} (退化 {abs(delta):.1%})"
                    )
        return regressions

    def _recommendations(
        self,
        scores: Dict[str, float],
        intent_metrics: Dict[str, Any],
    ) -> List[str]:
        """
        根据评测分数生成具体的优化建议。

        每条建议都对应一个具体的指标问题和可操作的改进方向。
        避免"请提高质量"这类空话，而是给出"增加 Few-shot 示例"这样的具体步骤。

        参数：
          scores         - 当前评测各维度的平均分
          intent_metrics - 意图评测的详细结果（用于判断是否需要意图相关建议）
        """
        recs = []
        # 意图准确率低 → 增加示例或补充训练数据
        if scores.get("intent_accuracy", 1.0) < 0.90:
            recs.append("意图识别准确率 < 90%：增加 Few-shot 示例，或对低 F1 的意图类别补充训练数据")
        # 相关性低 → 检查 Agent 是否跑题
        if scores.get("relevance", 1.0) < 0.75:
            recs.append("相关性偏低：检查 Agent system_prompt，确保 Agent 聚焦于用户问题")
        # 完整性低 → Agent 可能过早结束回答
        if scores.get("completeness", 1.0) < 0.75:
            recs.append("完整性偏低：Agent 可能过早结束回答，考虑在 prompt 中要求提供完整解决方案")
        # 有用性低 → 回答太抽象，缺少具体步骤
        if scores.get("helpfulness", 1.0) < 0.75:
            recs.append("有用性偏低：回答可能过于抽象，考虑要求 Agent 提供具体操作步骤")
        # 所有指标都达标时，给出正面反馈
        if not recs:
            recs.append("所有指标均达标，继续保持")
        return recs

    @property
    def history(self) -> List[EvalReport]:
        """返回本次运行中积累的评测历史报告列表（只读）。"""
        return self._history

    def _load_baseline(self) -> Optional[EvalReport]:
        """
        从 JSON 文件加载历史基线评测报告。

        失败处理（宽松策略）：
          如果基线文件不存在、损坏或格式不兼容，记录警告日志并返回 None，
          不会阻止评测运行（第一次评测时自然没有基线文件）。
        """
        if not self._baseline_path or not self._baseline_path.exists():
            return None  # 没有配置路径或文件不存在，正常情况
        try:
            data = json.loads(self._baseline_path.read_text(encoding="utf-8"))
            return self._report_from_dict(data)
        except Exception as ex:
            logger.warning(f"读取评测基线失败: {ex}")
            return None

    def _save_baseline(self, report: EvalReport) -> None:
        """
        将当前评测报告保存为基线文件，供下次评测时做回归对比。

        使用 ensure_ascii=False 确保中文字符直接存储为 UTF-8（而非转义为 \\uXXXX），
        使 JSON 文件可读性更好。
        indent=2 使 JSON 格式化输出，便于人工审查和版本控制（diff 更清晰）。

        mkdir(parents=True, exist_ok=True) 自动创建基线文件所在目录，
        避免因目录不存在导致写入失败。
        """
        if not self._baseline_path:
            return  # 没有配置基线路径，跳过保存
        try:
            # 确保基线文件的父目录存在
            self._baseline_path.parent.mkdir(parents=True, exist_ok=True)
            self._baseline_path.write_text(
                json.dumps(asdict(report), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # 更新内存中的基线引用，确保本次运行内的后续调用能看到最新基线
            self._baseline = report
        except Exception as ex:
            logger.warning(f"保存评测基线失败: {ex}")

    @staticmethod
    def _report_from_dict(data: Dict[str, Any]) -> EvalReport:
        """
        从 JSON 字典重建 EvalReport 对象（反序列化）。

        之所以不用 json.loads + dataclass 直接反序列化，是因为：
          1. dataclass 没有内置的 from_dict 方法
          2. 需要手动处理嵌套的 EvalResult 列表
          3. 需要类型转换（JSON 中数字可能是 int，而 dataclass 期望 float）
          4. 使用 data.get() + 默认值，确保兼容旧版基线文件格式
        """
        return EvalReport(
            timestamp=data.get("timestamp", ""),
            total=int(data.get("total", 0)),
            passed=int(data.get("passed", 0)),
            pass_rate=float(data.get("pass_rate", 0.0)),
            avg_scores=dict(data.get("avg_scores", {})),
            regressions=list(data.get("regressions", [])),
            recommendations=list(data.get("recommendations", [])),
            # 递归重建每个 EvalResult 对象
            results=[
                EvalResult(
                    test_id=r.get("test_id", ""),
                    passed=bool(r.get("passed", False)),
                    scores=dict(r.get("scores", {})),
                    detail=r.get("detail", ""),
                    metadata=dict(r.get("metadata", {})),
                )
                for r in data.get("results", [])
            ],
        )


# ── 内置测试用例（开箱即用）──────────────────────────────────────────────────

# 意图识别内置测试用例
# 覆盖 8 种核心意图，每种选取一个典型的表达方式
# 实际使用时可以根据业务场景扩充更多样例，特别是边界情况和模糊表达
DEFAULT_INTENT_CASES: List[IntentTestCase] = [
    IntentTestCase("我的检查报告什么时候能出来？",  "query"),      # 查询类：想了解信息
    IntentTestCase("帮我取消明天的预约",            "request"),    # 请求类：想执行操作
    IntentTestCase("你们医院服务太差了！",          "complaint"),  # 投诉类：表达不满
    IntentTestCase("我最近一直咳嗽还发烧",          "symptom"),    # 症状类：身体不适
    IntentTestCase("这次检查能用医保报销吗？",      "billing"),    # 医保类：费用问题
    IntentTestCase("我现在很难受，需要马上看医生！", "escalation"), # 升级类：要求紧急处理
    IntentTestCase("你好",                          "greeting"),   # 问候类：开场白
    IntentTestCase("帮我修改一下联系电话",          "account"),    # 档案类：档案管理操作
]

# 对话质量内置测试用例
# 涵盖常见分诊场景，包括一个多轮对话用例（转诊咨询流程）
# 多轮用例测试 Agent 能否在对话中保持上下文连贯性
DEFAULT_DIALOG_CASES: List[Dict[str, Any]] = [
    {"question": "我预约的内科号还没收到确认短信，是不是出问题了？"},   # 预约查询
    {"question": "我最近总是头晕、恶心，应该挂哪个科？"},            # 症状/科室咨询
    {"question": "这次的检查费用怎么比上次贵了 200 块？"},           # 费用异常咨询
    {"question": "帮我把就诊提醒的联系电话改成新号码"},              # 档案修改
    {"turns": ["你好，我想咨询一下转诊", "我现在在内科，想转到心内科", "转诊大概需要多久能办好？"]},  # 多轮转诊咨询
]
