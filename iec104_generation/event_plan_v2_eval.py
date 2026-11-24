"""DSL V2 的**独立评估模块** —— 模型贡献归属分析。

.. important::
   **本模块不修改任何既有评估口径。**

   它只做一件事：把 DSL V2 的一次生成结果拆解成
   「模型直接给的」「规则补的」「规则扩展的」三类，
   并据此计算**模型字段完整率**与**规则回退率**。

与 :mod:`iec104_generation.semantic_eval` 的分工：

* ``semantic_eval`` —— 评估**最终 Scenario / PCAP** 的行为是否达标
  （沿用冻结基线口径，不做任何修改）；
* 本模块 —— 评估**模型输出本身**的格式合法性与参数正确性，
  并给出参数来源归属。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .event_plan_v2 import (
    V2_ALL_KEYS,
    V2_FLOAT_KEYS,
    V2_INT_KEYS,
    V2_REQUIRED_KEYS,
    V2_STR_KEYS,
    EventPlanTranslatorV2,
    PlanEventV2,
    PlanParseResultV2,
    PlanTranslationV2,
)


# ---------------------------------------------------------------------------
# 单次生成的评估
# ---------------------------------------------------------------------------


@dataclass
class V2CaseEvaluation:
    """一次 DSL V2 生成的评估结果。"""

    #: 案例 ID。
    case_id: str = ""
    #: 攻击类型。
    attack_type: str = ""
    #: 攻击变体。
    variant: str = ""
    #: 模型原始输出。
    raw_output: str = ""
    #: 使用的 Prompt。
    prompt: str = ""
    #: 生成的 Token 数。
    generated_tokens: int = 0
    #: Prompt 的 Token 数。
    prompt_tokens: int = 0
    #: 推理耗时（秒）。
    latency_seconds: float = 0.0
    #: 停止原因：``eos`` / ``terminator`` / ``line_guard`` / ``max_new_tokens``。
    stop_reason: str = ""
    #: 是否触发 Token 上限。
    truncated: bool = False
    #: 是否检测到重复退化。
    repetition_detected: bool = False
    #: 重复退化的片段。
    repetition_fragment: str = ""
    #: DSL 格式是否**完全合法**（有事件、无被拒行、无噪声行）。
    format_valid: bool = False
    #: 合法事件行数。
    valid_event_lines: int = 0
    #: 被拒事件行数。
    rejected_event_lines: int = 0
    #: 噪声行数。
    noise_lines: int = 0
    #: 终止行数。
    terminator_lines: int = 0
    #: 终止行之后的内容行数。
    post_terminator_lines: int = 0
    #: 尾随噪声（事件行之后的散文）。
    trailing_noise: str = ""
    #: 每条被拒行的原因。
    rejection_reasons: List[str] = field(default_factory=list)
    #: 模型给出的 IOA 集合。
    got_ioas: List[int] = field(default_factory=list)
    #: 期望的 IOA 集合。
    expected_ioas: List[int] = field(default_factory=list)
    #: IOA 集合是否完全匹配。
    ioa_set_exact: bool = False
    #: 模型给出的数值。
    got_values: List[float] = field(default_factory=list)
    #: 期望的数值。
    expected_values: List[float] = field(default_factory=list)
    #: 数值是否全部正确。
    value_exact: bool = False
    #: 数值准确率对该案例**是否适用**（Replay 不适用）。
    value_applicable: bool = True
    #: 模型给出的关键字段（键名 → 是否给出）。
    key_fields: Dict[str, bool] = field(default_factory=dict)
    #: 关键字段是否完整。
    key_fields_complete: bool = True
    #: 模型是否给出了 ``TRANSFORM``（变换策略）。
    transform_provided: bool = False
    #: 模型给出的变换策略原文。
    transform_expression: str = ""
    #: **规则引擎**按模型策略求出的值（``None`` 表示未求值）。
    transform_evaluated_value: Optional[float] = None
    #: 规则求值结果是否与期望值一致（策略语义正确）。
    transform_semantic_ok: bool = False
    #: **用模型自己写的 ``TRANSFORM`` 表达式**求值得到的结果。
    #:
    #: .. important::
    #:    这个字段与 :attr:`transform_evaluated_value` **不同** ——
    #:    后者可能用了 ``authoritative_values`` 里的权威策略文本
    #:    （模型抄错策略时规则会替换它）。
    #:
    #:    **模型语义贡献必须以本字段为准** ——
    #:    只有模型自己写的表达式求值正确，才说明模型真正理解了攻击语义。
    transform_model_expr_value: Optional[float] = None
    #: 模型自己写的 ``TRANSFORM`` 表达式求值后是否与期望值一致。
    transform_model_expr_semantic_ok: bool = False
    #: 规则求值用的策略原文（可能来自权威输入，而非模型输出）。
    transform_evaluated_expression: str = ""
    #: 模型直接生成的事件数。
    model_generated_events: int = 0
    #: 模型直接给出的关键参数数。
    model_provided_param_count: int = 0
    #: 规则扩展的事件数。
    rule_expanded_events: int = 0
    #: 规则补齐会话骨架的数量。
    scaffold_completions: int = 0
    #: 规则回退（模型未给出但属于模型职责）的字段。
    rule_fallback: Dict[str, List[Any]] = field(default_factory=dict)
    #: **无法翻译**的模型事件（缺少可用业务数值）。
    untranslatable_events: List[Dict[str, Any]] = field(default_factory=list)
    #: 模型给了但被规则按 ``TRANSFORM`` 覆盖的字段。
    model_value_overridden: List[Dict[str, Any]] = field(default_factory=list)
    #: 规则按模型策略求值得到的字段。
    rule_evaluated_fields: List[Dict[str, Any]] = field(default_factory=list)
    #: **模型字段级准确率明细**（键名 → 命中 / 应命中）。
    #:
    #: .. important::
    #:    这是**模型自身输出**的字段准确率，与规则求值无关。
    #:    用于统计「Replay 历史记录匹配率」「Replay 轮数准确率」
    #:    「Flood 频率 / 持续时间准确率」「Unauthorized 主体及控制参数准确率」。
    model_field_accuracy: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: **翻译是否成功**。
    translation_ok: bool = False
    #: 翻译错误。
    translation_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "case_id": self.case_id,
            "attack_type": self.attack_type,
            "variant": self.variant,
            "raw_output": self.raw_output,
            "prompt": self.prompt,
            "generated_tokens": self.generated_tokens,
            "prompt_tokens": self.prompt_tokens,
            "latency_seconds": round(self.latency_seconds, 4),
            "stop_reason": self.stop_reason,
            "truncated": self.truncated,
            "repetition_detected": self.repetition_detected,
            "repetition_fragment": self.repetition_fragment,
            "format_valid": self.format_valid,
            "valid_event_lines": self.valid_event_lines,
            "rejected_event_lines": self.rejected_event_lines,
            "noise_lines": self.noise_lines,
            "terminator_lines": self.terminator_lines,
            "post_terminator_lines": self.post_terminator_lines,
            "trailing_noise": self.trailing_noise,
            "rejection_reasons": self.rejection_reasons,
            "got_ioas": self.got_ioas,
            "expected_ioas": self.expected_ioas,
            "ioa_set_exact": self.ioa_set_exact,
            "got_values": self.got_values,
            "expected_values": self.expected_values,
            "value_exact": self.value_exact,
            "value_applicable": self.value_applicable,
            "key_fields": self.key_fields,
            "key_fields_complete": self.key_fields_complete,
            "transform_provided": self.transform_provided,
            "transform_expression": self.transform_expression,
            "transform_evaluated_value": self.transform_evaluated_value,
            "transform_semantic_ok": self.transform_semantic_ok,
            "transform_model_expr_value": self.transform_model_expr_value,
            "transform_model_expr_semantic_ok": self.transform_model_expr_semantic_ok,
            "transform_evaluated_expression": self.transform_evaluated_expression,
            "model_generated_events": self.model_generated_events,
            "model_provided_param_count": self.model_provided_param_count,
            "rule_expanded_events": self.rule_expanded_events,
            "scaffold_completions": self.scaffold_completions,
            "rule_fallback": self.rule_fallback,
            "untranslatable_events": self.untranslatable_events,
            "model_value_overridden": self.model_value_overridden,
            "rule_evaluated_fields": self.rule_evaluated_fields,
            "model_field_accuracy": self.model_field_accuracy,
            "translation_ok": self.translation_ok,
            "translation_error": self.translation_error,
        }


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def detect_repetition(
    text: str, min_period: int = 2, min_repeats: int = 8
) -> Optional[Dict[str, Any]]:
    """检测输出尾部的字符级重复退化。

    Args:
        text: 模型原始输出。
        min_period: 最小重复周期。
        min_repeats: 触发所需的重复次数。

    Returns:
        命中时返回 ``{"fragment", "repeats"}``，否则返回 ``None``。
    """
    if not text:
        return None
    tail = text[-300:]
    for period in range(min_period, min(24, max(2, len(tail) // 3))):
        chunk = tail[-period:]
        if not chunk.strip():
            continue
        repeats = 0
        index = len(tail)
        while index - period >= 0 and tail[index - period:index] == chunk:
            repeats += 1
            index -= period
        if repeats >= min_repeats:
            return {"fragment": chunk, "repeats": repeats}
    return None


def _collect_values(events: Sequence[PlanEventV2]) -> List[float]:
    """收集模型给出的业务数值。

    优先级：``TARGET_VALUE`` > ``VALUE``。

    .. note::
       **Replay 场景下模型不输出数值** —— 数值由确定性模块从历史记录读取。
       因此 Replay 的「数值准确率」按 ``not_applicable`` 统计，
       不计入分母。
    """
    values: List[float] = []
    for event in events:
        if event.target_value is not None:
            values.append(float(event.target_value))
        elif event.value is not None:
            values.append(float(event.value))
    return values


def _key_fields_for(
    attack_type: str, events: Sequence[PlanEventV2]
) -> Dict[str, bool]:
    """计算该攻击类型下模型给出的关键字段是否齐全。"""
    required = V2_REQUIRED_KEYS.get(attack_type, {}).get("base", ())
    provided: set = set()
    for event in events:
        provided.update(event.provided_keys())
    return {key: key in provided for key in required}


def _values_match(got: Any, expected: Any) -> bool:
    """比较模型给出的字段值与期望值。

    数值按浮点容差比较（与 :mod:`iec104_generation.semantic_eval` 的
    ``MATCH_FLOAT_TOLERANCE`` 口径一致），字符串与整数按精确匹配。

    Args:
        got: 模型给出的值。
        expected: 期望值。

    Returns:
        是否匹配。
    """
    if got is None or expected is None:
        return False
    if isinstance(expected, str) or isinstance(got, str):
        return str(got).strip() == str(expected).strip()
    try:
        g = float(got)
        e = float(expected)
    except (TypeError, ValueError):
        return got == expected
    return abs(g - e) <= max(1e-4, abs(e) * 1e-6)


def evaluate_model_field_accuracy(
    events: Sequence[PlanEventV2],
    expected_fields: Optional[Dict[str, Sequence[Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """评估**模型自身输出**的字段级准确率。

    .. important::
       **只统计模型直接给出的字段** —— 规则引擎补齐、覆盖、求值得到的
       结果一律不参与。这是「模型贡献」的唯一可信口径。

    对每个期望键：

    * ``provided`` —— 模型是否给出了该键；
    * ``matched`` —— 模型给出的值是否正确；
    * ``expected`` / ``got`` —— 期望值与模型实际给出的值；
    * ``missing`` —— 期望但模型没给（模型字段缺失）。

    Args:
        events: 解析出的模型事件。
        expected_fields: 期望字段表（键名 → 期望值列表）。

    Returns:
        键名 → 命中明细。
    """
    expected_fields = dict(expected_fields or {})
    if not expected_fields:
        return {}

    # 收集模型给出的键值（按事件顺序，保留重复）
    got_values: Dict[str, List[Any]] = {}
    for event in events:
        for key in event.provided_keys():
            field_name = (
                V2_FLOAT_KEYS.get(key)
                or V2_INT_KEYS.get(key)
                or V2_STR_KEYS.get(key)
            )
            if field_name is None:
                continue
            got_values.setdefault(key, []).append(getattr(event, field_name))

    result: Dict[str, Dict[str, Any]] = {}
    for key, expected_list in expected_fields.items():
        expected_list = list(expected_list or [])
        got_list = got_values.get(key, [])
        matched_count = 0
        mismatches: List[Dict[str, Any]] = []
        for index, expected in enumerate(expected_list):
            got = got_list[index] if index < len(got_list) else None
            if _values_match(got, expected):
                matched_count += 1
            else:
                mismatches.append({"index": index, "expected": expected, "got": got})
        result[key] = {
            "expected_count": len(expected_list),
            "provided_count": len(got_list),
            "matched_count": matched_count,
            "accuracy": (matched_count / len(expected_list)) if expected_list else None,
            "all_matched": bool(expected_list) and matched_count == len(expected_list),
            "missing": len(got_list) == 0 and bool(expected_list),
            "mismatches": mismatches,
        }
    return result


def evaluate_v2_case(
    case_id: str,
    attack_type: str,
    variant: str,
    raw_output: str,
    parse_result: PlanParseResultV2,
    translation: Optional[PlanTranslationV2] = None,
    expected_ioas: Optional[Sequence[int]] = None,
    expected_values: Optional[Sequence[float]] = None,
    prompt: str = "",
    generated_tokens: int = 0,
    prompt_tokens: int = 0,
    latency_seconds: float = 0.0,
    stop_reason: str = "",
    max_new_tokens: int = 200,
    authoritative_values: Optional[Dict[int, Dict[str, Any]]] = None,
    expected_fields: Optional[Dict[str, Sequence[Any]]] = None,
) -> V2CaseEvaluation:
    """评估一次 DSL V2 生成。

    Args:
        case_id: 案例 ID。
        attack_type: 攻击类型。
        variant: 攻击变体。
        raw_output: 模型原始输出。
        parse_result: 解析结果。
        translation: 翻译结果（可为 ``None``）。
        expected_ioas: 期望 IOA 集合。
        expected_values: 期望数值。
        prompt: 使用的 Prompt。
        generated_tokens: 生成 Token 数。
        prompt_tokens: Prompt Token 数。
        latency_seconds: 推理耗时。
        stop_reason: 停止原因。
        max_new_tokens: Token 上限（用于判定截断）。
        authoritative_values: **权威输入值表**（``ioa`` → ``{"original_value",
            "transform"}``）；用于评测 FDI 变换策略的语义正确性。
        expected_fields: **模型应当给出的逐字段期望值**
            （键名 → 期望值列表）；用于统计模型字段级准确率。

    Returns:
        评估结果。
    """
    events = parse_result.events
    repetition = detect_repetition(raw_output)
    authoritative_values = dict(authoritative_values or {})

    exp_ioas = list(expected_ioas or [])
    exp_values = [float(v) for v in (expected_values or [])]

    got_ioas = [e.ioa for e in events if e.ioa is not None]
    ioa_exact = bool(exp_ioas) and set(got_ioas) == set(exp_ioas)

    got_values = _collect_values(events)
    # Replay 场景模型**不负责**数值（数值由确定性模块从历史记录读取），
    # 因此数值准确率对 Replay **不适用**，不计入分母。
    value_applicable = attack_type != "replay"
    value_exact = False
    if value_applicable and exp_values and len(exp_values) == len(got_values):
        value_exact = all(
            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
            for a, b in zip(exp_values, got_values)
        )

    key_fields = _key_fields_for(attack_type, events)

    # ---- FDI 变换策略：三个**互不相同**的指标 ----
    #
    # .. important::
    #    1. ``TRANSFORM`` 给出率 —— 模型有没有表达策略；
    #    2. **模型自身表达式**的语义正确率 —— 用**模型写的** ``TRANSFORM``
    #       求值。这才是「模型理解了攻击语义」的证据。
    #    3. **规则求值**的语义正确率 —— 用**权威策略文本**求值，
    #       衡量「模型表达了策略 + 规则能正确求值」的合成结果。
    #
    # .. warning::
    #    实测（2026-11-01，50 案例配对对照）：
    #    指标 2 只有 **3/5**，而指标 3 是 **5/5**。
    #    差异来自模型**抄错了策略参数**
    #    （``原值加上 1000.0`` → ``原值加上 1000000.0``；
    #    ``原值除以 2 再加上 500`` → ``原值除以 2 加上 加上 50.65000000``）。
    #    **只报指标 3 会掩盖模型的真实短板** —— 因此两个都必须报。
    transform_provided = False
    transform_expression = ""
    transform_evaluated_value: Optional[float] = None
    transform_semantic_ok = False
    transform_model_expr_value: Optional[float] = None
    transform_model_expr_semantic_ok = False
    transform_evaluated_expression = ""
    if attack_type == "fdi" and variant == "transform_policy":
        for event in events:
            if event.transform:
                transform_provided = True
                transform_expression = event.transform
                model_original = event.original_value
                if model_original is None:
                    model_original = event.value
                auth = (
                    authoritative_values.get(event.ioa)
                    if event.ioa is not None
                    else None
                )

                # ---- 指标 2：模型**自己写的**表达式 ----
                #
                # 原值用**权威输入值**（原值属于「输入的搬运」，
                # 模型实测会抄错：120 → 10.000），
                # 但**策略表达式必须用模型自己的** —— 否则会掩盖模型
                # 抄错策略参数的错误。
                eval_original = (
                    float(auth.get("original_value"))
                    if auth and auth.get("original_value") is not None
                    else model_original
                )
                model_expr_value = EventPlanTranslatorV2.evaluate_transform(
                    event.transform, eval_original
                )
                transform_model_expr_value = model_expr_value
                if model_expr_value is not None and exp_values:
                    transform_model_expr_semantic_ok = (
                        abs(model_expr_value - exp_values[0])
                        <= max(1e-4, abs(exp_values[0]) * 1e-6)
                    )

                # ---- 指标 3：规则按**权威策略**求值 ----
                original = model_original
                transform_expr = event.transform
                if auth:
                    if auth.get("original_value") is not None:
                        original = float(auth["original_value"])
                    if auth.get("transform"):
                        transform_expr = str(auth["transform"])
                transform_evaluated_expression = transform_expr
                evaluated = EventPlanTranslatorV2.evaluate_transform(
                    transform_expr, original
                )
                if evaluated is not None:
                    transform_evaluated_value = evaluated
                    if exp_values:
                        transform_semantic_ok = (
                            abs(evaluated - exp_values[0])
                            <= max(1e-4, abs(exp_values[0]) * 1e-6)
                        )
                break

    # ---- 模型字段级准确率（只算模型自己给的字段） ----
    model_field_accuracy = evaluate_model_field_accuracy(
        events, expected_fields
    )

    evaluation = V2CaseEvaluation(
        case_id=case_id,
        attack_type=attack_type,
        variant=variant,
        raw_output=raw_output,
        prompt=prompt,
        generated_tokens=generated_tokens,
        prompt_tokens=prompt_tokens,
        latency_seconds=latency_seconds,
        stop_reason=stop_reason,
        truncated=generated_tokens >= max_new_tokens,
        repetition_detected=repetition is not None,
        repetition_fragment=(repetition or {}).get("fragment", ""),
        format_valid=(
            len(events) > 0
            and not parse_result.rejected_lines
            and not parse_result.noise_lines
        ),
        valid_event_lines=len(events),
        rejected_event_lines=len(parse_result.rejected_lines),
        noise_lines=len(parse_result.noise_lines),
        terminator_lines=len(parse_result.terminator_lines),
        post_terminator_lines=len(parse_result.post_terminator_lines),
        trailing_noise=parse_result.trailing_noise,
        rejection_reasons=list(parse_result.rejection_reasons),
        got_ioas=got_ioas,
        expected_ioas=exp_ioas,
        ioa_set_exact=ioa_exact,
        got_values=got_values,
        expected_values=exp_values,
        value_exact=value_exact,
        value_applicable=value_applicable,
        key_fields=key_fields,
        key_fields_complete=all(key_fields.values()) if key_fields else True,
        transform_provided=transform_provided,
        transform_expression=transform_expression,
        transform_evaluated_value=transform_evaluated_value,
        transform_semantic_ok=transform_semantic_ok,
        transform_model_expr_value=transform_model_expr_value,
        transform_model_expr_semantic_ok=transform_model_expr_semantic_ok,
        transform_evaluated_expression=transform_evaluated_expression,
        model_field_accuracy=model_field_accuracy,
    )

    if translation is not None:
        evaluation.translation_ok = translation.ok
        evaluation.translation_error = translation.error
        evaluation.model_generated_events = translation.model_generated_events
        evaluation.rule_expanded_events = translation.rule_expanded_events
        evaluation.scaffold_completions = len(translation.scaffold_completions)
        evaluation.rule_fallback = dict(translation.rule_fallback)
        evaluation.untranslatable_events = list(translation.untranslatable_events)
        evaluation.model_value_overridden = list(translation.model_value_overridden)
        evaluation.rule_evaluated_fields = list(translation.rule_evaluated_fields)
        evaluation.model_provided_param_count = sum(
            len(v) for v in translation.model_provided_params.values()
        )

    return evaluation


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


def _aggregate_field_accuracy(
    evaluations: Sequence[V2CaseEvaluation],
) -> Dict[str, Dict[str, Any]]:
    """把多个案例的**模型字段级准确率**聚合起来。

    Args:
        evaluations: 评估结果序列。

    Returns:
        键名 → ``{"expected_total", "matched_total", "accuracy",
        "cases_with_key", "cases_all_matched", "missing_cases"}``。
    """
    totals: Dict[str, Dict[str, Any]] = {}
    for evaluation in evaluations:
        for key, detail in (evaluation.model_field_accuracy or {}).items():
            entry = totals.setdefault(
                key,
                {
                    "expected_total": 0,
                    "matched_total": 0,
                    "cases_with_key": 0,
                    "cases_all_matched": 0,
                    "missing_cases": 0,
                },
            )
            entry["expected_total"] += int(detail.get("expected_count", 0) or 0)
            entry["matched_total"] += int(detail.get("matched_count", 0) or 0)
            entry["cases_with_key"] += 1
            if detail.get("all_matched"):
                entry["cases_all_matched"] += 1
            if detail.get("missing"):
                entry["missing_cases"] += 1
    for entry in totals.values():
        expected_total = entry["expected_total"]
        entry["accuracy"] = (
            entry["matched_total"] / expected_total if expected_total else None
        )
    return totals


def aggregate_v2_evaluations(
    evaluations: Sequence[V2CaseEvaluation],
) -> Dict[str, Any]:
    """把多次评估聚合成一份指标报告。

    指标口径与冻结基线保持一致（**不修改历史口径**），
    只做「模型输出」与「攻击行为」两层的拆分统计。

    Args:
        evaluations: 各案例的评估结果。

    Returns:
        聚合指标字典。
    """
    items = list(evaluations)
    n = len(items)
    if n == 0:
        return {"case_count": 0}

    event_lines = sum(
        e.valid_event_lines + e.rejected_event_lines for e in items
    )
    valid_lines = sum(e.valid_event_lines for e in items)
    rejected_lines = sum(e.rejected_event_lines for e in items)

    def _rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    fdi_explicit = [
        e for e in items
        if e.attack_type == "fdi" and e.variant == "explicit_target_value"
    ]
    fdi_transform = [
        e for e in items
        if e.attack_type == "fdi" and e.variant == "transform_policy"
    ]

    per_attack: Dict[str, Dict[str, Any]] = {}
    for attack_type in sorted({e.attack_type for e in items}):
        group = [e for e in items if e.attack_type == attack_type]
        value_group = [e for e in group if e.value_applicable]
        per_attack[attack_type] = {
            "count": len(group),
            "format_valid_rate": _rate(
                sum(1 for e in group if e.format_valid), len(group)
            ),
            "ioa_set_exact_rate": _rate(
                sum(1 for e in group if e.ioa_set_exact), len(group)
            ),
            "value_applicable_count": len(value_group),
            "value_accuracy": (
                _rate(sum(1 for e in value_group if e.value_exact), len(value_group))
                if value_group
                else None
            ),
            "key_fields_complete_rate": _rate(
                sum(1 for e in group if e.key_fields_complete), len(group)
            ),
            # **模型字段级准确率**（只算模型自己给的字段）
            "model_field_accuracy": _aggregate_field_accuracy(group),
        }

    fallback_cases = sum(1 for e in items if e.rule_fallback)
    fallback_fields = sum(
        len(v) for e in items for v in e.rule_fallback.values()
    )

    value_items = [e for e in items if e.value_applicable]

    return {
        "case_count": n,
        # --- 模型输出层 ---
        "format_valid_rate": _rate(
            sum(1 for e in items if e.format_valid), n
        ),
        "valid_line_ratio": _rate(valid_lines, event_lines),
        "rejected_line_ratio": _rate(rejected_lines, event_lines),
        "noise_lines_per_case": sum(e.noise_lines for e in items) / n,
        "truncation_rate": _rate(sum(1 for e in items if e.truncated), n),
        "repetition_rate": _rate(
            sum(1 for e in items if e.repetition_detected), n
        ),
        "ioa_set_exact_rate": _rate(
            sum(1 for e in items if e.ioa_set_exact), n
        ),
        "trailing_noise_rate": _rate(
            sum(1 for e in items if e.trailing_noise), n
        ),
        "value_applicable_count": len(value_items),
        "value_accuracy": _rate(
            sum(1 for e in value_items if e.value_exact), len(value_items)
        ),
        "fdi_explicit_value_accuracy": (
            _rate(sum(1 for e in fdi_explicit if e.value_exact), len(fdi_explicit))
            if fdi_explicit
            else None
        ),
        "fdi_transform_value_accuracy": (
            _rate(sum(1 for e in fdi_transform if e.value_exact), len(fdi_transform))
            if fdi_transform
            else None
        ),
        # --- FDI 变换策略：三个**互不相同**的指标 ---
        "fdi_transform_strategy_provided_rate": (
            _rate(
                sum(1 for e in fdi_transform if e.transform_provided),
                len(fdi_transform),
            )
            if fdi_transform
            else None
        ),
        # 规则按**权威策略文本**求值的语义正确率
        # （= 模型表达策略 + 规则正确求值的合成结果）。
        "fdi_transform_strategy_semantic_accuracy": (
            _rate(
                sum(1 for e in fdi_transform if e.transform_semantic_ok),
                len(fdi_transform),
            )
            if fdi_transform
            else None
        ),
        # **模型自己写的** ``TRANSFORM`` 表达式求值后的语义正确率
        # —— 这才是「模型真正理解了攻击语义」的指标。
        "fdi_transform_model_expr_semantic_accuracy": (
            _rate(
                sum(
                    1 for e in fdi_transform if e.transform_model_expr_semantic_ok
                ),
                len(fdi_transform),
            )
            if fdi_transform
            else None
        ),
        "key_fields_complete_rate": _rate(
            sum(1 for e in items if e.key_fields_complete), n
        ),
        # --- 模型贡献层 ---
        "model_generated_events_total": sum(
            e.model_generated_events for e in items
        ),
        "model_generated_events_per_case": sum(
            e.model_generated_events for e in items
        ) / n,
        "model_provided_params_total": sum(
            e.model_provided_param_count for e in items
        ),
        "model_provided_params_per_case": sum(
            e.model_provided_param_count for e in items
        ) / n,
        "rule_expanded_events_total": sum(e.rule_expanded_events for e in items),
        "scaffold_completions_total": sum(
            e.scaffold_completions for e in items
        ),
        "rule_fallback_cases": fallback_cases,
        "rule_fallback_case_rate": _rate(fallback_cases, n),
        "rule_fallback_fields_total": fallback_fields,
        "untranslatable_events_total": sum(
            len(e.untranslatable_events) for e in items
        ),
        "untranslatable_event_cases": sum(
            1 for e in items if e.untranslatable_events
        ),
        "model_value_overridden_total": sum(
            len(e.model_value_overridden) for e in items
        ),
        "rule_evaluated_fields_total": sum(
            len(e.rule_evaluated_fields) for e in items
        ),
        # --- 模型字段级准确率（全部案例汇总） ---
        "model_field_accuracy": _aggregate_field_accuracy(items),
        # --- 运行开销 ---
        "mean_prompt_tokens": sum(e.prompt_tokens for e in items) / n,
        "mean_generated_tokens": sum(e.generated_tokens for e in items) / n,
        "mean_latency_seconds": sum(e.latency_seconds for e in items) / n,
        "stop_reasons": {
            reason: sum(1 for e in items if e.stop_reason == reason)
            for reason in sorted({e.stop_reason for e in items})
        },
        "per_attack": per_attack,
    }
