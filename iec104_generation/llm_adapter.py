"""TrafficLLM → IEC104 结构化攻击事件的模型适配器。

设计要点
--------
1. **明确不把模型生成的十六进制 Payload 当作合法 IEC104 数据。**
   本适配器要求模型输出**结构化事件**，再经确定性编码器转成协议字节。
2. **两条生成路径并存，能力边界如实记录。**
   * :meth:`TrafficLLMAdapter.generate` —— 直接要求模型输出完整
     AttackScenario JSON（:data:`IEC104_GENERATION_PROMPT`）。
     **实测基座模型通过率 0/5** —— 会在 IP / 端口等数值字段上产生
     数字幻觉并无限循环。
   * :meth:`TrafficLLMAdapter.generate_event_plan` —— 要求模型输出
     **紧凑事件计划 DSL**（见 :mod:`iec104_generation.event_plan`），
     再由确定性层翻译成完整场景。**实测基座模型通过率 5/5**。
   两条路径都会记录**模型原始输出、推理耗时、生成 Token 数、失败原因**。
3. **Fixture 模式保留为独立测试入口。**
   Fixture 的 ``provenance`` 恒为 ``"fixture"``，与模型真实生成的
   ``"model"`` 严格区分，报告中不会混淆。

与 TrafficLLM 原生代码的复用关系
--------------------------------
* 复用 ``tutorials/generation.py::load_model()`` 的 prefix-tuning 权重
  加载逻辑（见
  :func:`iec104_generation.trafficllm_backend.load_prefix_tuning_weights`）。
* 复用 ChatGLM2 remote code 的 ``build_inputs()`` / ``generate()``
  推理路径（见
  :class:`iec104_generation.trafficllm_backend.ChatGLM2Backend`）。
* **不复用**其 Header/Payload 两段式十六进制输出路径。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from .event_plan import (
    EventPlanTranslator,
    PlanParseResult,
    build_event_plan_prompt,
    parse_event_plan,
)
from .event_plan_v2 import (
    EventPlanTranslatorV2,
    PlanParseResultV2,
    PlanTranslationV2,
    build_event_plan_v2_prompt,
    parse_event_plan_v2,
)
from .event_validator import ValidationResult, validate_scenario_dict
from .schema import AttackScenario


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

#: 指导模型输出 IEC104 结构化攻击事件的 Prompt。
#:
#: 设计原则：
#: * 明确给出 JSON Schema 的字段清单与语义；
#: * 给出 TypeID / COT 的合法取值，避免模型凭空编造；
#: * 要求**只输出 JSON**，不要解释文字；
#: * 强调「不要输出十六进制 Payload」——字节由确定性编码器生成。
IEC104_GENERATION_PROMPT = """你是一名 IEC 60870-5-104 协议专家与工业控制系统流量分析专家。
请根据下面的攻击场景描述，生成一条**结构化的 IEC104 攻击事件 JSON**。

严格要求：
1. 只输出一个 JSON 对象，不要输出任何解释文字、Markdown 代码块或注释。
2. 不要输出任何十六进制 Payload。IEC104 的协议字节由下游确定性编码器生成，
   你只负责给出协议字段的语义值。
3. 所有字段必须符合 IEC 60870-5-104 规范，字段含义如下：

顶层字段：
- name: 攻击场景名称（字符串）
- category: 只能是 "protocol_valid"（协议合法型攻击）或 "protocol_invalid"（协议异常型攻击）
- source_device / target_device: 源设备与目标设备名称
- source_ip / target_ip: 源与目标 IPv4 地址
- source_port / target_port: TCP 端口（IEC104 通常目标端口为 2404）
- duration_seconds: 攻击持续时间（秒，数字）
- description: 场景描述（字符串）
- provenance: 固定填 "model"
- events: 事件数组（至少 1 个）

每个 event 的字段：
- kind: "control"（I 帧，携带 ASDU）/ "supervisory"（S 帧）/ "control_function"（U 帧）
- direction: "control_to_monitor"（控制站→被控站）或 "monitor_to_control"（被控站→控制站）
- offset_seconds: 相对流起始的时间偏移（秒，>= 0，事件之间应单调不减）
- note: 该事件的中文说明
- kind="control" 时必须包含 asdu 对象：
  type_id: ASDU 类型标识（整数）
  cot: 传送原因（0..63）
  ca: 公共地址（0..65535）
  ioa: 信息对象地址（0..16777215）
  value: 业务数据值
  quality: 品质描述符（0..255）
  sq: 变量结构限定符的 SQ 位（true/false）
  num_objects: 对象个数（1..255）
  negated: 传送原因否定位（true/false）
  test: 传送原因试验位（true/false）
  originator: 发起者地址（0..255）
- kind="supervisory" 时必须包含 supervisory 对象：{"n_r": 0..32767}
- kind="control_function" 时必须包含 control_function 对象：
  {"function": 1|2|4|8|16|32, "test": false}
  其中 1=STARTDT act, 2=STARTDT con, 4=STOPDT act, 8=STOPDT con,
        16=TESTFR act, 32=TESTFR con

已支持的 TypeID 及其 value 的取值范围：
- 1  (M_SP_NA_1)  单点信息: value ∈ {0, 1}
- 3  (M_DP_NA_1)  双点信息: value ∈ {0, 1, 2, 3}
- 9  (M_ME_NA_1)  归一化测量值: value ∈ [-1.0, 1.0]
- 11 (M_ME_NB_1)  标度化测量值: value ∈ [-32768, 32767] 的整数
- 13 (M_ME_NC_1)  短浮点测量值: value 为浮点数
- 15 (M_IT_NA_1)  累计量: value ∈ [0, 4294967295] 的整数
- 45 (C_SC_NA_1)  单命令: value ∈ {0, 1}
- 46 (C_DC_NA_1)  双命令: value ∈ {0, 1, 2}
- 48 (C_SE_NA_1)  归一化设定值命令: value ∈ [-1.0, 1.0]
- 49 (C_SE_NB_1)  标度化设定值命令: value ∈ [-32768, 32767] 的整数
- 100(C_IC_NA_1)  总召唤命令: value 为 null，cot 通常取 20；
      quality 填召唤限定词 QOI（20=总召唤，21..36=第 1..16 组召唤）

常用传送原因 (cot)：
1=周期循环, 2=后台扫描, 3=自发, 4=初始化, 5=请求, 6=激活, 7=激活确认,
8=停用, 9=停用确认, 10=激活终止, 20=总召唤

状态要求：
- 携带 ASDU 的 I 帧（kind="control"）必须出现在 STARTDT con 之后。
- 一个完整的 IEC104 会话通常依次为：
  STARTDT act(control_to_monitor) -> STARTDT con(monitor_to_control)
  -> 总召唤 / 遥测数据 -> S 帧确认 -> STOPDT act -> STOPDT con

攻击场景描述：
{scenario_description}

请输出符合上述要求的 JSON："""


# ---------------------------------------------------------------------------
# 模型后端协议
# ---------------------------------------------------------------------------


class ModelBackend(Protocol):
    """模型推理后端协议。

    实现者只需提供 ``generate(prompt) -> str``，返回模型的原始文本输出。

    可选地提供 ``last_record`` 属性（:class:`InferenceRecord` 风格对象），
    适配器会自动读取其中的耗时与 Token 数。
    """

    def generate(self, prompt: str) -> str:
        """给定 Prompt，返回模型原始输出文本。"""
        ...  # pragma: no cover - 协议声明


@dataclass
class JsonExtraction:
    """从模型原始输出中提取 JSON 的结果。"""

    #: 提取到的 JSON 字典（失败时为 None）。
    data: Optional[Dict[str, Any]] = None
    #: 是否成功。
    ok: bool = False
    #: 失败原因。
    error: str = ""
    #: 提取过程中使用的清洗步骤说明。
    cleaning_steps: List[str] = field(default_factory=list)


class JsonExtractor:
    """把模型输出解析为 JSON 字典。

    处理常见的模型输出噪声：
    * Markdown 代码块包裹（```json ... ```）
    * 前后缀解释文字
    * 单引号代替双引号
    * 尾随逗号

    .. note::
       这里**没有**用大量正则去「抢救」模型输出。
       清洗步骤只覆盖上述 4 类最常见的包装噪声，
       任何实质性的字段错误都会如实返回失败原因，
       由语义校验器定位到具体字段。
    """

    @staticmethod
    def extract(raw: str) -> JsonExtraction:
        """从原始文本提取 JSON。"""
        steps: List[str] = []
        if not raw or not raw.strip():
            return JsonExtraction(ok=False, error="模型输出为空")

        text = raw.strip()

        # 1. 去掉 Markdown 代码块
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1).strip()
            steps.append("移除 Markdown 代码块包裹")

        # 2. 截取最外层 {...}
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return JsonExtraction(
                ok=False, error="输出中没有找到 JSON 对象", cleaning_steps=steps
            )
        if start != 0 or end != len(text) - 1:
            text = text[start : end + 1]
            steps.append("截取最外层 JSON 对象")

        # 3. 尝试直接解析
        try:
            data = json.loads(text)
            steps.append("直接 JSON 解析成功")
            return JsonExtraction(data=data, ok=True, cleaning_steps=steps)
        except json.JSONDecodeError as first_error:
            first_msg = str(first_error)

        # 4. 单引号 -> 双引号
        try:
            data = json.loads(text.replace("'", '"'))
            steps.append("单引号转双引号后解析成功")
            return JsonExtraction(data=data, ok=True, cleaning_steps=steps)
        except json.JSONDecodeError:
            pass

        # 5. 去掉尾随逗号
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            data = json.loads(cleaned)
            steps.append("移除尾随逗号后解析成功")
            return JsonExtraction(data=data, ok=True, cleaning_steps=steps)
        except json.JSONDecodeError:
            pass

        return JsonExtraction(
            ok=False,
            error=f"JSON 解析失败: {first_msg}",
            cleaning_steps=steps,
        )


# ---------------------------------------------------------------------------
# 适配器
# ---------------------------------------------------------------------------


@dataclass
class GenerationOutcome:
    """一次生成的结果。"""

    #: 生成的场景（成功时）。
    scenario: Optional[AttackScenario] = None
    #: 校验结果。
    validation: Optional[ValidationResult] = None
    #: 模型原始输出。
    raw_output: str = ""
    #: 使用的 Prompt。
    prompt: str = ""
    #: 失败原因。
    error: str = ""
    #: 数据来源：``"model"`` / ``"fixture"``。
    provenance: str = "model"
    #: 生成路径：``"json"`` / ``"event_plan"`` / ``"fixture"``。
    mode: str = "json"
    #: 推理耗时（秒）。仅当后端提供记录时有值。
    latency_seconds: Optional[float] = None
    #: 生成的 Token 数。
    generated_tokens: Optional[int] = None
    #: Prompt 的 Token 数。
    prompt_tokens: Optional[int] = None
    #: 事件计划解析结果（``mode == "event_plan"`` 时有效）。
    plan_parse: Optional[PlanParseResult] = None
    #: 事件计划翻译结果（``mode == "event_plan"`` 时有效）。
    #:
    #: .. note::
    #:    该字段是本轮 V2 评测新增的**只读**附加信息，
    #:    用于记录规则层补齐了哪些会话骨架（``scaffold_completions``）、
    #:    扩展了多少数据事件（``rule_expanded_events``）。
    #:    不改变既有行为。
    plan_translation: Optional[Any] = None
    #: **DSL V2** 事件计划解析结果（``mode == "event_plan_v2"`` 时有效）。
    plan_parse_v2: Optional[PlanParseResultV2] = None
    #: **DSL V2** 事件计划翻译结果（``mode == "event_plan_v2"`` 时有效）。
    #:
    #: .. note::
    #:    该字段携带**完整 provenance**（模型给出的字段、规则回退的字段、
    #:    规则扩展的事件数），用于区分「模型做对的」与「规则补对的」。
    plan_translation_v2: Optional[PlanTranslationV2] = None
    #: 模型直接给出的 IOA（``mode == "event_plan"`` 时有效）。
    model_provided_ioas: List[int] = field(default_factory=list)
    #: 模型直接给出的数值。
    model_provided_values: List[float] = field(default_factory=list)
    #: 确定性层补全的字段数。
    deterministic_fields: int = 0
    #: JSON 提取的清洗步骤（``mode == "json"`` 时有效）。
    cleaning_steps: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """是否成功生成且通过校验。"""
        return (
            self.scenario is not None
            and self.validation is not None
            and self.validation.ok
        )

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "ok": self.ok,
            "provenance": self.provenance,
            "mode": self.mode,
            "error": self.error,
            "raw_output": self.raw_output,
            "prompt": self.prompt,
            "latency_seconds": self.latency_seconds,
            "generated_tokens": self.generated_tokens,
            "prompt_tokens": self.prompt_tokens,
            "cleaning_steps": self.cleaning_steps,
            "plan_parse": self.plan_parse.to_dict() if self.plan_parse else None,
            "plan_translation": (
                self.plan_translation.to_dict() if self.plan_translation else None
            ),
            "plan_parse_v2": (
                self.plan_parse_v2.to_dict() if self.plan_parse_v2 else None
            ),
            "plan_translation_v2": (
                self.plan_translation_v2.to_dict() if self.plan_translation_v2 else None
            ),
            "model_provided_ioas": self.model_provided_ioas,
            "model_provided_values": self.model_provided_values,
            "deterministic_fields": self.deterministic_fields,
            "validation": self.validation.to_dict() if self.validation else None,
            "scenario": self.scenario.to_dict() if self.scenario else None,
        }


class TrafficLLMAdapter:
    """TrafficLLM → IEC104 结构化事件的适配器。

    Args:
        backend: 模型推理后端；为 None 时只能使用 Fixture 模式。
        extractor: JSON 提取器。
        translator: 事件计划 → 场景的确定性翻译器。
    """

    def __init__(
        self,
        backend: Optional[ModelBackend] = None,
        extractor: Optional[JsonExtractor] = None,
        translator: Optional[EventPlanTranslator] = None,
    ) -> None:
        """初始化适配器。"""
        self.backend = backend
        self.extractor = extractor or JsonExtractor()
        self.translator = translator or EventPlanTranslator()

    # -- Prompt ---------------------------------------------------------

    def build_prompt(self, scenario_description: str) -> str:
        """构造「完整 JSON」Prompt。"""
        return IEC104_GENERATION_PROMPT.replace(
            "{scenario_description}", scenario_description
        )

    def build_event_plan_prompt(
        self, scenario_description: str, parameters: Optional[str] = None
    ) -> str:
        """构造「事件计划 DSL」Prompt。"""
        return build_event_plan_prompt(scenario_description, parameters)

    # -- 后端记录 -------------------------------------------------------

    def _read_backend_record(self, backend: ModelBackend) -> Dict[str, Any]:
        """读取后端的推理记录（如果提供）。

        后端可选地暴露 ``last_record``，其字段名为
        ``latency_seconds`` / ``generated_tokens`` / ``prompt_tokens``。
        """
        record = getattr(backend, "last_record", None)
        if record is None:
            return {}
        result: Dict[str, Any] = {}
        latency = getattr(record, "latency_seconds", None)
        if latency is not None:
            result["latency_seconds"] = float(latency)
        gen_tokens = getattr(record, "generated_tokens", None)
        if gen_tokens is not None:
            result["generated_tokens"] = int(gen_tokens)
        prompt_tokens = getattr(record, "prompt_tokens", None)
        if prompt_tokens is not None:
            result["prompt_tokens"] = int(prompt_tokens)
        return result

    # -- 生成：完整 JSON -------------------------------------------------

    def generate(self, scenario_description: str) -> GenerationOutcome:
        """用模型生成结构化攻击事件（完整 JSON 路径）。

        流程：Prompt → 模型输出 → JSON 提取 → Schema+语义校验 → 场景对象。

        Raises:
            RuntimeError: 未配置模型后端时调用本方法。
        """
        if self.backend is None:
            raise RuntimeError(
                "未配置模型后端（backend=None）。"
                "请使用 ChatGLM2Backend（iec104_generation.trafficllm_backend）"
                "或 Fixture 模式（from_fixture）验证下游流程。"
            )

        prompt = self.build_prompt(scenario_description)
        raw = self.backend.generate(prompt)
        metrics = self._read_backend_record(self.backend)

        extracted = self.extractor.extract(raw)
        if not extracted.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                error=f"JSON 提取失败: {extracted.error}",
                provenance="model",
                mode="json",
                cleaning_steps=extracted.cleaning_steps,
                **metrics,
            )

        validation = validate_scenario_dict(extracted.data)
        if not validation.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                validation=validation,
                error="Schema/语义校验未通过",
                provenance="model",
                mode="json",
                cleaning_steps=extracted.cleaning_steps,
                **metrics,
            )

        scenario = AttackScenario.from_dict(extracted.data)
        # 强制标记为模型生成，杜绝与 Fixture 混淆
        scenario.provenance = "model"
        return GenerationOutcome(
            scenario=scenario,
            validation=validation,
            raw_output=raw,
            prompt=prompt,
            provenance="model",
            mode="json",
            cleaning_steps=extracted.cleaning_steps,
            **metrics,
        )

    # -- 生成：事件计划 --------------------------------------------------

    def generate_event_plan(
        self,
        scenario_description: str,
        name: str = "TrafficLLM 生成的 IEC104 攻击场景",
        source_device: str = "RTU-01",
        target_device: str = "SCADA-MASTER-01",
        source_ip: str = "192.168.10.20",
        target_ip: str = "192.168.10.10",
        source_port: int = 45001,
        target_port: int = 2404,
        description: str = "",
        parameters: Optional[str] = None,
        originator: int = 0,
    ) -> GenerationOutcome:
        """用模型生成**事件计划**，再由确定性层翻译成完整场景。

        这是**实测通过率更高**的路径（基座模型 5/5，而完整 JSON 0/5）。

        模型负责：动作 + 方向 + IOA + 数值。
        确定性层负责：TypeID / COT / CA / 序号 / 时序 / 会话骨架 / 发起者地址。

        Args:
            scenario_description: 攻击场景描述。
            name: 场景名。
            source_device: 源设备。
            target_device: 目标设备。
            source_ip: 源 IP。
            target_ip: 目标 IP。
            source_port: 源端口。
            target_port: 目标端口。
            description: 场景描述（写入场景对象）。
            parameters: 可选的显式参数清单（如 ``"IOA=100, VALUE=230.5"``）。
            originator: 发起者地址 (OA)；默认 0（合法主站）。
                **未授权控制场景**应传入越权主体标识。

        Raises:
            RuntimeError: 未配置模型后端时调用本方法。
        """
        if self.backend is None:
            raise RuntimeError(
                "未配置模型后端（backend=None）。"
                "请使用 ChatGLM2Backend 或 Fixture 模式验证下游流程。"
            )

        prompt = self.build_event_plan_prompt(scenario_description, parameters)
        raw = self.backend.generate(prompt)
        metrics = self._read_backend_record(self.backend)

        parse_result = parse_event_plan(raw)
        if not parse_result.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                error=f"事件计划解析失败: {parse_result.error}",
                provenance="model",
                mode="event_plan",
                plan_parse=parse_result,
                **metrics,
            )

        translation = self.translator.translate_plan(
            parse_result.events,
            name=name,
            source_device=source_device,
            target_device=target_device,
            source_ip=source_ip,
            target_ip=target_ip,
            source_port=source_port,
            target_port=target_port,
            description=description or scenario_description,
            originator=originator,
        )
        if not translation.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                error=f"事件计划翻译失败: {translation.error}",
                provenance="model",
                mode="event_plan",
                plan_parse=parse_result,
                **metrics,
            )

        scenario = translation.scenario
        assert scenario is not None
        validation = validate_scenario_dict(scenario.to_dict())
        return GenerationOutcome(
            scenario=scenario,
            validation=validation,
            raw_output=raw,
            prompt=prompt,
            error="" if validation.ok else "Schema/语义校验未通过",
            provenance="model",
            mode="event_plan",
            plan_parse=parse_result,
            plan_translation=translation,
            model_provided_ioas=translation.model_provided_ioas,
            model_provided_values=translation.model_provided_values,
            deterministic_fields=translation.deterministic_fields,
            **metrics,
        )

    # -- 生成：事件计划 V2 ----------------------------------------------

    def build_event_plan_v2_prompt(
        self,
        attack_type: str,
        input_lines: List[str],
        expected_line_count: Optional[int] = None,
    ) -> str:
        """构造「事件计划 DSL V2」Prompt。

        Args:
            attack_type: 攻击类型。
            input_lines: 结构化输入块（逐行）。
            expected_line_count: 期望输出的事件行数。

        Returns:
            完整 Prompt。
        """
        return build_event_plan_v2_prompt(
            attack_type,
            input_lines,
            expected_line_count=expected_line_count,
        )

    def generate_event_plan_v2(
        self,
        attack_type: str,
        input_lines: List[str],
        name: str = "TrafficLLM 生成的 IEC104 攻击场景",
        expected_line_count: Optional[int] = None,
        source_device: str = "RTU-01",
        target_device: str = "SCADA-MASTER-01",
        source_ip: str = "192.168.10.20",
        target_ip: str = "192.168.10.10",
        source_port: int = 45001,
        target_port: int = 2404,
        description: str = "",
        variant: str = "",
        translator: Optional[EventPlanTranslatorV2] = None,
    ) -> GenerationOutcome:
        """用模型生成 **DSL V2 事件计划**，再由确定性层翻译成完整场景。

        与 V1 路径（:meth:`generate_event_plan`）的差异：

        * **模型只输出数据事件** —— 会话骨架 100% 由规则生成；
        * 支持 ``TARGET_VALUE`` / ``ORIGINAL_VALUE`` / ``REC_ID`` /
          ``ROUNDS`` / ``GAP_MS`` / ``EVENT_COUNT`` / ``DURATION_MS`` /
          ``ORIGINATOR`` / ``CONTROL_OP`` 等 V2 键；
        * **完整 provenance** —— 模型给出的字段、规则回退的字段、
          规则扩展的事件分别计数。

        Args:
            attack_type: 攻击类型。
            input_lines: 结构化输入块（逐行）。
            name: 场景名。
            expected_line_count: 期望输出的事件行数（会写进 Prompt）。
            source_device: 源设备。
            target_device: 目标设备。
            source_ip: 源 IP。
            target_ip: 目标 IP。
            source_port: 源端口。
            target_port: 目标端口。
            description: 场景描述。
            variant: 攻击变体（用于计算模型字段完整率）。
            translator: 确定性翻译器；``None`` 时用默认配置。

        Raises:
            RuntimeError: 未配置模型后端时调用本方法。
        """
        if self.backend is None:
            raise RuntimeError(
                "未配置模型后端（backend=None）。"
                "请使用 ChatGLM2Backend（iec104_generation.trafficllm_backend）"
                "或 Fixture 模式（from_fixture）验证下游流程。"
            )

        prompt = self.build_event_plan_v2_prompt(
            attack_type, input_lines, expected_line_count=expected_line_count
        )
        raw = self.backend.generate(prompt)
        metrics = self._read_backend_record(self.backend)

        parse_result = parse_event_plan_v2(raw)
        if not parse_result.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                error=f"事件计划 V2 解析失败: {parse_result.error}",
                provenance="model",
                mode="event_plan_v2",
                plan_parse_v2=parse_result,
                **metrics,
            )

        engine = translator or EventPlanTranslatorV2()
        translation = engine.translate_plan(
            parse_result.events,
            name=name,
            attack_type=attack_type,
            variant=variant,
            source_device=source_device,
            target_device=target_device,
            source_ip=source_ip,
            target_ip=target_ip,
            source_port=source_port,
            target_port=target_port,
            description=description,
        )
        if not translation.ok:
            return GenerationOutcome(
                raw_output=raw,
                prompt=prompt,
                error=f"事件计划 V2 翻译失败: {translation.error}",
                provenance="model",
                mode="event_plan_v2",
                plan_parse_v2=parse_result,
                **metrics,
            )

        scenario = translation.scenario
        assert scenario is not None
        validation = validate_scenario_dict(scenario.to_dict())
        return GenerationOutcome(
            scenario=scenario,
            validation=validation,
            raw_output=raw,
            prompt=prompt,
            error="" if validation.ok else "Schema/语义校验未通过",
            provenance="model",
            mode="event_plan_v2",
            plan_parse_v2=parse_result,
            plan_translation_v2=translation,
            model_provided_ioas=translation.model_provided_ioas,
            model_provided_values=translation.model_provided_values,
            deterministic_fields=translation.deterministic_fields,
            **metrics,
        )

    # -- Fixture --------------------------------------------------------

    def from_fixture(self, fixture_path: Path) -> GenerationOutcome:
        """从测试 Fixture 加载场景。

        Fixture 是**人工编写的测试数据**，``provenance`` 恒为 ``"fixture"``，
        绝不冒充模型真实生成结果。
        """
        path = Path(fixture_path)
        with path.open("r", encoding="utf-8") as fin:
            data = json.load(fin)

        validation = validate_scenario_dict(data)
        if not validation.ok:
            return GenerationOutcome(
                validation=validation,
                error="Fixture 校验未通过",
                provenance="fixture",
                mode="fixture",
            )

        scenario = AttackScenario.from_dict(data)
        scenario.provenance = "fixture"
        return GenerationOutcome(
            scenario=scenario,
            validation=validation,
            raw_output=json.dumps(data, ensure_ascii=False),
            provenance="fixture",
            mode="fixture",
        )

    # -- 落盘 -----------------------------------------------------------

    def save(self, outcome: GenerationOutcome, path: Path) -> Path:
        """保存生成结果（场景 JSON + 校验报告）。"""
        if outcome.scenario is None:
            raise ValueError("没有可保存的场景（生成失败）")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        outcome.scenario.save(path)

        report_path = path.with_suffix(".validation.json")
        payload = outcome.to_dict()
        payload.pop("scenario", None)
        with report_path.open("w", encoding="utf-8") as fin:
            json.dump(payload, fin, ensure_ascii=False, indent=2)
            fin.write("\n")
        return path


# ---------------------------------------------------------------------------
# 兼容性别名
# ---------------------------------------------------------------------------


class EchoBackend:
    """回显后端：把 Prompt 原样当作模型输出。

    用于在没有 GPU / 权重的环境里验证**适配器的解析与校验链路**。
    它**不是**模型推理，输出会被 JSON 提取器拒绝（因为 Prompt 不是 JSON）。
    """

    def generate(self, prompt: str) -> str:
        """返回 Prompt 原文。"""
        return prompt


def __getattr__(name: str):
    """模块级 ``__getattr__``：惰性提供 ``TrafficLLMBackend``。

    真实后端实现位于 :mod:`iec104_generation.trafficllm_backend`
    （带 transformers 4.5x 兼容垫片与推理记录）。
    """
    if name == "TrafficLLMBackend":
        from .trafficllm_backend import ChatGLM2Backend

        return ChatGLM2Backend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
