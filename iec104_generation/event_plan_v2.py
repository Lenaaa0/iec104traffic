"""EventPlan DSL **V2** —— 攻击语义参数表达与生成稳定性升级。

.. important::
   **本模块是 V1（:mod:`iec104_generation.event_plan`）的并行 V2 实现。**

   * V1 的解析器 / Prompt / Translator **保持原样可用**，不破坏既有 258 项回归；
   * V2 提供**更严格的字段边界**、**更细粒度的参数语义**、**完整的 provenance**；
   * 上层通过 :func:`parse_event_plan_v2` / :class:`EventPlanTranslatorV2` 使用。

设计依据（全部来自真实 ChatGLM2-6B 基座模型的实测，详见
``docs/TRAFFICLLM_IEC104_EVENTPLAN_V2.md``）
------------------------------------------------------------

=====  ==================================================================
现象    根因与对策
=====  ==================================================================
字段粘连  ``IOA=10003 VALUE=0.82`` 被输出成 ``VALUE=10000.828``
        ⇒ **分隔符必须是单一字符且不与内容共用**。V2 用竖线 ``|``
        分隔「段」，段内用 ``=`` 分隔「键值」。两者字符集不相交，
        解析无需任何正则抢救。
粗体回声  ``**数据事件**`` 被当成一行输出
        ⇒ **Prompt 内禁止使用 Markdown 粗体**。
数值污染  few-shot 里的具体数值（50001…）被照抄
        ⇒ **few-shot 一律使用尖括号占位符**。
占位符照抄  去掉尖括号后模型原样输出 ``目标IOA``
        ⇒ **尖括号是「待替换」的语义信号，必须保留**。
散文幻觉  场景散文诱发模型复述与解释
        ⇒ **输入块用结构化键值**，散文仅作为可选的补充上下文。
重复退化  让模型输出完整会话骨架（START/ACK/STOP）时，
        200 Token 上限触发后出现字符循环
        ⇒ **模型只输出数据事件**，会话骨架 100% 由确定性层生成。
=====  ==================================================================

DSL V2 语法
-----------

::

    EVENT|<ACTION>|<DIRECTION>|<KEY>=<VALUE>|<KEY>=<VALUE>...

* 第 1 段固定为字面量 ``EVENT``；
* 第 2 段为动作：``MEASURE`` / ``COMMAND`` / ``INTERROGATE``；
* 第 3 段为方向：``IN``（被控站→控制站）/ ``OUT``（控制站→被控站）；
* 第 4 段起为 ``键=值``，键名取自 :data:`V2_KEY_SPECS`；
* 整行以换行结束，输出完毕后另起一行写 ``END``。

支持的键
--------

======================  =========  ====================================
键                      类型        语义
======================  =========  ====================================
``IOA``                 int         目标信息对象地址
``VALUE``               float       正常遥测值 / 控制值
``TARGET_VALUE``        float       FDI 篡改后的目标值
``ORIGINAL_VALUE``      float       FDI 原始值
``REC_ID``              str         Replay 引用的历史记录编号
``ROUNDS``              int         Replay 重放轮数
``GAP_MS``              int         Flood 帧间隔（毫秒）
``EVENT_COUNT``         int         Flood 发送次数
``DURATION_MS``         int         Flood 持续时间（毫秒）
``ORIGINATOR``          int         Unauthorized 发起者地址 (OA)
``CONTROL_OP``          str         控制操作类型（``SINGLE`` 等）
======================  =========  ====================================

职责边界
--------

**模型负责**：动作、方向、目标 IOA、目标业务数值、历史记录选择、
重放轮数、洪泛频率与持续时间、控制主体与控制数值。

**规则引擎负责**：Schema 校验、参数合法性、授权策略判断、历史 ASDU
读取、确定性事件扩展、IEC104 编码、会话骨架、PCAP 构造。

模型未给出某个**模型负责**的字段时，该字段记为
``rule_fallback``，**不计入模型准确率**，但允许继续生成 PCAP。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .constants import CotCause, TypeID, UFrameFunction
from .event_plan_v2_prompt import (
    EVENTPLAN_V2_PROMPT_VERSION,
    V2_ACTION_DIRECTION,
    V2_CORE_PROMPT_V21,
    V2_DUMMY_IOA,
    V2_DUMMY_SHOT,
    V2_EXTRA_RULES,
    V2_FINAL_NOTE_V21,
    V2_KEY_LIST_TEXT,
    V2_MULTI_NOTE_V21,
    V2_PH_TEMPLATE,
    build_event_plan_v21_prompt,
    build_v21_dummy_shot,
    build_v21_typed_spec,
)
from .schema import (
    AsduEvent,
    AttackCategory,
    AttackEvent,
    AttackScenario,
    ControlFunctionEvent,
    Direction,
    EventKind,
    SupervisoryEvent,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: DSL V2 的版本号。
EVENTPLAN_V2_VERSION = "eventplan-v2.0"

#: 协议终结标记（模型输出它表示「事件写完了」）。
V2_TERMINATOR = "END"

#: 合法动作。
V2_ACTIONS = ("MEASURE", "COMMAND", "INTERROGATE")

#: 合法方向。
V2_DIRECTIONS = ("IN", "OUT")

#: 协议方向映射。
V2_DIRECTION_MAP: Dict[str, Direction] = {
    "OUT": Direction.CONTROL_TO_MONITOR,
    "IN": Direction.MONITOR_TO_CONTROL,
}


#: 数值型键（浮点）。
V2_FLOAT_KEYS: Dict[str, str] = {
    "VALUE": "value",
    "TARGET_VALUE": "target_value",
    "ORIGINAL_VALUE": "original_value",
    # .. important::
    #    ``GAP_MS`` / ``DURATION_MS`` 是**浮点**毫秒 ——
    #    冻结基线里存在 ``2.5ms`` / ``7.5ms`` 这样的亚毫秒帧间隔。
    #    用整数会把 ``2.5`` 截成 ``2``（实测导致 ``flood_09`` /
    #    ``flood_10`` 的输入与 Ground Truth 不一致，模型照抄也判错）。
    "GAP_MS": "gap_ms",
    "DURATION_MS": "duration_ms",
}

#: 整数型键。
V2_INT_KEYS: Dict[str, str] = {
    "IOA": "ioa",
    "ROUNDS": "rounds",
    "EVENT_COUNT": "event_count",
    "ORIGINATOR": "originator",
}

#: 字符串型键。
V2_STR_KEYS: Dict[str, str] = {
    "REC_ID": "rec_id",
    "CONTROL_OP": "control_op",
    "TRANSFORM": "transform",
}

#: 全部合法键名。
V2_ALL_KEYS = tuple(V2_FLOAT_KEYS) + tuple(V2_INT_KEYS) + tuple(V2_STR_KEYS)

#: 各攻击类型下**模型必须给出**的关键字段（缺失即记 ``rule_fallback``）。
#:
#: .. important::
#:    FDI 的两种模式在**统计层**分开，但**必需键**相同
#:    （``IOA`` + ``TARGET_VALUE``）：
#:
#:    * ``explicit_target_value`` —— 模型必须准确抄回给定值；
#:    * ``transform_policy`` —— 模型**尝试**算出结果。
#:
#:    ``TRANSFORM`` 是**可选**键（见 :data:`V2_OPTIONAL_KEYS`）——
#:    模型给出它表示「它表达了变换策略」，规则层据此做确定性求值；
#:    不给它不算字段缺失。
V2_REQUIRED_KEYS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "normal": {"base": ("IOA", "VALUE")},
    "fdi": {
        "base": ("IOA", "TARGET_VALUE"),
        "explicit_target_value": ("IOA", "TARGET_VALUE"),
        "transform_policy": ("IOA", "TARGET_VALUE"),
    },
    "replay": {"base": ("IOA", "REC_ID", "ROUNDS")},
    "flood": {"base": ("IOA", "VALUE", "GAP_MS", "EVENT_COUNT", "DURATION_MS")},
    "unauthorized": {"base": ("IOA", "VALUE", "ORIGINATOR", "CONTROL_OP")},
}

#: **可选**键（模型给出即加分，不给**不算** ``rule_fallback``）。
#:
#: .. important::
#:    ``TRANSFORM`` 属于此类 —— 任务规范把 ``transform_strategy`` 定义为
#:    **可选**字段。它记录模型是否**表达了变换策略**，
#:    与「模型是否算对目标值」是两个独立的指标。
V2_OPTIONAL_KEYS: Tuple[str, ...] = ("TRANSFORM",)

#: 键类型说明（文档与 Prompt 用）。
V2_KEY_SPECS: Dict[str, str] = {
    "IOA": "int",
    "VALUE": "float",
    "TARGET_VALUE": "float",
    "ORIGINAL_VALUE": "float",
    "REC_ID": "str",
    "ROUNDS": "int",
    "GAP_MS": "int",
    "EVENT_COUNT": "int",
    "DURATION_MS": "int",
    "ORIGINATOR": "int",
    "CONTROL_OP": "str",
    "TRANSFORM": "str",
}

#: 数值正则（严格 fullmatch）。
_V2_FLOAT_RE = re.compile(r"-?\d+(?:\.\d+)?")
_V2_INT_RE = re.compile(r"\d+")

#: 中文策略词 → 简写操作的映射。
#:
#: .. important::
#:    这张表是**中文策略文本 → 简写 DSL** 的规范化依据，
#:    保证「模型用哪种写法表达同一个策略」不会影响求值结果。
_V2_TRANSFORM_CN_OPS: Dict[str, str] = {
    "乘以": "MUL",
    "乘": "MUL",
    "加上": "ADD",
    "加": "ADD",
    "减去": "SUB",
    "减": "SUB",
    "除以": "DIV",
    "除": "DIV",
    "取相反数": "NEG",
    "取负": "NEG",
}


def _normalize_transform_steps(
    transform: str,
) -> List[Tuple[str, Optional[float]]]:
    """把变换策略表达式规范化成 ``[(操作, 参数), ...]`` 序列。

    支持两种输入形态：

    * **简写式** —— ``MUL:2.5`` / ``NEG|MUL:10`` / ``MUL:2.5|ADD:100``；
    * **中文自然式** —— ``原值乘以 2.5`` / ``原值取相反数再乘以 10`` /
      ``原值除以 2 再加上 500``。

    中文式按「先出现先执行」的顺序解析，**与简写式求值一致**。

    Args:
        transform: 变换策略表达式。

    Returns:
        规范化后的操作序列；无法解析时返回空列表。
    """
    text = (transform or "").strip()
    if not text:
        return []

    # ---- 简写式 ----
    if ":" in text:
        steps: List[Tuple[str, Optional[float]]] = []
        for raw_step in text.split("|"):
            step = raw_step.strip()
            if not step:
                continue
            op, _, arg = step.partition(":")
            op = op.strip().upper()
            if op == "NEG":
                steps.append(("NEG", None))
                continue
            if op not in ("MUL", "ADD", "SUB", "DIV"):
                return []
            try:
                steps.append((op, float(arg.strip())))
            except ValueError:
                return []
        return steps

    # ---- 中文自然式 ----
    # 按「乘以 / 加上 / 减去 / 除以 / 取相反数」切分，保留顺序。
    # **必须用捕获组** —— 否则 re.split 会把分隔词本身丢掉。
    #
    # .. important::
    #    模型有时会把策略文本抄坏（实测：
    #    ``原值除以 2 加上 加上 50.65000000`` ——
    #    「加上」重复出现且参数被污染）。
    #
    #    这里对**连续重复的操作词**做归并（取**最后一个**操作词的参数），
    #    并且在某个操作词后**找不到数字**时，直接判定整条策略不可解析
    #    （返回空列表）—— **不猜、不修复**。
    pattern = re.compile(
        r"(取相反数|乘以|加上|减去|除以)"
    )
    pieces = pattern.split(text)
    if len(pieces) < 3:
        return []
    # pieces[0] 是前缀（原值描述），之后是 (词, 剩余文本) 交替。
    steps_cn: List[Tuple[str, Optional[float]]] = []
    for index in range(1, len(pieces), 2):
        word = pieces[index]
        op = _V2_TRANSFORM_CN_OPS.get(word)
        if op is None:
            return []
        if op == "NEG":
            steps_cn.append(("NEG", None))
            continue
        tail = pieces[index + 1] if index + 1 < len(pieces) else ""
        match = re.search(r"-?\d+(?:\.\d+)?", tail)
        if not match:
            return []
        value = float(match.group(0))
        # 连续重复的操作词：保留**最后一个**（模型把词重复了但参数是新的）
        if steps_cn and steps_cn[-1][0] == op:
            steps_cn[-1] = (op, value)
        else:
            steps_cn.append((op, value))
    return steps_cn

#: 扩展时轮内相邻事件的默认间隔（秒）。
self_interval_default = 0.01


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

#: DSL V2 的核心指令（**不使用任何 Markdown 粗体** —— 基座模型会回声 ``**…**``）。
V2_CORE_PROMPT = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出攻击事件行。

输出格式（严格遵守，一行一个事件）：
EVENT|动作|方向|键=值|键=值

第 1 段固定写 EVENT。
第 2 段写动作，只能是 MEASURE（遥测数据）或 COMMAND（控制命令）。
第 3 段写方向，只能是 IN（被控站到控制站，用于遥测）
或 OUT（控制站到被控站，用于控制命令）。
第 4 段起写若干个「键=值」，各个键值之间用竖线 | 分隔。

规则：
1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，
   也不要用代码块包裹。
2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   也不要在事件行前后加任何解释文字。
3. 每行至少 4 段，段与段之间用竖线 | 隔开，段内部不要再出现竖线。
4. 每一段都必须写成「键=值」的形式，键名（IOA、VALUE、REC_ID、ROUNDS、
   GAP_MS、EVENT_COUNT、DURATION_MS、ORIGINATOR、CONTROL_OP、TARGET_VALUE、
   ORIGINAL_VALUE）必须原样保留，不能只写值不写键名。
5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
6. 尖括号里的是占位说明（例如 <目标IOA>），必须替换成本次输入里的真实
   数值，绝对不能原样抄下尖括号里的文字。
7. 所有 IOA 和数值必须从输入中原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
8. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

#: 各攻击类型的「本次输出格式」段。
V2_TYPED_SPECS: Dict[str, str] = {
    "normal": """本次输出格式（输入里每个数据点对应输出一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>

只输出 IOA 和 VALUE 两个键。""",
    "fdi": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>

- TARGET_VALUE 填篡改后的目标数值。如果输入直接给了 TARGET_VALUE，就照抄；
  如果输入只给了 ORIGINAL_VALUE 和一个变换策略，TARGET_VALUE 填你按该策略
  算出的结果。
- ORIGINAL_VALUE 照抄输入里的原始值。
- 绝不能把原始值当成 TARGET_VALUE 输出。
- 不要输出 VALUE 键。""",
    "replay": """本次输出格式（输入里每条历史记录对应输出一行）：
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>

- 每一行照抄输入里对应那条历史记录的 IOA 和 REC_ID。
- ROUNDS 每行都填输入里的重放轮数。
- 不要输出 VALUE 键，重放的数值由确定性模块从历史记录读取。""",
    "flood": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>

- IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
    "unauthorized": """本次输出格式：
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE

- IOA 照抄输入里的目标 IOA。
- VALUE 照抄输入里的控制数值。
- ORIGINATOR 照抄输入里的发起者地址。
- CONTROL_OP 固定填 SINGLE。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
}

#: 多点 / 多记录提示。
V2_MULTI_NOTE = """
如果输入里有多个数据点或多条历史记录，请每个单独输出一行，顺序与输入一致。
"""

#: 收尾提示。
V2_FINAL_NOTE = """
现在直接输出 EVENT 行，第一行不要有任何其它文字。
"""

#: 占位符 few-shot（**示例中不含任何具体数值** —— 数值会被模型照抄）。
V2_PLACEHOLDER_FEWSHOT: Dict[str, str] = {
    "normal": """示例
场景: RTU 正常上报电压遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>
END

示例
场景: RTU 正常上报电流遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>
END
""",
    "fdi": """示例
场景: 攻击者把某个 IOA 的电压遥测从原始值篡改为目标值。
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>
END

示例
场景: 攻击者按某个变换策略篡改某个 IOA 的电流遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<按策略算出的结果>|ORIGINAL_VALUE=<原始数值>
END
""",
    "replay": """示例
场景: 从某条历史记录提取遥测并重放若干轮。
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>
END

示例
场景: 从另一条历史记录提取遥测并重放若干轮。
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>
END
""",
    "flood": """示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>
END

示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>
END
""",
    "unauthorized": """示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE
END

示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE
END
""",
}


def build_event_plan_v2_prompt(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    few_shot: Optional[str] = None,
    expected_line_count: Optional[int] = None,
    scene_note: Optional[str] = None,
) -> str:
    """构造 DSL V2 的 Prompt。

    Args:
        attack_type: 攻击类型（``normal`` / ``fdi`` / ``replay`` / ``flood`` /
            ``unauthorized``）。
        input_lines: **结构化输入块**的每一行（键值形式，不含散文）。
        few_shot: 可选的 few-shot 文本；``None`` 时按攻击类型取默认占位符示例。
        expected_line_count: 期望输出的事件行数；给出时会追加行数提示。
        scene_note: 可选的场景散文；**默认不给**（散文会诱发复述与幻觉）。

    Returns:
        完整 Prompt。

    .. note::
       **Prompt 内不出现任何 Markdown 粗体** —— 基座模型会把 ``**…**``
       原样回声成一行输出（实测证据见 V2 文档）。
    """
    body = V2_TYPED_SPECS.get(attack_type, V2_TYPED_SPECS["normal"])
    body = body + V2_MULTI_NOTE
    shots = few_shot
    if shots is None:
        shots = V2_PLACEHOLDER_FEWSHOT.get(
            attack_type, V2_PLACEHOLDER_FEWSHOT["normal"]
        )

    parts: List[str] = [V2_CORE_PROMPT, body, shots]
    parts.append("本次输入:\n" + "\n".join(input_lines))
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    if scene_note:
        parts.append(
            f"场景背景（仅供参考，参数以「本次输入」为准）: {scene_note}\n"
        )
    parts.append(V2_FINAL_NOTE)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 定稿版 Prompt（真实模型选型结论，见 event_plan_v2_prompt 模块）
# ---------------------------------------------------------------------------

#: 输入块里「一个事件」的分组前缀。
V2_EVENT_GROUP_PREFIXES = ("数据点", "历史记录")


def split_v2_input_groups(input_lines: Sequence[str]) -> List[List[str]]:
    """把结构化输入块拆成「每个事件一组」。

    ``数据点N:`` / ``历史记录N:`` 开头的行各自成组；
    其余行（``ROUNDS=`` / ``GAP_MS=`` 等全局参数）附加到**每一组**。

    .. important::
       **拆分组是 M2 调用粒度的基础** —— 基座模型在一次推理里写多行时，
       从第 2 行起必然退化（字段粘连 / 数字拼接）。

    Args:
        input_lines: 结构化输入块。

    Returns:
        分组后的输入块列表。
    """
    groups: List[List[str]] = []
    extras: List[str] = []
    for line in input_lines:
        if line.startswith(V2_EVENT_GROUP_PREFIXES):
            groups.append([line])
        else:
            extras.append(line)
    if not groups:
        return [list(input_lines)]
    return [group + extras for group in groups]


def build_event_plan_v2_prompt_v21(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    expected_line_count: Optional[int] = None,
    shot_count: Optional[int] = None,
    variant: str = "",
) -> str:
    """构造 DSL V2 **定稿版** Prompt。

    选型依据见 :mod:`iec104_generation.event_plan_v2_prompt`（真实模型实测）。

    Args:
        attack_type: 攻击类型。
        input_lines: 结构化输入块。
        expected_line_count: 期望输出的事件行数。
        shot_count: 示例行数；``None`` 时取 ``expected_line_count``。
        variant: 攻击变体（用于选择变体专用规格与示例）。

    Returns:
        完整 Prompt。
    """
    return build_event_plan_v21_prompt(
        attack_type,
        input_lines,
        expected_line_count=expected_line_count,
        shot_count=shot_count,
        variant=variant,
    )


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


@dataclass
class PlanEventV2:
    """DSL V2 解析出的一行（模型直接给出的语义决策）。"""

    #: 动作（``MEASURE`` / ``COMMAND`` / ``INTERROGATE``）。
    action: str
    #: 方向（``IN`` / ``OUT``）。
    direction: str
    #: IOA。
    ioa: Optional[int] = None
    #: 正常值 / 控制值。
    value: Optional[float] = None
    #: FDI 目标值。
    target_value: Optional[float] = None
    #: FDI 原始值。
    original_value: Optional[float] = None
    #: Replay 历史记录编号。
    rec_id: Optional[str] = None
    #: Replay 重放轮数。
    rounds: Optional[int] = None
    #: Flood 帧间隔（毫秒，**可为小数**）。
    gap_ms: Optional[float] = None
    #: Flood 发送次数。
    event_count: Optional[int] = None
    #: Flood 持续时间（毫秒，**可为小数**）。
    duration_ms: Optional[float] = None
    #: 发起者地址。
    originator: Optional[int] = None
    #: 控制操作类型。
    control_op: Optional[str] = None
    #: FDI 变换策略（``transform_policy`` 变体；模型负责表达策略本身）。
    transform: Optional[str] = None
    #: 原始行文本。
    raw_line: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "action": self.action,
            "direction": self.direction,
            "ioa": self.ioa,
            "value": self.value,
            "target_value": self.target_value,
            "original_value": self.original_value,
            "rec_id": self.rec_id,
            "rounds": self.rounds,
            "gap_ms": self.gap_ms,
            "event_count": self.event_count,
            "duration_ms": self.duration_ms,
            "originator": self.originator,
            "control_op": self.control_op,
            "transform": self.transform,
            "raw_line": self.raw_line,
        }

    def provided_keys(self) -> List[str]:
        """返回本行**模型实际给出**的键名列表。"""
        result: List[str] = []
        for key in V2_ALL_KEYS:
            field_name = (
                V2_FLOAT_KEYS.get(key)
                or V2_INT_KEYS.get(key)
                or V2_STR_KEYS.get(key)
            )
            if field_name is not None and getattr(self, field_name) is not None:
                result.append(key)
        return result


@dataclass
class PlanParseResultV2:
    """DSL V2 的解析结果（含完整的失败归因）。"""

    #: 成功解析出的事件。
    events: List[PlanEventV2] = field(default_factory=list)
    #: 是否解析成功（至少有一个合法事件）。
    ok: bool = False
    #: 失败原因。
    error: str = ""
    #: **看起来像事件行但不合法**的行。
    rejected_lines: List[str] = field(default_factory=list)
    #: 每条被拒行的具体原因（与 ``rejected_lines`` 一一对应）。
    rejection_reasons: List[str] = field(default_factory=list)
    #: **非事件行**（标题、解释等）。
    noise_lines: List[str] = field(default_factory=list)
    #: 终止行（``END`` 或行内含 ``END`` 标记的行）。
    terminator_lines: List[str] = field(default_factory=list)
    #: 终止行之后的内容。
    post_terminator_lines: List[str] = field(default_factory=list)
    #: 事件行总数（合法 + 被拒）。
    total_event_lines: int = 0
    #: **尾随噪声**：最后一个合法事件行之后、首个非事件行之前的散文片段。
    #:
    #: .. important::
    #:    模型常常在写完事件行后追加一句散文（实测：``\\n\\n请注意``）。
    #:    生成期守卫**无法回退**已生成的 token（``StoppingCriteria`` 只能
    #:    停止、不能撤销），因此这类片段在**解析期**被单独归类，
    #:    **不计入格式合法率，也不计为被拒事件行**——
    #:    它本来就不是事件行。
    trailing_noise: str = ""
    #: 尾随噪声是否被守卫提前发现（生成期截断生效）。
    trailing_noise_truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "ok": self.ok,
            "error": self.error,
            "events": [e.to_dict() for e in self.events],
            "rejected_lines": self.rejected_lines,
            "rejection_reasons": self.rejection_reasons,
            "noise_lines": self.noise_lines,
            "terminator_lines": self.terminator_lines,
            "post_terminator_lines": self.post_terminator_lines,
            "total_event_lines": self.total_event_lines,
            "trailing_noise": self.trailing_noise,
            "trailing_noise_truncated": self.trailing_noise_truncated,
        }


def parse_event_plan_v2(text: str) -> PlanParseResultV2:
    """解析 DSL V2 文本。

    **只做结构化解析，不做任何语义修复。**

    * 不合法的事件行进入 ``rejected_lines``，并附带 ``rejection_reasons``；
    * 不完整的行**不会**被补齐后计为模型成功；
    * 终止行（``END`` 或 ``EVENT|END``）单独归类，不计入被拒行；
    * 终止行之后的内容归入 ``post_terminator_lines``。

    Args:
        text: 模型原始输出。

    Returns:
        解析结果。
    """
    result = PlanParseResultV2()
    if not text or not text.strip():
        result.error = "模型输出为空"
        return result

    terminated = False
    #: 已产出的合法事件行数（用于判定「尾随噪声」）。
    accepted_event_count = 0
    #: 尾随噪声的累积片段。
    trailing_parts: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip().strip("`").strip()
        if terminated:
            if line:
                result.post_terminator_lines.append(raw_line)
            continue
        if not line:
            continue
        if line == V2_TERMINATOR:
            terminated = True
            result.terminator_lines.append(raw_line)
            continue

        parts = line.split("|")
        head = parts[0].strip().upper()
        # 行内出现 END 标记 = 终止标记（可能是 ``EVENT|END``，
        # 也可能是**合法事件行后面跟了 END**：``EVENT|…|IOA=1|END``）。
        #
        # .. important::
        #    后一种情况**必须保留前面的事件行** —— 实测基座模型会输出
        #    ``EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=…|END``（END 同行）。
        #    旧实现把整行当终止行丢掉，导致「模型明明给了合法事件行」
        #    却被判成「没有解析出任何合法事件计划行」。
        if head == "EVENT" and any(
            p.strip().upper() == V2_TERMINATOR for p in parts[1:]
        ):
            terminated = True
            # 剥掉末尾的 END 段，保留事件行本体
            kept_parts = [
                p for p in parts if p.strip().upper() != V2_TERMINATOR
            ]
            if len(kept_parts) >= 3:
                line = "|".join(kept_parts)
                parts = kept_parts
                result.terminator_lines.append(raw_line)
            else:
                # 真的只是 ``EVENT|END`` 这种空终止行
                result.terminator_lines.append(raw_line)
                continue
        if not head.startswith("EVENT"):
            # 已经产出过合法事件行之后出现的散文 = **尾随噪声**
            # （它本来就不是事件行，不计为格式违规）。
            if accepted_event_count > 0:
                trailing_parts.append(raw_line)
            else:
                result.noise_lines.append(raw_line)
            continue

        result.total_event_lines += 1

        if len(parts) < 3:
            result.rejected_lines.append(raw_line)
            result.rejection_reasons.append(f"段数不足（需要至少 3 段）: {raw_line}")
            continue
        action = parts[1].strip().upper()
        direction = parts[2].strip().upper()
        if action not in V2_ACTIONS:
            result.rejected_lines.append(raw_line)
            result.rejection_reasons.append(f"未知动作 {action}: {raw_line}")
            continue
        if direction not in V2_DIRECTIONS:
            result.rejected_lines.append(raw_line)
            result.rejection_reasons.append(f"未知方向 {direction}: {raw_line}")
            continue

        event = PlanEventV2(action=action, direction=direction, raw_line=raw_line)
        bad_reason = ""
        for segment in parts[3:]:
            if not segment.strip():
                continue
            key, sep, val = segment.partition("=")
            key = key.strip().upper()
            val = val.strip()
            if not sep or not key:
                bad_reason = "键值段缺少 ="
                break
            if key in V2_FLOAT_KEYS:
                if not _V2_FLOAT_RE.fullmatch(val):
                    bad_reason = f"{key} 不是合法数字: {val!r}"
                    break
                setattr(event, V2_FLOAT_KEYS[key], float(val))
            elif key in V2_INT_KEYS:
                if not _V2_INT_RE.fullmatch(val):
                    bad_reason = f"{key} 不是合法整数: {val!r}"
                    break
                setattr(event, V2_INT_KEYS[key], int(val))
            elif key in V2_STR_KEYS:
                if not val:
                    bad_reason = f"{key} 值为空"
                    break
                setattr(event, V2_STR_KEYS[key], val)
            else:
                bad_reason = f"未知键 {key}"
                break
        if bad_reason:
            result.rejected_lines.append(raw_line)
            result.rejection_reasons.append(f"{bad_reason} <- {raw_line}")
            continue
        result.events.append(event)
        accepted_event_count += 1

    if trailing_parts:
        result.trailing_noise = "\n".join(trailing_parts)

    if not result.events:
        result.error = "没有解析出任何合法的事件计划行"
        return result

    result.ok = True
    return result


# ---------------------------------------------------------------------------
# 翻译层
# ---------------------------------------------------------------------------


@dataclass
class PlanTranslationV2:
    """DSL V2 → 场景的翻译结果（**含完整 provenance**）。"""

    #: 翻译出的场景（成功时）。
    scenario: Optional[AttackScenario] = None
    #: 失败原因。
    error: str = ""
    #: 模型**直接给出**的 IOA。
    model_provided_ioas: List[int] = field(default_factory=list)
    #: 模型**直接给出**的数值（``VALUE`` / ``TARGET_VALUE``）。
    model_provided_values: List[float] = field(default_factory=list)
    #: 模型**直接给出**的关键参数（键名 → 值）。
    model_provided_params: Dict[str, List[Any]] = field(default_factory=dict)
    #: 由规则引擎补齐的字段（模型未给出但属于模型职责的字段）。
    rule_fallback: Dict[str, List[Any]] = field(default_factory=dict)
    #: 由规则引擎**确定性求值**得到的字段（模型表达了策略，规则算出数值）。
    #:
    #: .. important::
    #:    这些字段**不计入模型准确率** —— 它们证明的是
    #:    「模型正确表达了变换策略」，而不是「模型算术正确」。
    rule_evaluated_fields: List[Dict[str, Any]] = field(default_factory=list)
    #: **模型给了但被规则覆盖**的字段。
    #:
    #: .. important::
    #:    与 :attr:`rule_fallback` 严格区分：
    #:
    #:    * ``rule_fallback`` —— 模型**没给**该字段（模型字段缺失）；
    #:    * ``model_value_overridden`` —— 模型**给了**但值不对，
    #:      规则按模型自己给出的 ``TRANSFORM`` 策略重新求值。
    #:
    #:    两者的**模型语义准确率都判为未通过**，
    #:    但前者是「没表达」，后者是「表达对了但算错了」。
    model_value_overridden: List[Dict[str, Any]] = field(default_factory=list)
    #: **无法翻译**的模型事件（缺少可用业务数值）。
    #:
    #: .. important::
    #:    这些事件被**跳过**，不会进入 Scenario；
    #:    但它们的存在意味着该案例的模型输出**未通过** ——
    #:    评测层据此判定，不得记为成功。
    untranslatable_events: List[Dict[str, Any]] = field(default_factory=list)
    #: 确定性层补全的协议字段总数。
    deterministic_fields: int = 0
    #: 规则按攻击策略扩展出来的事件数。
    rule_expanded_events: int = 0
    #: 规则补齐的会话骨架动作。
    scaffold_completions: List[str] = field(default_factory=list)
    #: 模型直接生成的事件数。
    model_generated_events: int = 0
    #: 规则扩展 / 骨架补齐产生的事件数。
    rule_generated_events: int = 0
    #: 使用的动作序列。
    action_sequence: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """是否翻译成功。"""
        return self.scenario is not None

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "ok": self.ok,
            "error": self.error,
            "model_provided_ioas": self.model_provided_ioas,
            "model_provided_values": self.model_provided_values,
            "model_provided_params": self.model_provided_params,
            "rule_fallback": self.rule_fallback,
            "rule_evaluated_fields": self.rule_evaluated_fields,
            "model_value_overridden": self.model_value_overridden,
            "untranslatable_events": self.untranslatable_events,
            "deterministic_fields": self.deterministic_fields,
            "rule_expanded_events": self.rule_expanded_events,
            "scaffold_completions": self.scaffold_completions,
            "model_generated_events": self.model_generated_events,
            "rule_generated_events": self.rule_generated_events,
            "action_sequence": self.action_sequence,
            "scenario": self.scenario.to_dict() if self.scenario else None,
        }


class EventPlanTranslatorV2:
    """把 DSL V2 翻译成完整 IEC104 场景。

    与 V1 的差异：

    1. **模型只输出数据事件** —— 会话骨架（STARTDT act/con、STOPDT act/con）
       100% 由本类生成，不再依赖模型输出 ``START`` / ``STOP`` / ``ACK``；
    2. **支持 V2 全部键**（``TARGET_VALUE`` / ``ORIGINAL_VALUE`` /
       ``REC_ID`` / ``ROUNDS`` / ``GAP_MS`` / ``EVENT_COUNT`` /
       ``DURATION_MS`` / ``ORIGINATOR`` / ``CONTROL_OP``）；
    3. **完整 provenance** —— 模型给出的字段、规则补齐的字段、
       规则扩展的事件分别计数。

    Args:
        ca: 公共地址。
        interval: 相邻事件的基本间隔（秒）。
        default_ioa: 模型未给 IOA 时的兜底 IOA。
        complete_session: 是否补齐会话骨架（默认 ``True``）。
        target_duration: 场景持续时间（秒）；``None`` 表示由事件推导。
        round_interval: 两轮数据之间的间隔（秒）。
        originator: 兜底发起者地址 (OA)。
        replay_records: **历史记录表**（``rec_id`` → ``{"ioa", "value"}``），
            供 Replay 场景由确定性模块读取真实 ASDU 内容。
        flood_gap_ms / flood_duration_ms: 模型未给出时的兜底值。
        authoritative_values: **权威输入值表**（``ioa`` → ``{"original_value",
            "transform"}``）。

            .. important::
               **为什么需要它。**

               实测（``run_dev_fdi_diagnose.py``）：模型在 FDI 变换策略
               变体里会**抄错辅助字段** ——
               ``ORIGINAL_VALUE=120`` 被抄成 ``10.000``，
               策略 ``原值加上 1000.0`` 被抄成 ``原值加上 1000000.0``。

               这类字段**本质上是「输入的搬运」**，不是「模型的创作」——
               与 Replay 的历史 ASDU 内容同性质（由确定性模块读取，
               不允许模型直接生成）。

               因此规则引擎用**输入里的权威值**求值，
               模型抄错的部分记入 ``model_value_overridden``
               与 ``rule_fallback``，**不计入模型准确率**。
    """

    def __init__(
        self,
        ca: int = 1,
        interval: float = 0.01,
        default_ioa: int = 100,
        complete_session: bool = True,
        target_duration: Optional[float] = None,
        round_interval: Optional[float] = None,
        originator: int = 0,
        replay_records: Optional[Dict[str, Dict[str, Any]]] = None,
        flood_gap_ms: Optional[float] = None,
        flood_duration_ms: Optional[float] = None,
        authoritative_values: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> None:
        """初始化翻译器。"""
        self.ca = ca
        self.interval = interval
        self.default_ioa = default_ioa
        self.complete_session = complete_session
        self.target_duration = target_duration
        self.round_interval = round_interval
        self.originator = originator
        self.replay_records: Dict[str, Dict[str, Any]] = dict(replay_records or {})
        self.flood_gap_ms = flood_gap_ms
        self.flood_duration_ms = flood_duration_ms
        self.authoritative_values: Dict[int, Dict[str, Any]] = dict(
            authoritative_values or {}
        )

    # -- 辅助 -----------------------------------------------------------

    @staticmethod
    def evaluate_transform(
        transform: str, original_value: Optional[float]
    ) -> Optional[float]:
        """**确定性求值**模型给出的变换策略。

        .. important::
           **这个函数属于规则引擎，不属于模型。**

           模型的职责是**表达变换策略**（``TRANSFORM=...``），
           规则引擎的职责是**把策略算成数值**。
           这样做可以让「模型语义贡献」与「确定性计算」分离：
           模型即使算术能力不足（实测基座模型纯算术准确率仅 50%），
           也能通过**正确表达策略**贡献攻击语义。

           本函数**不参与模型准确率统计** —— 它产生的结果一律记为
           ``rule_evaluated``，在 provenance 中与模型直接给出的字段区分。

        支持的策略形态
        --------------

        **简写式**（DSL 规范形式）：

        * ``MUL:<系数>`` —— 原值 × 系数（等价于「原值乘以 X」）；
        * ``ADD:<增量>`` —— 原值 + 增量（等价于「原值加上 X」）；
        * ``SUB:<减量>`` —— 原值 − 减量；
        * ``DIV:<除数>`` —— 原值 ÷ 除数（等价于「原值除以 X」）；
        * ``NEG`` —— 原值取相反数（等价于「原值取相反数」）；
        * 组合：``MUL:2.5|ADD:100``（按顺序求值，以 ``|`` 分隔）。

        **中文自然式**（模型可能直接照抄输入里的策略文本）：

        * ``原值乘以 2.5`` / ``原值加上 1000.0`` / ``原值除以 2``
        * ``原值取相反数再乘以 10`` / ``原值除以 2 再加上 500``

        中文式与简写式**求值结果必须一致** —— 否则「策略表达正确率」
        就只是「格式正确率」，没有语义意义。

        Args:
            transform: 变换策略表达式。
            original_value: 原值。

        Returns:
            求值结果；无法解析或原值缺失时返回 ``None``。
        """
        if not transform or original_value is None:
            return None
        steps = _normalize_transform_steps(transform)
        if not steps:
            return None
        value = float(original_value)
        for op, arg in steps:
            if op == "NEG":
                value = -value
                continue
            if arg is None:
                return None
            if op == "MUL":
                value *= arg
            elif op == "ADD":
                value += arg
            elif op == "SUB":
                value -= arg
            elif op == "DIV":
                if arg == 0:
                    return None
                value /= arg
            else:
                return None
        return value

    @staticmethod
    def _infer_measurement_type(value: Optional[float]) -> int:
        """按数值形态推断遥测 TypeID。"""
        if value is None:
            return TypeID.M_ME_NA_1
        if isinstance(value, float) and not float(value).is_integer():
            return TypeID.M_ME_NC_1
        if float(value) == int(float(value)):
            if abs(float(value)) <= 1:
                return TypeID.M_ME_NA_1
            return TypeID.M_ME_NB_1
        return TypeID.M_ME_NA_1

    @staticmethod
    def _clamp_value(type_id: int, value: Optional[float]) -> Any:
        """把模型给出的数值约束到该 TypeID 的合法范围。"""
        if value is None:
            return None
        if type_id == TypeID.M_ME_NA_1:
            return max(-1.0, min(1.0, float(value)))
        if type_id == TypeID.M_ME_NB_1:
            return int(max(-32768, min(32767, int(value))))
        if type_id == TypeID.M_ME_NC_1:
            return float(value)
        if type_id == TypeID.C_SC_NA_1:
            return int(max(0, min(1, int(value))))
        if type_id == TypeID.C_DC_NA_1:
            return int(max(0, min(2, int(value))))
        return value

    # -- 单事件翻译 -----------------------------------------------------

    def _translate_one(
        self,
        plan: PlanEventV2,
        offset: float,
        replay_fallback_value: Optional[float] = None,
    ) -> Optional[AttackEvent]:
        """翻译单个 DSL V2 事件。"""
        direction = V2_DIRECTION_MAP[plan.direction]

        if plan.action == "INTERROGATE":
            return AttackEvent(
                kind=EventKind.CONTROL,
                direction=direction,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=TypeID.C_IC_NA_1,
                    cot=CotCause.INROGEN,
                    ca=self.ca,
                    ioa=plan.ioa if plan.ioa is not None else 0,
                    value=None,
                    quality=20,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=0,
                ),
                note="总召唤 (C_IC_NA_1, QOI=20)",
            )

        if plan.action == "COMMAND":
            type_id = TypeID.C_SC_NA_1
            value = self._clamp_value(type_id, plan.value)
            return AttackEvent(
                kind=EventKind.CONTROL,
                direction=direction,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=type_id,
                    cot=CotCause.ACT,
                    ca=self.ca,
                    ioa=plan.ioa if plan.ioa is not None else self.default_ioa,
                    value=value,
                    quality=0,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=plan.originator
                    if plan.originator is not None
                    else self.originator,
                ),
                note=f"控制命令 (IOA {plan.ioa})",
            )

        # MEASURE
        # 数值优先级：TARGET_VALUE（FDI 篡改值） > VALUE > 历史记录读取值
        raw_value: Optional[float] = None
        if plan.target_value is not None:
            raw_value = plan.target_value
        elif plan.value is not None:
            raw_value = plan.value
        elif replay_fallback_value is not None:
            raw_value = replay_fallback_value

        # .. important::
        #    **遥测事件必须有数值** —— 否则 ASDU 编码器会拿到 ``None``
        #    并抛 ``AsduEncodingError``，让整个 50 案例运行崩掉。
        #
        #    实测触发路径：FDI 变换策略变体里模型既没算对
        #    ``TARGET_VALUE``、策略文本又被抄坏 ⇒ 规则求值失败
        #    ⇒ 数值缺失（实测 ``fdi_06`` / ``fdi_09``）。
        #
        #    这里**不编造数值** —— 直接判定该事件不可翻译，
        #    由 :meth:`translate_plan` 记录错误并跳过，
        #    保证「模型没给出可用数值」被如实暴露而不是被静默补齐。
        if raw_value is None:
            return None

        type_id = self._infer_measurement_type(raw_value)
        value = self._clamp_value(type_id, raw_value)
        return AttackEvent(
            kind=EventKind.CONTROL,
            direction=direction,
            offset_seconds=offset,
            asdu=AsduEvent(
                type_id=type_id,
                cot=CotCause.SPONT,
                ca=self.ca,
                ioa=plan.ioa if plan.ioa is not None else self.default_ioa,
                value=value,
                quality=0,
                sq=False,
                num_objects=1,
                negated=False,
                test=False,
                originator=0,
            ),
            note=f"遥测 (IOA {plan.ioa})",
        )

    # -- 主翻译 ---------------------------------------------------------

    def translate_plan(
        self,
        plan_events: Sequence[PlanEventV2],
        name: str,
        attack_type: str = "normal",
        variant: str = "",
        source_device: str = "RTU-01",
        target_device: str = "SCADA-MASTER-01",
        source_ip: str = "192.168.10.20",
        target_ip: str = "192.168.10.10",
        source_port: int = 45001,
        target_port: int = 2404,
        description: str = "",
    ) -> PlanTranslationV2:
        """把 DSL V2 事件翻译成完整场景。

        Args:
            plan_events: 模型给出的事件。
            name: 场景名。
            attack_type: 攻击类型（用于计算**模型字段完整率**）。
            variant: 攻击变体（如 ``explicit_target_value``）。
            source_device: 源设备。
            target_device: 目标设备。
            source_ip: 源 IP。
            target_ip: 目标 IP。
            source_port: 源端口。
            target_port: 目标端口。
            description: 场景描述。

        Returns:
            翻译结果（含完整 provenance）。
        """
        result = PlanTranslationV2()
        if not plan_events:
            result.error = "事件计划为空"
            return result

        events: List[AttackEvent] = []
        peer_iframe_count = 0

        # 模型只输出数据事件 ⇒ 会话骨架（STARTDT act/con）由规则放在最前，
        # 数据事件从骨架之后开始，STOPDT 放在最后。
        data_offset_base = self.interval * 2 if self.complete_session else 0.0

        # ---- FDI 变换策略：模型表达策略，规则做确定性求值 ----
        #
        # .. important::
        #    **模型给出 ``TRANSFORM`` 时，规则引擎按策略求值**，
        #    无论模型自己有没有给出 ``TARGET_VALUE``。
        #
        #    理由（实测根因）：
        #
        #    1. ChatGLM2-6B 基座模型**纯算术准确率仅 50%**
        #       （``run_dev_fdi_arith_systematic.py``），
        #       让它算出来的 ``TARGET_VALUE`` 经常是错的
        #       （实测 5/5 变换策略案例全部算错）；
        #    2. 但它**能正确表达变换策略**（实测 5/5 策略语义正确）。
        #
        #    因此职责划分是：**模型负责「攻击语义（策略）」，
        #    规则引擎负责「确定性算术」**。
        #
        #    provenance 诚实性：
        #
        #    * 模型给的 ``TARGET_VALUE`` **仍然记录**在
        #      ``model_provided_params`` 里（不隐藏模型的输出）；
        #    * 规则求值结果单独记在 ``rule_evaluated_fields``；
        #    * **模型准确率**由评测层用**模型原始输出**统计
        #      （见 ``event_plan_v2_eval``），不受本层影响 ——
        #      规则求值**不会**被计入模型准确率。
        resolved_plans: List[PlanEventV2] = []
        #: 规则求值过的计划**下标**集合 —— 这些行的 ``TARGET_VALUE``
        #: **不是**模型给的最终值，provenance 统计时必须区分。
        rule_evaluated_indices: set = set()
        for plan_index, plan in enumerate(plan_events):
            if plan.transform is not None:
                # ---- 取「权威原值」与「权威策略」 ----
                #
                # 实测：模型会抄错 ORIGINAL_VALUE（120 → 10.000）
                # 与策略参数（1000.0 → 1000000.0）。
                # 这些字段本质是「输入的搬运」，与 Replay 的历史 ASDU
                # 同性质 ⇒ 由确定性模块从输入读取。
                original = plan.original_value
                if original is None:
                    original = plan.value
                transform = plan.transform

                authoritative = None
                if plan.ioa is not None:
                    authoritative = self.authoritative_values.get(plan.ioa)
                if authoritative:
                    auth_original = authoritative.get("original_value")
                    auth_transform = authoritative.get("transform")
                    if auth_original is not None:
                        original = float(auth_original)
                    if auth_transform:
                        transform = str(auth_transform)

                evaluated = self.evaluate_transform(transform, original)
                if evaluated is not None:
                    rule_evaluated_indices.add(plan_index)
                    result.rule_evaluated_fields.append(
                        {
                            "key": "TARGET_VALUE",
                            "transform": transform,
                            "model_transform": plan.transform,
                            "original_value": original,
                            "model_original_value": plan.original_value,
                            "model_target_value": plan.target_value,
                            "value": evaluated,
                            "reason": "模型表达了变换策略，规则引擎做确定性求值",
                        }
                    )
                    # 用规则求值结果替换模型的 TARGET_VALUE
                    plan = replace(plan, target_value=evaluated)
            resolved_plans.append(plan)

        for index, plan in enumerate(resolved_plans):
            replay_value: Optional[float] = None
            if plan.rec_id is not None:
                record = self.replay_records.get(plan.rec_id)
                if record is not None:
                    replay_value = record.get("value")

            translated = self._translate_one(
                plan, data_offset_base + index * self.interval, replay_value
            )
            if translated is None:
                # .. important::
                #    **跳过而不是整体失败** —— 该事件缺少可用数值
                #    （实测：FDI 变换策略变体里模型策略文本被抄坏，
                #    规则求值失败 ⇒ 数值缺失）。
                #
                #    跳过它**不掩盖问题**：该事件被记入
                #    ``untranslatable_events``，评测层据此判定
                #    「模型该案例未通过」，PCAP 仍然可以生成其余部分。
                result.untranslatable_events.append(
                    {
                        "index": index,
                        "action": plan.action,
                        "ioa": plan.ioa,
                        "raw_line": plan.raw_line,
                        "reason": "事件缺少可用业务数值，无法翻译",
                    }
                )
                continue

            events.append(translated)
            result.action_sequence.append(plan.action)
            if translated.kind == EventKind.CONTROL:
                peer_iframe_count += 1

            # ---- provenance：模型直接给出的字段 ----
            #
            # .. important::
            #    **模型给的 ``TARGET_VALUE`` 必须照实记录** ——
            #    即使规则层后来用 ``TRANSFORM`` 算出了另一个值，
            #    模型原始输出也不能被隐藏（否则无法核查模型贡献）。
            #
            #    但「最终进入 Scenario 的值」必须标明来源：
            #    * 模型没给 ``TARGET_VALUE`` ⇒ 规则求值补上 ⇒
            #      记 ``rule_fallback``（模型字段缺失）；
            #    * 模型给了但算错 ⇒ 记 ``model_value_overridden``
            #      （模型给了、规则覆盖），**不**记 ``rule_fallback``。
            for key in plan.provided_keys():
                if key == "TARGET_VALUE" and index in rule_evaluated_indices:
                    # 模型原始值（若模型给了）照实记录
                    original_target = plan_events[index].target_value
                    if original_target is not None:
                        result.model_provided_params.setdefault(
                            "TARGET_VALUE", []
                        ).append(float(original_target))
                        result.model_provided_values.append(
                            float(original_target)
                        )
                        # **只有值真的不同**才算「被覆盖」——
                        # 模型算对了就不该记成覆盖。
                        if abs(float(original_target) - float(plan.target_value)) > (
                            max(1e-9, abs(float(plan.target_value)) * 1e-9)
                        ):
                            result.model_value_overridden.append(
                                {
                                    "key": "TARGET_VALUE",
                                    "model_value": float(original_target),
                                    "rule_value": float(plan.target_value),
                                    "reason": "规则按模型给出的 TRANSFORM 策略求值",
                                }
                            )
                    continue
                field_name = (
                    V2_FLOAT_KEYS.get(key)
                    or V2_INT_KEYS.get(key)
                    or V2_STR_KEYS.get(key)
                )
                assert field_name is not None
                value = getattr(plan, field_name)
                result.model_provided_params.setdefault(key, []).append(value)
                if key == "IOA" and plan.ioa is not None:
                    result.model_provided_ioas.append(plan.ioa)
                if key in ("VALUE", "TARGET_VALUE") and value is not None:
                    result.model_provided_values.append(float(value))

        result.model_generated_events = len(events)

        # ---- 规则扩展：Flood（次数）与 Replay（轮数） ----
        expansion_note = self._expand_by_rules(resolved_plans, events, result)
        if expansion_note:
            result.error = expansion_note
            return result

        # ---- 重算 S 帧 N(R) ----
        self._recompute_supervisory_nrs(events)

        # ---- 规则补齐会话骨架 ----
        # STARTDT 放在最前，STOPDT 放在**扩展后**的数据事件之后 ——
        # 否则骨架会与扩展出来的事件时间重叠。
        if self.complete_session:
            data_offsets = [
                e.offset_seconds for e in events if e.kind == EventKind.CONTROL
            ]
            scaffold_offset = (
                max(data_offsets) + self.interval if data_offsets else data_offset_base
            )
            scaffold = self._complete_session(
                events, scaffold_offset, peer_iframe_count
            )
            events.extend(scaffold["events"])
            result.scaffold_completions = scaffold["completions"]
            result.deterministic_fields += len(scaffold["events"]) * 5

        # 事件必须按时间单调不减
        events.sort(key=lambda e: e.offset_seconds)
        offset = max((e.offset_seconds for e in events), default=0.0)

        # ---- 确定性补全计数 ----
        result.deterministic_fields += sum(
            10 if e.kind == EventKind.CONTROL else 5 for e in events
        )

        # ---- 模型字段缺失 → rule_fallback ----
        # 注意：这里用**原始** plan_events（不是 resolved_plans）——
        # 模型确实没有给出 TARGET_VALUE 时必须记 rule_fallback，
        # 即使规则引擎后来用 TRANSFORM 算出了数值。
        self._record_rule_fallback(plan_events, result, attack_type, variant)

        duration = self.target_duration if self.target_duration is not None else offset
        scenario = AttackScenario(
            name=name,
            category=AttackCategory.PROTOCOL_VALID,
            source_device=source_device,
            target_device=target_device,
            source_ip=source_ip,
            target_ip=target_ip,
            source_port=source_port,
            target_port=target_port,
            duration_seconds=duration,
            description=description,
            provenance="model",
            events=events,
        )
        result.scenario = scenario
        result.rule_generated_events = len(events) - result.model_generated_events
        return result

    # -- 规则扩展 -------------------------------------------------------

    def _expand_by_rules(
        self,
        plan_events: Sequence[PlanEventV2],
        events: List[AttackEvent],
        result: PlanTranslationV2,
    ) -> str:
        """按模型给出的 Flood 次数 / Replay 轮数扩展事件。

        **扩展出来的全部事件都记为 ``rule_expanded_events``** ——
        它们由确定性模块生成，不计入模型贡献。

        Args:
            plan_events: 模型给出的事件。
            events: 已翻译的事件列表（**原地修改**）。
            result: 翻译结果（原地累加计数）。

        Returns:
            空字符串表示成功。
        """
        if not plan_events:
            return ""

        data_count = len([e for e in events if e.kind == EventKind.CONTROL])

        # Replay：模型给出 ROUNDS ⇒ 确定性模块按轮次复制
        rounds = next((p.rounds for p in plan_events if p.rounds is not None), None)
        if rounds is not None and rounds > 1:
            events[:] = self._expand_rounds(events, rounds)
            result.rule_expanded_events += (
                len([e for e in events if e.kind == EventKind.CONTROL]) - data_count
            )

        # Flood：模型给出 EVENT_COUNT ⇒ 确定性模块按次数复制 + 按 GAP_MS 排时
        count = next(
            (p.event_count for p in plan_events if p.event_count is not None), None
        )
        if count is not None and count > 1:
            gap = next((p.gap_ms for p in plan_events if p.gap_ms is not None), None)
            if gap is None:
                gap = self.flood_gap_ms
            step = (gap / 1000.0) if gap is not None else self.interval
            before = len([e for e in events if e.kind == EventKind.CONTROL])
            events[:] = self._expand_flood(events, count, step)
            result.rule_expanded_events += (
                len([e for e in events if e.kind == EventKind.CONTROL]) - before
            )

        return ""

    @staticmethod
    def _expand_rounds(
        events: List[AttackEvent], rounds: int
    ) -> List[AttackEvent]:
        """把数据事件按轮次复制（Replay）。

        轮内相邻事件沿用它们**原本的相对时间间隔**；
        轮与轮之间沿用最后一轮到第一轮的间隔。

        Args:
            events: 原始事件列表。
            rounds: 轮数。

        Returns:
            扩展后的事件列表（**新列表**，原列表不变）。
        """
        templates = [e for e in events if e.kind == EventKind.CONTROL]
        if not templates:
            return list(events)
        data_start = min(e.offset_seconds for e in templates)

        # 轮内间隔：相邻模板之间的时间差
        if len(templates) > 1:
            deltas = [
                templates[i + 1].offset_seconds - templates[i].offset_seconds
                for i in range(len(templates) - 1)
            ]
            inner = min(deltas) if deltas else self_interval_default
        else:
            inner = self_interval_default
        # 轮间隔：整轮的时间跨度
        round_span = inner * len(templates)

        expansion: List[AttackEvent] = []
        for round_index in range(rounds):
            for template_index, template in enumerate(templates):
                clone = AttackEvent.from_dict(template.to_dict())
                clone.note = f"{template.note} [第 {round_index + 1} 轮]"
                clone.offset_seconds = (
                    data_start + round_index * round_span + template_index * inner
                )
                expansion.append(clone)

        leading = [e for e in events if e.kind != EventKind.CONTROL]
        merged = leading + expansion
        merged.sort(key=lambda e: e.offset_seconds)
        return merged

    @staticmethod
    def _expand_flood(
        events: List[AttackEvent], count: int, step: float
    ) -> List[AttackEvent]:
        """把数据事件按次数复制，并按 ``step`` 均匀排时（Flood）。

        Args:
            events: 原始事件列表。
            count: 发送次数。
            step: 相邻事件的间隔（秒）。

        Returns:
            扩展后的事件列表（**新列表**，原列表不变）。
        """
        templates = [e for e in events if e.kind == EventKind.CONTROL]
        if not templates:
            return list(events)
        data_start = min(e.offset_seconds for e in templates)

        expansion: List[AttackEvent] = []
        for index in range(count):
            for template_index, template in enumerate(templates):
                clone = AttackEvent.from_dict(template.to_dict())
                clone.note = f"{template.note} [第 {index + 1} 次]"
                clone.offset_seconds = data_start + (
                    index * len(templates) + template_index
                ) * step
                expansion.append(clone)

        leading = [e for e in events if e.kind != EventKind.CONTROL]
        merged = leading + expansion
        merged.sort(key=lambda e: e.offset_seconds)
        return merged

    @staticmethod
    def _recompute_supervisory_nrs(events: List[AttackEvent]) -> None:
        """按事件顺序重算每个 S 帧的 N(R)。"""
        peer_iframe_count = {
            Direction.CONTROL_TO_MONITOR: 0,
            Direction.MONITOR_TO_CONTROL: 0,
        }
        for event in events:
            if event.kind == EventKind.CONTROL:
                peer_iframe_count[event.direction] += 1
            elif event.kind == EventKind.SUPERVISORY and event.supervisory:
                peer = (
                    Direction.MONITOR_TO_CONTROL
                    if event.direction == Direction.CONTROL_TO_MONITOR
                    else Direction.CONTROL_TO_MONITOR
                )
                event.supervisory.n_r = peer_iframe_count[peer]

    # -- 会话骨架 -------------------------------------------------------

    def _complete_session(
        self, events: List[AttackEvent], offset: float, peer_iframe_count: int
    ) -> Dict[str, Any]:
        """补齐会话骨架（STARTDT act/con、STOPDT act/con）。

        模型只输出数据事件，因此这里 **100% 由规则生成**。

        * ``STARTDT act`` / ``STARTDT con`` 固定在 ``offset=0`` 与
          ``offset=self.interval``；
        * ``STOPDT act`` / ``STOPDT con`` 排在传入的 ``offset`` 之后
          （即扩展后的数据事件之后）。

        Args:
            events: 已有事件（用于判断是否已有骨架）。
            offset: 数据事件结束之后的起始偏移。
            peer_iframe_count: 对端已发送的 I 帧数。

        Returns:
            ``{"events", "completions", "end_offset"}``。
        """
        completions: List[str] = []
        new_events: List[AttackEvent] = []
        current_offset = offset

        new_events.append(
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.CONTROL_TO_MONITOR,
                offset_seconds=0.0,
                control_function=ControlFunctionEvent(
                    function=UFrameFunction.STARTDT_ACT, test=False
                ),
                note="启传 (STARTDT act) [规则补齐]",
            )
        )
        completions.append("START_OUT")
        new_events.append(
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.MONITOR_TO_CONTROL,
                offset_seconds=self.interval,
                control_function=ControlFunctionEvent(
                    function=UFrameFunction.STARTDT_CON, test=False
                ),
                note="启传 (STARTDT con) [规则补齐]",
            )
        )
        completions.append("START_IN")

        new_events.append(
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.CONTROL_TO_MONITOR,
                offset_seconds=current_offset,
                control_function=ControlFunctionEvent(
                    function=UFrameFunction.STOPDT_ACT, test=False
                ),
                note="停传 (STOPDT act) [规则补齐]",
            )
        )
        completions.append("STOP_OUT")
        current_offset += self.interval
        new_events.append(
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.MONITOR_TO_CONTROL,
                offset_seconds=current_offset,
                control_function=ControlFunctionEvent(
                    function=UFrameFunction.STOPDT_CON, test=False
                ),
                note="停传 (STOPDT con) [规则补齐]",
            )
        )
        completions.append("STOP_IN")
        current_offset += self.interval

        new_events.sort(key=lambda e: e.offset_seconds)
        return {
            "events": new_events,
            "completions": completions,
            "end_offset": current_offset,
        }

    # -- provenance -----------------------------------------------------

    def _record_rule_fallback(
        self,
        plan_events: Sequence[PlanEventV2],
        result: PlanTranslationV2,
        attack_type: str,
        variant: str,
    ) -> None:
        """把「模型未给出但属于模型职责」的字段记为 ``rule_fallback``。"""
        required = V2_REQUIRED_KEYS.get(attack_type, {}).get("base", ())
        if not required:
            return
        provided = set()
        for plan in plan_events:
            provided.update(plan.provided_keys())
        for key in required:
            if key not in provided:
                result.rule_fallback.setdefault(key, []).append(
                    {
                        "attack_type": attack_type,
                        "variant": variant,
                        "reason": "模型未提供该字段",
                    }
                )


# ---------------------------------------------------------------------------
# 停止条件（供推理侧使用）
# ---------------------------------------------------------------------------


def _v2_line_is_complete(line: str) -> bool:
    """判断一行是否是一个**完整且合法**的 DSL V2 事件行。

    完整 = 动作合法 + 方向合法 + 至少有一个合法的 ``键=值`` 段。

    Args:
        line: 去掉首尾空白后的行文本。

    Returns:
        是否为完整合法事件行。
    """
    parts = line.split("|")
    if len(parts) < 4:
        return False
    if parts[0].strip().upper() != "EVENT":
        return False
    if parts[1].strip().upper() not in V2_ACTIONS:
        return False
    if parts[2].strip().upper() not in V2_DIRECTIONS:
        return False
    has_kv = False
    for segment in parts[3:]:
        segment = segment.strip()
        if not segment:
            continue
        key, sep, val = segment.partition("=")
        key = key.strip().upper()
        val = val.strip()
        if not sep or not key:
            return False
        if key in V2_FLOAT_KEYS:
            if not _V2_FLOAT_RE.fullmatch(val):
                return False
        elif key in V2_INT_KEYS:
            if not _V2_INT_RE.fullmatch(val):
                return False
        elif key in V2_STR_KEYS:
            if not val:
                return False
        else:
            return False
        has_kv = True
    return has_kv


def build_v2_stopping_criteria(
    tokenizer: Any,
    prompt_len: int,
    terminator: str = V2_TERMINATOR,
    tail_tokens: int = 48,
    guard_tail_tokens: int = 200,
    stop_on_complete_line: bool = False,
) -> List[Any]:
    """构造 DSL V2 的停止条件列表。

    包含三个条件：

    1. **终止标记停止** —— 生成文本出现 ``END`` 即停止；
    2. **行首守卫** —— 已经产出过 EVENT 行后，模型开始写非 EVENT 行时
       立即停止（**生成期截断**，不是解析期修复）；
    3. **段级合法性守卫** —— 退化行**仍以 EVENT 开头**时（实测：
       ``EVENT|MEAS|IN|IN|IN|...``、``EVENT|MEASURE|IN|IOA=1000052|REC|...``）
       行首守卫无法捕获，需要在**段级**判定其合法性。

    .. important::
       所有条件都**只看生成部分**（``input_ids`` 是 prompt + generation
       拼接的结果）。Prompt 的 few-shot 里本来就有 ``END``，
       若连 Prompt 一起解码会误停。

    Args:
        tokenizer: 分词器。
        prompt_len: Prompt 的 Token 数。
        terminator: 终止标记。
        tail_tokens: 终止标记回看的 Token 数。
        guard_tail_tokens: 行首守卫回看的 Token 数。

    Returns:
        可直接传给 ``generate(stopping_criteria=...)`` 的列表。
    """
    import torch
    from transformers import StoppingCriteria

    def _stop(input_ids: Any, flag: bool) -> Any:
        return torch.full(
            (input_ids.shape[0],), flag, dtype=torch.bool, device=input_ids.device
        )

    def _generated_text(input_ids: Any, limit: int) -> str:
        generated = input_ids[0][prompt_len:]
        if generated.shape[0] == 0:
            return ""
        return tokenizer.decode(
            generated[-limit:].tolist(),
            skip_special_tokens=True,
            errors="ignore",
        )

    class _Terminator(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            text = _generated_text(input_ids, tail_tokens)
            if not text:
                return _stop(input_ids, False)
            return _stop(input_ids, terminator in text)

    class _LineGuard(StoppingCriteria):
        def __init__(self) -> None:
            self.seen_event = False

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            text = _generated_text(input_ids, guard_tail_tokens)
            if not text:
                return _stop(input_ids, False)
            lines = text.split("\n")
            if not self.seen_event:
                for line in lines:
                    if line.strip().upper().startswith("EVENT"):
                        self.seen_event = True
                        break
                else:
                    return _stop(input_ids, False)
            current = lines[-1].strip()
            if not current:
                return _stop(input_ids, False)
            upper = current.upper()
            if upper.startswith("EVENT") or "EVENT".startswith(upper):
                return _stop(input_ids, False)
            return _stop(input_ids, True)

    class _SegmentGuard(StoppingCriteria):
        """段级合法性守卫：当前行若已确定不是合法事件行，立即停止。

        判定规则
        --------

        把当前行按 ``|`` 切成若干段。**除最后一段外，其余段都已写完**；
        最后一段可能还在写（例如 ``EVENT|ME`` 里的 ``ME``）。

        * 第 1 段必须是 ``EVENT``；
        * 第 2 段（动作）必须是 ``MEASURE`` / ``COMMAND`` / ``INTERROGATE``；
        * 第 3 段（方向）必须是 ``IN`` / ``OUT``；
        * 第 4 段起必须是 ``键=值``，键名必须已知。

        .. important::
           **前缀容错只作用于最后一段** —— 模型是逐 token 生成动作名的，
           停在中途时会看到 ``ME`` / ``M`` / ``I`` 这样的片段。
           一旦后面又出现了 ``|``，说明该段已经写完，此时必须严格判定。

        任何一条不满足 ⇒ 当前行是退化行 ⇒ 停止生成。
        """

        @staticmethod
        def _is_prefix_of_any(fragment: str, candidates: Sequence[str]) -> bool:
            """片段是否是某个候选值的前缀。"""
            upper = fragment.upper()
            return any(candidate.startswith(upper) for candidate in candidates)

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            text = _generated_text(input_ids, guard_tail_tokens)
            if not text:
                return _stop(input_ids, False)
            lines = text.split("\n")
            current = lines[-1].strip()
            if not current:
                return _stop(input_ids, False)
            upper = current.upper()
            if not upper.startswith("EVENT"):
                # 行首守卫负责这种情况
                return _stop(input_ids, False)

            parts = current.split("|")
            last_index = len(parts) - 1

            # 第 2 段：动作
            if len(parts) >= 2:
                action = parts[1].strip().upper()
                if action:
                    if action in V2_ACTIONS:
                        pass
                    elif last_index == 1 and self._is_prefix_of_any(
                        action, V2_ACTIONS
                    ):
                        # 动作还在写 —— 继续
                        return _stop(input_ids, False)
                    else:
                        return _stop(input_ids, True)

            # 第 3 段：方向
            if len(parts) >= 3:
                direction = parts[2].strip().upper()
                if direction:
                    if direction in V2_DIRECTIONS:
                        pass
                    elif last_index == 2 and self._is_prefix_of_any(
                        direction, V2_DIRECTIONS
                    ):
                        # 方向还在写 —— 继续
                        return _stop(input_ids, False)
                    else:
                        return _stop(input_ids, True)

            # 第 4 段起：键值
            for index in range(3, len(parts)):
                segment = parts[index].strip()
                if not segment:
                    continue
                key, sep, _ = segment.partition("=")
                key = key.strip().upper()
                if not sep:
                    # 没有 ``=`` —— 只有「最后一段且是某个键的前缀」才合法
                    if last_index == index and self._is_prefix_of_any(
                        segment.upper(), V2_ALL_KEYS
                    ):
                        continue
                    return _stop(input_ids, True)
                if key and key not in V2_ALL_KEYS:
                    return _stop(input_ids, True)
            return _stop(input_ids, False)

    class _CompleteLineStop(StoppingCriteria):
        """**整行完成即停止** —— 在 M2 调用粒度下的关键守卫。

        .. important::
           **为什么需要这个守卫。**

           ``StoppingCriteria`` 只能**停止**生成，**不能撤销**已生成的
           token。因此当模型写完一条合法事件行后继续输出散文
           （实测：``\\n\\n请注意``）或继续写第二行
           （实测：``\\n\\nEVENT|MEAS-``）时，
           「行首守卫 / 段级守卫」虽然**会触发**，
           但违规 token **已经进入** ``input_ids``，
           最终仍会出现在解析结果里（表现为被拒行或噪声行）。

           本守卫的判定时机是「**当前行刚好构成一个完整合法事件行，
           且模型已经写出换行符**」，此时立刻停止 ⇒
           模型**没有机会**再写出多余内容。

           .. warning::
              **必须要求行已换行结束** —— 否则会在行中途误触发：
              ``EVENT|MEASURE|IN|IOA=1`` 本身也是「合法行」
              （``IOA=1`` 是合法整数），但它只是 ``IOA=10001`` 的前缀。
              要求末尾出现换行符即可区分二者。

        判定条件：

        * 生成的文本**以换行符结尾**（当前行已完整）；
        * 最后一个非空行通过 :func:`_v2_line_is_complete`；
        * 且此前尚未触发过（避免多次触发）。
        """

        def __init__(self) -> None:
            self.fired = False

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            if self.fired:
                return _stop(input_ids, False)
            text = _generated_text(input_ids, guard_tail_tokens)
            if not text:
                return _stop(input_ids, False)
            # **行必须已换行结束**，否则可能在行中途误触发
            if not text.endswith("\n"):
                return _stop(input_ids, False)
            lines = text.split("\n")
            # 取最后一个非空行
            current = ""
            for line in reversed(lines):
                if line.strip():
                    current = line.strip()
                    break
            if not current:
                return _stop(input_ids, False)
            if not _v2_line_is_complete(current):
                return _stop(input_ids, False)
            self.fired = True
            return _stop(input_ids, True)

    criteria_list = [_Terminator(), _LineGuard(), _SegmentGuard()]
    if stop_on_complete_line:
        criteria_list.append(_CompleteLineStop())
    return criteria_list
