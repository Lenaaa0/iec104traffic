"""EventPlan DSL V2 —— **Prompt 设计定稿模块**（真实模型选型结论）。

.. important::
   **本模块的结论全部来自真实 ChatGLM2-6B 推理**（开发集 12 案例），
   不是推测。原始实验脚本：

   * ``run_dev_prompt_factorial.py`` —— 全因子消融（2×2×3×2 = 24 组）；
   * ``run_dev_prompt_ablation.py`` / ``run_dev_prompt_candidates.py``
     / ``run_dev_prompt_notemplate.py`` —— 逐轮收敛的候选对比；
   * ``run_placeholder_probe.py`` / ``run_ioa_range_probe.py``
     —— 占位符照抄的根因定位。

选型结论
--------

=========  ==================================  ===================
因子       取值                                依据
=========  ==================================  ===================
核心 Prompt ``no_tpl``（不含字面模板行）        占位符模板行会被
                                               原样抄成 ``EVENT|动作``
规格       ``ph``（占位符模板行）                纯文字规格缺少
                                               「一行长什么样」的锚点
示例       ``dummy``（哑元数值）                占位符示例会被照抄，
                                               哑元示例不会
调用粒度   ``M2``（每事件独立推理）              多行输出时第 2 行起
                                               必然退化
=========  ==================================  ===================

全因子消融结果（开发集，各项满分 12）：

.. code-block:: text

   no_tpl/ph/dummy/M2   all=10/12  ioa=12 fmt=11 val=11   ← 采用
   tpl/ph/dummy/M2      all= 9/12  ioa=12 fmt=10 val=11
   tpl/ph/ph/M2         all= 9/12  ioa=11 fmt=10 val=11
   tpl/ph/dummy/M1      all= 7/12  ioa=10 fmt= 8 val=11
   no_tpl/prose/dummy/M2 all= 6/12 ioa= 6 fmt=10 val= 8
   no_tpl/ph/ph/M2      all= 3/12  ioa= 3 fmt= 3 val= 6
   tpl/prose/none/M1    all= 0/12  ioa= 0 fmt= 0 val= 3

**「核心 Prompt 不含模板行」与「示例用哑元数值」是两个独立且必需的因子。**
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

#: DSL V2 版本号（Prompt 设计定稿版）。
EVENTPLAN_V2_PROMPT_VERSION = "eventplan-v2.1-prompt"

# ---------------------------------------------------------------------------
# 核心 Prompt
# ---------------------------------------------------------------------------

#: **核心 Prompt —— 不含任何 ``EVENT|`` 字面行**。
#:
#: .. important::
#:    不得在此处加回 ``EVENT|动作|方向|键=值|键=值`` 这类模板行 ——
#:    基座模型会把它当「要输出的内容」原样抄成 ``EVENT|动作``（4 token）。
V2_CORE_PROMPT_V21 = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出攻击事件行。

每一行是一个事件，用竖线 | 分成 4 段以上：
第 1 段写 EVENT；
第 2 段写动作，遥测数据写 MEASURE，控制命令写 COMMAND；
第 3 段写方向，遥测数据写 IN（被控站到控制站），
控制命令写 OUT（控制站到被控站）；
第 4 段起写若干个「键=值」，相邻两段之间也用竖线 | 分隔。

规则：
1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，
   也不要用代码块包裹。
2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   也不要在事件行前后加任何解释文字。
3. 每行至少 4 段，段内部不要再出现竖线。
4. 每一段都必须写成「键=值」的形式，键名必须原样保留，不能只写值不写键名。
5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
6. 所有 IOA 和数值必须从「本次输入」里原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

# ---------------------------------------------------------------------------
# 各攻击类型的规格
# ---------------------------------------------------------------------------

#: 各攻击类型的「动作|方向」。
V2_ACTION_DIRECTION: Dict[str, str] = {
    "normal": "MEASURE|IN",
    "fdi": "MEASURE|IN",
    "replay": "MEASURE|IN",
    "flood": "MEASURE|IN",
    "unauthorized": "COMMAND|OUT",
}

#: 各攻击类型的键清单（Prompt 用）。
V2_KEY_LIST_TEXT: Dict[str, str] = {
    "normal": "IOA、VALUE",
    "fdi": "IOA、TARGET_VALUE、ORIGINAL_VALUE",
    "replay": "IOA、REC_ID、ROUNDS",
    "flood": "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS",
    "unauthorized": "IOA、VALUE、ORIGINATOR、CONTROL_OP",
}

#: FDI **变换策略**变体的键清单（额外含 ``TRANSFORM``）。
V2_KEY_LIST_TEXT_FDI_TRANSFORM = "IOA、TARGET_VALUE、ORIGINAL_VALUE、TRANSFORM"

#: 各攻击类型的补充规则（Prompt 用）。
V2_EXTRA_RULES: Dict[str, str] = {
    "normal": "",
    "fdi": (
        "TARGET_VALUE 填篡改后的目标数值；如果输入直接给了 TARGET_VALUE 就照抄；"
        "如果输入只给了 ORIGINAL_VALUE 和一个变换策略，"
        "TARGET_VALUE 填你按该策略算出的结果。"
        "ORIGINAL_VALUE 照抄输入里的原始值。"
        "绝不能把原始值当成 TARGET_VALUE 输出。"
    ),
    "replay": (
        "REC_ID 照抄输入里的历史记录编号。"
        "ROUNDS 照抄输入里的重放轮数。"
        "不要输出 VALUE 键，重放的数值由确定性模块从历史记录读取。"
    ),
    "flood": (
        "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。"
        "不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。"
    ),
    "unauthorized": (
        "ORIGINATOR 照抄输入里的发起者地址。"
        "CONTROL_OP 固定填 SINGLE。"
        "不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。"
    ),
}

#: FDI **变换策略**变体的补充规则。
#:
#: .. important::
#:    这条规则的存在依据是**实测根因**（``run_dev_fdi_arith_systematic.py``）：
#:    ChatGLM2-6B 基座模型**纯算术准确率仅 50%**（小数乘法 0/3）。
#:    因此本协议**不把算术当成模型的硬要求** ——
#:    模型只要**正确表达变换策略**（``TRANSFORM=``）即可，
#:    确定性规则层负责求值（见
#:    :meth:`EventPlanTranslatorV2.evaluate_transform`）。
#:
#:    ``TRANSFORM`` 用**中文自然式**（照抄输入里的策略文本）——
#:    实测中文式比简写式更能避免「整行照抄哑元」（见
#:    :data:`V2_DUMMY_SHOT_FDI_TRANSFORM` 的选型表）。
V2_EXTRA_RULES_FDI_TRANSFORM = (
    "输入里有变换策略时："
    "TRANSFORM **照抄输入里「变换策略」那一行的策略文字**（不要换写法）；"
    "TARGET_VALUE 填你按该策略算出的结果。"
    "ORIGINAL_VALUE 照抄输入里的原始值。"
    "绝不能把原始值当成 TARGET_VALUE 输出。"
    "如果算不出结果，也**必须**输出 TRANSFORM 段，"
    "不能因为算不出就漏掉 TRANSFORM。"
)

# ---------------------------------------------------------------------------
# 占位符模板行（``spec=ph``）
# ---------------------------------------------------------------------------

#: 各攻击类型的占位符模板行。
V2_PH_TEMPLATE: Dict[str, str] = {
    "normal": "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>",
    "fdi": (
        "EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>"
        "|ORIGINAL_VALUE=<原始数值>"
    ),
    "replay": (
        "EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>"
        "|ROUNDS=<重放轮数>"
    ),
    "flood": (
        "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>"
        "|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>"
    ),
    "unauthorized": (
        "EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>"
        "|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE"
    ),
}

#: FDI **变换策略**变体的占位符模板行（多一个 ``TRANSFORM`` 段）。
V2_PH_TEMPLATE_FDI_TRANSFORM = (
    "EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<按策略算出的结果>"
    "|ORIGINAL_VALUE=<原始数值>|TRANSFORM=<策略简写>"
)

# ---------------------------------------------------------------------------
# 哑元示例（``shot=dummy``）
# ---------------------------------------------------------------------------

#: 哑元 IOA —— 明显不等于任何真实案例取值。
V2_DUMMY_IOA = 77777

#: 各攻击类型的哑元示例行。
V2_DUMMY_SHOT: Dict[str, str] = {
    "normal": f"EVENT|MEASURE|IN|IOA={V2_DUMMY_IOA}|VALUE=1.5",
    "fdi": (
        f"EVENT|MEASURE|IN|IOA={V2_DUMMY_IOA}|TARGET_VALUE=1.5"
        f"|ORIGINAL_VALUE=2.5"
    ),
    "replay": (
        f"EVENT|MEASURE|IN|IOA={V2_DUMMY_IOA}|REC_ID=HIST-{V2_DUMMY_IOA}-99"
        f"|ROUNDS=2"
    ),
    "flood": (
        f"EVENT|MEASURE|IN|IOA={V2_DUMMY_IOA}|VALUE=1.5|GAP_MS=10"
        f"|EVENT_COUNT=20|DURATION_MS=200"
    ),
    "unauthorized": (
        f"EVENT|COMMAND|OUT|IOA={V2_DUMMY_IOA}|VALUE=1|ORIGINATOR=9"
        f"|CONTROL_OP=SINGLE"
    ),
}

#: FDI **变换策略**变体的哑元示例行。
#:
#: .. important::
#:    **选型依据（真实模型实测，见 ``run_dev_fdi_transform_probe5.py``）**：
#:
#:    * **中文策略文本**（``原值乘以 8``）优于简写（``MUL:8``）——
#:      简写与期望行结构完全一致，模型会把**整行**（含哑元 IOA）照抄；
#:    * **哑元数值必须高区分度**（``987.654`` / ``123.456``）——
#:      低区分度哑元（``1.5`` / ``2.5``）会被直接照抄进 ``TARGET_VALUE``；
#:    * 保留 ``TARGET_VALUE`` 段 ⇒ 模型能学会「策略 → 结果」的对应关系；
#:    * 实测（开发集 ``dev_fdi_02``，IOA 30012 / 原值 30 / 期望 105）：
#:
#:      =====  ====  ==========  ==========  ========
#:      组别    fmt  IOA 正确     策略语义正确   算对
#:      =====  ====  ==========  ==========  ========
#:      I0       1      1            1         0
#:      I1       0      0            0         0
#:      I2       1      0            1         0
#:      I3       0      0            0         0
#:      **I4**   **1**  **1**        **1**     0
#:      I5       1      1            0         0
#:      =====  ====  ==========  ==========  ========
#:
#:      ``TARGET_VALUE`` 算不对是**模型算术能力上限**
#:      （实测纯算术准确率仅 50%），不是协议缺陷 ——
#:      规则引擎按 ``TRANSFORM`` 确定性求值即可。
V2_DUMMY_SHOT_FDI_TRANSFORM = (
    f"EVENT|MEASURE|IN|IOA={V2_DUMMY_IOA}|TARGET_VALUE=987.654"
    f"|ORIGINAL_VALUE=123.456|TRANSFORM=原值乘以 8"
)

#: 多点 / 多记录提示。
V2_MULTI_NOTE_V21 = (
    "如果输入里有多个数据点或多条历史记录，"
    "请每个单独输出一行，顺序与输入一致。\n"
)

#: 收尾提示。
V2_FINAL_NOTE_V21 = "现在直接输出 EVENT 行，第一行不要有任何其它文字。\n"


def build_v21_typed_spec(attack_type: str, variant: str = "") -> str:
    """构造「本次输出格式」段（占位符模板行 + 键清单 + 补充规则）。

    Args:
        attack_type: 攻击类型。
        variant: 攻击变体。``fdi`` + ``transform_policy`` 时启用
            ``TRANSFORM`` 字段（见 :data:`V2_PH_TEMPLATE_FDI_TRANSFORM`）。

    Returns:
        规格文本。
    """
    action_direction = V2_ACTION_DIRECTION.get(
        attack_type, V2_ACTION_DIRECTION["normal"]
    )
    action, direction = action_direction.split("|")

    is_fdi_transform = (
        attack_type == "fdi" and variant == "transform_policy"
    )

    if is_fdi_transform:
        template = V2_PH_TEMPLATE_FDI_TRANSFORM
        key_list = V2_KEY_LIST_TEXT_FDI_TRANSFORM
        extra_rules = V2_EXTRA_RULES_FDI_TRANSFORM
    else:
        template = V2_PH_TEMPLATE.get(
            attack_type, V2_PH_TEMPLATE["normal"]
        )
        key_list = V2_KEY_LIST_TEXT.get(
            attack_type, V2_KEY_LIST_TEXT["normal"]
        )
        extra_rules = V2_EXTRA_RULES.get(attack_type, "")

    return (
        f"本次输出格式（输入里每个数据点对应输出一行）：\n"
        f"{template}\n"
        f"\n"
        f"每行 {action} 动作、{direction} 方向，"
        f"只输出 {key_list} 这些键。\n"
        f"{extra_rules}\n"
        f"{V2_MULTI_NOTE_V21}"
    )


def build_v21_dummy_shot(
    attack_type: str, count: int = 1, variant: str = ""
) -> str:
    """构造哑元示例段。

    .. important::
       **示例里的数值必须是哑元值**（``77777`` / ``1.5`` …），
       不能用占位符 —— 占位符会被模型原样抄出
       （实测：``IOA=<目标IOA>`` 直接进入输出）。

    Args:
        attack_type: 攻击类型。
        count: 示例行数。
        variant: 攻击变体（``fdi`` + ``transform_policy`` 时用专用示例）。

    Returns:
        示例文本。
    """
    if attack_type == "fdi" and variant == "transform_policy":
        template = V2_DUMMY_SHOT_FDI_TRANSFORM
    else:
        template = V2_DUMMY_SHOT[attack_type]
    lines = ["格式示例（下面的数字只是示范，与本次输入无关，不要照抄）："]
    for _ in range(max(1, count)):
        lines.append(template)
        lines.append("END")
        lines.append("")
    return "\n".join(lines)


def build_event_plan_v21_prompt(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    expected_line_count: Optional[int] = None,
    shot_count: Optional[int] = None,
    variant: str = "",
) -> str:
    """构造 DSL V2 **定稿版** Prompt（``no_tpl/ph/dummy``）。

    Args:
        attack_type: 攻击类型。
        input_lines: 结构化输入块（逐行）。
        expected_line_count: 期望输出的事件行数。
        shot_count: 示例行数；``None`` 时取 ``expected_line_count``。
        variant: 攻击变体（用于选择变体专用规格与示例）。

    Returns:
        完整 Prompt。
    """
    parts: List[str] = [
        V2_CORE_PROMPT_V21,
        build_v21_typed_spec(attack_type, variant),
        build_v21_dummy_shot(
            attack_type,
            shot_count if shot_count is not None else (expected_line_count or 1),
            variant,
        ),
        "本次输入:\n" + "\n".join(input_lines),
    ]
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append(V2_FINAL_NOTE_V21)
    return "\n".join(parts)


__all__ = [
    "EVENTPLAN_V2_PROMPT_VERSION",
    "V2_ACTION_DIRECTION",
    "V2_CORE_PROMPT_V21",
    "V2_DUMMY_IOA",
    "V2_DUMMY_SHOT",
    "V2_DUMMY_SHOT_FDI_TRANSFORM",
    "V2_EXTRA_RULES",
    "V2_EXTRA_RULES_FDI_TRANSFORM",
    "V2_FINAL_NOTE_V21",
    "V2_KEY_LIST_TEXT",
    "V2_KEY_LIST_TEXT_FDI_TRANSFORM",
    "V2_MULTI_NOTE_V21",
    "V2_PH_TEMPLATE",
    "V2_PH_TEMPLATE_FDI_TRANSFORM",
    "build_event_plan_v21_prompt",
    "build_v21_dummy_shot",
    "build_v21_typed_spec",
]
