"""诊断探针 VI：**机制定性** —— 模型到底在抄哪一个来源。

.. important::
   已排除的解释（探针 I~V）：

   ====================  ==================================================
   假设                   排除依据
   ====================  ==================================================
   停止准则提前截断        有/无停止准则输出**逐字节相同**
   贪心解码不确定          同 Prompt 连续 3 次输出**逐字节相同**
   跨调用状态污染          **全新进程**孤立复现同样错误
   分词差异                ``10001``/``40000`` 均为 6 token，结构相同
   fp16 数值精度           **fp32 输出与 fp16 逐字节相同**（24/25）
   ====================  ==================================================

   剩下的问题是**机制**：模型在「输入值 / 格式模板 / 示例值」三个来源之间
   选错了。Prompt 里有三个可抄的数字来源：

   1. **格式模板** —— ``IOA=<目标IOA>|VALUE=<测量值>``
      （模型对 ``40000`` 抄了它）；
   2. **格式示例** —— ``IOA=77777|VALUE=1.5``
      （模型对 ``40001``~``40005`` 抄了它）；
   3. **本次输入** —— ``数据点1: IOA=40001|VALUE=230.5``
      （正确时应抄它）。

   本探针用**单变量替换**逐一定位：
   * **E1** —— 改示例 IOA（``77777`` -> ``11111``/``22222``/...），
     看失败是否**跟着示例走**；
   * **E2** —— 去掉示例行，看 4xxxx 是否恢复正常；
   * **E3** —— 把示例换成一个与输入**无关但正常**的 IOA（``88888``）；
   * **E4** —— 保持示例不变，**逐位**测试 4xxxx / 7xxxx 的全部尾数。

   若失败**跟着示例走** ⇒ 属「copy-from-context 的来源归属错误」
   （真实能力边界）；若失败**跟着输入首位走** ⇒ 属特定数字的模式化缺陷。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def _run(backend: ChatGLM2Backend, prompt: str, max_new_tokens: int = 200):
    """跑一次推理。"""
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    latency = time.perf_counter() - start
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return model.process_response(decoded), round(latency, 4)


def _template(input_line: str, example_ioa: Optional[str],
              example_value: str = "1.5") -> str:
    """构造一个**可控的** Prompt 变体（其余部分与 v2.1 完全一致）。"""
    example_block = (
        f"格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
        f"EVENT|MEASURE|IN|IOA={example_ioa}|VALUE={example_value}\nEND\n"
        if example_ioa
        else ""
    )
    return (
        "你是 IEC 60870-5-104 攻击事件规划器。\n"
        "根据下面的输入，输出攻击事件行。\n\n"
        "每一行是一个事件，用竖线 | 分成 4 段以上：\n"
        "第 1 段写 EVENT；\n"
        "第 2 段写动作，遥测数据写 MEASURE，控制命令写 COMMAND；\n"
        "第 3 段写方向，遥测数据写 IN（被控站到控制站），\n"
        "控制命令写 OUT（控制站到被控站）；\n"
        "第 4 段起写若干个「键=值」，相邻两段之间也用竖线 | 分隔。\n\n"
        "规则：\n"
        "1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，\n"
        "   也不要用代码块包裹。\n"
        "2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，\n"
        "   也不要在事件行前后加任何解释文字。\n"
        "3. 每行至少 4 段，段内部不要再出现竖线。\n"
        "4. 每一段都必须写成「键=值」的形式，键名必须原样保留，不能只写值不写键名。\n"
        "5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。\n"
        "6. 所有 IOA 和数值必须从「本次输入」里原样抄写：不要沿用示例里的编号，\n"
        "   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。\n"
        "7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。\n\n"
        "本次输出格式（输入里每个数据点对应输出一行）：\n"
        "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>\n\n"
        "每行 MEASURE 动作、IN 方向，只输出 IOA、VALUE 这些键。\n\n"
        "如果输入里有多个数据点或多条历史记录，请每个单独输出一行，顺序与输入一致。\n\n"
        f"{example_block}\n"
        "本次输入:\n"
        f"{input_line}\n"
        "本次共需输出 1 行事件。\n\n"
        "现在直接输出 EVENT 行，第一行不要有任何其它文字。\n"
    )


def _classify(raw: str, ioa: int, value: float, example_ioa: Optional[str]) -> str:
    """归类模型输出到底抄了哪个来源。"""
    if f"IOA={ioa}" in raw and str(value) in raw:
        return "CORRECT"
    if "<目标IOA>" in raw or "<测量值>" in raw:
        return "COPIED_TEMPLATE"
    if example_ioa and f"IOA={example_ioa}" in raw:
        return "COPIED_EXAMPLE"
    return "OTHER"


def main() -> int:
    """运行机制定性探针。"""
    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=200,
        do_sample=False,
    )
    backend._load()
    patch_chatglm_generation(type(backend._model))

    results: List[Dict[str, Any]] = []

    def probe(tag: str, ioa: int, value: float, example_ioa: Optional[str],
              group: str) -> None:
        line = f"数据点1: IOA={ioa}|VALUE={value}"
        if example_ioa is None:
            prompt = _template(line, None)
        else:
            prompt = _template(line, example_ioa)
        raw, latency = _run(backend, prompt)
        kind = _classify(raw, ioa, value, example_ioa)
        results.append(
            {"group": group, "tag": tag, "ioa": ioa, "value": value,
             "example_ioa": example_ioa, "raw": raw, "kind": kind,
             "latency": latency}
        )
        print(
            f"  {group:<24} {tag:<26} ioa={ioa:<8} ex={str(example_ioa):<7} "
            f"{kind:<16} raw={raw[:56]!r}"
        )

    print("=== E1 示例 IOA 是否决定失败 ===")
    for example_ioa in ("77777", "11111", "22222", "33333", "88888"):
        probe(f"ex_{example_ioa}", 40001, 230.5, example_ioa, "E1_example_ioa")

    print("\n=== E2 去掉示例行 ===")
    for ioa in (40000, 40001, 40002, 10001, 70000):
        probe(f"noex_{ioa}", ioa, 230.5, None, "E2_no_example")

    print("\n=== E3 示例换 88888，测试各首位 ===")
    for ioa in (40001, 70001, 10001, 60001, 50001):
        probe(f"ex88888_{ioa}", ioa, 230.5, "88888", "E3_ex_88888")

    print("\n=== E4 4xxxx 逐位扫描（示例 77777）===")
    for ioa in range(40000, 40010):
        probe(f"scan_{ioa}", ioa, 230.5, "77777", "E4_4xxxx")

    print("\n=== E5 7xxxx 逐位扫描（示例 77777）===")
    for ioa in range(70000, 70010):
        probe(f"scan_{ioa}", ioa, 230.5, "77777", "E5_7xxxx")

    print("\n=== E6 含 4/7 的其他位置（4x、x4、x7、7x）===")
    for ioa in (14000, 40000, 10400, 10040, 10700, 10070, 24000, 20400,
                34000, 30400, 64000, 60400, 84000, 80400, 94000, 90400):
        probe(f"pos_{ioa}", ioa, 230.5, "77777", "E6_position")

    print("\n=== 汇总 ===")
    summary: Dict[str, Dict[str, int]] = {}
    for entry in results:
        summary.setdefault(entry["group"], {}).setdefault(entry["kind"], 0)
        summary[entry["group"]][entry["kind"]] += 1
    for group, counts in summary.items():
        print(f"  {group:<24} {counts}")

    out_path = (
        ROOT / "output" / "iec104_integration" / "_probe_mechanism.json"
    )
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump({"summary": summary, "results": results},
                  fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
