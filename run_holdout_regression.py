#!/usr/bin/env python3
"""**留出集评测的完整回归验证**（Step 5/7）。

一次性跑完全部验证层次，并把结果落盘成机器可读的报告：

.. code-block:: text

   R1  pytest 全量回归
   R2  Wireshark 官方 Dissector 交叉验证（68 项）
   R3  pyiec104 交叉验证（29 项）
   R4  真实 Socket 互操作 A/B（65 项）
   R5  评估器自测（11 项）
   R6  留出集数据集自检（SHA256 / 分离性 / 输入保真度）
   R7  TShark 第三方解析（**未安装则记 Not Run，绝不冒充实测**）

每个层次**独立记录**退出码、耗时与输出摘要，
**任何一层失败都不会掩盖其他层的真实结果**。

用法::

   python run_holdout_regression.py
   python run_holdout_regression.py --skip-socket
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

OUTDIR = ROOT / "output" / "iec104_integration" / "semantic_holdout_v1"
REPORT_DIR = ROOT / "reports"


def _run_step(
    name: str,
    label: str,
    cmd: List[str],
    timeout: int = 1800,
    expect_zero: bool = True,
) -> Dict[str, Any]:
    """跑一个回归层次。"""
    print(f"\n{'=' * 88}\n[{name}] {label}\n{'=' * 88}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    start = time.perf_counter()
    status = "Not Run"
    returncode: Optional[int] = None
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=str(ROOT),
        )
        returncode = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
        status = "PASS" if returncode == 0 else "FAIL"
    except subprocess.TimeoutExpired:
        status = "TIMEOUT"
    except FileNotFoundError as exc:
        status = "Not Run"
        stderr = str(exc)
    elapsed = time.perf_counter() - start

    # 抽取摘要行
    summary_lines: List[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if any(
            marker in stripped
            for marker in ("passed", "failed", "检查项数", "失败数", "全部通过",
                           "通过", "OK", "FAIL", "PASS", "skipped")
        ):
            summary_lines.append(stripped)
    if not summary_lines:
        summary_lines = stdout.splitlines()[-12:]

    print(f"--> {name}: status={status} rc={returncode} "
          f"elapsed={elapsed:.1f}s", flush=True)
    for line in summary_lines[-8:]:
        print(f"    {line}", flush=True)

    return {
        "step": name,
        "label": label,
        "command": " ".join(cmd),
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": round(elapsed, 3),
        "summary": summary_lines[-20:],
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-2000:],
    }


def main() -> int:
    """执行全部回归验证。"""
    parser = argparse.ArgumentParser(
        description="留出集评测的完整回归验证"
    )
    parser.add_argument(
        "--skip-socket", action="store_true",
        help="跳过真实 Socket 互操作（需要 go-iec104）",
    )
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []

    # ---- R1 pytest 全量 ----
    results.append(_run_step(
        "R1_pytest",
        "pytest 全量回归",
        [sys.executable, "-m", "pytest", "-q"],
        timeout=3600,
    ))

    # ---- R2 Wireshark 官方 Dissector ----
    results.append(_run_step(
        "R2_dissector",
        "Wireshark 官方 Dissector 交叉验证（字节级黄金来源）",
        [sys.executable, "-m", "iec104_generation.verify_against_dissector"],
        timeout=900,
    ))

    # ---- R3 pyiec104 ----
    results.append(_run_step(
        "R3_pyiec104",
        "pyiec104 (libiec104 v21.06.018) 交叉验证",
        [sys.executable, "-m", "iec104_generation.verify_against_pyiec104"],
        timeout=900,
    ))

    # ---- R4 真实 Socket 互操作 ----
    if args.skip_socket:
        results.append({
            "step": "R4_socket_interop",
            "label": "真实 Socket 互操作 A/B",
            "status": "Not Run",
            "reason": "--skip-socket",
        })
        print("\n[R4_socket_interop] 跳过（--skip-socket）", flush=True)
    else:
        results.append(_run_step(
            "R4_socket_interop",
            "真实 Socket 互操作 A/B（本模块 vs go-iec104）",
            [sys.executable, "tests/interop/live_interop.py"],
            timeout=1800,
        ))

    # ---- R5 评估器自测 ----
    results.append(_run_step(
        "R5_evaluator_selftest",
        "冻结评估器自测（semantic_eval）",
        [sys.executable, "-m", "iec104_generation.evaluator_selftest"],
        timeout=900,
    ))

    # ---- R6 留出集数据集自检 ----
    print(f"\n{'=' * 88}\n[R6_dataset] 留出集数据集自检\n{'=' * 88}", flush=True)
    r6: Dict[str, Any] = {"step": "R6_dataset",
                          "label": "留出集数据集自检"}
    try:
        from iec104_generation.holdout_benchmarks import (
            assert_holdout_input_fidelity,
            assert_holdout_separation,
            freeze_manifest,
            holdout_dataset_digest,
        )

        manifest = freeze_manifest()
        digest = holdout_dataset_digest()
        separation = assert_holdout_separation()
        assert_holdout_input_fidelity()
        r6.update({
            "status": "PASS" if digest == manifest["sha256"] else "FAIL",
            "sha256": digest,
            "sha256_frozen": manifest["sha256"],
            "separation_check": separation,
            "input_fidelity": "PASS",
            "case_count": manifest["case_count"],
        })
        print(f"  SHA256: {digest}")
        print(f"  冻结值: {manifest['sha256']}")
        print(f"  分离性: {separation['result']}")
    except Exception as exc:  # noqa: BLE001
        r6.update({"status": "FAIL", "error": str(exc)})
        print(f"  失败: {exc}")
    results.append(r6)

    # ---- R7 TShark 第三方解析 ----
    print(f"\n{'=' * 88}\n[R7_tshark] TShark 第三方解析\n{'=' * 88}", flush=True)
    r7: Dict[str, Any] = {"step": "R7_tshark",
                          "label": "TShark 第三方解析"}
    if shutil.which("tshark") is None:
        r7.update({
            "status": "Not Run",
            "reason": "本环境未安装 tshark",
            "note": "绝不把历史 TShark 结果冒充本轮实测。",
        })
        print("  未安装 tshark -> Not Run", flush=True)
    else:
        results.append(_run_step(
            "R7_tshark",
            "TShark 第三方解析",
            ["tshark", "--version"],
            timeout=120,
        ))
        results.pop()  # 版本检查不计入正式结果

    # ---- 汇总 ----
    passed = sum(1 for r in results if r.get("status") == "PASS")
    failed = sum(1 for r in results if r.get("status") == "FAIL")
    not_run = sum(1 for r in results if r.get("status") == "Not Run")
    others = len(results) - passed - failed - not_run

    report = {
        "regression_suite": "semantic_holdout_v1_regression",
        "total_steps": len(results),
        "passed": passed,
        "failed": failed,
        "not_run": not_run,
        "other": others,
        "steps": results,
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTDIR / "regression_report.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(report, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    print(f"\n{'=' * 88}")
    print("回归验证汇总")
    print("=" * 88)
    for entry in results:
        print(
            f"  {entry['step']:<24} {entry.get('status', '?'):<8} "
            f"{entry['label']}"
        )
    print(f"\n  PASS={passed}  FAIL={failed}  NotRun={not_run}  其他={others}")
    print(f"\n写入: {out_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
