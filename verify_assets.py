#!/usr/bin/env python3
"""校验 TrafficLLM 复现所需的基础模型与数据集资产完整性。"""
import glob
import json
import os
import sys

BASE_MODEL = "models/chatglm2/chatglm2-6b"
DATA_ROOT = "datasets"

# 基础模型必需文件
REQUIRED_MODEL_FILES = [
    "config.json",
    "configuration_chatglm.py",
    "modeling_chatglm.py",
    "quantization.py",
    "tokenization_chatglm.py",
    "tokenizer.model",
    "tokenizer_config.json",
    "pytorch_model.bin.index.json",
]

# 数据集目录 -> 必须包含的文件
EXPECTED_DATASETS = {
    "instructions": ["instruction.json"],
    "ustc-tfc-2016": [
        "ustc-tfc-2016_detection_packet_test.json",
        "ustc-tfc-2016_detection_packet_train.json",
        "ustc-tfc-2016_label.json",
    ],
    "csic-2010": [
        "csic-2010_detection_packet_test.json",
        "csic-2010_detection_packet_train.json",
        "csic-2010_label.json",
    ],
    "iscx-botnet-2014": [
        "iscx-botnet_detection_packet_test.json",
        "iscx-botnet_detection_packet_train.json",
        "iscx-botnet_label.json",
    ],
    "iscx-vpn-2016": [
        "iscx-vpn-2016_detection_packet_test.json",
        "iscx-vpn-2016_detection_packet_train.json",
        "iscx-vpn-2016_label.json",
    ],
    "iscx-tor-2016": [
        "iscx-tor-2016_detection_packet_test.json",
        "iscx-tor-2016_detection_packet_train.json",
        "iscx-tor-2016_label.json",
    ],
    "dapt-2020": [
        "dapt-2020_detection_packet_test.json",
        "dapt-2020_detection_packet_train.json",
        "dapt-2020_label.json",
    ],
    "dohbrw-2020": [
        "dohbrw-2020_detection_packet_test.json",
        "dohbrw-2020_detection_packet_train.json",
        "dohbrw-2020_label.json",
    ],
    "app53-2023": [
        "app53-2023_detection_packet_test.json",
        "app53-2023_detection_packet_train.json",
        "app53-2023_label.json",
    ],
    "cstnet-2023": [
        "cstnet-2023_detection_packet_test.json",
        "cstnet-2023_detection_packet_train.json",
        "cstnet-2023_label.json",
    ],
    "cw100-2018-2024": [
        "cw100-2018_detection_packet_test.json",
        "cw100-2018_detection_packet_train.json",
        "cw100-2018_label.json",
        "cw100-2024_detection_packet_test.json",
        "cw100-2024_detection_packet_train.json",
        "cw100-2024_label.json",
    ],
}


def check_model():
    print("--- 基础模型 ---")
    ok = True
    for f in REQUIRED_MODEL_FILES:
        p = os.path.join(BASE_MODEL, f)
        if os.path.exists(p):
            print(f"  OK   {f}")
        else:
            print(f"  MISS {f}")
            ok = False

    shards = sorted(glob.glob(os.path.join(BASE_MODEL, "pytorch_model-*.bin")))
    if len(shards) == 7:
        total = sum(os.path.getsize(s) for s in shards)
        print(f"  OK   7 个权重分片, 合计 {total/1e9:.2f} GB")
    else:
        print(f"  MISS 权重分片: 找到 {len(shards)}/7")
        ok = False
    return ok


def check_datasets():
    print("--- 数据集 ---")
    ok = True
    for sub, files in EXPECTED_DATASETS.items():
        for f in files:
            p = os.path.join(DATA_ROOT, sub, f)
            if not os.path.exists(p):
                print(f"  MISS {sub}/{f}")
                ok = False
                continue
            size = os.path.getsize(p)
            if size < 20:
                print(f"  BAD  {sub}/{f} ({size} B, 内容异常)")
                ok = False
                continue
            if f.endswith("_label.json"):
                try:
                    data = json.load(open(p, encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    print(f"  BAD  {sub}/{f} JSON 解析失败: {e}")
                    ok = False
                    continue
                if not isinstance(data, dict) or not data:
                    print(f"  BAD  {sub}/{f} 不是合法的标签映射: {data}")
                    ok = False
                    continue
                if "RequestId" in data or "Message" in data:
                    print(f"  BAD  {sub}/{f} 是下载错误响应而非标签文件")
                    ok = False
                    continue
            print(f"  OK   {sub}/{f} ({size/1e6:.2f} MB)")
    return ok


def check_peft():
    print("--- PEFT checkpoints ---")
    ok = True
    cks = sorted(glob.glob("models/chatglm2/peft/*/checkpoint*/pytorch_model.bin"))
    if not cks:
        print("  MISS 未找到任何 PEFT 权重")
        return False
    for c in cks:
        size = os.path.getsize(c)
        if size != 7340861:
            print(f"  BAD  {c} ({size} B, 期望 7340861)")
            ok = False
        else:
            print(f"  OK   {c.replace('models/chatglm2/peft/', '')}")
    return ok


def check_deps():
    """校验官方 requirements.txt 中的依赖是否齐备且版本正确。"""
    print("--- Python 依赖 ---")
    ok = True
    # 包名 -> (import 名, 期望版本或 None 表示只要求存在)
    deps = [
        ("torch", "torch", None),
        ("transformers", "transformers", "4.30.2"),
        ("tokenizers", "tokenizers", None),
        ("scikit-learn", "sklearn", None),
        ("tqdm", "tqdm", None),
        ("sentencepiece", "sentencepiece", None),
        ("protobuf", "google.protobuf", None),
        ("accelerate", "accelerate", None),
        ("gradio", "gradio", None),
        ("mdtex2html", "mdtex2html", None),
        ("sse-starlette", "sse_starlette", None),
        ("streamlit", "streamlit", None),
        ("scapy", "scapy", None),
        ("flowcontainer", "flowcontainer", None),
        ("cpm-kernels", "cpm_kernels", None),
    ]
    for dist, mod, want in deps:
        try:
            import importlib
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            print(f"  MISS {dist} (import {mod} 失败)")
            ok = False
            continue
        if want:
            try:
                import importlib.metadata as md
                ver = md.version(dist)
            except Exception:  # noqa: BLE001
                ver = "unknown"
            if ver != want:
                print(f"  BAD  {dist} 版本 {ver} != {want}")
                ok = False
                continue
            print(f"  OK   {dist}=={ver}")
        else:
            print(f"  OK   {dist}")
    return ok


if __name__ == "__main__":
    print("=" * 60)
    print("TrafficLLM 资产完整性校验")
    print("=" * 60)
    m = check_model()
    print()
    d = check_datasets()
    print()
    p = check_peft()
    print()
    e = check_deps()
    print()
    if m and d and p and e:
        print("全部资产校验通过 ✓")
        sys.exit(0)
    print("存在缺失或损坏的资产 ✗")
    sys.exit(1)
