#!/usr/bin/env python3
"""下载 TrafficLLM 仓库中的 PEFT checkpoints（models/chatglm2/peft/**）。"""
import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW = "https://raw.githubusercontent.com/ZGC-LLM-Safety/TrafficLLM/master/"
ROOT = "/root/autodl-tmp/users/zln/workspace/trafficLLM/repo"
TREE = "/root/autodl-tmp/users/zln/workspace/trafficLLM/tree.json"

# PEFT checkpoint 需要的文件（跳过 optimizer/scheduler 等大文件）
WANT = {
    "pytorch_model.bin",
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "trainer_state.json",
    "training_args.bin",
}


def fetch(item):
    path = item["path"]
    dest = os.path.join(ROOT, path)
    if os.path.exists(dest) and os.path.getsize(dest) == item["size"]:
        return path, "cached", item["size"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = RAW + urllib.parse.quote(path)
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) != item["size"]:
                raise IOError(f"size {len(data)} != {item['size']}")
            with open(dest, "wb") as f:
                f.write(data)
            return path, "ok", len(data)
        except Exception as e:  # noqa: BLE001
            if attempt == 7:
                return path, f"FAIL {e}", 0
            time.sleep(2 + attempt * 2)
    return path, "unknown", 0


def main():
    with open(TREE, encoding="utf-8") as f:
        tree = json.load(f)["tree"]
    targets = [
        t for t in tree
        if t["type"] == "blob"
        and t["path"].startswith("models/chatglm2/peft/")
        and os.path.basename(t["path"]) in WANT
    ]
    total = sum(t["size"] for t in targets)
    print(f"{len(targets)} files, {total/1e6:.1f} MB", flush=True)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch, t) for t in targets]
        for fut in as_completed(futs):
            path, status, n = fut.result()
            if status.startswith("FAIL") or status == "unknown":
                fail += 1
                print(f"  [FAIL] {path}: {status}", flush=True)
            else:
                ok += 1
    print(f"DONE ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
