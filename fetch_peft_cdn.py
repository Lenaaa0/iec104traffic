#!/usr/bin/env python3
"""用 jsDelivr CDN 并行下载 TrafficLLM 的 PEFT 权重（比 raw.githubusercontent 快）。"""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.github.com/repos/ZGC-LLM-Safety/TrafficLLM/git/trees/master?recursive=1"
ROOT = "/root/autodl-tmp/users/zln/workspace/trafficLLM/repo"
CDN = "https://cdn.jsdelivr.net/gh/ZGC-LLM-Safety/TrafficLLM@master/"

# 备用源（按顺序尝试）
HOSTS = [
    CDN,
    "https://fastly.jsdelivr.net/gh/ZGC-LLM-Safety/TrafficLLM@master/",
    "https://raw.githubusercontent.com/ZGC-LLM-Safety/TrafficLLM/master/",
]


def list_targets():
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tree = json.loads(resp.read())["tree"]
    return [
        t for t in tree
        if t["type"] == "blob"
        and t["path"].startswith("models/chatglm2/peft/")
        and t["path"].endswith("pytorch_model.bin")
    ]


def fetch_one(t):
    path = t["path"]
    dest = os.path.join(ROOT, path)
    total = t["size"]
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        return path, "cached"
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    last_err = None
    for host in HOSTS:
        url = host + path
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data = resp.read()
                if len(data) != total:
                    raise IOError(f"size {len(data)} != {total}")
                with open(dest, "wb") as f:
                    f.write(data)
                return path, "ok"
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2 + attempt * 3)
    return path, f"FAIL {last_err}"


def main():
    targets = list_targets()
    print(f"{len(targets)} PEFT weight files", flush=True)
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, t) for t in targets]
        for fut in as_completed(futs):
            path, status = fut.result()
            if status.startswith("FAIL"):
                fail += 1
                print(f"  [FAIL] {path}: {status}", flush=True)
            else:
                ok += 1
                print(f"  [ok {ok}/{len(targets)}] {path.split('/')[-4]}", flush=True)
    print(f"DONE ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
