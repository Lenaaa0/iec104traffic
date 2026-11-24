#!/usr/bin/env python3
"""用 codeload 的 range 请求并行下载 PEFT 的 pytorch_model.bin（比 raw 快）。"""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.github.com/repos/ZGC-LLM-Safety/TrafficLLM/git/trees/master?recursive=1"
ROOT = "/root/autodl-tmp/users/zln/workspace/trafficLLM/repo"
# 可用的 CDN：codeload 支持 Range
HOSTS = [
    "https://codeload.github.com/ZGC-LLM-Safety/TrafficLLM/tar.gz/refs/heads/master",
    "https://raw.githubusercontent.com/ZGC-LLM-Safety/TrafficLLM/master",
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


def download_range(url, dest, total, chunk=4 * 1024 * 1024):
    """分段 range 下载以支持并发与断点续传。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        return dest, "cached", total

    parts = []
    offset = 0
    while offset < total:
        end = min(offset + chunk, total) - 1
        parts.append((offset, end))
        offset = end + 1

    def fetch(rng):
        start, end = rng
        for attempt in range(6):
            try:
                req = urllib.request.Request(
                    url, headers={
                        "User-Agent": "Mozilla/5.0",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)}")
                return start, data
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(1 + attempt)

    chunks = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch, r) for r in parts]
        for fut in as_completed(futs):
            start, data = fut.result()
            chunks[start] = data

    with open(dest, "wb") as f:
        for start, _ in parts:
            f.write(chunks[start])
    return dest, "ok", os.path.getsize(dest)


def main():
    targets = list_targets()
    print(f"{len(targets)} PEFT weights", flush=True)
    ok = fail = 0
    for t in targets:
        dest = os.path.join(ROOT, t["path"])
        done = False
        for host in HOSTS:
            try:
                url = host + "/" + t["path"] if "raw" in host else host
                if "codeload" in host:
                    # codeload 只提供 tar 包，无法对单文件做 range
                    continue
                _, status, n = download_range(url, dest, t["size"])
                if n == t["size"]:
                    ok += 1
                    print(f"  [ok] {t['path']}", flush=True)
                    done = True
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  [retry] {t['path']}: {e}", flush=True)
        if not done:
            fail += 1
            print(f"  [FAIL] {t['path']}", flush=True)
    print(f"DONE ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
