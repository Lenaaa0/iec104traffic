#!/usr/bin/env python3
"""按 GitHub API 文件树并行下载 TrafficLLM 仓库文件（跳过 models/ images/ 等大文件）。"""
import json
import os
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW = "https://raw.githubusercontent.com/ZGC-LLM-Safety/TrafficLLM/master/"
ROOT = "/root/autodl-tmp/users/zln/workspace/trafficLLM/repo"

# 需要跳过的目录（体积大或无用）
SKIP_DIRS = ("images/", "llm/llama-recipes/", ".idea/", "llm/deepseek-r1/")
# 需要跳过的文件模式
SKIP_FILES = (".pyc",)


def load_tree(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [t for t in data["tree"] if t["type"] == "blob"]


def skip(path):
    if any(path.startswith(d) for d in SKIP_DIRS):
        return True
    if path.endswith(SKIP_FILES):
        return True
    # .gitattributes 无用
    if path == ".gitattributes":
        return True
    return False


def fetch(item):
    path = item["path"]
    dest = os.path.join(ROOT, path)
    if os.path.exists(dest) and os.path.getsize(dest) == item["size"]:
        return path, "cached", item["size"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = RAW + urllib.parse.quote(path)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            with open(dest, "wb") as f:
                f.write(data)
            return path, "ok", len(data)
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return path, f"FAIL: {e}", 0
            time.sleep(2 + attempt * 2)
    return path, "unknown", 0


if __name__ == "__main__":
    import urllib.parse

    tree = load_tree("/root/autodl-tmp/users/zln/workspace/trafficLLM/tree.json")
    targets = [t for t in tree if not skip(t["path"])]
    total = sum(t["size"] for t in targets)
    print(f"downloading {len(targets)} files, {total/1e6:.1f} MB", flush=True)

    ok = fail = 0
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(fetch, t): t for t in targets}
        for fut in as_completed(futs):
            path, status, n = fut.result()
            done_bytes += n
            if status == "FAIL: " or status == "unknown":
                fail += 1
                print(f"  [{fail} FAILED] {path}: {status}", flush=True)
            else:
                ok += 1
                if ok % 25 == 0:
                    print(f"  ok={ok} fail={fail} {done_bytes/1e6:.1f}MB", flush=True)
    print(f"DONE ok={ok} fail={fail}")
