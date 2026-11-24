#!/usr/bin/env python3
"""从 ModelScope 下载 TrafficLLM 全部数据集（并行 + 重试 + 完整性校验）。"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://www.modelscope.cn/api/v1/datasets/littletung/TrafficLLM_Datasets"
ROOT = "/root/autodl-tmp/users/zln/workspace/trafficLLM/datasets"
DIRS = [
    "instructions",
    "ustc-tfc-2016",
    "app53-2023",
    "csic-2010",
    "cstnet-2023",
    "cw100-2018-2024",
    "dapt-2020",
    "dohbrw-2020",
    "iscx-botnet-2014",
    "iscx-tor-2016",
    "iscx-vpn-2016",
]


def http_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_files(subdir):
    """返回 [(repo_path, size)]"""
    url = (
        f"{API}/repo/tree?Revision=master"
        f"&Root=TrafficLLM_Datasets/{subdir}"
    )
    data = http_json(url)
    out = []
    for f in data.get("Data", {}).get("Files", []):
        if f.get("Type") == "blob":
            out.append((f["Path"], f.get("Size", 0)))
    return out


def download(repo_path, dest, expect_size):
    if os.path.exists(dest) and expect_size and os.path.getsize(dest) == expect_size:
        return dest, "cached", expect_size

    # FilePath 参数是相对于仓库根的完整路径
    url = (
        f"{API}/repo?Revision=master&FilePath="
        + urllib.parse.quote(repo_path, safe="")
    )
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = resp.read()
            if expect_size and len(data) != expect_size:
                raise IOError(f"size mismatch {len(data)} != {expect_size}")
            if len(data) < 200:
                raise IOError(f"suspiciously small: {data[:120]!r}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(data)
            return dest, "ok", len(data)
        except Exception as e:  # noqa: BLE001
            if attempt == 7:
                return dest, f"FAIL {e}", 0
            time.sleep(2 + attempt * 2)
    return dest, "unknown", 0


def main():
    jobs = []
    for d in DIRS:
        try:
            files = list_files(d)
        except Exception as e:  # noqa: BLE001
            print(f"[list FAIL] {d}: {e}", flush=True)
            continue
        if not files:
            print(f"[list EMPTY] {d}", flush=True)
            continue
        for repo_path, size in files:
            # 保持仓库内的子目录结构（根目录 instructions 特殊处理）
            rel = repo_path.split("TrafficLLM_Datasets/", 1)[-1]
            dest = os.path.join(ROOT, rel)
            jobs.append((repo_path, dest, size))

    total = sum(j[2] for j in jobs)
    print(f"{len(jobs)} files, {total/1e6:.1f} MB", flush=True)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download, *j) for j in jobs]
        for fut in as_completed(futs):
            dest, status, n = fut.result()
            if status.startswith("FAIL") or status == "unknown":
                fail += 1
                print(f"  [FAIL] {dest}: {status}", flush=True)
            else:
                ok += 1
                print(f"  [ok {ok}/{len(jobs)}] {os.path.basename(dest)} {n/1e6:.2f}MB", flush=True)
    print(f"DONE ok={ok} fail={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
