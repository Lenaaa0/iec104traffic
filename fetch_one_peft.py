#!/usr/bin/env python3
"""用分段并发 Range 请求快速补齐单个 PEFT 权重文件。"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

TOTAL = 7340861
CHUNK = 512 * 1024


def fetch(url, start, end):
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != end - start + 1:
                raise IOError(f"short {len(data)}")
            return start, data
        except Exception:  # noqa: BLE001
            if attempt == 7:
                raise
            time.sleep(1 + attempt)


def download(url, dest, total=TOTAL):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    ranges = []
    off = 0
    while off < total:
        end = min(off + CHUNK, total) - 1
        ranges.append((off, end))
        off = end + 1

    chunks = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch, url, s, e) for s, e in ranges]
        for fut in as_completed(futs):
            s, data = fut.result()
            chunks[s] = data

    with open(dest, "wb") as f:
        for s, _ in ranges:
            f.write(chunks[s])
    return os.path.getsize(dest)


if __name__ == "__main__":
    path = sys.argv[1]
    dest = sys.argv[2]
    urls = [
        "https://cdn.jsdelivr.net/gh/ZGC-LLM-Safety/TrafficLLM@master/" + path,
        "https://fastly.jsdelivr.net/gh/ZGC-LLM-Safety/TrafficLLM@master/" + path,
        "https://raw.githubusercontent.com/ZGC-LLM-Safety/TrafficLLM/master/" + path,
    ]
    for url in urls:
        try:
            n = download(url, dest)
            print(f"OK {n} via {url.split('/')[2]}")
            if n == TOTAL:
                sys.exit(0)
        except Exception as e:  # noqa: BLE001
            print(f"retry {url.split('/')[2]}: {e}")
    sys.exit(1)
