#!/usr/bin/env python3
"""多线程分段下载（替代 aria2c）。服务端支持 Range（wget -c 可续传已验证）。"""
import os, sys, threading, time, requests

URL = "https://zenodo.org/records/18467070/files/01-Basic.zip?download=1"
OUT = sys.argv[1] if len(sys.argv) > 1 else "01-Basic.zip"
NTHREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 8

def get_size():
    r = requests.head(URL, allow_redirects=True, timeout=30)
    return int(r.headers.get("Content-Length", 0))

def worker(idx, start, end, tmp):
    import time as _t
    hdr = {"Range": f"bytes={start}-{end}"}
    for attempt in range(12):
        try:
            done = 0
            if os.path.exists(tmp):
                done = os.path.getsize(tmp)
            s = start + done
            if s > end:
                print(f"part {idx} already done", flush=True)
                return
            h = {"Range": f"bytes={s}-{end}"}
            with requests.get(URL, headers=h, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                mode = "ab" if done else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            print(f"part {idx} done [{start}-{end}]", flush=True)
            return
        except Exception as e:
            print(f"part {idx} attempt {attempt} failed at +{done}: {e!r}, retry", flush=True)
            _t.sleep(3 + attempt * 2)
    print(f"part {idx} FAILED", flush=True)

def main():
    size = get_size()
    print(f"total size: {size} ({size/2**20:.1f} MiB)", flush=True)
    if size == 0:
        print("no Content-Length, fallback single thread", flush=True)
        with requests.get(URL, stream=True, timeout=60) as r:
            with open(OUT, "wb") as f:
                for c in r.iter_content(1 << 20):
                    if c: f.write(c)
        return
    if os.path.exists(OUT) and os.path.getsize(OUT) == size:
        print("already complete", flush=True)
        return
    part = size // NTHREADS
    threads = []
    for i in range(NTHREADS):
        s = i * part
        e = size - 1 if i == NTHREADS - 1 else (i + 1) * part - 1
        t = threading.Thread(target=worker, args=(i, s, e, f"{OUT}.part{i}"))
        t.start(); threads.append(t)
    for t in threads: t.join()
    with open(OUT, "wb") as out:
        for i in range(NTHREADS):
            with open(f"{OUT}.part{i}", "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b: break
                    out.write(b)
            os.remove(f"{OUT}.part{i}")
    print(f"done: {OUT} {os.path.getsize(OUT)}", flush=True)

if __name__ == "__main__":
    main()
