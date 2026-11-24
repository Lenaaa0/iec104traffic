#!/usr/bin/env python3
"""补齐单个缺失分段（精确 Range 请求，无空洞风险）。"""
import os, sys, time, requests

URL = "https://zenodo.org/records/18467070/files/01-Basic.zip?download=1"
TOTAL = 703191516
NTHREADS = 8
PART = TOTAL // NTHREADS

def bounds(i):
    s = i * PART
    e = TOTAL - 1 if i == NTHREADS - 1 else (i + 1) * PART - 1
    return s, e

def main():
    idx = int(sys.argv[1])
    path = sys.argv[2]
    s, e = bounds(idx)
    expect = e - s + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    print(f"part{idx}: range [{s},{e}] expect={expect} have={have}", flush=True)
    # 不用本地偏移推算全局偏移：直接按固定块大小分片重下缺失的「块」
    # 这样任何一次重试都对应一个确定的全局区间，不会产生空洞。
    CHUNK = 4 * 1024 * 1024
    with open(path, "r+b" if have else "wb") as f:
        for cs in range(s, e + 1, CHUNK):
            ce = min(cs + CHUNK - 1, e)
            want = ce - cs + 1
            # 已持有的字节区间是 [s, s+have)
            if have > 0 and cs < s + have:
                # 计算该块内已下载的部分
                got_end = min(s + have, ce + 1)
                already = got_end - cs
                # 若本地文件长度不足以覆盖 cs+already，直接重下整块
                if cs + already > have:
                    already = 0
                else:
                    # 跳过已下载前缀，只补剩余
                    off = already
                    req_s = cs + already
                    for attempt in range(15):
                        try:
                            h = {"Range": f"bytes={req_s}-{ce}"}
                            with requests.get(URL, headers=h, stream=True, timeout=(15, 60)) as r:
                                r.raise_for_status()
                                f.seek(cs + off)
                                for chunk in r.iter_content(1 << 20):
                                    if chunk:
                                        f.write(chunk)
                                        off += len(chunk)
                            break
                        except Exception as e:
                            print(f"  chunk {cs}+{off} retry {attempt}: {e!r}", flush=True)
                            time.sleep(3 + attempt)
                    continue
            else:
                off = 0
                req_s = cs
                for attempt in range(15):
                    try:
                        h = {"Range": f"bytes={req_s}-{ce}"}
                        with requests.get(URL, headers=h, stream=True, timeout=(15, 60)) as r:
                            r.raise_for_status()
                            f.seek(cs + off)
                            for chunk in r.iter_content(1 << 20):
                                if chunk:
                                    f.write(chunk)
                                    off += len(chunk)
                        break
                    except Exception as e:
                        print(f"  chunk {cs} retry {attempt}: {e!r}", flush=True)
                        time.sleep(3 + attempt)
    final = os.path.getsize(path)
    print(f"part{idx} final size={final} expect={expect} {'OK' if final==expect else 'MISMATCH'}", flush=True)

if __name__ == "__main__":
    main()
