#!/usr/bin/env python3
"""通过 GitHub LFS batch API 解析仓库中未解析的 LFS 指针文件。

背景: TrafficLLM 仓库用 Git LFS 存储大量二进制文件, 但 CDN (jsDelivr) 会直接
返回原始的 LFS 指针文本而非真实内容。本脚本扫描工作区内所有文本文件,
识别 LFS 指针并通过 GitHub LFS batch API 下载真实内容替换。

用法:
    python fetch_lfs_objects.py            # 扫描并下载
    python fetch_lfs_objects.py --dry-run  # 只报告缺失项
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request

REPO = "ZGC-LLM-Safety/TrafficLLM"
LFS_BATCH = f"https://github.com/{REPO}.git/info/lfs/objects/batch"
ROOT = os.path.dirname(os.path.abspath(__file__))

POINTER_RE = re.compile(
    rb"^version https://git-lfs\.github\.com/spec/v1\n"
    rb"oid sha256:([0-9a-f]{64})\n"
    rb"size (\d+)\n?$"
)

# 这些目录/文件不做 LFS 解析 (本身就是源码或超大文件, 无需解析)
SKIP_DIRS = {".git", "__pycache__", "models/chatglm2/chatglm2-6b"}


def is_pointer(path):
    """判断文件是否为未解析的 LFS 指针。"""
    try:
        with open(path, "rb") as f:
            head = f.read(200)
    except OSError:
        return False
    return bool(POINTER_RE.match(head.strip()))


def collect(root):
    """收集所有 LFS 指针文件。"""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        # 跳过模型权重目录 (二进制, 不是指针)
        dirnames[:] = [d for d in dirnames
                       if os.path.join(rel, d) not in SKIP_DIRS and d != "__pycache__"]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if is_pointer(p):
                found.append(p)
    return found


def parse_pointer(path):
    with open(path, "rb") as f:
        m = POINTER_RE.match(f.read().strip())
    if not m:
        return None
    return m.group(1).decode(), int(m.group(2))


def lfs_batch(objects):
    """向 GitHub LFS batch API 请求下载地址。"""
    payload = {
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": oid, "size": size} for oid, size in objects],
    }
    req = urllib.request.Request(
        LFS_BATCH,
        data=json.dumps(payload).encode(),
        headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": "git-lfs/3.0",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只报告不下载")
    ap.add_argument("--root", default=ROOT, help="扫描根目录")
    args = ap.parse_args()

    pointers = collect(args.root)
    print(f"发现 {len(pointers)} 个未解析的 LFS 指针文件")
    if not pointers:
        return 0

    # 解析指针 -> (path, oid, size)
    items = []
    for p in pointers:
        info = parse_pointer(p)
        if info:
            items.append((p, info[0], info[1]))

    for p, oid, size in items:
        rel = os.path.relpath(p, args.root)
        print(f"  {rel}  oid={oid[:12]}...  size={size}")

    if args.dry_run:
        print("\n(dry-run, 未下载)")
        return 0

    # 按 oid 去重: 多个文件 (如各 checkpoint 的 config.json) 共享同一 LFS 对象,
    # 只需下载一次再写入所有对应路径。
    oid_to_paths = {}
    oid_to_size = {}
    for p, oid, size in items:
        oid_to_paths.setdefault(oid, []).append(p)
        oid_to_size[oid] = size

    # 分批请求下载地址 (LFS batch API 每次最多 100 个对象)
    ok = fail = 0
    unique = list(oid_to_paths.items())
    for i in range(0, len(unique), 50):
        chunk = unique[i:i + 50]
        try:
            resp = lfs_batch([(oid, oid_to_size[oid]) for oid, _ in chunk])
        except Exception as e:  # noqa: BLE001
            print(f"  batch 失败: {type(e).__name__}: {e}")
            fail += sum(len(paths) for _, paths in chunk)
            continue

        for obj in resp.get("objects", []):
            paths = oid_to_paths.get(obj["oid"], [])
            if not paths:
                continue
            if "error" in obj:
                for path in paths:
                    print(f"  [FAIL] {os.path.relpath(path, args.root)}: {obj['error']}")
                fail += len(paths)
                continue
            href = obj["actions"]["download"]["href"]
            try:
                req = urllib.request.Request(href, headers={"User-Agent": "git-lfs/3.0"})
                with urllib.request.urlopen(req, timeout=300) as resp2:
                    data = resp2.read()
            except Exception as e:  # noqa: BLE001
                for path in paths:
                    print(f"  [FAIL] {os.path.relpath(path, args.root)}: "
                          f"{type(e).__name__}: {e}")
                fail += len(paths)
                continue

            # 校验 sha256 与长度
            actual = hashlib.sha256(data).hexdigest()
            expected_size = oid_to_size[obj["oid"]]
            if actual != obj["oid"] or len(data) != expected_size:
                for path in paths:
                    print(f"  [BAD ] {os.path.relpath(path, args.root)}: "
                          f"sha256 不匹配或长度不符 ({len(data)}/{expected_size})")
                fail += len(paths)
                continue

            for path in paths:
                with open(path, "wb") as f:
                    f.write(data)
                print(f"  [ok  ] {os.path.relpath(path, args.root)}  ({len(data)} B)")
            ok += len(paths)

    print(f"\nDONE ok={ok} fail={fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
