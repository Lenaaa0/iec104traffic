#!/usr/bin/env python
# coding=utf-8
"""验证：稀有 TypeID 在会话中的位置分布，以及窗口截断的影响。"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/users/zln/workspace/trafficLLM")
D = Path("/root/autodl-tmp/users/zln/workspace/trafficLLM/iec104_native/data_sherlock_gen_v3")

# 1) 重建每个 session 的完整事件序列（含 TypeID）
sessions = defaultdict(list)
for line in (D / "session_train.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    md = r["metadata"]
    key = (md["source_pcap_id"], md["session_id"])
    start = int(md["window_start_event_index"])
    for off, ev in enumerate(json.loads(r["output"])):
        sessions[key].append((start + off, ev))

# 去重（同一 event_index 会被多个窗口覆盖）
for key in sessions:
    seen = {}
    for idx, ev in sessions[key]:
        seen[idx] = ev
    sessions[key] = [(i, seen[i]) for i in sorted(seen)]

print("=" * 88)
print("A. 每个 session 的长度分布")
print("=" * 88)
lens = sorted(len(v) for v in sessions.values())
print(f"session 数 = {len(lens)}")
print(f"长度: min={lens[0]} p25={lens[len(lens)//4]} median={lens[len(lens)//2]} "
      f"p75={lens[3*len(lens)//4]} max={lens[-1]}")

print("\n" + "=" * 88)
print("B. 稀有 TypeID 出现在 session 的第几个事件？")
print("=" * 88)
rare_pos = []
per_session_tids = {}
for key, evs in sessions.items():
    tids = [ev.get("type_id") for _, ev in evs]
    per_session_tids[key] = tids
    for i, t in enumerate(tids):
        if t is not None and t != 13:
            rare_pos.append((key, i, len(evs), t))

print(f"非13 的事件总数 = {len(rare_pos)}")
for key, i, n, t in sorted(rare_pos, key=lambda x: x[1]):
    print(f"   {key[0][:42]:44s} 第 {i:>5}/{n:<6} 事件   TypeID={t}")

print("\n" + "=" * 88)
print("C. 截断到前 N 个事件后，还剩多少稀有 TypeID？")
print("=" * 88)
print(f"{'截断长度':>8} {'保留事件数':>10} {'稀有TypeID数':>12} {'保留率':>8}")
for N in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 999999):
    kept_events = 0
    kept_rare = 0
    for key, evs in sessions.items():
        for i, ev in evs[:N]:
            kept_events += 1
            t = ev.get("type_id")
            if t is not None and t != 13:
                kept_rare += 1
    label = "全部" if N >= 999999 else str(N)
    rate = kept_rare / len(rare_pos) if rare_pos else 0
    print(f"{label:>8} {kept_events:>10} {kept_rare:>12} {rate:>7.1%}")

print("\n" + "=" * 88)
print("D. 训练集本身（不是 demo）里稀有 TypeID 的分布 —— 是被截断造成的吗？")
print("=" * 88)
# 训练集的 payload 文件是「全量 session 事件」，不是截断的
tc = Counter()
for line in (D / "payload_train.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    o = r["output"].replace("'", '"')
    try:
        dd = json.loads(o)
    except Exception:
        continue
    tc[dd.get("type_id")] += 1
tot = sum(tc.values())
print(f"payload_train.jsonl 总行 = {tot}")
for t, c in tc.most_common():
    print(f"   TypeID {t}: {c:>7} ({c/tot:.4%})")
print(f"\n非13 总计 = {tot - tc.get(13,0)}")
