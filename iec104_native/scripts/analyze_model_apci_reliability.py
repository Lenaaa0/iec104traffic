#!/usr/bin/env python
# coding=utf-8
"""精确核对：模型 ctrl 里的 N(S)/N(R) 相对「真实会话状态机」是否正确。

上一版脚本的 N(S)/N(R) 核对逻辑有误（把所有连接混在一起、
且没按方向分别推）。这里重做：
  - 按连接分组
  - 每个方向独立维护 next_ns
  - N(S) 应该等于该方向第 k 个 I 帧的序号
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/users/zln/workspace/trafficLLM")

D = Path("/root/autodl-tmp/users/zln/workspace/trafficLLM/iec104_native/data_sherlock_gen_v3")

# 1) 读 session 文件：得到每个事件的真实方向 / 帧型 / TypeID
events = {}   # (pcap, session, event_index) -> event
sessions = defaultdict(list)
for line in (D / "session_train.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    md = r["metadata"]
    key = (md["source_pcap_id"], md["session_id"])
    start = int(md["window_start_event_index"])
    evs = json.loads(r["output"])
    for off, ev in enumerate(evs):
        idx = start + off
        events[(key, idx)] = ev
        sessions[key].append((idx, ev))

# 2) 读 header 文件：得到模型输出的 ctrl
model_ctrl = {}
for line in (D / "header_train.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    md = r["metadata"]
    key = (md["source_pcap_id"], md["session_id"])
    o = r["output"].replace("'", '"')
    try:
        dd = json.loads(o)
    except Exception:
        continue
    b = bytes.fromhex(dd["apci"])
    ctrl = int.from_bytes(b[2:6], "little")
    model_ctrl[(key, int(md["event_index"]))] = ctrl

print("=" * 90)
print("A. 模型 ctrl 的 N(S)/N(R) vs 真实状态机")
print("=" * 90)

ns_ok = ns_bad = nr_ok = nr_bad = 0
frame_ok = frame_bad = 0
examples_bad = []

for key, evs in sessions.items():
    evs.sort(key=lambda x: x[0])
    # 状态机：双向独立
    # direction: control_to_monitor => client 发; monitor_to_control => server 发
    next_ns = {"control_to_monitor": 0, "monitor_to_control": 0}
    recv_expected = {"control_to_monitor": 0, "monitor_to_control": 0}  # 期望从对端收到的下一个序号
    for idx, ev in evs:
        ctrl = model_ctrl.get((key, idx))
        if ctrl is None:
            continue
        m_ns = (ctrl >> 1) & 0x7FFF
        m_nr = (ctrl >> 17) & 0x7FFF
        m_frame = ctrl & 0x03
        d = ev["direction"]
        ftype = ev["frame_type"]

        # 帧型核对（I=0, S=1, U=3；ctrl低2位）
        ref_code = {"I": 0, "S": 1, "U": 3}.get(ftype)
        if ref_code is not None:
            # I 帧低2位 00；S 帧 01；U 帧 11
            # 训练数据里 U 帧 ctrl 低2位实际是 2 (reserved)? 看分布
            if m_frame == ref_code:
                frame_ok += 1
            else:
                frame_bad += 1

        if ftype == "I":
            if m_ns == next_ns[d]:
                ns_ok += 1
            else:
                ns_bad += 1
                if len(examples_bad) < 5:
                    examples_bad.append((key[1][:40], idx, d, m_ns, next_ns[d]))
            next_ns[d] = (next_ns[d] + 1) % 32768
            # 收到对端的 I 帧 -> 推进 recv_expected
            peer = "monitor_to_control" if d == "control_to_monitor" else "control_to_monitor"
            recv_expected[peer] = (recv_expected[peer] + 1) % 32768

        # N(R) 应该是「期望从对端收到的下一个序号」
        peer = "monitor_to_control" if d == "control_to_monitor" else "control_to_monitor"
        if m_nr == recv_expected[peer]:
            nr_ok += 1
        else:
            nr_bad += 1

print(f"\nN(S) 正确: {ns_ok}/{ns_ok+ns_bad} = {ns_ok/max(ns_ok+ns_bad,1):.2%}")
print(f"N(R) 正确: {nr_ok}/{nr_ok+nr_bad} = {nr_ok/max(nr_ok+nr_bad,1):.2%}")
print(f"帧型正确: {frame_ok}/{frame_ok+frame_bad} = {frame_ok/max(frame_ok+frame_bad,1):.2%}")
if examples_bad:
    print(f"\nN(S) 错误样例 (session, idx, dir, 模型值, 应为):")
    for e in examples_bad:
        print("   ", e)

print("\n" + "=" * 90)
print("B. 如果『保留模型 ctrl，仅回填长度和 N(S)/N(R)』—— 还剩什么？")
print("=" * 90)
print("ctrl 32 位拆解 (IEC 60870-5-104):")
print("   bit 0        : 帧类型最低位 (I=0, S=1, U=3)")
print("   bit 1..15    : N(S) 发送序号")
print("   bit 16       : 保留")
print("   bit 17..31   : N(R) 接收序号")
print("   bit 15       : TEST 测试位 (在 bit15 上, 与 N(S) 高位重叠)")
ctrl_uniq = len(set(model_ctrl.values()))
print(f"\n模型 ctrl 唯一值 = {ctrl_uniq}")
test_bit = Counter((c >> 15) & 1 for c in model_ctrl.values())
print(f"TEST 位分布: {dict(test_bit)}  -> 恒为 0，没有信息量")
bit16 = Counter((c >> 16) & 1 for c in model_ctrl.values())
print(f"bit16(保留位) 分布: {dict(bit16)}")
