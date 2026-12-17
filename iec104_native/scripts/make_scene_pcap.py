#!/usr/bin/env python
# coding=utf-8
"""Generate normal OR flood IEC-104 traffic with the scene-conditioned field model.

Normal traffic can use a training-derived trajectory and layout scheduler.
The report distinguishes the scheduler from neural field sampling.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from iec104_native.shared_scene import DEFAULT_ADAPTER, DEFAULT_MODEL, generate_full, generate_sender


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-session", action="store_true", help="洪泛显式生成双向完整会话；默认单向发送")
    ap.add_argument("--scenario", choices=("normal", "flood"), required=True)
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--packets", type=int, default=3000)
    ap.add_argument("--scope", choices=("each", "total"), default="total")
    ap.add_argument("--flood-type", type=int, help="可选固定洪泛类型，必须有训练支持；不指定时按训练连接模式采样")
    ap.add_argument("--station", type=int)
    ap.add_argument("--normal-policy", choices=("auto","activity_v7","multiscale_v5","regimes_v4","trajectory_v3","legacy"), default="auto",
                    help="正常流量策略，activity_v7 均衡采样不同工况，multiscale_v5 复现多尺度版，regimes_v4 复现固定分段版")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.scenario != "normal" and args.normal_policy != "auto":
        ap.error("--normal-policy is only for normal traffic")
    generate = generate_sender if args.scenario == "flood" and not args.full_session else (lambda **kw: generate_full(args.scenario, normal_policy=args.normal_policy, **kw))
    result = generate(sessions=args.sessions, packets=args.packets,
                           scope=args.scope, out=args.out, adapter=args.adapter,
                           model_path=args.model_path, seed=args.seed, station=args.station,
                           temperature=args.temperature, flood_type=args.flood_type)
    print(json.dumps(dict(scenario=args.scenario, capture=str(args.out),
                          budgets=result["budgets"], endpoints=result["endpoints"],
                          checkpoint=result["checkpoint"], verified=result["verified"]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
