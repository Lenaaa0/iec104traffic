"""IEC-104 时间采样器。

时间采样器只负责包间隔和会话持续时间，不修改协议字段或事件顺序。

支持三种来源：

* ``synthetic``：固定间隔，供测试和调试；
* ``sherlock``：按真实来源的事件类别条件采样；
* ``replay``：保留真实连接的事件时间轴，允许替换业务内容。

所有采样由显式 seed 驱动，相同输入完全可复现。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TimingObservation:
    """真实连接中的一个时间观测。"""

    template_id: str
    event_index: int
    time_class: str
    interarrival: float
    relative_time: float


@dataclass(frozen=True)
class ReplayTimeline:
    """真实连接的可重放时间轴。"""

    template_id: str
    relative_times: Tuple[float, ...]
    interarrivals: Tuple[float, ...]
    time_classes: Tuple[str, ...]


@dataclass
class TimeSamplerStats:
    samples: int = 0
    source_counts: Counter = field(default_factory=Counter)
    time_class_counts: Counter = field(default_factory=Counter)
    interarrival_values: List[float] = field(default_factory=list)
    durations: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        values = sorted(self.interarrival_values)
        quantiles: Dict[str, float] = {}
        if values:
            for q in (0.1, 0.5, 0.9, 0.95, 0.99):
                index = min(len(values) - 1, int((len(values) - 1) * q))
                quantiles[f"p{int(q * 100)}"] = values[index]
        return {
            "samples": self.samples,
            "source_counts": dict(self.source_counts),
            "time_class_counts": dict(self.time_class_counts),
            "interarrival_mean": (
                statistics.fmean(values) if values else None
            ),
            "interarrival_median": (
                statistics.median(values) if values else None
            ),
            "interarrival_quantiles": quantiles,
            "duration_mean": (
                statistics.fmean(self.durations) if self.durations else None
            ),
            "duration_median": (
                statistics.median(self.durations) if self.durations else None
            ),
        }


class TimeSampler:
    """基于真实时间观测的确定性时间采样器。"""

    def __init__(
        self,
        observations: Sequence[TimingObservation] = (),
        replay_timelines: Sequence[ReplayTimeline] = (),
        *,
        mode: str = "synthetic",
        seed: int = 20261115,
        synthetic_interval: float = 0.01,
        synthetic_duration: float = 1.0,
    ) -> None:
        if mode not in {"synthetic", "sherlock", "replay"}:
            raise ValueError(f"未知时间采样模式: {mode}")
        if mode == "sherlock" and not observations:
            raise ValueError("sherlock 模式需要真实时间观测")
        if mode == "replay" and not replay_timelines:
            raise ValueError("replay 模式需要真实时间轴")
        self.mode = mode
        self.seed = seed
        self.rng = random.Random(seed)
        self.synthetic_interval = synthetic_interval
        self.synthetic_duration = synthetic_duration
        self.observations = list(observations)
        self.replay_timelines = list(replay_timelines)
        self.stats = TimeSamplerStats()

        self._by_class: Dict[str, List[TimingObservation]] = defaultdict(list)
        self._all: List[TimingObservation] = []
        for observation in self.observations:
            self._by_class[observation.time_class].append(observation)
            self._all.append(observation)

    def sample(
        self,
        event_count: int,
        time_classes: Sequence[str],
        *,
        template_id: Optional[str] = None,
    ) -> Tuple[List[float], List[float]]:
        """返回 ``(relative_times, interarrivals)``，长度均与事件数一致。"""
        if event_count <= 0:
            return [], []
        if len(time_classes) != event_count:
            raise ValueError("time_classes 长度必须与 event_count 一致")
        if self.mode == "synthetic":
            return self._sample_synthetic(event_count)
        if self.mode == "replay":
            return self._sample_replay(event_count, time_classes)
        return self._sample_sherlock(event_count, time_classes)

    def _sample_synthetic(self, event_count: int) -> Tuple[List[float], List[float]]:
        interarrivals = [self.synthetic_interval] * event_count
        relative_times: List[float] = []
        current = 0.0
        for delta in interarrivals:
            current += delta
            relative_times.append(current)
        self._record("synthetic", event_count, interarrivals, relative_times)
        return relative_times, interarrivals

    def _sample_sherlock(
        self, event_count: int, time_classes: Sequence[str]
    ) -> Tuple[List[float], List[float]]:
        interarrivals: List[float] = []
        relative_times: List[float] = []
        current = 0.0
        for time_class in time_classes:
            candidates = self._by_class.get(time_class) or self._all
            observation = self.rng.choice(candidates)
            delta = max(0.0, float(observation.interarrival))
            current += delta
            interarrivals.append(delta)
            relative_times.append(current)
        self._record("sherlock", event_count, interarrivals, relative_times)
        return relative_times, interarrivals

    def _sample_replay(
        self, event_count: int, time_classes: Sequence[str]
    ) -> Tuple[List[float], List[float]]:
        timeline = self.rng.choice(self.replay_timelines)
        count = min(event_count, len(timeline.relative_times))
        relative_times = list(timeline.relative_times[:count])
        interarrivals = list(timeline.interarrivals[:count])
        if count < event_count:
            last = relative_times[-1] if relative_times else 0.0
            for _ in range(event_count - count):
                delta = self.synthetic_interval
                last += delta
                relative_times.append(last)
                interarrivals.append(delta)
        self._record("replay", event_count, interarrivals, relative_times)
        return relative_times, interarrivals

    def _record(
        self,
        source: str,
        event_count: int,
        interarrivals: Sequence[float],
        relative_times: Sequence[float],
    ) -> None:
        self.stats.samples += event_count
        self.stats.source_counts[source] += event_count
        self.stats.interarrival_values.extend(interarrivals)
        if relative_times:
            self.stats.durations.append(float(relative_times[-1]))


def load_timing_observations(
    data_dir: Path,
    *,
    allowed_splits: Sequence[str] = ("train",),
) -> Tuple[List[TimingObservation], List[ReplayTimeline]]:
    """从 v3 session JSONL 恢复真实包间隔和可重放时间轴。"""
    data_dir = Path(data_dir)
    observations: List[TimingObservation] = []
    timelines: List[ReplayTimeline] = []

    for split in allowed_splits:
        path = data_dir / f"session_{split}.jsonl"
        if not path.exists():
            continue
        windows_by_session: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                metadata = row["metadata"]
                windows_by_session[metadata["session_id"]].append(
                    (int(metadata["window_id"]), row)
                )

        for session_id, window_items in windows_by_session.items():
            window_items.sort(key=lambda item: item[0])
            merged: Dict[int, Dict[str, Any]] = {}
            relative_by_index: Dict[int, float] = {}
            classes_by_index: Dict[int, str] = {}
            for _, row in window_items:
                metadata = row["metadata"]
                start = int(metadata["window_start_event_index"])
                events = json.loads(row["output"])
                for offset, event in enumerate(events):
                    index = start + offset
                    merged.setdefault(index, event)
                    relative = float(event.get("relative_session_time", 0.0))
                    relative_by_index[index] = max(relative_by_index.get(index, 0.0), relative)
                    classes_by_index.setdefault(index, str(event.get("time_class", "periodic")))
            if not merged:
                continue
            indices = sorted(merged)
            previous = 0.0
            relative_times: List[float] = []
            interarrivals: List[float] = []
            classes: List[str] = []
            for index in indices:
                relative = relative_by_index[index]
                delta = max(0.0, relative - previous)
                previous = relative
                relative_times.append(relative)
                interarrivals.append(delta)
                time_class = classes_by_index[index]
                classes.append(time_class)
                observations.append(
                    TimingObservation(
                        template_id=session_id,
                        event_index=index,
                        time_class=time_class,
                        interarrival=delta,
                        relative_time=relative,
                    )
                )
            timelines.append(
                ReplayTimeline(
                    template_id=session_id,
                    relative_times=tuple(relative_times),
                    interarrivals=tuple(interarrivals),
                    time_classes=tuple(classes),
                )
            )
    return observations, timelines


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IEC-104 Time Sampler")
    parser.add_argument(
        "--data_dir",
        default=str(ROOT / "iec104_native/data_sherlock_gen_v3"),
    )
    parser.add_argument(
        "--mode", choices=("synthetic", "sherlock", "replay"), default="sherlock"
    )
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--synthetic-interval", type=float, default=0.01)
    parser.add_argument(
        "--out",
        default=str(ROOT / "iec104_native/output/time_sampler_v1/stats.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    observations, timelines = load_timing_observations(
        Path(args.data_dir), allowed_splits=("train",)
    )
    sampler = TimeSampler(
        observations,
        timelines,
        mode=args.mode,
        seed=args.seed,
        synthetic_interval=args.synthetic_interval,
    )
    classes = ["periodic"] * 100
    sampler.sample(len(classes), classes)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": args.mode,
        "seed": args.seed,
        "observations": len(observations),
        "replay_timelines": len(timelines),
        "stats": sampler.stats.to_dict(),
    }
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
