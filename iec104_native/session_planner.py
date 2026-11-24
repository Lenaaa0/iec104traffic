"""确定性 Session Planner v1。

Planner 从真实连接实例学习会话结构，并输出不含最终序号和 ASDU 的
事件计划。它不是神经网络模型，不调用 Session PEFT。

支持三种模式：

* ``bootstrap``：从真实 train 连接实例直接采样事件计划；
* ``markov``：按方向和前序事件采样下一事件；
* ``hybrid``：真实模板骨架 + 受约束的方向/帧型修正。

所有随机过程由显式 seed 驱动，可完全复现。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iec104_generation.session_plan import SessionPlan, SessionPlanEvent

_REVERSE = {
    "control_to_monitor": "monitor_to_control",
    "monitor_to_control": "control_to_monitor",
}
_DEFAULT_PAYLOAD_SOURCE = "payload_peft"


@dataclass(frozen=True)
class TemplateEvent:
    direction: str
    frame_type: str
    type_id: Optional[int]
    time_class: str


@dataclass(frozen=True)
class SessionTemplate:
    template_id: str
    source_pcap_id: str
    split: str
    events: Tuple[TemplateEvent, ...]
    duration: float

    @property
    def length(self) -> int:
        return len(self.events)


@dataclass
class PlannerStats:
    templates: int = 0
    generated_plans: int = 0
    generated_events: int = 0
    frame_types: Counter = field(default_factory=Counter)
    directions: Counter = field(default_factory=Counter)
    type_ids: Counter = field(default_factory=Counter)
    time_classes: Counter = field(default_factory=Counter)
    request_response_pairs: int = 0
    unmatched_requests: int = 0
    unmatched_responses: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "templates": self.templates,
            "generated_plans": self.generated_plans,
            "generated_events": self.generated_events,
            "frame_types": dict(self.frame_types),
            "directions": dict(self.directions),
            "type_ids": {str(k): v for k, v in self.type_ids.items()},
            "time_classes": dict(self.time_classes),
            "request_response_pairs": self.request_response_pairs,
            "unmatched_requests": self.unmatched_requests,
            "unmatched_responses": self.unmatched_responses,
        }


class SessionPlanner:
    """基于真实连接模板的确定性会话计划器。"""

    def __init__(
        self,
        templates: Sequence[SessionTemplate],
        *,
        seed: int = 20261115,
        mode: str = "hybrid",
    ) -> None:
        if not templates:
            raise ValueError("Planner 至少需要一个真实连接模板")
        if mode not in {"bootstrap", "markov", "hybrid"}:
            raise ValueError(f"未知 Planner 模式: {mode}")
        self.templates = list(templates)
        self.rng = random.Random(seed)
        self.seed = seed
        self.mode = mode
        self.stats = PlannerStats(templates=len(self.templates))
        self._transition_counts = self._build_transitions(self.templates)

    @staticmethod
    def _build_transitions(
        templates: Iterable[SessionTemplate],
    ) -> Dict[Tuple[str, str, str], Counter]:
        transitions: Dict[Tuple[str, str, str], Counter] = defaultdict(Counter)
        for template in templates:
            previous: Optional[TemplateEvent] = None
            for event in template.events:
                key = (
                    previous.direction if previous else "<start>",
                    previous.frame_type if previous else "<start>",
                    event.direction,
                )
                transitions[key][event.frame_type] += 1
                previous = event
        return transitions

    def plan(self, *, session_id: str) -> SessionPlan:
        template = self.rng.choice(self.templates)
        if self.mode == "bootstrap":
            events = list(template.events)
        elif self.mode == "markov":
            events = self._markov_events(template)
        else:
            events = self._hybrid_events(template)

        plan = SessionPlan(
            session_id=session_id,
            events=self._to_plan_events(events, session_id),
            source_template_id=template.template_id,
            mode=self.mode,
            metadata={
                "seed": self.seed,
                "source_pcap_id": template.source_pcap_id,
                "template_split": template.split,
                "template_duration": template.duration,
                "planner_version": "session-planner-v1",
            },
        )
        plan.validate_contract()
        self._record_stats(plan)
        return plan

    def plan_many(self, count: int) -> List[SessionPlan]:
        return [self.plan(session_id=f"synthetic_{index:06d}") for index in range(count)]

    def _markov_events(self, template: SessionTemplate) -> List[TemplateEvent]:
        result: List[TemplateEvent] = []
        previous: Optional[TemplateEvent] = None
        while len(result) < template.length:
            if previous is None:
                candidate = self.rng.choice(template.events)
            else:
                key = (previous.direction, previous.frame_type, "<any>")
                counts = self._transition_counts.get(key)
                if not counts:
                    candidates = [
                        event
                        for event in template.events
                        if event.direction != previous.direction
                    ]
                    candidate = self.rng.choice(candidates or template.events)
                else:
                    frame_type = self.rng.choices(
                        list(counts), weights=list(counts.values()), k=1
                    )[0]
                    candidates = [
                        event
                        for event in template.events
                        if event.direction != previous.direction
                        and event.frame_type == frame_type
                    ]
                    if not candidates:
                        candidates = [
                            event for event in template.events if event.frame_type == frame_type
                        ] or template.events
                    candidate = self.rng.choice(candidates)
            result.append(candidate)
            previous = candidate
        return result

    def _hybrid_events(self, template: SessionTemplate) -> List[TemplateEvent]:
        result: List[TemplateEvent] = []
        previous: Optional[TemplateEvent] = None
        for event in template.events:
            if (
                previous is not None
                and event.direction == previous.direction
                and event.frame_type == "S"
            ):
                event = TemplateEvent(
                    direction=_REVERSE[previous.direction],
                    frame_type=event.frame_type,
                    type_id=event.type_id,
                    time_class=event.time_class,
                )
            result.append(event)
            previous = event
        return result

    def _to_plan_events(
        self, events: Sequence[TemplateEvent], session_id: str
    ) -> List[SessionPlanEvent]:
        plan_events: List[SessionPlanEvent] = []
        pending_requests: Dict[str, TemplateEvent] = {}
        for index, event in enumerate(events):
            request_id: Optional[str] = None
            response_id: Optional[str] = None
            if event.frame_type == "I":
                request_id = f"{session_id}:req_{index}"
                pending_requests[request_id] = event
            elif pending_requests:
                # 最早尚未响应的请求由当前 S 帧确认。
                response_id = next(iter(pending_requests))
                del pending_requests[response_id]
            plan_events.append(
                SessionPlanEvent(
                    direction=event.direction,  # type: ignore[arg-type]
                    frame_type=event.frame_type,  # type: ignore[arg-type]
                    time_class=event.time_class,  # type: ignore[arg-type]
                    type_id=event.type_id,
                    request_id=request_id,
                    response_id=response_id,                    payload_source=(
                        _DEFAULT_PAYLOAD_SOURCE if event.frame_type == "I" else None
                    ),
                )
            )
        return plan_events

    def _record_stats(self, plan: SessionPlan) -> None:
        self.stats.generated_plans += 1
        self.stats.generated_events += len(plan.events)
        for event in plan.events:
            self.stats.frame_types[event.frame_type] += 1
            self.stats.directions[event.direction] += 1
            self.stats.time_classes[event.time_class] += 1
            if event.type_id is not None:
                self.stats.type_ids[event.type_id] += 1
            if event.response_id is not None:
                self.stats.request_response_pairs += 1
            if event.request_id is not None and event.response_id is None:
                # 请求尚未被 S 帧确认；这是原始会话中的真实未决状态。
                self.stats.unmatched_requests += 1


def _infer_time_class(frame_type: str, index: int) -> str:
    if frame_type == "U":
        return "control"
    if frame_type == "S":
        return "response"
    if index > 0:
        return "periodic"
    return "immediate"


def load_templates(
    manifest_path: Path,
    session_split_path: Path,
    *,
    allowed_splits: Sequence[str] = ("train",),
) -> List[SessionTemplate]:
    """从正式 v3 session JSONL 恢复真实连接模板。"""
    split_dir = Path(session_split_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("split_strategy") != "group_by_source_pcap_and_connection_instance":
        raise ValueError("Planner 只接受连接实例级切分的数据集")

    windows_by_session: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for split in allowed_splits:
        path = split_dir / f"session_{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                session_id = row["metadata"]["session_id"]
                window_id = int(row["metadata"]["window_id"])
                windows_by_session[session_id].append((window_id, row))

    templates: List[SessionTemplate] = []
    for session_id, window_items in windows_by_session.items():
        window_items.sort(key=lambda item: item[0])
        events: List[TemplateEvent] = []
        seen_indices: set[int] = set()
        max_relative_time = 0.0
        for _, row in window_items:
            metadata = row["metadata"]
            start_index = int(metadata["window_start_event_index"])
            parsed = json.loads(row["output"])
            max_relative_time = max(
                max_relative_time,
                float(metadata.get("relative_session_time", 0.0)),
            )
            for offset, event in enumerate(parsed):
                event_index = start_index + offset
                if event_index in seen_indices:
                    continue
                seen_indices.add(event_index)
                frame_type = str(event["frame_type"])
                events.append(
                    TemplateEvent(
                        direction=str(event["direction"]),
                        frame_type=frame_type,
                        type_id=(
                            int(event["type_id"]) if event.get("type_id") is not None else None
                        ),
                        time_class=_infer_time_class(frame_type, len(events)),
                    )
                )
        if not events:
            continue
        first = window_items[0][1]["metadata"]
        templates.append(
            SessionTemplate(
                template_id=session_id,
                source_pcap_id=str(first["source_pcap_id"]),
                split="train",
                events=tuple(events),
                duration=max_relative_time,
            )
        )
    return templates


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Session Planner v1")
    parser.add_argument(
        "--data_dir",
        default=str(ROOT / "iec104_native/data_sherlock_gen_v3"),
    )
    parser.add_argument(
        "--mode", choices=("bootstrap", "markov", "hybrid"), default="hybrid"
    )
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument(
        "--out",
        default=str(ROOT / "iec104_native/output/session_planner_v1/plans.jsonl"),
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    data_dir = Path(args.data_dir)
    templates = load_templates(
        data_dir / "manifest.json",
        data_dir,
        allowed_splits=("train",),
    )
    planner = SessionPlanner(templates, seed=args.seed, mode=args.mode)
    plans = planner.plan_many(args.count)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for plan in plans:
            handle.write(json.dumps(plan.to_dict(), ensure_ascii=False) + "\n")
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(
        json.dumps(planner.stats.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(planner.stats.to_dict(), ensure_ascii=False, indent=2))
    print(f"计划: {out_path}")
    print(f"统计: {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
