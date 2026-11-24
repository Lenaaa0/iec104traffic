"""Session Planner v1 与 Session Plan 契约测试。"""

from __future__ import annotations

from iec104_generation.session_plan import SessionPlan, SessionPlanEvent
from iec104_native.session_planner import (
    SessionPlanner,
    SessionTemplate,
    TemplateEvent,
)


def _template() -> SessionTemplate:
    return SessionTemplate(
        template_id="source:session-1",
        source_pcap_id="source.pcap",
        split="train",
        events=(
            TemplateEvent("control_to_monitor", "I", 13, "immediate"),
            TemplateEvent("monitor_to_control", "S", None, "response"),
            TemplateEvent("control_to_monitor", "I", 13, "periodic"),
            TemplateEvent("monitor_to_control", "S", None, "response"),
        ),
        duration=1.0,
    )


def test_session_plan_event_rejects_protocol_final_fields() -> None:
    event = SessionPlanEvent(
        direction="control_to_monitor",
        frame_type="I",
        type_id=13,
    )
    assert "n_s" not in event.to_dict()
    assert "n_r" not in event.to_dict()
    assert "asdu" not in event.to_dict()


def test_session_plan_rejects_type_id_on_non_i_frame() -> None:
    try:
        SessionPlanEvent(
            direction="control_to_monitor",
            frame_type="S",
            type_id=13,
        )
    except ValueError as exc:
        assert "TypeID" in str(exc)
    else:
        raise AssertionError("S 帧携带 TypeID 应被拒绝")


def test_session_plan_rejects_forbidden_metadata_fields() -> None:
    plan = SessionPlan(
        session_id="s1",
        events=[
            SessionPlanEvent(
                direction="control_to_monitor",
                frame_type="I",
                type_id=13,
            )
        ],
        metadata={"n_s": 1},
    )
    try:
        plan.validate_contract()
    except ValueError as exc:
        assert "禁止字段" in str(exc)
    else:
        raise AssertionError("Session Plan 含最终序号应被拒绝")


def test_planner_is_reproducible_for_same_seed() -> None:
    planner_a = SessionPlanner([_template()], seed=42, mode="bootstrap")
    planner_b = SessionPlanner([_template()], seed=42, mode="bootstrap")
    plan_a = planner_a.plan(session_id="s1")
    plan_b = planner_b.plan(session_id="s1")
    assert plan_a.to_dict() == plan_b.to_dict()


def test_planner_pairs_s_frame_with_pending_request() -> None:
    planner = SessionPlanner([_template()], seed=42, mode="bootstrap")
    plan = planner.plan(session_id="s1")
    assert plan.events[0].request_id is not None
    assert plan.events[0].response_id is None
    assert plan.events[1].response_id == plan.events[0].request_id
    assert plan.events[1].request_id is None


def test_planner_output_has_no_forbidden_fields() -> None:
    planner = SessionPlanner([_template()], seed=42, mode="hybrid")
    plan = planner.plan(session_id="s1")
    serialized = plan.to_dict()
    assert "n_s" not in str(serialized)
    assert "n_r" not in str(serialized)
    assert "asdu" not in str(serialized)
    assert "tcp_seq" not in str(serialized)
