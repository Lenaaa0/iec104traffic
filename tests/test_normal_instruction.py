"""Contract of the current normal IEC-104 instruction entry point."""
import pytest

from iec104_native.scripts.run_instruction import evidence, normal_request


def resolve(text, prediction=None):
    return normal_request(text, prediction, *evidence(text))


@pytest.mark.parametrize(("text", "sessions", "packets", "scope"), [
    ("生成正常 IEC-104 流量", 1, 32, "total"),
    ("生成四条正常连接", 4, 32, "total"),
    ("三条会话，每条四十个包", 3, 40, "each"),
    ("生成2条连接，一共70个包", 2, 70, "total"),
    ("正常流量每条40包", 1, 40, "each"),
    ("不要洪泛，我要正常样本，共500个包", 1, 500, "total"),
])
def test_resolved_params(text, sessions, packets, scope):
    assert resolve(text, {"type": "normal", "packets": 999}) == {
        "task": "iec104.normal",
        "params": {"sessions": sessions, "packets": packets, "scope": scope},
    }


@pytest.mark.parametrize(("text", "status", "reason"), [
    ("两条连接，70包", "needs_clarification", "每条"),
    ("生成正常流量，每秒40包", "rejected", "速率"),
    ("生成正常流量，HTTP 状态码为 200", "rejected", "HTTP"),
    ("生成正常样本，公共地址为一", "rejected", "公共地址"),
    ("生成正常流量，颜色为红", "rejected", "颜色"),
    ("正常流量，四条连接一共二十包", "rejected", "8"),
    ("随便", "needs_clarification", "任务"),
    ("生成正常流量，-40包", "rejected", "-"),
])
def test_reject_or_clarify(text, status, reason):
    result = resolve(text)
    assert result["status"] == status
    assert reason in result["reason"]


def test_task_disagreement_requires_clarification():
    assert resolve("生成正常流量", {"type": "other"})["status"] == "needs_clarification"
