"""Contract of the portscan instruction entry point (iec104.portscan)."""
import pytest

from iec104_native.scripts.run_instruction import evidence, portscan_request


def receipt(text):
    fields, error = evidence(text)
    assert error is None
    return portscan_request(text, fields)


def test_receipt_matches_default():
    assert receipt("生成端口扫描流量") == {
        "task": "iec104.portscan",
        "params": {"targets": 1, "rounds": 1,
                   "ports": 1000, "scope": "total"},
    }


@pytest.mark.parametrize(("text", "params"), [
    ("生成端口扫描流量，扫描2000个端口",
     {"targets": 1, "rounds": 1, "ports": 2000, "scope": "total"}),
    ("生成一次扫描，50个端口",
     {"targets": 1, "rounds": 1, "ports": 50, "scope": "total"}),
    ("扫描 IEC-104 端口",
     {"targets": 1, "rounds": 1, "ports": 1000, "scope": "total"}),
    ("端口扫描三台主机，每台500个端口",
     {"targets": 3, "rounds": 1, "ports": 500, "scope": "each"}),
    ("扫描2台主机，一共1000个端口",
     {"targets": 2, "rounds": 1, "ports": 1000, "scope": "total"}),
    ("不要洪泛，我要端口扫描，共500个端口",
     {"targets": 1, "rounds": 1, "ports": 500, "scope": "total"}),
    ("扫描3轮，每轮1000个端口",
     {"targets": 1, "rounds": 3, "ports": 1000, "scope": "total"}),
    ("2轮扫描，一共500个端口",
     {"targets": 1, "rounds": 2, "ports": 500, "scope": "total"}),
])
def test_resolved_params(text, params):
    assert receipt(text) == {"task": "iec104.portscan", "params": params}


@pytest.mark.parametrize(("text", "status", "reason"), [
    ("生成20个包的端口扫描流量", "rejected", "按端口数"),
    ("端口扫描，两条连接各500个端口", "rejected", "连接"),
    ("生成端口扫描流量，HTTP状态码为成功", "rejected", "HTTP"),
    ("生成端口扫描流量，Modbus 字段", "rejected", "Modbus"),
    ("生成端口扫描流量，颜色为红", "rejected", "颜色"),
    ("生成每秒500个包的端口扫描流量", "rejected", "rate_pps"),
    ("扫描四台主机，一共三个端口", "rejected", "分配"),
    ("扫描60轮", "rejected", "上限"),
])
def test_reject_or_clarify(text, status, reason):
    result = receipt(text)
    assert result["status"] == status
    assert reason in result["reason"]


def test_scanner_wording_is_clarified():
    # 生成器固定单一扫描源，“扫描源”数量不再支持，需要澄清。
    fields, error = evidence("用3个扫描源扫描2个目标")
    assert fields is None
    result = portscan_request("用3个扫描源扫描2个目标", fields)
    assert result["status"] == "needs_clarification"


def test_ambiguous_scope_requires_clarification():
    fields, error = evidence("扫描三台主机1000个端口")
    assert fields is None
    result = portscan_request("扫描三台主机1000个端口", fields)
    assert result["status"] == "needs_clarification"
    assert "目标" in result["reason"]


def test_untrained_model_disagreement_is_advisory():
    # 指令适配器尚未训练端口扫描任务，模型输出不一致时不阻塞确定性解析。
    result = portscan_request("生成端口扫描流量", {"type": "portscan"}, {"type": "other"})
    assert result == {"task": "iec104.portscan",
                      "params": {"targets": 1, "rounds": 1,
                                 "ports": 1000, "scope": "total"}}
