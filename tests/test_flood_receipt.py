import pytest

from iec104_native.scripts.run_instruction import evidence, flood_request


def receipt(text):
    fields, error = evidence(text)
    assert error is None
    return flood_request(text, fields)


def test_receipt_matches_offline_sample_request():
    assert receipt("一份洪泛样本，共32包") == {
        "task": "iec104.flood", "params": {"packets": 32},
    }


@pytest.mark.parametrize(("text", "status"), [
    ("一份洪泛样本", "needs_clarification"),
    ("一份洪泛样本，共32包，颜色为红", "rejected"),
    ("一份洪泛样本，共32包，HTTP状态码为成功", "rejected"),
    ("一份洪泛样本，每条32包", "rejected"),
    ("一份洪泛样本，两条连接共32包", "rejected"),
])
def test_missing_or_unhandled_constraints(text, status):
    assert receipt(text)["status"] == status
