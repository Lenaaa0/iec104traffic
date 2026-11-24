"""Protect multi-APDU transaction causality and rolling value inputs."""
from .data import CONTEXT, MEASUREMENT_INPUTS, History, Schema
from .generate import IDLE, advance, interactions


def test_interrogation_checks_direction_address_and_order():
    req = (False, 100, 6, 46, 302)
    confirm = (True, 100, 7, 46, 302)
    data = (True, 9, 20, 0, 302)
    end = (True, 100, 10, 46, 302)
    assert advance(IDLE, [confirm]) is None
    assert advance(IDLE, [req, data]) is None
    assert advance(IDLE, [req, confirm, end]) is None
    assert advance(IDLE, [req, confirm, (*data[:-1], 303), end]) is None
    assert advance(IDLE, [req, confirm, data, end]) == IDLE


def test_aggregate_interrogation_and_interleaved_clock():
    layout = (True, (("I", 100, 0, 7, 46, 302, ()), ("I", 1, 0, 20, 0, 302, ()),
                     ("S",), ("I", 103, 0, 7, 46, 302, ()), ("I", 100, 0, 10, 46, 302, ())))
    state = advance(IDLE, [(False, 103, 6, 46, 302), (False, 100, 6, 46, 302)])
    assert advance(state, interactions(layout)) == IDLE
    assert advance(IDLE, [(True, 103, 7, 46, 302)]) is None


def test_point_memory_expires_with_rolling_context():
    layout = (True, (("I", 34, 0, 3, 0, 302, ((44, 0, ()),)),))
    data = [("0", (2, 30000, 6), [(0, 1000, [100], []), (0, 2000, [130], [])])]
    schema = Schema([layout], data)
    history = History(schema)
    point = (True, 302, 34, 44)
    history.ingest(layout, 1000, [100])
    assert history.points([point])[1] == [100]
    for _ in range(CONTEXT):
        history.ingest((False, (("S",),)), 1000, [])
    assert history.points([point])[1] == [None]


def test_transaction_input_changes_only_after_observed_frames():
    def layout(server, tid, cause):
        return server, (("I", tid, 0, cause, 46, 302, ()),)

    req, confirm, data, end = (layout(*args) for args in ((False, 100, 6), (True, 100, 7),
                                                        (True, 9, 20), (True, 100, 10)))
    schema = Schema([req, confirm, data, end], [])
    history = History(schema)
    for i, event in enumerate((req, confirm, data, end)):
        x = history.ingest(event, 1000, [])[MEASUREMENT_INPUTS:]
        assert x[:3].tolist() == [float(i == n) for n in range(3)]
        if i == 2:
            assert x[3] > 0 and x[4] > 0 and x[5] == 0
        elif i == 3:
            assert not x.any()
