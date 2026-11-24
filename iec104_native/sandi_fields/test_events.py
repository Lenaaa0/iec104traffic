"""Round-trip independently emitted fields for the eight SANDI TypeIDs."""
import pytest

from iec104_native.sandi2.codec import FORM, parse_segment, serialize
from iec104_native.sandi_peft.generate import IDLE
from .context import EventContext
from .events import encode, select_record
from .station import StationPoints


def consume(tokens, **kwargs):
    schema = select_record(**kwargs)
    domain = next(schema)
    for token in tokens:
        assert token in domain
        try:
            domain = schema.send(token)
        except StopIteration as done:
            return done.value
    raise AssertionError("Incomplete field record")


@pytest.mark.parametrize("tid,cause,server,value", [
    (1, 3, True, 1), (9, 20, True, 4750), (13, 20, True, -34.625),
    (30, 3, True, 129), (34, 3, True, -32768), (36, 3, True, -1108.793),
    (100, 6, False, 20), (103, 7, True, None),
])
def test_protocol_round_trip(tid, cause, server, value):
    _, quality, timed = FORM[tid]
    ioa = 0 if tid in (100, 103) else 50301
    layout = (server, (("I", tid, 0, cause, 0, 302,
                        ((ioa, 128 if quality else 0, (0, 0, 0, 0, 0) if timed else ()),)), ("S",)))
    values = [] if value is None else [value]
    generated = consume(encode(layout, 3605, values))
    assert generated[:3] == (layout, 3605, values)
    when = 1_700_000_000_000
    raw = serialize(layout, generated[2], generated[3], [b"\0" * 4, b"\x01\0\0\0"], when)
    decoded, out_values, _, _ = parse_segment(raw, server, when)
    assert decoded[1][0][:6] == layout[1][0][:6]
    assert out_values == pytest.approx(values)


def test_station_combines_independently_observed_points_in_one_sq_frame():
    catalog = StationPoints()
    for ioa in (50301, 50302, 50310):
        catalog.observe((True, (("I", 13, 0, 20, 46, 302, ((ioa, 0, ()),)),)))
    catalog.finish()
    layout = (True, (("I", 13, 1, 20, 46, 302, ((50301, 0, ()), (50302, 0, ()))),))
    assert consume(encode(layout, 940, [1.25, -1.5]), station=catalog)[:3] == (layout, 940, [1.25, -1.5])
    broken = (True, (("I", 13, 1, 20, 46, 302, ((50310, 0, ()), (50311, 0, ()))),))
    with pytest.raises(AssertionError):
        consume(encode(broken, 940, [1.25, -1.5]), station=catalog)


def test_delta_round_trip_with_prior_measurement():
    context = EventContext("delta")
    layout = (True, (("I", 34, 0, 3, 0, 302, ((50301, 0, (0, 0, 0, 0, 0)),)),))
    context.ingest(layout, 940, [-32768], [0])
    assert consume(encode(layout, 940, [32767], context), context=context)[2] == [32767]


def test_guard_only_admits_transaction_progress_at_packet_limit():
    def layout(direction, tid, cause, ioa=0):
        return direction, (("I", tid, 0, cause, 46, 302, ((ioa, 0, ()),)),)

    catalog = StationPoints()
    for frame in (layout(False, 100, 6), layout(True, 100, 7), layout(True, 1, 20, 1), layout(True, 100, 10)):
        catalog.observe(frame)
    catalog.finish()
    assert (100, 6, 46, 302) in catalog.candidates(False, IDLE, 3)
    assert (100, 6, 46, 302) not in catalog.candidates(False, IDLE, 2)
    assert catalog.candidates(True, ((46, 302), 1, None), 2) == ((100, 7, 46, 302),)
    assert catalog.candidates(True, ((46, 302), 3, None), 0) == ((100, 10, 46, 302),)
    final = layout(True, 100, 10)
    prefix = dict(station=catalog, guard_state=((46, 302), 3, None), remaining=10, gi_time=(3000, 4000))
    assert consume(encode(final, 2666, [20]), **prefix)[:3] == (final, 2666, [20])
    with pytest.raises(AssertionError):
        consume(encode(final, 3605, [20]), **prefix)
