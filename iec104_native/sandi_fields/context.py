"""Causal transaction and measurement inputs for field continuation."""
import math

from iec104_native.sandi_peft.data import History
from iec104_native.sandi2.fields import entries

REPRESENTATIONS = ("legacy", "absolute", "delta")
ANALOG = (9, 13, 34, 36)


class EventContext:
    def __init__(self, representation):
        self.representation = representation
        self.transactions = History(None)
        self.values = {}

    def prefix(self):
        if self.representation == "legacy":
            return ()
        tx = self.transactions
        if tx.gi:
            _, phase, start, count, _ = tx.gi
            age = round(16 * math.log1p((tx.time_us - start) / 1000))
        else:
            phase = count = age = 0
        return phase, min(age, 255), min(count, 255), int(tx.clock is not None)

    def anchor(self, key):
        if self.representation == "delta" and key[2] in ANALOG:
            i, value = self.values.get(key, (-100, 0))
            if self.transactions.index - i <= 32:
                return value
        return 0

    def ingest(self, layout, gap, values, clocks):
        tx = self.transactions
        tx.time_us += max(0, gap)
        if self.representation == "legacy":
            return
        for key, value, _ in entries(layout, values, clocks):
            if key[2] in ANALOG:
                self.values[key] = tx.index, value
        tx.update_transactions(layout, [0] * 8)
        tx.index += 1
