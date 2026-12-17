"""Connection-local activity durations, gap memory and measurement revisits.

Only normal training runs supply counts. Duration and timing statistics stop
at capture gaps. A plan samples new states, not stored sequences.
"""
from collections import Counter, defaultdict
from itertools import groupby
from math import sqrt
from random import Random

import numpy as np

from .gap_codec import gap_bin
from .context import physical_key
from .events import FLOAT_SCALE
from .normal_process import ProcessState, _kind, _runs, _samples
from .normal_regimes import RegimeProfile, RegimeState, activity, repack_gi
from .planning import Plan, shape, weighted
from ..sandi2.fields import entries

STRIDE = 32


def snapshot_support(layouts, flows, minimum=32, fraction=.95):
    """Infer which polled channels return the latest reported measurement."""
    total, unchanged = Counter(), Counter()
    for run in _runs(layouts, flows):
        last = {}
        for idx, _, values, clocks in run:
            layout = layouts[idx]
            items = iter(entries(layout, values, clocks))
            for frame in layout[1]:
                if frame[0] != 'I':
                    continue
                for _, quality, _ in frame[-1]:
                    key, value, _ = next(items)
                    if key[2] not in (9, 13, 34, 36):
                        continue
                    point = physical_key(key)
                    if value is None or not np.isfinite(value) or quality & 128:
                        last.pop(point, None)
                        continue
                    scaled = round(value * (FLOAT_SCALE if point[2] == 13 else 1))
                    if frame[3] == 20 and point in last:
                        total[point] += 1
                        unchanged[point] += int(last[point] == scaled)
                    last[point] = scaled
    return {k: (unchanged[k], n) for k, n in total.items()
            if n >= minimum and unchanged[k] >= fraction*n}


def activity_blocks(layouts, run, driver, unit):
    """Unknown blocks interrupt transition counts instead of bridging a gap."""
    for offset in range(0, len(run) - STRIDE + 1, STRIDE):
        previous = None
        steps = []
        for idx, _, values, clocks in run[offset:offset + STRIDE]:
            for batch in _samples(layouts[idx], values, clocks):
                if driver not in batch:
                    continue
                level = batch[driver]
                if level is not None and previous is not None:
                    steps.append(level - previous)
                previous = level
        yield activity(steps, unit)


def visits(layout):
    return tuple((layout[0], f[5], o[0]) for f in layout[1]
                 if f[0] == 'I' and f[1] == 34 and f[3] == 3 for o in f[-1])


def duration_counts(labels, lengths, transitions):
    last = None
    for band, items in groupby(labels):
        if band is not None:
            lengths[band][sum(1 for _ in items)] += 1
            if last is not None:
                transitions[last][band] += 1
        last = band


def draw_schedule(n, profile, rng, *, balanced=False):
    """Sample dwell lengths and order subject to a finite session budget."""
    if n == 0:
        return []
    size = (n + STRIDE - 1) // STRIDE
    weights = [1. if balanced else sqrt(len(profile.paces[b])) for b in profile.bands]
    cdf = np.cumsum(weights) / sum(weights)
    phase = rng.random()
    remaining = Counter(profile.bands[min(len(cdf)-1, int(np.searchsorted(cdf, (i+phase)/size)))]
                        for i in range(size))
    chunks = []
    while remaining:
        if not chunks:
            band = weighted(remaining, rng)
        else:
            last = chunks[-1][0]
            counts = profile.moves.get(last, {})
            choices = {b: n**.5 * (counts.get(b, 0) + .25 / (1 + abs(last-b))**2)
                       for b, n in remaining.items() if b != last}
            band = weighted(choices, rng) if choices else last
        duration = min(remaining[band], weighted(profile.durations[band], rng))
        remaining[band] -= duration
        if not remaining[band]:
            del remaining[band]
        if chunks and chunks[-1][0] == band:
            chunks[-1] = band, chunks[-1][1] + duration
        else:
            chunks.append((band, duration))
    # Randomize internal boundaries without changing packet totals or order.
    result = []
    position = 0
    for i, (band, duration) in enumerate(chunks):
        position += STRIDE * duration
        end = n if i+1 == len(chunks) else min(n, position + rng.randint(-12, 12))
        result.extend([band] * max(0, end - len(result)))
    return result


class MultiscaleProfile(RegimeProfile):
    def __init__(self, layouts, flows, dynamics, boundaries):
        super().__init__(layouts, flows, dynamics, boundaries)
        if not self.ready:
            return
        self.moves = defaultdict(Counter)
        self.durations = defaultdict(Counter)
        self.snapshots = snapshot_support(layouts, flows)
        waits = defaultdict(list)
        gap_history = defaultdict(list)
        for run in _runs(layouts, flows):
            labels = list(activity_blocks(layouts, run, self.driver, self.bounds.unit))
            duration_counts(labels, self.durations, self.moves)
            last = {}
            previous = None
            for i, (idx, gap, _, _) in enumerate(run):
                layout = layouts[idx]
                for point in visits(layout):
                    if point in last and i > last[point]:
                        waits[point].append(i - last[point])
                    last[point] = i
                kind = _kind(layout)
                band = labels[i // STRIDE] if i // STRIDE < len(labels) else None
                if previous is not None and gap >= 0 and band is not None:
                    for key in gap_keys(band, previous[0], previous[1], kind):
                        gap_history[key].append(int(gap))
                previous = kind, gap_bin(gap, boundaries) // 32
        self.bands = [b for b in self.bands if sum(self.durations[b].values()) >= 3]
        self.ready = len(self.bands) >= 3
        self.revisit = {k: max(1, int(np.quantile(v, .25))) for k,v in waits.items() if len(v) >= 24}
        self.pools = defaultdict(Counter)
        for idx, count in self.by_band_for_visits().items():
            self.pools[shape(layouts[idx])][idx] = count
        self.gap_memory = {}
        for key, gaps in gap_history.items():
            if len(gaps) >= 64:
                hist = defaultdict(list)
                for gap in sorted(gaps):
                    hist[gap_bin(gap, boundaries)].append(gap)
                self.gap_memory[key] = dict(hist)

    def by_band_for_visits(self):
        counts = Counter()
        for band in self.bands:
            counts.update({idx: n for idx, n in self.by_band[band,None,None].items()
                           if visits(self.layouts[idx])})
        return counts

    def session(self, seed):
        if not self.ready:
            raise ValueError('Insufficient contiguous normal training support')
        return MultiscaleState(self, seed)


def gap_keys(band, previous, quartile, kind):
    # Back off within a regime before using the older global histograms.
    return ((band, previous, quartile, kind),
            (band, previous, None, kind),
            (band, previous[0], quartile, kind[0]),
            (band, previous[0], None, kind[0]))


class MultiscaleState(RegimeState):
    def __init__(self, profile, seed):
        super().__init__(profile, seed)
        self.visit_rng = Random(seed ^ 0x52455649)
        self.last_seen = {}
        self.last_gap = None
        self.target_speed = None
        self.phase_lengths = []
        self.poll = False

    def schedule_session(self, plans):
        self.schedule = draw_schedule(len(plans), self.profile, self.pace_rng)
        self.phase_lengths = [(band, sum(1 for _ in g)) for band, g in groupby(self.schedule)]
        return repack_gi(plans, self.profile.gi_shapes, Random(self.pace_rng.getrandbits(64)))

    def _change(self, band):
        if self.pending:
            self.pending = frozenset()
            self.usage['expired_group_boundaries'] += 1
        self.band = band
        self.pace = self.pace_rng.choice(self.profile.paces[band])
        self.target_speed = self.pace.speed
        if self.velocity == 0:
            self.velocity = self.target_speed
        forecast = self.level + 8*self.direction*self.target_speed
        b = self.profile.bounds
        if not b.low <= forecast <= b.high:
            self.direction *= -1
        self.visits[band] += 1

    def _move(self):
        # Blend velocity over consecutive physical updates, not cache tokens.
        self.velocity += .32*(self.target_speed - self.velocity)
        super()._move()

    def _background_plan(self, plan, require_business):
        plan = super()._background_plan(plan, require_business)
        if plan.role != 'background' or not visits(plan.layout):
            return plan
        pool = self.profile.pools.get(shape(plan.layout))
        if pool and len(pool) > 1:
            weights = {}
            for idx, n in pool.items():
                points = visits(self.profile.layouts[idx])
                factor = min(min(1., (self.index-self.last_seen.get(k, -10**9)) /
                                 self.profile.revisit.get(k, 1)) for k in points)
                weights[idx] = n * (.03 + .97*factor**2)
            idx = weighted(weights, self.visit_rng)
            plan = Plan(self.profile.layouts[idx], plan.gap_us, plan.role, neural_gap=True)
            self.usage['revisit_conditioning'] += 1
        return plan

    def observe_gap(self, gap):
        self.last_gap = gap_bin(gap, self.profile.boundaries) // 32

    def _observe(self, keys):
        if not self.poll:
            super()._observe(keys)

    def numeric_prior(self, key, context, cot):
        pk = physical_key(key)
        if cot == 20 and pk in self.profile.snapshots:
            last = context.physical.get(pk)
            if last is not None:
                scale = FLOAT_SCALE if pk[2] == 13 else 1
                if pk in self.targets:
                    # Trajectory channels keep their stronger curve prior.
                    return {round(last[2] * scale): 1}
                # Non-target snapshot channels were hard-repeated and froze.
                # Let the train-only conditional prior (support/dynamics, mix
                # from value_prior_mix) evolve them, anchored on physical state.
                self.usage['snapshot_conditional'] += 1
                return None
        return super().numeric_prior(key, context, cot)

    def prepare(self, plan, require_business=False):
        band = self.schedule[self.index]
        if band != self.band:
            self._change(band)
        previous = self.prev
        self.index += 1
        self.poll = (plan.role == 'interrogation' and
                     all(f[0] == 'I' and f[3] == 20 for f in plan.layout[1]))
        plan = ProcessState.prepare(self, plan, require_business)
        if plan.neural_gap and previous is not None and self.last_gap is not None:
            for key in gap_keys(self.band, previous, self.last_gap, self.prev):
                hist = self.profile.gap_memory.get(key)
                if hist:
                    plan.gap_histogram = hist
                    self.usage['gap_memory'] += 1
                    break
        for k in visits(plan.layout):
            self.last_seen[k] = self.index
        return plan

    def metadata(self):
        m = super().metadata()
        m.pop('window_records', None)
        return dict(m, model='normal-multiscale-v5', training_stride=STRIDE,
                    phases=self.phase_lengths, revisit_channels=len(self.profile.revisit),
                    snapshot_channels=len(self.profile.snapshots),
                    regime_sampling='training dwell and transition counts, stratified exposure')
