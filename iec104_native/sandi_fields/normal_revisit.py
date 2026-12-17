"""Conditional revisit law for normal station telemetry.

Fit on opportunity counts, not by collecting the gaps of completed returns
alone. The gap is counted in both measured APDUs and Type 34 object visits.
No data are shared between generated sessions.
"""
from collections import Counter, defaultdict

from .normal_multiscale import MultiscaleProfile, MultiscaleState, STRIDE, activity_blocks, visits
from .normal_process import _runs
from .normal_regimes import RegimeState
from .planning import Plan, shape, weighted


def age_bin(age, cuts):
    return sum(age > limit for limit in cuts)


class VisitHistory:
    def __init__(self):
        self.apdu = 0
        self.ordinal = 0
        self.last = {}
        self.previous = None

    def category(self, signature):
        seen = [self.last[k] for k in signature if k in self.last]
        if not seen:
            return None
        frame, order = max(seen)
        return (age_bin(self.ordinal-order, (3, 5, 8, 12, 20, 32)),
                age_bin(self.apdu-frame, (12, 24, 48, 96, 192)))

    def record(self, layout):
        for frame in layout[1]:
            self.apdu += 1
            if frame[0] == 'I' and frame[1] == 34 and frame[3] == 3:
                for ioa, _, _ in frame[-1]:
                    key = layout[0], frame[5], ioa
                    self.ordinal += 1
                    self.last[key] = (self.apdu, self.ordinal)
                    self.previous = key


class RevisitLaw:
    """Shrink sparse band counts towards all-mode frequencies for the same layout."""
    def __init__(self, layouts, flows, driver, unit, pools):
        self.signatures = {i: visits(layouts[i]) for pool in pools.values() for i in pool}
        self.weights = {}
        self.observed = Counter()
        self.expected = Counter()
        self.follow = Counter()
        self.origins = Counter()
        self.frequency = Counter()
        self.return_bins = defaultdict(Counter)
        self.total = 0
        by_mode = defaultdict(Counter)
        blocks = []
        for run in _runs(layouts, flows):
            labels = list(activity_blocks(layouts, run, driver, unit))
            history = VisitHistory()
            for i,(idx,*_) in enumerate(run):
                layout = layouts[idx]
                band = labels[i//STRIDE] if i//STRIDE < len(labels) else None
                if idx in self.signatures and band is not None:
                    sh = shape(layout)
                    by_mode[band,sh][idx] += 1
                    point = self.signatures[idx][0]
                    age = history.category(self.signatures[idx])
                    bucket = 6 if age is None else age[0]
                    depth = age_bin(history.ordinal, (4, 10, 20, 40))
                    self.return_bins[band,depth][bucket] += 1
                    self.return_bins[None,depth][bucket] += 1
                    if history.previous is not None:
                        self.follow[history.previous,point] += 1
                        self.origins[history.previous] += 1
                    self.frequency[point] += 1
                    self.total += 1
                    # Rolling state is copied only during fitting and discarded.
                    blocks.append((band,sh,idx,history.apdu,history.ordinal,dict(history.last)))
                history.record(layout)
        for key, counts in by_mode.items():
            pool = pools[key[1]]
            size = sum(pool.values())
            self.weights[key] = {idx:counts[idx]+12*n/size for idx,n in pool.items()}
        for band,sh,idx,a,n,last in blocks:
            history = VisitHistory()
            history.apdu,history.ordinal,history.last = a,n,last
            weights = self.weights[band,sh]
            if len(weights) < 2:
                continue
            scale = sum(weights.values())
            self.observed[band, history.category(self.signatures[idx])] += 1
            for option,mass in weights.items():
                self.expected[band,history.category(self.signatures[option])] += mass/scale

    def candidates(self, band, sh, history):
        weights = self.weights.get((band,sh))
        if not weights or len(weights)<2:
            return weights
        result = {}
        buckets = defaultdict(list)
        for idx,mass in weights.items():
            sig = self.signatures[idx]
            k = band,history.category(sig)
            # Exposure-normalized recurrence probability. Keep every legal
            # option possible even when a particular age was never observed.
            recurrence = (self.observed[k]+2.)/(self.expected[k]+2.)
            transition = 1.
            prev=history.previous
            if prev is not None and self.origins[prev]:
                base=(self.frequency[sig[0]]+1)/(self.total+len(self.frequency))
                transition=(self.follow[prev,sig[0]]+24*base)/((self.origins[prev]+24)*base)
            result[idx]=mass*recurrence*transition**.5
            buckets[6 if k[1] is None else k[1][0]].append(idx)
        # A short trace often ends before a second observation. Condition
        # novelty on the available history, pooling unseen and long absences.
        depth = age_bin(history.ordinal, (4, 10, 20, 40))
        if depth and len(buckets)>1:
            local = self.return_bins[band,depth]
            global_counts = self.return_bins[None,depth]
            global_mass = sum(global_counts.values()) or 1
            for bucket, options in buckets.items():
                desired = local[bucket] + 16*global_counts[bucket]/global_mass + .5
                # Finite-run correction selected on development captures:
                # 4–12 intervening observations (5th to 13th visit).
                # Do not force an exact interval or exclude novel points.
                if bucket in (1,2,3):
                    desired *= 3.
                available = sum(result[idx] for idx in options)
                for idx in options:
                    result[idx] *= desired/available
        return result


class RevisitProfile(MultiscaleProfile):
    def __init__(self,layouts,flows,dynamics,boundaries):
        super().__init__(layouts,flows,dynamics,boundaries)
        self.point_inventory = set()
        self.coverage_layouts = []
        if self.ready:
            self.law=RevisitLaw(layouts,flows,self.driver,self.bounds.unit,self.pools)
            self.ready=self.law.total>=128
            self._build_coverage(layouts,flows)

    def _build_coverage(self,layouts,flows):
        """Rare, background-safe training layouts ordered by training frequency.

        Coverage records replace only background plans; their layouts contain
        no cot-20 data and no system commands, so they cannot advance the
        scheduled transaction state.
        """
        from collections import Counter
        from .generate import structure
        from .events import usable
        freq = Counter()
        for _, _, raw in flows:
            for row in raw:
                if row is not None and usable(layouts[row[0]]):
                    freq[row[0]] += 1
        items = []
        for code, count in freq.items():
            layout = layouts[code]
            server, frames = layout
            if not server:
                continue
            safe = True
            has_i = False
            points = set()
            for f in frames:
                if f[0] != 'I':
                    continue
                has_i = True
                if f[1] in (100, 103) or f[3] == 20:
                    safe = False
                    break
                points.update((server, f[5], f[1], o[0]) for o in f[-1])
            if safe and has_i and points:
                items.append((count, code, points))
        items.sort(key=lambda x: x[0])
        self.coverage_layouts = items

    def session(self,seed,length=0):
        if not self.ready:
            raise ValueError('Insufficient normal revisit support')
        return RevisitState(self,seed,length)


class RevisitState(MultiscaleState):
    def __init__(self,profile,seed,length=0):
        super().__init__(profile,seed)
        self.visits_state=VisitHistory()
        self.coverage_budget = min(6, max(0, length // 150))
        self.coverage_window = max(0, int(length * 0.6))

    def coverage_plan(self,seen,index,plan):
        """Replace a background plan with the rarest layout covering unseen points."""
        if self.coverage_budget <= 0 or index < self.coverage_window:
            return None
        unseen = self.profile.point_inventory - seen
        if not unseen:
            return None
        for _, code, points in self.profile.coverage_layouts:
            if points & unseen:
                self.coverage_budget -= 1
                return Plan(self.profile.layouts[code], plan.gap_us, plan.role, neural_gap=True)
        return None

    def _background_plan(self,plan,require_business):
        # The earlier cooldown in MultiscaleState is intentionally bypassed.
        plan=RegimeState._background_plan(self,plan,require_business)
        if plan.role!='background' or not visits(plan.layout):
            return plan
        choices=self.profile.law.candidates(self.band,shape(plan.layout),self.visits_state)
        if choices and len(choices)>1:
            idx=weighted(choices,self.visit_rng)
            self.usage['revisit_conditioning']+=1
            return Plan(self.profile.layouts[idx],plan.gap_us,plan.role,neural_gap=True)
        return plan

    def prepare(self,plan,require_business=False):
        plan=super().prepare(plan,require_business)
        self.visits_state.record(plan.layout)
        return plan

    def metadata(self):
        return dict(super().metadata(),model='normal-revisit-v6',
                    visit_policy='mode, APDU age, visit age, preceding channel',
                    development_correction=dict(intervening_visits=[4,12],weight=3.),
                    visit_training_records=self.profile.law.total,
                    visited_channels=len(self.visits_state.last))
