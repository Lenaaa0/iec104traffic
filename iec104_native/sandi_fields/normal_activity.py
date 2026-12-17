"""Optional operating-condition coverage for normal station 6 only.

Use the same record stride to fit pace, conditional layouts, phase length
and recurrence. Equal exposure is a coverage experiment, not an estimate of
a site's duty cycle. No reference capture or downstream score enters inference.
"""
from itertools import groupby
from random import Random

from .normal_multiscale import STRIDE, draw_schedule
from .normal_regimes import repack_gi
from .normal_revisit import RevisitProfile, RevisitState


class ActivityProfile(RevisitProfile):
    fit_stride = STRIDE
    preserve_composite = True

    def session(self, seed):
        if not self.ready:
            raise ValueError('Insufficient normal activity support')
        return ActivityState(self, seed)


class ActivityState(RevisitState):
    def schedule_session(self, plans):
        self.schedule = draw_schedule(len(plans), self.profile, self.pace_rng, balanced=True)
        self.phase_lengths = [(band, sum(1 for _ in g)) for band, g in groupby(self.schedule)]
        return repack_gi(plans, self.profile.gi_shapes, Random(self.pace_rng.getrandbits(64)))

    def metadata(self):
        return dict(super().metadata(), model='normal-activity-v7',
                    regime_sampling='equal band exposure, empirical dwell and transition counts',
                    layout_training_stride=STRIDE, preserve_composite=True)
