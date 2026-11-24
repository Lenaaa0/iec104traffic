"""Time Sampler v1 测试。"""

from __future__ import annotations

import pytest

from iec104_native.time_sampler import (
    ReplayTimeline,
    TimeSampler,
    TimingObservation,
)


def _observations() -> list[TimingObservation]:
    return [
        TimingObservation("t1", 0, "periodic", 0.1, 0.1),
        TimingObservation("t1", 1, "response", 0.2, 0.3),
        TimingObservation("t2", 0, "periodic", 0.3, 0.3),
    ]


def test_synthetic_mode_is_deterministic() -> None:
    sampler = TimeSampler(mode="synthetic", seed=1, synthetic_interval=0.01)
    first = sampler.sample(3, ["periodic"] * 3)
    second = sampler.sample(3, ["periodic"] * 3)
    assert first == second
    assert first[0] == [0.01, 0.02, 0.03]


def test_sherlock_mode_uses_real_observation_distribution() -> None:
    sampler = TimeSampler(_observations(), mode="sherlock", seed=1)
    relative, interarrivals = sampler.sample(4, ["periodic", "response"] * 2)
    assert len(relative) == len(interarrivals) == 4
    assert all(delta > 0 for delta in interarrivals)
    assert relative == sorted(relative)


def test_replay_mode_preserves_source_timeline() -> None:
    timeline = ReplayTimeline(
        template_id="t1",
        relative_times=(0.1, 0.3, 0.6),
        interarrivals=(0.1, 0.2, 0.3),
        time_classes=("periodic", "response", "periodic"),
    )
    sampler = TimeSampler(replay_timelines=[timeline], mode="replay", seed=1)
    relative, interarrivals = sampler.sample(3, ["periodic"] * 3)
    assert relative == [0.1, 0.3, 0.6]
    assert interarrivals == [0.1, 0.2, 0.3]


def test_sampler_rejects_mismatched_time_classes() -> None:
    sampler = TimeSampler(mode="synthetic", seed=1)
    with pytest.raises(ValueError):
        sampler.sample(2, ["periodic"])


def test_sherlock_mode_requires_observations() -> None:
    with pytest.raises(ValueError):
        TimeSampler(mode="sherlock")
