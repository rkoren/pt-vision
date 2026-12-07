"""Knee alignment (knees caving inward) on a synthetic body filmed from known angles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ptvision.kinematics.knees import knee_alignment
from ptvision.kinematics.preprocess import preprocess
from ptvision.quality.checks import _view_check, check_knees
from tests.synthetic import StsTimeline, synthetic_sts_track_3d


def _reps(tl: StsTimeline) -> list[SimpleNamespace]:
    out = []
    for i in range(tl.n_reps):
        has_descent = i < len(tl.descent_start)
        out.append(
            SimpleNamespace(
                seat_off=tl.seat_off[i],
                stand_reached=tl.stand_reached[i],
                descent_start=tl.descent_start[i] if has_descent else None,
                seated_return=tl.seated_return[i] if has_descent else None,
            )
        )
    return out


@pytest.mark.parametrize("theta", [20.0, 30.0, 45.0])
@pytest.mark.parametrize("facing", [1, -1])
def test_knees_above_the_ankles_read_about_one(theta: float, facing: int) -> None:
    track, tl = synthetic_sts_track_3d(theta_deg=theta, facing=facing)
    ka = knee_alignment(track, _reps(tl))
    assert ka.assessable and ka.reason == "" and ka.toward_front is True
    assert len(ka.reps) == 5
    assert all(r.lowest == pytest.approx(1.0, abs=0.02) for r in ka.reps)
    assert ka.flagged(0.75) == []


def test_caving_reps_are_flagged_the_same_at_any_angle() -> None:
    lowest = []
    for theta in (20.0, 30.0, 45.0):
        track, tl = synthetic_sts_track_3d(theta_deg=theta, valgus_cm={1: 6.0, 3: 6.0})
        ka = knee_alignment(track, _reps(tl))
        assert [r.index for r in ka.flagged(0.75)] == [1, 3]
        lowest.append([r.lowest for r in ka.reps])
        # the frame of the lowest value is inside that repetition
        r1 = ka.reps[1]
        assert tl.seat_off[1] <= r1.frame <= tl.seated_return[1]
    # 6 cm in from 12 cm either side: the knees end up half as far apart as the ankles
    assert np.allclose(lowest, lowest[0], atol=0.02)
    assert lowest[0][1] == pytest.approx(0.5, abs=0.03)


def test_noisy_filtered_track_still_flags_the_right_reps() -> None:
    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={2: 6.0}, noise_px=1.0, seed=3)
    ka = knee_alignment(preprocess(track).filtered, _reps(tl))
    assert ka.assessable and [r.index for r in ka.flagged(0.75)] == [2]


def test_not_assessed_says_why_and_never_reads_as_no_caving() -> None:
    side, tl = synthetic_sts_track_3d(theta_deg=0.0)
    ka = knee_alignment(side, _reps(tl))
    assert not ka.assessable and "square" in ka.reason
    assert ka.reps == [] and np.all(np.isnan(ka.kasr))
    back, tl = synthetic_sts_track_3d(theta_deg=-30.0)
    ka = knee_alignment(back, _reps(tl))
    assert not ka.assessable and "behind" in ka.reason
    narrow, tl = synthetic_sts_track_3d(theta_deg=30.0, stance_half_cm=1.0)
    ka = knee_alignment(narrow, _reps(tl))
    assert not ka.assessable and "too close together" in ka.reason
    hidden, tl = synthetic_sts_track_3d(theta_deg=30.0)
    k = hidden.layout.index("RKnee")
    hidden.coords[tl.seat_off[0] :, 0, k] = np.nan
    ka = knee_alignment(hidden, _reps(tl))
    assert not ka.assessable and "right knee" in ka.reason
    check = check_knees(ka)
    assert check.name == "knee_alignment_view" and check.status == "warn"
    assert check.message.startswith("knees not assessed: the right knee")


def test_camera_turned_toward_the_front_passes_the_view_check() -> None:
    assert _view_check(0.42, True, "sagittal", toward_front=True).status == "pass"
    assert _view_check(0.42, True, "sagittal", toward_front=False).status == "warn"
    assert _view_check(0.42, True, "sagittal").status == "warn"
    assert _view_check(0.62, True, "sagittal", toward_front=True).status == "fail"


def _ctx(track, tl, params):  # type: ignore[no-untyped-def]
    from ptvision.clinical.metrics.base import MetricContext
    from ptvision.clinical.segmenters.sts import StsEvents, StsParams, StsRep

    reps = [
        StsRep(
            index=i,
            seat_off=r.seat_off,
            peak=r.stand_reached,
            stand_reached=r.stand_reached,
            descent_start=r.descent_start,
            seated_return=r.seated_return,
            lean_onset=None,
            rise_height=1.0,
        )
        for i, r in enumerate(_reps(tl))
    ]
    T = track.n_frames
    ev = StsEvents(
        reps,
        reps[0].seat_off,
        reps[-1].stand_reached,
        tl.fps,
        np.zeros(T),
        np.zeros(T),
        StsParams(),
    )
    return MetricContext(
        raw=track,
        track=track,
        angles=None,
        events=ev,
        capture=None,
        protocol=None,
        fps=tl.fps,
        params=params,  # type: ignore[arg-type]
    )


def test_metric_flags_only_with_a_threshold_and_agrees_with_its_stored_values() -> None:
    from ptvision.clinical.metrics.sts import knee_alignment as metric

    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={1: 6.0, 3: 6.0})
    off = metric(_ctx(track, tl, {}))
    assert off.threshold is None and off.flagged_events is None and off.flags == []
    assert off.value == pytest.approx(0.5, abs=0.03) and off.units == "ratio"
    on = metric(_ctx(track, tl, {"min_ratio": 0.75}))
    assert on.flagged_events == [1, 3] and on.threshold == 0.75
    assert on.note is not None and on.note.startswith("The knees came together in reps 2 and 4")
    # judged on the stored (rounded) values: a threshold equal to a stored value does not flag it
    edge = metric(_ctx(track, tl, {"min_ratio": on.per_event[1]}))  # type: ignore[index]
    assert edge.flagged_events is not None and 1 not in edge.flagged_events


def test_crossing_knees_and_the_left_right_check() -> None:
    from ptvision.clinical.protocol import load_protocol
    from ptvision.quality.checks import check_track

    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={0: 16.0, 2: 16.0})
    ka = knee_alignment(track, _reps(tl))
    assert ka.assessable and min(r.lowest for r in ka.reps) < 0  # the knees crossed
    lr = next(
        c for c in check_track(track, load_protocol("sts_5x")) if c.name == "left_right_stability"
    )
    assert lr.status == "pass"  # brief crossings in two reps don't trip the side-swap warning


def test_the_descent_after_the_last_stand_is_not_judged() -> None:
    """Stepping away after the fifth stand moves the knees; it is outside the timed test."""
    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={4: 6.0})
    ka = knee_alignment(track, _reps(tl))
    last = ka.reps[4]
    assert tl.seat_off[4] <= last.frame <= tl.stand_reached[4]  # only the final rise counts
    assert ka.flagged(0.75)[0].index == 4  # caving on the way up is still seen


def test_knee_verdict_is_the_one_rule() -> None:
    """The metric and the app's live preview judge with the same function"""
    from ptvision.clinical.metrics.sts import knee_verdict

    per = [0.49, 0.6, 0.74, 0.595]
    v = knee_verdict(per, 0.6)
    assert v.flagged == [0, 3]  # judged on the rounded value: 0.595 -> 0.59
    assert v.headline == "The knees came together in reps 1 and 4."
    assert v.rule.startswith("Provisional threshold") and "60% of the ankle width" in v.rule
    app = knee_verdict(per, 0.45, "app")
    assert app.flagged == [] and "not a clearance" in app.headline
    assert app.rule.startswith("Threshold set in the app: knees closer than 45%")
    off = knee_verdict(per, None)
    assert off.flagged is None and "No threshold set yet" in off.note
