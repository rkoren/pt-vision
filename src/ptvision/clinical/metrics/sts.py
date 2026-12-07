"""Sit-to-stand metrics. Tier 1 = timing and counting; tier 2 = angles at events."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np

from ptvision.clinical.metrics.base import Metric, MetricContext
from ptvision.clinical.registry import METRICS, register_metric
from ptvision.clinical.segmenters.sts import StsEvents

# Reference values are from Bohannon 2006 (doi:10.2466/pms.103.1.215-222)
BERTRAND_2026 = (
    "Bertrand JK et al. PLOS Digit Health 2026;5(1):e0001172, doi:10.1371/journal.pdig.0001172"
)
CITE_5XSTS = (
    "Bohannon RW. Percept Mot Skills 2006;103:215-222, doi:10.2466/pms.103.1.215-222 (reference "
    f"values); markerless timing vs clinician (another app): {BERTRAND_2026}."
)
CITE_30S = f"Markerless count vs clinician (another app): {BERTRAND_2026}."
CITE_ANGLES = (
    "Error: RMSE against lab motion capture at force-plate seat-offs, phones 20-30° off the side "
    "(OpenCap LabValidation, Uhlrich et al. 2023; notebooks/validation.ipynb)."
)
# the ± of each angle metric: in the eval-video summary.json, by_view["70"]
# <metric>_shipped_rmse median (the protocol's shoulder stretch), evaluated 2026-10-30 (UTC)
ANGLE_RMSE_DEG = {
    "knee_flexion_at_seat_off": 10.7,
    "trunk_lean_at_seat_off": 2.6,
    "peak_trunk_lean_rising": 2.5,
}
CITE_DERIVED = (
    "Derived from the same seat-off and stand events as the total time; not separately validated."
)


def _events(ctx: MetricContext) -> StsEvents:
    ev = ctx.events
    if not isinstance(ev, StsEvents):
        raise TypeError("STS metrics need StsEvents")
    return ev


def _make(name: str, **kw: Any) -> Metric:
    """Build a Metric with label/units/tier/version/citation taken from the registry entry."""
    e = METRICS[name]
    return Metric(
        name=e.name,
        label=e.label,
        units=e.units,
        tier=e.tier,
        method_version=e.version,
        citation=e.citation,
        **kw,
    )


def _mean_sd(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else None)


def _timing(name: str, vals: list[float]) -> Metric:
    mean, sd = _mean_sd(vals)
    return _make(
        name,
        value=None if mean is None else round(mean, 2),
        error=None if sd is None else round(sd, 2),
        error_kind="sd",
        n_events=len(vals),
        per_event=[round(v, 3) for v in vals],
    )


@register_metric(
    "sts_total_time",
    version="0.1.0",
    tier=1,
    label="Five-times sit-to-stand time",
    units="s",
    citation=CITE_5XSTS,
)
def sts_total_time(ctx: MetricContext) -> Metric:
    """Time from first seat-off to the fifth full stand (or fifth sit, per protocol end_rule)."""
    ev = _events(ctx)
    value = ev.total_time_s
    return _make(
        "sts_total_time",
        value=None if value is None else round(value, 2),
        error=round(2.0 / ctx.fps, 3),
        error_kind="resolution",
        # the repetitions the timing actually spans (a clip with extra stands is timed on the
        # first n_reps_expected; handoff eval 6 flagged n_events 10 with "timing uses the first 5")
        n_events=min(ev.n_reps, ev.params.n_reps_expected)
        if ev.params.n_reps_expected > 0
        else ev.n_reps,
        flags=list(ev.warnings),
        note=f"start: {ev.params.start_rule}, end: {ev.params.end_rule}",
    )


@register_metric(
    "sts_rep_count",
    version="0.1.0",
    tier=1,
    label="Repetitions detected",
    units="count",
    citation=CITE_5XSTS,
)
def sts_rep_count(ctx: MetricContext) -> Metric:
    """Number of complete sit-to-stand repetitions detected in the recording."""
    ev = _events(ctx)
    return _make("sts_rep_count", value=ev.n_reps, n_events=ev.n_reps)


@register_metric(
    "chair_stand_count_30s",
    version="0.1.0",
    tier=1,
    label="Chair stands in 30 s",
    units="count",
    citation=CITE_30S,
)
def chair_stand_count_30s(ctx: MetricContext) -> Metric:
    """Full stands completed within the 30-second window."""
    ev = _events(ctx)
    return _make(
        "chair_stand_count_30s", value=ev.n_in_window, n_events=ev.n_reps, flags=list(ev.warnings)
    )


@register_metric(
    "sts_rise_time",
    version="0.1.0",
    tier=2,
    label="Rise time (seat-off to stand)",
    units="s",
    citation=CITE_5XSTS,
)
def sts_rise_time(ctx: MetricContext) -> Metric:
    """Mean duration of the rising phase across repetitions."""
    ev = _events(ctx)
    return _timing("sts_rise_time", [(r.stand_reached - r.seat_off) / ctx.fps for r in ev.reps])


@register_metric(
    "sts_sit_time",
    version="0.1.0",
    tier=2,
    label="Sit time (descent start to seated)",
    units="s",
    citation=CITE_5XSTS,
)
def sts_sit_time(ctx: MetricContext) -> Metric:
    """Mean duration of the sitting-down phase across repetitions that end seated."""
    ev = _events(ctx)
    vals = [
        (r.seated_return - r.descent_start) / ctx.fps
        for r in ev.reps
        if r.descent_start is not None and r.seated_return is not None
    ]
    return _timing("sts_sit_time", vals)


@register_metric(
    "sts_cycle_time",
    version="0.1.0",
    tier=2,
    label="Cycle time (seat-off to next seat-off)",
    units="s",
    citation=CITE_5XSTS,
)
def sts_cycle_time(ctx: MetricContext) -> Metric:
    """Mean time between consecutive seat-offs."""
    ev = _events(ctx)
    vals = [(b - a) / ctx.fps for a, b in pairwise(r.seat_off for r in ev.reps)]
    return _timing("sts_cycle_time", vals)


def _angle_at(ctx: MetricContext, angle: str, frames: list[int]) -> list[float]:
    if angle not in ctx.angles.names:
        return []
    a = ctx.angles[angle]
    return [float(a[f]) for f in frames if 0 <= f < len(a) and not np.isnan(a[f])]


def _angle_metric(name: str, vals: list[float], side: str) -> Metric:
    mean, _sd = _mean_sd(vals)
    return _make(
        name,
        value=None if mean is None else round(mean),
        error=ANGLE_RMSE_DEG[name],
        error_kind="rmse",
        n_events=len(vals),
        side=side,
        per_event=[round(v, 1) for v in vals],
    )


@register_metric(
    "trunk_lean_at_seat_off",
    version="0.1.1",
    tier=2,
    label="Trunk forward lean at seat-off",
    units="deg",
    citation=CITE_ANGLES,
)
def trunk_lean_at_seat_off(ctx: MetricContext) -> Metric:
    """Trunk angle from vertical when the pelvis starts rising, averaged over repetitions."""
    ev = _events(ctx)
    vals = _angle_at(ctx, "trunk_lean", [r.seat_off for r in ev.reps])
    return _angle_metric("trunk_lean_at_seat_off", vals, "bilateral")


@register_metric(
    "peak_trunk_lean_rising",
    version="0.1.1",
    tier=2,
    label="Peak trunk forward lean during rise",
    units="deg",
    citation=CITE_ANGLES,
)
def peak_trunk_lean_rising(ctx: MetricContext) -> Metric:
    """Max trunk forward lean between lean onset (or seat-off) and full stand, per repetition."""
    ev = _events(ctx)
    vals: list[float] = []
    if "trunk_lean" in ctx.angles.names:
        a = ctx.angles["trunk_lean"]
        for r in ev.reps:
            s = r.lean_onset if r.lean_onset is not None else r.seat_off
            seg = a[s : r.stand_reached + 1]
            if seg.size and not np.all(np.isnan(seg)):
                vals.append(float(np.nanmax(seg)))
    return _angle_metric("peak_trunk_lean_rising", vals, "bilateral")


@register_metric(
    "knee_flexion_at_seat_off",
    version="0.1.1",
    tier=2,
    label="Knee flexion at seat-off",
    units="deg",
    citation=CITE_ANGLES,
)
def knee_flexion_at_seat_off(ctx: MetricContext) -> Metric:
    """Knee flexion (near side) at seat-off, averaged over repetitions."""
    ev = _events(ctx)
    vals = _angle_at(ctx, "knee_flexion", [r.seat_off for r in ev.reps])
    return _angle_metric("knee_flexion_at_seat_off", vals, ctx.angles.side)


# Knee caving
# For v1: one phone turned roughly 30° toward the front.
# No threshold by default, on our own clips healthy repetitions read about 1.3 seated, about 1.0
# standing, and dip to about 0.8-0.95 rising and lower in early descent, so a placeholder would
# flag healthy movement. The protocol's params.min_ratio turns the flag on once the PT sets it.
CITE_KNEES = (
    "Knee-to-ankle separation ratio from 2D video (as in Mizner RL et al. Clin J Sport Med "
    "2012;22(3):221-227). Not yet validated for sit-to-stand or for this camera placement; no "
    "flag until a threshold is set with the PT."
)


def _rep_list(reps: list[int]) -> str:
    """ "2", "2 and 4", "1, 3 and 5" (1-based)."""
    names = [str(r + 1) for r in reps]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


ThresholdSource = Literal["protocol", "app"]


@dataclass(frozen=True)
class KneeVerdict:
    flagged: list[int] | None  # 0-based repetitions below the threshold; None when there is none
    headline: str
    rule: str

    @property
    def note(self) -> str:
        return f"{self.headline} {self.rule}".strip()


def knee_verdict(
    per: list[float], min_ratio: float | None, source: str = "protocol"
) -> KneeVerdict:
    """Which repetitions are flagged at a threshold, and the sentence saying so. The
    metric and the app's live preview both call this, so a threshold the PT tries on screen judges
    exactly as a re-analysis would: on the stored, rounded per-repetition values."""
    if min_ratio is None:
        return KneeVerdict(None, "No threshold set yet (to be set with the PT); not flagged.", "")
    flagged = [i for i, v in enumerate(per) if round(v, 2) < min_ratio]
    below = f"knees closer than {min_ratio:.0%} of the ankle width"
    rule = (
        f"Threshold set in the app: {below}. Not yet validated."
        if source == "app"
        else f"Provisional threshold, not yet validated: {below}."
    )
    if flagged:
        word = "reps" if len(flagged) > 1 else "rep"
        return KneeVerdict(
            flagged, f"The knees came together in {word} {_rep_list(flagged)}.", rule
        )
    headline = (
        f"No repetition of {len(per)} came below the threshold, which is not yet validated, so "
        "this is not a clearance."
    )
    return KneeVerdict(flagged, headline, rule)


@register_metric(
    "knee_alignment",
    version="0.1.0",
    tier=3,
    label="Lowest knee separation (share of ankle width)",
    units="ratio",
    citation=CITE_KNEES,
)
def knee_alignment(ctx: MetricContext) -> Metric:
    """The lowest knee-to-ankle separation ratio over the repetitions (both legs, from the
    skeleton as filmed). per_event holds each repetition's lowest value, event_frames the frame
    it happened. With params.min_ratio set, flagged_events lists the repetitions below it (judged
    on the stored, rounded values, so every screen agrees). The value is None, with the reason in
    `note`, when the knees cannot be judged."""
    from ptvision.kinematics.knees import knee_alignment as measure

    ev = _events(ctx)
    raw = ctx.params.get("min_ratio")
    min_ratio = float(raw) if raw is not None else None
    source: ThresholdSource = (
        "app" if "min_ratio" in ctx.params.get("overridden", ()) else "protocol"
    )
    ka = measure(ctx.track, list(ev.reps))
    if not ka.assessable:
        return _make(
            "knee_alignment",
            value=None,
            side="bilateral",
            note=f"Knees not assessed: {ka.reason}.",
            flags=[f"knees not assessed: {ka.reason}"],
        )
    per = [round(r.lowest, 2) for r in ka.reps]
    v = knee_verdict(per, min_ratio, source)
    return _make(
        "knee_alignment",
        value=min(per) if per else None,
        n_events=len(per),
        side="bilateral",
        per_event=per,
        event_frames=[r.frame for r in ka.reps],
        threshold=min_ratio,
        threshold_source=source if min_ratio is not None else None,
        flagged_events=v.flagged,
        note=v.note,
        flags=[v.headline] if v.flagged else [],
    )
