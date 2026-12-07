"""Knee alignment from both legs: do the knees come together during the stands?

Dynamic knee valgus (a knee caving inward) is sideways motion, which a true side view cannot
see. The capture guide turns the phone about 30° toward the person's front, so each joint's
side-to-side position shows up in image x with weight sin θ, next to its front-to-back position
with weight cos θ.

The measure is the knee-to-ankle separation ratio, the 2D screening measure used from frontal
video (knee separation over ankle separation; e.g. Mizner et al. 2012, Clin J Sport Med):

    KASR(t) = (x_LKnee(t) - x_RKnee(t)) / median_t(x_LAnkle - x_RAnkle)

- Both separations are scaled by the same sin θ, so the ratio largely cancels the camera angle.
- Forward knee travel common to both knees cancels in the difference.
- The feet stay planted during the test, so the ankle separation is one number per recording.
- Standing with the knees over the ankles reads about 1; lower means the knees are closer
  together than the ankles, and below 0 that they crossed in the image. It is not 1 throughout a
  healthy repetition: on our own clips it reads about 1.3 seated (knees apart) and dips to about
  0.8-0.95 while rising, lower in early descent. Whether to judge the lowest value, the rise and
  descent separately, or the drop from the repetition's standing value is for the PT session.

It is computed from the filtered skeleton as filmed. The view correction's horizontal stretch
assumes all motion is front-to-back and would distort exactly this sideways motion.

It cannot say which knee caved without assuming that both knees travel forward equally. That
assumption fails for someone who favors one leg, so it is not made here.

"Not assessed" is not "no caving". The knees are only judged when:
- the camera is turned toward the person's front by at least `MIN_VIEW_DEG`, measured;
- both knees and both ankles are tracked through the repetitions;
- the feet are far enough apart in the image for the ratio to be stable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ptvision.kinematics.view import estimate_view_shoulders
from ptvision.pose.track import PoseTrack

# Provisional gates on whether the knees can be judged, to be revisited with the PT filming
# session (not tuned on evaluation data).
# The shoulder estimate reads θ about 5-10° low, so 15° measured is roughly 20-25° true.
MIN_VIEW_DEG = 15.0
MIN_TRACKED_FRACTION = 0.8  # of repetition frames, for each knee and ankle
MIN_ANKLE_SEP_OF_SHANK = 0.10  # projected ankle separation over shank length
KNEES = ("LKnee", "RKnee", "LAnkle", "RAnkle")


@dataclass(frozen=True)
class RepKnees:
    """The lowest knee-to-ankle separation ratio of one repetition, rising or lowering."""

    index: int  # 0-based repetition
    lowest: float
    frame: int


@dataclass(frozen=True)
class KneeAlignment:
    kasr: np.ndarray  # (T,) NaN where a knee is missing or the ratio is not defined
    assessable: bool
    reason: str  # why not, in plain words; empty when assessable
    theta_deg: float | None  # measured camera angle off the side view
    toward_front: bool | None
    tracked: dict[str, float] = field(default_factory=dict)  # share of rep frames per keypoint
    ankle_sep_of_shank: float | None = None
    reps: list[RepKnees] = field(default_factory=list)

    def flagged(self, min_ratio: float) -> list[RepKnees]:
        """Repetitions whose knees came closer together than `min_ratio` of the ankle width."""
        return [r for r in self.reps if r.lowest < min_ratio]


def rep_windows(reps: list[object]) -> list[tuple[int, np.ndarray]]:
    """(rep index, frames) for each repetition: seat-off to standing, plus the descent to the
    next repetition. The descent after the last stand is left out: the timed test ends at that
    stand, and people often step or turn to walk away there, which moves the knees."""
    out: list[tuple[int, np.ndarray]] = []
    for i, r in enumerate(reps):
        seat_off, stand = int(r.seat_off), int(r.stand_reached)  # type: ignore[attr-defined]
        frames = list(range(seat_off, stand + 1))
        d0, d1 = getattr(r, "descent_start", None), getattr(r, "seated_return", None)
        if d0 is not None and d1 is not None and i < len(reps) - 1:
            frames += range(int(d0), int(d1) + 1)
        out.append((i, np.asarray(frames, dtype=int)))
    return out


def window_series(ka: KneeAlignment, reps: list[object]) -> tuple[np.ndarray, np.ndarray]:
    """The ratio only where repetitions are judged (NaN elsewhere, and everywhere when the knees
    could not be judged), and each frame's 0-based repetition (-1 outside the windows). This is
    what the viewer draws, so it never shows the seated or walk-away frames the flag ignores."""
    T = ka.kasr.shape[0]
    vals = np.full(T, np.nan)
    rep = np.full(T, -1, dtype=int)
    if not ka.assessable:
        return vals, rep
    for i, w in rep_windows(reps):
        w = w[(w >= 0) & (w < T)]
        vals[w] = ka.kasr[w]
        rep[w] = i
    return vals, rep


def to_payload(ka: KneeAlignment, reps: list[object]) -> dict[str, object]:
    """The run's `knees.json`: the per-frame ratio inside the judged windows, so the
    viewer draws exactly what the metric judged instead of recomputing it."""
    vals, rep = window_series(ka, reps)
    return {
        "version": 1,
        "assessable": ka.assessable,
        "reason": ka.reason,
        "theta_deg": ka.theta_deg,
        "kasr": [None if np.isnan(v) else round(float(v), 4) for v in vals],
        "rep": rep.tolist(),
    }


def knee_alignment(track: PoseTrack, reps: list[object], *, person: int = 0) -> KneeAlignment:
    """The knee-to-ankle separation ratio per frame and per repetition, with whether it can be
    trusted. `reps` are the segmenter's repetitions (seat_off, stand_reached, descent_start,
    seated_return frames)."""
    lay = track.layout
    view = estimate_view_shoulders(track, person)
    theta = view.theta_deg if view.measured is not None else None
    T = track.coords.shape[0]
    nan = np.full(T, np.nan)

    def result(reason: str, **kw: object) -> KneeAlignment:
        return KneeAlignment(
            kw.pop("kasr", nan),  # type: ignore[arg-type]
            not reason,
            reason,
            theta,
            view.toward_front,
            **kw,  # type: ignore[arg-type]
        )

    if not all(lay.has(n) for n in KNEES):
        return result("this skeleton has no knee or ankle points")
    windows = rep_windows(reps)
    frames = np.unique(np.concatenate([w for _, w in windows])) if windows else np.array([], int)
    frames = frames[(frames >= 0) & (frames < T)]
    if frames.size == 0:
        return result("no repetitions were found")

    lk, rk = track.keypoint("LKnee", person), track.keypoint("RKnee", person)
    la, ra = track.keypoint("LAnkle", person), track.keypoint("RAnkle", person)
    tracked = {n: float(np.mean(~np.isnan(track.keypoint(n, person)[frames, 0]))) for n in KNEES}
    shank = np.nanmedian(
        np.concatenate([np.linalg.norm(lk - la, axis=1), np.linalg.norm(rk - ra, axis=1)])
    )
    with np.errstate(invalid="ignore"):
        ankle_sep = float(np.nanmedian((la[:, 0] - ra[:, 0])[frames]))
    sep_of_shank = abs(ankle_sep) / float(shank) if np.isfinite(shank) and shank > 0 else None
    info: dict[str, object] = {"tracked": tracked, "ankle_sep_of_shank": sep_of_shank}

    if theta is None:
        return result("the shoulders were not seen well enough to tell the camera angle", **info)
    if view.toward_front is False:
        return result("the phone was behind their side, so the knees can't be judged", **info)
    if view.toward_front is not True or theta < MIN_VIEW_DEG:
        return result("the phone was too square to their side to see the knees", **info)
    hidden = [n for n, f in tracked.items() if f < MIN_TRACKED_FRACTION]
    if hidden:
        names = " and ".join(
            f"{'left' if n[0] == 'L' else 'right'} {n[1:].lower()}" for n in hidden
        )
        return result(f"the {names} could not be seen through the stands", **info)
    if sep_of_shank is None or not np.isfinite(ankle_sep) or sep_of_shank < MIN_ANKLE_SEP_OF_SHANK:
        return result("the feet were too close together in the picture to judge the knees", **info)

    with np.errstate(invalid="ignore", divide="ignore"):
        kasr = (lk[:, 0] - rk[:, 0]) / ankle_sep
    out: list[RepKnees] = []
    for i, w in windows:
        w = w[(w >= 0) & (w < T)]
        vals = kasr[w]
        if w.size == 0 or np.all(np.isnan(vals)):
            continue
        j = int(np.nanargmin(vals))
        out.append(RepKnees(i, float(vals[j]), int(w[j])))
    return result("", kasr=kasr, reps=out, **info)
