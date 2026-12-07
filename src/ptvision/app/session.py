"""Loads a trial into the in-memory model the viewer widgets read"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ptvision.clinical.metrics.base import Metric, NormComparison
from ptvision.clinical.protocol import Protocol, load_protocol
from ptvision.files import read_json
from ptvision.kinematics.angles import AngleSeries, compute_angles, resolve_side
from ptvision.kinematics.preprocess import PreprocessConfig, preprocess
from ptvision.pose.identity import select_primary_person
from ptvision.pose.track import PoseTrack
from ptvision.quality.checks import QualityReport
from ptvision.trials.models import Capture, RunProvenance
from ptvision.trials.store import RunDir, TrialDir
from ptvision.viz.status import BoneStatus, Mode, Rule

PhaseKind = Literal["rise", "stand", "descent"]
DEFAULT_ANGLES = ["knee_flexion", "hip_flexion", "trunk_lean"]
_PHASE_WORDS = {"rise": "rising", "stand": "standing", "descent": "sitting"}


@dataclass(frozen=True)
class EventMarker:
    frame: int
    label: str
    rep: int | None = None

    @property
    def text(self) -> str:
        rep = f"rep {self.rep + 1}  " if self.rep is not None else ""
        return f"{rep}{self.label}"


@dataclass(frozen=True)
class Phase:
    start: int
    end: int
    kind: PhaseKind


def events_from_dict(
    d: dict[str, Any],
) -> tuple[list[EventMarker], list[Phase], tuple[int, int] | None]:
    """Markers, phases, and the timed window from an `events.json` payload (STS today)."""
    markers: list[EventMarker] = []
    phases: list[Phase] = []
    window: tuple[int, int] | None = None
    if d.get("segmenter") == "sts_velocity_threshold":
        for r in d.get("reps", []):
            i = r.get("index")
            for key, label in (
                ("lean_onset", "lean onset"),
                ("seat_off", "seat-off"),
                ("stand_reached", "stand"),
                ("descent_start", "descent start"),
                ("seated_return", "seated"),
            ):
                if r.get(key) is not None:
                    markers.append(EventMarker(int(r[key]), label, i))
            phases.append(Phase(int(r["seat_off"]), int(r["stand_reached"]), "rise"))
            if r.get("descent_start") is not None and r.get("seated_return") is not None:
                phases.append(Phase(int(r["stand_reached"]), int(r["descent_start"]), "stand"))
                phases.append(Phase(int(r["descent_start"]), int(r["seated_return"]), "descent"))
        if d.get("test_start") is not None and d.get("test_end") is not None:
            window = (int(d["test_start"]), int(d["test_end"]))
    markers.sort(key=lambda m: m.frame)
    return markers, phases, window


def _preprocess_config(prov: RunProvenance | None) -> PreprocessConfig | None:
    """Rebuild the preprocessing settings a run recorded, so the viewer's smoothed skeleton matches
    the analysis instead of the library defaults."""
    if prov is None or not prov.preprocess:
        return None
    try:  # the pipeline stores the config's fields flat alongside the preprocessing stats
        return PreprocessConfig.from_dict(prov.preprocess)
    except (TypeError, ValueError):
        return None


def _protocol_from_provenance(prov: RunProvenance | None) -> Protocol | None:
    if prov is None or not prov.protocol:
        return None
    src = str(prov.protocol.get("source", ""))
    pid = str(prov.protocol.get("id", ""))
    try:
        if src.startswith("builtin:"):
            return load_protocol(src.removeprefix("builtin:"))
        if src and Path(src).exists():
            return load_protocol(src)
        if pid:
            return load_protocol(pid)
    except (KeyError, FileNotFoundError):
        return None
    return None


def _knee_series(
    run: RunDir, protocol: Protocol | None, filtered: PoseTrack, events: dict[str, Any]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Stored knee ratio series"""
    path = run.path / "knees.json"
    if path.exists():
        d = read_json(path)
        vals = np.array([np.nan if v is None else v for v in d.get("kasr", [])], dtype=float)
        return vals, np.asarray(d.get("rep", [-1] * len(vals)), dtype=int)
    if protocol is None or not any(m.name == "knee_alignment" for m in protocol.metrics):
        return None, None
    from types import SimpleNamespace

    from ptvision.kinematics.knees import knee_alignment, window_series

    reps: list[object] = [SimpleNamespace(**r) for r in events.get("reps", [])]
    return window_series(knee_alignment(filtered, reps), reps)


@dataclass
class TrialSession:
    trial: TrialDir
    run: RunDir | None
    capture: Capture
    video_path: Path
    fps: float
    n_frames: int
    image_size: tuple[int, int]
    track: PoseTrack
    primary_slot: int
    primary_id: int
    angles: AngleSeries
    protocol: Protocol | None
    rules: list[Rule]
    status: BoneStatus
    events: list[EventMarker] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)
    test_window: tuple[int, int] | None = None
    metrics: list[Metric] = field(default_factory=list)
    norms: list[NormComparison] = field(default_factory=list)
    quality: QualityReport | None = None
    warnings: list[str] = field(default_factory=list)
    provenance: RunProvenance | None = None
    smoothed: np.ndarray | None = None  # (T, K, 2) primary, gap-filled + low-passed (viewer)
    knee_ratio: np.ndarray | None = None
    knee_rep: np.ndarray | None = None
    knee_threshold_preview: float | Literal["off"] | None = None

    @property
    def edges(self) -> list[tuple[int, int]]:
        return self.status.edges

    @property
    def side(self) -> Literal["left", "right"]:
        return self.angles.side

    @property
    def title(self) -> str:
        name = self.protocol.protocol.name if self.protocol else "Pose only"
        return f"{name} · {self.trial.path.name}"

    def available_modes(self) -> list[Mode]:
        return self.status.available_modes()

    def default_mode(self) -> Mode:
        return "rules" if self.status.rules is not None else "confidence"

    @property
    def first_present_frame(self) -> int:
        """determines when clip actually starts"""
        if self.test_window is not None and 0 <= self.test_window[0] < self.n_frames:
            return int(self.test_window[0])
        sc = self.track.score[:, self.primary_slot]
        confident = (sc >= 0.3).mean(axis=1)
        whole = np.flatnonzero(confident >= 0.6)
        if whole.size:
            return int(whole[0])
        seen = np.flatnonzero(confident > 0)
        return int(seen[0]) if seen.size else 0

    def bone_colors(self, t: int, mode: Mode) -> tuple[np.ndarray, np.ndarray]:
        return self.status.colors(t, mode)

    def angle_readout(self, t: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in self.angles.names:
            v = self.angles[name]
            if 0 <= t < len(v) and not np.isnan(v[t]):
                out[name] = float(v[t])
        return out

    def rep_at(self, t: int) -> tuple[int, int] | None:
        """current repetition for frame t, or None"""
        starts = sorted(m.frame for m in self.events if m.label == "seat-off" and m.rep is not None)
        if not starts:
            return None
        done = sum(1 for f in starts if f <= t)
        return (done, len(starts)) if done else None

    def phase_at(self, t: int) -> PhaseKind | None:
        for ph in self.phases:
            if ph.start <= t < ph.end:
                return ph.kind
        return None

    def rep_label(self, t: int) -> str | None:
        """The video badge: "Rep 3 of 5 · rising", "Before the test" until the first seat-off,
        or None when the run found no repetitions (pose only, or nothing detected)."""
        if not any(m.label == "seat-off" and m.rep is not None for m in self.events):
            return None
        rep = self.rep_at(t)
        if rep is None:
            return "Before the test"
        word = _PHASE_WORDS.get(self.phase_at(t) or "", "seated")
        return f"Rep {rep[0]} of {rep[1]} · {word}"

    def test_clock(self, t: int) -> float | None:
        """Seconds into the timed test at frame t: 0 before it starts, frozen once it ends, so the
        last frame reads exactly the total time. None when the run has no timed window."""
        if self.test_window is None:
            return None
        start, end = self.test_window
        return (min(max(int(t), start), end) - start) / self.fps

    @property
    def primary_metric(self) -> Metric | None:
        """The protocol's headline measurement (the 5xSTS time, the 30-s stand count)."""
        spec = self.protocol.primary_metric() if self.protocol is not None else None
        if spec is None:
            return None
        return next((m for m in self.metrics if m.name == spec.name), None)

    @property
    def primary_norm(self) -> NormComparison | None:
        return self._primary_comparison("mean")

    @property
    def primary_cutoff(self) -> NormComparison | None:
        return self._primary_comparison("cutoff")

    def _primary_comparison(self, statistic: str) -> NormComparison | None:
        m = self.primary_metric
        if m is None:
            return None
        mine = [n for n in self.norms if n.metric == m.name]
        if statistic == "mean":
            return next((n for n in mine if n.statistic != "cutoff"), None)
        return next((n for n in mine if n.statistic == statistic), None)

    @property
    def knee_metric(self) -> Metric | None:
        return next((m for m in self.metrics if m.name == "knee_alignment"), None)

    @property
    def knee_reps_trusted(self) -> bool:
        """The knees are judged per repetition, so not when the repetitions were not all found."""
        return self.quality is None or not any(
            c.name == "repetition_count" and c.status == "fail" for c in self.quality.checks
        )

    @property
    def has_knee_view(self) -> bool:
        """Whether the video can show the knee gap: measured, judged, and the series stored."""
        m = self.knee_metric
        return (
            m is not None
            and m.value is not None
            and self.knee_ratio is not None
            and self.knee_reps_trusted
        )

    @property
    def knee_default_threshold(self) -> float | None:
        """The protocol's own knee threshold (its provisional default), or None."""
        spec = next(
            (
                m
                for m in (self.protocol.metrics if self.protocol else [])
                if m.name == "knee_alignment"
            ),
            None,
        )
        raw = spec.params.get("min_ratio") if spec is not None else None
        return float(raw) if raw is not None else None

    @property
    def knee_judged(self) -> Metric | None:
        """The knee metric as judged at the threshold on screen"""
        m = self.knee_metric
        chosen = self.knee_threshold_preview
        if m is None or m.value is None or chosen is None:
            return m
        from ptvision.clinical.metrics.sts import knee_verdict

        value = None if chosen == "off" else float(chosen)
        source = "protocol" if value is not None and value == self.knee_default_threshold else "app"
        v = knee_verdict(m.per_event or [], value, source)
        return m.model_copy(
            update={
                "threshold": value,
                "threshold_source": source if value is not None else None,
                "flagged_events": v.flagged,
                "note": v.note,
                "flags": [v.headline] if v.flagged else [],
            }
        )

    @property
    def knee_report_differs(self) -> bool:
        """Whether the threshold on screen differs from the one the saved report was made with."""
        m, judged = self.knee_metric, self.knee_judged
        return m is not None and judged is not None and judged.threshold != m.threshold

    def set_knee_threshold(self, threshold: float | Literal["off"] | None) -> None:
        """Try a threshold on screen (None: back to the run's own); re-judges the highlights."""
        self.knee_threshold_preview = threshold
        self.__dict__.pop("knee_spans", None)

    @cached_property
    def knee_spans(self) -> dict[int, tuple[int, int]]:
        """For each flagged repetition, the frames around its closest moment where gap below
        threshold"""
        m = self.knee_judged
        r, reps = self.knee_ratio, self.knee_rep
        if m is None or m.threshold is None or r is None or reps is None:
            return {}
        if not self.has_knee_view:
            return {}
        threshold, frames = m.threshold, m.event_frames or []

        def below(t: int, i: int) -> bool:
            return (
                0 <= t < r.shape[0]
                and int(reps[t]) == i
                and not np.isnan(r[t])
                and round(float(r[t]), 2) < threshold
            )

        spans: dict[int, tuple[int, int]] = {}
        for i in m.flagged_events or []:
            if i >= len(frames) or not below(frames[i], i):
                continue
            a = b = frames[i]
            while below(a - 1, i):
                a -= 1
            while below(b + 1, i):
                b += 1
            spans[i] = (a, b)
        return spans

    def knee_at(self, t: int) -> tuple[float, bool] | None:
        """knee gap as a share of the ankle width"""
        r = self.knee_ratio
        if r is None or not self.has_knee_view:
            return None
        if not (0 <= t < r.shape[0]) or np.isnan(r[t]):
            return None
        lit = any(a <= t <= b for a, b in self.knee_spans.values())
        return round(float(r[t]), 2), lit

    def phase_name(self, frame: int) -> str:
        """ "rising", "standing" or "sitting" (on the way down)"""
        names = _PHASE_WORDS
        for ph in self.phases:
            if ph.start <= frame <= ph.end:
                return names.get(ph.kind, "")
        return ""

    def rise_times(self) -> list[float]:
        """Seconds from seat-off to standing for each repetition, in order."""
        return [(ph.end - ph.start) / self.fps for ph in self.phases if ph.kind == "rise"]

    def default_angle_names(self) -> list[str]:
        wanted = self.protocol.report.angles if self.protocol else DEFAULT_ANGLES
        return [a for a in wanted if a in self.angles.names]

    def rules_for(self, angle: str) -> list[Rule]:
        return [r for r in self.rules if r.angle == angle]

    # ---- loading ----------------------------------------------------------------------
    @classmethod
    def load(cls, trial_dir: Path | str, run_id: str | None = None) -> TrialSession:
        trial = TrialDir(Path(trial_dir))
        if not trial.has_capture():
            raise FileNotFoundError(f"{trial.path} has no capture.json")
        capture = trial.read_capture()
        cam = capture.cameras[0]
        video = trial.path / cam.normalized_file
        if not trial.pose_path(cam.camera_id).exists():
            raise FileNotFoundError(f"{trial.path} has no pose data; run `ptv pose` first")
        track = PoseTrack.load(trial.pose_path(cam.camera_id))

        run = RunDir(trial.runs_dir / run_id) if run_id else trial.latest_run()
        prov: RunProvenance | None = None
        if run is not None and run.provenance_path.exists():
            prov = run.read_provenance()
        else:
            run = None

        if track.n_persons == 0:
            raise ValueError("no person was detected in this trial")
        pid: int | None = None
        if prov is not None:
            q = prov.quality or {}
            pp = q.get("primary_person")
            if isinstance(pp, int):
                pid = pp
        if pid is None or pid not in track.person_ids.tolist():
            pid = int(track.person_ids[select_primary_person(track.coords, track.score)])
        slot = int(np.flatnonzero(track.person_ids == pid)[0])
        single = track.select_person(pid)

        protocol = _protocol_from_provenance(prov)
        rules = protocol.rule_list() if protocol else []

        pcfg = _preprocess_config(prov)  # the same settings the analysis used, if recorded
        pre = preprocess(single, pcfg) if pcfg is not None else preprocess(single)
        smoothed = np.asarray(pre.filtered.coords[:, 0], dtype=np.float32)
        angles_path = run.path / "angles.parquet" if run is not None else None
        if angles_path is not None and angles_path.exists():
            angles = AngleSeries.load(
                angles_path, side_fallback=resolve_side(single, "near"), fps_fallback=cam.fps
            )
        else:
            angles = compute_angles(pre.filtered, DEFAULT_ANGLES, side="near")

        status = BoneStatus.build(
            single.score[:, 0],
            track.layout,
            values=angles.values(),
            rules=rules,
            side=angles.side,
        )

        events: list[EventMarker] = []
        phases: list[Phase] = []
        window: tuple[int, int] | None = None
        knee_ratio: np.ndarray | None = None
        knee_rep: np.ndarray | None = None
        metrics: list[Metric] = []
        norms: list[NormComparison] = []
        quality: QualityReport | None = None
        warnings: list[str] = []
        if run is not None:
            ev_path = run.path / "events.json"
            if ev_path.exists():
                d = read_json(ev_path)
                events, phases, window = events_from_dict(d)
                warnings += list(d.get("warnings", []))
                knee_ratio, knee_rep = _knee_series(run, protocol, pre.filtered, d)
            m_path = run.path / "metrics.json"
            if m_path.exists():
                d = read_json(m_path)
                metrics = [Metric.model_validate(m) for m in d.get("metrics", [])]
                norms = [NormComparison.model_validate(n) for n in d.get("norms", [])]
            q_path = run.path / "quality.json"
            if q_path.exists():
                quality = QualityReport.model_validate(read_json(q_path))

        n_frames = min(track.n_frames, cam.n_frames or track.n_frames)
        return cls(
            trial=trial,
            run=run,
            capture=capture,
            video_path=video,
            fps=cam.fps,
            n_frames=n_frames,
            image_size=(cam.width, cam.height),
            track=track,
            smoothed=smoothed,
            primary_slot=slot,
            primary_id=pid,
            angles=angles,
            protocol=protocol,
            rules=rules,
            status=status,
            events=events,
            phases=phases,
            test_window=window,
            metrics=metrics,
            norms=norms,
            quality=quality,
            warnings=warnings,
            provenance=prov,
            knee_ratio=knee_ratio,
            knee_rep=knee_rep,
        )
