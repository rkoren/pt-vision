"""Full `analyze` pipeline on a synthetic video + synthetic pose backend (no model weights needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ptvision.files import read_json
from ptvision.pipeline import AnalyzeOptions, analyze
from tests.synthetic import FakeBackend, StsTimeline, synth_video, synthetic_sts_track

pytestmark = pytest.mark.ffmpeg


def test_analyze_sts_5x_synthetic(tmp_path: Path) -> None:
    track, tl = synthetic_sts_track(noise_px=1.5, dropout=0.02)
    video = tmp_path / "sts.mp4"
    synth_video(video, track.n_frames / tl.fps, tl.fps)
    out = tmp_path / "trial"
    res = analyze(
        video,
        AnalyzeOptions(protocol="sts_5x", out_dir=out, overlay=False),
        backend=FakeBackend(track),
    )

    assert res.report_json.exists() and res.report_html.exists()
    html = res.report_html.read_text()
    assert "Not a medical device" in html and "Five Times Sit-to-Stand" in html
    by_name = {m.name: m for m in res.metrics}
    assert by_name["sts_rep_count"].value == 5
    assert by_name["sts_total_time"].value == pytest.approx(tl.total_time_s, abs=3 / tl.fps)
    assert by_name["sts_total_time"].tier == 1 and by_name["sts_total_time"].citation
    assert (
        by_name["knee_flexion_at_seat_off"].value is not None
        and 60 <= by_name["knee_flexion_at_seat_off"].value <= 110
    )
    assert (
        by_name["trunk_lean_at_seat_off"].value is not None
        and by_name["trunk_lean_at_seat_off"].value > 10
    )
    assert not any(c.name == "repetition_count" and c.status == "fail" for c in res.quality.checks)
    assert res.primary_person == 0

    # artifacts
    run = res.run.path
    for f in (
        "provenance.json",
        "quality.json",
        "events.json",
        "metrics.json",
        "angles.parquet",
        "angles.mot",
        "keypoints_filtered_px.trc",
        "figures/sts_trajectory.png",
        "figures/angles.png",
        "figures/per_rep.png",
    ):
        assert (run / f).exists(), f
    prov = read_json(run / "provenance.json")
    assert prov["protocol"]["id"] == "sts_5x" and prov["metrics"]["sts_total_time"] == "0.1.0"
    assert prov["pose"]["pose_sha256"] == "1" * 64
    events = read_json(run / "events.json")
    assert len(events["reps"]) == 5

    # second run reuses cached pose when the backend matches
    res2 = analyze(
        out, AnalyzeOptions(protocol="sts_5x", overlay=False), backend=FakeBackend(track)
    )
    # the reuse flag, not wall time: a cold first run on a busy laptop took 1.2 s (handoff eval 2)
    assert read_json(res2.run.path / "provenance.json")["pose_reused"] is True
    assert res2.trial.latest_run().run_id == res2.run.run_id


def test_analyze_flags_wrong_rep_count(tmp_path: Path) -> None:
    track, tl = synthetic_sts_track(StsTimeline(n_reps=4))
    video = tmp_path / "sts4.mp4"
    synth_video(video, track.n_frames / tl.fps, tl.fps)
    res = analyze(
        video,
        AnalyzeOptions(protocol="sts_5x", out_dir=tmp_path / "t", overlay=False),
        backend=FakeBackend(track),
    )
    assert res.quality.status == "fail"
    assert any(c.name == "repetition_count" for c in res.quality.failures)
    assert any("expected 5" in w for w in res.warnings)


def test_analyze_30s_variant(tmp_path: Path) -> None:
    tl = StsTimeline(
        n_reps=8, lead_s=1.0, rise_s=1.2, stand_s=0.4, descent_s=1.2, seated_s=0.6, tail_s=2.0
    )
    track, tl = synthetic_sts_track(tl)
    video = tmp_path / "sts30.mp4"
    synth_video(video, track.n_frames / tl.fps, tl.fps)
    res = analyze(
        video,
        AnalyzeOptions(protocol="sts_30s", out_dir=tmp_path / "t", overlay=False),
        backend=FakeBackend(track),
    )
    by_name = {m.name: m for m in res.metrics}
    assert by_name["chair_stand_count_30s"].value == 8


def test_analyze_flags_knees_caving_inward(tmp_path: Path) -> None:
    """Phone turned 30° toward the front, knees coming in on reps 2 and 4."""
    from tests.synthetic import synthetic_sts_track_3d

    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={1: 6.0, 3: 6.0}, noise_px=1.0)
    video = tmp_path / "knees.mp4"
    synth_video(video, track.n_frames / tl.fps, tl.fps)
    res = analyze(
        video,
        AnalyzeOptions(protocol="sts_5x", out_dir=tmp_path / "trial", overlay=False),
        backend=FakeBackend(track),
    )
    checks = {c.name: c for c in res.quality.checks}
    assert checks["camera_view"].status == "pass"  # turned toward the front, as the guide asks
    assert checks["knee_alignment_view"].status == "pass"
    knee = next(m for m in res.metrics if m.name == "knee_alignment")
    # the protocol's provisional threshold (0.6) marks the two caving repetitions and only those
    assert knee.tier == 3 and knee.threshold == 0.6 and knee.flagged_events == [1, 3]
    assert knee.per_event is not None and len(knee.per_event) == 5
    low = sorted(range(5), key=lambda i: knee.per_event[i])[:2]  # type: ignore[index]
    assert sorted(low) == [1, 3] and knee.value == pytest.approx(0.5, abs=0.08)
    assert knee.note is not None and "reps 2 and 4" in knee.note and "Provisional" in knee.note
    assert "Provisional threshold" in res.report_html.read_text()
    # the viewer's series: the ratio only where repetitions are judged, and their index
    knees = read_json(res.run.path / "knees.json")
    assert knees["assessable"] and len(knees["kasr"]) == len(knees["rep"]) == track.n_frames
    judged = [i for i, r in enumerate(knees["rep"]) if r >= 0]
    assert judged and all(knees["kasr"][i] is not None for i in judged)
    assert all(knees["kasr"][i] is None for i, r in enumerate(knees["rep"]) if r < 0)
    assert min(knees["kasr"][i] for i in judged) == pytest.approx(min(knee.per_event), abs=0.01)


def test_side_view_reports_knees_not_assessed(tmp_path: Path) -> None:
    track, _tl = synthetic_sts_track_3d_side(tmp_path)
    res = analyze(
        tmp_path / "side.mp4",
        AnalyzeOptions(protocol="sts_5x", out_dir=tmp_path / "trial", overlay=False),
        backend=FakeBackend(track),
    )
    knee = next(m for m in res.metrics if m.name == "knee_alignment")
    assert knee.value is None and knee.note is not None and "not assessed" in knee.note
    check = next(c for c in res.quality.checks if c.name == "knee_alignment_view")
    assert check.status == "warn"


def synthetic_sts_track_3d_side(tmp_path: Path):  # type: ignore[no-untyped-def]
    from tests.synthetic import synthetic_sts_track_3d

    track, tl = synthetic_sts_track_3d(theta_deg=0.0)
    synth_video(tmp_path / "side.mp4", track.n_frames / tl.fps, tl.fps)
    return track, tl


def test_metric_params_override_the_protocol_and_are_recorded(tmp_path: Path) -> None:
    """The PT's threshold from the app reaches the metric and the provenance; the protocol's
    own value passed back in is not an override."""
    from tests.synthetic import synthetic_sts_track_3d

    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={1: 6.0, 3: 6.0}, noise_px=1.0)
    video = tmp_path / "knees.mp4"
    synth_video(video, track.n_frames / tl.fps, tl.fps)
    for threshold, source, overrides in ((0.3, "app", {"min_ratio": 0.3}), (0.6, "protocol", None)):
        res = analyze(
            video,
            AnalyzeOptions(
                protocol="sts_5x",
                out_dir=tmp_path / "trial",
                overlay=False,
                metric_params={"knee_alignment": {"min_ratio": threshold}},
            ),
            backend=FakeBackend(track),
        )
        knee = next(m for m in res.metrics if m.name == "knee_alignment")
        assert knee.threshold == threshold and knee.threshold_source == source
        prov = read_json(res.run.path / "provenance.json")
        assert prov["protocol"].get("overrides", {}).get("knee_alignment") == overrides
    assert knee.flagged_events == [1, 3]
