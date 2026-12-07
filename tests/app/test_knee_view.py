"""The knee gap drawn on the video: from the run's stored series, only where repetitions
are judged, and amber exactly where the card flags (never a fresh comparison)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from ptvision.app.session import TrialSession
from ptvision.pipeline import AnalyzeOptions, analyze
from tests.synthetic import FakeBackend, synth_video

_TRACKS: dict[Path, object] = {}


@pytest.fixture(scope="module")
def caving_trial(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    from tests.synthetic import synthetic_sts_track_3d

    tmp = tmp_path_factory.mktemp("knee_view")
    track, tl = synthetic_sts_track_3d(theta_deg=30.0, valgus_cm={1: 6.0, 3: 6.0}, noise_px=1.0)
    video = synth_video(tmp / "knees.mp4", track.n_frames / tl.fps, tl.fps)
    res = analyze(
        video,
        AnalyzeOptions(protocol="sts_5x", out_dir=tmp / "trial", overlay=False),
        backend=FakeBackend(track),
    )
    _TRACKS[res.trial.path] = track
    return res.trial.path


def _amber_pixels(session: TrialSession, t: int) -> int:
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QGraphicsScene

    from ptvision.app.overlay import SkeletonItem

    scene = QGraphicsScene()
    item = SkeletonItem()
    scene.addItem(item)
    item.set_session(session)
    item.set_frame(t)
    w, h = session.image_size
    img = QImage(w, h, QImage.Format.Format_RGB888)
    img.fill(0)
    painter = QPainter(img)
    scene.render(painter)
    painter.end()
    ptr = img.constBits()
    a = np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine())[:, : w * 3].reshape(h, w, 3)
    r, g, b = (a[..., i].astype(int) for i in range(3))
    return int(((r > 200) & (g > 140) & (g < 200) & (b < 60)).sum())


def test_knee_series_matches_the_card(caving_trial: Path) -> None:
    s = TrialSession.load(caving_trial)
    m = s.knee_metric
    assert m is not None and m.flagged_events == [1, 3] and s.has_knee_view
    assert s.knee_at(0) is None  # seated before the test: not judged, nothing drawn
    frames, per = m.event_frames or [], m.per_event or []
    for i, (f, v) in enumerate(zip(frames, per, strict=True)):
        k = s.knee_at(f)
        assert k is not None and k[0] == v  # the same rounded value as the card's chip
        assert k[1] == (i in m.flagged_events)
    # nothing in an unflagged repetition is highlighted
    for t in np.flatnonzero(s.knee_rep == 0):
        k = s.knee_at(int(t))
        assert k is not None and not k[1]


def test_each_flagged_rep_lights_one_unbroken_stretch(caving_trial: Path) -> None:
    s = TrialSession.load(caving_trial)
    m = s.knee_metric
    assert m is not None and m.threshold is not None and m.event_frames is not None
    assert sorted(s.knee_spans) == m.flagged_events
    for i, (a, b) in s.knee_spans.items():
        assert a <= m.event_frames[i] <= b
        inside = [s.knee_at(t) for t in range(a, b + 1)]
        assert all(k is not None and k[1] and k[0] < m.threshold for k in inside)
        for edge in (a - 1, b + 1):  # the stretch stops where the gap reaches the threshold
            k = s.knee_at(edge)
            assert k is None or not k[1]


def test_old_runs_recompute_the_same_series(caving_trial: Path) -> None:
    stored = TrialSession.load(caving_trial)
    run = stored.run
    assert run is not None and stored.knee_ratio is not None
    (run.path / "knees.json").rename(run.path / "knees.json.bak")
    try:
        old = TrialSession.load(caving_trial)
    finally:
        (run.path / "knees.json.bak").rename(run.path / "knees.json")
    assert old.knee_ratio is not None and old.knee_rep is not None
    assert np.array_equal(old.knee_rep, stored.knee_rep)
    assert np.allclose(old.knee_ratio, stored.knee_ratio, atol=1e-3, equal_nan=True)


def test_overlay_is_amber_only_where_flagged(qapp, caving_trial: Path) -> None:
    s = TrialSession.load(caving_trial)
    m = s.knee_metric
    assert m is not None and m.event_frames is not None
    assert _amber_pixels(s, m.event_frames[1]) > 50  # rep 2, flagged
    a, _b = s.knee_spans[1]
    quiet = [t for t in np.flatnonzero(s.knee_rep == 1) if t < a and not s.knee_at(int(t))[1]]
    assert quiet and _amber_pixels(s, int(quiet[0])) == 0  # rep 2, before its knees came in
    assert _amber_pixels(s, m.event_frames[0]) == 0  # rep 1, not flagged
    assert _amber_pixels(s, 0) == 0  # outside the judged windows


def test_knee_chip(qtbot) -> None:
    from ptvision.app.view import AngleChips

    chips = AngleChips()
    qtbot.addWidget(chips)
    chips.set_names(["knee_flexion", "knee_gap"])
    chips.set_values({"knee_flexion": 80.0})
    chips.set_knee((0.52, True))
    assert (
        chips.values["knee_gap"].text() == "52%"
        and "color" in chips.values["knee_gap"].styleSheet()
    )
    assert chips.values["knee_flexion"].text() == "80°"
    chips.set_knee(None)
    assert chips.values["knee_gap"].text() == "–" and chips.values["knee_gap"].styleSheet() == ""


def test_side_view_shows_no_knee_view(synthetic_trial) -> None:
    s = TrialSession.load(synthetic_trial.trial_dir)
    assert not s.has_knee_view and s.knee_at(synthetic_trial.tl.seat_off[1]) is None


# ---- the PT's own threshold ----------------------------------------------------------


def test_a_threshold_tried_on_screen_rejudges_from_the_stored_values(caving_trial: Path) -> None:
    s = TrialSession.load(caving_trial)
    m = s.knee_metric
    assert m is not None and m.per_event is not None and m.threshold == 0.6
    assert s.knee_default_threshold == 0.6 and not s.knee_report_differs
    lower = min(m.per_event) + 0.005  # only the closest repetition stays below
    s.set_knee_threshold(lower)
    judged = s.knee_judged
    assert judged is not None and judged.threshold == lower and judged.threshold_source == "app"
    want = [i for i, v in enumerate(m.per_event) if v < lower]
    assert judged.flagged_events == want and sorted(s.knee_spans) == want
    assert s.knee_report_differs and s.knee_metric is m and m.threshold == 0.6  # stored kept
    s.set_knee_threshold("off")
    assert s.knee_spans == {} and s.knee_judged is not None
    assert s.knee_judged.threshold is None and s.knee_judged.flagged_events is None
    s.set_knee_threshold(0.6)  # the protocol's own value: not an override
    assert s.knee_judged is not None and s.knee_judged.threshold_source == "protocol"
    assert sorted(s.knee_spans) == m.flagged_events and not s.knee_report_differs


def test_threshold_control_on_the_card(qtbot, caving_trial: Path) -> None:
    from ptvision.app.cards import KneeCard

    s = TrialSession.load(caving_trial)
    card = KneeCard()
    qtbot.addWidget(card)
    card.show()
    m = s.knee_metric
    assert m is not None
    card.set_metric(m, trusted=True, default_threshold=0.6)
    assert card.threshold_row.isVisible() and card.threshold_box.value() == 60
    assert not card.reset.isVisible() and not card.report_row.isVisible()
    assert "provisional default" in card.threshold_box.toolTip()
    with qtbot.waitSignal(card.thresholdChanged) as sig:
        card.threshold_box.setValue(45)
    assert sig.args == [0.45]
    with qtbot.waitSignal(card.thresholdChanged) as sig:
        card.threshold_box.setValue(0)
    assert sig.args == ["off"] and card.threshold_box.text() == "Off"
    s.set_knee_threshold(0.45)
    judged = s.knee_judged
    assert judged is not None
    card.set_metric(judged, trusted=True, default_threshold=0.6, report_threshold=0.6)
    assert card.reset.isVisible() and card.reset.text() == "Reset to 60%"
    assert card.report_row.isVisible() and card.report_note.text() == "The saved report uses 60%."
    assert "Your setting (the default is 60%)" in card.threshold_box.toolTip()
    # the control is only offered once the repetitions were judged
    card.set_metric(judged, trusted=False, default_threshold=0.6)
    assert not card.threshold_row.isVisible() and not card.report_row.isVisible()


def test_pt_threshold_is_remembered_and_update_report_writes_a_new_run(
    qtbot, caving_trial: Path, tmp_path: Path
) -> None:
    from ptvision.app.main import MainWindow
    from ptvision.files import read_json

    track = _TRACKS[caving_trial]
    # its own copy: the new run must not become the latest run the other tests load
    caving_trial = Path(shutil.copytree(caving_trial, tmp_path / "trial"))
    w = MainWindow(backend_factory=lambda: FakeBackend(track))  # type: ignore[arg-type]
    qtbot.addWidget(w)
    w.show()
    w.open_trial(caving_trial)
    s = w.session
    assert s is not None and s.run is not None
    old_run = s.run.run_id
    w.cards.knees.threshold_box.setValue(45)
    assert w.saved_knee_threshold() == 0.45 and s.knee_report_differs
    assert w.cards.knees.report_row.isVisible()
    w.cards.knees.update_report.click()
    qtbot.waitUntil(
        lambda: (
            w.session is not None and w.session.run is not None and w.session.run.run_id != old_run
        ),
        timeout=60000,
    )
    new = w.session
    assert new is not None and new.run is not None
    metric = new.knee_metric
    assert metric is not None and metric.threshold == 0.45 and metric.threshold_source == "app"
    prov = read_json(new.run.path / "provenance.json")
    assert prov["protocol"]["overrides"] == {"knee_alignment": {"min_ratio": 0.45}}
    assert prov["pose_reused"] is True  # seconds, not a fresh pose run
    assert not new.knee_report_differs and not w.cards.knees.report_row.isVisible()
    assert (caving_trial / "runs" / old_run / "provenance.json").exists()  # old run kept
    # back to the protocol's value: the saved preference goes away
    w.cards.knees.reset.click()
    assert w.saved_knee_threshold() is None and new.knee_judged is not None
    assert new.knee_judged.threshold == 0.6 and new.knee_report_differs
