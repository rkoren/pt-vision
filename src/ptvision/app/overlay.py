"""Skeleton drawn as a QGraphicsItem in image coordinates."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget

from ptvision.app import theme
from ptvision.app.session import TrialSession
from ptvision.viz import status as vs
from ptvision.viz.skeleton import bone_segments


class SkeletonItem(QGraphicsItem):
    def __init__(self) -> None:
        super().__init__()
        self._session: TrialSession | None = None
        self._t = 0
        self._mode: vs.Mode = "confidence"
        self._show_others = True
        self._smooth = True
        self._bone_width = 3.0
        self.setZValue(1)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    # ---- state ------------------------------------------------------------------------
    def set_session(self, session: TrialSession | None) -> None:
        self.prepareGeometryChange()
        self._session = session
        if session is not None:
            self._mode = session.default_mode()
        self.update()

    def set_frame(self, t: int) -> None:
        self._t = int(t)
        self.update()

    def set_mode(self, mode: vs.Mode) -> None:
        if self._session is not None and mode not in self._session.available_modes():
            mode = "confidence"
        self._mode = mode
        self.update()

    @property
    def mode(self) -> vs.Mode:
        return self._mode

    def set_show_others(self, show: bool) -> None:
        self._show_others = bool(show)
        self.update()

    def set_smooth(self, smooth: bool) -> None:
        self._smooth = bool(smooth)
        self.update()

    def primary_coords(self, t: int) -> np.ndarray:
        """(K, 2) coordinates drawn for the primary person at frame t."""
        assert self._session is not None
        s = self._session
        if self._smooth and s.smoothed is not None and t < s.smoothed.shape[0]:
            return np.asarray(s.smoothed[t])
        return np.asarray(s.track.coords[t, s.primary_slot])

    # ---- QGraphicsItem ---------------------------------------------------------------
    def boundingRect(self) -> QRectF:
        if self._session is None:
            return QRectF()
        w, h = self._session.image_size
        return QRectF(0, 0, w, h)

    def paint(
        self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:
        s = self._session
        if s is None or not (0 <= self._t < s.track.n_frames):
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        coords = s.track.coords[self._t]
        scores = s.track.score[self._t]
        lod = option.levelOfDetailFromTransform(painter.worldTransform()) or 1.0
        edges = s.edges

        if self._show_others:
            pen = QPen(
                QColor(*vs.OTHER_PERSON, 150), 1.5
            )  # translucent: recedes behind the subject
            pen.setCosmetic(True)
            painter.setPen(pen)
            spurious = s.track.spurious
            for p in range(coords.shape[0]):
                if p == s.primary_slot or spurious[p] or np.isnan(coords[p]).all():
                    continue
                for a, b in edges:
                    if (
                        scores[p, a] >= vs.CONF_HIDE
                        and scores[p, b] >= vs.CONF_HIDE
                        and not (np.isnan(coords[p, a]).any() or np.isnan(coords[p, b]).any())
                    ):
                        painter.drawLine(
                            QPointF(*coords[p, a].tolist()), QPointF(*coords[p, b].tolist())
                        )

        rgb, visible = s.bone_colors(self._t, self._mode)
        c = self.primary_coords(self._t)
        for xa, ya, xb, yb, col in bone_segments(c, edges, rgb, visible):
            pen = QPen(QColor(*col), self._bone_width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(xa, ya), QPointF(xb, yb))

        self._paint_knees(painter, lod)

        r = 3.5 / lod
        painter.setPen(Qt.PenStyle.NoPen)
        sc = scores[s.primary_slot]
        for k in range(c.shape[0]):
            if sc[k] >= vs.CONF_HIDE and not np.isnan(c[k]).any():
                if self._mode == "rules":
                    color = QColor(*vs.JOINT_RULES_MODE)
                else:
                    color = QColor(*vs.status_rgb(vs.confidence_status(float(sc[k]))).tolist())
                painter.setBrush(QBrush(color))
                painter.drawEllipse(QPointF(float(c[k, 0]), float(c[k, 1])), r, r)

    def _paint_knees(self, painter: QPainter, lod: float) -> None:
        """Coloring the legs"""
        s = self._session
        if s is None:
            return
        k = s.knee_at(self._t)
        if k is None or not k[1]:
            return
        lay = s.track.layout
        c = self.primary_coords(self._t)
        pts = np.asarray([c[lay.index(n)] for n in KNEE_POINTS], dtype=float)
        if np.isnan(pts).any():
            return
        lk, rk, la, ra = (QPointF(float(x), float(y)) for x, y in pts)
        amber = QColor(theme.AMBER)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        feet = QPen(QColor(255, 255, 255, 200), 2.0, Qt.PenStyle.DashLine)
        feet.setCosmetic(True)
        painter.setPen(feet)
        painter.drawLine(la, ra)
        for a, b, width in ((lk, la, 2.2), (rk, ra, 2.2), (lk, rk, 1.6)):
            pen = QPen(amber, self._bone_width * width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(a, b)
        # the value above the knee bar, a constant size on screen
        painter.save()
        painter.translate((lk + rk) / 2)
        painter.scale(1 / lod, 1 / lod)
        font = QFont(painter.font())
        font.setPixelSize(15)
        font.setBold(True)
        painter.setFont(font)
        text = f"Knee gap: {k[0]:.0%}"
        w = painter.fontMetrics().horizontalAdvance(text) + 16
        box = QRectF(-w / 2, -42, w, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 175)))
        painter.drawRoundedRect(box, 12, 12)
        painter.setPen(QPen(amber))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


KNEE_POINTS = ("LKnee", "RKnee", "LAnkle", "RAnkle")
