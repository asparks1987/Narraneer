"""Waveform selection and non-destructive audition for voice references."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout, QWidget,
)

import playback
from kokoro_hf.audio.reference_trim import audio_info, trim_wav, waveform_peaks


class WaveformWidget(QWidget):
    def __init__(self, peaks, duration, parent=None):
        super().__init__(parent)
        self.peaks = peaks
        self.duration = max(float(duration), 0.001)
        self.start_s = 0.0
        self.end_s = self.duration
        self.setMinimumHeight(130)

    def set_range(self, start_s, end_s):
        self.start_s, self.end_s = float(start_s), float(end_s)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        rect = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        if len(self.peaks):
            path = QPainterPath()
            mid = rect.center().y()
            half = rect.height() * 0.44
            for index, peak in enumerate(self.peaks):
                x = rect.left() + rect.width() * index / max(1, len(self.peaks) - 1)
                y = float(peak) * half
                path.moveTo(QPointF(x, mid - y))
                path.lineTo(QPointF(x, mid + y))
            painter.setPen(QPen(self.palette().text().color(), 1))
            painter.drawPath(path)
        left = rect.left() + rect.width() * self.start_s / self.duration
        right = rect.left() + rect.width() * self.end_s / self.duration
        painter.fillRect(QRectF(rect.left(), rect.top(), max(0, left - rect.left()), rect.height()),
                         self.palette().alternateBase())
        painter.fillRect(QRectF(right, rect.top(), max(0, rect.right() - right), rect.height()),
                         self.palette().alternateBase())
        painter.setPen(QPen(self.palette().highlight().color(), 2))
        painter.drawLine(QPointF(left, rect.top()), QPointF(left, rect.bottom()))
        painter.drawLine(QPointF(right, rect.top()), QPointF(right, rect.bottom()))


class ReferenceTrimDialog(QDialog):
    """Choose a range and write it to a new reference file on acceptance."""

    def __init__(self, source_path, destination_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Trim voice reference")
        self.source_path = Path(source_path)
        self.destination_path = Path(destination_path)
        _rate, _channels, duration = audio_info(self.source_path)
        self.duration = duration
        self.waveform = WaveformWidget(waveform_peaks(self.source_path), duration, self)

        self.start = QDoubleSpinBox()
        self.start.setRange(0.0, duration)
        self.start.setDecimals(3)
        self.start.setSuffix(" s")
        self.end = QDoubleSpinBox()
        self.end.setRange(0.0, duration)
        self.end.setDecimals(3)
        self.end.setSuffix(" s")
        self.end.setValue(duration)
        self.start.valueChanged.connect(self._range_changed)
        self.end.valueChanged.connect(self._range_changed)

        self.status = QLabel(f"Selected duration: {duration:.2f} s")
        self.status.setWordWrap(True)
        self.listen = QPushButton("Audition selection")
        self.listen.clicked.connect(self._audition)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(playback.stop)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                        QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use trimmed reference")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Start:", self.start)
        form.addRow("End:", self.end)
        controls = QHBoxLayout()
        controls.addWidget(self.listen)
        controls.addWidget(self.stop)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select the cleanest continuous part of the recording. The original file is kept."))
        layout.addWidget(self.waveform)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addLayout(controls)
        layout.addWidget(self.buttons)

    def _range_changed(self):
        start, end = self.start.value(), self.end.value()
        self.waveform.set_range(start, end)
        self.status.setText(f"Selected duration: {max(0.0, end - start):.2f} s")

    def _audition(self):
        if self.end.value() <= self.start.value():
            self.status.setText("Choose an end after the start before auditioning.")
            return
        try:
            trim_wav(self.source_path, self.destination_path, self.start.value(), self.end.value())
            playback.play(str(self.destination_path))
        except (OSError, RuntimeError, ValueError) as error:
            self.status.setText(f"Could not audition selection: {error}")

    def _accept(self):
        if self.end.value() <= self.start.value():
            self.status.setText("Choose an end after the start before continuing.")
            return
        try:
            trim_wav(self.source_path, self.destination_path, self.start.value(), self.end.value())
        except (OSError, RuntimeError, ValueError) as error:
            self.status.setText(f"Could not write trimmed reference: {error}")
            return
        playback.stop()
        super().accept()

    def reject(self):
        playback.stop()
        super().reject()
