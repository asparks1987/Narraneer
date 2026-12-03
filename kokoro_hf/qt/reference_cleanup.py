"""Previewable, non-destructive cleanup dialog for voice references."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

import playback
from kokoro_hf.audio.reference_cleanup import clean_wav


class ReferenceCleanupDialog(QDialog):
    def __init__(self, source_path, destination_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Clean voice reference")
        self.source_path = Path(source_path)
        self.destination_path = Path(destination_path)
        self.rumble = QCheckBox("Reduce low-frequency rumble")
        self.rumble.setChecked(True)
        self.hum = QCheckBox("Reduce mains hum")
        self.hum.setChecked(True)
        self.hum_hz = QComboBox()
        self.hum_hz.addItem("50 Hz", 50.0)
        self.hum_hz.addItem("60 Hz", 60.0)
        self.hum_hz.setCurrentIndex(1)
        self.trim = QCheckBox("Trim leading and trailing silence")
        self.trim.setChecked(True)
        self.status = QLabel("The original recording will not be changed.")
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Use gentle cleanup only when the reference has an obvious rumble or hum. Preview before saving."))
        form = QFormLayout()
        form.addRow("Rumble:", self.rumble)
        hum_row = QHBoxLayout()
        hum_row.addWidget(self.hum)
        hum_row.addWidget(self.hum_hz)
        form.addRow("Hum:", hum_row)
        form.addRow("Silence:", self.trim)
        layout.addLayout(form)
        controls = QHBoxLayout()
        preview = QPushButton("Preview cleaned")
        preview.clicked.connect(self._preview)
        controls.addWidget(preview)
        stop = QPushButton("Stop")
        stop.clicked.connect(playback.stop)
        controls.addWidget(stop)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use cleaned reference")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _write(self):
        return clean_wav(self.source_path, self.destination_path, rumble=self.rumble.isChecked(),
                         hum=self.hum.isChecked(), hum_hz=self.hum_hz.currentData(),
                         trim_silence=self.trim.isChecked())

    def _preview(self):
        try:
            path = self._write()
            playback.play(path)
            self.status.setText("Playing the cleaned preview. The original is unchanged.")
        except (OSError, RuntimeError, ValueError) as error:
            self.status.setText(f"Cleanup failed: {error}")

    def _accept(self):
        try:
            self._write()
        except (OSError, RuntimeError, ValueError) as error:
            self.status.setText(f"Could not write cleaned reference: {error}")
            return
        playback.stop()
        super().accept()

    def reject(self):
        playback.stop()
        super().reject()
