"""A/B comparison of a clip's active and parked narration takes."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import playback
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout

from kokoro_hf.audio.take_preview import write_take_preview


class TakeComparisonDialog(QDialog):
    def __init__(self, clip, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare narration takes")
        self.clip = clip
        self._temp = TemporaryDirectory(prefix="narraneer-takes-")
        active = int(clip.overrides.get("take", 0) or 0)
        self.takes = {active: clip.segments, **clip.takes}
        self.paths = {}
        self.list = QListWidget()
        for index in sorted(self.takes):
            path = Path(self._temp.name) / f"take-{index}.wav"
            try:
                seconds = write_take_preview(self.takes[index], path)
            except (OSError, RuntimeError, ValueError):
                continue
            self.paths[index] = path
            item = QListWidgetItem(f"Take {index + 1} · {seconds:.1f}s · level matched")
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.list.addItem(item)
        self.status = QLabel("Select a take and press Play. Choose a take to make it active.")
        self.play = QPushButton("Play selected")
        self.play.clicked.connect(self._play)
        stop = QPushButton("Stop")
        stop.clicked.connect(playback.stop)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use selected take")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("The previews are level-matched for comparison; the saved takes are unchanged."))
        layout.addWidget(self.list)
        layout.addWidget(self.status)
        layout.addWidget(self.play)
        layout.addWidget(stop)
        layout.addWidget(buttons)
        if self.list.count():
            self.list.setCurrentRow(0)

    def selected_index(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _play(self):
        index = self.selected_index()
        path = self.paths.get(index)
        if path is None:
            self.status.setText("That take has no playable audio.")
            return
        playback.play(str(path))
        self.status.setText(f"Playing Take {index + 1}…")

    def _accept(self):
        if self.selected_index() is None:
            self.status.setText("Select a playable take first.")
            return
        playback.stop()
        super().accept()

    def reject(self):
        playback.stop()
        self._temp.cleanup()
        super().reject()

    def done(self, result):
        playback.stop()
        self._temp.cleanup()
        super().done(result)
