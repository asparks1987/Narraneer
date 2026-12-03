"""Compare saved voice-reference variants on the current transcript clip."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout

import playback


class VariantComparisonDialog(QDialog):
    """Render and play the same text with each saved character variant."""

    renderFinished = Signal(str, bool, str)

    def __init__(self, app, clip, parent=None):
        super().__init__(parent or app)
        self.app = app
        self.clip = clip
        self.setWindowTitle("Compare voice variants")
        self.resize(460, 300)
        self._tmp = TemporaryDirectory(prefix="narraneer-variants-")
        self._jobs = {}
        self.renderFinished.connect(self._on_render_finished)

        layout = QVBoxLayout(self)
        text = app.document.clip_text(clip).strip()
        preview = text[:240] + ("…" if len(text) > 240 else "")
        layout.addWidget(QLabel(f"Previewing the current clip:\n{preview}"))
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        character = app.document.get_character(clip.character_id)
        variants = (character.variants or {}) if character is not None else {}
        for name, voice in sorted(variants.items()):
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, voice)
            self.list.addItem(item)
        if not variants:
            self.list.addItem("No saved variants for this character.").setFlags(Qt.ItemFlag.NoItemFlags)
        self.list.itemDoubleClicked.connect(self._render_item)
        self.render_btn = QPushButton("Render and play selected")
        self.render_btn.setEnabled(bool(variants))
        self.render_btn.clicked.connect(lambda: self._render_item(self.list.currentItem()))
        layout.addWidget(self.render_btn)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _render_item(self, item) -> None:
        if item is None or not item.data(Qt.ItemDataRole.UserRole):
            return
        voice = str(item.data(Qt.ItemDataRole.UserRole))
        text = self.app.document.clip_text(self.clip).strip()
        if not text:
            return
        # Variant names are user-editable and may contain path separators;
        # keep them out of the temporary filename.
        output = str(Path(self._tmp.name) / f"{uuid4().hex}.wav")
        backend = self.app.backend_for(self.clip)
        settings = dict(self.app._assemble_generation_config(self.clip))
        speed = float(settings.get("speed", 1.0) or 1.0)
        lang_code = settings.get("lang_code")
        settings["project_dir"] = getattr(self.app, "project_dir", None)
        label = item.text().split("  (")[0]
        item.setText(f"{label}  (rendering…)")
        self.render_btn.setEnabled(False)
        future = backend.preview(text, voice, speed, output, settings, lang_code=lang_code)

        def done(future):
            try:
                result = future.result()
                path = result if isinstance(result, str) else output
                if os.path.isfile(path):
                    self.renderFinished.emit(label, True, path)
                else:
                    self.renderFinished.emit(label, False, "no audio")
            except Exception as error:  # surfaced in the dialog, not the worker
                self.renderFinished.emit(label, False, str(error))

        future.add_done_callback(done)

    def _on_render_finished(self, label: str, success: bool, payload: str) -> None:
        for index in range(self.list.count()):
            item = self.list.item(index)
            if item.text().split("  (")[0] == label:
                if success:
                    item.setText(f"{label}  (playing)")
                    playback.play(payload)
                else:
                    item.setText(f"{label}  ({payload})")
                break
        self.render_btn.setEnabled(True)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._tmp.cleanup()
        super().closeEvent(event)
