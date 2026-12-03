"""File > Export... (section 6 of Claude/PLAN_ui_shell_redesign.md).

Holds what left the Settings tab: output folder, base filename, format,
"also write .srt" (per clip or per word), "keep per-clip files", plus
channels (stereo, or mono as the average of the two), a range (the whole
project or between two markers) and "also write a cue sheet (.csv)"
(kokoro_hf/daw/mixdown.py's `write_cue_sheet`). Values persist per project in
`app.project_settings["export"]`, falling back to the old `config_qt.json`
keys (`out_dir`/`filename`/`format`/`export_subtitles`/`separate`) so an
existing user's choices carry over.

Also the project bundle's options (grill TB14, TB16): whether generated
audio goes into the `.tbaw` and in which format (wav or flac for new
segments), and whether the reference video goes in (off by default). They live in `app.project_settings["bundle"]`
(`kokoro_hf.qt.project.bundle_options`) and are applied on OK, before the
dirty-clips prompt.

`run_export()` refuses (with the count) while any clip is dirty, offering
"Generate first" / "Export anyway", then schedules `mixdown()` on the
engine worker via `run_coro` and reports through the Transport dock's
progress bar. A document with no clips at all still gets the whole-text
`start_conversion()` path - that's unchanged, this dialog is for clip
documents.
"""
from __future__ import annotations

import asyncio
import os
import tempfile

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
    QMessageBox, QPushButton, QWidget, QDoubleSpinBox,
)

from kokoro_hf.daw import markers as marker_ops
from kokoro_hf.daw.mixdown import mixdown
from kokoro_hf.qt import project as project_io

FORMATS = ("wav", "mp3", "flac", "ogg", "m4b")
BUNDLE_AUDIO_FORMATS = ("wav", "flac")
DELIVERY_PRESETS = {
    "Personal listening": {"format": "mp3", "channels": 2, "loudness_match": True},
    "Lossless archive": {"format": "flac", "channels": 2, "loudness_match": False},
    "Custom": {},
}
MASTERING_PRESETS = {"Off": None, "Spoken-word clarity": "spoken_word"}


def _export_target(app):
    """`(document, project_settings)` of what Export writes: the project the
    timeline shows (`app.level`, phase 4), its subprojects as their
    mixdowns."""
    level = getattr(app, "level", None)
    if level is not None:
        return level.document, level.project_settings
    return app.document, app.project_settings


def export_defaults(app) -> dict:
    _document, settings = _export_target(app)
    project = dict(settings.get("export", {})) if isinstance(settings, dict) else {}
    metadata = dict(settings.get("metadata", {})) if isinstance(settings, dict) else {}
    mastering = dict(settings.get("mastering", {})) if isinstance(settings, dict) else {}
    return {
        "out_dir": project.get("out_dir", app.settings.get("out_dir", "audio_output")),
        "filename": project.get("filename", app.settings.get("filename", "output")),
        "format": project.get("format", app.settings.get("format", "wav")),
        "srt": bool(project.get("srt", app.settings.get("export_subtitles", False))),
        "keep_clip_files": bool(project.get("keep_clip_files", app.settings.get("separate", False))),
        "channels": 1 if project.get("channels") == 1 else 2,
        "srt_words": bool(project.get("srt_words", False)),
        "cue_sheet": bool(project.get("cue_sheet", False)),
        "title": str(metadata.get("title", "")),
        "author": str(metadata.get("author", "")),
        "artwork": str(metadata.get("artwork", "")),
        "opening_credits": str(metadata.get("opening_credits", "")),
        "closing_credits": str(metadata.get("closing_credits", "")),
        "loudness_match": bool(mastering.get("loudness_match", False)),
        "mastering_preset": str(mastering.get("preset", "") or "") or "Off",
        "mastering_strength": float(mastering.get("strength", 0.65) or 0.65),
        "sample": bool(project.get("sample", False)),
        "sample_name": str(project.get("sample_name", "listening_sample")),
        "delivery_preset": str(project.get("delivery_preset", "Custom")),
    }


class ExportDialog(QDialog):
    exportFinished = Signal(bool, str)

    def __init__(self, app, parent=None):
        super().__init__(parent or app)
        self.app = app
        self.setWindowTitle("Export")
        values = export_defaults(app)

        form = QFormLayout(self)
        dir_row = QWidget()
        dir_layout = QHBoxLayout(dir_row)
        dir_layout.setContentsMargins(0, 0, 0, 0)
        self.out_dir_edit = QLineEdit(values["out_dir"])
        browse = QPushButton("...")
        browse.clicked.connect(self._browse_dir)
        dir_layout.addWidget(self.out_dir_edit, 1)
        dir_layout.addWidget(browse)
        form.addRow("Output folder:", dir_row)

        self.filename_edit = QLineEdit(values["filename"])
        form.addRow("Base filename:", self.filename_edit)

        self.title_edit = QLineEdit(values["title"])
        self.title_edit.setPlaceholderText("Book title")
        form.addRow("Book title:", self.title_edit)
        self.author_edit = QLineEdit(values["author"])
        self.author_edit.setPlaceholderText("Author / narrator")
        form.addRow("Author:", self.author_edit)
        artwork_row = QWidget()
        artwork_layout = QHBoxLayout(artwork_row)
        artwork_layout.setContentsMargins(0, 0, 0, 0)
        self.artwork_edit = QLineEdit(values["artwork"])
        self.artwork_edit.setPlaceholderText("Optional JPG or PNG cover")
        artwork_browse = QPushButton("...")
        artwork_browse.clicked.connect(self._browse_artwork)
        artwork_layout.addWidget(self.artwork_edit, 1)
        artwork_layout.addWidget(artwork_browse)
        form.addRow("Cover artwork:", artwork_row)
        self.opening_credits_edit = QLineEdit(values["opening_credits"])
        self.opening_credits_edit.setPlaceholderText("Optional spoken opening credits")
        self.opening_credits_edit.setToolTip("Synthesized with the selected narrator and placed before the audiobook.")
        form.addRow("Opening credits:", self.opening_credits_edit)
        self.closing_credits_edit = QLineEdit(values["closing_credits"])
        self.closing_credits_edit.setPlaceholderText("Optional spoken closing credits")
        self.closing_credits_edit.setToolTip("Synthesized with the selected narrator and placed after the audiobook.")
        form.addRow("Closing credits:", self.closing_credits_edit)
        self.loudness_check = QCheckBox("Match audiobook loudness (−20 dBFS RMS, −1 dB peak ceiling)")
        self.loudness_check.setChecked(values["loudness_match"])
        self.loudness_check.setToolTip("Applies conservative gain matching only; dynamics are preserved.")
        form.addRow("Mastering:", self.loudness_check)
        self.mastering_combo = QComboBox()
        self.mastering_combo.addItems(MASTERING_PRESETS)
        preset_name = values["mastering_preset"] if values["mastering_preset"] in MASTERING_PRESETS else "Off"
        self.mastering_combo.setCurrentText(preset_name)
        self.mastering_combo.setToolTip("Optional spoken-word clarity processing before loudness matching.")
        form.addRow("Voice treatment:", self.mastering_combo)
        self.mastering_strength = QDoubleSpinBox()
        self.mastering_strength.setRange(0.0, 1.0)
        self.mastering_strength.setSingleStep(0.05)
        self.mastering_strength.setDecimals(2)
        self.mastering_strength.setValue(values["mastering_strength"])
        self.mastering_strength.setToolTip("Treatment strength: rumble, compression, and de-essing amount.")
        form.addRow("Treatment strength:", self.mastering_strength)

        self.delivery_combo = QComboBox()
        self.delivery_combo.addItems(DELIVERY_PRESETS)
        preset = values["delivery_preset"] if values["delivery_preset"] in DELIVERY_PRESETS else "Custom"
        self.delivery_combo.setCurrentText(preset)
        self.delivery_combo.setToolTip("A starting point for output format, channels, and loudness. You can still edit each field.")
        self.delivery_combo.currentTextChanged.connect(self._apply_delivery_preset)
        form.addRow("Delivery preset:", self.delivery_combo)

        self.format_combo = QComboBox()
        self.format_combo.addItems(FORMATS)
        self.format_combo.setCurrentText(values["format"] if values["format"] in FORMATS else "wav")
        form.addRow("Format:", self.format_combo)

        self.channels_combo = QComboBox()
        self.channels_combo.addItem("Stereo", 2)
        self.channels_combo.addItem("Mono", 1)
        self.channels_combo.setCurrentIndex(self.channels_combo.findData(values["channels"]))
        form.addRow("Channels:", self.channels_combo)

        # Whole project, or between two markers (kokoro_hf/daw/markers.py).
        self.range_combo = QComboBox()
        self.range_combo.addItem("Whole project", None)
        found = marker_ops.list_markers(_export_target(app)[0].settings)
        for a, b in zip(found, found[1:]):
            self.range_combo.addItem(f"{a['name']} to {b['name']}", (a["seconds"], b["seconds"]))
        loop = app.loop_range() if hasattr(app, "loop_range") else None
        if loop is not None:
            self.range_combo.addItem("Loop region", loop)
        self.range_combo.setEnabled(self.range_combo.count() > 1)
        form.addRow("Range:", self.range_combo)

        self.sample_check = QCheckBox("Export this range as a listening sample")
        self.sample_check.setChecked(values["sample"])
        self.sample_check.setToolTip("Writes a separately named sample file; choose a marker or loop range above.")
        form.addRow("Delivery:", self.sample_check)
        self.sample_name_edit = QLineEdit(values["sample_name"])
        self.sample_name_edit.setPlaceholderText("listening_sample")
        self.sample_name_edit.setEnabled(values["sample"])
        self.sample_check.toggled.connect(self.sample_name_edit.setEnabled)
        form.addRow("Sample filename:", self.sample_name_edit)

        self.srt_check = QCheckBox("Also write .srt subtitles")
        self.srt_check.setChecked(values["srt"])
        form.addRow("", self.srt_check)
        self.srt_words_check = QCheckBox("One subtitle per word")
        self.srt_words_check.setChecked(values["srt_words"])
        self.srt_words_check.setToolTip("Uses the word times stored with each segment; clips without them are left out.")
        form.addRow("", self.srt_words_check)

        self.cue_sheet_check = QCheckBox("Also write a cue sheet (.csv)")
        self.cue_sheet_check.setChecked(values["cue_sheet"])
        form.addRow("", self.cue_sheet_check)

        self.keep_clips_check = QCheckBox("Keep per-clip files next to the mixdown")
        self.keep_clips_check.setChecked(values["keep_clip_files"])
        form.addRow("", self.keep_clips_check)

        bundle = project_io.bundle_options(_export_target(app)[1])
        self.bundle_audio_check = QCheckBox("Bundle generated audio in the project file")
        self.bundle_audio_check.setChecked(bool(bundle["include_generated_audio"]))
        self.bundle_audio_check.setToolTip("Off gives a small .tbaw whose every clip regenerates on open.")
        form.addRow("Project:", self.bundle_audio_check)
        self.bundle_imported_check = QCheckBox("Bundle imported audio in the project file")
        self.bundle_imported_check.setChecked(bool(bundle["include_imported_audio"]))
        self.bundle_imported_check.setToolTip("Music beds, the source track and imported recordings, under "
                                              "audio/imported/. Off keeps them out of the .tbaw; a copy "
                                              "opened elsewhere plays without them.")
        form.addRow("", self.bundle_imported_check)
        self.bundle_format_combo = QComboBox()
        self.bundle_format_combo.addItems(BUNDLE_AUDIO_FORMATS)
        self.bundle_format_combo.setCurrentText(bundle["audio_format"])
        self.bundle_format_combo.setToolTip("Format of newly generated segments; existing ones keep theirs.")
        form.addRow("Bundle audio format:", self.bundle_format_combo)
        self.bundle_video_check = QCheckBox("Bundle the reference video in the project file")
        self.bundle_video_check.setChecked(bool(bundle["include_video"]))
        self.bundle_video_check.setToolTip("Stored uncompressed under video/. Off keeps only the video's path, "
                                           "so the .tbaw stays small.")
        form.addRow("", self.bundle_video_check)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select output folder", self.out_dir_edit.text())
        if d:
            self.out_dir_edit.setText(d)

    def _browse_artwork(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select cover artwork", "",
                                              "Images (*.jpg *.jpeg *.png)")
        if path:
            self.artwork_edit.setText(path)

    def bundle_values(self) -> dict:
        return {
            "include_generated_audio": self.bundle_audio_check.isChecked(),
            "include_imported_audio": self.bundle_imported_check.isChecked(),
            "include_video": self.bundle_video_check.isChecked(),
            "audio_format": self.bundle_format_combo.currentText(),
        }

    def values(self) -> dict:
        return {
            "out_dir": self.out_dir_edit.text().strip() or "audio_output",
            # basename(): the free-text filename is a path sink, same
            # sanitization _assemble_config applies.
            "filename": os.path.basename(self.filename_edit.text().strip()) or "output",
            "format": self.format_combo.currentText(),
            "srt": self.srt_check.isChecked(),
            "keep_clip_files": self.keep_clips_check.isChecked(),
            "channels": self.channels_combo.currentData(),
            "srt_words": self.srt_words_check.isChecked(),
            "cue_sheet": self.cue_sheet_check.isChecked(),
            "title": self.title_edit.text().strip(),
            "author": self.author_edit.text().strip(),
            "artwork": self.artwork_edit.text().strip(),
            "opening_credits": self.opening_credits_edit.text().strip(),
            "closing_credits": self.closing_credits_edit.text().strip(),
            "loudness_match": self.loudness_check.isChecked(),
            "mastering_preset": self.mastering_combo.currentText(),
            "mastering_strength": self.mastering_strength.value(),
            "sample": self.sample_check.isChecked(),
            "sample_name": os.path.basename(self.sample_name_edit.text().strip()) or "listening_sample",
            "delivery_preset": self.delivery_combo.currentText(),
        }

    def _apply_delivery_preset(self, name: str) -> None:
        preset = DELIVERY_PRESETS.get(name) or {}
        if not preset or not hasattr(self, "format_combo"):
            return
        self.format_combo.setCurrentText(preset["format"])
        self.channels_combo.setCurrentIndex(self.channels_combo.findData(preset["channels"]))
        self.loudness_check.setChecked(bool(preset["loudness_match"]))

    def range_s(self):
        """`(start_s, end_s)` or None for the whole project. Not saved with
        the export settings: markers move."""
        data = self.range_combo.currentData()
        return tuple(data) if data else None


def run_export(app, values: dict, parent=None, bundle: dict | None = None, range_s=None) -> bool:
    """Validates, remembers `values` (and the `bundle` options, if given) in
    the project, and schedules the mixdown. Returns False when nothing was
    scheduled."""
    parent = parent or app
    document, project_settings = _export_target(app)
    if bundle is not None:
        project_settings["bundle"] = project_io.bundle_options({"bundle": bundle})
        app.schedule_save()
    project_settings["metadata"] = {
        "title": str(values.get("title", "")).strip(),
        "author": str(values.get("author", "")).strip(),
        "artwork": str(values.get("artwork", "")).strip(),
        "opening_credits": str(values.get("opening_credits", "")).strip(),
        "closing_credits": str(values.get("closing_credits", "")).strip(),
    }
    project_settings["mastering"] = {
        "loudness_match": bool(values.get("loudness_match", False)),
        "preset": MASTERING_PRESETS.get(values.get("mastering_preset", "Off")),
        "strength": float(values.get("mastering_strength", 0.65)),
    }
    if not document.clips:
        QMessageBox.information(parent, "Nothing to export",
                                "This project has no clips yet. Assign characters to text and generate first.")
        return False
    if app.transport_dock.is_busy():
        QMessageBox.warning(parent, "Busy", "Finish or cancel the current job before exporting.")
        return False

    dirty = document.dirty_clips()
    if dirty:
        box = QMessageBox(parent)
        box.setWindowTitle("Clips out of date")
        box.setText(f"{len(dirty)} clip(s) are out of date and will be silent in the export.")
        generate_btn = box.addButton("Generate first", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Export anyway", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is generate_btn:
            app.on_generate_clicked()
            return False
        if clicked is None or box.buttonRole(clicked) == QMessageBox.ButtonRole.RejectRole:
            return False

    project_settings["export"] = dict(values)
    app.schedule_save()

    base_name = values.get("sample_name") if values.get("sample") else values["filename"]
    base_name = os.path.basename(str(base_name or "listening_sample"))
    out_path = os.path.join(values["out_dir"], f"{base_name}.{values['format']}")
    app._last_export_path = out_path
    arrangement = app.build_arrangement()
    sample_rate = app.project_sample_rate()
    # Resolved on the GUI thread (it reads dock state); the export thread
    # only applies them.
    level = getattr(app, "level", None)
    post_configs = {p.clip.id: app.post_config_for_clip(p.clip, level) for p in arrangement.placed}
    # Subprojects export as their mixdowns (phase 4).
    nested_paths = {p.clip.id: app.nested_audio_path(p.clip, level)
                    for p in arrangement.placed if p.clip.is_nested} if hasattr(app, "nested_audio_path") else {}

    app.transport_dock.set_busy(True)
    app.transport_dock.set_status("Exporting...", "busy")
    app.transport_dock.set_progress(0, "")

    # Resolve the same narrator/config used by the preview on the GUI thread.
    # The actual synthesis happens on the backend worker below.
    credit_texts = {
        "opening": str(values.get("opening_credits", "")).strip(),
        "closing": str(values.get("closing_credits", "")).strip(),
    }
    credit_state = dict(app.settings_dock.get_state())
    credit_engine = app.engine_settings(app.backend.id)
    credit_state["lang_code"] = credit_engine.get("lang_code")
    credit_state["voice"] = credit_engine.get("voice")
    credit_character = app.active_character()
    if credit_character is not None:
        for key in ("voice", "speed", "lang_code"):
            if credit_character.preset_data.get(key) not in (None, ""):
                credit_state[key] = credit_character.preset_data[key]
    credit_config = {
        **credit_engine,
        "project_dir": app.project_dir,
        "volume": credit_state["volume"],
        "pitch": credit_state["pitch"],
        "normalize": credit_state["normalize"],
        "trim_silence": credit_state["trim_silence"],
        "lexicon": app.settings.get("lexicon", {}),
    }
    if app.settings_dock.apply_fx_enabled():
        credit_config.update(app.fx_dock.project_fx_state())

    def _progress(fraction: float, detail: str) -> None:
        app.exportProgress.emit(fraction * 100.0, detail)

    async def _run():
        with tempfile.TemporaryDirectory(prefix="narraneer-credits-") as credit_dir:
            credit_paths = {}
            for kind, text in credit_texts.items():
                if not text:
                    continue
                app.exportProgress.emit(2.0, f"Generating {kind} spoken credits...")
                path = os.path.join(credit_dir, f"{kind}.wav")
                success = await app.backend.engine.generate_preview(
                    text, credit_state["voice"], credit_state["speed"], path,
                    credit_config, lang_code=credit_state["lang_code"])
                if not success:
                    raise RuntimeError(f"Could not generate {kind} spoken credits.")
                credit_paths[kind] = path
            return await asyncio.to_thread(
                mixdown, document, out_path, values["format"], sample_rate,
                values["srt"], values["keep_clip_files"], arrangement, app.backend.id, _progress,
                lambda clip: post_configs.get(clip.id), values.get("channels", 2), range_s,
                "word" if values.get("srt_words") else "clip", bool(values.get("cue_sheet")),
                lambda clip: nested_paths.get(clip.id),
                {"title": (f"{values.get('title', '')} — listening sample" if values.get("sample")
                           else values.get("title", "")), "author": values.get("author", ""),
                 "artwork": values.get("artwork", ""),
                 "opening_credits": credit_texts["opening"],
                 "closing_credits": credit_texts["closing"]},
                {"loudness_match": bool(values.get("loudness_match", False)),
                 "preset": MASTERING_PRESETS.get(values.get("mastering_preset", "Off")),
                 "strength": float(values.get("mastering_strength", 0.65)),
                 "target_dbfs": -20.0, "true_peak_dbfs": -1.0},
                opening_audio=credit_paths.get("opening"),
                closing_audio=credit_paths.get("closing"),
            )

    def _done(future):
        try:
            result = future.result()
            extras = []
            if result.srt_path:
                extras.append("srt")
            if result.clip_files:
                extras.append(f"{len(result.clip_files)} clip files")
            if result.cue_sheet_path:
                extras.append("cue sheet")
            if result.skipped_clip_ids:
                extras.append(f"{len(result.skipped_clip_ids)} skipped clip(s)")
            if result.delivery_report and result.delivery_report.get("findings"):
                extras.append("delivery check: " + "; ".join(result.delivery_report["findings"]))
            suffix = f" (+ {', '.join(extras)})" if extras else ""
            app.exportFinished.emit(True, f"Exported {result.audio_path} · {result.duration_s / 60:.1f} min{suffix}")
        except Exception as e:  # noqa: BLE001 - surfaced to the status line
            app.exportFinished.emit(False, f"Export failed: {e}")

    future = app.backend.run(_run())
    future.add_done_callback(_done)
    return True
