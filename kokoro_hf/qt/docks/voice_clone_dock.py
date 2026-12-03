"""Voice Reference dock: browse a reference WAV, get (and edit) an
auto-transcript of it via kokoro_hf/engine/asr.py, and save it under a name
so it shows up as a selectable "voice" for any backend whose
`capabilities.supports_voice_cloning` is true (today: Audio8BackendAdapter -
kokoro_hf/engines/audio8_tts.py). Shown only for such a backend - see
app.py's `_sync_voice_clone_dock`, the same show/hide-on-engine-switch
pattern `_sync_mixing_dock` uses for the Mixing dock. It edits the Voices
tab's engine (`app.voices_backend()`), which an Engine row on top can move
to any engine with a voice editor without touching a character (grill EN3).

The auto-transcribe step itself can run on any of `kokoro_hf.engine.asr`'s
registered engines (`ASR_ENGINES`): the default "Whisper" (local, downloads
its model on first use after asking, see `kokoro_hf/qt/asr_prompt.py`),
"Audio8-ASR-0.1B" or "Vosk" (fully offline, needs a model folder downloaded
by hand). The engine choice is persisted in `app.settings`
(`asr_engine`, pulled via `get_state()` the same way `FXDock`/
`GenerationDock` persist their own widget state) - but Vosk's model folder
is *not*: it lives in the `VOSK_MODEL_PATH` environment variable, normally
via a `.env` file at the project root, rather than in `config_qt.json`,
since it's a one-time deployment detail rather than a per-session GUI
preference like every other setting this dock/`FXDock`/`GenerationDock`
persist. It's still editable from here though - Browse or type a path and
click Save to write it into `.env` (`kokoro_hf.engine.asr.set_vosk_model_path`),
or Reload to discard an unsaved edit and re-read whatever's actually in
`.env` right now (picks up a change made by hand while the app was already
running).

Saving is required before a reference can be used for generation - there is
no "generate with an unsaved wav" path, deliberately: the Settings tab's
Voice dropdown is the single source of truth for which reference gets used
(the engine's `ReferenceStore` via `backend.get_voices()`), so there is never
a question of whether a freshly-browsed-but-unsaved wav or the dropdown's
selection "wins". The store is the Voices tab's engine's
(`voices_backend().voice_store`), so any engine whose `voice_kind` is
"reference" gets this editor.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

import playback

from kokoro_hf.engine.asr import (
    ASR_ENGINES, get_vosk_model_path, reload_vosk_model_path, set_vosk_model_path, transcribe_wav,
)
from kokoro_hf.audio.reference_quality import analyze_reference, quality_summary
from kokoro_hf.audio.voice_bundle import create_bundle, import_bundle
from kokoro_hf.qt import asr_prompt
from kokoro_hf.qt.docks.scrolling import scrollable
from kokoro_hf.qt.docks.voice_header import engine_header


class VoiceCloneDock(QDockWidget):
    transcribeFinished = Signal(bool, str)
    saveFinished = Signal(bool, str)
    clonePreviewFinished = Signal(bool, str)

    def __init__(self, app, parent=None):
        super().__init__("Voice Reference", parent)
        self.setObjectName("dock_voice_clone")
        self.app = app
        # The engine this editor was built for, and its reference store;
        # app.py rebuilds the dock when the Voices tab moves to another
        # cloning engine.
        self.backend_id = app.voices_backend().id
        self.store = app.voices_backend().voice_store
        self._recordings = None
        self.transcribeFinished.connect(self._on_transcribe_finished)
        self.saveFinished.connect(self._on_save_finished)
        self.clonePreviewFinished.connect(self._on_clone_preview_finished)

        content = QWidget()
        layout = QVBoxLayout(content)
        header, self.engine_combo = engine_header(app, self.backend_id)
        layout.addLayout(header)

        layout.addWidget(QLabel("<b>Reference Audio</b>"))
        wav_row = QHBoxLayout()
        self.wav_path_edit = QLineEdit()
        wav_row.addWidget(self.wav_path_edit, 1)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_wav)
        wav_row.addWidget(browse_btn)
        trim_btn = QPushButton("Trim…")
        trim_btn.setToolTip("Select and audition a clean portion without changing the original recording.")
        trim_btn.clicked.connect(self._trim_wav)
        wav_row.addWidget(trim_btn)
        cleanup_btn = QPushButton("Clean up…")
        cleanup_btn.setToolTip("Preview gentle rumble, hum, and silence cleanup without changing the original.")
        cleanup_btn.clicked.connect(self._cleanup_wav)
        wav_row.addWidget(cleanup_btn)
        record_btn = QPushButton("Record…")
        record_btn.clicked.connect(self._record_reference)
        wav_row.addWidget(record_btn)
        layout.addLayout(wav_row)
        self.check_audio_btn = QPushButton("Check audio quality")
        self.check_audio_btn.clicked.connect(self._check_audio_quality)
        layout.addWidget(self.check_audio_btn)

        layout.addWidget(QLabel("<b>Transcript</b> (what's said in the audio)"))
        self.transcript_edit = QPlainTextEdit()
        self.transcript_edit.setFixedHeight(100)
        layout.addWidget(self.transcript_edit)

        audition_row = QHBoxLayout()
        audition_row.addWidget(QLabel("Audition text:"))
        self.audition_text_edit = QLineEdit("This is a short audition of my cloned voice.")
        self.audition_text_edit.setToolTip("Fresh text is useful for checking whether the voice works beyond its reference transcript.")
        audition_row.addWidget(self.audition_text_edit, 1)
        self.original_preview_btn = QPushButton("Play original")
        self.original_preview_btn.clicked.connect(self._preview_original)
        audition_row.addWidget(self.original_preview_btn)
        self.clone_preview_btn = QPushButton("Preview clone")
        self.clone_preview_btn.setToolTip("Render the audition text with the saved reference voice.")
        self.clone_preview_btn.clicked.connect(self._preview_clone)
        audition_row.addWidget(self.clone_preview_btn)
        layout.addLayout(audition_row)

        engine_row = QHBoxLayout()
        engine_row.addWidget(QLabel("ASR Engine:"))
        self.asr_engine_combo = QComboBox()
        for info in ASR_ENGINES:
            self.asr_engine_combo.addItem(info.display_name, info.id)
        self.asr_engine_combo.setToolTip("\n\n".join(f"{i.display_name}: {i.description}" for i in ASR_ENGINES))
        saved_engine_idx = self.asr_engine_combo.findData(self.app.settings.get("asr_engine", ASR_ENGINES[0].id))
        self.asr_engine_combo.setCurrentIndex(saved_engine_idx if saved_engine_idx >= 0 else 0)
        self.asr_engine_combo.currentIndexChanged.connect(self._on_asr_engine_changed)
        engine_row.addWidget(self.asr_engine_combo, 1)
        layout.addLayout(engine_row)

        self.vosk_row = QWidget()
        vosk_row_layout = QHBoxLayout(self.vosk_row)
        vosk_row_layout.setContentsMargins(0, 0, 0, 0)
        vosk_row_layout.addWidget(QLabel("Vosk Model:"))
        self.vosk_model_edit = QLineEdit()
        self.vosk_model_edit.setToolTip(
            "Folder of an unzipped model from https://alphacephei.com/vosk/models.\n"
            "Save writes this to VOSK_MODEL_PATH in a .env file at the project root."
        )
        vosk_row_layout.addWidget(self.vosk_model_edit, 1)
        vosk_browse_btn = QPushButton("Browse...")
        vosk_browse_btn.clicked.connect(self._browse_vosk_model)
        vosk_row_layout.addWidget(vosk_browse_btn)
        vosk_save_btn = QPushButton("Save")
        vosk_save_btn.setToolTip("Write this path to VOSK_MODEL_PATH in .env.")
        vosk_save_btn.clicked.connect(self._save_vosk_model_path)
        vosk_row_layout.addWidget(vosk_save_btn)
        vosk_reload_btn = QPushButton("Reload")
        vosk_reload_btn.setToolTip("Discard unsaved edits and re-read VOSK_MODEL_PATH from .env.")
        vosk_reload_btn.clicked.connect(self._reload_vosk_model_path)
        vosk_row_layout.addWidget(vosk_reload_btn)
        layout.addWidget(self.vosk_row)

        self._sync_vosk_model_edit()
        self.vosk_row.setVisible(self.asr_engine_combo.currentData() == "vosk")

        self.transcribe_btn = QPushButton("\U0001F3A4 Auto-Transcribe")
        self.transcribe_btn.clicked.connect(self._on_transcribe_clicked)
        layout.addWidget(self.transcribe_btn)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        save_row = QHBoxLayout()
        save_row.addWidget(QLabel("Save As:"))
        self.name_edit = QLineEdit()
        save_row.addWidget(self.name_edit, 1)
        save_btn = QPushButton("Save Reference")
        save_btn.clicked.connect(self._on_save_clicked)
        save_row.addWidget(save_btn)
        layout.addLayout(save_row)

        layout.addWidget(QLabel("<b>Saved References:</b>"))
        bundle_row = QHBoxLayout()
        self.export_voice_btn = QPushButton("Export bundle…")
        self.export_voice_btn.setToolTip("Export the selected saved reference and transcript without credentials.")
        self.export_voice_btn.clicked.connect(self._export_bundle)
        self.import_voice_btn = QPushButton("Import bundle…")
        self.import_voice_btn.setToolTip("Import a checksum-verified Narraneer voice bundle.")
        self.import_voice_btn.clicked.connect(self._import_bundle)
        bundle_row.addWidget(self.export_voice_btn)
        bundle_row.addWidget(self.import_voice_btn)
        bundle_row.addStretch(1)
        layout.addLayout(bundle_row)
        self.list_scroll = QScrollArea()
        self.list_scroll.setWidgetResizable(True)
        self.list_scroll.setMinimumHeight(120)
        self._list_container = QWidget()
        self._list_layout = QVBoxLayout(self._list_container)
        self.list_scroll.setWidget(self._list_container)
        layout.addWidget(self.list_scroll, 1)

        self.setWidget(scrollable(content))
        self.refresh_list()

    # --- reference audio / transcript -----------------------------------

    def _browse_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select reference audio", filter="Audio (*.wav)")
        if path:
            self.wav_path_edit.setText(path)
            self._check_audio_quality()

    def _check_audio_quality(self) -> None:
        wav_path = self.wav_path_edit.text().strip()
        if not wav_path or not os.path.isfile(wav_path):
            self.status_label.setText("Select a WAV file to check its recording quality.")
            return
        try:
            self.status_label.setText(quality_summary(analyze_reference(wav_path)))
        except (OSError, RuntimeError, ValueError) as error:
            self.status_label.setText(f"Audio check failed: {error}")

    def _trim_wav(self) -> None:
        source = self.wav_path_edit.text().strip()
        if not source or not os.path.isfile(source):
            self.status_label.setText("Select a WAV file before trimming it.")
            return
        try:
            if self._recordings is None:
                self._recordings = TemporaryDirectory(prefix="narraneer-voice-")
            output = Path(self._recordings.name) / f"{uuid4().hex}-trimmed.wav"
            from kokoro_hf.qt.reference_trim import ReferenceTrimDialog
            dialog = ReferenceTrimDialog(source, output, self)
            accepted = dialog.exec()
            dialog.deleteLater()
        except (OSError, RuntimeError, ValueError) as error:
            self.status_label.setText(f"Could not prepare trim: {error}")
            return
        if accepted and output.is_file():
            self.wav_path_edit.setText(str(output))
            self._check_audio_quality()
            self.status_label.setText("Trimmed reference selected. Review the transcript before saving.")

    def _record_reference(self) -> None:
        try:
            from kokoro_hf.qt.reference_recording import ReferenceRecordingDialog
        except (ImportError, OSError):
            self.status_label.setText("Microphone recording is unavailable. You can still browse for a WAV.")
            return
        try:
            if self._recordings is None:
                self._recordings = TemporaryDirectory(prefix="narraneer-voice-")
            output = Path(self._recordings.name) / f"{uuid4().hex}.wav"
            dialog = ReferenceRecordingDialog(output, self)
            accepted = dialog.exec()
            dialog.deleteLater()
        except OSError as error:
            self.status_label.setText(f"Could not prepare the recording. {error}")
            return
        if accepted and output.is_file():
            self.wav_path_edit.setText(str(output))
            self.transcript_edit.clear()
            self._check_audio_quality()
        else:
            output.unlink(missing_ok=True)

    def _cleanup_wav(self) -> None:
        source = self.wav_path_edit.text().strip()
        if not source or not os.path.isfile(source):
            self.status_label.setText("Select a WAV file before cleaning it up.")
            return
        try:
            if self._recordings is None:
                self._recordings = TemporaryDirectory(prefix="narraneer-voice-")
            output = Path(self._recordings.name) / f"{uuid4().hex}-cleaned.wav"
            from kokoro_hf.qt.reference_cleanup import ReferenceCleanupDialog
            dialog = ReferenceCleanupDialog(source, output, self)
            accepted = dialog.exec()
            dialog.deleteLater()
        except (OSError, RuntimeError, ValueError) as error:
            self.status_label.setText(f"Could not prepare cleanup: {error}")
            return
        if accepted and output.is_file():
            self.wav_path_edit.setText(str(output))
            self._check_audio_quality()
            self.status_label.setText("Cleaned reference selected. Review the transcript before saving.")

    # --- ASR engine picker -------------------------------------------------

    def _on_asr_engine_changed(self, _index: int) -> None:
        self.vosk_row.setVisible(self.asr_engine_combo.currentData() == "vosk")
        self.app.schedule_save()

    def _sync_vosk_model_edit(self) -> None:
        """Fills the Vosk model field from whatever's currently in
        `VOSK_MODEL_PATH` - used at dock construction and by Reload, both of
        which mean "discard any unsaved edit and show what's really there"."""
        self.vosk_model_edit.setText(get_vosk_model_path())

    def _browse_vosk_model(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Vosk model folder")
        if path:
            self.vosk_model_edit.setText(path)
            self._save_vosk_model_path()

    def _save_vosk_model_path(self) -> None:
        set_vosk_model_path(self.vosk_model_edit.text())
        self.status_label.setText("Saved VOSK_MODEL_PATH to .env.")

    def _reload_vosk_model_path(self) -> None:
        reload_vosk_model_path()
        self._sync_vosk_model_edit()

    def get_state(self) -> dict:
        """Pulled into `app.settings` by `QtTTSApp.save_settings` so the
        chosen ASR engine survives a restart, mirroring how
        `FXDock.get_state()`/`GenerationDock.get_state()` are pulled. The
        Vosk model path isn't part of this - see this module's docstring."""
        return {"asr_engine": self.asr_engine_combo.currentData() or ASR_ENGINES[0].id}

    def _on_transcribe_clicked(self) -> None:
        wav_path = self.wav_path_edit.text().strip()
        if not wav_path or not os.path.exists(wav_path):
            QMessageBox.warning(self, "Error", "Select a reference audio file first.")
            return

        engine = self.asr_engine_combo.currentData() or ASR_ENGINES[0].id
        if engine == "audio8" and not self.app.settings.get("audio8_asr_terms_accepted"):
            terms = QMessageBox(self)
            terms.setWindowTitle("Audio8 transcription model")
            terms.setText(
                "Audio8 ASR is a separate, noncommercial transcription model. Review the "
                '<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0 terms</a> '
                "before downloading it. Whisper remains available for transcription."
            )
            terms.setTextFormat(Qt.TextFormat.RichText)
            terms.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            accept = terms.addButton("Accept and use Audio8 ASR", QMessageBox.ButtonRole.AcceptRole)
            cancel = terms.addButton(QMessageBox.StandardButton.Cancel)
            terms.setDefaultButton(cancel)
            terms.exec()
            if terms.clickedButton() != accept:
                return
            self.app.settings["audio8_asr_terms_accepted"] = True
            self.app.schedule_save()
        vosk_model_path = self.vosk_model_edit.text().strip()
        if engine == "vosk" and not vosk_model_path:
            QMessageBox.warning(self, "Error", "Enter a Vosk model folder first.")
            return

        downloading = False
        if engine == "whisper":
            choice, downloading = asr_prompt.confirm_whisper_download(self)
            if choice == asr_prompt.CANCEL:
                return
            if choice == asr_prompt.OTHER_ENGINE:
                other = next(i for i in range(self.asr_engine_combo.count())
                             if self.asr_engine_combo.itemData(i) != "whisper")
                self.asr_engine_combo.setCurrentIndex(other)
                self.status_label.setText(
                    f"Switched to {self.asr_engine_combo.currentText()}. Click Auto-Transcribe to use it.")
                return

        self.transcribe_btn.setEnabled(False)
        self.status_label.setText("Downloading Whisper model..." if downloading else "Transcribing...")

        def _done(future):
            try:
                text = future.result()
                self.transcribeFinished.emit(True, text)
            except Exception as e:
                self.transcribeFinished.emit(False, str(e))

        # Uses whatever's currently typed in the Vosk model field, whether or
        # not it's been Saved yet - transcribing shouldn't require a save
        # first, only persisting the path for next run/the standalone CLI does.
        future = self.app.voices_backend().run(
            asyncio.to_thread(transcribe_wav, wav_path, engine=engine, model_path=vosk_model_path or None)
        )
        future.add_done_callback(_done)

    def _on_transcribe_finished(self, success: bool, payload: str) -> None:
        self.transcribe_btn.setEnabled(True)
        if success:
            self.transcript_edit.setPlainText(payload)
            self.status_label.setText("Transcribed - review/edit before saving.")
        else:
            # The asr module's own errors already say "Transcription failed".
            prefix = "" if payload.startswith("Transcription failed") else "Transcription failed: "
            self.status_label.setText(f"{prefix}{payload}")

    def _preview_original(self) -> None:
        path = self.wav_path_edit.text().strip()
        if not path or not os.path.isfile(path):
            self.status_label.setText("Select or load a reference WAV first.")
            return
        try:
            playback.play(path)
            self.status_label.setText("Playing original reference…")
        except (OSError, RuntimeError) as error:
            self.status_label.setText(f"Could not play original reference: {error}")

    def _preview_clone(self) -> None:
        name = self.name_edit.text().strip()
        text = self.audition_text_edit.text().strip()
        if not name or name not in self.store.list_references(getattr(self.app, "project_dir", None)):
            self.status_label.setText("Load or save a reference before previewing the clone.")
            return
        if not text:
            self.status_label.setText("Enter audition text first.")
            return
        if self._recordings is None:
            self._recordings = TemporaryDirectory(prefix="narraneer-voice-")
        output = str(Path(self._recordings.name) / f"{uuid4().hex}-clone-preview.wav")
        backend = self.app.voices_backend()
        settings = dict(self.app.engine_settings(backend.id) or {})
        lang_code = settings.get("lang_code")
        settings.update({"project_dir": getattr(self.app, "project_dir", None),
                         "lexicon": self.app.settings.get("lexicon", {})})
        self.clone_preview_btn.setEnabled(False)
        self.status_label.setText("Rendering clone audition…")

        def _done(future):
            try:
                ok = bool(future.result())
                self.clonePreviewFinished.emit(ok, output if ok else "Clone audition failed.")
            except Exception as error:  # noqa: BLE001 - surfaced in the dock
                self.clonePreviewFinished.emit(False, f"Clone audition failed: {error}")

        future = backend.preview(text, name, 1.0, output, settings, lang_code=lang_code)
        future.add_done_callback(_done)

    def _on_clone_preview_finished(self, success: bool, payload: str) -> None:
        self.clone_preview_btn.setEnabled(True)
        if success:
            self.status_label.setText("Playing clone audition…")
            playback.play(payload)
        else:
            self.status_label.setText(payload)

    # --- saved references (name -> wav+transcript sidecar pair) ---------

    def _on_save_clicked(self) -> None:
        name = self.name_edit.text().strip()
        wav_path = self.wav_path_edit.text().strip()
        transcript = self.transcript_edit.toPlainText().strip()

        if not name:
            QMessageBox.warning(self, "Error", "Enter a name for this voice reference.")
            return
        if not wav_path or not os.path.exists(wav_path):
            QMessageBox.warning(self, "Error", "Select a reference audio file first.")
            return
        if not transcript:
            QMessageBox.warning(self, "Error", "Enter or auto-transcribe a transcript first.")
            return
        try:
            quality = analyze_reference(wav_path)
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.warning(self, "Invalid reference audio", str(error))
            return
        if quality.warnings:
            answer = QMessageBox.warning(
                self, "Reference audio warnings", quality_summary(quality) +
                "\n\nSave it anyway?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            if name in self.store.list_references(require_access=True):
                if QMessageBox.question(self, "Overwrite", f"Reference '{name}' exists. Overwrite?") != QMessageBox.StandardButton.Yes:
                    return
            self.store.save_reference(name, wav_path, transcript)
            self.saveFinished.emit(True, name)
        except Exception as e:
            self.saveFinished.emit(False, str(e))

    def _on_save_finished(self, success: bool, payload: str) -> None:
        if success:
            self.status_label.setText(f"Saved: {payload}")
            self.refresh_list()
        else:
            self.status_label.setText(f"Save failed: {payload}")

    def _load_reference(self, name: str) -> None:
        """Loads a saved reference back into the editable fields above, for
        review/edit/re-save (the user's "edit after if needed" path)."""
        self.name_edit.setText(name)
        project_dir = getattr(self.app, "project_dir", None)
        wav = self.store.find_wav(name, project_dir) or self.store.global_wav_path(name)
        self.wav_path_edit.setText(wav)
        self.transcript_edit.setPlainText(self.store.get_transcript(name, project_dir))

    def _export_bundle(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            self.status_label.setText("Load a saved reference before exporting it.")
            return
        project_dir = getattr(self.app, "project_dir", None)
        wav = self.store.find_wav(name, project_dir)
        transcript = self.store.get_transcript(name, project_dir)
        if not wav or not transcript:
            self.status_label.setText("The selected reference is missing its WAV or transcript.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export voice bundle", f"{name}.narraneer-voice",
                                              "Narraneer voice bundle (*.narraneer-voice)")
        if not path:
            return
        try:
            create_bundle(wav, transcript, path, name)
        except (OSError, ValueError) as error:
            self.status_label.setText(f"Voice export failed: {error}")
        else:
            self.status_label.setText(f"Exported voice bundle: {Path(path).name}")

    def _import_bundle(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import voice bundle", filter=
                                              "Narraneer voice bundle (*.narraneer-voice *.zip)")
        if not path:
            return
        try:
            if self._recordings is None:
                self._recordings = TemporaryDirectory(prefix="narraneer-voice-")
            name, wav, transcript = import_bundle(path, Path(self._recordings.name) / uuid4().hex)
            if name in self.store.list_references(require_access=True):
                if QMessageBox.question(self, "Overwrite", f"Reference '{name}' exists. Overwrite?") != QMessageBox.StandardButton.Yes:
                    return
            self.store.save_reference(name, str(wav), transcript)
        except (OSError, ValueError) as error:
            self.status_label.setText(f"Voice import failed: {error}")
            return
        self._load_reference(name)
        self.refresh_list()
        self.status_label.setText(f"Imported and saved: {name}")

    def refresh_list(self) -> None:
        self.app.refresh_voice_choices()

        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        # Project-local references (a .tbaw's engines/audio8/refs/) show
        # alongside the global store; a name in both is the project's.
        names = self.store.list_references(getattr(self.app, "project_dir", None))
        if not names:
            self._list_layout.addWidget(QLabel("No saved voice references yet."))
            return

        for name in names:
            row = QFrame()
            row_layout = QHBoxLayout(row)
            load_btn = QPushButton(name)
            load_btn.setFlat(True)
            load_btn.clicked.connect(lambda _c=False, n=name: self._load_reference(n))
            row_layout.addWidget(load_btn, 1)
            del_btn = QPushButton("✕")
            del_btn.clicked.connect(lambda _c=False, n=name: self.delete_reference(n))
            row_layout.addWidget(del_btn)
            self._list_layout.addWidget(row)

    def delete_reference(self, name: str) -> None:
        if QMessageBox.question(self, "Confirm", f"Delete voice reference '{name}'?") != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.delete_reference(name)
            self.refresh_list()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to delete: {e}")
