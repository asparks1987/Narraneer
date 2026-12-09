"""Timeline dock: renders `app.document`'s clips/tracks/characters as a
multi-track timeline (Claude/PLAN_daw_ui_ux_redesign.md). Wires
kokoro_hf/qt/timeline_view.py's `TimelineView` into the docked shell -
unconditional, not capability-gated, since it renders Document state, which
is engine-independent.

Also owns per-clip Generate: a right-click on a clip block runs the
existing, unmodified `process_chunk_task`/`compute_cache_key` machinery
(via `KokoroEngine.generate_clip_audio`, kokoro_hf/engine/conversion.py)
for just that clip's text/config, and populates its `Segment`s with real
audio - the same "a dock owns its own Signals and reaches into
self.app.engine/self.app.document directly" pattern MixingDock's
preview/mix flow already establishes.

Ripple on regenerate: when a generate gives a clip that already had audio a
different length, every later clip placed by timestamp moves by the
difference (`arrangement.plan_ripple`, one undoable `RippleCommand`), unless
it is locked in time (`Clip.pinned`) or the project turned ripple off
(`document.settings["ripple"]`, on by default).

Fit to slot (phase 5, D4): the block menu's "Fit to slot" and the header's
"Fit all over slot" bring a clip's length to its
`overrides["target_duration_s"]` by speed or time stretch (see the section
comment above `clips_over_slot`).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDockWidget, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from kokoro_hf.daw import beds, markers as marker_ops, revision
from kokoro_hf.daw import approval
from kokoro_hf.daw import fit as fit_ops
from kokoro_hf.daw.arrangement import OVERLAP_EPSILON_S, plan_ripple
from kokoro_hf.daw.dirty import build_segments_from_results, carry_segment_timing, take_from_results
from kokoro_hf.daw.spoken_verification import verify_clip_text
from kokoro_hf.audio.reference_quality import analyze_reference
from kokoro_hf.daw.undo import (
    AssignCharacterCommand, CompositeCommand, DeleteClipCommand, DeleteTakeCommand, MoveClipBeforeCommand, MoveClipCommand,
    ReassignTrackCommand, RippleCommand, SetActiveTakeCommand, SetClipTimestampCommand, SetFieldCommand,
    TextEditCommand,
)
from kokoro_hf.engine.audio_fx import clamp_time_stretch
from kokoro_hf.qt.timeline_view import TimelineWidget
from kokoro_hf.qt import project as project_io


def _set_override(clip, key: str, value) -> None:
    """Sets or (for None) removes `clip.overrides[key]` without the undo
    stack: a fit's passes in between, whose net change `_finish_fit`
    records as one step."""
    if value is None:
        clip.overrides.pop(key, None)
    else:
        clip.overrides[key] = value


@dataclass
class _FitJob:
    """One clip being fitted to its slot (`TimelineDock._start_fit`)."""
    clip_id: str
    project: object
    key: str  # the override the fit changes: "speed" or "time_stretch"
    original: object  # that override before the fit; None when unset
    before: object  # the arrangement at the start, for the one ripple
    good: object = None  # the override the clip's current audio was made with
    passes: int = 0
    needs_rewrite: bool = False


class TimelineDock(QDockWidget):
    clipGenerationFinished = Signal(str, bool, str)
    speechVerificationFinished = Signal(bool, str)

    # Item 3 ("Consolidated action bar + batch dirty-scoped generation") of
    # the DAW-for-text remaining-work roadmap. batchGenerationProgress:
    # (completed_count, total_count, current_clip_label). batchGenerationFinished:
    # (succeeded_count, failed_count, failed_clip_ids) - app.py connects both
    # to update the existing status_label/progress_bar rather than routing
    # through EngineSignalBridge, whose shape is built around a single
    # character-throughput run with no per-clip identity.
    batchGenerationProgress = Signal(int, int, str)
    batchGenerationFinished = Signal(int, int, list)

    # Internal-only, bare signal: marshals a completed batch's raw outcomes
    # from the background engine-worker thread (where future.add_done_callback
    # runs its callback) onto the GUI thread, same reasoning as
    # clipGenerationFinished/_pending_results below - document mutation and
    # schedule_save()/refresh_timeline() must happen on the GUI thread.
    _batchGenerationRaw = Signal()

    def __init__(self, app, parent=None):
        super().__init__("Timeline", parent)
        self.setObjectName("dock_timeline")
        self.app = app

        self.timeline_widget = TimelineWidget(selection_model=self.app.selection)
        self.timeline_view = self.timeline_widget.view
        self.timeline_view.generateClipRequested.connect(self.on_generate_clip_requested)
        self.timeline_view.fxPresetRequested.connect(self.on_fx_preset_requested)
        self.timeline_view.clipDragReassigned.connect(self.on_clip_drag_reassigned)
        self.timeline_view.subRangeTtsRequested.connect(self.on_sub_range_tts_requested)
        self.timeline_view.clipMoved.connect(self.on_clip_moved)
        self.timeline_view.unpinRequested.connect(self.on_clip_unpin_requested)
        self.timeline_view.lockInTimeRequested.connect(self.on_lock_in_time_requested)
        self.timeline_view.subprojectActionRequested.connect(self.app.on_subproject_action)
        self.timeline_view.playClipRequested.connect(self.on_play_clip_requested)
        self.timeline_view.playSpliceRequested.connect(self.on_play_splice_requested)
        self.timeline_view.fadeChanged.connect(self.on_fade_changed)
        self.timeline_view.takeSelected.connect(self.on_take_selected)
        self.timeline_view.takeDeleteRequested.connect(self.on_take_delete_requested)
        self.timeline_view.takeCompareRequested.connect(self.on_take_compare_requested)
        self.timeline_view.clipDeleteRequested.connect(self.on_clip_delete_requested)
        self.timeline_view.clipDeleteWithTimingRequested.connect(self.on_clip_delete_with_timing_requested)
        self.timeline_view.clipsDeleteRequested.connect(self.on_clips_delete_requested)
        self.timeline_view.clipsGenerateRequested.connect(self.on_clips_generate_requested)
        self.timeline_view.statusChangeRequested.connect(self.on_status_change_requested)
        self.timeline_view.skipReadingRequested.connect(self.on_skip_reading_requested)
        self.timeline_view.alignWordsRequested.connect(self.on_align_words_requested)
        self.timeline_view.fitToSlotRequested.connect(self.on_fit_to_slot_requested)
        self.timeline_view.pickupRecordRequested.connect(self.on_pickup_record_requested)
        self.timeline_view.pickupImportRequested.connect(self.on_pickup_import_requested)
        self.timeline_view.markerAddRequested.connect(self.on_marker_add_requested)
        self.timeline_view.markerMoved.connect(self.on_marker_moved)
        self.timeline_view.markerRenameRequested.connect(self.on_marker_rename_requested)
        self.timeline_view.markerDeleteRequested.connect(self.on_marker_delete_requested)
        self.timeline_view.loopRangeRequested.connect(self.on_loop_range_requested)
        self.timeline_view.loopClearRequested.connect(self.on_loop_clear_requested)
        self.timeline_view.automationChanged.connect(self.on_automation_changed)
        self.timeline_view.bedActionRequested.connect(self.on_bed_action_requested)
        self.timeline_view.bedEdgeDragged.connect(self.on_bed_edge_dragged)
        self.timeline_widget.header.trackFieldChanged.connect(self.on_track_field_changed)

        # Review filter (phase 2, A5): dims the blocks that don't match.
        self.status_filter_combo = QComboBox()
        for label, key in (("All clips", "all"), ("Not approved", "not_approved"),
                           ("Needs rewrite", "needs_rewrite")):
            self.status_filter_combo.addItem(label, key)
        self.status_filter_combo.currentIndexChanged.connect(
            lambda _i: self.timeline_view.set_status_filter(self.status_filter_combo.currentData()))
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(4, 2, 4, 0)
        # Breadcrumb (phase 4, NP5): one button per level from the root to
        # the subproject the timeline shows. Hidden at a root with no
        # subprojects.
        self.breadcrumb = QWidget()
        self.breadcrumb_layout = QHBoxLayout(self.breadcrumb)
        self.breadcrumb_layout.setContentsMargins(0, 0, 0, 0)
        self.breadcrumb_layout.setSpacing(2)
        filter_row.addWidget(self.breadcrumb)
        filter_row.addSpacing(8)
        filter_row.addWidget(QLabel("Show:"))
        filter_row.addWidget(self.status_filter_combo)
        filter_row.addStretch(1)
        self.fit_all_button = QPushButton("Fit all over slot")
        self.fit_all_button.setToolTip("Fit every clip that runs past its target duration: regenerate "
                                       "faster, or time-stretch on an engine without a speed control.")
        self.fit_all_button.clicked.connect(lambda _checked=False: self.fit_all_over_slot())
        filter_row.addWidget(self.fit_all_button)
        self.scan_audio_button = QPushButton("Scan audio")
        self.scan_audio_button.setToolTip("Find clipping, long silence, and other audio defects in generated clips.")
        self.scan_audio_button.clicked.connect(lambda _checked=False: self.scan_generated_audio())
        filter_row.addWidget(self.scan_audio_button)
        self.verify_speech_button = QPushButton("Verify speech")
        self.verify_speech_button.setToolTip("Use the selected ASR engine to compare rendered speech with the resolved spoken text.")
        self.verify_speech_button.clicked.connect(lambda _checked=False: self.verify_generated_speech())
        filter_row.addWidget(self.verify_speech_button)
        self.review_button = QPushButton("Review inbox")
        self.review_button.setToolTip("Review clips that are unapproved, marked for rewrite, or have notes.")
        self.review_button.clicked.connect(lambda _checked=False: self.show_review_inbox())
        filter_row.addWidget(self.review_button)
        column.addLayout(filter_row)
        column.addWidget(self.timeline_widget, 1)
        self.setWidget(content)
        if hasattr(self.app, "themeChanged"):
            self.app.themeChanged.connect(self.refresh)

        self.clipGenerationFinished.connect(self._on_clip_generation_finished)
        self._batchGenerationRaw.connect(self._on_batch_generation_raw)

        # results for a clip id whose generation future hasn't been picked
        # up by _on_clip_generation_finished yet - avoids widening
        # clipGenerationFinished's argument types just to carry the result
        # list across the thread-safe emit/handle boundary. The engine
        # reports the key, take and engine version it generated under in
        # each result dict, so nothing is predicted before dispatch.
        self._pending_results: dict = {}
        # clip id -> the OpenProject its per-clip generate started from.
        self._pending_projects: dict = {}

        # Outcome list for a batch whose future hasn't been picked up by
        # _on_batch_generation_raw yet - same reasoning as _pending_results.
        self._pending_batch: list | None = None
        self._batch_progress_lock = threading.Lock()
        self._batch_completed = 0

        # Fit to slot: clip id -> its running `_FitJob`, the clips "Fit all
        # over slot" has yet to start, and (clip id, needs rewrite) per
        # finished fit for the batch's summary. `_fit_looping` is True while
        # `_start_next_fit` walks the queue.
        self._fits: dict = {}
        self._fit_looping = False
        self._fit_queue: list = []
        self._fit_batch: list = []

        self.refresh()

        self.speechVerificationFinished.connect(self._on_speech_verification_finished)

    def verify_generated_speech(self) -> None:
        """Run advisory ASR checks off the UI thread for rendered clips."""
        clips = [clip for clip in self._doc.clips
                 if not clip.is_nested and not clip.is_bed and clip.source != "imported"
                 and any(segment.audio_path for segment in clip.segments)]
        if not clips:
            self.app.set_status("There are no rendered speech clips to verify.", "warning")
            return
        self.verify_speech_button.setEnabled(False)
        engine = self.app.settings.get("asr_engine", "whisper")

        def work():
            from kokoro_hf.engine.asr import transcribe_wav
            findings = []
            try:
                for clip in clips:
                    project = self.app.project_for(clip)
                    config = self.app._assemble_generation_config(clip, project)
                    heard_parts = []
                    for segment in clip.segments:
                        if segment.audio_path:
                            heard_parts.append(transcribe_wav(segment.audio_path, engine=engine))
                    result = verify_clip_text(self._doc.clip_text(clip), config, " ".join(heard_parts))
                    if not result.ok:
                        label = self._doc.clip_text(clip).strip().replace("\n", " ")[:90]
                        findings.append(f"{label}: {result.summary} (score {result.score:.0%})")
                self.speechVerificationFinished.emit(True, "\n".join(findings))
            except Exception as error:
                self.speechVerificationFinished.emit(False, str(error))

        threading.Thread(target=work, name="narraneer-speech-verification", daemon=True).start()

    def _on_speech_verification_finished(self, success: bool, details: str) -> None:
        self.verify_speech_button.setEnabled(True)
        if not success:
            self.app.set_status(f"Speech verification failed: {details}", "error")
            QMessageBox.warning(self, "Speech verification failed", details)
            return
        if not details:
            self.app.set_status("Speech verification found no likely text mismatches.", "success")
            QMessageBox.information(self, "Speech verification", "No likely omissions, repetitions, or unrelated speech were found.")
            return
        self.app.set_status("Speech verification found clips to review.", "warning")
        QMessageBox.warning(self, "Speech findings", "Review these rendered clips:\n\n" + details)

    def refresh_breadcrumb(self) -> None:
        """`Book › Chapter 12`: a button per project from the root to the
        level; clicking one shows it."""
        app = self.app
        chain = app.chain_of(app.level) if hasattr(app, "chain_of") else []
        show = len(chain) > 1 or bool(chain and chain[0].document.nested_clips())
        self.breadcrumb.setVisible(show)
        # Rebuilt only when the chain or a title changed, not per keystroke.
        key = tuple((id(p), p.title()) for p in chain) if show else ()
        if key == getattr(self, "_breadcrumb_key", None):
            return
        self._breadcrumb_key = key
        while self.breadcrumb_layout.count():
            item = self.breadcrumb_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.breadcrumb_buttons = []
        for index, project in enumerate(chain):
            if index:
                self.breadcrumb_layout.addWidget(QLabel("\u203a"))
            button = QPushButton(project.title())
            button.setFlat(True)
            button.setEnabled(project is not app.level)
            button.clicked.connect(lambda checked=False, p=project: self.app.set_level(p))
            self.breadcrumb_layout.addWidget(button)
            self.breadcrumb_buttons.append(button)

    @property
    def _doc(self):
        """The document the timeline shows: the `level` project's."""
        return self.app.level.document

    def refresh(self) -> None:
        self.refresh_breadcrumb()
        # Shown once the timeline has a clip with a target (a subtitle import).
        self.fit_all_button.setVisible(any(fit_ops.TARGET_KEY in (c.overrides or {}) for c in self._doc.clips))
        level = self.app.level
        with self.app.inputs_scope():
            arrangement = self.app.build_arrangement()
            self.timeline_view.render_document(self._doc, arrangement,
                                               clip_samples=lambda clip: self.app.rendered_clip_samples(clip, level),
                                               clip_samples_async=lambda clip, on_ready:
                                               self.app.rendered_clip_samples_async(clip, level, on_ready),
                                               nested_state=lambda clip: self.app.nested_state(clip, level),
                                               clip_render_key=lambda clip: self.app.clip_render_key(clip, level))

    # -- seconds-axis drags (UI9) ------------------------------------------------

    def on_clip_moved(self, clip_id: str, new_start_s: float) -> None:
        """Handles `TimelineView.clipMoved`. Pins the clip's timestamp; if
        the drop lands at or before the start of the clip that precedes it in
        text order, the clip's text moves too (grill Q13) - to just before the
        first clip in text order that now starts at or after it. A clip whose
        onset is aligned (`PlacedClip.aligned_onset_s`) stores its drop
        point plus that onset, so it lands where it was dropped."""
        document = self._doc
        clip = document.get_clip(clip_id)
        if clip is None:
            return
        arrangement = self.app.build_arrangement()
        order = [p for p in arrangement.placed]
        index = next((i for i, p in enumerate(order) if p.clip.id == clip_id), None)
        predecessor = order[index - 1] if index is not None and index > 0 else None
        timestamp = new_start_s + (order[index].aligned_onset_s if index is not None else 0.0)

        if predecessor is not None and new_start_s <= predecessor.start_s:
            before = next((p for p in order if p.clip.id != clip_id and p.start_s >= new_start_s), None)
            if before is not None:
                document.undo_stack.push(MoveClipBeforeCommand(clip_id, before.clip.id, timestamp=timestamp))
                self.app.editor.load_text(document.text)
                self.app.schedule_save()
                self.app.refresh_timeline()
                return
        document.undo_stack.push(SetClipTimestampCommand(clip_id, timestamp))
        self.app.schedule_save()
        self.app.refresh_timeline()

    def on_play_clip_requested(self, clip_id: str) -> None:
        """Context-menu Play: seek the transport to the clip and play, so
        the clip is heard with its read-time post-processing."""
        placed = self.app.current_arrangement().by_clip_id().get(clip_id)
        if placed is None:
            return
        self.app.transport.seek(placed.start_s)
        self.app.transport.play()

    def on_play_splice_requested(self, clip_id: str) -> None:
        """Context-menu audition for a pickup splice."""
        self.app.play_clip_splice_context(clip_id)

    # -- phase 2 edits: fades, takes, status, markers, loop, track controls ------

    def _push(self, command, rehighlight: bool = False) -> None:
        self._doc.undo_stack.push(command)
        if rehighlight and self.app.editor is not None:
            self.app.editor.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()

    def on_fade_changed(self, clip_id: str, field: str, seconds: float) -> None:
        if self._doc.get_clip(clip_id) is not None and field in ("fade_in_s", "fade_out_s"):
            self._push(SetFieldCommand("clip", clip_id, field, float(seconds)))

    def on_take_selected(self, clip_id: str, index: int) -> None:
        if self._doc.get_clip(clip_id) is not None:
            self._push(SetActiveTakeCommand(clip_id, index), rehighlight=True)

    def on_take_delete_requested(self, clip_id: str, index: int) -> None:
        if self._doc.get_clip(clip_id) is not None:
            self._push(DeleteTakeCommand(clip_id, index))

    def on_take_compare_requested(self, clip_id: str) -> None:
        clip = self._doc.get_clip(clip_id)
        if clip is None:
            return
        from kokoro_hf.qt.take_comparison import TakeComparisonDialog
        dialog = TakeComparisonDialog(clip, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            index = dialog.selected_index()
            if index is not None:
                self.on_take_selected(clip_id, int(index))

    def on_pickup_record_requested(self, clip_id: str) -> None:
        self.app.record_clip_pickup(clip_id)

    def on_pickup_import_requested(self, clip_id: str) -> None:
        self.app.import_clip_pickup(clip_id)

    def on_clip_delete_requested(self, clip_id: str) -> None:
        self._delete_clip(clip_id, close_gap=True)

    def on_clip_delete_with_timing_requested(self, clip_id: str, close_gap: bool) -> None:
        """Delete a clip while making the ripple choice explicit."""
        self._delete_clip(clip_id, close_gap=bool(close_gap))

    def _delete_clip(self, clip_id: str, close_gap: bool = True) -> None:
        clip = self._doc.get_clip(clip_id)
        if clip is None or clip.is_nested or clip.is_bed or self._doc.clip_extent(clip_id) is None:
            return
        if self.app.is_busy():
            self.app.set_status("Finish or cancel the current job before deleting a clip.", "warning")
            return
        commands = []
        if not close_gap:
            arrangement = self.app.current_arrangement()
            ordered = list(arrangement.placed)
            index = next((i for i, placed in enumerate(ordered) if placed.clip.id == clip_id), None)
            if index is not None and index + 1 < len(ordered):
                current = ordered[index]
                following = ordered[index + 1]
                previous_end = ordered[index - 1].end_s if index else 0.0
                preserved_gap = max(0.0, following.start_s - previous_end)
                commands.append(SetFieldCommand("clip", following.clip.id, "gap_before_s", preserved_gap))
        commands.append(DeleteClipCommand(clip_id))
        self._push(commands[0] if len(commands) == 1 else CompositeCommand(commands), rehighlight=True)

    def on_clips_delete_requested(self, clip_ids) -> None:
        """Delete a Shift-selected group as one undoable operation."""
        if self.app.is_busy():
            self.app.set_status("Finish or cancel the current job before deleting clips.", "warning")
            return
        valid = []
        for clip_id in dict.fromkeys(clip_ids):
            clip = self._doc.get_clip(clip_id)
            if clip is not None and not clip.is_nested and not clip.is_bed and self._doc.clip_extent(clip_id) is not None:
                valid.append(clip_id)
        if not valid:
            return
        self._push(CompositeCommand([DeleteClipCommand(clip_id) for clip_id in valid]), rehighlight=True)
        self.app.selection.clear()

    def on_clips_generate_requested(self, clip_ids) -> None:
        """Render the stale members of a Shift-selected group in one batch."""
        self.generate_dirty_clips_requested(clip_ids=tuple(clip_ids))

    def on_status_change_requested(self, clip_id: str, status: str) -> None:
        if self._doc.get_clip(clip_id) is not None:
            if status == "approved":
                self.app.approve_clip(clip_id)
                return
            self._push(SetFieldCommand("clip", clip_id, "status", status))

    def on_skip_reading_requested(self, clip_id: str, skip: bool) -> None:
        """Toggle omission without deleting the manuscript or changing timing."""
        if self._doc.get_clip(clip_id) is not None:
            self._push(SetFieldCommand("clip", clip_id, "skip_reading", bool(skip)), rehighlight=True)
            self.app.set_status("Passage skipped during playback and export." if skip
                                else "Passage restored to playback and export.")

    def scan_generated_audio(self) -> None:
        """Scan generated files and report findings against the existing review workflow."""
        findings = []
        commands = []
        for clip in self._doc.clips:
            if clip.is_nested or clip.is_bed or clip.source == "imported":
                continue
            paths = [segment.audio_path for segment in clip.segments if segment.audio_path]
            warnings = []
            for path in paths:
                try:
                    warnings.extend(analyze_reference(path).warnings)
                except (OSError, RuntimeError, ValueError) as error:
                    warnings.append(f"unreadable audio ({error})")
            if warnings:
                text = self._doc.clip_text(clip).strip().replace("\n", " ")
                summary = ", ".join(dict.fromkeys(warnings))
                findings.append(f"• {text[:90]}: {summary}")
                marker = f"[Audio scan] {summary}"
                if marker not in clip.note:
                    note = f"{clip.note}\n{marker}".strip()
                    commands.append(SetFieldCommand("clip", clip.id, "note", note))
        if not findings:
            self.app.set_status("Audio scan found no clipping, excessive silence, or unreadable clips.", "success")
            return
        if commands:
            self._push(commands[0] if len(commands) == 1 else CompositeCommand(commands))
        self.app.set_status(f"Audio scan found {len(findings)} clip(s) to review.", "warning")
        QMessageBox.warning(self, "Audio findings", "Review these generated clips:\n\n" + "\n".join(findings[:30]))

    def show_review_inbox(self) -> None:
        """Show persisted review work and provide the common next actions."""
        entries = []
        for clip in self._doc.clips:
            if clip.is_nested or clip.is_bed or clip.source == "imported":
                continue
            current_config = self.app._assemble_clip_config(clip)
            approval_stale = approval.stale(self._doc, clip, current_config)
            if clip.status == "approved" and not clip.note and not approval_stale:
                continue
            text = self._doc.clip_text(clip).strip().replace("\n", " ")
            label = f"{clip.status.replace('_', ' ').title()}"
            if approval_stale:
                label += " · approval needs review"
            entries.append((clip.id, f"{label} · {text[:100]}"))
        dialog = QDialog(self)
        dialog.setWindowTitle("Review inbox")
        dialog.resize(680, 420)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Select a clip to open it in the timeline. Approve or dismiss the current review item, or retry its generation."))
        listing = QListWidget()
        for clip_id, label in entries:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, clip_id)
            listing.addItem(item)
        layout.addWidget(listing, 1)
        buttons = QDialogButtonBox()
        next_button = buttons.addButton("Next issue", QDialogButtonBox.ButtonRole.ActionRole)
        approve_button = buttons.addButton("Approve", QDialogButtonBox.ButtonRole.AcceptRole)
        dismiss_button = buttons.addButton("Dismiss", QDialogButtonBox.ButtonRole.DestructiveRole)
        retry_button = buttons.addButton("Retry", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        layout.addWidget(buttons)

        def current_id():
            item = listing.currentItem()
            return item.data(Qt.ItemDataRole.UserRole) if item else None

        def select_clip():
            clip_id = current_id()
            if clip_id:
                self.app.selection.select_clip(clip_id)
                self.app.refresh_timeline()

        def next_issue():
            row = (listing.currentRow() + 1) % listing.count() if listing.count() else -1
            if row >= 0:
                listing.setCurrentRow(row)
                select_clip()

        def resolve(status):
            clip_id = current_id()
            if not clip_id:
                return
            if status == "approved":
                self.app.approve_clip(clip_id)
                clip = self._doc.get_clip(clip_id)
                if clip is not None and clip.note.startswith("[Audio scan]"):
                    self._push(SetFieldCommand("clip", clip_id, "note", ""))
            else:
                self._push(SetFieldCommand("clip", clip_id, "status", status))
            row = listing.currentRow()
            listing.takeItem(row)
            if listing.count():
                listing.setCurrentRow(min(row, listing.count() - 1))
                select_clip()

        next_button.clicked.connect(lambda: next_issue())
        approve_button.clicked.connect(lambda: resolve("approved"))
        dismiss_button.clicked.connect(lambda: resolve("generated"))
        retry_button.clicked.connect(lambda: self.app.generate_clip(current_id()) if current_id() else None)
        listing.currentRowChanged.connect(lambda _row: select_clip())
        if listing.count():
            listing.setCurrentRow(0)
        dialog.exec()

    def on_align_words_requested(self, clip_id: str) -> None:
        self.app.schedule_word_alignment([clip_id], force=True)

    def _set_markers(self, new_list: list) -> None:
        self._push(SetFieldCommand("document", None, "settings", new_list, key=marker_ops.MARKERS_KEY))

    def on_marker_add_requested(self, seconds: float) -> None:
        new_list, _marker = marker_ops.add_marker(self._doc.settings, seconds)
        self._set_markers(new_list)

    def on_marker_moved(self, marker_id: str, seconds: float) -> None:
        self._set_markers(marker_ops.move_marker(self._doc.settings, marker_id, seconds))

    def _ask_marker_text(self, marker: dict):
        """`(name, note)` from two input boxes, or None on cancel. Its own
        method so tests answer it without a modal."""
        name, ok = QInputDialog.getText(self, "Rename marker", "Name:", text=marker["name"])
        if not ok:
            return None
        note, ok = QInputDialog.getText(self, "Marker note", "Note (a listen-through flag):", text=marker["note"])
        return (name, note) if ok else None

    def on_marker_rename_requested(self, marker_id: str) -> None:
        marker = marker_ops.get_marker(self._doc.settings, marker_id)
        if marker is None:
            return
        answer = self._ask_marker_text(marker)
        if answer is not None:
            self._set_markers(marker_ops.rename_marker(self._doc.settings, marker_id, *answer))

    def on_marker_delete_requested(self, marker_id: str) -> None:
        self._set_markers(marker_ops.delete_marker(self._doc.settings, marker_id))

    def on_loop_range_requested(self, start_s: float, end_s: float) -> None:
        """Runtime only: the transport loops there and the ruler shades it;
        the project dir's session.json remembers it for this machine."""
        self.app.set_loop_range(start_s, end_s)

    def on_loop_clear_requested(self) -> None:
        self.app.set_loop_range(None, None)

    def on_automation_changed(self, track_id: str, points) -> None:
        if self._doc.get_track(track_id) is not None:
            self._push(SetFieldCommand("track", track_id, "automation", [list(p) for p in points]))

    def on_track_field_changed(self, track_id: str, field: str, value) -> None:
        if self._doc.get_track(track_id) is not None and field in ("mute", "solo", "gain", "pan", "duck"):
            self._push(SetFieldCommand("track", track_id, field, value))

    # -- music beds (phase 5 P2) ------------------------------------------------

    def on_bed_action_requested(self, clip_id: str, action: str) -> None:
        """A bed block's menu: "loop" turns looping on or off (off also
        drops the loop length), "reset_trim" plays the whole file again,
        "remove" deletes its transcript line and with it the clip."""
        document = self._doc
        clip = document.get_clip(clip_id)
        if clip is None or not clip.is_bed:
            return
        if action == "loop":
            if beds.bed_loops(clip):
                self._push(CompositeCommand([
                    SetFieldCommand("clip", clip_id, "overrides", None, key="loop"),
                    SetFieldCommand("clip", clip_id, "overrides", None, key="loop_length_s"),
                ]))
            else:
                self._push(SetFieldCommand("clip", clip_id, "overrides", True, key="loop"))
        elif action == "reset_trim":
            if "trim" in clip.overrides:
                self._push(SetFieldCommand("clip", clip_id, "overrides", None, key="trim"))
        elif action == "remove":
            extent = document.clip_extent(clip_id)
            if extent is None:
                return
            start, end = extent
            text = document.text
            document.undo_stack.push(TextEditCommand(start, end - start, 0, text[:start] + text[end:]))
            if self.app.editor is not None:
                self.app.editor.load_text(document.text)
            self.app.schedule_save()
            self.app.refresh_timeline()

    def on_bed_edge_dragged(self, clip_id: str, edge: str, delta_s: float) -> None:
        """A bed block's edge dragged by `delta_s` seconds. The left edge
        trims the file's start and moves the block's start with it, so the
        audio stays where it was on the timeline. The right edge trims the
        file's end, or on a looping bed sets how long the loop runs. One
        undo step."""
        document = self._doc
        clip = document.get_clip(clip_id)
        if clip is None or not clip.is_bed:
            return
        file_s = beds.audio_file_seconds(clip.original_audio_path)
        if not file_s:
            return
        start, end = beds.bed_trim(clip, file_s)
        length = beds.bed_length_s(clip, file_s)
        looping = beds.bed_loops(clip)
        commands = []
        if edge == "left":
            new_start = max(0.0, min(start + float(delta_s), end - beds.MIN_BED_S))
            moved = new_start - start
            if abs(moved) < 1e-4:
                return
            placed = self.app.build_arrangement().by_clip_id().get(clip_id)
            begin = placed.start_s if placed is not None else float(clip.timeline_timestamp or 0.0)
            commands.append(SetFieldCommand("clip", clip_id, "overrides", [round(new_start, 4), round(end, 4)],
                                            key="trim"))
            commands.append(SetClipTimestampCommand(clip_id, round(max(0.0, begin + moved), 4)))
            if looping and "loop_length_s" in clip.overrides:
                commands.append(SetFieldCommand("clip", clip_id, "overrides",
                                                round(max(beds.MIN_BED_S, length - moved), 4), key="loop_length_s"))
        elif edge == "right":
            if looping:
                new_length = max(beds.MIN_BED_S, length + float(delta_s))
                if abs(new_length - length) < 1e-4:
                    return
                commands.append(SetFieldCommand("clip", clip_id, "overrides", round(new_length, 4),
                                                key="loop_length_s"))
            else:
                new_end = max(start + beds.MIN_BED_S, min(file_s, end + float(delta_s)))
                if abs(new_end - end) < 1e-4:
                    return
                commands.append(SetFieldCommand("clip", clip_id, "overrides", [round(start, 4), round(new_end, 4)],
                                                key="trim"))
        else:
            return
        self._push(commands[0] if len(commands) == 1 else CompositeCommand(commands))

    def on_clip_unpin_requested(self, clip_id: str) -> None:
        if self._doc.get_clip(clip_id) is None:
            return
        self._doc.undo_stack.push(SetClipTimestampCommand(clip_id, None))
        self.app.schedule_save()
        self.app.refresh_timeline()

    # -- per-clip Generate ---------------------------------------------------

    def on_generate_clip_requested(self, clip_id: str, regenerate: bool = False, project=None) -> bool:
        """`regenerate` is what the gutter button sends for a clip that is
        already clean; the engine then bumps the take instead of returning
        the present file (grill TB8). The dirty batch path never sets it.
        Returns whether a generate started."""
        if self.app.is_busy():
            QMessageBox.warning(self, "Busy", "Finish or cancel the current job before generating a clip.")
            return False

        # The job holds its project: the results land there even when the
        # focus or the level moves while it runs (phase 4).
        project = project or self.app.project_of_clip_id(clip_id)
        clip = project.document.get_clip(clip_id) if project is not None else None
        if clip is None or clip.is_nested or clip.source == "imported":
            return False
        blocked = self.app.cannot_generate(clip, project)
        if blocked:
            self.app.set_status(f"{blocked}: this clip can't be generated.", "warning")
            return False

        text = project.document.clip_text(clip)
        config = self.app._assemble_clip_config(clip, project)
        if regenerate:
            config["regenerate"] = True
        self._pending_projects[clip_id] = project

        self.app.set_ui_state(True)

        def _done(future):
            try:
                results = future.result()
                success = bool(results)
                error = "" if success else "Generation produced no audio (cancelled or empty text)."
            except Exception as e:
                results, success, error = [], False, str(e)

            if success:
                self._pending_results[clip_id] = results
            self.clipGenerationFinished.emit(clip_id, success, error)

        future = self.app.backend_for(clip, project).generate_clip((0, text, config))
        future.add_done_callback(_done)
        return True

    def on_lock_in_time_requested(self, clip_id: str, pinned: bool) -> None:
        if self._doc.get_clip(clip_id) is not None:
            self._push(SetFieldCommand("clip", clip_id, "pinned", bool(pinned)))

    def _ripple(self, before, clip_ids, project) -> int:
        """Ripple on regenerate for `clip_ids`, whose new audio is already
        applied; `before` is the arrangement from just before. Only a clip
        that had audio counts (a first generate replaces an estimate, not a
        take). Returns how many clips moved."""
        shifts = self._ripple_shifts(before, clip_ids, project)
        if shifts:
            project.document.undo_stack.push(RippleCommand(shifts))
            self.app.set_status(f"Ripple: moved {len(shifts)} clip(s) after the regenerated audio.")
        return len(shifts)

    def _ripple_shifts(self, before, clip_ids, project) -> dict:
        """`plan_ripple`'s shifts for `clip_ids` against `before`, or {}
        with ripple off."""
        document = project.document
        if not document.settings.get("ripple", True):
            return {}
        old = before.by_clip_id()
        deltas = {}
        for clip_id in clip_ids:
            placed = old.get(clip_id)
            clip = document.get_clip(clip_id)
            if placed is None or placed.estimated or clip is None:
                continue
            duration = self.app.clip_duration_s(clip, project)
            if duration is None:
                continue
            delta = duration - placed.duration_s
            if abs(delta) > OVERLAP_EPSILON_S:
                deltas[clip_id] = delta
        return plan_ripple(before, deltas)

    def _on_clip_generation_finished(self, clip_id: str, success: bool, error: str) -> None:
        self.app.set_ui_state(False)

        project = self._pending_projects.pop(clip_id, None) or self.app.project_of_clip_id(clip_id)
        clip = project.document.get_clip(clip_id) if project is not None else None
        # A fit to slot pass: its ripple waits for the fit's end (one undo step).
        job = self._fits.get(clip_id)
        if success and clip is not None:
            results = self._pending_results.pop(clip_id)
            before = self.app.build_arrangement(project)
            self._apply_results(clip, results, project)
            if job is None:
                self._ripple(before, [clip_id], project)
            self.app.on_project_generated(project)
            self.app.editor.rehighlight()
            self.app.schedule_save()
            self.app.refresh_timeline()
            self.app.schedule_word_alignment([clip_id])
            if job is not None:
                job.good = clip.overrides.get(job.key)
                self._advance_fit(job)
        elif not success:
            self._pending_results.pop(clip_id, None)
            self.app.set_status(f"Clip generation failed: {error}", "error")
            if job is not None:
                self._fit_queue.clear()
                self._finish_fit(job, failed=True)
        elif job is not None:
            self._pending_results.pop(clip_id, None)
            self._fits.pop(clip_id, None)
            self._start_next_fit()

    def _apply_results(self, clip, results: list, project=None) -> None:
        """Stamps `clip.segments` and `clip.overrides["take"]` from what the
        engine reported. A result without a `cache_key` (a hand-built one
        in tests) falls back to the key the app would compute now."""
        was_approved = clip.status == "approved" and isinstance((clip.extra or {}).get("approval"), dict)
        # Generation wrote new segment files (kokoro_hf/daw/revision.py).
        revision.bump_files()
        project = project or self.app.project_for(clip)
        fallback = None
        if any(not r.get("cache_key") for r in results):
            from kokoro_hf.daw.dirty import compute_expected_cache_hash

            fallback = compute_expected_cache_hash(
                project.document.clip_text(clip), self.app._assemble_clip_config(clip, project),
                key_fn=project.document.segment_key_fn, clip=clip,
            )
        current_take = int(clip.overrides.get("take", 0) or 0)
        take = take_from_results(results, default=current_take)
        new_segments = build_segments_from_results(fallback, results)
        carry_segment_timing(new_segments, [clip.segments, *clip.takes.values()])
        # A new take parks the one it replaces; re-rendering a parked take
        # takes it out of the parked list.
        if take != current_take and clip.segments:
            clip.takes[current_take] = clip.segments
        clip.takes.pop(take, None)
        clip.segments = new_segments
        if take:
            clip.overrides["take"] = take
        else:
            clip.overrides.pop("take", None)
        clip.status = "generated"
        clip.extra.pop("regeneration_requested", None)
        if was_approved:
            clip.extra["approval_stale"] = True
            marker = "[Approval stale] Audio was regenerated; re-review this take."
            if marker not in clip.note:
                clip.note = f"{clip.note}\n{marker}".strip()

    # -- fit to slot (phase 5, D4) ---------------------------------------------
    # A clip with `overrides["target_duration_s"]` is fitted to it one job at
    # a time. With a speed control (`capabilities.supports_speed`, Kokoro)
    # a job generates when the clip is stale, then regenerates at
    # `fit.next_speed` until the rendered length is within the tolerance,
    # at most `fit.MAX_FIT_PASSES` times; each pass runs from
    # `_on_clip_generation_finished`, so nothing blocks. A speed change is a
    # new segment key, so no pass bumps the take. Without one (Audio8) the
    # job sets `overrides["time_stretch"]` once, a read-time post key. The
    # passes write the override directly; `_finish_fit` puts back the
    # original and pushes the final value, any status change and the ripple
    # as one undo step.

    def clips_over_slot(self, project=None) -> list:
        """The clips of `project` (default: the level) whose rendered
        length runs past their target by more than the fit tolerance."""
        project = project or self.app.level
        over = []
        for clip in project.document.clips:
            target = None if clip.is_nested else fit_ops.target_duration_s(clip)
            if target is None:
                continue
            ratio = fit_ops.fit_ratio(self.app.clip_duration_s(clip, project), target)
            if ratio is not None and ratio > 1.0 + fit_ops.FIT_TOLERANCE:
                over.append(clip)
        return over

    def on_fit_to_slot_requested(self, clip_id: str) -> bool:
        """Context menu "Fit to slot". Returns whether a fit started."""
        project = self.app.project_of_clip_id(clip_id)
        if project is None:
            return False
        if self.app.is_busy() or self._fits:
            QMessageBox.warning(self, "Busy", "Finish or cancel the current job before fitting a clip.")
            return False
        self._fit_batch = []
        return self._start_fit(clip_id, project)

    def fit_all_over_slot(self, project=None) -> int:
        """The header's "Fit all over slot": queues every clip
        `clips_over_slot` lists and fits them one after another. Returns
        how many were queued."""
        if self.app.is_busy() or self._fits:
            QMessageBox.warning(self, "Busy", "Finish or cancel the current job before fitting clips.")
            return 0
        project = project or self.app.level
        clips = self.clips_over_slot(project)
        if not clips:
            self.app.set_status("No clip runs over its slot.")
            return 0
        self._fit_queue = [(clip.id, project) for clip in clips]
        self._fit_batch = []
        self._start_next_fit()
        return len(clips)

    def _start_next_fit(self) -> None:
        # A fit that needs no generate (a time stretch, a speed already at
        # the clamp) ends inside `_start_fit` and calls back in here; the
        # loop below already goes on to the next clip, so that call returns
        # at once instead of nesting one stack frame chain per clip.
        if self._fit_looping:
            return
        self._fit_looping = True
        try:
            while self._fit_queue and not self._fits:
                clip_id, project = self._fit_queue.pop(0)
                self._start_fit(clip_id, project)
        finally:
            self._fit_looping = False
        if not self._fits and len(self._fit_batch) > 1:
            # A large fit-all run may finish hundreds of clips synchronously.
            # Defer the expensive editor/timeline/save invalidations until
            # the batch is complete; individual fit commands remain undoable.
            if self.app.editor is not None:
                self.app.editor.rehighlight()
            self.app.schedule_save()
            self.app.refresh_timeline()
            rewrites = sum(1 for _clip_id, rewrite in self._fit_batch if rewrite)
            message = f"Fitted {len(self._fit_batch)} clips to their slots."
            if rewrites:
                message += f" {rewrites} marked Needs rewrite."
            self.app.set_status(message, "warning" if rewrites else "success")

    def _start_fit(self, clip_id: str, project) -> bool:
        clip = project.document.get_clip(clip_id)
        if clip is None or clip.is_nested or fit_ops.target_duration_s(clip) is None:
            return False
        backend = self.app.backend_for(clip, project)
        key = "speed" if getattr(backend.capabilities, "supports_speed", True) else "time_stretch"
        job = _FitJob(clip_id=clip_id, project=project, key=key, original=clip.overrides.get(key),
                      # Time stretching changes the rendered waveform, not
                      # the clip's timeline placement, so it cannot produce
                      # ripple shifts. Avoid rebuilding the whole arrangement
                      # for every clip in a large Audio8 fit-all operation.
                      before=(self.app.build_arrangement(project) if key == "speed" else None))
        job.good = job.original
        self._fits[clip_id] = job
        stale = clip in project.document.dirty_clips() or self.app.clip_duration_s(clip, project) is None
        if not stale:
            self._advance_fit(job)
            return True
        if not self.on_generate_clip_requested(clip_id, project=project):
            self._fits.pop(clip_id, None)
            return False
        return True

    def _advance_fit(self, job) -> None:
        """One step with the clip's audio current: done, or the next pass."""
        clip = job.project.document.get_clip(job.clip_id)
        target = fit_ops.target_duration_s(clip) if clip is not None else None
        duration = self.app.clip_duration_s(clip, job.project) if target is not None else None
        if duration is None:
            self._finish_fit(job)
            return
        if job.key == "time_stretch":
            natural = duration * clamp_time_stretch(clip.overrides.get("time_stretch", 1.0))
            factor, job.needs_rewrite = fit_ops.stretch_for(natural, target)
            _set_override(clip, "time_stretch", factor)
            self._finish_fit(job)
            return
        if fit_ops.is_fitted(duration / target) or job.passes >= fit_ops.MAX_FIT_PASSES:
            self._finish_fit(job)
            return
        speed = float(self.app._assemble_generation_config(clip, job.project).get("speed", 1.0) or 1.0)
        new_speed = fit_ops.next_speed(speed, duration, target)
        if abs(new_speed - speed) < 1e-3:
            # Already at the clamp: another pass would render the same.
            self._finish_fit(job)
            return
        _set_override(clip, "speed", new_speed)
        job.passes += 1
        if not self.on_generate_clip_requested(clip.id, project=job.project):
            self._finish_fit(job, failed=True)

    def _finish_fit(self, job, failed: bool = False) -> None:
        """Ends `job`: back to the last value that rendered when it
        `failed`, then one undo step for the override, a Needs rewrite
        status when the clip still can't fit, and the ripple."""
        self._fits.pop(job.clip_id, None)
        project = job.project
        clip = project.document.get_clip(job.clip_id)
        if clip is not None:
            if failed:
                _set_override(clip, job.key, job.good)
            final = clip.overrides.get(job.key)
            target = fit_ops.target_duration_s(clip)
            ratio = fit_ops.fit_ratio(self.app.clip_duration_s(clip, project), target)
            rewrite = job.needs_rewrite or (
                job.key == "speed" and not failed and ratio is not None
                and ratio > 1.0 + fit_ops.FIT_TOLERANCE and final is not None
                and float(final) >= fit_ops.SPEED_MAX)
            shifts = (self._ripple_shifts(job.before, [clip.id], project)
                      if job.before is not None else [])
            _set_override(clip, job.key, job.original)
            commands = []
            if final != job.original:
                commands.append(SetFieldCommand("clip", clip.id, "overrides", final, key=job.key))
            if rewrite and clip.status != "needs_rewrite":
                commands.append(SetFieldCommand("clip", clip.id, "status", "needs_rewrite"))
            if shifts:
                commands.append(RippleCommand(shifts))
            if commands:
                project.document.undo_stack.push(commands[0] if len(commands) == 1 else CompositeCommand(commands))
            self._fit_batch.append((clip.id, rewrite))
            if not failed and not self._fit_looping:
                self.app.set_status(self._fit_message(job, final, ratio, rewrite), "warning" if rewrite else "success")
            if self.app.editor is not None and not self._fit_looping:
                self.app.editor.rehighlight()
            if not self._fit_looping:
                self.app.schedule_save()
                self.app.refresh_timeline()
        self._start_next_fit()

    @staticmethod
    def _fit_message(job, final, ratio, rewrite: bool) -> str:
        percent = f"{round(ratio * 100)}%" if ratio is not None else "unknown length"
        if job.key == "time_stretch":
            how = f"stretched x{float(final):.2f}" if final is not None else "no stretch needed"
        else:
            passes = f"{job.passes} pass" + ("" if job.passes == 1 else "es")
            how = f"speed {float(final):.2f} after {passes}" if final is not None else "at its own speed"
        message = f"Fit to slot: {percent} of the target, {how}."
        if rewrite:
            message += " Too long to fit: marked Needs rewrite."
        return message

    # -- per-clip FX preset menu (item 5, "Per-clip FX button") --------------

    def on_fx_preset_requested(self, clip_id: str, preset_name: str) -> None:
        """Handles `TimelineView.fxPresetRequested` - an empty `preset_name`
        is the "Clear FX" case. UI6: also selects the clip and raises the
        Audio FX tab, so the tab shows the override that was just set. The
        undoable `SetClipFxCommand` push lives in
        `TranscriptDock.apply_fx_preset_to_clip`, shared with the transcript
        header's FX combo."""
        if self._doc.get_clip(clip_id) is None:
            return
        self.app.selection.select_clip(clip_id)
        self.app.transcript_dock.apply_fx_preset_to_clip(clip_id, preset_name)
        self.app.raise_fx_tab()

    # -- drag-to-reassign (item 8, "Drag-to-reassign a clip to a different
    # track") ------------------------------------------------------------

    def on_clip_drag_reassigned(self, clip_id: str, target_track_id: str, should_reassign_character: bool) -> None:
        """Handles `TimelineView.clipDragReassigned`. `TimelineView` only
        ever hands over bare ids and the already-resolved Reassign/Just-Move
        choice (Q9) - it never touches the document itself, keeping
        it app-independent per this file's module docstring - so clip/track
        are re-resolved fresh here before pushing the actual undoable
        command (`MoveClipCommand` for "just move", `ReassignTrackCommand`
        for "reassign", per item 4)."""
        clip = self._doc.get_clip(clip_id)
        target_track = self._doc.get_track(target_track_id)
        if clip is None or target_track is None:
            return

        if should_reassign_character:
            command = ReassignTrackCommand(clip_id, target_track_id, target_track.character_id)
        else:
            command = MoveClipCommand(clip_id, target_track_id)

        self._doc.undo_stack.push(command)
        if should_reassign_character:
            # character_id changed, which changes the transcript's
            # highlight color for this clip's run(s) too.
            self.app.editor.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()

    # -- sub-range TTS replacement (item 9, "Sub-range TTS replacement") -----
    # Per Q27: any sub-range of any clip (including imported audio) can be
    # carved out and replaced by fresh TTS under ANY character, not
    # necessarily the clip's own. `assign_character_to_range` is already the
    # split-or-create primitive for this (tested by
    # tests/daw/test_assign_character.py) - the only new work here is the
    # dialog and correctly sequencing a real text edit (if the user edits
    # the sub-range's transcript) before the character assignment.

    def _build_sub_range_dialog(self, clip, original_text: str) -> QDialog:
        """Split out from `on_sub_range_tts_requested` so tests can build and
        inspect/drive the dialog without ever calling the blocking `.exec()`
        themselves - same precedent as `TimelineView._build_context_menu`/
        `_build_fx_menu`. Widgets are found back via `QDialog.findChild` by
        type (there's exactly one `QPlainTextEdit` and one `QComboBox` in
        this dialog), the same way a monkeypatched `.exec()` can reach in and
        supply canned "user typed X and picked character Y" input."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Replace with TTS")
        layout = QVBoxLayout(dialog)

        layout.addWidget(QLabel("Text:"))
        text_edit = QPlainTextEdit(original_text)
        layout.addWidget(text_edit)

        layout.addWidget(QLabel("Character:"))
        character_combo = QComboBox()
        default_index = 0
        for index, character in enumerate(self._doc.characters):
            character_combo.addItem(character.name, character.id)
            if character.id == clip.character_id:
                default_index = index
        if character_combo.count():
            character_combo.setCurrentIndex(default_index)
        layout.addWidget(character_combo)

        button_row = QHBoxLayout()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(dialog.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(dialog.reject)
        button_row.addWidget(ok_btn)
        button_row.addWidget(cancel_btn)
        layout.addLayout(button_row)

        return dialog

    def on_sub_range_tts_requested(self, clip_id: str, sub_start: int, sub_end: int) -> None:
        """Handles `TimelineView.subRangeTtsRequested`. `TimelineView` only
        ever hands over the bare clip id and document-text offsets - it
        never touches the document itself (same app-independence
        pattern every other signal on that widget already establishes), so
        the clip is re-resolved here before showing the dialog.

        On OK: if the dialog's (possibly edited) text differs from the
        original sub-range text, a `TextEditCommand` for that exact
        replacement is pushed FIRST - the new sub-range's end offset is then
        recomputed from the edited text's actual length, not the original
        `sub_end` (text length may have changed). Then an
        `AssignCharacterCommand` carves out `[sub_start, sub_end)` under
        whichever character was chosen (Q27: any character, not necessarily
        the parent clip's) - `assign_character_to_range`'s existing split
        logic already produces correct leftover fragments for the parent
        clip's remainder, retaining its `source`/`original_audio_path`
        unmodified. Cancel pushes nothing.
        """
        clip = self._doc.get_clip(clip_id)
        if clip is None or clip.has_placeholder:
            return

        document = self._doc
        original_text = document.text[sub_start:sub_end]
        dialog = self._build_sub_range_dialog(clip, original_text)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        text_edit = dialog.findChild(QPlainTextEdit)
        character_combo = dialog.findChild(QComboBox)
        new_text = text_edit.toPlainText()
        character_id = character_combo.currentData()

        if new_text != original_text:
            old_text = document.text
            new_full_text = old_text[:sub_start] + new_text + old_text[sub_end:]
            document.undo_stack.push(TextEditCommand(
                position=sub_start,
                chars_removed=sub_end - sub_start,
                chars_added=len(new_text),
                new_text=new_full_text,
            ))
            sub_end = sub_start + len(new_text)

        if sub_end > sub_start:
            document.undo_stack.push(AssignCharacterCommand(sub_start, sub_end, character_id))

        self.app.schedule_save()
        self.app.editor.load_text(document.text)
        self.app.refresh_timeline()
        self.generate_dirty_clips_requested()

    # -- batch dirty-scoped Generate (item 3) --------------------------------

    def generate_dirty_clips_requested(self, project=None, clip_ids=None) -> None:
        """Dispatches `KokoroEngine.generate_dirty_clips` for every clip
        `Document.dirty_clips()` currently reports as stale. Guarded by the
        same one-job-at-a-time check `on_generate_clip_requested` already
        uses. Callers (`QtTTSApp.on_generate_clicked`) are expected to have
        already checked `dirty_clips()` themselves for the "nothing to do"
        message - this method silently no-ops on an empty dirty list so it
        stays safe to call directly too."""
        if self.app.is_busy():
            QMessageBox.warning(self, "Busy", "Finish or cancel the current job before generating.")
            return

        project = project or self.app.level
        # Nested clips aren't TTS: a stale subproject generates through its
        # own document (app.generate_subprojects).
        selected_ids = set(clip_ids) if clip_ids is not None else None
        dirty = [clip for clip in project.document.dirty_clips()
                 if not clip.is_nested and (selected_ids is None or clip.id in selected_ids)]
        # A clip whose engine isn't installed stays stale (grill EN6); the
        # status line says so once, and the rest generate.
        blocked: dict = {}
        for clip in dirty:
            reason = self.app.cannot_generate(clip, project)
            if reason:
                blocked[reason] = blocked.get(reason, 0) + 1
        if blocked:
            dirty = [clip for clip in dirty if not self.app.cannot_generate(clip, project)]
            self.app.set_status("; ".join(f"{reason}: {n} clip(s) skipped" for reason, n in blocked.items()),
                                "warning")
        if not dirty:
            return

        self._persist_render_queue(project, dirty)

        # One batch per engine: each clip generates with its character's
        # backend, and the backends run side by side on their own workers.
        groups: dict = {}
        clips_with_configs = []
        for clip in dirty:
            text = project.document.clip_text(clip)
            config = self.app._assemble_clip_config(clip, project)
            clips_with_configs.append((clip.id, text, config))
            backend = self.app.backend_for(clip, project)
            groups.setdefault(backend.id, (backend, []))[1].append((clip.id, text, config))

        total = len(clips_with_configs)
        self._batch_completed = 0
        self._batch_started_at = time.monotonic()
        self.app.set_ui_state(True)
        self.batchGenerationProgress.emit(0, total, "")

        def _on_clip_progress(clip_id, _success):
            with self._batch_progress_lock:
                self._batch_completed += 1
                completed = self._batch_completed
            self.batchGenerationProgress.emit(completed, total, clip_id)

        outcomes: list = []
        remaining = [len(groups)]

        def _done_for(group):
            def _done(future):
                try:
                    group_outcomes = future.result()
                except Exception as e:
                    # An exception here means the batch never even ran a
                    # single clip (e.g. the coroutine itself failed to
                    # schedule) - generate_dirty_clips already catches every
                    # per-clip exception internally via
                    # return_exceptions=True, so this branch is the "total
                    # failure" case, not a per-clip one.
                    group_outcomes = [
                        {"clip_id": cid, "success": False, "results": [], "error": str(e), "cancelled": False}
                        for cid, _text, _cfg in group
                    ]
                if group[0][2].get("render_location") in {"space", "pool"}:
                    for outcome in group_outcomes:
                        outcome["space"] = True
                with self._batch_progress_lock:
                    outcomes.extend(group_outcomes)
                    remaining[0] -= 1
                    last = remaining[0] == 0
                if last:
                    self._pending_batch = (project, outcomes)
                    self._batchGenerationRaw.emit()
            return _done

        for backend, group in groups.values():
            future = backend.generate_clips(group, progress=_on_clip_progress)
            future.add_done_callback(_done_for(group))

    def _on_batch_generation_raw(self) -> None:
        self.app.set_ui_state(False)

        pending = self._pending_batch
        self._pending_batch = None
        if pending is None:
            return
        project, pending = pending

        succeeded_ids = []
        failed_ids = []
        any_segments_updated = False
        failure_notes = []
        before = self.app.build_arrangement(project)

        for outcome in pending:
            clip_id = outcome["clip_id"]
            clip = project.document.get_clip(clip_id)
            if outcome["success"] and clip is not None:
                self._apply_results(clip, outcome["results"], project)
                succeeded_ids.append(clip_id)
                any_segments_updated = True
            else:
                # Failed and cancelled clips alike: leave .segments
                # untouched (still whatever they were before this batch -
                # possibly empty/dirty, possibly stale-but-present).
                failed_ids.append(clip_id)
                if clip is not None and not outcome.get("cancelled") and outcome.get("error"):
                    marker = f"[Render failed] {outcome['error']}"
                    if marker not in clip.note:
                        failure_notes.append(SetFieldCommand(
                            "clip", clip.id, "note", f"{clip.note}\n{marker}".strip()
                        ))

        if failure_notes:
            project.document.undo_stack.push(
                failure_notes[0] if len(failure_notes) == 1 else CompositeCommand(failure_notes)
            )

        if any_segments_updated:
            self._ripple(before, succeeded_ids, project)
            self.app.on_project_generated(project)
            self.app.editor.rehighlight()
            self.app.schedule_save()
            self.app.refresh_timeline()
            self.app.schedule_word_alignment(succeeded_ids)
        elif failure_notes:
            # Failure notes are project state even when the whole batch fails;
            # persist them so Review inbox can explain the next action after a
            # restart.
            self.app.schedule_save()

        self.batchGenerationFinished.emit(len(succeeded_ids), len(failed_ids), failed_ids)
        if failed_ids:
            remaining = [project.document.get_clip(clip_id) for clip_id in failed_ids]
            self._persist_render_queue(project, [clip for clip in remaining if clip is not None])
        else:
            self._clear_render_queue(project)
        space_error = next((outcome["error"] for outcome in pending
                            if outcome.get("space") and not outcome["success"]
                            and not outcome.get("cancelled") and outcome.get("error")), None)
        if space_error:
            self.app.set_status(f"Generated {len(succeeded_ids)} clips. {space_error}", "error")

    # -- persistent render queue -------------------------------------------

    def _persist_render_queue(self, project, clips) -> None:
        """Record a batch before its worker starts so a crash/restart can
        offer to resume it.  The key is the generation input fingerprint, not
        merely the clip id, so edited text/settings cannot reuse the queue."""
        project_dir = getattr(project, "project_dir", None)
        key_fn = getattr(project.document, "segment_key_fn", None)
        if not project_dir or not callable(key_fn):
            return
        keys = {}
        for clip in clips:
            try:
                keys[clip.id] = str(key_fn(project.document.clip_text(clip), clip))
            except Exception:
                continue
        session = project_io.read_session(project_dir) or {}
        session["render_queue"] = {
            "clip_ids": [clip.id for clip in clips],
            "input_keys": keys,
            "created": time.time(),
        }
        project_io.write_session(project_dir, session)

    def interrupted_render_queue(self, project=None) -> list:
        """Return still-dirty clips whose saved queue key still matches."""
        project = project or self.app.level
        project_dir = getattr(project, "project_dir", None)
        if not project_dir:
            return []
        session = project_io.read_session(project_dir) or {}
        queue = session.get("render_queue") or {}
        saved = queue.get("input_keys") or {}
        key_fn = getattr(project.document, "segment_key_fn", None)
        if not saved or not callable(key_fn):
            return []
        dirty = {clip.id: clip for clip in project.document.dirty_clips()}
        matching = []
        for clip_id in queue.get("clip_ids", ()):
            clip = dirty.get(clip_id)
            if clip is None:
                continue
            try:
                if str(key_fn(project.document.clip_text(clip), clip)) == str(saved.get(clip_id)):
                    matching.append(clip_id)
            except Exception:
                continue
        return matching

    def resume_interrupted_render(self, project=None) -> int:
        project = project or self.app.level
        clip_ids = self.interrupted_render_queue(project)
        if not clip_ids:
            self._clear_render_queue(project)
            return 0
        self.generate_dirty_clips_requested(project=project, clip_ids=clip_ids)
        return len(clip_ids)

    def _clear_render_queue(self, project=None) -> None:
        project = project or self.app.level
        project_dir = getattr(project, "project_dir", None)
        if not project_dir:
            return
        session = project_io.read_session(project_dir) or {}
        if "render_queue" in session:
            session.pop("render_queue", None)
            project_io.write_session(project_dir, session)
