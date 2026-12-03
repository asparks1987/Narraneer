"""Book-level chapter navigator."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDockWidget, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout, QWidget, QInputDialog,
)

from kokoro_hf.daw import library as library_ops
from kokoro_hf.daw import serialization
from kokoro_hf.daw.undo import CompositeCommand, MoveClipBeforeCommand, SetFieldCommand
from kokoro_hf.daw.mixdown import mixdown
from kokoro_hf.qt import project as project_io


def _duration(value) -> str:
    if value is None:
        return "—"
    try:
        seconds = max(0, int(round(float(value))))
    except (TypeError, ValueError):
        return "—"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class BookNavigatorDock(QDockWidget):
    """A compact, refreshable chapter list for the root book."""

    batchFinished = Signal(bool, str)

    def __init__(self, app, parent=None):
        super().__init__("Book", parent)
        self.setObjectName("dock_book_navigator")
        self.app = app
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.summary = QLabel()
        self.summary.setProperty("muted", True)
        layout.addWidget(self.summary)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setToolTip("Double-click a chapter to open it in the timeline.")
        self.list.itemDoubleClicked.connect(self._jump)
        layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        self.jump_button = QPushButton("Open")
        self.rename_button = QPushButton("Rename")
        self.readiness_button = QPushButton("Readiness")
        self.cast_button = QPushButton("Cast voice")
        self.export_button = QPushButton("Export chapters")
        self.changed_only = QCheckBox("Changed only")
        self.changed_only.setToolTip("Skip chapters whose manuscript and delivery settings match the last export.")
        self.up_button = QPushButton("Move up")
        self.down_button = QPushButton("Move down")
        self.refresh_button = QPushButton("Refresh")
        for button in (self.jump_button, self.rename_button, self.readiness_button, self.cast_button,
                       self.export_button, self.changed_only, self.up_button,
                       self.down_button, self.refresh_button):
            buttons.addWidget(button)
        self.jump_button.clicked.connect(self._jump_selected)
        self.rename_button.clicked.connect(self._rename)
        self.readiness_button.clicked.connect(self._readiness)
        self.cast_button.clicked.connect(self._cast_voice)
        self.export_button.clicked.connect(self._export_chapters)
        self.up_button.clicked.connect(lambda: self._move(-1))
        self.down_button.clicked.connect(lambda: self._move(1))
        self.refresh_button.clicked.connect(self.refresh)
        layout.addLayout(buttons)
        self.setWidget(content)
        self.batchFinished.connect(self._on_batch_finished)
        self.refresh()

    def _chapters(self):
        return list(self.app.root.document.nested_clips())

    def _selected(self):
        item = self.list.currentItem()
        if item is None:
            return None
        return self.app.root.document.get_clip(item.data(Qt.ItemDataRole.UserRole))

    def refresh(self) -> None:
        chapters = self._chapters()
        selected = self._selected()
        selected_id = selected.id if selected is not None else None
        self.list.blockSignals(True)
        try:
            self.list.clear()
            rendered = 0
            total_duration = 0.0
            for index, clip in enumerate(chapters, 1):
                child = self.app.child_project(clip)
                stale = self.app.nested_state(clip, self.app.root) != "ok"
                duration = self.app.nested_duration_s(clip, self.app.root)
                if duration is None:
                    duration = self.app.nested_estimate_s(clip)
                if duration is not None:
                    total_duration += float(duration)
                if not stale:
                    rendered += 1
                progress = "ready" if not stale else "needs render"
                if child is not None:
                    leaves = [c for c in child.document.clips if not c.is_nested]
                    done = sum(1 for c in leaves if not self.app.clip_is_stale(c))
                    progress = f"{done}/{len(leaves)} clips" if leaves else progress
                item = QListWidgetItem(
                    f"{index:02d}  {self.app.root.document.clip_text(clip)}  ·  "
                    f"{progress}  ·  {_duration(duration)}"
                )
                item.setData(Qt.ItemDataRole.UserRole, clip.id)
                item.setToolTip("Double-click to open this chapter")
                self.list.addItem(item)
                if clip.id == selected_id:
                    self.list.setCurrentItem(item)
        finally:
            self.list.blockSignals(False)
        self.summary.setText(
            f"{len(chapters)} chapter" + ("" if len(chapters) == 1 else "s") +
            f" · {rendered} ready · {_duration(total_duration) if chapters else '—'} total"
        )
        enabled = self._selected() is not None
        for button in (self.jump_button, self.rename_button, self.readiness_button,
                       self.cast_button,
                       self.up_button, self.down_button):
            button.setEnabled(enabled)
        self.export_button.setEnabled(bool(chapters) and not self.app.is_busy())

    @staticmethod
    def _safe_filename(value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9._ -]+", "_", value or "chapter").strip(" .")
        return value or "chapter"

    def _export_chapters(self) -> None:
        """Export selected chapters, or every root chapter when none selected."""
        if self.app.is_busy():
            self.app.set_status("Finish or cancel the current job before exporting chapters.", "warning")
            return
        items = self.list.selectedItems()
        chapters = self._chapters()
        if items:
            ids = {item.data(Qt.ItemDataRole.UserRole) for item in items}
            chapters = [clip for clip in chapters if clip.id in ids]
        if not chapters:
            return
        values = self.app._export_values()
        out_dir = os.path.abspath(str(values.get("out_dir") or "audio_output"))
        os.makedirs(out_dir, exist_ok=True)
        fmt = str(values.get("format") or "wav").lower()
        sample_rate = self.app.project_sample_rate()
        jobs = []
        root_dir = getattr(self.app.root, "project_dir", None)
        session = project_io.read_session(root_dir) if root_dir else {}
        previous_exports = session.get("chapter_exports") or {}
        for index, chapter in enumerate(chapters, 1):
            child = self.app.child_project(chapter)
            if child is None:
                # Opening is asynchronous and may require extracting an
                # embedded child. Open the first missing chapter and ask the
                # user to retry once it is available instead of silently
                # producing a partial book.
                self.app.open_child(chapter, then=lambda _child: self.refresh())
                self.app.set_status("Opening chapter. Run Export chapters again when it is ready.", "busy")
                return
            title = child.title()
            base = self._safe_filename(f"{index:02d} - {title}")
            out_path = os.path.join(out_dir, f"{base}.{fmt}")
            arrangement = self.app.build_arrangement(child)
            post_configs = {p.clip.id: self.app.post_config_for_clip(p.clip, child)
                            for p in arrangement.placed}
            nested_paths = {p.clip.id: self.app.nested_audio_path(p.clip, child)
                            for p in arrangement.placed if p.clip.is_nested}
            fingerprint = self._export_fingerprint(child, values)
            previous = previous_exports.get(chapter.id) or {}
            if (self.changed_only.isChecked() and previous.get("fingerprint") == fingerprint
                    and os.path.isfile(out_path)):
                continue
            jobs.append((chapter.id, child, title, out_path, arrangement, post_configs, nested_paths, fingerprint))

        if not jobs:
            self.app.set_status("All selected chapters are already exported with the current settings.", "info")
            return

        self._pending_export_fingerprints = {
            chapter_id: {"path": out_path, "fingerprint": fingerprint}
            for chapter_id, _child, _title, out_path, _arrangement, _post_configs, _nested_paths, fingerprint in jobs
        }

        self.app.transport_dock.set_busy(True)
        self.app.transport_dock.set_status(f"Exporting {len(jobs)} chapter(s)…", "busy")
        self.app.transport_dock.set_progress(0, "")
        started = time.monotonic()

        def _clock(seconds):
            seconds = max(0, int(round(float(seconds))))
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"

        def progress(fraction, detail):
            fraction = max(0.0, min(1.0, float(fraction)))
            elapsed = max(0.0, time.monotonic() - started)
            eta = (elapsed * (1.0 - fraction) / fraction) if fraction > 0.0 else None
            timing = f" · elapsed {_clock(elapsed)}"
            if eta is not None and fraction < 1.0:
                timing += f" · ETA {_clock(eta)}"
            self.app.exportProgress.emit(fraction * 100.0, f"{detail}{timing}")

        async def run_batch():
            results = []
            for index, (_chapter_id, child, title, out_path, arrangement, post_configs, nested_paths, _fingerprint) in enumerate(jobs):
                result = await asyncio.to_thread(
                    mixdown, child.document, out_path, fmt, sample_rate,
                    bool(values.get("srt")), bool(values.get("keep_clip_files")), arrangement,
                    self.app.backend.id,
                    lambda fraction, detail, index=index: progress(
                        (index + fraction) / len(jobs), f"Chapter {index + 1}/{len(jobs)}: {detail}"),
                    lambda clip, configs=post_configs: configs.get(clip.id),
                    int(values.get("channels", 2)), None,
                    "word" if values.get("srt_words") else "clip", bool(values.get("cue_sheet")),
                    lambda clip, paths=nested_paths: paths.get(clip.id),
                    {"title": title, "author": values.get("author", "")},
                    {"loudness_match": bool(values.get("loudness_match", False)),
                     "preset": "spoken_word" if values.get("mastering_preset") == "Spoken-word clarity" else None,
                     "strength": float(values.get("mastering_strength", 0.65)),
                     "target_dbfs": -20.0, "true_peak_dbfs": -1.0},
                )
                results.append(result)
            return results

        future = self.app.backend.run(run_batch())
        future.add_done_callback(self._batch_done)

    def _batch_done(self, future) -> None:
        try:
            results = future.result()
            self.batchFinished.emit(True, "\n".join(result.audio_path for result in results))
        except Exception as error:  # surfaced in the UI status, not worker thread
            self.batchFinished.emit(False, str(error))

    def _on_batch_finished(self, success: bool, message: str) -> None:
        self.app.transport_dock.set_busy(False)
        if success:
            self.app.set_status(f"Exported {len(message.splitlines())} chapter file(s).", "success")
            QMessageBox.information(self, "Chapter export complete", message)
        else:
            self.app.set_status(f"Chapter export failed: {message}", "error")
            QMessageBox.warning(self, "Chapter export failed", message)
        if success:
            project_dir = getattr(self.app.root, "project_dir", None)
            if project_dir:
                session = project_io.read_session(project_dir) or {}
                exports = dict(session.get("chapter_exports") or {})
                exports.update(getattr(self, "_pending_export_fingerprints", {}))
                session["chapter_exports"] = exports
                project_io.write_session(project_dir, session)
        self._pending_export_fingerprints = {}
        self.refresh()

    @staticmethod
    def _export_fingerprint(child, values) -> str:
        """Fingerprint manuscript, child settings, and delivery choices."""
        payload = {
            "document": serialization.document_to_dict(child.document),
            "project_settings": child.project_settings,
            "export": values,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _jump(self, item, _column=0):
        clip = self.app.root.document.get_clip(item.data(Qt.ItemDataRole.UserRole))
        if clip is not None:
            self.app.enter_subproject(clip)

    def _jump_selected(self):
        item = self.list.currentItem()
        if item is not None:
            self._jump(item)

    def _rename(self):
        clip = self._selected()
        child = self.app.child_project(clip) if clip is not None else None
        if clip is None:
            return

        def ask(opened):
            if opened is None:
                QMessageBox.warning(self, "Rename chapter", "The chapter could not be opened for renaming.")
                return
            title, ok = QInputDialog.getText(self, "Rename chapter", "Chapter title:", text=opened.title())
            if ok and title.strip():
                self.app.rename_subproject(opened, title)
                self.refresh()

        if child is None:
            self.app.open_child(clip, then=ask)
        else:
            ask(child)

    def _readiness(self):
        """Show export-oriented blockers and advisory findings for a chapter."""
        clip = self._selected()
        if clip is None:
            return

        def show(child):
            if child is None:
                QMessageBox.warning(self, "Chapter readiness", "The chapter could not be opened.")
                return
            leaves = [item for item in child.document.clips if not item.is_nested]
            missing_voice = [item for item in leaves if child.document.get_character(item.character_id) is None]
            stale = [item for item in leaves if self.app.clip_is_stale(item)]
            needs_review = [item for item in leaves if item.status != "approved"]
            blockers = []
            if missing_voice:
                blockers.append(f"{len(missing_voice)} clip(s) have no assigned voice")
            if stale:
                blockers.append(f"{len(stale)} clip(s) need rendering")
            lines = [f"Chapter: {child.title()}", f"Narration clips: {len(leaves)}"]
            if blockers:
                lines.append("\nExport blockers:\n• " + "\n• ".join(blockers))
            else:
                lines.append("\nExport blockers: none")
            if needs_review:
                lines.append(f"\nAdvisory: {len(needs_review)} clip(s) are not approved yet.")
            else:
                lines.append("\nAdvisory: all clips are approved.")
            QMessageBox.information(self, "Chapter readiness", "\n".join(lines))

        child = self.app.child_project(clip)
        if child is None:
            self.app.open_child(clip, then=show)
        else:
            show(child)

    def _cast_voice(self):
        """Assign one root character to narration clips in selected chapters."""
        items = self.list.selectedItems()
        if not items:
            return
        characters = list(self.app.root.document.characters)
        if not characters:
            QMessageBox.information(self, "Cast voice", "Add a character before casting chapters.")
            return
        labels = [character.name for character in characters]
        label, ok = QInputDialog.getItem(self, "Cast voice", "Narrator / character:", labels, 0, False)
        if not ok:
            return
        target = characters[labels.index(label)]
        clip_ids = [item.data(Qt.ItemDataRole.UserRole) for item in items]
        clips = [self.app.root.document.get_clip(clip_id) for clip_id in clip_ids]
        clips = [clip for clip in clips if clip is not None]
        opened = []

        def open_next(index=0):
            if index >= len(clips):
                self._commit_cast(opened, target)
                return

            def opened_one(child):
                if child is not None:
                    opened.append(child)
                open_next(index + 1)

            self.app.open_child(clips[index], then=opened_one)

        open_next()

    def _commit_cast(self, projects, target) -> None:
        changes = []
        for project in projects:
            child_character = next((character for character in project.document.characters
                                    if character.library_id and character.library_id == target.library_id), None)
            if child_character is None and target.library_id:
                child_character = library_ops.linked_copy(target)
                project.document.characters.append(child_character)
            if child_character is None:
                child_character = next((character for character in project.document.characters
                                        if character.name.casefold() == target.name.casefold()), None)
            if child_character is None:
                continue
            affected = [clip for clip in project.document.clips
                        if not clip.is_nested and clip.character_id != child_character.id]
            if affected:
                changes.append((project, child_character, affected))
        count = sum(len(affected) for _project, _character, affected in changes)
        if not count:
            QMessageBox.information(self, "Cast voice", "The selected chapters already use that voice.")
            return
        chapter_count = len(changes)
        answer = QMessageBox.question(
            self, "Preview voice casting",
            f"This will update {count} clip(s) across {chapter_count} chapter(s).\n"
            "Those clips will become stale and need rendering. Continue?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for project, child_character, affected in changes:
            command = CompositeCommand([
                SetFieldCommand("clip", clip.id, "character_id", child_character.id)
                for clip in affected
            ])
            project.document.undo_stack.push(command)
            project.dirty = True
            project.state_cache = None
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.refresh()
        self.app.set_status(f"Cast {target.name} to {count} clip(s) in {chapter_count} chapter(s).")

    def _move(self, direction: int):
        chapters = self._chapters()
        clip = self._selected()
        if clip is None or clip not in chapters:
            return
        index = chapters.index(clip)
        target_index = index + direction
        if not 0 <= target_index < len(chapters):
            return
        before = chapters[target_index] if direction < 0 else clip
        moving = clip if direction < 0 else chapters[target_index]
        self.app.root.document.undo_stack.push(MoveClipBeforeCommand(moving.id, before.id))
        if self.app.editor is not None and self.app.focus is self.app.root:
            self.app.editor.load_text(self.app.root.document.text)
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.refresh()
        self.list.setCurrentRow(target_index)
