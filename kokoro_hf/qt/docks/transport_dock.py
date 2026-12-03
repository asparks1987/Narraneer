"""Transport / Generate dock (bottom-right of the drawing's 2x2 grid, see
Claude/PLAN_ui_shell_redesign.md section 1).

What `QtTTSApp._build_action_bar` used to build as the central widget,
moved into a dock and reshaped into three rows:

1. play / pause / stop (round `QToolButton`s with `kokoro_hf.qt.icons`
   glyphs, retinted on `themeChanged`), elapsed / total time, loop toggle -
   driven by `kokoro_hf.audio.transport.Transport` through the app, and
   the Dub / Original / Both monitor toggle (phase 5 D5): what the
   transport plays when the project has a source track. Without one the
   toggle is disabled on Dub.
2. Preview, Generate (the row's one `primary` button: a `QToolButton`
   whose menu holds "Generate dirty clips", "Auto-split then generate" and
   the checkable "Split by paragraph"), Cancel (flat).
3. One progress bar carrying the status/detail text via `setFormat`, in
   place of the three separate labels the old central widget had.

`set_status`/`set_progress`/`set_busy` are the app's only entry points for
feedback; `is_busy()` is the one-job-at-a-time guard every generation
trigger checks (it used to be `app.cancel_btn.isEnabled()`).
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup, QDockWidget, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton, QToolButton, QVBoxLayout,
    QWidget, QComboBox,
)

from kokoro_hf.daw.timecode import format_position
from kokoro_hf.engine.time_utils import format_duration
from kokoro_hf.qt import icons, theme

MONITOR_LABELS = {"dub": "Dub", "original": "Original", "both": "Both"}
MONITOR_TIPS = {
    "dub": "Play the dub.",
    "original": "Play the original dialogue under each clip, from the source track.",
    "both": "Play the dub and the original together, each 6 dB down.",
}


def format_clock(seconds: float) -> str:
    """mm:ss.t for the transport readout (a tenth is enough for a playhead
    readout; `format_duration` is for the ETA/elapsed line)."""
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:04.1f}"


class TransportDock(QDockWidget):
    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    loopToggled = Signal(bool)
    monitorChanged = Signal(str)  # "dub" | "original" | "both"
    rewindRequested = Signal(float)
    playbackRateChanged = Signal(float)
    playSelectionRequested = Signal()

    def __init__(self, app, parent=None):
        super().__init__("Transport", parent)
        self.setObjectName("dock_transport")
        self.app = app
        self._status_text = "Ready"
        self._detail_text = ""
        self._busy = False

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Row 1: transport
        row1 = QHBoxLayout()
        row1.setSpacing(4)
        self._playback_row = row1
        # Painted glyphs rather than Fusion's SP_Media* pixmaps or the
        # U+23F5-family characters: the pixmaps are the 2000s look this
        # dock is trying to shed, the characters depend on installed fonts
        # (and are blank under the offscreen platform).
        self.play_btn = QToolButton()
        self.play_btn.setToolTip("Play (Space)")
        self.pause_btn = QToolButton()
        self.pause_btn.setToolTip("Pause (Space)")
        self.pause_btn.setEnabled(False)
        self.stop_btn = QToolButton()
        self.stop_btn.setToolTip("Stop")
        for btn in (self.play_btn, self.pause_btn, self.stop_btn):
            btn.setProperty("transport", True)
            btn.setAutoRaise(True)
            row1.addWidget(btn)
        self._apply_icons()
        self.app.themeChanged.connect(self._apply_icons)
        self.time_label = QLabel("00:00.0 / 00:00.0")
        self.time_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row1.addSpacing(8)
        row1.addWidget(self.time_label)
        self.rewind_btn = QPushButton("−5s")
        self.rewind_btn.setToolTip("Rewind five seconds")
        self.rewind_btn.clicked.connect(lambda: self.rewindRequested.emit(5.0))
        row1.addWidget(self.rewind_btn)
        self.play_selection_btn = QPushButton("Selection")
        self.play_selection_btn.setToolTip("Play the selected text or clip with a short pre-roll")
        self.play_selection_btn.clicked.connect(self.playSelectionRequested)
        row1.addWidget(self.play_selection_btn)
        self.speed_combo = QComboBox()
        self.speed_combo.setToolTip("Pitch-preserving proof-listening speed")
        for rate in (0.75, 0.9, 1.0, 1.1, 1.25, 1.5):
            self.speed_combo.addItem(f"{rate:g}×", rate)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(
            lambda _index: self.playbackRateChanged.emit(float(self.speed_combo.currentData())))
        row1.addWidget(self.speed_combo)
        row1.addStretch(1)
        self.monitor_group = QButtonGroup(self)
        self.monitor_group.setExclusive(True)
        self.monitor_buttons: dict = {}
        for mode, label in MONITOR_LABELS.items():
            btn = QToolButton()
            btn.setText(label)
            btn.setCheckable(True)
            btn.setToolTip(MONITOR_TIPS[mode])
            btn.setObjectName(f"monitor_{mode}")
            self.monitor_group.addButton(btn)
            self.monitor_buttons[mode] = btn
            row1.addWidget(btn)
        self.monitor_buttons["dub"].setChecked(True)
        self.set_monitor("dub", available=False)
        self.monitor_group.buttonClicked.connect(self._on_monitor_clicked)
        row1.addSpacing(8)
        self.loop_btn = QPushButton("Loop")
        self.loop_btn.setCheckable(True)
        row1.addWidget(self.loop_btn)
        layout.addLayout(row1)

        self.play_btn.clicked.connect(self.playRequested)
        self.pause_btn.clicked.connect(self.pauseRequested)
        self.stop_btn.clicked.connect(self.stopRequested)
        self.loop_btn.toggled.connect(self.loopToggled)

        # Row 2: generate
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        self._generation_row = row2
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.clicked.connect(self.app.preview_conversion)
        row2.addWidget(self.preview_btn)

        self.generate_btn = QToolButton()
        self.generate_btn.setText("Generate")
        self.generate_btn.setProperty("primary", True)
        self.generate_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.generate_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.generate_btn.clicked.connect(self.app.on_generate_clicked)
        self.generate_menu = QMenu(self.generate_btn)
        self.generate_dirty_action = QAction("Generate dirty clips", self)
        self.generate_dirty_action.triggered.connect(self.app.on_generate_clicked)
        self.auto_split_action = QAction("Auto-split then generate", self)
        self.auto_split_action.triggered.connect(self.app.auto_split_and_generate)
        self.review_auto_split_action = QAction("Review auto-split…", self)
        self.review_auto_split_action.triggered.connect(self.app.review_auto_split)
        self.split_paragraph_action = QAction("Split by paragraph", self)
        self.split_paragraph_action.setCheckable(True)
        self.split_paragraph_action.setChecked(bool(self.app.settings.get("auto_split_by_paragraph", False)))
        self.split_paragraph_action.toggled.connect(self._on_split_paragraph_toggled)
        self.split_sentence_action = QAction("Split by sentence", self)
        self.split_sentence_action.setCheckable(True)
        self.split_sentence_action.setChecked(bool(self.app.settings.get("auto_split_by_sentence", False)))
        self.split_sentence_action.toggled.connect(self._on_split_sentence_toggled)
        self.generate_menu.addAction(self.generate_dirty_action)
        self.generate_menu.addAction(self.auto_split_action)
        self.generate_menu.addAction(self.review_auto_split_action)
        self.generate_menu.addSeparator()
        self.generate_menu.addAction(self.split_paragraph_action)
        self.generate_menu.addAction(self.split_sentence_action)
        self.generate_btn.setMenu(self.generate_menu)
        row2.addWidget(self.generate_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setFlat(True)
        self.cancel_btn.clicked.connect(self.app.cancel_conversion)
        self.cancel_btn.setEnabled(False)
        row2.addWidget(self.cancel_btn)
        self.pause_render_btn = QPushButton("Pause render")
        self.pause_render_btn.setToolTip("Pause after the current clip finishes; resume without losing completed clips.")
        self.pause_render_btn.clicked.connect(self.app.toggle_render_pause)
        self.pause_render_btn.setEnabled(False)
        row2.addWidget(self.pause_render_btn)
        row2.addStretch(1)
        layout.addLayout(row2)

        # Row 3: progress with the status inside it
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.progress_bar)

        self._transport_layout = layout
        self._compact = False
        self.setWidget(content)
        self._refresh_format()

    def set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        buttons = (self.preview_btn, self.generate_btn, self.cancel_btn, self.pause_render_btn)
        if compact:
            for button in buttons:
                self._generation_row.removeWidget(button)
                self._playback_row.addWidget(button)
            self._transport_layout.removeItem(self._generation_row)
        else:
            self._transport_layout.insertLayout(1, self._generation_row)
            for button in buttons:
                self._playback_row.removeWidget(button)
                self._generation_row.insertWidget(self._generation_row.count() - 1, button)
        self.widget().updateGeometry()

    def _apply_icons(self) -> None:
        pal = theme.current()
        self.play_btn.setIcon(icons.icon("play", pal.accent))
        self.pause_btn.setIcon(icons.icon("pause", pal.text))
        self.stop_btn.setIcon(icons.icon("stop", pal.text))

    # -- status / progress -------------------------------------------------

    def _refresh_format(self) -> None:
        parts = [self._status_text]
        if self._detail_text:
            parts.append(self._detail_text)
        text = "  |  ".join(p for p in parts if p)
        if self._busy:
            text = f"%p%  {text}"
        self.progress_bar.setFormat(text)

    def status_text(self) -> str:
        return self._status_text

    def detail_text(self) -> str:
        return self._detail_text

    def set_status(self, message: str, kind: str = "info") -> None:
        """`kind` is "info" | "error" | "warning" | "success" | "busy" and
        only changes the text color."""
        self._status_text = (message or "").split("\n")[0]
        if self.progress_bar.maximum() == 0 and (kind == "error" or message.startswith("Audio8: model ready")):
            self.progress_bar.setRange(0, 100)
        colors = {"error": "#ff5555", "warning": "orange", "success": "#2e8b57", "busy": "#1a73e8"}
        color = colors.get(kind)
        self.progress_bar.setStyleSheet(f"QProgressBar {{ color: {color}; }}" if color else "")
        self._refresh_format()

    def set_model_loading(self, loading: bool) -> None:
        self.progress_bar.setRange(0, 0 if loading else 100)
        self._refresh_format()

    def set_progress(self, percent: float, detail: str = "", elapsed: float | None = None,
                     eta: str | None = None) -> None:
        self.progress_bar.setValue(int(max(0, min(100, percent))))
        pieces = []
        if detail:
            pieces.append(detail)
        if elapsed is not None:
            eta_text = eta if eta else "--:--"
            pieces.append(f"{format_duration(elapsed)} / ETA {eta_text}")
        self._detail_text = "  ".join(pieces)
        self._refresh_format()

    def set_progress_value(self, percent: float) -> None:
        self.progress_bar.setValue(int(max(0, min(100, percent))))

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.generate_btn.setEnabled(not busy)
        # A dirty-clip render batch has explicit completion boundaries. Keep
        # Preview available there so a short audition can be queued without
        # cancelling or losing completed audiobook clips. Other jobs retain
        # the normal one-job-at-a-time guard.
        can_queue_preview = bool(getattr(self.app, "preview_queue_available", lambda: False)())
        self.preview_btn.setEnabled(not busy or can_queue_preview)
        self.cancel_btn.setEnabled(busy)
        self.pause_render_btn.setEnabled(bool(busy and getattr(self.app, "render_pause_available", lambda: False)()))
        if not busy:
            self.pause_render_btn.setText("Pause render")
        if not busy:
            self._detail_text = ""
        self._refresh_format()

    def set_render_paused(self, paused: bool) -> None:
        self.pause_render_btn.setText("Resume render" if paused else "Pause render")

    def is_busy(self) -> bool:
        return self._busy

    # -- transport readout -------------------------------------------------

    def set_position(self, position_s: float, total_s: float) -> None:
        """mm:ss.t, or timecode when the project enables it."""
        settings = self.app.document.settings if getattr(self.app, "document", None) is not None else {}
        now, total = format_position(settings, position_s), format_position(settings, total_s)
        if now is None or total is None:
            now, total = format_clock(position_s), format_clock(total_s)
        self.time_label.setText(f"{now} / {total}")

    def set_playing(self, playing: bool) -> None:
        self.play_btn.setEnabled(not playing)
        self.pause_btn.setEnabled(playing)

    def set_playback_rate(self, rate: float) -> None:
        index = self.speed_combo.findData(float(rate))
        if index >= 0:
            self.speed_combo.blockSignals(True)
            self.speed_combo.setCurrentIndex(index)
            self.speed_combo.blockSignals(False)

    # -- monitor toggle ----------------------------------------------------

    def monitor(self) -> str:
        return next((m for m, b in self.monitor_buttons.items() if b.isChecked()), "dub")

    def set_monitor(self, mode: str, available: bool = True) -> None:
        """Shows `mode` without emitting `monitorChanged`. Unavailable (no
        source track) shows Dub, disabled."""
        mode = mode if available and mode in self.monitor_buttons else "dub"
        self.monitor_buttons[mode].setChecked(True)
        for btn in self.monitor_buttons.values():
            btn.setEnabled(available)
        if not available:
            self.monitor_buttons["dub"].setToolTip("Import a source track (File menu) to hear the original.")
        else:
            self.monitor_buttons["dub"].setToolTip(MONITOR_TIPS["dub"])

    def _on_monitor_clicked(self, _button) -> None:
        self.monitorChanged.emit(self.monitor())

    # -- generate menu -----------------------------------------------------

    def _on_split_paragraph_toggled(self, checked: bool) -> None:
        self.app.settings["auto_split_by_paragraph"] = checked
        self.app.schedule_save()

    def _on_split_sentence_toggled(self, checked: bool) -> None:
        self.app.settings["auto_split_by_sentence"] = bool(checked)
        self.app.schedule_save()
        if self.app.transcript_dock is not None:
            self.app.transcript_dock.editor.refresh_split_rules()
