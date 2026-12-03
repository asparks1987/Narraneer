"""Capture a short mono reference for the voice library."""
import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox, QDialog, QLabel, QProgressBar, QPushButton, QVBoxLayout,
)

import playback


MAX_SECONDS = 30


class ReferenceRecordingDialog(QDialog):
    def __init__(self, output, parent=None, *, title="Record voice reference",
                 prompt=None, max_seconds=MAX_SECONDS, use_label="Use recording",
                 pre_roll=None, pre_roll_s=0.25):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.output = output
        self.max_seconds = max(1, int(max_seconds))
        self.pre_roll = pre_roll
        self.pre_roll_s = max(0.0, float(pre_roll_s))
        self._starting = False
        self.stream = None
        self.previewing = False
        self.timer = QTimer(self, interval=50)
        self.timer.timeout.connect(self._update)
        self.device = QComboBox()
        self.device.addItem("Default microphone", None)
        self.status = QLabel(f"Read naturally. Recording stops after {self.max_seconds} seconds.")
        self.status.setWordWrap(True)
        try:
            for index, device in enumerate(sd.query_devices()):
                if device["max_input_channels"]:
                    self.device.addItem(device["name"], index)
        except sd.PortAudioError as error:
            self.status.setText(str(error))
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setValue(0)
        self.meter.setFormat("Input level %p%")
        self.record = QPushButton("Record")
        self.record.clicked.connect(self._toggle_recording)
        self.listen = QPushButton("Listen")
        self.listen.setEnabled(False)
        self.listen.clicked.connect(self._listen)
        self.use = QPushButton(use_label)
        self.use.setEnabled(False)
        self.use.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        prompt = QLabel(prompt or ("The rain had stopped by morning. Beyond the garden gate, a bicycle bell rang twice. "
                                   "Was someone waiting for her? She picked up her coat and stepped outside to find out."))
        prompt.setWordWrap(True)
        for widget in (self.device, prompt, self.status, self.meter, self.record, self.listen, self.use, cancel):
            layout.addWidget(widget)

    def _toggle_recording(self):
        if self.stream is not None:
            self._stop()
            return
        if self._starting:
            return
        self._stop_preview()
        if self.pre_roll is not None and self.pre_roll_s:
            try:
                self.pre_roll()
            except (OSError, RuntimeError, ValueError):
                pass
            self._starting = True
            self.record.setEnabled(False)
            self.status.setText(f"Pre-roll… recording starts in {self.pre_roll_s:.1f} seconds")
            QTimer.singleShot(round(self.pre_roll_s * 1000), self._start_capture)
            return
        self._start_capture()

    def _start_capture(self):
        self._starting = False
        if not self.isVisible():
            return
        self.record.setEnabled(True)
        try:
            device = self.device.currentData()
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])
            self.samples = np.empty(self.rate * self.max_seconds, dtype=np.float32)
            self.captured = 0
            self.dropped = False
            self.stream = sd.InputStream(device=device, samplerate=self.rate, channels=1,
                                         dtype="float32", callback=self._capture)
            self.stream.start()
        except (sd.PortAudioError, ValueError) as error:
            self._close_stream()
            self.status.setText(f"Could not open the microphone. {error}")
            return
        self.record.setText("Stop recording")
        self.device.setEnabled(False)
        self.listen.setEnabled(False)
        self.use.setEnabled(False)
        self.timer.start()

    def _capture(self, data, frames, time_info, status):
        count = min(frames, len(self.samples) - self.captured)
        self.samples[self.captured:self.captured + count] = data[:count, 0]
        self.captured += count
        if status.input_overflow:
            self.dropped = True
        if self.captured == len(self.samples):
            raise sd.CallbackStop

    def _update(self):
        end = self.captured
        recent = self.samples[max(0, end - self.rate // 10):end]
        peak = float(np.max(np.abs(recent), initial=0))
        self.meter.setValue(min(100, round(100 * peak)))
        self.status.setText(f"Recording… {end / self.rate:.1f} of {self.max_seconds} seconds")
        if self.stream is not None and not self.stream.active:
            self._stop()

    def _close_stream(self):
        self.timer.stop()
        if self.stream is not None:
            stream, self.stream = self.stream, None
            stream.close()

    def _stop(self):
        try:
            self._close_stream()
            if self.captured == 0:
                self.status.setText("No audio was captured. Check your microphone and try again.")
                return
            audio = self.samples[:self.captured]
            sf.write(self.output, audio, self.rate, subtype="PCM_16")
            peak = float(np.max(np.abs(audio)))
            warning = ""
            if peak >= 0.99:
                warning = " Possible clipping. Try lowering your microphone level."
            elif peak < 0.03:
                warning = " Very quiet. Check your microphone level."
            if self.dropped:
                warning += " The microphone dropped some audio. Consider recording again."
            self.status.setText(f"Recorded {len(audio) / self.rate:.1f} seconds.{warning}")
            self.listen.setEnabled(True)
            self.use.setEnabled(True)
        except (OSError, RuntimeError, sd.PortAudioError) as error:
            self.status.setText(f"Could not save recording. {error}")
        finally:
            self.record.setText("Record again")
            self.device.setEnabled(True)

    def _listen(self):
        try:
            playback.play(str(self.output))
            self.previewing = True
        except (OSError, RuntimeError, sd.PortAudioError) as error:
            self.status.setText(f"Could not play recording. {error}")

    def done(self, result):
        self._close_stream()
        self._stop_preview()
        super().done(result)

    def _stop_preview(self):
        if self.previewing:
            playback.stop()
            self.previewing = False
