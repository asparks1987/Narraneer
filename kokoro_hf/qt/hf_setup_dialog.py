"""The same private renderer setup is available after install and in Options."""
import re
import threading
from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from kokoro_hf.engines import hf_credentials, hf_setup


class HuggingFaceSetupDialog(QDialog):
    status_changed = Signal(str)
    connection_tested = Signal(str)
    finished_setup = Signal(str, str, str)
    setup_failed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hugging Face Space")
        self.setMinimumWidth(460)
        self.connected = False
        self.disconnected = False
        self._cancel = threading.Event()
        self._running = False
        self._saved = hf_credentials.saved_token()
        state = hf_setup.load_state()
        repo = state.get("pending") or state.get("repo") or hf_setup.SPACE_NAME
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Connect a private renderer in your Hugging Face account. "
            "Cloud rendering sends the text and voice reference to that Space. "
            "Use an existing renderer's name, or choose hardware for a new Space."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        links = QLabel(
            '<a href="https://huggingface.co/settings/tokens">Create a Hugging Face access token</a>'
            f' · <a href="{hf_setup.ZEROGPU_ELIGIBILITY}">ZeroGPU eligibility</a>'
        )
        links.setOpenExternalLinks(True)
        layout.addWidget(links)
        fields = QFormLayout()
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("Saved token" if self._saved else "Paste your Hugging Face token")
        self.space = QLineEdit(repo.split("/", 1)[-1])
        self.hardware = QComboBox()
        self.hardware.addItem("NVIDIA T4 Small (paid)", hf_setup.T4_SMALL)
        self.hardware.addItem("ZeroGPU", hf_setup.ZERO_GPU)
        self.hardware.addItem("Dedicated GPU (select in browser)", None)
        fields.addRow("Hugging Face token", self.token)
        fields.addRow("Space name", self.space)
        fields.addRow("New Space hardware", self.hardware)
        layout.addLayout(fields)
        self.status = QLabel("Space connected." if state.get("repo") and self._saved else "")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.setup_link = QLabel()
        self.setup_link.setOpenExternalLinks(True)
        self.setup_link.hide()
        layout.addWidget(self.setup_link)
        buttons = QHBoxLayout()
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.setVisible(bool(self._saved))
        self.disconnect_button.clicked.connect(self._disconnect)
        buttons.addWidget(self.disconnect_button)
        buttons.addStretch()
        self.skip = QPushButton("Skip for now")
        self.skip.clicked.connect(self.reject)
        buttons.addWidget(self.skip)
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self._test_connection)
        buttons.addWidget(self.test_button)
        self.connect_button = QPushButton("Set up Space")
        self.connect_button.setDefault(True)
        self.connect_button.clicked.connect(self._start)
        buttons.addWidget(self.connect_button)
        layout.addLayout(buttons)
        self.status_changed.connect(self.status.setText)
        self.connection_tested.connect(self._test_complete)
        self.finished_setup.connect(self._complete)
        self.setup_failed.connect(self._failed)
        self.finished.connect(lambda _result: self._cancel.set())

    def _start(self):
        if self._running:
            return
        self.setup_link.hide()
        token = self.token.text().strip() or self._saved
        if not token or not re.fullmatch(r"hf_[A-Za-z0-9]{10,500}", token):
            self.status.setText("Paste a valid Hugging Face access token to continue.")
            return
        name = self.space.text().strip()
        new_hardware = self.hardware.currentData()
        self._cancel.clear()
        self._running = True
        self._set_fields_enabled(False)
        self.skip.setText("Continue locally")

        def work():
            try:
                owner, repo = hf_setup.provision(token, name, self._cancel, self.status_changed.emit,
                                                 new_hardware=new_hardware)
                if not self._cancel.is_set():
                    self.finished_setup.emit(owner, repo, token)
            except hf_setup.SetupError as error:
                if not self._cancel.is_set():
                    self.setup_failed.emit(str(error), error.link)
            except Exception:
                if not self._cancel.is_set():
                    self.setup_failed.emit("Setup could not finish. Check your connection and try again.", "")

        threading.Thread(target=work, name="hugging-face-setup", daemon=True).start()

    def _test_connection(self):
        if self._running:
            return
        self.setup_link.hide()
        token = self.token.text().strip() or self._saved
        if not token or not re.fullmatch(r"hf_[A-Za-z0-9]{10,500}", token):
            self.status.setText("Paste a valid Hugging Face access token to test the connection.")
            return
        name = self.space.text().strip()
        self._cancel.clear()
        self._running = True
        self._set_fields_enabled(False)
        self.skip.setText("Cancel test")

        def work():
            try:
                owner, repo, stage, hardware = hf_setup.check_connection(
                    token, name, self._cancel, self.status_changed.emit,
                )
                if self._cancel.is_set():
                    return
                if stage == "NOT_FOUND":
                    message = f"Hub connection succeeded as {owner}, but {repo} was not found."
                elif stage == "NOT_PRIVATE":
                    message = f"Hub connection succeeded, but {repo} is not private."
                elif stage == "NOT_GRADIO":
                    message = f"Hub connection succeeded, but {repo} is not a Gradio Space."
                else:
                    message = f"Hugging Face connection succeeded: {repo} is {stage} on {hardware or 'unknown hardware'}."
                self.connection_tested.emit(message)
            except hf_setup.SetupError as error:
                if not self._cancel.is_set():
                    self.setup_failed.emit(str(error), error.link)
            except Exception:
                if not self._cancel.is_set():
                    self.setup_failed.emit("Connection test failed. Check your network and token, then try again.", "")

        threading.Thread(target=work, name="hugging-face-connection-test", daemon=True).start()

    def _set_fields_enabled(self, enabled):
        for widget in (self.token, self.space, self.hardware, self.test_button,
                       self.connect_button, self.disconnect_button):
            widget.setEnabled(enabled)

    def _test_complete(self, message):
        if self._cancel.is_set():
            return
        self._running = False
        self._set_fields_enabled(True)
        self.skip.setText("Skip for now")
        self.status.setText(message)

    def _complete(self, owner, repo, token):
        if self._cancel.is_set():
            return
        try:
            hf_credentials.save_token(token, owner)
            hf_setup.save_state(repo=repo, pending=None)
        except OSError:
            self._failed("Could not save the connection. Check Windows Credential Manager and retry.")
            return
        self.connected = True
        self.token.clear()
        self._saved = None
        self.accept()

    def _failed(self, message, link=""):
        self._running = False
        self._set_fields_enabled(True)
        self.skip.setText("Skip for now")
        self.status.setText(message)
        if link:
            label = {
                hf_setup.TOKEN_SETTINGS: "Open token settings",
                hf_setup.ZEROGPU_ELIGIBILITY: "Check ZeroGPU eligibility",
                hf_setup.BILLING_SETTINGS: "Open billing settings",
            }.get(link, "Open Space settings")
            self.setup_link.setText(f'<a href="{escape(link)}">{label}</a>')
        self.setup_link.setVisible(bool(link))

    def _disconnect(self):
        try:
            hf_setup.save_state(repo=None, pending=None)
            hf_credentials.forget_token()
        except OSError:
            self.status.setText("Could not disconnect the saved credential.")
            return
        self.disconnected = True
        self.accept()

    def reject(self):
        self._cancel.set()
        self.token.clear()
        self._saved = None
        super().reject()
