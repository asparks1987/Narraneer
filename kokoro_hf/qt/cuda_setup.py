"""Optional NVIDIA installation for the per-user Windows runtime."""

import sys
from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout,
)


CUDA_TERMS = "https://docs.nvidia.com/cuda/archive/12.8.0/pdf/EULA.pdf"
CUDNN_TERMS = "https://docs.nvidia.com/deeplearning/cudnn/latest/sla/index.html"


class CudaSetupDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Narraneer NVIDIA GPU setup")
        self.resize(520, 200)
        layout = QVBoxLayout(self)
        self.message = QLabel(
            "Install GPU acceleration for local rendering on a compatible NVIDIA GPU. "
            "This downloads the CUDA-enabled PyTorch runtime from PyTorch and verifies it on this PC.<br><br>"
            f'Review the <a href="{CUDA_TERMS}">CUDA Toolkit agreement</a> and '
            f'<a href="{CUDNN_TERMS}">cuDNN agreement</a> before accepting. '
            "Skip this step to continue using the CPU or a Hugging Face Space."
        )
        self.message.setOpenExternalLinks(True)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.hide()
        layout.addWidget(self.log)
        self.buttons = QDialogButtonBox()
        self.install = QPushButton("Accept and install")
        self.buttons.addButton(self.install, QDialogButtonBox.ButtonRole.ActionRole)
        self.skip = self.buttons.addButton("Skip", QDialogButtonBox.ButtonRole.RejectRole)
        self.skip.setDefault(True)
        layout.addWidget(self.buttons)
        self.buttons.rejected.connect(self.reject)
        self.install.clicked.connect(self._install)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)

    def _install(self):
        script = Path(__file__).resolve().parents[2] / "scripts" / "install_cuda.py"
        python = Path(sys.executable).with_name("python.exe")
        self.message.setText("Downloading and testing the NVIDIA runtime. This may take several minutes.")
        self.log.clear()
        self.log.show()
        self.install.setEnabled(False)
        self.skip.setEnabled(False)
        self.process.start(str(python), ["-E", "-s", "-u", "-B", str(script), "--accept-nvidia-terms"])

    def _read_output(self):
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if output.strip():
            self.log.appendPlainText(output.rstrip())

    def _finished(self, code, status):
        self._read_output()
        if code == 0 and status == QProcess.ExitStatus.NormalExit:
            self.accept()
        else:
            self._failed("GPU setup did not finish. Check the NVIDIA driver and connection, then retry or skip.")

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._failed("The GPU installer could not start. You can retry or skip.")

    def _failed(self, message):
        self.message.setText(message)
        self.install.setEnabled(True)
        self.skip.setEnabled(True)

    def reject(self):
        if self.process.state() == QProcess.ProcessState.NotRunning:
            super().reject()
