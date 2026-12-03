"""Small, explicit audition/apply dialog for transcript selection repairs."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout


class SelectionRepairDialog(QDialog):
    """Preview a selected replacement before splitting and regenerating it."""

    def __init__(self, text: str, preview: Callable[[], None], apply: Callable[[], None], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Regenerate selection")
        self.resize(520, 180)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Only the selected passage will be split into its own clip. "
            "Preview it first; Apply keeps the surrounding clips and regenerates this passage."
        ))
        passage = QLabel(text.replace("\u2029", " "))
        passage.setWordWrap(True)
        passage.setProperty("muted", True)
        layout.addWidget(passage)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        preview_button = buttons.addButton("Preview selection", QDialogButtonBox.ButtonRole.ActionRole)
        apply_button = buttons.addButton("Apply and regenerate", QDialogButtonBox.ButtonRole.AcceptRole)
        preview_button.clicked.connect(preview)
        apply_button.clicked.connect(lambda: (apply(), self.accept()))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
