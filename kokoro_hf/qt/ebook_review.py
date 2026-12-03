"""Chapter selection dialog for EPUB/PDF imports."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QVBoxLayout,
)

from kokoro_hf.engine.text_extraction import suggest_include_section
from kokoro_hf.engine.manuscript_cleanup import cleanup_count, cleanup_sections


class EbookReviewDialog(QDialog):
    def __init__(self, sections, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review book chapters")
        self.resize(720, 480)
        self.sections = list(sections)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Choose the chapters to import. Navigation, previews, and common front/back matter are "
            "suggested off; you can change any choice."
        ))
        self.list = QListWidget()
        for title, text in self.sections:
            item = QListWidgetItem(f"{title}  ·  {len(text):,} characters")
            item.setData(Qt.ItemDataRole.UserRole, (title, text))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if suggest_include_section(title, text)
                               else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        layout.addWidget(self.list, 1)
        actions = QHBoxLayout()
        select_all = QPushButton("Select all")
        select_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        select_none = QPushButton("Select none")
        select_none.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        actions.addWidget(select_all)
        actions.addWidget(select_none)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.list.itemChanged.connect(lambda _item: self._update_status())
        self.cleanup_hyphen = QCheckBox("Join hyphenated line breaks")
        self.cleanup_wraps = QCheckBox("Repair wrapped lines within paragraphs")
        self.cleanup_repeated = QCheckBox("Remove repeated short headers and footers")
        self.cleanup_wraps.setChecked(True)
        cleanup_box = QVBoxLayout()
        cleanup_box.addWidget(QLabel("Manuscript cleanup preview (applies only to selected chapters):"))
        cleanup_box.addWidget(self.cleanup_hyphen)
        cleanup_box.addWidget(self.cleanup_wraps)
        cleanup_box.addWidget(self.cleanup_repeated)
        layout.addLayout(cleanup_box)
        for checkbox in (self.cleanup_hyphen, self.cleanup_wraps, self.cleanup_repeated):
            checkbox.toggled.connect(self._update_status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import selected chapters")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update_status()

    def _set_all(self, state):
        self.list.blockSignals(True)
        for index in range(self.list.count()):
            self.list.item(index).setCheckState(state)
        self.list.blockSignals(False)
        self._update_status()

    def _update_status(self):
        selected = self._selected_raw_sections()
        options = self._cleanup_options()
        count = cleanup_count(selected, **options) if selected else 0
        suffix = f" · {count} suggested cleanup edit(s)" if count else ""
        self.status.setText(f"{len(selected)} of {self.list.count()} chapters selected{suffix}")

    def _cleanup_options(self):
        return {
            "hyphenation": self.cleanup_hyphen.isChecked(),
            "line_wraps": self.cleanup_wraps.isChecked(),
            "repeated_lines": self.cleanup_repeated.isChecked(),
        }

    def _selected_raw_sections(self):
        return [self.list.item(index).data(Qt.ItemDataRole.UserRole)
                for index in range(self.list.count())
                if self.list.item(index).checkState() == Qt.CheckState.Checked]

    def selected_sections(self):
        sections = self._selected_raw_sections()
        return cleanup_sections(sections, **self._cleanup_options())

    def _accept(self):
        if not self.selected_sections():
            self.status.setText("Select at least one chapter to import.")
            return
        self.accept()
