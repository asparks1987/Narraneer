"""Editable boundary review for automatic transcript splitting."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)


class AutoSplitReviewDialog(QDialog):
    """Let the author remove passages and adjust their character boundaries."""

    def __init__(self, text: str, triples: list[tuple[int, int, str]], characters: dict[str, str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review auto-split")
        self.resize(820, 420)
        self._text = text
        self._character_names = characters

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Review the proposed passages before applying them. Uncheck a row to leave it unassigned; "
            "Start and End are editable transcript offsets."
        ))
        self.table = QTableWidget(len(triples), 5, self)
        self.table.setHorizontalHeaderLabels(("Include", "Start", "End", "Character", "Passage"))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        for row, (start, end, character_id) in enumerate(triples):
            include = QTableWidgetItem()
            include.setFlags(include.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            include.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, 0, include)
            self.table.setItem(row, 1, QTableWidgetItem(str(start)))
            self.table.setItem(row, 2, QTableWidgetItem(str(end)))
            speaker = QTableWidgetItem(characters.get(character_id, character_id))
            speaker.setData(Qt.ItemDataRole.UserRole, character_id)
            speaker.setFlags(speaker.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 3, speaker)
            passage = QTableWidgetItem(text[start:end].replace("\n", " ").strip())
            passage.setFlags(passage.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 4, passage)
        self.table.itemChanged.connect(self._refresh_passage)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _refresh_passage(self, item):
        if item.column() not in (1, 2):
            return
        row = item.row()
        try:
            start = int(self.table.item(row, 1).text())
            end = int(self.table.item(row, 2).text())
        except (AttributeError, TypeError, ValueError):
            return
        self.table.item(row, 4).setText(self._text[max(0, start):max(0, end)].replace("\n", " ").strip())

    def selected_triples(self) -> list[tuple[int, int, str]]:
        """Return checked, valid, non-overlapping edited ranges."""
        result = []
        text_length = len(self._text)
        for row in range(self.table.rowCount()):
            include = self.table.item(row, 0)
            if include is None or include.checkState() != Qt.CheckState.Checked:
                continue
            try:
                start = max(0, min(text_length, int(self.table.item(row, 1).text())))
                end = max(0, min(text_length, int(self.table.item(row, 2).text())))
            except (AttributeError, TypeError, ValueError):
                continue
            if end <= start or not self._text[start:end].strip():
                continue
            character_id = self.table.item(row, 3).data(Qt.ItemDataRole.UserRole)
            result.append((start, end, character_id))
        result.sort(key=lambda triple: (triple[0], triple[1]))
        accepted = []
        cursor = -1
        for triple in result:
            if triple[0] >= cursor:
                accepted.append(triple)
                cursor = triple[1]
        return accepted
