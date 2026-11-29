"""Startup feedback that can be shown before importing the editor."""

from PySide6.QtCore import QEventLoop, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QVBoxLayout, QWidget

from kokoro_hf.qt.theme import DARK, FONT_FAMILIES


class StartupSplash(QWidget):
    def __init__(self, app_name: str):
        super().__init__(None, Qt.WindowType.SplashScreen)
        self.setObjectName("startupSplash")
        self.setWindowTitle(f"{app_name} is starting")
        font = self.font()
        font.setFamilies(list(FONT_FAMILIES))
        self.setFont(font)
        self.setStyleSheet(f"""
            #startupSplash {{ background: {DARK.window}; border: 1px solid {DARK.border}; }}
            #startupTitle {{ color: {DARK.text}; font-size: 24pt; font-weight: 600; }}
            #startupStatus {{ color: {DARK.text_muted}; font-size: 10pt; }}
            #startupProgress {{ background: {DARK.panel_alt}; border: 0; border-radius: 3px; }}
            #startupProgress::chunk {{ background: {DARK.accent}; border-radius: 3px; }}
        """)

        title = QLabel(app_name)
        title.setObjectName("startupTitle")
        self.status = QLabel("Starting…")
        self.status.setObjectName("startupStatus")
        self.progress = QProgressBar()
        self.progress.setObjectName("startupProgress")
        self.progress.setAccessibleName("Startup progress")
        self.progress.setRange(0, 6)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 23, 28, 25)
        layout.setSpacing(12)
        layout.addWidget(title)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        self.resize(410, self.sizeHint().height())
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        if screen:
            self.move(screen.availableGeometry().center() - self.rect().center())

    def present(self):
        self.show()
        # Let Qt expose and paint the window before synchronous startup work.
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def advance(self, message: str):
        self.status.setText(message)
        self.progress.setValue(self.progress.value() + 1)
        # Paint the splash without dispatching events into a partially built editor.
        self.status.repaint()
        self.progress.repaint()
