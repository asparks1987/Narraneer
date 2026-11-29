"""Entry point for the PySide6 (Qt) frontend - the sole GUI frontend since the
Tk frontend (gui.py) was retired (see PLAN_qt_and_engine_abstraction.md,
workstream 3a). PySide6 is a regular dependency in `requirements.txt`.
"""
import os
import sys
import traceback


def main():
    # Windows shortcuts use pythonw, which may start without standard streams.
    # Kokoro's logging setup requires a writable stderr when it imports.
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")

    args = sys.argv[1:]
    if "--self-test" in args:
        from kokoro_hf.installer_support import smoke_test

        return smoke_test()

    installed = "--installed" in args
    from PySide6.QtWidgets import QApplication, QMessageBox
    from kokoro_hf import APP_NAME
    from kokoro_hf.qt.startup_splash import StartupSplash

    app = QApplication([sys.argv[0], *(arg for arg in args if arg != "--installed")])
    app.setApplicationName(APP_NAME)
    splash = StartupSplash(APP_NAME)
    splash.advance("Preparing your workspace…")
    splash.present()
    blocked_folders = []
    try:
        if installed:
            from kokoro_hf.installer_support import prepare_installed_profile

            blocked_folders = prepare_installed_profile()

        splash.advance("Loading editor components…")
        from kokoro_hf.qt.app import QtTTSApp

        if installed:
            from kokoro_hf.qt import settings

            config = settings.load_settings("config_qt.json")
            if not config.get("hf_setup_prompted"):
                from kokoro_hf.qt.hf_setup_dialog import HuggingFaceSetupDialog

                splash.hide()
                dialog = HuggingFaceSetupDialog()
                dialog.exec()
                config["hf_setup_prompted"] = True
                if dialog.connected:
                    config["default_engine"] = "audio8"
                    route = config.setdefault("engines", {}).setdefault("audio8", {})
                    route["render_location"] = "space"
                settings.save_settings("config_qt.json", config)
                splash.present()

        window = QtTTSApp(startup_progress=splash.advance)
        window.show()
        splash.advance("Ready")
    except Exception:
        splash.hide()
        traceback.print_exc()
        error = QMessageBox()
        error.setIcon(QMessageBox.Icon.Critical)
        error.setWindowTitle(APP_NAME)
        error.setText(f"{APP_NAME} could not start.")
        error.setDetailedText(traceback.format_exc())
        error.exec()
        return 1
    finally:
        splash.close()
    if blocked_folders:
        notice = QMessageBox(window)
        notice.setIcon(QMessageBox.Icon.Warning)
        notice.setWindowTitle("Folder permissions")
        notice.setText("Windows still blocks access to some KokoroHF profile folders. "
                       "Files in those folders may be unavailable until access is restored.")
        notice.setDetailedText("\n".join(str(path) for path in blocked_folders))
        notice.finished.connect(lambda _result: window.show_welcome_if_enabled())
        notice.open()
    else:
        window.show_welcome_if_enabled()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
