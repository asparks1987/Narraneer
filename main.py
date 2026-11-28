"""Entry point for the PySide6 (Qt) frontend - the sole GUI frontend since the
Tk frontend (gui.py) was retired (see PLAN_qt_and_engine_abstraction.md,
workstream 3a). PySide6 is a regular dependency in `requirements.txt`.
"""
import sys


def main():
    args = sys.argv[1:]
    if "--self-test" in args:
        from kokoro_hf.installer_support import smoke_test

        return smoke_test()

    installed = "--installed" in args
    if installed:
        from kokoro_hf.installer_support import prepare_installed_profile

        prepare_installed_profile()

    from PySide6.QtWidgets import QApplication
    from kokoro_hf import APP_NAME
    from kokoro_hf.qt import settings
    from kokoro_hf.qt.app import QtTTSApp

    app = QApplication([sys.argv[0], *(arg for arg in args if arg != "--installed")])
    app.setApplicationName(APP_NAME)
    if installed:
        config = settings.load_settings("config_qt.json")
        if not config.get("hf_setup_prompted"):
            from kokoro_hf.qt.hf_setup_dialog import HuggingFaceSetupDialog

            dialog = HuggingFaceSetupDialog()
            dialog.exec()
            config["hf_setup_prompted"] = True
            if dialog.connected:
                config["default_engine"] = "audio8"
                route = config.setdefault("engines", {}).setdefault("audio8", {})
                route.update(render_location="zerogpu", space_batch_size=16)
            settings.save_settings("config_qt.json", config)
    window = QtTTSApp()
    window.show()
    window.show_welcome_if_enabled()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
