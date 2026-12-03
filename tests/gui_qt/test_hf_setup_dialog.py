import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")


def test_hugging_face_connection_test_is_read_only(qtbot, monkeypatch):
    from kokoro_hf.engines import hf_setup
    from kokoro_hf.qt.hf_setup_dialog import HuggingFaceSetupDialog

    calls = []

    def check(token, name, cancel, status):
        calls.append((token, name, cancel, status))
        return "owner", "owner/renderer", "RUNNING", "l4x1"

    monkeypatch.setattr(hf_setup, "check_connection", check)
    dialog = HuggingFaceSetupDialog()
    qtbot.addWidget(dialog)
    dialog.token.setText("hf_testtoken12345")
    dialog.space.setText("renderer")

    dialog._test_connection()
    qtbot.waitUntil(lambda: not dialog._running, timeout=2000)

    assert "connection succeeded" in dialog.status.text()
    assert "owner/renderer" in dialog.status.text()
    assert calls and calls[0][0] == "hf_testtoken12345"
    assert calls[0][1] == "renderer"
    assert dialog.connect_button.isEnabled()
    assert not dialog.connected
    assert not dialog.disconnected
