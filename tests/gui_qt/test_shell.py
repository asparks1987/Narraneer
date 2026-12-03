"""Tests for the reshaped shell (Claude/PLAN_ui_shell_redesign.md section
1): menu bar, 2x2 dock grid, Transport dock, workspaces, theme, Options."""
import sys

import pytest
from PySide6.QtCore import Qt

from kokoro_hf.engines import audio8_tts
from kokoro_hf.qt import theme
from kokoro_hf.qt.workspace import ARRANGEMENT, WorkspaceManager


def _menu_titles(app):
    return [a.text().replace("&", "") for a in app.menuBar().actions()]


def _action_texts(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def test_menu_bar_has_the_four_menus(qt_app):
    assert _menu_titles(qt_app) == ["File", "Edit", "Options", "Workspace"]


def test_file_menu_actions(qt_app):
    texts = _action_texts(qt_app.file_menu)
    assert texts == ["New", "New Audiobook…", "New Subproject", "Add Subproject...", "Open...", "Recent", "Welcome...", "Save", "Save As...", "Import Text...",
                     "Import Subtitles...", "Import Audio...", "Import Source Track...", "Load Video...", "Export...",
                     "Quit"]
    assert qt_app.import_audio_action.isEnabled() is True
    assert "music bed" in qt_app.import_audio_action.toolTip()


def test_edit_menu_actions(qt_app):
    assert _action_texts(qt_app.edit_menu) == ["Undo", "Redo", "Cut", "Copy", "Paste", "Characters...",
                                               "Create checkpoint...", "Restore checkpoint..."]


def test_options_menu_holds_settings_device_theme_and_toggles(qt_app):
    # No Engine menu: each character picks its engine (grill V3).
    texts = _action_texts(qt_app.options_menu)
    assert texts[:4] == ["Settings...", "Hugging Face Space…", "Device", "Theme"]
    assert "Copy carries character/FX" in texts
    assert "Paste splits character/FX" in texts
    assert any(t.startswith("JIT streaming") for t in texts)
    assert set(qt_app.device_actions) == {"auto", "cpu", "cuda"}
    assert set(qt_app.theme_actions) == {"light", "dark", "studio"}


def test_audio8_first_load_shows_indeterminate_progress(qt_app):
    bar = qt_app.transport_dock.progress_bar
    qt_app.on_engine_status("Audio8: downloading model files if needed…", False)
    assert bar.minimum() == bar.maximum() == 0
    assert "downloading" in qt_app.transport_dock.status_text()
    assert qt_app._audio8_loading_dialog.isVisible()
    qt_app.on_engine_status("Audio8: loading model and codec…", False)
    assert bar.maximum() == 0
    qt_app.on_engine_status("Audio8: model ready. Generating audio…", False)
    assert bar.maximum() == 100
    assert not qt_app._audio8_loading_dialog.isVisible()
    qt_app.on_engine_status("Audio8: downloading model files if needed…", False)
    qt_app.on_engine_status("Audio8: model setup failed", True)
    assert bar.maximum() == 100


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU setup")
def test_development_launcher_exposes_nvidia_setup(request, monkeypatch, tmp_path):
    from kokoro_hf.qt.app import QtTTSApp
    from kokoro_hf.qt.cuda_setup import CudaSetupDialog

    monkeypatch.setenv("NARRANEER_DEV_RUNTIME", str(tmp_path / "venv"))
    monkeypatch.setattr(QtTTSApp, "_cuda_available", staticmethod(lambda: False))
    opened = []
    monkeypatch.setattr(CudaSetupDialog, "exec", lambda dialog: opened.append(dialog.parent()))
    app = request.getfixturevalue("qt_app")

    action = next(action for action in app.options_menu.actions() if action.text() == "Set up NVIDIA GPU…")
    action.trigger()

    assert opened == [app]
    assert not app.device_actions["cuda"].isEnabled()


def test_no_toolbar_and_hidden_central_widget(qt_app):
    from PySide6.QtWidgets import QToolBar

    assert qt_app.findChildren(QToolBar) == []
    central = qt_app.centralWidget()
    assert central.isHidden()
    # Not fixed to 0x0: a fixed central widget caps the height of the row it
    # sits in, and the timeline could never be dragged taller.
    assert central.maximumHeight() > 0


def test_timeline_row_can_be_made_taller(qt_app, qtbot):
    qt_app.resize(1600, 1000)
    qt_app.show()
    qtbot.waitExposed(qt_app)
    qtbot.wait(50)  # let the first-show default-proportions pass run
    before = qt_app.timeline_dock.height()
    qt_app.resizeDocks([qt_app.transcript_dock, qt_app.timeline_dock], [300, 650], Qt.Orientation.Vertical)
    qtbot.wait(20)
    assert qt_app.timeline_dock.height() > before + 100


# A tab group takes the largest minimum of its tabs, hidden ones included,
# so one tall dock sets how short its whole column can get and with it how
# tall the timeline can be dragged. 200 px leaves the timeline most of a
# 1000 px window under any arrangement of the top row.
MAX_DOCK_MIN_HEIGHT_PX = 200


def _tall_docks(app):
    return {d.objectName(): d.minimumSizeHint().height() for d in app._all_docks()
            if d.minimumSizeHint().height() > MAX_DOCK_MIN_HEIGHT_PX}


def test_no_dock_needs_more_height_than_the_timeline_can_spare(qt_app, monkeypatch):
    assert qt_app.mixing_dock is not None
    assert _tall_docks(qt_app) == {}

    monkeypatch.setattr(audio8_tts, "_get_model", lambda: (object(), object()))
    assert qt_app.set_character_engine(qt_app.document.characters[0], "audio8")
    assert qt_app.voice_clone_dock is not None
    assert _tall_docks(qt_app) == {}


def test_timeline_can_take_most_of_the_window(qt_app, qtbot):
    qt_app.resize(1600, 1000)
    qt_app.show()
    qtbot.waitExposed(qt_app)
    qtbot.wait(50)
    for _ in range(3):
        qt_app.resizeDocks([qt_app.transcript_dock, qt_app.timeline_dock], [100, 900], Qt.Orientation.Vertical)
        qt_app.resizeDocks([qt_app.settings_dock, qt_app.timeline_dock], [100, 900], Qt.Orientation.Vertical)
        qtbot.wait(20)
    assert qt_app.timeline_dock.height() >= 600


def test_all_panels_are_docks_in_the_grid(qt_app):
    top, bottom = Qt.DockWidgetArea.TopDockWidgetArea, Qt.DockWidgetArea.LeftDockWidgetArea
    for dock in (qt_app.transcript_dock, qt_app.settings_dock, qt_app.fx_dock, qt_app.lexicon_dock):
        assert not dock.isFloating()
        assert qt_app.dockWidgetArea(dock) == bottom
    for dock in (qt_app.timeline_dock, qt_app.transport_dock):
        assert not dock.isFloating()
        assert qt_app.dockWidgetArea(dock) == top
    tabbed = qt_app.tabifiedDockWidgets(qt_app.settings_dock)
    assert qt_app.fx_dock in tabbed and qt_app.lexicon_dock in tabbed
    assert qt_app.mixing_dock in tabbed  # Kokoro -> Mixing behind the "Voices" tab
    assert qt_app.mixing_dock.windowTitle() == "Voices"
    assert qt_app.mixing_dock.objectName() == "dock_voices"


def test_voices_tab_keeps_its_title_across_engines(qt_app):
    character = qt_app.document.characters[0]
    assert qt_app.set_character_engine(character, "dummy")
    # Dummy has no voice editor: the tab stays on the last one (grill EN3),
    # so its Engine combo stays reachable.
    assert qt_app.voices_engine_id == "kokoro" and qt_app.mixing_dock is not None
    qt_app.set_voices_engine("audio8")
    assert qt_app.mixing_dock is None
    assert qt_app.voice_clone_dock.windowTitle() == "Voices"
    assert qt_app.set_character_engine(character, "kokoro")
    assert qt_app.mixing_dock.windowTitle() == "Voices"
    assert qt_app.mixing_dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


def test_a_saved_voices_layout_restores_whichever_editor_is_shown(qt_app):
    qt_app.save_settings()  # captures the layout with the Mixing editor in it
    qt_app.set_voices_engine("audio8")

    qt_app.workspaces.restore_on_launch()

    dock = qt_app.voice_clone_dock
    assert dock.objectName() == "dock_voices"
    assert not dock.isFloating()
    assert dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


# -- transport dock -----------------------------------------------------------


def test_transport_dock_carries_generate_menu_and_status(qt_app):
    dock = qt_app.transport_dock
    assert [a.text() for a in dock.generate_menu.actions() if not a.isSeparator()] == [
        "Generate dirty clips", "Auto-split then generate", "Review auto-split…",
        "Split by paragraph", "Split by sentence",
    ]
    dock.set_status("Hello", "error")
    assert dock.status_text() == "Hello"
    assert "#ff5555" in dock.progress_bar.styleSheet()
    dock.set_progress(42, "clip 3/5", elapsed=61, eta="00:10")
    assert dock.progress_bar.value() == 42
    assert "clip 3/5" in dock.progress_bar.format()
    assert "01:01" in dock.progress_bar.format()


def test_busy_state_disables_generate_and_enables_cancel(qt_app):
    qt_app.set_ui_state(True)
    assert qt_app.is_busy()
    assert not qt_app.transport_dock.generate_btn.isEnabled()
    assert qt_app.transport_dock.cancel_btn.isEnabled()
    qt_app.set_ui_state(False)
    assert not qt_app.is_busy()
    assert qt_app.transport_dock.generate_btn.isEnabled()


def test_split_by_paragraph_action_writes_the_setting(qt_app):
    qt_app.transport_dock.split_paragraph_action.setChecked(True)
    assert qt_app.settings["auto_split_by_paragraph"] is True
    qt_app.transport_dock.split_paragraph_action.setChecked(False)
    assert qt_app.settings["auto_split_by_paragraph"] is False


def test_split_by_sentence_action_writes_the_setting(qt_app):
    qt_app.transport_dock.split_sentence_action.setChecked(True)
    assert qt_app.settings["auto_split_by_sentence"] is True
    qt_app.transport_dock.split_sentence_action.setChecked(False)
    assert qt_app.settings["auto_split_by_sentence"] is False


# -- workspaces ----------------------------------------------------------------


def test_workspace_menu_controls_individual_panels(qt_app):
    menu = qt_app.workspace_menu
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == [
        "Transport", "Timeline", "Transcript", "Settings", "Audio FX",
        "Lexicon", "Voices", "Video", "Book", "Reset layout",
    ]
    assert all(action.isChecked() for action in qt_app.workspace_actions.values())

    for name, action in qt_app.workspace_actions.items():
        dock = qt_app._workspace_dock(name)
        action.trigger()
        assert dock.isHidden()
        action.trigger()
        assert not dock.isHidden()


def test_hidden_panels_are_restored_and_reset_shows_every_panel(qt_app):
    qt_app.workspace_actions["Timeline"].trigger()
    qt_app.workspace_actions["Audio FX"].trigger()
    qt_app.save_settings()
    qt_app.timeline_dock.show()
    qt_app.fx_dock.show()

    qt_app.workspaces.restore_on_launch()
    assert qt_app.timeline_dock.isHidden()
    assert qt_app.fx_dock.isHidden()
    qt_app.reset_layout_action.trigger()
    assert all(action.isChecked() for action in qt_app.workspace_actions.values())
    assert not qt_app.timeline_dock.isHidden()
    assert not qt_app.fx_dock.isHidden()


def test_voices_visibility_survives_switching_voice_editors(qt_app):
    qt_app.workspace_actions["Voices"].trigger()
    qt_app.set_voices_engine("audio8")
    assert qt_app.voice_clone_dock.isHidden()
    qt_app.set_voices_engine("kokoro")
    assert qt_app.mixing_dock.isHidden()


def test_legacy_layout_keeps_arrangement_as_startup_default(qt_app):
    settings = {"active_workspace": "Simple", "workspaces": {"Simple": {"state": "AAAA"}}}
    manager = WorkspaceManager(qt_app, settings)
    manager.restore_on_launch()
    assert not manager.restored
    assert not qt_app.timeline_dock.isHidden()
    assert "active_workspace" not in settings
    manager.capture()
    assert settings["workspaces"][ARRANGEMENT]["state"]


# -- theme --------------------------------------------------------------------------


def test_theme_switch_updates_palette_setting_and_signals(qt_app):
    fired = []
    qt_app.themeChanged.connect(lambda: fired.append(True))

    qt_app.set_theme("dark")

    assert qt_app.settings["theme"] == "dark"
    assert theme.current() is theme.DARK
    assert qt_app.theme_actions["dark"].isChecked()
    assert fired == [True]
    qt_app.set_theme("light")
    assert theme.current() is theme.LIGHT


def test_theme_tokens_are_complete_in_both_palettes():
    from dataclasses import fields

    for pal in (theme.LIGHT, theme.DARK):
        for f in fields(theme.Palette):
            value = getattr(pal, f.name)
            assert value, f"{pal.name}.{f.name} is empty"


# -- options ---------------------------------------------------------------------------


def test_device_action_writes_setting_and_reinitializes(qt_app):
    qt_app.engine.init_pipeline_async.reset_mock()
    qt_app.set_device("cpu")
    assert qt_app.settings["device"] == "cpu"
    assert qt_app.device_actions["cpu"].isChecked()
    qt_app.engine.init_pipeline_async.assert_called_with("a", device="cpu")


def test_copy_carries_toggle_controls_the_character_mime_type(qt_app):
    from PySide6.QtGui import QTextCursor

    editor = qt_app.editor
    cursor = editor.textCursor()
    cursor.insertText("hello world")
    alice = qt_app.document.characters[0]
    qt_app.document.assign_character_to_range(0, 5, alice.id)
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)

    assert editor.createMimeDataFromSelection().hasFormat(editor.CHARACTER_ID_MIME_TYPE)
    qt_app.copy_carries_action.setChecked(False)
    assert qt_app.settings["character_fx_copy"] is False
    assert not editor.createMimeDataFromSelection().hasFormat(editor.CHARACTER_ID_MIME_TYPE)


def test_space_shortcuts_toggle_the_transport(qt_app):
    toggles = []
    qt_app.transport.toggle = lambda: toggles.append(True)
    qt_app.space_shortcut.activated.disconnect()
    qt_app.ctrl_space_shortcut.activated.disconnect()
    qt_app.space_shortcut.activated.connect(qt_app.transport.toggle)
    qt_app.ctrl_space_shortcut.activated.connect(qt_app.transport.toggle)
    qt_app.space_shortcut.activated.emit()
    qt_app.ctrl_space_shortcut.activated.emit()
    assert toggles == [True, True]
    assert qt_app.space_shortcut.key().toString() == "Space"
    assert qt_app.ctrl_space_shortcut.key().toString() == "Ctrl+Space"


def test_window_title_names_the_project_and_marks_pending_saves(qt_app):
    assert qt_app.windowTitle() == "Untitled - Narraneer"
    qt_app.schedule_save()
    assert qt_app.windowTitle() == "Untitled* - Narraneer"
    qt_app.save_settings()  # nothing changed: the digest matches, so no star
    assert qt_app.windowTitle() == "Untitled - Narraneer"
    qt_app.document.text = "an edit"
    qt_app.save_settings()
    assert qt_app.windowTitle() == "Untitled* - Narraneer"
