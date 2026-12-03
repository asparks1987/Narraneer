from PySide6.QtCore import Qt


def _make_clip(qt_app):
    qt_app.document.text = "The first sentence. The second sentence."
    character = qt_app.document.characters[0]
    return qt_app.document.assign_character_to_range(0, len(qt_app.document.text), character.id)


def test_transcript_context_menu_offers_selection_repair(qt_app):
    _make_clip(qt_app)
    editor = qt_app.editor
    editor.load_text(qt_app.document.text)
    cursor = editor.textCursor()
    cursor.setPosition(4)
    cursor.setPosition(18, cursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)
    action = next(a for a in editor._build_context_menu().actions() if a.text() == "Regenerate selection…")
    assert action.isEnabled()


def test_apply_selection_repair_splits_and_dispatches_only_middle_clip(qt_app, monkeypatch):
    clip = _make_clip(qt_app)
    calls = []
    monkeypatch.setattr(qt_app.timeline_dock, "on_generate_clip_requested",
                        lambda clip_id, **_kwargs: calls.append(clip_id))
    assert qt_app.apply_selection_repair(4, 18)
    target = qt_app.document.clip_covering(4)
    assert target is not None and target.id in calls
    assert target.id != clip.id
    assert len(qt_app.document.clips) == 3
