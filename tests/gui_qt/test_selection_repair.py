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


def test_mark_stale_targets_the_right_clicked_clip_and_preserves_audio(qt_app, tmp_path):
    from kokoro_hf.daw.dirty import compute_expected_cache_hash
    from kokoro_hf.daw.models import Segment
    from kokoro_hf.daw.serialization import document_from_dict, document_to_dict

    first = _make_clip(qt_app)
    doc = qt_app.document
    second = doc._split_clip_at(first, 19)
    editor = qt_app.editor
    editor.load_text(doc.text)
    audio_path = tmp_path / "original.wav"
    audio_path.touch()
    text = doc.clip_text(second)
    key = compute_expected_cache_hash(text, qt_app._assemble_clip_config(second),
                                      key_fn=doc.segment_key_fn, clip=second)
    second.segments = [Segment(text=text.strip(), audio_path=str(audio_path), cache_key=key)]
    assert not qt_app.clip_is_stale(second)

    menu = editor._build_context_menu(23)
    action = next(a for a in menu.actions() if a.text() == "Mark Stale")
    assert action.isEnabled()
    action.trigger()
    assert not first.extra.get("regeneration_requested")
    assert second.extra["regeneration_requested"]
    assert qt_app.clip_is_stale(second)
    assert second.segments[0].audio_path == str(audio_path)
    assert qt_app._assemble_clip_config(second)["regenerate"]
    reopened = document_from_dict(document_to_dict(doc))
    assert reopened.get_clip(second.id).extra["regeneration_requested"]

    doc.undo_stack.undo()
    assert not qt_app._assemble_clip_config(second).get("regenerate")
    doc.undo_stack.redo()
    qt_app.timeline_dock._apply_results(second, [
        {"text": "Second sentence", "path": "new.wav", "duration": 1.0, "cache_key": "new", "take": 1},
    ], qt_app.level)
    assert not second.extra.get("regeneration_requested")
    assert second.takes[0][0].audio_path == str(audio_path)


def test_mark_stale_marks_all_selected_clips_in_one_undo_step(qt_app):
    first = _make_clip(qt_app)
    doc = qt_app.document
    second = doc._split_clip_at(first, 19)
    editor = qt_app.editor
    editor.load_text(doc.text)
    cursor = editor.textCursor()
    cursor.setPosition(5)
    cursor.setPosition(23, cursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)

    menu = editor._build_context_menu(10)
    next(a for a in menu.actions() if a.text() == "Mark Stale").trigger()
    assert all(clip.extra["regeneration_requested"] for clip in (first, second))
    doc.undo_stack.undo()
    assert all("regeneration_requested" not in clip.extra for clip in (first, second))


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
