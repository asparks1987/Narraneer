"""Render the Qt shell to a PNG without a display or a model.

    python scripts/render_screenshot.py out.png [--theme dark]
                                                 [--size 1600x1000] [--subproject] [--details]

Builds a `QtTTSApp` against `tests.conftest.StubEngine` (no Kokoro, no
eSpeak, no audio device) in a temp working directory, loads a small sample
project with three characters, adds synthetic waveforms to its clips, and grabs
the window. `--subproject` turns the last line into a subproject (phase 4),
so the transcript shows its placeholder line and the timeline its block and
breadcrumb. `--details` turns on Options > Transcript details with a small
segment target and a lexicon rule, so the transcript shows segment shading,
bars, an overline, gap labels, the gutter's clip info and the caret strip.
Used to compare each step of Claude/PLAN_ui_shell_redesign.md
against the wireframe, and to refresh the README/docs screenshots.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

# Original sample manuscript for public screenshots.
SAMPLE_LINES = (
    ("Narrator", "The Lantern Atlas"),
    ("Narrator", "At low tide, the harbor keeper found a brass key tucked beneath the lighthouse door."),
    ("Mira", "Look at the teeth. They're cut like islands."),
    ("Narrator", "Mira turned the key over. A tiny compass rose caught the last of the light."),
    ("Kit", "Then we'd better find the lock before the tide comes in."),
    ("Narrator", "Out beyond the breakwater, a lamp blinked twice and went dark."),
)
SAMPLE_TEXT = "\n".join(line for _, line in SAMPLE_LINES)


def _write_tone(path: str, seconds: float, freq: float, rate: int = 24000) -> None:
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    rng = np.random.default_rng(int(seconds * 1000 + freq))
    env = np.zeros_like(t)
    center = 0.11
    while center < seconds - 0.1:
        width = rng.uniform(0.025, 0.075)
        env += rng.uniform(0.08, 0.6) * np.exp(-0.5 * ((t - center) / width) ** 2)
        center += rng.uniform(0.11, 0.31)
    data = (np.sin(2 * np.pi * freq * t) * env).astype(np.float32)
    sf.write(path, data, rate)


def build_app(workdir: str, theme_name: str, subproject: bool = False, details: bool = False):
    from tests.conftest import StubEngine  # noqa: E402

    import kokoro_engine
    import kokoro_hf.qt.app as qt_app_module  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402

    from kokoro_hf.daw.dirty import (  # noqa: E402
        build_segments_from_results, compute_expected_cache_hash, predict_segment_texts, spoken_text,
    )
    from kokoro_hf.daw.models import DEFAULT_HIGHLIGHT_PALETTE, Character, Track  # noqa: E402

    os.chdir(workdir)
    qt_app_module.CONFIG_FILE = os.path.join(workdir, "config_qt.json")
    qt_app_module.PRESETS_DIR = os.path.join(workdir, "presets")
    qt_app_module.FX_PRESETS_DIR = os.path.join(workdir, "presets", "fx")
    qt_app_module.DOCUMENT_FILE = os.path.join(workdir, "document.json")
    kokoro_engine.KokoroEngine = StubEngine
    # The video dock stays a stub: no QtMultimedia in a headless run.
    from kokoro_hf.qt.docks import video_dock  # noqa: E402

    video_dock.PLAYER_ENABLED = False

    qapp = QApplication.instance() or QApplication(sys.argv)
    from kokoro_hf.qt import settings as qt_settings  # noqa: E402

    settings = qt_settings.load_settings(qt_app_module.CONFIG_FILE)
    settings["theme"] = theme_name
    if details:
        settings["transcript_details"] = True
        settings["segment_target_words"] = 6
        settings["lexicon"] = {"Mira": "Meera"}
    settings["default_engine"] = "audio8"
    qt_settings.save_settings(qt_app_module.CONFIG_FILE, settings)

    app = qt_app_module.QtTTSApp()
    doc = app.document
    doc.characters = [
        Character.from_preset_dict(name, {"voice": ""}, highlight_color=color, backend_id="audio8")
        for name, color in zip(("Narrator", "Mira", "Kit"),
                               (DEFAULT_HIGHLIGHT_PALETTE[1], DEFAULT_HIGHLIGHT_PALETTE[0],
                                DEFAULT_HIGHLIGHT_PALETTE[2]))
    ]
    doc.tracks = [Track(name=c.name, character_id=c.id, order_index=i) for i, c in enumerate(doc.characters)]
    app.editor.load_text(SAMPLE_TEXT)
    doc.set_plain_text(SAMPLE_TEXT)
    characters = {character.name: character for character in doc.characters}
    clips = []
    pos = 0
    for name, line in SAMPLE_LINES:
        clips.append(doc.assign_character_to_range(pos, pos + len(line), characters[name].id))
        pos += len(line) + 1

    audio_dir = os.path.join(workdir, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    for clip, seconds in zip(clips, (2.1, 6.1, 3.5, 5.7, 4.1, 5.4)):
        text = doc.clip_text(clip)
        config = app._assemble_clip_config(clip)
        expected = compute_expected_cache_hash(text, config, key_fn=doc.segment_key_fn, clip=clip)
        # One file per segment, so the clip is clean at any segment target.
        pieces = predict_segment_texts(spoken_text(text, config), config)
        results = []
        for i, piece in enumerate(pieces):
            path = os.path.join(audio_dir, f"{clip.id}_{i}.wav")
            piece_s = seconds * len(piece) / max(1, sum(len(p) for p in pieces))
            _write_tone(path, piece_s, 220.0)
            results.append({"text": piece, "path": path, "duration": piece_s})
        clip.segments = build_segments_from_results(expected, results)
        clip.status = "generated"
    if subproject:
        start, end = doc.clip_extent(clips[-1].id)
        app.new_subproject(start, end, title="Chapter 2")
        app.editor.load_text(doc.text)

    app.editor.rehighlight()
    app.transcript_dock.refresh_character_choices()
    app.refresh_timeline()
    app._rebuild_transport_schedule()
    app.transport.seek(4.2)
    app._on_transport_position(4.2)
    return qapp, app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--theme", default="light", choices=("light", "dark", "studio"))
    parser.add_argument("--size", default="1600x1000")
    parser.add_argument("--subproject", action="store_true", help="show a subproject line, block and breadcrumb")
    parser.add_argument("--details", action="store_true", help="turn on Options > Transcript details")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))

    out = os.path.abspath(args.out)
    workdir = tempfile.mkdtemp(prefix="kokorohf_shot_")
    qapp, app = build_app(workdir, args.theme, args.subproject, args.details)
    app.resize(width, height)
    app.show()
    for _ in range(3):  # let the deferred showEvent proportion pass run
        qapp.processEvents()
    app.settings_dock.raise_()
    app.timeline_dock.timeline_view.set_playhead(4.2)
    qapp.processEvents()
    app.grab().save(out)
    print(out)
    # The sample project is Untitled and edited: closing would ask Save /
    # Discard / Cancel (grill TB12), which a headless run can't answer.
    app._ask_close_choice = lambda: "discard"
    app.close()


if __name__ == "__main__":
    main()
