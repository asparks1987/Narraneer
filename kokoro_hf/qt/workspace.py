"""Persist the Arrangement dock layout and window geometry."""
from __future__ import annotations

from kokoro_hf.qt import settings as qt_settings

ARRANGEMENT = "Arrangement"


class WorkspaceManager:
    def __init__(self, window, settings: dict):
        self._window = window
        self._settings = settings
        self.restored = False
        self._legacy_geometry = settings.pop("geometry", None)
        settings.pop("dock_state", None)
        previous = settings.pop("active_workspace", None)
        self._layouts = settings.setdefault("workspaces", {})
        if not isinstance(self._layouts, dict):
            self._layouts = settings["workspaces"] = {}
        legacy = self._layouts.get(previous) if isinstance(previous, str) else None
        if not self._legacy_geometry and isinstance(legacy, dict):
            self._legacy_geometry = legacy.get("geometry")

    def restore_on_launch(self) -> None:
        entry = self._layouts.get(ARRANGEMENT, {})
        if not isinstance(entry, dict):
            entry = {}
        geometry = entry.get("geometry") or self._legacy_geometry
        if geometry:
            try:
                self._window.restoreGeometry(qt_settings.decode_bytes(geometry))
            except (ValueError, TypeError):
                pass
        if entry.get("state"):
            try:
                self.restored = self._window.restoreState(qt_settings.decode_bytes(entry["state"]))
            except (ValueError, TypeError):
                pass

    def reset(self) -> None:
        self._layouts.pop(ARRANGEMENT, None)
        self._settings["voices_panel_visible"] = True
        self._window.arrange_docks_default()

    def capture(self) -> None:
        voices = self._window.mixing_dock or self._window.voice_clone_dock
        if voices is not None:
            self._settings["voices_panel_visible"] = not voices.isHidden()
        self._layouts[ARRANGEMENT] = {
            "state": qt_settings.encode_bytes(self._window.saveState()),
            "geometry": qt_settings.encode_bytes(self._window.saveGeometry()),
        }
