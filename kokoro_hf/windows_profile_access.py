"""Repair access to the installed app's own Windows profile directories."""

import csv
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import stat
import subprocess


_DIRECTORIES = (
    ".", "presets", "presets/fx", "characters", "cache", "cache/projects",
    "custom_voices", "custom_voices/audio8_refs", "huggingface",
)
_DIRECTORY_ACCESS = 0x01 | 0x02 | 0x04 | 0x20  # List, add files/directories, and traverse.
_BACKUP_SEMANTICS = 0x02000000  # Required to open a directory handle.
_OPEN_REPARSE_POINT = 0x00200000
_INVALID_HANDLE = ctypes.c_void_p(-1).value


def _real_directory(path):
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISDIR(info.st_mode) and not (
        info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _managed_directory(profile, path):
    current = profile
    if not _real_directory(current):
        return False
    for part in path.relative_to(profile).parts:
        current /= part
        if not _real_directory(current):
            return False
    return True


def _can_use_directory(path):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateFileW(str(path), _DIRECTORY_ACCESS, 7, None, 3,
                                _BACKUP_SEMANTICS | _OPEN_REPARSE_POINT, None)
    if handle == _INVALID_HANDLE:
        error = ctypes.get_last_error()
        if error == 5:
            return False
        raise ctypes.WinError(error)
    kernel.CloseHandle(handle)
    return True


def _run_windows_tool(name, *args):
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name
    return subprocess.run(
        (str(exe), *args), capture_output=True, text=True, errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=5, check=True,
    ).stdout


def _current_user_sid():
    rows = csv.reader(_run_windows_tool("whoami.exe", "/user", "/fo", "csv", "/nh").splitlines())
    for row in rows:
        if len(row) == 2 and re.fullmatch(r"S-1-(?:\d+-)*\d+", row[1]):
            return row[1]
    raise OSError("Could not identify the current Windows account.")


def repair_profile_access(profile):
    """Grant the current user Modify on managed directories that deny access.

    Check the actual filesystem rights first. Leave missing folders for the
    app to create, skip linked directories, and leave ownership, other users'
    grants, and descendant ACLs alone. Return paths that Windows still blocks.
    """
    blocked = []
    sid = None
    for relative in _DIRECTORIES:
        path = profile / relative
        try:
            if not _managed_directory(profile, path) or _can_use_directory(path):
                continue
            sid = sid or _current_user_sid()
            _run_windows_tool("icacls.exe", str(path), "/grant", f"*{sid}:(M)", "/L", "/Q")
            if _can_use_directory(path):
                continue
        except (OSError, subprocess.SubprocessError):
            pass
        blocked.append(path)
    return blocked
