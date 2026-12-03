"""The installed app keeps its Hugging Face token in the Windows user vault."""
import ctypes
import os
import sys
from ctypes import wintypes


TARGET = "Narraneer:HuggingFace"
LEGACY_TARGETS = ("KokoroHF:HuggingFace", "KokoroGUI:HuggingFace")
GENERIC = 1
PERSIST_LOCAL_MACHINE = 2
NOT_FOUND = 1168


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)), ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
    ]


def _api():
    dll = ctypes.WinDLL("advapi32", use_last_error=True)
    dll.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                             ctypes.POINTER(ctypes.POINTER(_Credential))]
    dll.CredReadW.restype = wintypes.BOOL
    dll.CredWriteW.argtypes = [ctypes.POINTER(_Credential), wintypes.DWORD]
    dll.CredWriteW.restype = wintypes.BOOL
    dll.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    dll.CredDeleteW.restype = wintypes.BOOL
    dll.CredFree.argtypes = [ctypes.c_void_p]
    dll.CredFree.restype = None
    return dll


def saved_token():
    if sys.platform != "win32":
        return None
    api = _api()
    for target in (TARGET, *LEGACY_TARGETS):
        token = _read_token(api, target)
        if token:
            return token
    return None


def _read_token(api, target):
    pointer = ctypes.POINTER(_Credential)()
    if not api.CredReadW(target, GENERIC, 0, ctypes.byref(pointer)):
        if ctypes.get_last_error() == NOT_FOUND:
            return None
        raise OSError("Could not read Hugging Face credentials from Windows Credential Manager.")
    try:
        entry = pointer.contents
        return ctypes.string_at(entry.CredentialBlob, entry.CredentialBlobSize).decode("utf-8")
    finally:
        api.CredFree(pointer)


def save_token(token, username):
    value = bytearray(token.encode("utf-8"))
    buffer = (ctypes.c_ubyte * len(value)).from_buffer(value)
    entry = _Credential(Type=GENERIC, TargetName=TARGET, CredentialBlobSize=len(value),
                        CredentialBlob=buffer, Persist=PERSIST_LOCAL_MACHINE, UserName=username)
    try:
        if not _api().CredWriteW(ctypes.byref(entry), 0):
            raise OSError("Windows Credential Manager could not save the Hugging Face token.")
    finally:
        ctypes.memset(buffer, 0, len(value))


def forget_token():
    if sys.platform != "win32":
        return
    api = _api()
    for target in (TARGET, *LEGACY_TARGETS):
        if not api.CredDeleteW(target, GENERIC, 0) and ctypes.get_last_error() != NOT_FOUND:
            raise OSError("Windows Credential Manager could not remove the Hugging Face token.")


def get_token():
    token = saved_token()
    if token or any(os.environ.get(key) == "1" for key in ("NARRANEER_INSTALLED", "KOKOROHF_INSTALLED")):
        return token
    from huggingface_hub import get_token as cli_token
    return cli_token()
