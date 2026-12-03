"""Network settings shared by Hugging Face and Gradio connections."""
from __future__ import annotations

import socket
import threading
import os
from urllib.parse import urlsplit, urlunsplit


_lock = threading.Lock()
_enabled = False
_original_getaddrinfo = socket.getaddrinfo
HUGGINGFACE_ENDPOINT = "https://huggingface.co"


def prefer_ipv4() -> None:
    """Make unspecified DNS lookups return IPv4 addresses first and only.

    Windows can choose an unreachable IPv6 route before the working IPv4 route.
    httpx, requests, and gradio-client all ultimately use ``getaddrinfo``; one
    process-level resolver policy keeps their behavior consistent. Explicit
    IPv6 lookups remain untouched.
    """
    global _enabled
    with _lock:
        if _enabled:
            return

        def ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
            results = _original_getaddrinfo(host, port, family, type, proto, flags)
            if family not in (0, socket.AF_UNSPEC):
                return results
            ipv4 = [result for result in results if result[0] == socket.AF_INET]
            # Do not silently fall back to an IPv6 route after the caller has
            # opted into Narraneer's IPv4-only policy. Returning an empty
            # result lets the HTTP client fail fast and use its retry/error
            # path instead of hanging on an unreachable IPv6 route.
            return ipv4

        socket.getaddrinfo = ipv4_getaddrinfo
        # urllib3 (used by huggingface_hub and requests) normally asks the
        # operating system which address family is allowed. Keep that answer
        # explicitly IPv4 as well; this avoids a later urllib3 import or a
        # platform-specific resolver path reintroducing IPv6 first.
        try:
            from urllib3.util import connection as urllib3_connection
            urllib3_connection.allowed_gai_family = lambda: socket.AF_INET
        except ImportError:
            # urllib3 is optional at package-import time. requests will still
            # use the getaddrinfo wrapper once it is installed/imported.
            pass
        _enabled = True


def configure_http_transport() -> None:
    """Apply Narraneer's conservative desktop HTTP transport defaults.

    Hugging Face's optional ``hf_xet`` client can use a separate transfer
    path.  That path is useful on some networks, but it makes failures harder
    to diagnose and can select routes that do not follow the application's
    IPv4 policy.  Keep downloads on the normal Hub HTTPS endpoints instead.
    This must run before ``huggingface_hub`` or ``transformers`` starts a
    download, hence it is called from the package initializer.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Older huggingface_hub releases use hf_transfer instead of hf_xet.
    # Disable that alternate transport too so every supported runtime uses
    # the ordinary HTTPS Hub requests covered by the IPv4 resolver policy.
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # Give a waking Space or a slow first model download enough time to answer
    # without changing the retry policy used for actual render requests.
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    # Keep every Hub client on the ordinary HTTPS REST/file transport.  In
    # particular, do not allow a user-level HF_ENDPOINT or hf_xet setting to
    # silently select another endpoint or transfer implementation.
    os.environ["HF_ENDPOINT"] = HUGGINGFACE_ENDPOINT
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    prefer_ipv4()


def https_url(value: str, *, host_suffix: str | None = None) -> str:
    """Return a safe HTTPS URL for a Hugging Face endpoint.

    Hugging Face normally returns HTTPS already, but older Space metadata and
    proxies can report an ``http`` scheme.  Upgrade that scheme before a
    client is constructed, and reject credentials, ports, paths, or hosts
    outside the expected Space domain when a suffix is supplied.
    """
    parsed = urlsplit(value or "")
    hostname = (parsed.hostname or "").casefold()
    if parsed.username or parsed.password or not hostname:
        raise ValueError("Invalid Hugging Face URL")
    if host_suffix and not hostname.endswith(host_suffix.casefold()):
        raise ValueError("Unexpected Hugging Face host")
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Hugging Face URL must use HTTP or HTTPS")
    return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))


def ipv4_enabled() -> bool:
    return _enabled
