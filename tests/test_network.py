import os
import socket

import pytest

from kokoro_hf import network


def test_prefer_ipv4_filters_unspecified_dns_results(monkeypatch):
    original = network._original_getaddrinfo
    monkeypatch.setattr(network, "_original_getaddrinfo", lambda *args: [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
    ])
    # The process policy may already be enabled by another HF test; calling it
    # remains idempotent and the installed wrapper still uses the patched source.
    network.prefer_ipv4()
    result = socket.getaddrinfo("huggingface.co", 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
    assert result and all(row[0] == socket.AF_INET for row in result)
    monkeypatch.setattr(network, "_original_getaddrinfo", original)


def test_prefer_ipv4_does_not_fall_back_to_ipv6(monkeypatch):
    original = network._original_getaddrinfo
    monkeypatch.setattr(network, "_original_getaddrinfo", lambda *args: [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
    ])
    network.prefer_ipv4()
    assert socket.getaddrinfo("ipv6-only.example", 443, socket.AF_UNSPEC, socket.SOCK_STREAM) == []
    monkeypatch.setattr(network, "_original_getaddrinfo", original)


def test_configure_http_transport_sets_safe_defaults(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    monkeypatch.delenv("HF_HUB_ETAG_TIMEOUT", raising=False)
    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "http://untrusted.example")
    network.configure_http_transport()
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    assert os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "0"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert os.environ["HF_HUB_ETAG_TIMEOUT"] == "30"
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "120"
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"
    assert network.ipv4_enabled()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://worker.hf.space", "https://worker.hf.space"),
        ("https://worker.hf.space/path", "https://worker.hf.space/path"),
    ],
)
def test_https_url_upgrades_http_space_metadata(value, expected):
    assert network.https_url(value, host_suffix=".hf.space") == expected


def test_https_url_rejects_untrusted_hosts():
    with pytest.raises(ValueError):
        network.https_url("https://example.com", host_suffix=".hf.space")


def test_audio8_wrapped_connection_messages_are_retryable():
    from kokoro_hf.engines.audio8_hf import _temporary_connection_error

    assert _temporary_connection_error(ValueError("Connection aborted by remote host"))
    assert _temporary_connection_error(RuntimeError("Could not fetch config"))
    assert _temporary_connection_error(RuntimeError("The upstream server is not responding"))
    assert not _temporary_connection_error(RuntimeError("Audio8 text is invalid"))
