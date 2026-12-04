"""Send an API key to a remote Ollama that sits behind a Bearer-token proxy.

A local Ollama needs no key. One reached over the internet usually sits behind
a reverse proxy that wants `Authorization: Bearer <key>` on every request. The
engine talks to Ollama from many places (generation, /api/tags, /api/show,
pulls, the agent chat), so rather than thread a header through each of them,
this adds it to every `requests` call whose URL starts with the configured
Ollama host, and to nothing else: the key never goes to any other server.
"""

from __future__ import annotations

import requests

_installed: tuple[str, str] | None = None
_original_request = requests.Session.request


def install(host: str, key: str) -> None:
    """Attach `key` to every request sent to `host` (scheme://name:port)."""
    global _installed
    host = host.rstrip("/")
    if not host or not key:
        return
    _installed = (host, key)
    if requests.Session.request is not _authed_request:
        requests.Session.request = _authed_request


def _authed_request(self, method, url, *args, **kwargs):
    if _installed is not None:
        host, key = _installed
        target = str(url)
        if target == host or target.startswith(host + "/"):
            headers = dict(kwargs.get("headers") or {})
            headers.setdefault("Authorization", f"Bearer {key}")
            kwargs["headers"] = headers
    return _original_request(self, method, url, *args, **kwargs)
