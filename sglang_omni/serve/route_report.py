"""Versioned, address-only identities for the monitoring inventory."""

from hashlib import sha256
from urllib.parse import urlsplit

import httpx
from websockets.exceptions import InvalidURI
from websockets.uri import parse_uri


def _endpoint(url: str, *, http_only: bool = False) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
        if not host or port == 0:
            return None

        # Validate the original input with the transport parser. urlsplit alone
        # strips newlines and accepts fragments that WebSockets rejects.
        if not http_only and parsed.scheme in {"ws", "wss"}:
            parse_uri(url)
        elif parsed.scheme in {"http", "https"}:
            httpx.URL(url)
        else:
            return None

        if port is None:
            port = 443 if parsed.scheme in {"https", "wss"} else 80
        return sha256(f"{host.lower()}:{port}".encode("utf-8")).hexdigest()
    except (ValueError, InvalidURI, httpx.InvalidURL):
        # ValueError includes UnicodeError from IDNA and UTF-8 encoding.
        return None


def route_report(targets: dict[str, str]) -> dict[str, object]:
    """Describe loaded configuration, never the traffic of individual sessions."""
    return {
        "schema": "framex.routes.v1",
        "targets": {
            name: _endpoint(url, http_only=name == "decision")
            for name, url in targets.items()
        },
    }
