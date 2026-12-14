"""Versioned, address-only identities for the monitoring inventory."""

from hashlib import sha256
from urllib.parse import urlsplit


def _endpoint(url: str) -> str | None:
    if not isinstance(url, str) or not url or len(url) > 4096:
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https", "ws", "wss"} or not host or port == 0:
        return None
    if port is None:
        port = 443 if parsed.scheme in {"https", "wss"} else 80
    return sha256(f"{host.lower()}:{port}".encode()).hexdigest()


def route_report(targets: dict[str, str]) -> dict[str, object]:
    """Describe loaded configuration, never the traffic of individual sessions."""
    return {
        "schema": "framex.routes.v1",
        "targets": {name: _endpoint(url) for name, url in targets.items()},
    }
