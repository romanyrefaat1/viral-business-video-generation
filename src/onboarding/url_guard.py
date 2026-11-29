import ipaddress
import socket
from urllib.parse import urlparse, urlunparse


def normalize_and_validate_url(raw_url: str) -> str:
    """
    Validate a user-submitted website URL against SSRF while preserving
    its exact path and query parameters.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Empty URL provided.")

    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid website URL: '{raw_url}'")

    hostname = parsed.hostname
    if not hostname or hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(f"Blocked local hostname: '{hostname}'")

    try:
        resolved_ip = socket.gethostbyname(hostname)
        ip_obj = ipaddress.ip_address(resolved_ip)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
        ):
            raise ValueError(f"Blocked non-public IP address for '{hostname}': {resolved_ip}")
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve domain '{hostname}': {exc}") from exc

    # Preserve exact path and query string; only normalize scheme/host and drop #fragment
    return urlunparse(
        (parsed.scheme, parsed.netloc.lower(), parsed.path or "/", parsed.params, parsed.query, "")
    )


def extract_root_url(exact_url: str) -> str:
    """Derive clean scheme://host/ for robots.txt and sitemap discovery."""
    parsed = urlparse(exact_url)
    return urlunparse((parsed.scheme, parsed.netloc.lower(), "/", "", "", ""))