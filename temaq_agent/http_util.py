"""HTTP fetcher with permissive SSL fallback."""
from __future__ import annotations

import ssl
import urllib.error
import urllib.request
from typing import Optional, Tuple
from urllib.parse import quote, urlsplit, urlunsplit


def _normalize_url(url: str) -> str:
    """Percent-encode any non-ASCII characters in a URL.

    `http.client` (used internally by `urllib.request`) requires the
    request line and headers to be pure ASCII.  A URL containing
    unencoded non-ASCII characters -- e.g. an unencoded Japanese
    Wikipedia article path such as
    ``https://ja.wikipedia.org/wiki/日本`` -- raises a
    ``UnicodeEncodeError`` deep inside `http.client` unless those
    characters are percent-encoded first, exactly like a web browser
    does before it sends the request.  Already-ASCII URLs (including
    ones that are already percent-encoded) pass through unchanged.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return url

    netloc = parts.netloc
    try:
        netloc.encode("ascii")
    except UnicodeEncodeError:
        # Internationalized domain name -- encode the hostname with IDNA
        # and leave any userinfo/port around it untouched.
        host = parts.hostname or ""
        try:
            host = host.encode("idna").decode("ascii")
        except Exception:
            pass
        userinfo = ""
        if parts.username:
            userinfo = parts.username
            if parts.password:
                userinfo += f":{parts.password}"
            userinfo += "@"
        port = f":{parts.port}" if parts.port else ""
        netloc = f"{userinfo}{host}{port}"

    # `safe="/%"` (and `%` in the query/fragment safe sets) means bytes
    # that are already part of a valid percent-escape, or already-safe
    # path separators, are left alone -- so re-encoding an already
    # correctly-encoded URL is a no-op.
    path = quote(parts.path, safe="/%")
    query = quote(parts.query, safe="=&%")
    fragment = quote(parts.fragment, safe="%")

    try:
        return urlunsplit((parts.scheme, netloc, path, query, fragment))
    except Exception:
        return url


def _make_default_context() -> ssl.SSLContext:
    try:
        ctx = ssl.create_default_context()
        try:
            ctx.load_default_certs()
        except Exception:
            pass
        return ctx
    except Exception:
        return ssl.create_default_context()


def _make_unverified_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_url(
    url: str,
    timeout: int = 15,
    user_agent: str = "TemaQ-Agent",
    max_bytes: int = 8000,
    extra_headers: Optional[dict] = None,
) -> Tuple[bytes, str]:
    headers = {"User-Agent": user_agent}
    if extra_headers:
        headers.update(extra_headers)

    url = _normalize_url(url)
    req = urllib.request.Request(url, headers=headers, method="GET")

    # 1. strict SSL
    try:
        with urllib.request.urlopen(req, timeout=timeout,
                                     context=_make_default_context()) as resp:
            return resp.read(max_bytes), ""
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", str(exc))
        is_cert_err = (
            "CERTIFICATE" in str(reason).upper()
            or "SSL" in str(reason).upper()
        )
        if not is_cert_err:
            return b"", f"fetch failed: {reason}"
    except Exception as exc:
        return b"", f"fetch failed: {exc}"

    # 2. fallback -- unverified context
    req2 = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req2, timeout=timeout,
                                     context=_make_unverified_context()) as resp:
            return resp.read(max_bytes), ""
    except urllib.error.URLError as exc:
        return b"", f"fetch failed (cert fallback): {getattr(exc, 'reason', exc)}"
    except Exception as exc:
        return b"", f"fetch failed (cert fallback): {exc}"


def post_url(
    url: str,
    data: bytes,
    timeout: int = 15,
    user_agent: str = "TemaQ-Agent",
    max_bytes: int = 200_000,
    content_type: str = "application/x-www-form-urlencoded",
    extra_headers: Optional[dict] = None,
) -> Tuple[bytes, str]:
    headers = {
        "User-Agent": user_agent,
        "Content-Type": content_type,
    }
    if extra_headers:
        headers.update(extra_headers)

    url = _normalize_url(url)
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST",
    )

    # 1. strict
    try:
        with urllib.request.urlopen(req, timeout=timeout,
                                     context=_make_default_context()) as resp:
            return resp.read(max_bytes), ""
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", str(exc))
        is_cert_err = (
            "CERTIFICATE" in str(reason).upper()
            or "SSL" in str(reason).upper()
        )
        if not is_cert_err:
            return b"", f"post failed: {reason}"
    except Exception as exc:
        return b"", f"post failed: {exc}"

    # 2. fallback
    req2 = urllib.request.Request(
        url, data=data, headers=headers, method="POST",
    )
    try:
        with urllib.request.urlopen(req2, timeout=timeout,
                                     context=_make_unverified_context()) as resp:
            return resp.read(max_bytes), ""
    except urllib.error.URLError as exc:
        return b"", f"post failed (cert fallback): {getattr(exc, 'reason', exc)}"
    except Exception as exc:
        return b"", f"post failed (cert fallback): {exc}"
