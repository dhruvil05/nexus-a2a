"""
nexus_a2a/files.py

File handling policy for nexus-a2a 2.2: limits on inbound file parts, MIME
checks, and a safe way to download a file that arrived as a URI.

Every file comes from another agent, so both the bytes and the URI are
untrusted. nexus never fetches, opens, decompresses or displays a file by
itself:

- FileLimits caps inline files per part and per message, checking sizes from
  the base64 length before anything is decoded. A2AServer applies the
  defaults to every inbound message; tune them with SecurityMiddleware
  (file_limits=...) or [files] in nexus.toml.
- fetch_uri() / FileContent.fetch() download a URI only when your code asks,
  under a FetchPolicy that reuses the webhook address policy: every resolved
  address must be public, the connection is pinned to the vetted address, no
  redirects, https only unless allowed, a byte cap and an overall deadline.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import fnmatch
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from nexus_a2a.models.task import (
    DEFAULT_MAX_FILE_BYTES,
    FileContent,
    Message,
    PartType,
    _decoded_size,
)
from nexus_a2a.security.redaction import redact_url
from nexus_a2a.security.validator import ValidationError_

DEFAULT_MAX_FILES = 10
DEFAULT_MAX_FETCH_BYTES = 25 * 1024 * 1024

# Leading bytes of common formats, for verify_mime.
_MAGIC: dict[str, tuple[bytes, ...]] = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    "application/pdf": (b"%PDF-",),
    "application/zip": (b"PK\x03\x04", b"PK\x05\x06"),
    "application/gzip": (b"\x1f\x8b",),
}


class FileRejectedError(ValidationError_):
    """An inbound file part broke a FileLimits rule. Answered with HTTP 400."""

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(f"File part at index {index} rejected: {reason}")
        self.index = index
        self.reason = reason


class FileFetchError(Exception):
    """A file URI could not be fetched under the FetchPolicy."""


# ── Inbound limits ────────────────────────────────────────────────────────────


@dataclass
class FileLimits:
    """
    Rules for file parts in inbound messages.

    Fields:
        max_file_bytes:     Largest inline file, decoded. Default 5 MiB.
        max_files:          Most file parts in one message. Default 10.
        allowed_mime_types: Declared types accepted, e.g. ("image/*",
                            "application/pdf"). None = any. With a list, a
                            file that declares no type is refused.
        verify_mime:        Check inline bytes against the declared type for
                            common formats (PNG, JPEG, GIF, WebP, PDF, ZIP,
                            gzip). Default off.
        hook:               Called with each FileContent; raise to refuse it
                            (a malware scanner, a quota). Runs after the
                            other checks.
    """

    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_files: int = DEFAULT_MAX_FILES
    allowed_mime_types: tuple[str, ...] | None = None
    verify_mime: bool = False
    hook: Callable[[FileContent], None] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be > 0")
        if self.max_files < 0:
            raise ValueError("max_files must be >= 0")


def mime_allowed(mime_type: str | None, allowed: tuple[str, ...] | None) -> bool:
    """True if mime_type matches one of the allowed patterns (`image/*`)."""
    if allowed is None:
        return True
    if not mime_type:
        return False
    base = mime_type.split(";", 1)[0].strip().lower()
    return any(fnmatch.fnmatchcase(base, pattern.lower()) for pattern in allowed)


def sniff_matches(mime_type: str | None, head: bytes) -> bool | None:
    """
    Whether the first bytes fit the declared type: True / False for formats
    we recognise, None when we cannot tell.
    """
    base = (mime_type or "").split(";", 1)[0].strip().lower()
    if base == "image/webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    signatures = _MAGIC.get(base)
    if signatures is None:
        return None
    return any(head.startswith(sig) for sig in signatures)


def _head(b64: str, n: int = 48) -> bytes:
    """Decode only the first n bytes of a base64 string."""
    chunk = b64[: (n // 3 + 1) * 4]
    try:
        return base64.b64decode(chunk + "=" * (-len(chunk) % 4))[:n]
    except (binascii.Error, ValueError):
        return b""


def check_file_parts(message: Message, limits: FileLimits) -> None:
    """
    Apply FileLimits to a message's file parts.

    Raises:
        FileRejectedError: The first part that breaks a rule.
    """
    count = 0
    for index, part in enumerate(message.parts):
        if part.type != PartType.FILE:
            continue
        if part.file is None:
            # A 2.1-style part whose content is neither a URI nor base64:
            # nothing here could check its size or type, so it is refused
            # rather than passed through unchecked.
            raise FileRejectedError(
                index, "a file part must carry a URI or base64 bytes"
            )
        count += 1
        if count > limits.max_files:
            raise FileRejectedError(
                index, f"more than {limits.max_files} files in one message"
            )
        file = part.file
        if file.bytes is not None:
            size = _decoded_size(file.bytes)
            if size > limits.max_file_bytes:
                raise FileRejectedError(
                    index,
                    f"{size:,} bytes is over the {limits.max_file_bytes:,}-byte "
                    "inline limit; send large files as a URI",
                )
        if not mime_allowed(file.mime_type, limits.allowed_mime_types):
            raise FileRejectedError(
                index, f"type {str(file.mime_type)[:100]!r} is not allowed"
            )
        if limits.verify_mime and file.bytes is not None:
            if sniff_matches(file.mime_type, _head(file.bytes)) is False:
                raise FileRejectedError(
                    index,
                    f"content does not match declared type {str(file.mime_type)[:100]!r}",
                )
        if limits.hook is not None:
            try:
                limits.hook(file)
            except FileRejectedError:
                raise
            except Exception as exc:
                raise FileRejectedError(index, str(exc) or type(exc).__name__) from exc


# ── Fetching file URIs ────────────────────────────────────────────────────────


@dataclass
class FetchPolicy:
    """
    How fetch_uri() may download a file URI.

    Fields:
        max_bytes:          Download cap. Default 25 MiB.
        allow_http:         Allow plain http (default: https only).
        allow_private:      Allow loopback / private / link-local addresses.
                            Development only: this is what stops a file URI
                            reaching cloud metadata or internal services.
        timeout:            Overall deadline for the download, in seconds.
        allowed_mime_types: Content-Type values accepted (patterns), or None.
    """

    max_bytes: int = DEFAULT_MAX_FETCH_BYTES
    allow_http: bool = False
    allow_private: bool = False
    timeout: float = 30.0
    allowed_mime_types: tuple[str, ...] | None = None


async def fetch_uri(uri: str, policy: FetchPolicy | None = None) -> bytes:
    """
    Download a file URI under `policy` and return its bytes.

    Raises:
        FileFetchError: Scheme, address, redirect, status, type or size not
                        allowed, or the download failed or timed out.
    """
    from nexus_a2a.transport.webhook import (
        WebhookUrlError,
        _pin_to_address,
        _proxy_applies,
        resolve_webhook_url,
    )

    policy = policy or FetchPolicy()
    safe = redact_url(uri, keep_path=False)
    try:
        scheme = urlsplit(uri).scheme.lower()
    except ValueError as exc:
        raise FileFetchError(f"malformed URI {safe}") from exc
    if scheme != "https" and not (scheme == "http" and policy.allow_http):
        raise FileFetchError(f"refusing {scheme or 'scheme-less'} URI {safe}")

    try:
        ip = await resolve_webhook_url(
            uri, allow_private=policy.allow_private, timeout=min(policy.timeout, 5.0)
        )
    except WebhookUrlError as exc:
        raise FileFetchError(exc.reason) from exc
    except ValueError as exc:
        raise FileFetchError(f"malformed URI {safe}") from exc

    headers = {"Accept-Encoding": "identity"}
    target: str | httpx.URL = uri
    extensions: dict[str, Any] = {}
    if ip is not None and not _proxy_applies(uri):
        target, host_header, extensions = _pin_to_address(uri, ip)
        headers.update(host_header)
    elif ip is None and not policy.allow_private:
        raise FileFetchError(f"could not vet the address of {safe}")

    async def download() -> bytes:
        async with httpx.AsyncClient(follow_redirects=False) as client:
            request = client.build_request(
                "GET", target, headers=headers, extensions=extensions
            )
            response = await client.send(request, stream=True)
            try:
                if response.is_redirect:
                    raise FileFetchError(
                        f"{safe} redirected; redirects are not followed"
                    )
                if response.status_code != 200:
                    raise FileFetchError(f"{safe} answered HTTP {response.status_code}")
                encoding = response.headers.get("content-encoding", "").lower()
                if encoding not in ("", "identity"):
                    raise FileFetchError(f"{safe} sent a {encoding!r}-encoded body")
                ctype = response.headers.get("content-type")
                if not mime_allowed(ctype, policy.allowed_mime_types):
                    raise FileFetchError(f"{safe} has type {ctype!r}, not allowed")
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > policy.max_bytes:
                    raise FileFetchError(
                        f"{safe} is {int(declared):,} bytes, over the "
                        f"{policy.max_bytes:,}-byte limit"
                    )
                body = bytearray()
                async for chunk in response.aiter_raw():
                    body.extend(chunk)
                    if len(body) > policy.max_bytes:
                        raise FileFetchError(
                            f"{safe} is over the {policy.max_bytes:,}-byte limit"
                        )
                return bytes(body)
            finally:
                await response.aclose()

    try:
        return await asyncio.wait_for(download(), timeout=policy.timeout)
    except TimeoutError as exc:
        raise FileFetchError(f"{safe} timed out after {policy.timeout}s") from exc
    except httpx.HTTPError as exc:
        raise FileFetchError(f"{safe}: {type(exc).__name__}") from exc


__all__ = [
    "DEFAULT_MAX_FETCH_BYTES",
    "DEFAULT_MAX_FILES",
    "FetchPolicy",
    "FileFetchError",
    "FileLimits",
    "FileRejectedError",
    "check_file_parts",
    "fetch_uri",
    "mime_allowed",
    "sniff_matches",
]
