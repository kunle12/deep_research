"""Shared SSRF-safe URL policy for model-controlled network access."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Callable, Iterable
from urllib.parse import urljoin, urlsplit

import httpx
from httpcore import AnyIOBackend, AsyncNetworkBackend, ConnectError

_ALLOWED_PORTS = {None, 80, 443}


class URLPolicyError(ValueError):
    """A model-controlled URL was rejected by the shared policy."""


async def policy_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    max_redirects: int = 5,
) -> httpx.Response:
    """Issue one HTTP request, re-validating every redirect destination.

    The shared helper keeps GET, HEAD, and PDF downloads on the same policy:
    automatic httpx redirects would skip validation of intermediate hops.
    """
    current = url
    for hop in range(max_redirects + 1):
        await validate_public_url(current)
        response = await client.request(method, current, headers=headers)
        if not response.is_redirect:
            return response
        if hop >= max_redirects:
            raise URLPolicyError("too many redirects")
        location = response.headers.get("location")
        if not location:
            raise URLPolicyError("redirect response has no Location header")
        current = urljoin(current, location)
    raise URLPolicyError("too many redirects")


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_private
        and not ip.is_reserved
        and not ip.is_unspecified
    )


async def _default_resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(
        socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM
    )
    return [str(info[4][0]).split("%", 1)[0] for info in infos]


async def validate_public_url(
    url: str,
    *,
    resolver: Callable[[str, int], Iterable[str] | asyncio.Future] | None = None,
    allow_explicit_port: bool = False,
) -> str:
    """Validate one URL, resolving every address and rejecting non-public hosts.

    Returns the unchanged URL. Redirects must call this again for every hop.
    Trusted internal services (SearXNG etc.) are configured directly and must
    never flow through this function.
    """
    if not isinstance(url, str) or not url.strip():
        raise URLPolicyError("empty URL")
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise URLPolicyError("malformed URL") from exc
    if parts.scheme.lower() not in {"http", "https"}:
        raise URLPolicyError("only http/https URLs are allowed")
    if parts.username or parts.password:
        raise URLPolicyError("URLs with embedded credentials are not allowed")
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise URLPolicyError("URL has no host")
    try:
        port = parts.port
    except ValueError as exc:
        raise URLPolicyError("invalid port") from exc
    if port not in _ALLOWED_PORTS and not allow_explicit_port:
        raise URLPolicyError("non-standard URL port is not allowed")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        raise URLPolicyError("loopback host is not allowed")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        addresses = [str(literal)]
    else:
        try:
            resolved = resolver(host, port or 80) if resolver is not None else _default_resolve(host, port or 80)
            if asyncio.iscoroutine(resolved) or isinstance(resolved, asyncio.Future):
                resolved = await resolved
            addresses = [str(a) for a in resolved]
        except URLPolicyError:
            raise
        except Exception as exc:
            raise URLPolicyError(f"DNS resolution failed: {type(exc).__name__}") from exc
        if not addresses:
            raise URLPolicyError("host resolved to no addresses")

    for addr in addresses:
        try:
            ip = ipaddress.ip_address(addr.split("%", 1)[0])
        except ValueError as exc:
            raise URLPolicyError("invalid resolved address") from exc
        if not _is_public_ip(ip):
            raise URLPolicyError(f"non-public destination rejected: {addr}")
    return url


class PinnedDNSBackend(AsyncNetworkBackend):
    """Resolve and validate at connection time, then connect to the pinned IP.

    This closes the validation-to-connect DNS-rebinding window: httpcore uses
    this backend for the actual TCP connect while the URL/Host/SNI stay original.
    """

    def __init__(self) -> None:
        self._inner = AnyIOBackend()

    async def _resolve_public(self, host: str, port: int) -> str:
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            if not _is_public_ip(literal):
                raise ConnectError("non-public destination rejected at connect time")
            return str(literal)
        try:
            infos = await asyncio.to_thread(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM)
        except Exception as exc:
            raise ConnectError(f"DNS resolution failed: {type(exc).__name__}") from exc
        addresses: list[str] = []
        for info in infos:
            addr = str(info[4][0]).split("%", 1)[0]
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if not _is_public_ip(ip):
                raise ConnectError(f"non-public destination rejected at connect time: {addr}")
            addresses.append(addr)
        if not addresses:
            raise ConnectError("host resolved to no public addresses")
        # Prefer IPv4 when available for broader endpoint compatibility.
        return next((a for a in addresses if ":" not in a), addresses[0])

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        pinned = await self._resolve_public(host, port)
        return await self._inner.connect_tcp(
            pinned,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options=None):
        return await self._inner.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def make_policy_transport(**kwargs) -> httpx.AsyncHTTPTransport:
    """Create an httpx transport whose TCP connects use PinnedDNSBackend."""
    transport = httpx.AsyncHTTPTransport(**kwargs)
    pool = getattr(transport, "_pool", None)
    if pool is None or not hasattr(pool, "_network_backend"):
        raise RuntimeError(
            "httpx transport internals changed; refusing a transport without DNS pinning"
        )
    pool._network_backend = PinnedDNSBackend()
    if not isinstance(pool._network_backend, PinnedDNSBackend):
        raise RuntimeError("failed to install the pinned DNS network backend")
    return transport


__all__ = [
    "PinnedDNSBackend",
    "URLPolicyError",
    "make_policy_transport",
    "policy_request",
    "validate_public_url",
]
