"""Guarded page fetching: the only module that reads the open web.

Every request, redirects and robots.txt included, passes the same checks: scheme, port,
blocked domains, public address, robots policy, rate limit and size.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx
from protego import Protego
from pydantic import Field

from agents_common.schemas import StrictModel
from agents_common.utils.urls import host_matches, host_of, normalize_url
from agents_common.web.page import Page, parse_page

MAX_REDIRECTS = 5
MAX_CRAWL_DELAY_SECONDS = 30.0
_BLOCK_STATUS = {401, 402, 403, 407, 429, 451}
_CHALLENGE = re.compile(
    r"captcha|verify (that )?you are (a )?human|checking your browser|enable javascript and "
    r"cookies to continue|unusual traffic",
    re.IGNORECASE,
)

Resolver = Callable[[str], list[str]]


class FetchConfig(StrictModel):
    blocked_domains: list[str]
    requests_per_second_per_domain: float = Field(gt=0, le=1)
    timeout_seconds: float = Field(gt=0)
    max_bytes: int = Field(ge=1)
    cache_days: int = Field(ge=0)


class FetchError(Exception):
    """The page was not read, for whatever reason."""


class FetchBlockedError(FetchError):
    """Policy or the site itself says this page must not be read."""


class FetchFailedError(FetchError):
    """The page could not be read for a technical reason."""


def resolve_host(host: str) -> list[str]:
    """All addresses for a host."""
    try:
        return [str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
    except OSError as error:
        raise FetchFailedError(f"could not resolve {host}") from error


def public_addresses(host: str, resolver: Resolver) -> list[str]:
    """Resolve a host, refusing it if any address is not on the public internet."""
    try:
        addresses = [str(ipaddress.ip_address(host.strip("[]")))]
    except ValueError:
        addresses = resolver(host)
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        mapped = getattr(ip, "ipv4_mapped", None)
        if not (mapped or ip).is_global or ip.is_multicast:
            raise FetchBlockedError(f"{host} resolves to a non-public address")
    if not addresses:
        raise FetchFailedError(f"could not resolve {host}")
    return addresses


class _PublicOnlyBackend(httpcore.SyncBackend):
    """Connects to the exact address that was checked, which defeats DNS rebinding."""

    def __init__(self, resolver: Resolver) -> None:
        super().__init__()
        self._resolver = resolver

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        address = public_addresses(host, self._resolver)[0]
        return super().connect_tcp(address, port, timeout, local_address, socket_options)


def _direct_transport(resolver: Resolver) -> httpx.HTTPTransport:
    transport = httpx.HTTPTransport()
    # httpx has no public option for the network backend, so replace the pool it built.
    transport._pool = httpcore.ConnectionPool(
        ssl_context=httpx.create_ssl_context(), network_backend=_PublicOnlyBackend(resolver)
    )
    return transport


class Fetcher:
    """Fetches one page at a time under the rules in `config`.

    `agent_name` is how it introduces itself to sites, and the name it looks for in robots.txt.
    """

    def __init__(
        self,
        config: FetchConfig,
        *,
        agent_name: str,
        contact: str | None = None,
        proxy: str | None = None,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = resolve_host,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._agent_name = agent_name
        self._resolver = resolver
        self._sleep = sleep
        self._clock = clock
        # With a proxy, the proxy makes the connection and decides which addresses are allowed.
        self._proxied = proxy is not None
        if transport is None:
            transport = httpx.HTTPTransport(proxy=proxy) if proxy else _direct_transport(resolver)
        agent = f"{agent_name}/0.1 (+{contact})" if contact else f"{agent_name}/0.1"
        self._client = httpx.Client(
            transport=transport,
            timeout=config.timeout_seconds,
            headers={"User-Agent": agent, "Accept": "text/html,text/plain;q=0.9"},
            follow_redirects=False,
            trust_env=False,
        )
        self._guard = threading.Lock()
        self._robots: dict[str, Protego] = {}
        self._robots_locks: dict[str, threading.Lock] = {}
        self._next_request: dict[str, float] = {}
        self._crawl_delay: dict[str, float] = {}

    def fetch(self, url: str) -> Page:
        """Return the readable text of a page, or raise `FetchBlockedError`/`FetchFailedError`."""
        requested = normalize_url(url)
        final_url, response, body = self._get(requested, check_robots=True)
        if response.status_code in _BLOCK_STATUS:
            raise FetchBlockedError(f"site refused the request ({response.status_code})")
        if response.status_code >= 400:
            raise FetchFailedError(f"HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "text/html").split(";")[0].strip()
        if content_type not in ("text/html", "application/xhtml+xml", "text/plain"):
            raise FetchFailedError(f"unsupported content type {content_type}")
        markup = _decode(body, response)
        if content_type == "text/plain":
            return Page(requested, final_url, None, markup, None)
        page = parse_page(markup, requested, final_url)
        if len(page.text) < 1500 and _CHALLENGE.search(f"{page.title} {page.text}"):
            raise FetchBlockedError("site shows a bot check")
        return page

    def _get(self, url: str, *, check_robots: bool) -> tuple[str, httpx.Response, bytes]:
        for _ in range(MAX_REDIRECTS + 1):
            self._check_url(url)
            if check_robots and not self._robots_for(url).can_fetch(url, self._agent_name):
                raise FetchBlockedError("robots.txt disallows this page")
            self._wait_turn(url)
            response, body = self._request(url)
            location = response.headers.get("location")
            if response.status_code not in (301, 302, 303, 307, 308) or not location:
                return url, response, body
            url = normalize_url(urljoin(url, location))
        raise FetchFailedError("too many redirects")

    def _request(self, url: str) -> tuple[httpx.Response, bytes]:
        try:
            with self._client.stream("GET", url) as response:
                body = bytearray()
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > self._config.max_bytes:
                        raise FetchFailedError("page is too large")
                return response, bytes(body)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise FetchFailedError(f"request failed: {type(error).__name__}") from error

    def _check_url(self, url: str) -> None:
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as error:
            raise FetchBlockedError("malformed URL") from error
        host = host_of(url)
        if parts.scheme not in ("http", "https") or not host or parts.username or parts.password:
            raise FetchBlockedError("only plain http and https URLs are allowed")
        if port not in (None, 80, 443):
            raise FetchBlockedError("only the standard web ports are allowed")
        if host_matches(host, self._config.blocked_domains):
            raise FetchBlockedError(f"{host} is on the blocked list")
        try:
            public_addresses(host, self._resolver)
        except FetchFailedError:
            if not self._proxied:
                raise

    def _robots_for(self, url: str) -> Protego:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._guard:
            lock = self._robots_locks.setdefault(origin, threading.Lock())
        with lock:
            if origin not in self._robots:
                self._robots[origin] = self._load_robots(origin)
        return self._robots[origin]

    def _load_robots(self, origin: str) -> Protego:
        # A network failure raises instead of being cached, so it cannot block or open a site
        # for the whole run.
        _, response, body = self._get(f"{origin}/robots.txt", check_robots=False)
        if response.status_code in (401, 403) or response.status_code >= 500:
            rules = "User-agent: *\nDisallow: /"
        elif response.status_code >= 400:
            rules = ""
        else:
            rules = body.decode("utf-8", errors="replace")
        parser = Protego.parse(rules)
        delay = parser.crawl_delay(self._agent_name)
        if delay:
            with self._guard:
                self._crawl_delay[host_of(origin)] = min(float(delay), MAX_CRAWL_DELAY_SECONDS)
        return parser

    def _wait_turn(self, url: str) -> None:
        """Space out requests to a domain, across threads."""
        host = host_of(url)
        with self._guard:
            interval = max(
                1 / self._config.requests_per_second_per_domain,
                self._crawl_delay.get(host, 0.0),
            )
            now = self._clock()
            start = max(now, self._next_request.get(host, now))
            self._next_request[host] = start + interval
        if start > now:
            self._sleep(start - now)


def _decode(body: bytes, response: httpx.Response) -> str:
    encoding = response.charset_encoding
    if not encoding:
        declared = re.search(rb"charset=[\"']?([\w-]+)", body[:2048], re.IGNORECASE)
        encoding = declared.group(1).decode("ascii") if declared else "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")
