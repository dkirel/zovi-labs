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
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx
import trafilatura
from lxml import html as lxml_html
from protego import Protego

from prospector.config import FetchConfig
from prospector.sources.urls import host_matches, host_of, normalize_url

AGENT_NAME = "zovi-prospector"
MAX_REDIRECTS = 5
MAX_CRAWL_DELAY_SECONDS = 30.0
MAX_LINKS = 150
_BLOCK_STATUS = {401, 402, 403, 407, 429, 451}
_CHALLENGE = re.compile(
    r"captcha|verify (that )?you are (a )?human|checking your browser|enable javascript and "
    r"cookies to continue|unusual traffic",
    re.IGNORECASE,
)

_POST_SECTIONS = frozenset(
    {"blog", "blogs", "news", "press", "posts", "post", "articles", "stories", "journal", "updates"}
)
_LIVE_PAGE_WORDS = frozenset(
    {"about", "contact", "pricing", "prices", "rates", "location", "locations", "hours", "team"}
    | {"faq", "services", "book", "careers", "membership", "memberships", "franchise"}
    | {"schedule", "shop", "home", "index"}
)
_ARTICLE_MARKUP = re.compile(
    r"article:published_time|[\"']@type[\"']\s*:\s*\[?\s*[\"'](BlogPosting|NewsArticle|Article)[\"']",
    re.IGNORECASE,
)

Resolver = Callable[[str], list[str]]


class FetchBlockedError(Exception):
    """Policy or the site itself says this page must not be read."""


class FetchFailedError(Exception):
    """The page could not be read for a technical reason."""


@dataclass(frozen=True)
class Page:
    url: str
    final_url: str
    title: str | None
    text: str
    published_on: date | None
    links: list[dict[str, str]] = field(default_factory=list)
    asset_hosts: list[str] = field(default_factory=list)
    is_post: bool = False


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
    """Fetches one page at a time under the rules in `config/sources.yaml`."""

    def __init__(
        self,
        config: FetchConfig,
        *,
        contact: str | None = None,
        proxy: str | None = None,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = resolve_host,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._resolver = resolver
        self._sleep = sleep
        self._clock = clock
        # With a proxy, the proxy makes the connection and decides which addresses are allowed.
        self._proxied = proxy is not None
        if transport is None:
            transport = httpx.HTTPTransport(proxy=proxy) if proxy else _direct_transport(resolver)
        agent = f"{AGENT_NAME}/0.1 (+{contact})" if contact else f"{AGENT_NAME}/0.1"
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
            if check_robots and not self._robots_for(url).can_fetch(url, AGENT_NAME):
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
        delay = parser.crawl_delay(AGENT_NAME)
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


def parse_page(markup: str, url: str, final_url: str) -> Page:
    """Extract text, date, links and third-party hosts from HTML."""
    # NUL cannot be stored in Postgres text, and an XML declaration makes lxml refuse a str.
    markup = re.sub(r"^\s*<\?xml[^>]*\?>", "", markup.replace("\x00", ""))
    try:
        tree = lxml_html.document_fromstring(markup)
    except (ValueError, lxml_html.etree.ParserError):
        return Page(url, final_url, None, "", None)
    links: dict[str, dict[str, str]] = {}
    for anchor in tree.iter("a"):
        target = _absolute(final_url, anchor.get("href"))
        if target and target not in links and len(links) < MAX_LINKS:
            links[target] = {"url": target, "text": " ".join(anchor.text_content().split())[:80]}
    own_host = host_of(final_url)
    assets = {
        host_of(target)
        for tag, attribute in (("script", "src"), ("iframe", "src"), ("link", "href"))
        for element in tree.iter(tag)
        if (target := _absolute(final_url, element.get(attribute)))
    } - {own_host, ""}
    metadata = trafilatura.extract_metadata(markup, default_url=final_url, extensive=False)
    title = tree.findtext(".//title")
    return Page(
        url=url,
        final_url=final_url,
        title=" ".join(title.split())[:300] if title else None,
        text=_readable_text(tree, markup),
        published_on=_parse_date(metadata.date if metadata else None),
        links=list(links.values()),
        asset_hosts=sorted(assets),
        is_post=is_post(markup, final_url),
    )


def is_post(markup: str, url: str) -> bool:
    """True for a dated post or article, which speaks for its own day and not for today.

    A publication date alone does not tell: site builders also put one on ordinary pages. So the
    address decides where it can, and article markup only for the rest.
    """
    parts = [part for part in urlsplit(url).path.lower().split("/") if part]
    if not parts or parts[-1] in _POST_SECTIONS:
        return False
    if any(part in _POST_SECTIONS or re.fullmatch(r"(19|20)\d\d", part) for part in parts[:-1]):
        return True
    words = re.split(r"[-_.]", parts[-1])
    if len(words) <= 3 and _LIVE_PAGE_WORDS.intersection(words):
        return False
    return bool(_ARTICLE_MARKUP.search(markup))


def _readable_text(tree: Any, markup: str) -> str:
    """Prefer article extraction, but keep the whole page when that drops most of it.

    Business home pages are rarely articles, and hours, prices and addresses sit in blocks
    that an article extractor treats as clutter.
    """
    article = trafilatura.extract(markup, favor_recall=True, include_comments=False) or ""
    for element in tree.xpath("//script|//style|//noscript|//template|//svg"):
        element.drop_tree()
    body = tree.find(".//body")
    lines = (" ".join(line.split()) for line in (body if body is not None else tree).itertext())
    full = "\n".join(line for line in lines if line)
    return article if len(article) >= 0.6 * len(full) else full


def _absolute(base: str, href: str | None) -> str | None:
    if not href:
        return None
    try:
        target = normalize_url(urljoin(base, href.strip()))
        return target if urlsplit(target).scheme in ("http", "https") else None
    except ValueError:
        return None


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value[:10]) if value else None
    except ValueError:
        return None
