"""The fetcher's safety rules."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from agents_common.utils.urls import normalize_url, registrable_domain
from agents_common.web.fetch import FetchBlockedError, FetchConfig, Fetcher, FetchFailedError
from agents_common.web.page import is_post

PUBLIC = "93.184.216.34"
CONFIG = FetchConfig(
    blocked_domains=["socialsite.example.com"],
    requests_per_second_per_domain=1,
    timeout_seconds=5,
    max_bytes=5000,
    cache_days=1,
)


def make(
    handler: Callable[[httpx.Request], httpx.Response],
    addresses: dict[str, str] | None = None,
    sleeps: list[float] | None = None,
) -> Fetcher:
    return Fetcher(
        CONFIG,
        agent_name="some-agent",
        transport=httpx.MockTransport(handler),
        resolver=lambda host: [(addresses or {}).get(host, PUBLIC)],
        sleep=(sleeps if sleeps is not None else []).append,
        clock=lambda: 100.0,
    )


def page(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/robots.txt":
        return httpx.Response(404)
    return httpx.Response(200, html="<title>Hi</title><body><p>Hello there</p></body>")


@pytest.mark.parametrize(
    "url",
    [
        "ftp://site.com/x",
        "file:///etc/passwd",
        "https://user:secret@site.com/",
        "https://site.com:8443/",
        "https://www.socialsite.example.com/p",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/",
        "http://[::ffff:10.0.0.1]/",
        "https://internal.site.com/",
    ],
)
def test_unsafe_addresses_are_never_requested(url: str) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return page(request)

    with pytest.raises(FetchBlockedError):
        make(handler, {"internal.site.com": "10.0.0.5"}).fetch(url)
    assert requests == []


def test_redirects_are_checked_like_any_other_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        assert request.url.host == "site.com"
        return httpx.Response(302, headers={"location": "http://192.168.0.1/admin"})

    with pytest.raises(FetchBlockedError, match="non-public"):
        make(handler).fetch("https://site.com/")


def test_robots_rules_apply_to_the_page_and_to_redirect_targets() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            closed = request.url.host == "closed.com"
            return httpx.Response(200, text=f"User-agent: *\nDisallow: {'/' if closed else '/no'}")
        assert request.url.host == "open.com"
        if request.url.path == "/go":
            return httpx.Response(301, headers={"location": "https://closed.com/x"})
        return page(request)

    fetcher = make(handler)
    assert fetcher.fetch("https://open.com/yes").title == "Hi"
    for path in ("no", "go"):
        with pytest.raises(FetchBlockedError, match="robots"):
            fetcher.fetch(f"https://open.com/{path}")


def test_an_agent_introduces_itself_and_obeys_rules_for_its_name() -> None:
    names: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        names.add(request.headers["User-Agent"])
        return httpx.Response(200, text="User-agent: some-agent\nDisallow: /")

    with pytest.raises(FetchBlockedError, match="robots"):
        make(handler).fetch("https://site.com/")
    assert names == {"some-agent/0.1"}


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(401), FetchBlockedError),
        (httpx.Response(403), FetchBlockedError),
        (httpx.Response(429), FetchBlockedError),
        (httpx.Response(500), FetchFailedError),
        (httpx.Response(200, html="<p>Verify you are human</p>"), FetchBlockedError),
        (httpx.Response(200, html="x" * 6000), FetchFailedError),
        (httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}),
         FetchFailedError),
    ],
)  # fmt: skip
def test_refusals_and_unusable_pages_are_not_worked_around(
    response: httpx.Response, error: type[Exception]
) -> None:
    visits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        visits.append(request.url.path)
        return response

    with pytest.raises(error):
        make(handler).fetch("https://site.com/")
    assert visits == ["/"]


def test_requests_to_one_site_are_spaced_out() -> None:
    sleeps: list[float] = []
    fetcher = make(page, sleeps=sleeps)
    fetcher.fetch("https://site.com/a")
    fetcher.fetch("https://site.com/b")
    # robots.txt goes first, then two pages, one second apart.
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize(
    ("path", "markup", "expected"),
    [
        ("/blog/we-are-growing", "", True),
        ("/2019/03/we-are-growing", "", True),
        ("/we-are-growing", '<meta property="article:published_time" content="2019-03-01">', True),
        ("/we-are-growing", '{"@type": "BlogPosting"}', True),
        ("/", '<meta property="article:published_time" content="2019-03-01">', False),
        ("/about-us", '<meta property="article:published_time" content="2019-03-01">', False),
        ("/blog", '{"@type": "BlogPosting"}', False),
        ("/downtown", '{"@type": "WebPage", "datePublished": "2019-03-01"}', False),
    ],
)
def test_posts_are_told_apart_from_live_pages(path: str, markup: str, expected: bool) -> None:
    assert is_post(markup, f"https://site.com{path}") is expected


def test_url_helpers() -> None:
    assert normalize_url("Site.com/A#top") == "https://site.com/A"
    assert registrable_domain("https://book.shop.co.uk/x") == "shop.co.uk"
