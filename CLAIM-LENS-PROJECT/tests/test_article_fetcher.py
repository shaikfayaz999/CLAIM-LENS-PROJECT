"""Offline tests for modules/article_fetcher.py (fake DNS and fake HTTP; no network)."""
import socket

import pytest

from modules import article_fetcher as af

PARA = ("This is a long enough paragraph about the launch of a new AI model in Hyderabad, "
        "attended by researchers, journalists and several local officials. ")
HTML = f"""<html><head><title>Fallback title</title>
<meta property="og:title" content="Company X launches Model Y">
<meta property="og:site_name" content="The Daily Example">
<meta property="article:published_time" content="2026-03-12T10:15:00+05:30">
</head><body>
<nav><p>{PARA} (navigation junk that must be ignored)</p></nav>
<header><h1>Site header</h1></header>
<article><h1>Company X launches Model Y</h1>
<p>{PARA}</p><p>{PARA.replace("launch", "release")}</p><p>short</p>
<script>var x = "{PARA}";</script>
</article>
<aside><p>{PARA} (related links junk)</p></aside>
<footer><p>{PARA} (footer junk)</p></footer></body></html>"""


def public_dns(monkeypatch, ip="93.184.216.34"):
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))])


class FakeResp:
    def __init__(self, status=200, body=HTML, headers=None):
        self.status_code = status
        self._body = body.encode()
        self.headers = {"Content-Type": "text/html; charset=utf-8", **(headers or {})}
        self.encoding = "utf-8"

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def close(self):
        pass


def fake_get(monkeypatch, *responses):
    import requests

    queue = list(responses)
    calls = []

    def get(url, **kw):
        calls.append(url)
        return queue.pop(0)

    monkeypatch.setattr(requests, "get", get)
    return calls


# ---------- is_url / resolve_input ----------
@pytest.mark.parametrize("text,expected", [
    ("https://example.com/a?b=1", True), ("http://x.org", True), ("  https://x.org/p  ", True),
    ("see https://x.org", False), ("ftp://x.org", False), ("example.com", False), ("", False),
])
def test_is_url(text, expected):
    assert af.is_url(text) is expected


def test_resolve_input_passes_plain_text_through():
    assert af.resolve_input("  Paris is in France.  ") == ("Paris is in France.", None)


# ---------- parsing ----------
def test_parse_article_extracts_clean_text_and_metadata():
    art = af.parse_article(HTML, "https://example.com/a")
    assert art.title == "Company X launches Model Y"
    assert art.site_name == "The Daily Example"
    assert art.published_date == "2026-03-12"
    assert "navigation junk" not in art.text and "footer junk" not in art.text
    assert "related links junk" not in art.text and "var x" not in art.text
    assert art.text.count("\n\n") == 1  # two real paragraphs, "short" dropped
    assert not art.truncated


def test_parse_falls_back_to_all_paragraphs_without_article_tag():
    body = "".join(f"<p>{PARA}{i}</p>" for i in range(5))
    art = af.parse_article(f"<html><title>T</title><body>{body}</body></html>", "https://x.org/")
    assert art.title == "T" and art.text.count("\n\n") == 4


def test_parse_rejects_pages_without_article_text():
    with pytest.raises(af.ArticleFetchError, match="Could not find article text"):
        af.parse_article("<html><body><p>hi</p></body></html>", "https://x.org/")


def test_parse_truncates_long_text(monkeypatch):
    monkeypatch.setattr(af.config, "ARTICLE_MAX_CHARS", 300)
    body = "".join(f"<p>{PARA}{i}</p>" for i in range(10))
    art = af.parse_article(f"<body>{body}</body>", "https://x.org/")
    assert art.truncated and len(art.text) == 300


def test_dates_are_validated():
    assert af._iso_date("2026-13-40") is None
    assert af._iso_date("published 2026-03-12T10:00") == "2026-03-12"
    assert af._iso_date("") is None


# ---------- SSRF protection ----------
@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"])
def test_private_addresses_are_blocked(monkeypatch, ip):
    public_dns(monkeypatch, ip)
    with pytest.raises(af.ArticleFetchError, match="private or local"):
        af.check_public_url("https://evil.example/")


def test_non_http_schemes_are_blocked():
    with pytest.raises(af.ArticleFetchError, match="http"):
        af.check_public_url("file:///etc/passwd")


def test_unknown_host_message(monkeypatch):
    def boom(*a, **k):
        raise socket.gaierror("nope")

    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with pytest.raises(af.ArticleFetchError, match="Could not find the website"):
        af.check_public_url("https://does-not-exist.invalid/")


# ---------- download ----------
def test_fetch_article_happy_path(monkeypatch):
    public_dns(monkeypatch)
    fake_get(monkeypatch, FakeResp())
    art = af.fetch_article("https://example.com/news/1")
    assert art.title == "Company X launches Model Y" and art.url == "https://example.com/news/1"


def test_redirect_to_private_address_is_blocked(monkeypatch):
    answers = iter(["93.184.216.34", "127.0.0.1"])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers), 80))])
    fake_get(monkeypatch, FakeResp(302, "", {"Location": "http://localhost/admin"}))
    with pytest.raises(af.ArticleFetchError, match="private or local"):
        af.fetch_article("https://example.com/redirect")


def test_redirect_is_followed_and_final_url_reported(monkeypatch):
    public_dns(monkeypatch)
    calls = fake_get(monkeypatch, FakeResp(301, "", {"Location": "/final"}), FakeResp())
    art = af.fetch_article("https://example.com/old")
    assert calls == ["https://example.com/old", "https://example.com/final"]
    assert art.url == "https://example.com/final"


def test_too_many_redirects(monkeypatch):
    public_dns(monkeypatch)
    fake_get(monkeypatch, *[FakeResp(302, "", {"Location": "/again"}) for _ in range(20)])
    with pytest.raises(af.ArticleFetchError, match="Too many redirects"):
        af.fetch_article("https://example.com/loop")


def test_http_error_and_wrong_content_type(monkeypatch):
    public_dns(monkeypatch)
    fake_get(monkeypatch, FakeResp(404, ""))
    with pytest.raises(af.ArticleFetchError, match="404"):
        af.fetch_article("https://example.com/missing")
    fake_get(monkeypatch, FakeResp(200, "%PDF", {"Content-Type": "application/pdf"}))
    with pytest.raises(af.ArticleFetchError, match="not a web page"):
        af.fetch_article("https://example.com/file.pdf")


def test_body_size_is_capped(monkeypatch):
    public_dns(monkeypatch)
    monkeypatch.setattr(af.config, "ARTICLE_FETCH_MAX_BYTES", 500)
    big = "<article>" + f"<p>{PARA}</p>" * 100 + "</article>"
    fake_get(monkeypatch, FakeResp(200, big))
    with pytest.raises(af.ArticleFetchError):  # cut after ~500 bytes -> too little text
        af.fetch_article("https://example.com/huge")


def test_network_error_is_wrapped(monkeypatch):
    import requests

    public_dns(monkeypatch)

    def get(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(af.ArticleFetchError, match="Could not download"):
        af.fetch_article("https://example.com/")


def test_bad_input_to_fetch_article():
    with pytest.raises(af.ArticleFetchError, match="http"):
        af.fetch_article("not a link")


def test_resolve_input_url_builds_analysis_text(monkeypatch):
    public_dns(monkeypatch)
    fake_get(monkeypatch, FakeResp())
    text, art = af.resolve_input("https://example.com/news/1")
    assert text.startswith("Company X launches Model Y\n\n") and art is not None
