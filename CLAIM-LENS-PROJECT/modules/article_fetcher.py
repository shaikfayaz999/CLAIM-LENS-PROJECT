"""URL -> article text (v2 extension: lets the user paste a link instead of text).

STATUS: Prototype (unit-tested offline with fake HTTP responses; not yet run on live websites).

Input : a URL (or any text; `resolve_input` decides which it is).
Output: FetchedArticle (title, clean body text, site name, published date) or ArticleFetchError.
Used by: investigation.py (URL input) and news_sources.py (body text for GDELT hits).
Must NOT: judge the article. It only downloads and cleans text.

Technique (same idea as the news-please project, without its heavy dependencies): download the
page with `requests`, drop scripts / navigation / footers, prefer paragraphs inside <article>, and
read the title and date from Open-Graph / schema.org meta tags. Only the standard library parses
the HTML.

Safety (the server fetches URLs that a user types, so this guards against SSRF):
* only http / https; every host (and every redirect hop) must resolve to a PUBLIC IP;
* the body is capped at config.ARTICLE_FETCH_MAX_BYTES while streaming;
* only text-like content types are accepted.
Limitation: DNS can change between our check and the real connection (DNS rebinding). The
server binds to localhost by default and is meant for one user; do not expose it to the internet.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import config
from schemas_ext import FetchedArticle

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg",
              "iframe", "button", "select", "template"}
_DATE_META = ("article:published_time", "og:published_time", "datepublished", "pubdate",
              "publishdate", "date", "dc.date", "dc.date.issued", "parsely-pub-date")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_OK_TYPES = ("text/html", "application/xhtml", "text/plain", "application/xml", "text/xml")


class ArticleFetchError(Exception):
    """The page could not be fetched or no article text was found (message is user-readable)."""


# --------------------------------------------------------------------------- #
# deciding whether the input is a URL
# --------------------------------------------------------------------------- #
def is_url(text: str) -> bool:
    """True when the whole input is a single http(s) URL (no spaces)."""
    return bool(_URL_RE.match((text or "").strip()))


# --------------------------------------------------------------------------- #
# network safety
# --------------------------------------------------------------------------- #
def check_public_url(url: str) -> None:
    """Raise ArticleFetchError unless `url` is http(s) and every resolved address is public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ArticleFetchError("Only http:// and https:// links are supported.")
    host = parts.hostname
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ArticleFetchError(f"Could not find the website '{host}'.") from exc
    if not infos:
        raise ArticleFetchError(f"Could not find the website '{host}'.")
    for info in infos:
        address = info[4][0].split("%")[0]
        if not ipaddress.ip_address(address).is_global:
            raise ArticleFetchError("That address points to a private or local network; "
                                    "only public websites can be fetched.")


def _download(url: str) -> tuple[str, str]:
    """Return (final_url, html). Follows redirects manually so every hop is checked."""
    import requests

    headers = {"User-Agent": config.ARTICLE_USER_AGENT,
               "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5"}
    current = url
    for _ in range(config.ARTICLE_FETCH_MAX_REDIRECTS + 1):
        check_public_url(current)
        try:
            resp = requests.get(current, headers=headers, allow_redirects=False, stream=True,
                                timeout=config.ARTICLE_FETCH_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise ArticleFetchError(
                f"Could not download the page ({type(exc).__name__}).") from exc
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise ArticleFetchError("The website redirected without saying where.")
                current = urljoin(current, location)
                continue
            if resp.status_code >= 400:
                raise ArticleFetchError(f"The website answered with error {resp.status_code}.")
            ctype = (resp.headers.get("Content-Type") or "text/html").lower()
            if not any(t in ctype for t in _OK_TYPES):
                kind = ctype.split(";")[0]
                raise ArticleFetchError(f"That link is not a web page (type: {kind}).")
            raw = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                raw.extend(chunk)
                if len(raw) > config.ARTICLE_FETCH_MAX_BYTES:
                    break
            encoding = resp.encoding if resp.encoding and "charset" in ctype else None
            html = bytes(raw[: config.ARTICLE_FETCH_MAX_BYTES]).decode(encoding or "utf-8",
                                                                      errors="replace")
            return current, html
        finally:
            resp.close()
    raise ArticleFetchError("Too many redirects.")


# --------------------------------------------------------------------------- #
# HTML -> article
# --------------------------------------------------------------------------- #
class _ArticleParser(HTMLParser):
    """Collects title, meta tags and paragraph text (inside <article> and anywhere)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title_tag = ""
        self.h1 = ""
        self.time_datetime = ""
        self.article_paras: list[str] = []
        self.all_paras: list[str] = []
        self._skip = 0
        self._article = 0
        self._in_title = False
        self._in_h1 = False
        self._para: list[str] | None = None

    # --- helpers
    def _end_para(self) -> None:
        if self._para is None:
            return
        text = " ".join("".join(self._para).split())
        self._para = None
        if len(text) >= config.ARTICLE_MIN_PARAGRAPH_CHARS:
            self.all_paras.append(text)
            if self._article:
                self.article_paras.append(text)

    # --- HTMLParser hooks
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key and a.get("content") and key not in self.meta:
                self.meta[key] = a["content"].strip()
            return
        if tag == "time" and a.get("datetime") and not self.time_datetime:
            self.time_datetime = a["datetime"].strip()
        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "article":
            self._article += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "h1" and not self.h1:
            self._in_h1 = True
        elif tag in ("p", "li", "blockquote") or (
                tag == "div" and a.get("itemprop") == "articleBody"):
            self._end_para()
            self._para = []
        elif tag == "br" and self._para is not None:
            self._para.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "article":
            self._end_para()
            self._article = max(0, self._article - 1)
        elif tag == "title":
            self._in_title = False
        elif tag == "h1":
            self._in_h1 = False
        elif tag in ("p", "li", "blockquote", "div"):
            self._end_para()

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title_tag += data
        if self._in_h1:
            self.h1 += data
        if self._para is not None:
            self._para.append(data)

    def close(self) -> None:
        super().close()
        self._end_para()


def _iso_date(value: str) -> str | None:
    match = _ISO_DATE_RE.search(value or "")
    if not match:
        return None
    year, month, day = (int(x) for x in match.groups())
    return f"{year:04d}-{month:02d}-{day:02d}" if 1 <= month <= 12 and 1 <= day <= 31 else None


def parse_article(html: str, url: str) -> FetchedArticle:
    """Extract a FetchedArticle from raw HTML (ArticleFetchError when there is no article)."""
    parser = _ArticleParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:  # malformed HTML must not crash the caller
        logger.warning("HTML parse problem for %s: %s", url, exc)
    article_chars = sum(len(p) for p in parser.article_paras)
    enough = article_chars >= config.ARTICLE_MIN_TEXT_CHARS
    paras = parser.article_paras if enough else parser.all_paras
    seen: set[str] = set()
    unique = [p for p in paras if not (p in seen or seen.add(p))]
    text = "\n\n".join(unique)
    if len(text) < config.ARTICLE_MIN_TEXT_CHARS:
        raise ArticleFetchError("Could not find article text on that page "
                                "(it may need JavaScript, a login or a subscription).")
    truncated = len(text) > config.ARTICLE_MAX_CHARS
    title = (parser.meta.get("og:title") or parser.meta.get("twitter:title")
             or " ".join(parser.h1.split()) or " ".join(parser.title_tag.split()) or url)
    published = None
    for key in _DATE_META:
        published = _iso_date(parser.meta.get(key, ""))
        if published:
            break
    published = published or _iso_date(parser.time_datetime)
    return FetchedArticle(
        url=url, title=title[:300], text=text[: config.ARTICLE_MAX_CHARS],
        site_name=parser.meta.get("og:site_name") or None, published_date=published,
        truncated=truncated)


def fetch_article(url: str) -> FetchedArticle:
    """Download `url` and return the cleaned article (raises only ArticleFetchError)."""
    url = (url or "").strip()
    if not is_url(url):
        raise ArticleFetchError("That does not look like a web link (it must start with http:// "
                                "or https://).")
    try:
        final_url, html = _download(url)
        article = parse_article(html, final_url)
    except ArticleFetchError:
        raise
    except Exception as exc:  # anything unexpected is reported, not raised through
        logger.exception("unexpected error fetching %s", url)
        raise ArticleFetchError(
            f"Unexpected problem reading that page ({type(exc).__name__}).") from exc
    logger.info("fetched %s -> %d chars", final_url, len(article.text))
    return article


def resolve_input(raw: str) -> tuple[str, FetchedArticle | None]:
    """Turn user input into the text to analyse.

    A single URL is fetched and returned as "<title>\\n\\n<body>" together with the FetchedArticle;
    anything else is returned unchanged with None. Raises ArticleFetchError for a bad URL.
    """
    raw = (raw or "").strip()
    if not is_url(raw):
        return raw, None
    article = fetch_article(raw)
    return f"{article.title}\n\n{article.text}", article


if __name__ == "__main__":
    import sys

    config.setup_logging()
    target = sys.argv[1] if len(sys.argv) > 1 else "https://www.example.com/"
    try:
        art = fetch_article(target)
        print(art.title, "|", art.published_date, "|", len(art.text), "chars")  # noqa: T201
    except ArticleFetchError as err:
        print("ERROR:", err)  # noqa: T201
