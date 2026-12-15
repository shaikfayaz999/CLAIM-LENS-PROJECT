"""Free multi-source news search: GDELT + curated RSS feeds (v2 extension to retrieval).

STATUS: Prototype (unit-tested offline with fake HTTP; not yet run against the live services).

Input : one Query (and a result limit).
Output: list[EvidenceDoc] (source_kind="web", metadata.provider = "gdelt" | "rss").
Used by: retriever.py, which merges these docs with Tavily / Fact Check results by canonical URL.
Must NOT (Master Prompt 8.3): score, filter by truth, or assume retrieved evidence is true. It only
discovers candidate documents; reliability is applied later by reliability.py / source_scoring.py.

Sources (both free, no API key; no new dependency, only `requests` and the standard library):
* GDELT DOC 2.0 API - a global news index. It returns titles and URLs only, so the body text of the
  first few hits is downloaded with article_fetcher. Calls are spaced out (GDELT throttles bursts).
* RSS / Atom feeds listed in data/news_feeds.json - each feed is read once per
  config.RSS_CACHE_TTL_SECONDS; items are kept when they contain enough of the query's key terms.
  A feed that fails is logged and skipped.

Small process-level state (allowed exception to "no globals"): the GDELT call timestamp and the
in-memory feed cache, both guarded by locks.
"""
from __future__ import annotations

import dataclasses
import email.utils
import html
import json
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import config
from modules.article_fetcher import ArticleFetchError, fetch_article
from modules.retriever import _cached_call, _clip, domain_of
from schemas import EvidenceDoc, Query, make_doc_id

logger = logging.getLogger(__name__)

_STOP = frozenset(
    "a an the in at on of to and or is was were are be been it its for with as by from that this "
    "these those has have had will would can could not no but about after before into over under "
    "than then there their they he she his her who whom which what when where why how also".split())
_TAG_RE = re.compile(r"<[^>]+>")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_GDELT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})")

_gdelt_lock = threading.Lock()
_gdelt_last_call = 0.0
_feed_lock = threading.Lock()
_feed_cache: dict[str, Any] = {"at": 0.0, "items": [], "ok": 0, "failed": 0}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def key_terms(text: str, limit: int | None = None) -> list[str]:
    """Distinct content words of `text` in order (no stop words, no verdict-loaded words)."""
    biased = set(config.BIASED_QUERY_WORDS)
    seen: list[str] = []
    for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if (len(tok) >= config.NEWS_MIN_TERM_CHARS and tok not in _STOP and tok not in biased
                and tok not in seen):
            seen.append(tok)
    return seen[:limit] if limit else seen


def _plain(text: str) -> str:
    """HTML snippet -> plain text."""
    return " ".join(html.unescape(_TAG_RE.sub(" ", text or "")).split())


def _iso_from(value: str) -> str | None:
    """RFC-822 or ISO date string -> 'YYYY-MM-DD' (None if unreadable)."""
    value = (value or "").strip()
    if not value:
        return None
    match = _ISO_DATE_RE.search(value)
    if match:
        return match.group(0)
    try:
        return email.utils.parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return None


# --------------------------------------------------------------------------- #
# GDELT
# --------------------------------------------------------------------------- #
def _gdelt_throttle() -> None:
    """Sleep so that GDELT calls are at least GDELT_MIN_INTERVAL_SECONDS apart (thread-safe)."""
    global _gdelt_last_call
    with _gdelt_lock:
        wait = config.GDELT_MIN_INTERVAL_SECONDS - (time.monotonic() - _gdelt_last_call)
        if wait > 0:
            time.sleep(wait)
        _gdelt_last_call = time.monotonic()


def _gdelt_fetch(terms: list[str]) -> dict[str, Any]:
    """Call the GDELT DOC 2.0 API. Raises on failure (the caller retries)."""
    import requests

    _gdelt_throttle()
    resp = requests.get(
        config.GDELT_URL,
        params={"query": " ".join(terms) + " sourcelang:english", "mode": "ArtList",
                "format": "json", "maxrecords": config.GDELT_MAX_RECORDS,
                "timespan": config.GDELT_TIMESPAN, "sort": "HybridRel"},
        headers={"User-Agent": config.ARTICLE_USER_AGENT},
        timeout=config.REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    if not resp.text.strip():
        return {}  # GDELT answers an empty body when nothing matches
    try:
        return resp.json()
    except ValueError as exc:
        raise RuntimeError(f"GDELT returned non-JSON (rate limited?): {resp.text[:80]!r}") from exc


def parse_gdelt(data: dict[str, Any], query: Query) -> list[EvidenceDoc]:
    """GDELT ArtList JSON -> title-only EvidenceDocs linked to `query`."""
    docs: list[EvidenceDoc] = []
    for art in (data or {}).get("articles", []) or []:
        url = (art.get("url") or "").strip()
        title = " ".join((art.get("title") or "").split())
        if not url.startswith(("http://", "https://")) or len(title) < config.MIN_DOC_CHARS:
            continue
        seen = _GDELT_DATE_RE.match(art.get("seendate") or "")
        docs.append(EvidenceDoc(
            doc_id=make_doc_id(url), url=url, title=title, domain=domain_of(url) or
            (art.get("domain") or "").lower(), text=_clip(title), source_kind="web",
            retrieved_by=[query.query_id], assumption_ids=[query.assumption_id],
            published_date="-".join(seen.groups()) if seen else None,
            metadata={"provider": "gdelt", "language": art.get("language"),
                      "sourcecountry": art.get("sourcecountry")}))
    return docs


def _article_body(url: str) -> dict[str, Any]:
    """Cached article download; failures are cached too (no retries for dead links)."""
    def fetch() -> dict[str, Any]:
        try:
            return dataclasses.asdict(fetch_article(url))
        except ArticleFetchError as exc:
            return {"error": str(exc)}

    return _cached_call("article", {"url": url}, fetch) or {"error": "unavailable"}


def _add_body(doc: EvidenceDoc) -> EvidenceDoc:
    """Replace a title-only doc's text by title + article body when the page can be read."""
    body = _article_body(doc.url)
    text = body.get("text")
    if not text:
        return doc
    return dataclasses.replace(
        doc, text=_clip(f"{doc.title}. {text}"),
        published_date=doc.published_date or body.get("published_date"),
        metadata={**doc.metadata, "body": "fetched"})


def _gdelt_docs(query: Query) -> list[EvidenceDoc]:
    if query.kind not in config.GDELT_QUERY_KINDS:
        return []
    terms = key_terms(query.text, config.GDELT_MAX_TERMS)
    if len(terms) < 2:
        return []
    data = _cached_call("gdelt", {"t": terms, "n": config.GDELT_MAX_RECORDS},
                        lambda: _gdelt_fetch(terms))
    docs = parse_gdelt(data or {}, query)
    if not docs and len(terms) > 3 and data is not None:  # too strict: retry with fewer terms
        short = terms[:3]
        data = _cached_call("gdelt", {"t": short, "n": config.GDELT_MAX_RECORDS},
                            lambda: _gdelt_fetch(short))
        docs = parse_gdelt(data or {}, query)
    head, tail = docs[: config.GDELT_FETCH_TEXT_TOP], docs[config.GDELT_FETCH_TEXT_TOP:]
    return [_add_body(d) for d in head] + tail


# --------------------------------------------------------------------------- #
# RSS / Atom
# --------------------------------------------------------------------------- #
def load_feed_list() -> list[dict[str, str]]:
    """Read data/news_feeds.json; [] (logged) when unreadable."""
    try:
        data = json.loads(config.NEWS_FEEDS_PATH.read_text(encoding="utf-8"))
        feeds = [f for f in data.get("feeds", []) if f.get("url", "").startswith("http")]
        return feeds
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("cannot read %s (%s); RSS disabled", config.NEWS_FEEDS_PATH, exc)
        return []


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_feed(xml_text: str, feed_name: str) -> list[dict[str, str]]:
    """RSS 2.0 / RSS 1.0 (RDF) / Atom -> items with title, link, summary, published."""
    if re.search(r"<!ENTITY", xml_text or "", re.IGNORECASE):  # XML entity-bomb guard
        raise ValueError("feed rejected: it declares XML entities")
    root = ET.fromstring(xml_text)
    items: list[dict[str, str]] = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        fields: dict[str, str] = {}
        for child in node:
            name = _local(child.tag)
            if name == "link":
                fields.setdefault("link", (child.get("href") or child.text or "").strip())
            elif name == "title":
                fields.setdefault("title", _plain(child.text or ""))
            elif name in ("description", "summary", "content", "encoded"):
                fields.setdefault("summary", _plain(child.text or ""))
            elif name in ("pubdate", "published", "updated", "date"):
                fields.setdefault("published", (child.text or "").strip())
        if fields.get("link", "").startswith(("http://", "https://")) and fields.get("title"):
            items.append({"title": fields["title"], "link": fields["link"],
                          "summary": fields.get("summary", ""),
                          "published": fields.get("published", ""), "feed": feed_name})
    return items


def _fetch_feed(feed: dict[str, str]) -> list[dict[str, str]]:
    """Download and parse one feed. Raises on failure (the caller counts it)."""
    import requests

    resp = requests.get(feed["url"], headers={"User-Agent": config.ARTICLE_USER_AGENT},
                        timeout=config.REQUEST_TIMEOUT_SECONDS, stream=True)
    try:
        resp.raise_for_status()
        raw = b"".join(resp.iter_content(chunk_size=65536))[: config.RSS_MAX_BYTES]
    finally:
        resp.close()
    items = parse_feed(raw.decode(resp.encoding or "utf-8", errors="replace"), feed["name"])
    for item in items:
        item["kind"] = feed.get("kind", "news")
    return items


def feed_items(force: bool = False) -> list[dict[str, str]]:
    """All items of all feeds, cached in memory for config.RSS_CACHE_TTL_SECONDS."""
    with _feed_lock:
        fresh = time.monotonic() - _feed_cache["at"] < config.RSS_CACHE_TTL_SECONDS
        if fresh and not force and _feed_cache["at"] > 0:
            return list(_feed_cache["items"])
        feeds = load_feed_list()

        def one(feed: dict[str, str]) -> list[dict[str, str]] | None:
            try:
                return _fetch_feed(feed)
            except Exception as exc:  # network, XML, HTTP status ... never fatal
                logger.debug("feed %s failed: %s", feed.get("name"), exc)
                return None

        with ThreadPoolExecutor(max_workers=max(1, config.RSS_FEED_WORKERS)) as pool:
            results = list(pool.map(one, feeds))
        items = [i for r in results if r for i in r]
        ok = sum(1 for r in results if r is not None)
        _feed_cache.update(at=time.monotonic(), items=items, ok=ok, failed=len(feeds) - ok)
        logger.info("RSS: %d/%d feeds read, %d item(s)", ok, len(feeds), len(items))
        return list(items)


def feed_status() -> dict[str, int]:
    """How many feeds worked the last time they were read (for the UI)."""
    with _feed_lock:
        return {"ok": int(_feed_cache["ok"]), "failed": int(_feed_cache["failed"]),
                "items": len(_feed_cache["items"])}


def match_items(items: list[dict[str, str]], terms: list[str], limit: int) -> list[dict[str, str]]:
    """Items containing at least RSS_MIN_TERM_MATCHES of the key terms, best matches first."""
    if not terms:
        return []
    need = min(config.RSS_MIN_TERM_MATCHES, len(terms))
    scored: list[tuple[int, int, dict[str, str]]] = []
    for pos, item in enumerate(items):
        words = set(key_terms(f"{item['title']} {item['summary']}"))
        hits = sum(1 for t in terms if t in words)
        if hits >= need:
            scored.append((-hits, pos, item))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:limit]]


def _rss_docs(query: Query) -> list[EvidenceDoc]:
    terms = key_terms(query.text, 8)
    docs: list[EvidenceDoc] = []
    for item in match_items(feed_items(), terms, config.RSS_MAX_ITEMS_PER_QUERY):
        text = _clip(f"{item['title']}. {item['summary']}" if item["summary"] else item["title"])
        if len(text) < config.MIN_DOC_CHARS:
            continue
        docs.append(EvidenceDoc(
            doc_id=make_doc_id(item["link"]), url=item["link"], title=item["title"],
            domain=domain_of(item["link"]), text=text, source_kind="web",
            retrieved_by=[query.query_id], assumption_ids=[query.assumption_id],
            published_date=_iso_from(item["published"]),
            metadata={"provider": "rss", "feed": item["feed"], "feed_kind": item.get("kind")}))
    return docs


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def search_news(query: Query) -> list[EvidenceDoc]:
    """Candidate documents for one query from GDELT and the RSS feeds. Never raises."""
    if not config.NEWS_SOURCES_ENABLED or config.FEVER_MODE:
        return []
    docs: list[EvidenceDoc] = []
    for enabled, name, fn in ((config.GDELT_ENABLED, "gdelt", _gdelt_docs),
                              (config.RSS_ENABLED, "rss", _rss_docs)):
        if not enabled:
            continue
        try:
            found = fn(query)
            logger.debug("%s -> %d doc(s) for %s", name, len(found), query.query_id)
            docs.extend(found)
        except Exception as exc:
            logger.warning("%s search failed for %s: %s", name, query.query_id, exc)
    return docs


if __name__ == "__main__":
    config.setup_logging()
    demo = Query("c1.a1.q1", "c1.a1", "Chandrayaan-3 landing south pole", "keyword")
    for d in search_news(demo):
        print(d.metadata.get("provider"), d.domain, d.url)  # noqa: T201
