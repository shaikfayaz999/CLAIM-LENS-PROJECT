"""Multi-source evidence retrieval: Tavily + Google Fact Check (Phase 5, Section 8.3).

STATUS: Prototype (unit-tested offline with fake providers; not yet run against the live APIs).

Input : list[Query].  Output: list[EvidenceDoc].  Used by: ranker.rank_evidence.
Must NOT: score, filter by truth, or assume retrieved evidence is true.

* Tavily is the primary search for every query (honouring Query.include_domains).
* Google Fact Check Tools is auxiliary and used for queries of kind "fact_check": each claim
  review becomes one EvidenceDoc with source_kind="fact_check" and the rating stored.
* Results are de-duplicated by canonical URL (query ids and assumption ids are merged).
* Provider responses are cached in data/cache/; failures are retried with backoff and a query
  that still fails is logged and skipped (never fatal).
* config.FEVER_MODE restricts Tavily to en.wikipedia.org and disables Google Fact Check.
* v2 extension: when config.NEWS_SOURCES_ENABLED (default on), every query is also sent to the
  free GDELT / RSS sources in modules/news_sources.py. Their docs are ordinary EvidenceDocs and
  are merged with the others by canonical URL; with them enabled, retrieval works even without
  API keys.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
from urllib.parse import urlsplit

import config
from schemas import EvidenceDoc, Query, make_doc_id

logger = logging.getLogger(__name__)

_extractor: Any = None  # lazily created tldextract extractor (offline: bundled suffix list)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def domain_of(url: str) -> str:
    """Registered domain of a URL (bbc.co.uk, news.gov.in), via tldextract; '' if unparseable."""
    global _extractor
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return ""
    try:
        if _extractor is None:
            import tldextract

            _extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
        ext = _extractor(url)
        registered = getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain
        return (registered or host).lower()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("tldextract failed for %s: %s", url, exc)
        return host[4:] if host.startswith("www.") else host


def _clip(text: str) -> str:
    return " ".join((text or "").split())[: config.DOC_MAX_CHARS]


def _cache_path(provider: str, payload: dict[str, Any]) -> Any:
    key = hashlib.sha1(json.dumps([provider, payload], sort_keys=True).encode()).hexdigest()
    return config.CACHE_DIR / f"{provider}_{key[:20]}.json"


def _cached_call(provider: str, payload: dict[str, Any], fetch: Callable[[], Any]) -> Any:
    """Return cached provider JSON, else fetch (retries + backoff) and cache it; None on failure."""
    path = _cache_path(provider, payload)
    if config.CACHE_ENABLED and path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("corrupt cache file %s ignored", path.name)
    attempts = config.RETRIEVAL_MAX_RETRIES + 1
    for attempt in range(1, attempts + 1):
        try:
            data = fetch()
            if config.CACHE_ENABLED:
                try:
                    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(data), encoding="utf-8")
                    tmp.replace(path)
                except OSError as exc:
                    logger.warning("could not write cache: %s", exc)
            return data
        except Exception as exc:
            logger.warning("%s call failed (attempt %d/%d): %s", provider, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(config.RETRIEVAL_BACKOFF_SECONDS * attempt)
    logger.error("%s gave up for payload %s", provider, payload)
    return None


# --------------------------------------------------------------------------- #
# providers (network lives ONLY in these two functions)
# --------------------------------------------------------------------------- #
def _tavily_search(query: str, max_results: int, include_domains: list[str]) -> dict[str, Any]:
    """Call Tavily. Raises on failure (callers retry)."""
    from tavily import TavilyClient

    kwargs: dict[str, Any] = {
        "query": query,
        "max_results": max_results,
        "search_depth": config.TAVILY_SEARCH_DEPTH,
        "include_raw_content": config.TAVILY_INCLUDE_RAW_CONTENT,
    }
    if include_domains:
        kwargs["include_domains"] = include_domains
    return TavilyClient(api_key=config.TAVILY_API_KEY).search(**kwargs)


def _factcheck_search(query: str, max_results: int) -> dict[str, Any]:
    """Call the Google Fact Check Tools API (claims:search). Raises on failure."""
    import requests

    resp = requests.get(
        config.GOOGLE_FACTCHECK_URL,
        params={"query": query, "key": config.GOOGLE_FACTCHECK_API_KEY,
                "languageCode": "en", "pageSize": max_results},
        timeout=config.REQUEST_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- #
# response -> EvidenceDoc
# --------------------------------------------------------------------------- #
def parse_tavily(data: dict[str, Any], query: Query) -> list[EvidenceDoc]:
    """Convert a Tavily response into EvidenceDocs linked to `query`."""
    docs: list[EvidenceDoc] = []
    for r in (data or {}).get("results", []) or []:
        url = (r.get("url") or "").strip()
        text = _clip(r.get("raw_content") or r.get("content") or "")
        if not url.startswith(("http://", "https://")) or len(text) < config.MIN_DOC_CHARS:
            continue
        published = r.get("published_date")
        docs.append(EvidenceDoc(
            doc_id=make_doc_id(url), url=url, title=" ".join((r.get("title") or url).split()),
            domain=domain_of(url), text=text, source_kind="web",
            retrieved_by=[query.query_id], assumption_ids=[query.assumption_id],
            published_date=str(published)[:10] if published else None,
            metadata={"provider": "tavily", "score": r.get("score")},
        ))
    return docs


def parse_factcheck(data: dict[str, Any], query: Query) -> list[EvidenceDoc]:
    """Convert a Fact Check API response: every claim review becomes one EvidenceDoc."""
    docs: list[EvidenceDoc] = []
    for claim in (data or {}).get("claims", []) or []:
        for review in claim.get("claimReview", []) or []:
            url = (review.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            publisher = (review.get("publisher") or {}).get("name") or ""
            rating = review.get("textualRating") or None
            parts = [f"Claim reviewed: {claim.get('text', '')}".strip()]
            if claim.get("claimant"):
                parts.append(f"Claimant: {claim['claimant']}.")
            if review.get("title"):
                parts.append(f"Review title: {review['title']}.")
            if rating:
                parts.append(f"Rating by {publisher or 'the fact-checker'}: {rating}.")
            docs.append(EvidenceDoc(
                doc_id=make_doc_id(url), url=url, title=review.get("title") or url,
                domain=domain_of(url),
                text=_clip(" ".join(parts)), source_kind="fact_check",
                retrieved_by=[query.query_id], assumption_ids=[query.assumption_id],
                published_date=(review.get("reviewDate") or "")[:10] or None,
                fact_check_rating=rating,
                metadata={"provider": "google_factcheck", "publisher": publisher},
            ))
    return docs


# --------------------------------------------------------------------------- #
# per-query retrieval and merging
# --------------------------------------------------------------------------- #
def _docs_for_query(query: Query, max_results: int) -> list[EvidenceDoc]:
    """All docs for one query. Never raises."""
    docs: list[EvidenceDoc] = []
    domains = list(query.include_domains)
    if config.FEVER_MODE:
        domains = list(config.FEVER_ALLOWED_DOMAINS)

    if config.TAVILY_API_KEY:
        data = _cached_call(
            "tavily", {"q": query.text, "n": max_results, "d": domains,
                       "depth": config.TAVILY_SEARCH_DEPTH,
                       "raw": config.TAVILY_INCLUDE_RAW_CONTENT},
            lambda: _tavily_search(query.text, max_results, domains))
        if data is not None:
            found = parse_tavily(data, query)
            if domains:  # respect include_domains even if the provider ignored it
                found = [d for d in found if any(d.domain == x or d.domain.endswith("." + x)
                                                 for x in map(str.lower, domains))]
            docs.extend(found)
    else:
        logger.warning("TAVILY_API_KEY not set; skipping web search for %s", query.query_id)

    if query.kind == "fact_check" and not config.FEVER_MODE and config.GOOGLE_FACTCHECK_API_KEY:
        data = _cached_call("factcheck", {"q": query.text, "n": max_results},
                            lambda: _factcheck_search(query.text, max_results))
        if data is not None:
            docs.extend(parse_factcheck(data, query))

    if config.NEWS_SOURCES_ENABLED and not config.FEVER_MODE:  # v2: free GDELT + RSS sources
        try:
            from modules import news_sources  # lazy: news_sources imports helpers from this file

            docs.extend(news_sources.search_news(query))
        except Exception as exc:
            logger.warning("news sources failed for %s: %s", query.query_id, exc)
    return docs


def merge_docs(docs: list[EvidenceDoc]) -> list[EvidenceDoc]:
    """De-duplicate by doc_id (canonical URL), merging query and assumption ids. Pure."""
    merged: dict[str, EvidenceDoc] = {}
    for d in docs:
        cur = merged.get(d.doc_id)
        if cur is None:
            merged[d.doc_id] = EvidenceDoc(**{**d.__dict__, "retrieved_by": list(d.retrieved_by),
                                               "assumption_ids": list(d.assumption_ids),
                                               "metadata": dict(d.metadata)})
            continue
        cur.retrieved_by = list(dict.fromkeys(cur.retrieved_by + d.retrieved_by))
        cur.assumption_ids = list(dict.fromkeys(cur.assumption_ids + d.assumption_ids))
        if d.source_kind == "fact_check":
            cur.source_kind = "fact_check"
            cur.fact_check_rating = cur.fact_check_rating or d.fact_check_rating
        if len(d.text) > len(cur.text):
            cur.text = d.text
        cur.published_date = cur.published_date or d.published_date
    return list(merged.values())


def retrieve_evidence(
    queries: list[Query], max_results_per_query: int = config.MAX_RESULTS_PER_QUERY
) -> list[EvidenceDoc]:
    """Retrieve evidence documents for all queries.

    Input : queries from assumptions.generate_queries.
    Output: unique EvidenceDocs (by canonical URL) in first-seen order; [] when nothing could be
            retrieved. Never raises; a failing query is logged and skipped.
    """
    if not queries or max_results_per_query < 1:
        return []
    free_sources = config.NEWS_SOURCES_ENABLED and not config.FEVER_MODE
    if not (config.TAVILY_API_KEY or config.GOOGLE_FACTCHECK_API_KEY or free_sources):
        logger.warning("no retrieval API keys configured (see .env.example); no evidence")
        return []

    def run(q: Query) -> list[EvidenceDoc]:
        try:
            return _docs_for_query(q, max_results_per_query)
        except Exception as exc:
            logger.warning("query %s failed: %s", q.query_id, exc)
            return []

    with ThreadPoolExecutor(max_workers=max(1, config.RETRIEVAL_WORKERS)) as pool:
        per_query = list(pool.map(run, queries))  # map keeps query order -> deterministic
    docs = merge_docs([d for group in per_query for d in group])
    logger.info("retrieve_evidence -> %d doc(s) from %d query(ies)", len(docs), len(queries))
    return docs


if __name__ == "__main__":
    config.setup_logging()
    demo = [Query("c1.a1.q1", "c1.a1", "Chandrayaan-3 landing date", "keyword"),
            Query("c1.a1.q2", "c1.a1", "Chandrayaan-3 landing date fact check", "fact_check")]
    for doc in retrieve_evidence(demo):
        print(doc.doc_id, doc.source_kind, doc.domain, doc.url)  # noqa: T201
