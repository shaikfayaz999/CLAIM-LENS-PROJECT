"""Offline tests for modules/news_sources.py, source_scoring.py and the retriever hook."""
import json

import pytest

import config
from modules import news_sources as ns
from modules import retriever, source_scoring
from schemas import EvidenceDoc, Query, SourceInfo, make_doc_id

Q = Query("c1.a1.q1", "c1.a1", "Company X launched a new AI model in Hyderabad", "keyword")
TITLE = "Company X launches new AI model at Hyderabad event with researchers"

GDELT_JSON = {"articles": [
    {"url": "https://www.reuters.com/tech/x-model", "title": TITLE, "seendate": "20260312T101500Z",
     "domain": "reuters.com", "language": "English", "sourcecountry": "India"},
    {"url": "https://blog.example.org/post", "title": "short", "seendate": "20260312T101500Z"},
    {"url": "not-a-url", "title": TITLE},
]}

RSS2 = """<?xml version="1.0"?><rss version="2.0"><channel><title>Feed</title>
<item><title>Company X unveils AI model in Hyderabad</title>
<link>https://www.thehindu.com/news/x-model/article1.ece</link>
<description>&lt;p&gt;The firm showed its new AI model to developers in Hyderabad.
&lt;/p&gt;</description>
<pubDate>Thu, 12 Mar 2026 10:15:00 +0530</pubDate></item>
<item><title>Cricket final results</title><link>https://www.thehindu.com/sport/c.ece</link>
<description>Nothing related here at all.</description></item></channel></rss>"""

ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<title>Atom: Company X AI model</title><link href="https://example.org/atom/1"/>
<summary>Hyderabad launch of an AI model by Company X.</summary>
<updated>2026-03-12T10:00:00Z</updated></entry></feed>"""

RDF = """<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
xmlns="http://purl.org/rss/1.0/"><item>
<title>RDF: AI model from Company X in Hyderabad</title>
<link>https://example.org/rdf/1</link><description>Details of the model.</description>
</item></rdf:RDF>"""


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "NEWS_SOURCES_ENABLED", True)
    monkeypatch.setattr(config, "CACHE_ENABLED", False)
    monkeypatch.setattr(config, "GDELT_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(config, "RETRIEVAL_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(ns, "_feed_cache", {"at": 0.0, "items": [], "ok": 0, "failed": 0})


class Resp:
    def __init__(self, payload="", status=200):
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.status_code = status
        self.encoding = "utf-8"

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield self.text.encode()

    def close(self):
        pass


# ---------- helpers ----------
def test_key_terms_drop_stop_and_loaded_words():
    assert ns.key_terms("The hoax that Company X launched a fake AI model in Hyderabad") == [
        "company", "launched", "model", "hyderabad"]
    assert ns.key_terms("Company Company X model", 2) == ["company", "model"]
    assert ns.key_terms("") == []


def test_iso_from_handles_both_date_styles():
    assert ns._iso_from("Thu, 12 Mar 2026 10:15:00 +0530") == "2026-03-12"
    assert ns._iso_from("2026-03-12T10:00:00Z") == "2026-03-12"
    assert ns._iso_from("garbage") is None and ns._iso_from("") is None


# ---------- GDELT ----------
def test_parse_gdelt_keeps_only_valid_titled_articles():
    docs = ns.parse_gdelt(GDELT_JSON, Q)
    assert len(docs) == 1
    d = docs[0]
    assert d.doc_id == make_doc_id(d.url) and d.domain == "reuters.com"
    assert d.published_date == "2026-03-12" and d.metadata["provider"] == "gdelt"
    assert d.retrieved_by == ["c1.a1.q1"] and d.assumption_ids == ["c1.a1"]


def test_gdelt_docs_fetches_body_for_top_hits(monkeypatch):
    import requests

    seen = {}

    def get(url, params=None, **kw):
        seen["params"] = params
        return Resp(GDELT_JSON)

    monkeypatch.setattr(requests, "get", get)
    body = {"text": "Full article body about the launch.", "published_date": "2026-03-13"}
    monkeypatch.setattr(ns, "_article_body", lambda url: body)
    docs = ns._gdelt_docs(Q)
    assert docs[0].text.startswith(TITLE) and "Full article body" in docs[0].text
    assert docs[0].metadata["body"] == "fetched"
    assert "sourcelang:english" in seen["params"]["query"]
    assert seen["params"]["mode"] == "ArtList" and seen["params"]["format"] == "json"


def test_gdelt_keeps_title_when_body_unavailable(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp(GDELT_JSON))
    monkeypatch.setattr(ns, "_article_body", lambda url: {"error": "404"})
    docs = ns._gdelt_docs(Q)
    assert docs[0].text == TITLE


def test_gdelt_only_for_configured_query_kinds_and_enough_terms(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("must not call GDELT"))
    assert ns._gdelt_docs(Query("c1.a1.q2", "c1.a1", "Company X AI model", "official")) == []
    assert ns._gdelt_docs(Query("c1.a1.q3", "c1.a1", "Paris", "keyword")) == []


def test_gdelt_retries_with_fewer_terms_when_empty(monkeypatch):
    import requests

    calls = []

    def get(url, params=None, **kw):
        calls.append(params["query"])
        return Resp("") if len(calls) == 1 else Resp(GDELT_JSON)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(ns, "_article_body", lambda url: {})
    q = Query("c1.a1.q1", "c1.a1", "Company launched model Hyderabad event researchers", "keyword")
    assert len(ns._gdelt_docs(q)) == 1
    assert len(calls) == 2 and len(calls[1].split()) < len(calls[0].split())


def test_gdelt_non_json_is_a_failure_not_a_crash(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp("Please limit requests"))
    assert ns._gdelt_docs(Q) == []


def test_gdelt_throttle_spaces_calls(monkeypatch):
    sleeps = []
    monkeypatch.setattr(config, "GDELT_MIN_INTERVAL_SECONDS", 5.0)
    monkeypatch.setattr(ns.time, "sleep", sleeps.append)
    monkeypatch.setattr(ns, "_gdelt_last_call", ns.time.monotonic())
    ns._gdelt_throttle()
    assert sleeps and 0 < sleeps[0] <= 5.0


# ---------- RSS ----------
def test_parse_feed_rss2_atom_and_rdf():
    rss = ns.parse_feed(RSS2, "Feed")
    assert [i["title"] for i in rss][0] == "Company X unveils AI model in Hyderabad"
    assert "<p>" not in rss[0]["summary"] and rss[0]["published"].startswith("Thu, 12 Mar")
    atom = ns.parse_feed(ATOM, "A")
    assert atom[0]["link"] == "https://example.org/atom/1" and "Hyderabad" in atom[0]["summary"]
    assert ns.parse_feed(RDF, "R")[0]["link"] == "https://example.org/rdf/1"


def test_parse_feed_rejects_entity_declarations():
    bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><rss><channel/></rss>'
    with pytest.raises(ValueError, match="entities"):
        ns.parse_feed(bomb, "bad")


def test_match_items_needs_enough_terms_and_ranks_by_hits():
    items = ns.parse_feed(RSS2, "Feed") + ns.parse_feed(ATOM, "A")
    terms = ns.key_terms(Q.text)
    best = ns.match_items(items, terms, 5)
    assert [i["link"] for i in best][0].startswith("https://www.thehindu.com/news/x-model")
    assert all("cricket" not in i["title"].lower() for i in best)
    assert ns.match_items(items, [], 5) == []
    assert len(ns.match_items(items, terms, 1)) == 1


def test_feed_items_cached_and_failures_skipped(monkeypatch):
    import requests

    feeds = [{"name": "ok", "url": "https://a.example/rss", "kind": "news"},
             {"name": "dead", "url": "https://b.example/rss", "kind": "news"}]
    monkeypatch.setattr(ns, "load_feed_list", lambda: feeds)
    calls = []

    def get(url, **kw):
        calls.append(url)
        if "b.example" in url:
            raise requests.ConnectionError("down")
        return Resp(RSS2)

    monkeypatch.setattr(requests, "get", get)
    items = ns.feed_items()
    assert len(items) == 2 and ns.feed_status() == {"ok": 1, "failed": 1, "items": 2}
    ns.feed_items()  # served from memory
    assert len(calls) == 2
    ns.feed_items(force=True)
    assert len(calls) == 4


def test_rss_docs_build_evidence(monkeypatch):
    monkeypatch.setattr(ns, "feed_items", lambda: [
        {**i, "kind": "news"} for i in ns.parse_feed(RSS2, "The Hindu")])
    docs = ns._rss_docs(Q)
    assert len(docs) == 1
    d = docs[0]
    assert d.domain == "thehindu.com" and d.published_date == "2026-03-12"
    assert d.metadata == {"provider": "rss", "feed": "The Hindu", "feed_kind": "news"}
    assert "<p>" not in d.text


def test_shipped_feed_list_is_valid_json():
    feeds = ns.load_feed_list()
    assert len(feeds) >= 20
    assert all(f["name"] and f["url"].startswith("https://") for f in feeds)
    assert {f["kind"] for f in feeds} <= {"news", "official", "fact_check"}


# ---------- search_news switches ----------
def test_search_news_respects_switches(monkeypatch):
    monkeypatch.setattr(ns, "_gdelt_docs", lambda q: [EvidenceDoc("a" * 12, "https://g.example/1",
                                                                  "t", "g.example", "x" * 50)])
    monkeypatch.setattr(ns, "_rss_docs", lambda q: [EvidenceDoc("b" * 12, "https://r.example/1",
                                                               "t", "r.example", "x" * 50)])
    assert len(ns.search_news(Q)) == 2
    monkeypatch.setattr(config, "GDELT_ENABLED", False)
    assert [d.domain for d in ns.search_news(Q)] == ["r.example"]
    monkeypatch.setattr(config, "NEWS_SOURCES_ENABLED", False)
    assert ns.search_news(Q) == []
    monkeypatch.setattr(config, "NEWS_SOURCES_ENABLED", True)
    monkeypatch.setattr(config, "FEVER_MODE", True)
    assert ns.search_news(Q) == []


def test_search_news_never_raises(monkeypatch):
    def boom(q):
        raise RuntimeError("x")

    monkeypatch.setattr(ns, "_gdelt_docs", boom)
    monkeypatch.setattr(ns, "_rss_docs", boom)
    assert ns.search_news(Q) == []


# ---------- retriever integration ----------
def test_retriever_uses_free_sources_without_any_api_key(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    monkeypatch.setattr(config, "GOOGLE_FACTCHECK_API_KEY", "")
    doc = EvidenceDoc(make_doc_id("https://r.example/1"), "https://r.example/1", "t", "r.example",
                      "x" * 60, retrieved_by=["c1.a1.q1"], assumption_ids=["c1.a1"])
    monkeypatch.setattr(ns, "search_news", lambda q: [doc])
    out = retriever.retrieve_evidence([Q])
    assert [d.url for d in out] == ["https://r.example/1"]


def test_retriever_merges_duplicates_across_providers(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "key")
    url = "https://www.reuters.com/tech/x-model"
    tav = EvidenceDoc(make_doc_id(url), url, "t", "reuters.com", "tavily text " * 10,
                      retrieved_by=["c1.a1.q1"], assumption_ids=["c1.a1"])
    gd = EvidenceDoc(make_doc_id(url), url, "t", "reuters.com", "gdelt " * 30,
                     retrieved_by=["c1.a1.q2"], assumption_ids=["c1.a2"])
    monkeypatch.setattr(retriever, "_cached_call", lambda *a, **k: {"results": []})
    monkeypatch.setattr(retriever, "parse_tavily", lambda d, q: [tav])
    monkeypatch.setattr(ns, "search_news", lambda q: [gd])
    out = retriever.retrieve_evidence([Q])
    assert len(out) == 1
    assert sorted(out[0].assumption_ids) == ["c1.a1", "c1.a2"]  # merged by canonical URL


def test_retriever_without_keys_or_free_sources_still_returns_nothing(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    monkeypatch.setattr(config, "GOOGLE_FACTCHECK_API_KEY", "")
    monkeypatch.setattr(config, "NEWS_SOURCES_ENABLED", False)
    assert retriever.retrieve_evidence([Q]) == []


# ---------- source scoring ----------
def test_source_scores_follow_tier_weights():
    docs = [EvidenceDoc("a" * 12, "https://reuters.com/x", "t", "reuters.com", "x" * 50),
            EvidenceDoc("b" * 12, "http://blog.example.com/p", "t", "blog.example.com", "x" * 50,
                        source_kind="fact_check", fact_check_rating="False",
                        metadata={"provider": "google_factcheck"}),
            EvidenceDoc("c" * 12, "https://isro.gov.in/n", "t", "isro.gov.in", "x" * 50)]
    infos = [SourceInfo("a" * 12, "reuters.com", 2, 0.8, "listed domain reuters.com"),
             SourceInfo("b" * 12, "blog.example.com", 4, 0.3, "unknown or weak source (default)"),
             SourceInfo("c" * 12, "isro.gov.in", 1, 1.0, "listed domain isro.gov.in")]
    s = source_scoring.score_sources_0_100(docs, infos)
    assert [x.score for x in s] == [80, 27, 100]  # blog: 30 - 3 for plain http
    assert s[0].label == "Established news" and s[2].label == "Primary / official"
    assert any("Insecure" in r for r in s[1].reasons)
    assert any("rated 'False'" in r for r in s[1].reasons)
    assert any("google_factcheck" in r for r in s[1].reasons)


def test_summarise_by_domain_groups_and_sorts():
    docs = [EvidenceDoc(c * 12, f"https://{d}/{c}", "t", d, "x" * 50)
            for c, d in (("a", "reuters.com"), ("b", "reuters.com"), ("c", "x.example.com"))]
    infos = [SourceInfo(d.doc_id, d.domain, 2 if "reuters" in d.domain else 4,
                        0.8 if "reuters" in d.domain else 0.3, "r") for d in docs]
    summary = source_scoring.summarise_by_domain(source_scoring.score_sources_0_100(docs, infos))
    assert [(g["domain"], g["documents"]) for g in summary] == [("reuters.com", 2),
                                                                ("x.example.com", 1)]


def test_score_clamped_to_0_100(monkeypatch):
    info = SourceInfo("a" * 12, "x.com", 4, 0.0, "r")
    d = EvidenceDoc("a" * 12, "http://x.com", "t", "x.com", "x" * 50)
    assert source_scoring.score_sources_0_100([d], [info])[0].score == 0
