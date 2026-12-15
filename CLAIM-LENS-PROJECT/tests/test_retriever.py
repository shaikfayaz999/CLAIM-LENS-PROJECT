"""Offline tests for retriever.py: fake providers, temp cache dir, no network, no sleeping."""
import json

import pytest

import config
from modules import retriever as rt
from schemas import Query, make_doc_id

Q1 = Query("c1.a1.q1", "c1.a1", "Company X AI model launch", "keyword")
Q2 = Query("c1.a2.q1", "c1.a2", "Company X launch Hyderabad", "keyword")
QF = Query("c1.a1.q2", "c1.a1", "Company X AI model fact check", "fact_check")
LONG = "Company X announced Model Y at an event in Hyderabad on 12 March 2026. " * 2

TAVILY = {"results": [
    {"title": "Official", "url": "https://www.company-x.com/news/y?utm_source=a", "content": LONG,
     "score": 0.9, "published_date": "2026-03-12T10:00:00Z"},
    {"title": "Tiny", "url": "https://tiny.example/a", "content": "too short"},
    {"title": "Bad", "url": "ftp://x.example/a", "content": LONG},
    {"title": "Raw", "url": "https://news.example.org/story", "content": "snippet",
     "raw_content": LONG + " Extra full text."},
]}
FACTCHECK = {"claims": [{"text": "Company X launched Model Y", "claimant": "A blog",
    "claimReview": [{"publisher": {"name": "FactCheck.org", "site": "factcheck.org"},
                     "url": "https://www.factcheck.org/2026/03/model-y/",
                     "title": "Did Company X launch Model Y?", "textualRating": "True",
                     "reviewDate": "2026-03-15T00:00:00Z"}]}]}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "t")
    monkeypatch.setattr(config, "GOOGLE_FACTCHECK_API_KEY", "g")
    monkeypatch.setattr(config, "FEVER_MODE", False)
    monkeypatch.setattr(config, "RETRIEVAL_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(config, "RETRIEVAL_WORKERS", 1)
    monkeypatch.setattr(rt.time, "sleep", lambda s: None)


def fake_providers(monkeypatch, tavily=TAVILY, factcheck=FACTCHECK):
    calls = {"tavily": [], "factcheck": []}

    def t(query, n, domains):
        calls["tavily"].append((query, n, domains))
        if isinstance(tavily, Exception):
            raise tavily
        return tavily

    def f(query, n):
        calls["factcheck"].append(query)
        if isinstance(factcheck, Exception):
            raise factcheck
        return factcheck

    monkeypatch.setattr(rt, "_tavily_search", t)
    monkeypatch.setattr(rt, "_factcheck_search", f)
    return calls


def test_parse_tavily_filters_and_fields():
    docs = rt.parse_tavily(TAVILY, Q1)
    assert [d.title for d in docs] == ["Official", "Raw"]  # short + non-http dropped
    d = docs[0]
    assert d.doc_id == make_doc_id("https://www.company-x.com/news/y")  # utm_* dropped
    assert d.domain == "company-x.com" and d.published_date == "2026-03-12"
    assert d.retrieved_by == ["c1.a1.q1"] and d.assumption_ids == ["c1.a1"]
    assert docs[1].text.endswith("Extra full text.")  # raw_content preferred over snippet


def test_parse_factcheck_one_doc_per_review():
    docs = rt.parse_factcheck(FACTCHECK, QF)
    assert len(docs) == 1
    d = docs[0]
    assert d.source_kind == "fact_check" and d.fact_check_rating == "True"
    assert d.domain == "factcheck.org" and d.published_date == "2026-03-15"
    assert "Rating by FactCheck.org: True" in d.text


def test_retrieve_merges_duplicates_across_queries(monkeypatch):
    fake_providers(monkeypatch)
    docs = rt.retrieve_evidence([Q1, Q2])
    assert len(docs) == 2  # same two valid URLs found by both queries
    assert {a for d in docs for a in d.assumption_ids} == {"c1.a1", "c1.a2"}
    assert all(d.retrieved_by == ["c1.a1.q1", "c1.a2.q1"] for d in docs)
    assert len({d.doc_id for d in docs}) == len(docs)


def test_fact_check_queries_add_fact_check_docs(monkeypatch):
    calls = fake_providers(monkeypatch)
    docs = rt.retrieve_evidence([Q1, QF])
    assert calls["factcheck"] == [QF.text]  # only fact_check-kind queries hit the API
    assert any(d.source_kind == "fact_check" for d in docs)


def test_cache_avoids_second_call(monkeypatch):
    calls = fake_providers(monkeypatch)
    rt.retrieve_evidence([Q1])
    rt.retrieve_evidence([Q1])
    assert len(calls["tavily"]) == 1
    assert list(config.CACHE_DIR.glob("tavily_*.json"))


def test_cache_can_be_disabled(monkeypatch):
    calls = fake_providers(monkeypatch)
    monkeypatch.setattr(config, "CACHE_ENABLED", False)
    rt.retrieve_evidence([Q1])
    rt.retrieve_evidence([Q1])
    assert len(calls["tavily"]) == 2


def test_failures_retried_then_skipped_never_fatal(monkeypatch):
    calls = fake_providers(monkeypatch, tavily=RuntimeError("503"))
    assert rt.retrieve_evidence([Q1, Q2]) == []
    assert len(calls["tavily"]) == 2 * (config.RETRIEVAL_MAX_RETRIES + 1)


def test_one_bad_provider_does_not_hide_the_other(monkeypatch):
    fake_providers(monkeypatch, tavily=RuntimeError("down"))
    docs = rt.retrieve_evidence([QF])
    assert [d.source_kind for d in docs] == ["fact_check"]


def test_corrupt_cache_is_ignored(monkeypatch):
    fake_providers(monkeypatch)
    rt.retrieve_evidence([Q1])
    for f in config.CACHE_DIR.glob("*.json"):
        f.write_text("{not json")
    assert len(rt.retrieve_evidence([Q1])) == 2


def test_include_domains_respected(monkeypatch):
    q = Query("c1.a1.q1", "c1.a1", "x y z", "official", include_domains=["company-x.com"])
    calls = fake_providers(monkeypatch)
    docs = rt.retrieve_evidence([q])
    assert calls["tavily"][0][2] == ["company-x.com"]
    assert [d.domain for d in docs] == ["company-x.com"]  # news.example.org filtered out


def test_fever_mode_restricts_to_wikipedia_and_skips_factcheck(monkeypatch):
    monkeypatch.setattr(config, "FEVER_MODE", True)
    calls = fake_providers(monkeypatch)
    rt.retrieve_evidence([QF])
    assert calls["tavily"][0][2] == ["en.wikipedia.org"] and calls["factcheck"] == []


def test_no_keys_or_no_queries_returns_empty(monkeypatch):
    calls = fake_providers(monkeypatch)
    assert rt.retrieve_evidence([]) == []
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    monkeypatch.setattr(config, "GOOGLE_FACTCHECK_API_KEY", "")
    assert rt.retrieve_evidence([Q1]) == [] and calls["tavily"] == []


def test_inputs_not_mutated_and_order_deterministic(monkeypatch):
    fake_providers(monkeypatch)
    q = Query("c1.a1.q1", "c1.a1", "x y z", "keyword")
    before = json.dumps(q.__dict__, sort_keys=True)
    a = rt.retrieve_evidence([q, Q2])
    b = rt.retrieve_evidence([q, Q2])
    assert [d.doc_id for d in a] == [d.doc_id for d in b]
    assert json.dumps(q.__dict__, sort_keys=True) == before


def test_factcheck_http_call_shape(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return FACTCHECK

    import requests

    def fake_get(url, params, timeout):
        seen.update(url=url, params=params, timeout=timeout)
        return Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    assert rt._factcheck_search("q", 3) == FACTCHECK
    assert seen["params"]["key"] == "g" and seen["params"]["pageSize"] == 3
    assert seen["url"] == config.GOOGLE_FACTCHECK_URL


def test_domain_of():
    assert rt.domain_of("https://www.bbc.co.uk/news/x") == "bbc.co.uk"
    assert rt.domain_of("https://pib.gov.in/a") == "pib.gov.in"
    assert rt.domain_of("not a url") == ""


@pytest.mark.live
def test_live_tavily():  # excluded by default; needs TAVILY_API_KEY
    docs = rt.retrieve_evidence([Q1], max_results_per_query=2)
    assert docs and all(d.url.startswith("http") for d in docs)
