"""Offline tests for reliability.py (tiers + independence)."""
import json

import pytest

import config
from modules import reliability as rel
from schemas import EvidenceDoc, IndependenceCluster
from tests.helpers import load_list

TXT = "Company X announced Model Y at an event in Hyderabad on 12 March 2026."


def doc(i: int, domain: str, text: str = "", kind: str = "web") -> EvidenceDoc:
    return EvidenceDoc(doc_id=f"{i:012x}", url=f"https://{domain}/{i}", title=f"t{i}",
                       domain=domain, text=text or f"unique text number {i} about topic {i * 7}",
                       source_kind=kind)  # type: ignore[arg-type]


CFG = json.load(open(config.SOURCE_TIERS_PATH, encoding="utf-8"))


@pytest.mark.parametrize(
    "domain,fact_check,tier",
    [
        ("who.int", False, 1),
        ("www.WHO.int", False, 1),  # www + case ignored
        ("reuters.com", False, 2),
        ("news.bbc.co.uk", False, 2),  # parent-domain match
        ("en.wikipedia.org", False, 2),
        ("altnews.in", False, 3),
        ("pib.gov.in", False, 1),  # suffix rule
        ("mit.edu", False, 2),
        ("dept.ac.in", False, 2),
        ("random-blog.example", False, 4),  # unknown default
        ("random-site.example", True, 3),  # fact-check default
        ("facebook.com", True, 4),  # explicit domain rule beats the fact-check default
        ("", False, 4),
    ],
)
def test_classify_domain(domain, fact_check, tier):
    assert rel.classify_domain(domain, fact_check, CFG)[0] == tier


def test_longest_suffix_wins():
    cfg = {"suffix_rules": {".in": 4, ".gov.in": 1}}
    assert rel.classify_domain("x.gov.in", False, cfg)[0] == 1


def test_suffix_needs_label_boundary():
    # "notgov.in" must not match ".gov.in"
    assert rel.classify_domain("notgov.in", False, CFG)[0] == 4


def test_score_sources_one_per_doc_weights_from_json_and_reasons():
    docs = [doc(1, "who.int"), doc(2, "reuters.com"), doc(3, "altnews.in"), doc(4, "blog.example")]
    out = rel.score_sources(docs)
    assert [s.doc_id for s in out] == [d.doc_id for d in docs]
    assert [s.tier for s in out] == [1, 2, 3, 4]
    assert [s.weight for s in out] == [1.0, 0.8, 0.9, 0.3]
    assert all(s.reason for s in out)


def test_score_sources_deduplicates_doc_ids_and_handles_empty():
    d = doc(1, "who.int")
    assert len(rel.score_sources([d, d])) == 1
    assert rel.score_sources([]) == []


def test_missing_json_degrades_to_tier4_with_fallback_weight(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SOURCE_TIERS_PATH", tmp_path / "nope.json")
    s = rel.score_sources([doc(1, "who.int")])[0]
    assert s.tier == 4 and s.weight == config.FALLBACK_TIER_WEIGHTS[4]


def test_weights_follow_json_not_python(monkeypatch, tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"tier_weights": {"1": 0.5}, "domains": {"a.example": 1}}))
    monkeypatch.setattr(config, "SOURCE_TIERS_PATH", p)
    assert rel.score_sources([doc(1, "a.example")])[0].weight == 0.5


def test_fixture_docs_match_appendix_b_scenario():
    docs = load_list("04_docs", EvidenceDoc)
    clusters = rel.detect_independence(docs)
    assert len(clusters) == 1
    assert sorted(clusters[0].doc_ids) == sorted(d.doc_id for d in docs)
    assert "near-duplicate" in clusters[0].reason


def test_every_doc_in_exactly_one_cluster_singletons_included():
    docs = [doc(1, "a.example", TXT), doc(2, "b.example", TXT + " (copy)"),
            doc(3, "c.example"), doc(4, "d.example")]
    clusters = rel.detect_independence(docs)
    flat = sorted(d for c in clusters for d in c.doc_ids)
    assert flat == sorted(d.doc_id for d in docs)
    assert [len(c.doc_ids) for c in clusters] == [2, 1, 1]
    assert [c.cluster_id for c in clusters] == ["k1", "k2", "k3"]
    assert clusters[1].reason == "independent origin"


def test_unrelated_texts_stay_independent():
    docs = [doc(1, "a.example", "The monsoon reached Kerala earlier than the forecast this year."),
            doc(2, "b.example", "Quarterly revenue grew nine percent on strong cloud demand.")]
    assert len(rel.detect_independence(docs)) == 2


def test_same_registered_domain_collapses_even_with_different_text():
    docs = [doc(1, "news.bbc.co.uk"), doc(2, "www.bbc.co.uk"), doc(3, "other.example")]
    clusters = rel.detect_independence(docs)
    assert len(clusters) == 2 and len(clusters[0].doc_ids) == 2
    assert "same registered domain (bbc.co.uk)" in clusters[0].reason


def test_representative_is_best_tier_then_longest_text():
    best = doc(1, "blog.example", TXT)
    official = doc(2, "pib.gov.in", TXT + " (PIB)")
    clusters = rel.detect_independence([best, official])
    assert clusters[0].representative_doc_id == official.doc_id
    # same tier -> longest text wins
    a, b = doc(3, "x.example", TXT), doc(4, "y.example", TXT + " (extra)")
    assert rel.detect_independence([a, b])[0].representative_doc_id == b.doc_id


def test_transitive_chain_merges_into_one_cluster():
    base = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    a = doc(1, "a.example", base)
    b = doc(2, "b.example", base + " november")
    c = doc(3, "c.example", base + " november oscar")
    assert len(rel.detect_independence([a, b, c])) == 1


def test_empty_and_duplicate_inputs():
    assert rel.detect_independence([]) == []
    d = doc(1, "a.example")
    clusters = rel.detect_independence([d, d])
    assert len(clusters) == 1 and clusters[0].doc_ids == [d.doc_id]


def test_empty_text_docs_do_not_crash_or_merge():
    docs = [EvidenceDoc(f"{i:012x}", f"https://s{i}.example/", "t", f"s{i}.example", "")
            for i in range(3)]
    assert len(rel.detect_independence(docs)) == 3


def test_deterministic_and_does_not_mutate_input():
    docs = [doc(1, "a.example", TXT), doc(2, "b.example", TXT), doc(3, "c.example")]
    snapshot = [(d.doc_id, d.text, d.domain) for d in docs]
    first = rel.detect_independence(docs)
    assert first == rel.detect_independence(docs)
    assert snapshot == [(d.doc_id, d.text, d.domain) for d in docs]
    assert all(isinstance(c, IndependenceCluster) for c in first)


def test_hashing_failure_degrades_to_singletons(monkeypatch):
    def boom(_docs):
        raise RuntimeError("datasketch broke")

    monkeypatch.setattr(rel, "_text_pairs", boom)
    docs = [doc(1, "a.example", TXT), doc(2, "b.example", TXT)]
    assert len(rel.detect_independence(docs)) == 2


def test_shingles():
    assert rel.shingles("") == set()
    assert rel.shingles("one two three") == {"one two three"}
    assert len(rel.shingles("a b c d e f g")) == 3
    assert rel.shingles("A, b! c d e f") == rel.shingles("a b c d e f")


def test_registered_domain():
    assert rel.registered_domain("news.bbc.co.uk") == "bbc.co.uk"
    assert rel.registered_domain("www.reuters.com") == "reuters.com"
    assert rel.registered_domain("") == ""
