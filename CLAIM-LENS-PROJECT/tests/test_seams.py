"""Seam tests (Master Prompt 11.2 step 4): each module consumes the previous module's output."""
import pytest

from modules.aggregator import aggregate_claims, aggregate_evidence
from modules.nli_verifier import verify_with_nli
from modules.ranker import rank_evidence
from modules.reliability import detect_independence, score_sources
from schemas import (
    Assumption,
    Claim,
    EvidenceDoc,
    IndependenceCluster,
    NLIResult,
    Passage,
    SourceInfo,
    is_valid_id,
)
from tests import fakes
from tests.helpers import load_json, load_list


@pytest.fixture(autouse=True)
def _offline_models(monkeypatch):
    from modules import nli_verifier, ranker

    monkeypatch.setattr(ranker, "_embed", fakes.fake_embed)
    monkeypatch.setattr(nli_verifier, "_probabilities", fakes.fake_nli_probabilities)


def test_s3_docs_to_ranker_passages_reference_known_ids():
    assumptions, docs = load_list("02_assumptions", Assumption), load_list("04_docs", EvidenceDoc)
    passages = rank_evidence(assumptions, docs)
    assert passages
    assert {p.assumption_id for p in passages} <= {a.assumption_id for a in assumptions}
    assert {p.doc_id for p in passages} <= {d.doc_id for d in docs}
    assert all(is_valid_id("passage", p.passage_id) for p in passages)
    assert len({p.passage_id for p in passages}) == len(passages)


def test_s4_passages_to_nli_exactly_one_result_each():
    assumptions = load_list("02_assumptions", Assumption)
    passages = load_list("05_passages", Passage)
    results = verify_with_nli(assumptions, passages)
    assert [r.passage_id for r in results] == [p.passage_id for p in passages]
    assert all(abs(r.p_entailment + r.p_contradiction + r.p_neutral - 1) < 1e-6 for r in results)


def test_s5_docs_to_reliability_one_source_and_one_cluster_each():
    docs = load_list("04_docs", EvidenceDoc)
    assert [s.doc_id for s in score_sources(docs)] == [d.doc_id for d in docs]
    flat = [d for c in detect_independence(docs) for d in c.doc_ids]
    assert sorted(flat) == sorted(d.doc_id for d in docs)
    assert detect_independence([]) == [] and score_sources([]) == []


def test_s6_all_fixtures_to_aggregator_matches_09_verdicts():
    out = aggregate_evidence(
        load_list("02_assumptions", Assumption), load_list("05_passages", Passage),
        load_list("06_nli_results", NLIResult), load_list("07_sources", SourceInfo),
        load_list("08_clusters", IndependenceCluster))
    expected = load_json("09_verdicts")
    assert [v.verdict for v in out] == [e["verdict"] for e in expected["assumption_verdicts"]]
    claims = [Claim("c1", "Company X launched a new AI model in Hyderabad in March 2026.")]
    cv, final = aggregate_claims(claims, load_list("02_assumptions", Assumption), out)
    assert final == expected["final_verdict"] == "SUPPORTED"
    assert [c.verdict for c in cv] == ["SUPPORTED"]
