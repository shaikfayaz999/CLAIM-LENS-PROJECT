"""Must stay green on main (Master Prompt Section 11.2): the whole pipeline runs end to end.

External dependencies (LLM, search, SBERT, NLI) are replaced by the offline doubles in
tests/fakes.py; everything else (parsing, ranking windows, reliability, independence, aggregation,
explanation, orchestration) is the real code.
"""
import pipeline
from schemas import FinalResult
from tests import fakes
from tests.helpers import seam_problems

TEXT = fakes.CLAIM
DOCS = [
    fakes.make_doc("https://pib.gov.in/pressrelease/model-y", fakes.ANNOUNCE, "PIB: Model Y"),
    fakes.make_doc("https://www.thehindu.com/tech/model-y", fakes.ANNOUNCE + " (The Hindu)",
                   "The Hindu: Model Y launched"),
]


def test_pipeline_runs_end_to_end(monkeypatch):
    fakes.install(monkeypatch, DOCS)
    r = pipeline.verify_claim(TEXT)
    assert isinstance(r, FinalResult)
    assert r.final_verdict == "SUPPORTED"
    assert r.claims and r.assumptions and r.queries and r.docs and r.passages and r.nli_results
    assert seam_problems(r) == []
    assert "FINAL VERDICT: SUPPORTED" in r.explanation
    assert "errors" not in r.debug and "extract_claims" in r.debug["timings_s"]


def test_empty_input_is_unverified_not_a_crash(monkeypatch):
    fakes.install(monkeypatch, DOCS)
    r = pipeline.verify_claim("")
    assert r.final_verdict == "UNVERIFIED" and r.claims == []
    assert "FINAL VERDICT: UNVERIFIED" in r.explanation


def test_failing_stage_degrades_to_unverified(monkeypatch):
    fakes.install(monkeypatch, DOCS)

    def boom(*_a, **_k):
        raise RuntimeError("network down")

    monkeypatch.setattr(pipeline, "retrieve_evidence", boom)
    r = pipeline.verify_claim(TEXT)
    assert r.final_verdict == "UNVERIFIED" and "retrieve_evidence" in r.debug["errors"]
