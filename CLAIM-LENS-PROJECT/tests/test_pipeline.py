"""Scenario tests for the full pipeline with offline doubles (see tests/fakes.py)."""
import pipeline
from schemas import AggregationConfig
from tests import fakes
from tests.helpers import seam_problems

OFFICIAL = "https://pib.gov.in/pressrelease/model-y"  # suffix rule -> tier 1
NEWS = "https://www.thehindu.com/tech/model-y"  # listed -> tier 2
OTHER_NEWS = "https://www.ndtv.com/tech/model-y"  # listed -> tier 2, independent text
BLOG = "https://someblog.example/post"  # unknown -> tier 4


def run(monkeypatch, docs, text=fakes.CLAIM, cfg=None):
    fakes.install(monkeypatch, docs)
    result = pipeline.verify_claim(text, cfg=cfg)
    assert seam_problems(result) == []
    assert "errors" not in result.debug
    return result


def test_two_copies_of_one_press_release_count_as_one_origin(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE),
            fakes.make_doc(NEWS, fakes.ANNOUNCE + " (via)")]
    r = run(monkeypatch, docs)
    assert r.final_verdict == "SUPPORTED"
    assert len(r.clusters) == 1 and sorted(r.clusters[0].doc_ids) == sorted(d.doc_id for d in docs)
    assert all("2 documents from 1 independent origin" in v.explanation
               for v in r.assumption_verdicts)
    assert r.clusters[0].representative_doc_id == docs[0].doc_id  # tier 1 wins


def test_denial_from_official_source_refutes(monkeypatch):
    r = run(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.DENIAL)])
    assert r.final_verdict == "REFUTED"
    assert any(v.verdict == "REFUTED" for v in r.assumption_verdicts)
    assert "Contribution: -" in r.explanation


def test_no_evidence_is_unverified(monkeypatch):
    r = run(monkeypatch, [])
    assert r.final_verdict == "UNVERIFIED"
    assert all(v.reason_code == "INSUFFICIENT_EVIDENCE" for v in r.assumption_verdicts)
    assert "none retrieved or none relevant" in r.explanation


def test_irrelevant_evidence_is_unverified_not_refuted(monkeypatch):
    r = run(monkeypatch, [fakes.make_doc(OFFICIAL, "Heavy rain is forecast over the coastal "
                                                    "districts through the weekend and beyond.")])
    assert r.final_verdict == "UNVERIFIED"  # off-topic text is filtered by ranking or by NLI
    assert all(v.reason_code == "INSUFFICIENT_EVIDENCE" for v in r.assumption_verdicts)


def test_only_a_weak_blog_is_unverified(monkeypatch):
    r = run(monkeypatch, [fakes.make_doc(BLOG, fakes.ANNOUNCE)])
    assert r.final_verdict == "UNVERIFIED"
    assert r.sources[0].tier == 4


def test_equal_strength_conflict_is_unresolved(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE), fakes.make_doc(OTHER_NEWS.replace(
        "ndtv.com", "reuters.com"), fakes.DENIAL.replace("Company X", "Company X Ltd"))]
    cfg = AggregationConfig(use_reliability=False)  # equal weights -> equal strength
    r = run(monkeypatch, docs, cfg=cfg)
    assert r.final_verdict in ("UNVERIFIED", "REFUTED")  # never SUPPORTED while contested
    assert r.final_verdict != "SUPPORTED"


def test_copied_low_tier_denial_does_not_overturn_official_confirmation(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)]
    docs += [fakes.make_doc(f"https://blog{i}.example/p", fakes.DENIAL) for i in range(4)]
    r = run(monkeypatch, docs)
    # the four denials are separate domains but weak (tier 4, weight 0.3): they must not
    # outvote the single tier-1 confirmation into REFUTED
    assert r.final_verdict != "REFUTED"


def test_ablation_config_changes_the_result(monkeypatch):
    docs = [fakes.make_doc(BLOG, fakes.ANNOUNCE)]
    assert run(monkeypatch, docs).final_verdict == "UNVERIFIED"
    no_rel = AggregationConfig(use_reliability=False)
    assert run(monkeypatch, docs, cfg=no_rel).final_verdict == "SUPPORTED"


def test_pipeline_is_deterministic(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE), fakes.make_doc(OTHER_NEWS, fakes.ANNOUNCE)]
    a, b = run(monkeypatch, docs), run(monkeypatch, docs)
    a.debug, b.debug = {}, {}  # timings differ
    assert a == b


def test_every_failing_stage_degrades_gracefully(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)]
    for name in ("generate_assumptions", "generate_queries", "rank_evidence", "verify_with_nli",
                 "score_sources", "detect_independence", "aggregate_evidence"):
        fakes.install(monkeypatch, docs)

        def boom(*_a, **_k):
            raise RuntimeError("stage down")

        monkeypatch.setattr(pipeline, name, boom)
        r = pipeline.verify_claim(fakes.CLAIM)
        assert r.final_verdict in ("UNVERIFIED", "SUPPORTED"), name
        assert name in r.debug["errors"], name
        assert r.explanation, name
