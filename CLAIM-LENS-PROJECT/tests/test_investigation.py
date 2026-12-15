"""Tests for investigation.py: article score, follow-ups, the multi-round loop (offline doubles)."""
import json

import pytest

import config
import investigation as inv
from modules import llm_client
from modules.article_fetcher import ArticleFetchError
from schemas import Assumption, ClaimVerdict, EvidenceDoc, Query
from schemas_ext import AssumptionNode, FetchedArticle, to_dict
from tests import fakes
from tests.helpers import seam_problems

OFFICIAL = "https://pib.gov.in/pressrelease/model-y"  # suffix rule -> tier 1, weight 1.0


def cv(*verdicts):
    return [ClaimVerdict(f"c{i + 1}", v, []) for i, v in enumerate(verdicts)]


# --------------------------------------------------------------------------- #
# article score (the 70% rule)
# --------------------------------------------------------------------------- #
def test_score_passes_at_or_above_threshold_without_refutations():
    s = inv.compute_article_score(cv(*["SUPPORTED"] * 7, *["UNVERIFIED"] * 3))
    assert (s.status, s.supported_percent, s.threshold_percent) == ("PASS", 70.0, 70.0)


def test_score_just_below_threshold_is_not_verified():
    s = inv.compute_article_score(cv(*["SUPPORTED"] * 2, "UNVERIFIED"))  # 66.7%
    assert s.status == "NOT_VERIFIED" and s.refuted == 0 and "does not mean" in s.reason


def test_any_refuted_claim_fails_even_above_threshold():
    s = inv.compute_article_score(cv(*["SUPPORTED"] * 9, "REFUTED"))  # 90% supported
    assert s.status == "FAIL" and s.supported_percent == 90.0 and "fails" in s.reason


def test_score_with_no_claims_is_not_verified():
    s = inv.compute_article_score([])
    assert (s.status, s.total_claims, s.supported_percent) == ("NOT_VERIFIED", 0, 0.0)


def test_score_threshold_can_be_overridden():
    assert inv.compute_article_score(cv("SUPPORTED", "UNVERIFIED"), 0.5).status == "PASS"
    assert config.ARTICLE_PASS_THRESHOLD == 0.70  # the team's rule


# --------------------------------------------------------------------------- #
# follow-up suggestions
# --------------------------------------------------------------------------- #
def asm(aid="c1.a1", text="Acme opened a plant in Pune."):
    return Assumption(aid, aid.split(".")[0], text)


def test_parse_followup_accepts_object_and_rejects_garbage():
    raw = json.dumps({"queries": ["acme plant", {"text": "Acme press release", "kind": "official"}],
                      "sub_assumptions": [{"text": "Acme opened a plant."}, "junk"]})
    queries, subs = inv.parse_followup("noise " + raw + " noise")
    assert queries == [("acme plant", "keyword"), ("Acme press release", "official")]
    assert subs == [{"text": "Acme opened a plant."}]
    assert inv.parse_followup("not json") is None
    assert inv.parse_followup("[1, 2]") is None


def test_followup_queries_are_new_neutral_and_continue_numbering():
    a = asm()
    previous = [Query("c1.a1.q1", "c1.a1", "Acme plant Pune"),
                Query("c1.a1.q2", "c1.a1", "Acme plant Pune official", "official")]
    pairs = [("Acme plant Pune", "keyword"),  # repeat of an old query
             ("Acme plant Pune hoax", "keyword"),  # presupposes a verdict
             ("Acme new factory opening Pune", "natural"),
             ("Acme Pune plant fact check", "fact_check")]
    out = inv.build_followup_queries(pairs, a, previous, 3)
    assert [q.query_id for q in out] == ["c1.a1.q3", "c1.a1.q4"]
    assert [q.text for q in out] == ["Acme new factory opening Pune", "Acme Pune plant fact check"]


def test_fallback_followups_work_without_an_llm_and_are_neutral():
    pairs = inv.fallback_followup_queries(asm())
    assert {k for k, _ in pairs} == {"keyword", "natural", "official", "fact_check"}
    queries, subs = inv.suggest_followups(asm(), "INSUFFICIENT_EVIDENCE", [], [asm()])
    assert queries and subs == []  # no LLM -> templates only, no sub-assumptions
    assert all(inv.is_neutral(q.text) for q in queries)


def test_subassumptions_need_two_parts_and_skip_duplicates():
    parent = asm()
    one = [{"text": "Acme opened a plant."}]
    assert inv.build_subassumptions(one, parent, [parent], 3) == []  # a single "split"
    items = [{"text": "Acme opened a plant.", "entity": "Acme"},
             {"text": "Acme opened a plant."},  # duplicate
             {"text": "The Acme plant is in Pune.", "location": "Pune"},
             {"text": "Is Acme in Pune?"}]  # question
    subs = inv.build_subassumptions(items, parent, [parent], 3)
    assert [s.assumption_id for s in subs] == ["c1.a2", "c1.a3"]
    assert subs[0].entity == "Acme" and subs[1].location == "Pune" and subs[1].entity is None


def test_inherit_links_gives_children_the_parents_documents():
    tree = {"c1.a1": AssumptionNode("c1.a1", "c1", children=["c1.a2", "c1.a3"]),
            "c1.a2": AssumptionNode("c1.a2", "c1", parent_id="c1.a1"),
            "c1.a3": AssumptionNode("c1.a3", "c1", parent_id="c1.a1")}
    d = fakes.make_doc(OFFICIAL, "text " * 20)
    d.assumption_ids = ["c1.a1"]
    other = fakes.make_doc("https://x.example/y", "text " * 20)
    other.assumption_ids = ["c1.a2"]
    inv.inherit_assumption_links([d, other], tree)
    assert d.assumption_ids == ["c1.a1", "c1.a2", "c1.a3"] and other.assumption_ids == ["c1.a2"]


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #
def retriever_returning(*per_call):
    """Retriever double: call n returns per_call[n] (docs); later calls return the last entry."""
    calls = []

    def retrieve(queries, max_results_per_query=5):
        calls.append(list(queries))
        docs = per_call[min(len(calls) - 1, len(per_call) - 1)]
        return fakes.fake_retriever(docs)(queries)

    retrieve.calls = calls
    return retrieve


def setup(monkeypatch, *per_call):
    fakes.install(monkeypatch, [])
    fake = retriever_returning(*per_call)
    monkeypatch.setattr(inv, "retrieve_evidence", fake)
    return fake


def test_round_one_settles_everything_and_stops(monkeypatch):
    setup(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])
    events = []
    r = inv.investigate(fakes.CLAIM, on_event=events.append)
    assert len(r.rounds) == 1 and r.stop_reason == "Every assumption has been settled."
    assert r.article_score.status == "PASS" and r.article_score.supported_percent == 100.0
    assert r.final.final_verdict == "SUPPORTED" and seam_problems(r.final) == []
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert kinds.count("strike") == 3  # all three assumptions struck off in round 1
    assert {"claims", "assumptions", "queries", "evidence", "verdicts"} <= set(kinds)
    assert r.source_scores and r.source_scores[0].score == 100 and r.source_scores[0].tier == 1
    json.dumps(to_dict(r))  # the whole result must be JSON-ready
    assert "PASS" in inv.format_report(r)


def test_later_round_finds_evidence_and_settles_assumptions(monkeypatch):
    fake = setup(monkeypatch, [], [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])
    monkeypatch.setattr(config, "TAVILY_API_KEY", "x")  # pretend a search source exists
    r = inv.investigate(fakes.CLAIM)
    assert len(fake.calls) == 2 and len(r.rounds) == 2
    first, second = r.rounds
    assert first.supported_percent == 0.0 and len(first.unresolved) == 3
    assert second.new_doc_count == 1  # regression: used to be counted after the merge (always 0)
    assert second.new_query_ids and len(second.newly_resolved) == 3 and not second.unresolved
    assert r.article_score.status == "PASS"
    assert r.stop_reason == "Every assumption has been settled."
    assert all(n.round_resolved == 2 for n in r.tree)
    assert seam_problems(r.final) == []


def test_stops_when_a_round_finds_nothing_new(monkeypatch):
    fake = setup(monkeypatch, [])
    monkeypatch.setattr(config, "TAVILY_API_KEY", "x")
    r = inv.investigate(fakes.CLAIM, max_rounds=5)
    assert len(r.rounds) == 2 and len(fake.calls) == 2
    assert r.stop_reason == "The last round found no new evidence and settled nothing."
    assert r.article_score.status == "NOT_VERIFIED" and r.final.final_verdict == "UNVERIFIED"


def test_round_limit_is_respected(monkeypatch):
    setup(monkeypatch, [])
    monkeypatch.setattr(config, "TAVILY_API_KEY", "x")
    r = inv.investigate(fakes.CLAIM, max_rounds=1)
    assert len(r.rounds) == 1 and r.stop_reason == "Round limit reached (1)."


def test_no_search_source_means_no_pointless_rounds(monkeypatch):
    setup(monkeypatch, [])
    r = inv.investigate(fakes.CLAIM)
    assert len(r.rounds) == 1 and "No search source is configured" in r.stop_reason


def test_refuting_evidence_fails_the_article(monkeypatch):
    setup(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.DENIAL)])
    r = inv.investigate(fakes.CLAIM)
    assert r.final.final_verdict == "REFUTED" and r.article_score.status == "FAIL"
    assert r.article_score.refuted == 1


def split_llm(prompt, **kw):
    """fake_llm plus a follow-up answer that splits a compound assumption."""
    if "You are an investigator" in prompt:
        return json.dumps({
            "queries": [{"text": "Acme plant Pune press release", "kind": "official"}],
            "sub_assumptions": [
                {"text": "Acme opened a plant.", "entity": "Acme", "action": "opened",
                 "object": "plant", "date": None, "location": None},
                {"text": "The Acme plant is located in Pune.", "entity": "Acme", "action": None,
                 "object": "plant", "date": None, "location": "Pune"}]})
    return fakes.fake_llm(prompt, **kw)


def test_unresolved_assumption_is_split_and_parent_derived_from_children(monkeypatch):
    doc = fakes.make_doc(OFFICIAL, "Acme opened a new plant in Pune, officials said on Monday.")
    setup(monkeypatch, [], [doc])
    monkeypatch.setattr(llm_client, "complete", split_llm)
    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "x")
    events = []
    r = inv.investigate("Acme opened a plant in Pune.", on_event=events.append)
    tree = {n.assumption_id: n for n in r.tree}
    assert tree["c1.a1"].children == ["c1.a2", "c1.a3"] and tree["c1.a2"].parent_id == "c1.a1"
    verdicts = {v.assumption_id: v for v in r.final.assumption_verdicts}
    assert [verdicts[k].verdict for k in ("c1.a2", "c1.a3", "c1.a1")] == ["SUPPORTED"] * 3
    assert verdicts["c1.a1"].reason_code == "SPLIT_INTO_SUBASSUMPTIONS"
    assert r.article_score.status == "PASS" and r.final.claim_verdicts[0].verdict == "SUPPORTED"
    assert r.final.claim_verdicts[0].assumption_ids == ["c1.a2", "c1.a3"]  # only the leaves
    assert any(e["type"] == "followup" and e["sub_assumptions"] for e in events)
    assert set(r.rounds[1].new_assumption_ids) == {"c1.a2", "c1.a3"}
    assert seam_problems(r.final) == []


def test_a_failing_listener_does_not_stop_the_investigation(monkeypatch):
    setup(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])

    def boom(_event):
        raise RuntimeError("listener bug")

    assert inv.investigate(fakes.CLAIM, on_event=boom).article_score.status == "PASS"


def test_url_input_adds_the_article_and_reports_it(monkeypatch):
    setup(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])
    art = FetchedArticle(url="https://news.example/a", title="Model Y launched",
                         text=fakes.CLAIM, published_date="2026-03-13")
    monkeypatch.setattr(inv, "resolve_input", lambda raw: (art.text, art))
    events = []
    r = inv.investigate("https://news.example/a", on_event=events.append)
    assert r.article == art and r.input_text == "https://news.example/a"
    assert r.final.input_text == fakes.CLAIM
    assert any(e["type"] == "article" for e in events)
    assert "Model Y launched" in inv.format_report(r)


def test_unreachable_url_raises_a_clear_error(monkeypatch):
    setup(monkeypatch, [])

    def bad(_raw):
        raise ArticleFetchError("could not download")

    monkeypatch.setattr(inv, "resolve_input", bad)
    with pytest.raises(ArticleFetchError):
        inv.investigate("https://nowhere.example/x")


def test_investigation_does_not_change_the_frozen_pipeline(monkeypatch):
    """verify_claim still returns a plain FinalResult and behaves as before."""
    import pipeline

    fakes.install(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])
    res = pipeline.verify_claim(fakes.CLAIM)
    assert res.final_verdict == "SUPPORTED" and isinstance(res.docs[0], EvidenceDoc)
