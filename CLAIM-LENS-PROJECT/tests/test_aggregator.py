"""Offline tests for aggregator.py: Section 9 algorithm, ablations and explanation."""
import pytest

from modules.aggregator import (
    aggregate_claims,
    aggregate_evidence,
    generate_explanation,
)
from schemas import (
    AggregationConfig,
    Assumption,
    AssumptionVerdict,
    Claim,
    EvidenceDoc,
    IndependenceCluster,
    NLIResult,
    Passage,
    SourceInfo,
)
from tests.helpers import load_json, load_list

A1 = Assumption("c1.a1", "c1", "Company X launched a new AI model.")
WEIGHTS = {1: 1.0, 2: 0.8, 3: 0.9, 4: 0.3}


def ev(doc: str, label: str, *, tier: int = 1, rel: float = 1.0, p: float = 0.9,
       cluster: str | None = None, aid: str = "c1.a1", n: int = 0):
    """Build (passage, nli, source) for one document. p = probability of the label."""
    pid = f"{doc}#{n}"
    rest = (1 - p) / 2
    probs = {"ENTAILMENT": (p, rest, rest), "CONTRADICTION": (rest, p, rest),
             "NEUTRAL": (rest, rest, p)}[label]
    return (Passage(pid, doc, aid, f"text of {doc}", rel),
            NLIResult(pid, aid, label, *probs),  # type: ignore[arg-type]
            SourceInfo(doc, f"{doc}.example", tier, WEIGHTS[tier], "test"),
            cluster or f"k-{doc}")


def run(items, cfg=None, assumptions=None):
    passages = [i[0] for i in items]
    nli = [i[1] for i in items]
    sources = {i[2].doc_id: i[2] for i in items}.values()
    by_cluster: dict[str, list[str]] = {}
    for i in items:
        by_cluster.setdefault(i[3], []).append(i[0].doc_id)
    clusters = [IndependenceCluster(c, sorted(set(d)), d[0], "test") for c, d in by_cluster.items()]
    return aggregate_evidence(assumptions or [A1], passages, nli, list(sources), clusters, cfg)


# ---------- core algorithm ----------
def test_fixture_scenario_matches_09_verdicts():
    """Appendix B: two near-copies = ONE origin; every assumption SUPPORTED_STRONG."""
    out = aggregate_evidence(
        load_list("02_assumptions", Assumption), load_list("05_passages", Passage),
        load_list("06_nli_results", NLIResult), load_list("07_sources", SourceInfo),
        load_list("08_clusters", IndependenceCluster))
    expected = load_json("09_verdicts")["assumption_verdicts"]
    assert [v.verdict for v in out] == [e["verdict"] for e in expected]
    assert [v.reason_code for v in out] == [e["reason_code"] for e in expected]
    assert out[0].support_score == pytest.approx(0.783, abs=1e-3)
    assert len(out[0].used_evidence) == 1  # the copy was collapsed
    assert "2 documents from 1 independent origin" in out[0].explanation


def test_contribution_formula():
    v = run([ev("d1", "ENTAILMENT", tier=2, rel=0.5, p=0.9)])[0]  # strength 0.9-0.05=0.85
    assert v.support_score == pytest.approx(0.5 * 0.8 * 0.85)
    assert v.used_evidence[0].contribution == pytest.approx(0.34)


def test_single_strong_support_is_supported():
    v = run([ev("d1", "ENTAILMENT")])[0]
    assert (v.verdict, v.reason_code, v.refute_score) == ("SUPPORTED", "SUPPORTED_STRONG", 0.0)
    assert v.evidence_strength == 1.0


def test_single_strong_contradiction_is_refuted():
    v = run([ev("d1", "CONTRADICTION")])[0]
    assert (v.verdict, v.reason_code) == ("REFUTED", "REFUTED_STRONG")
    assert v.used_evidence[0].contribution < 0 and v.used_evidence[0].label == "CONTRADICTION"


def test_no_evidence_is_unverified_never_refuted():
    v = run([])[0]
    assert (v.verdict, v.reason_code) == ("UNVERIFIED", "INSUFFICIENT_EVIDENCE")
    assert v.used_evidence == [] and "No relevant evidence" in v.explanation


def test_weak_evidence_below_min_is_unverified():
    v = run([ev("d1", "ENTAILMENT", tier=4, rel=0.5, p=0.9)])[0]  # 0.5*0.3*0.85 = 0.13 < 0.40
    assert (v.verdict, v.reason_code) == ("UNVERIFIED", "INSUFFICIENT_EVIDENCE")
    assert "insufficient" in v.explanation


def test_neutral_evidence_does_not_decide():
    assert run([ev("d1", "NEUTRAL")])[0].verdict == "UNVERIFIED"


def test_balanced_conflict_is_unresolved():
    v = run([ev("d1", "ENTAILMENT", tier=1), ev("d2", "CONTRADICTION", tier=1)])[0]
    assert (v.verdict, v.reason_code) == ("UNVERIFIED", "UNRESOLVED_CONFLICT")
    assert v.evidence_strength == pytest.approx(0.0)
    assert "unresolved" in v.explanation


def test_low_tier_copied_contradiction_cannot_overturn_tier1_confirmation():
    """Section 9: weight (0.3 vs 1.0) and cluster collapse do the work, not a vote."""
    items = [ev("d1", "ENTAILMENT", tier=1)]
    items += [ev(f"c{i}", "CONTRADICTION", tier=4, cluster="copies") for i in range(5)]
    v = run(items)[0]
    assert v.verdict == "SUPPORTED"
    assert v.refute_score == pytest.approx(0.3 * 0.85)  # ONE copy counted, not five
    assert 1.0 * 0.85 / (0.85 + 0.255) >= 0.70


def test_copies_are_counted_once_per_cluster():
    one = run([ev("d1", "ENTAILMENT", tier=2)])[0].support_score
    five = run([ev(f"d{i}", "ENTAILMENT", tier=2, cluster="k") for i in range(5)])[0].support_score
    assert five == pytest.approx(one)


def test_independent_confirmations_add_up():
    one = run([ev("d1", "ENTAILMENT", tier=2)])[0].support_score
    two = run([ev("d1", "ENTAILMENT", tier=2), ev("d2", "ENTAILMENT", tier=2)])[0].support_score
    assert two == pytest.approx(2 * one)


def test_cluster_keeps_strongest_support_and_strongest_refutation_separately():
    items = [ev("d1", "ENTAILMENT", rel=0.9, cluster="k", n=0),
             ev("d2", "ENTAILMENT", rel=0.5, cluster="k"),
             ev("d3", "CONTRADICTION", rel=0.4, cluster="k")]
    v = run(items)[0]
    assert v.support_score == pytest.approx(0.9 * 0.85)
    assert v.refute_score == pytest.approx(0.4 * 0.85)
    assert len(v.used_evidence) == 2  # one supporting + one refuting representative


def test_cluster_copy_bonus_is_optional_and_tiny():
    items = [ev(f"d{i}", "ENTAILMENT", tier=2, cluster="k") for i in range(3)]
    base = run(items)[0].support_score
    boosted = run(items, AggregationConfig(cluster_copy_bonus=0.1))[0].support_score
    assert boosted == pytest.approx(base * 1.2)  # 2 extra documents x 0.1


def test_threshold_edges_use_config():
    items = [ev("d1", "ENTAILMENT", tier=1, p=0.9), ev("d2", "CONTRADICTION", tier=1, p=0.5)]
    # S = 0.85, R = 0.5 - 0.25 = 0.25 -> ratio 0.77
    assert run(items)[0].verdict == "SUPPORTED"
    assert run(items, AggregationConfig(decision_ratio=0.9))[0].verdict == "UNVERIFIED"
    assert run(items, AggregationConfig(min_evidence=5.0))[0].reason_code == "INSUFFICIENT_EVIDENCE"


# ---------- ablations ----------
def test_use_reliability_false_makes_all_weights_one():
    items = [ev("d1", "ENTAILMENT", tier=4, rel=1.0)]
    assert run(items)[0].verdict == "UNVERIFIED"  # 0.3 * 0.85 < 0.40
    assert run(items, AggregationConfig(use_reliability=False))[0].verdict == "SUPPORTED"


def test_use_independence_false_counts_every_document():
    items = [ev(f"d{i}", "ENTAILMENT", tier=2, cluster="k") for i in range(3)]
    collapsed = run(items)[0].support_score
    separate = run(items, AggregationConfig(use_independence=False))[0].support_score
    assert separate == pytest.approx(3 * collapsed)


def test_conflict_aware_false_is_a_majority_vote_that_ignores_reliability_scores():
    items = [ev("d1", "ENTAILMENT", tier=1)]
    items += [ev(f"c{i}", "CONTRADICTION", tier=4) for i in range(3)]
    cfg = AggregationConfig(conflict_aware=False, use_independence=False, use_reliability=False)
    v = run(items, cfg)[0]
    assert (v.verdict, v.reason_code) == ("REFUTED", "REFUTED_MAJORITY")
    assert (v.support_score, v.refute_score) == (1.0, 3.0)
    # the proposed system is not fooled into REFUTED: 3 weak independent sources vs 1 strong one
    # is a genuine conflict (S=0.85, R=0.77), so it stays UNVERIFIED
    assert run(items)[0].verdict == "UNVERIFIED"


def test_majority_tie_and_neutral_only():
    cfg = AggregationConfig(conflict_aware=False)
    tie = run([ev("d1", "ENTAILMENT"), ev("d2", "CONTRADICTION")], cfg)[0]
    assert (tie.verdict, tie.reason_code) == ("UNVERIFIED", "UNRESOLVED_CONFLICT")
    neutral = run([ev("d1", "NEUTRAL")], cfg)[0]
    assert (neutral.verdict, neutral.reason_code) == ("UNVERIFIED", "INSUFFICIENT_EVIDENCE")


# ---------- joins / robustness ----------
def test_one_verdict_per_assumption_in_order_even_without_evidence():
    a2 = Assumption("c1.a2", "c1", "Company X is based in Hyderabad.")
    out = run([ev("d1", "ENTAILMENT")], assumptions=[a2, A1])
    assert [v.assumption_id for v in out] == ["c1.a2", "c1.a1"]
    assert [v.verdict for v in out] == ["UNVERIFIED", "SUPPORTED"]


def test_passages_without_nli_or_source_are_handled():
    p, n, s, k = ev("d1", "ENTAILMENT")
    orphan = Passage("zz#0", "zz", "c1.a1", "no nli for me", 0.9)
    cluster = IndependenceCluster("k1", ["d1"], "d1", "")
    out = aggregate_evidence([A1], [p, orphan], [n], [s], [cluster])
    assert out[0].verdict == "SUPPORTED" and len(out[0].used_evidence) == 1
    # missing SourceInfo -> tier 4 weight, missing cluster -> own origin; no crash
    out2 = aggregate_evidence([A1], [p], [n], [], [])
    assert out2[0].verdict == "UNVERIFIED"


def test_does_not_mutate_inputs_and_is_deterministic():
    items = [ev("d1", "ENTAILMENT"), ev("d2", "CONTRADICTION", tier=2)]
    passages = [i[0] for i in items]
    before = [(p.passage_id, p.relevance) for p in passages]
    first, second = run(items), run(items)
    assert first == second
    assert before == [(p.passage_id, p.relevance) for p in passages]


def test_used_evidence_sorted_by_strength_then_id():
    v = run([ev("d1", "ENTAILMENT", rel=0.5), ev("d2", "ENTAILMENT", rel=1.0),
             ev("d3", "CONTRADICTION", rel=0.7)])[0]
    strengths = [abs(e.contribution) for e in v.used_evidence]
    assert strengths == sorted(strengths, reverse=True)


# ---------- claims ----------
def av(aid, verdict):
    return AssumptionVerdict(aid, verdict, 0, 0, 0)


def test_aggregate_claims_rules_and_multiple_claims():
    claims = [Claim("c1", "x"), Claim("c2", "y")]
    a = [Assumption("c1.a1", "c1", "x"), Assumption("c2.a1", "c2", "y"),
         Assumption("c2.a2", "c2", "z")]
    cv, final = aggregate_claims(claims, a, [av("c1.a1", "SUPPORTED"), av("c2.a1", "SUPPORTED"),
                                             av("c2.a2", "REFUTED")])
    assert [c.verdict for c in cv] == ["SUPPORTED", "REFUTED"] and final == "REFUTED"
    assert cv[1].assumption_ids == ["c2.a1", "c2.a2"]
    assert aggregate_claims(claims, a, [])[1] == "UNVERIFIED"  # missing verdicts
    assert aggregate_claims([], [], [])[1] == "UNVERIFIED"
    assert aggregate_claims([Claim("c1", "x")], [], [])[1] == "UNVERIFIED"  # no assumptions


# ---------- explanation ----------
def parts_from_fixtures():
    A = load_list("02_assumptions", Assumption)
    P, N = load_list("05_passages", Passage), load_list("06_nli_results", NLIResult)
    S, K = load_list("07_sources", SourceInfo), load_list("08_clusters", IndependenceCluster)
    D = load_list("04_docs", EvidenceDoc)
    AV = aggregate_evidence(A, P, N, S, K)
    C = [Claim("c1", "Company X launched a new AI model in Hyderabad in March 2026.")]
    CV, final = aggregate_claims(C, A, AV)
    return {"final_verdict": final, "claims": C, "assumptions": A, "docs": D, "passages": P,
            "nli_results": N, "sources": S, "clusters": K, "assumption_verdicts": AV,
            "claim_verdicts": CV}


def test_explanation_uses_real_fields_only():
    text = generate_explanation(parts_from_fixtures())
    for needle in ("FINAL VERDICT: SUPPORTED", "Assumption 1: Company X launched a new AI model.",
                   "Verdict: SUPPORTED (SUPPORTED_STRONG)", "https://company-x.example/news/model-y",
                   "[Company X announces Model Y]", "NLI: ENTAILMENT", "Relevance: 0.87",
                   "Tier 1 (Primary / official)", "1 of 2 documents counted as one origin",
                   "Why: 2 documents from 1 independent origin"):
        assert needle in text, needle


def test_explanation_for_refuted_unverified_and_empty():
    parts = parts_from_fixtures()
    parts["assumption_verdicts"] = [AssumptionVerdict("c1.a1", "UNVERIFIED", 0, 0, 0,
                                                      reason_code="INSUFFICIENT_EVIDENCE",
                                                      explanation="No relevant evidence")]
    parts["final_verdict"] = "UNVERIFIED"
    text = generate_explanation(parts)
    assert "Evidence:  none retrieved or none relevant" in text
    assert "Assumption 2:" in text and "(NO_VERDICT)" in text  # assumptions with no verdict
    assert generate_explanation({}).startswith("FINAL VERDICT: UNVERIFIED")
    assert "nothing was verified" in generate_explanation({"final_verdict": "UNVERIFIED"})


def test_explanation_shows_refuting_evidence_with_negative_contribution():
    p, n, s, k = ev("d1", "CONTRADICTION")
    cluster = IndependenceCluster("k-d1", ["d1"], "d1", "")
    verdicts = aggregate_evidence([A1], [p], [n], [s], [cluster])
    doc = EvidenceDoc("d1", "https://d1.example/a", "A title", "d1.example", "text")
    text = generate_explanation({"final_verdict": "REFUTED", "assumptions": [A1], "docs": [doc],
                                 "passages": [p], "sources": [s], "assumption_verdicts": verdicts})
    assert "Verdict: REFUTED (REFUTED_STRONG)" in text and "Contribution: -" in text
    assert "Independence: independent" in text


def test_explanation_never_raises_on_partial_input():
    junk = {"final_verdict": "SUPPORTED", "assumptions": [A1],
            "assumption_verdicts": [AssumptionVerdict("c1.a1", "SUPPORTED", 1, 0, 1, [
                __import__("schemas").EvidenceUsed("x#0", "x", "ENTAILMENT", 0.5, "k1")])]}
    assert "Verdict: SUPPORTED" in generate_explanation(junk)
