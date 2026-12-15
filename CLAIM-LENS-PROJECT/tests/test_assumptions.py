"""Offline tests for assumptions.py (LLM replaced by canned replies)."""
import json

from modules import assumptions as am
from modules import llm_client
from schemas import Assumption, Claim, is_valid_id
from tests.helpers import load_list

CLAIM = Claim("c1", "Company X launched a new AI model in Hyderabad in March 2026.")


def fake_llm(monkeypatch, replies):
    """replies: a str (always) or list of str (one per call, in order)."""
    seq = [replies] * 50 if isinstance(replies, str) else list(replies)
    calls: list[str] = []

    def _complete(prompt, **kwargs):
        calls.append(prompt)
        return seq.pop(0) if seq else ""

    monkeypatch.setattr(llm_client, "complete", _complete)
    return calls


FIX = json.dumps([
    {"text": "Company X launched a new AI model.", "entity": "Company X", "action": "launched",
     "object": "AI model", "date": None, "location": ""},
    {"text": "Company X's AI model launch took place in Hyderabad.", "entity": "Company X",
     "location": "Hyderabad"},
    {"text": "company x launched a new ai model", "entity": "dup"},  # duplicate (normalised)
    {"text": "When?", "entity": None},  # question / too short
])


# ---------- assumptions ----------
def test_assumptions_parse_clean_and_ids(monkeypatch):
    calls = fake_llm(monkeypatch, FIX)
    out = am.generate_assumptions([CLAIM])
    assert [a.assumption_id for a in out] == ["c1.a1", "c1.a2"]
    assert all(is_valid_id("assumption", a.assumption_id) and a.claim_id == "c1" for a in out)
    assert out[0].location is None and out[0].entity == "Company X"  # "" -> None
    assert out[1].location == "Hyderabad"
    assert CLAIM.text in calls[0] and "{claim}" not in calls[0] and "# prompt:" not in calls[0]


def test_assumptions_numbering_restarts_per_claim(monkeypatch):
    fake_llm(monkeypatch, '[{"text": "Paris is the capital of France."}]')
    out = am.generate_assumptions([Claim("c1", "x y z"), Claim("c2", "a b c")])
    assert [a.assumption_id for a in out] == ["c1.a1", "c2.a1"]


def test_assumptions_fallback_to_claim_text(monkeypatch):
    fake_llm(monkeypatch, "sorry, cannot do that")
    out = am.generate_assumptions([CLAIM])
    assert len(out) == 1 and out[0].text == CLAIM.text and out[0].assumption_id == "c1.a1"


def test_assumptions_llm_exception_is_survived(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(llm_client, "complete", boom)
    assert len(am.generate_assumptions([CLAIM])) == 1


def test_assumptions_cap_and_empty_claims(monkeypatch):
    items = [{"text": f"Fact number {i} holds here."} for i in range(20)]
    fake_llm(monkeypatch, json.dumps({"assumptions": items}))
    assert len(am.generate_assumptions([CLAIM])) == am.config.MAX_ASSUMPTIONS_PER_CLAIM
    assert am.generate_assumptions([]) == []
    assert am.generate_assumptions([Claim("c1", "  ")]) == []


def test_assumptions_do_not_mutate_claims(monkeypatch):
    fake_llm(monkeypatch, FIX)
    c = Claim("c1", CLAIM.text, "span")
    am.generate_assumptions([c])
    assert c == Claim("c1", CLAIM.text, "span")


# ---------- queries ----------
A = Assumption("c1.a2", "c1", "Company X's AI model launch took place in Hyderabad.",
               entity="Company X", location="Hyderabad")

QRY = json.dumps([
    {"text": "Company X AI model launch Hyderabad", "kind": "keyword"},
    {"text": "Company X launch hoax Hyderabad", "kind": "keyword"},  # biased -> dropped
    {"text": "Where did Company X launch its AI model?", "kind": "natural"},
    {"text": "company x ai model launch hyderabad", "kind": "keyword"},  # duplicate
    {"text": "Company X press release", "kind": "bogus-kind"},  # unknown kind -> keyword
])


def test_queries_neutral_unique_ids_and_cap(monkeypatch):
    fake_llm(monkeypatch, QRY)
    qs = am.generate_queries([A], max_per_assumption=4)
    assert len(qs) <= 4
    assert [q.query_id for q in qs] == [f"c1.a2.q{i}" for i in range(1, len(qs) + 1)]
    assert all(is_valid_id("query", q.query_id) and q.assumption_id == "c1.a2" for q in qs)
    assert all(am.is_neutral(q.text) for q in qs)
    assert len({am._norm(q.text) for q in qs}) == len(qs)


def test_queries_topped_up_with_missing_kinds(monkeypatch):
    fake_llm(monkeypatch, '[{"text": "Company X Hyderabad launch", "kind": "keyword"}]')
    kinds = {q.kind for q in am.generate_queries([A], max_per_assumption=4)}
    assert {"official", "fact_check"} <= kinds


def test_queries_fallback_templates_without_llm(monkeypatch):
    fake_llm(monkeypatch, "")
    qs = am.generate_queries([A])
    assert {q.kind for q in qs} == {"keyword", "natural", "official", "fact_check"}
    assert all(am.is_neutral(q.text) for q in qs)
    assert any(q.kind == "fact_check" and q.text.endswith("fact check") for q in qs)


def test_max_per_assumption_respected(monkeypatch):
    fake_llm(monkeypatch, "")
    assert len(am.generate_queries([A], max_per_assumption=2)) == 2
    assert am.generate_queries([A], max_per_assumption=0) == []
    assert am.generate_queries([]) == []


def test_neutrality_filter():
    assert am.is_neutral("Company X AI model launch")
    assert not am.is_neutral("Is the Company X launch a HOAX?")
    assert not am.is_neutral("Company X launch confirmed")
    assert am.is_neutral("Company X truthful hotel")  # whole-word match only


def test_fixture_assumptions_produce_valid_queries(monkeypatch):
    fake_llm(monkeypatch, "")
    fixture = load_list("02_assumptions", Assumption)
    qs = am.generate_queries(fixture)
    ids = {a.assumption_id for a in fixture}
    assert {q.assumption_id for q in qs} == ids
    assert len({q.query_id for q in qs}) == len(qs)
