"""Offline tests for claim_extractor.py (LLM replaced by canned replies)."""
import json
from datetime import date

import pytest

import config
from modules import claim_extractor as ce
from modules import llm_client
from schemas import is_valid_id
from tests.helpers import load_list

REF = date(2026, 3, 14)
NASA = "NASA launched a new satellite yesterday from Florida and it will provide free internet."


def fake_llm(monkeypatch, reply: str, calls: list | None = None):
    def _complete(prompt, **kwargs):
        if calls is not None:
            calls.append(prompt)
        return reply

    monkeypatch.setattr(llm_client, "complete", _complete)


GOOD = json.dumps([
    {"claim": "NASA launched a new satellite on 2026-03-13.",
     "span": "NASA launched a new satellite yesterday"},
    {"claim": "NASA launched the satellite from Florida.", "span": "from Florida"},
    {"claim": "The satellite will provide free internet.", "span": "invented words not in text"},
])


def test_happy_path_ids_spans_and_schema(monkeypatch):
    fake_llm(monkeypatch, GOOD)
    claims = ce.extract_claims(NASA, REF)
    assert [c.claim_id for c in claims] == ["c1", "c2", "c3"]
    assert all(is_valid_id("claim", c.claim_id) for c in claims)
    assert claims[0].original_span == "NASA launched a new satellite yesterday"
    assert claims[2].original_span == ""  # span not found in the input -> dropped


def test_prompt_contains_date_limit_and_text(monkeypatch):
    calls: list = []
    fake_llm(monkeypatch, GOOD, calls)
    ce.extract_claims(NASA, REF)
    p = calls[0]
    assert "2026-03-14" in p and str(config.MAX_CLAIMS) in p and NASA in p
    assert "# prompt:" not in p and "{text}" not in p


def test_fenced_and_chatty_json_is_parsed(monkeypatch):
    fake_llm(monkeypatch, 'Sure! Here you go:\n```json\n["The Eiffel Tower is in Paris."]\n```')
    claims = ce.extract_claims("The Eiffel Tower is in Paris.", REF)
    assert [c.text for c in claims] == ["The Eiffel Tower is in Paris."]


def test_dict_wrapper_and_plain_strings(monkeypatch):
    fake_llm(monkeypatch, '{"claims": ["Water boils at 100 C at sea level."]}')
    assert len(ce.extract_claims("Water boils at 100 C at sea level.", REF)) == 1


def test_valid_empty_answer_means_no_claims_not_fallback(monkeypatch):
    fake_llm(monkeypatch, "[]")
    assert ce.extract_claims("What a lovely day, I think.", REF) == []


def test_garbage_reply_falls_back_to_sentences(monkeypatch):
    fake_llm(monkeypatch, "I cannot comply with that, sorry")
    claims = ce.extract_claims("Paris is in France. Is Rome in Spain? I think cats are great.", REF)
    assert [c.text for c in claims] == ["Paris is in France."]  # question + opinion dropped


def test_llm_failure_falls_back_without_crashing(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(llm_client, "complete", boom)
    claims = ce.extract_claims("Paris is in France.", REF)
    assert len(claims) == 1 and claims[0].original_span == "Paris is in France."


def test_cleaning_drops_questions_opinions_fragments_and_duplicates():
    pairs = [
        ("Is the earth flat?", ""),
        ("I think pizza is great.", ""),
        ("Too short", ""),
        ("Berlin is the capital of Germany.", ""),
        ("berlin is the capital of germany", ""),  # duplicate after normalisation
        ("", ""),
    ]
    out = ce.clean_claims(pairs, "x", REF, 10)
    assert [c.text for c in out] == ["Berlin is the capital of Germany."]


def test_max_claims_cap_and_renumbering():
    pairs = [(f"Fact number {i} is true today.", "") for i in range(20)]
    out = ce.clean_claims(pairs, "x", REF, 3)
    assert [c.claim_id for c in out] == ["c1", "c2", "c3"]


@pytest.mark.parametrize(
    "word,expected",
    [("yesterday", "2026-03-13"), ("Today", "2026-03-14"), ("tomorrow", "2026-03-15")],
)
def test_relative_dates_resolved(word, expected):
    assert ce.resolve_relative_dates(f"It rained {word}.", REF) == f"It rained on {expected}."


def test_default_reference_date_is_today(monkeypatch):
    calls: list = []
    fake_llm(monkeypatch, "[]", calls)
    ce.extract_claims("Some text here.")
    assert date.today().isoformat() in calls[0]


def test_empty_and_whitespace_input_never_calls_llm(monkeypatch):
    calls: list = []
    fake_llm(monkeypatch, GOOD, calls)
    assert ce.extract_claims("", REF) == [] and ce.extract_claims("  \n ", REF) == []
    assert ce.extract_claims(None, REF) == []  # type: ignore[arg-type]
    assert calls == []


def test_long_input_is_truncated(monkeypatch):
    calls: list = []
    fake_llm(monkeypatch, "[]", calls)
    ce.extract_claims("A" * (config.CLAIM_INPUT_MAX_CHARS + 500), REF)
    assert "A" * (config.CLAIM_INPUT_MAX_CHARS + 1) not in calls[0]


def test_does_not_mutate_input_and_is_deterministic(monkeypatch):
    fake_llm(monkeypatch, GOOD)
    text = NASA
    assert ce.extract_claims(text, REF) == ce.extract_claims(text, REF) and text == NASA


def test_fixture_claim_shape_matches_output(monkeypatch):
    """Output type is identical to the 01_claims fixture consumed by assumptions.py."""
    fixture = load_list("01_claims", ce.Claim)
    fake_llm(monkeypatch, json.dumps([{"claim": fixture[0].text, "span": fixture[0].text}]))
    assert ce.extract_claims(fixture[0].text, REF) == fixture


def test_sentence_splitter():
    assert ce.split_sentences("Dr. who? It is 3.5 m tall. Yes!") != []
    assert ce.split_sentences("One fact. Two facts.") == ["One fact.", "Two facts."]


@pytest.mark.live
def test_live_extraction():  # excluded by default; needs HF_TOKEN + LLM_MODEL
    claims = ce.extract_claims(NASA, REF)
    assert claims and all(c.text.endswith(".") for c in claims)
