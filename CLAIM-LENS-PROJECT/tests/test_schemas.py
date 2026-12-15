from schemas import (
    Assumption,
    AssumptionVerdict,
    EvidenceDoc,
    canonical_url,
    from_dict,
    is_valid_id,
    make_doc_id,
)
from tests.helpers import load_json, load_list


def test_canonical_url_strips_utm_fragment_and_slash():
    url = "HTTPS://Example.COM/a/b/?utm_source=x&id=7#frag"
    assert canonical_url(url) == "https://example.com/a/b?id=7"


def test_doc_id_is_12_hex_and_stable():
    a = make_doc_id("https://Example.com/x/?utm_medium=y")
    assert a == make_doc_id("https://example.com/x")
    assert len(a) == 12 and all(c in "0123456789abcdef" for c in a)


def test_id_formats():
    assert is_valid_id("claim", "c1") and is_valid_id("assumption", "c1.a2")
    assert is_valid_id("query", "c1.a1.q3") and is_valid_id("passage", "a1b2c3d4e5f6#0")
    assert not is_valid_id("assumption", "a1")


def test_optional_fields_default_to_none_not_empty_string():
    a = Assumption("c1.a1", "c1", "x")
    assert a.entity is None and a.date is None and a.location is None


def test_from_dict_rebuilds_nested_dataclasses():
    raw = load_json("09_verdicts")["assumption_verdicts"][0]
    v = from_dict(AssumptionVerdict, raw)
    assert v.used_evidence[0].cluster_id == "k1"


def test_all_fixtures_load_and_use_valid_ids():
    assumptions = load_list("02_assumptions", Assumption)
    assert all(is_valid_id("assumption", a.assumption_id) for a in assumptions)
    docs = load_list("04_docs", EvidenceDoc)
    assert len(docs) == 2 and docs[0].source_kind == "web"
