"""Tests for modules/geo.py (display layer): places, source countries, points, arcs."""
import json

import config
from modules import geo
from modules.geo import (
    build_globe,
    claim_places,
    country_of,
    evidence_arcs,
    locate,
    normalise_country,
    source_points,
)


def test_gazetteer_is_valid_and_consistent():
    g = geo.load_gazetteer()
    assert g["countries"] and g["places"] and g["domains"]
    for name, (lat, lng) in g["countries"].items():
        assert -90 <= lat <= 90 and -180 <= lng <= 180, name
    for key, p in g["places"].items():
        assert key == p["name"].lower() and -90 <= p["lat"] <= 90 and -180 <= p["lng"] <= 180
    for alias, target in g["aliases"].items():
        assert target in g["countries"], alias
    for country in list(g["domains"].values()) + list(g["cctld"].values()):
        assert country in g["countries"], country
    tiers = json.loads(config.SOURCE_TIERS_PATH.read_text(encoding="utf-8"))["domains"]
    unplaced = [d for d in tiers if country_of(d) is None and d not in ("t.me", "tiktok.com")]
    assert not unplaced, f"curated source domains without a country: {unplaced}"


def test_locate_prefers_the_longest_name_and_respects_word_boundaries():
    assert locate("Company X launched a model in Hyderabad.")["country"] == "India"
    assert locate("It happened in New York City")["name"] == "New York"
    assert locate("rally in Delhi, India")["name"] == "Delhi"  # equal length: first one wins
    assert locate("The Indiana Pacers won") is None  # 'India' inside 'Indiana' must not match
    assert locate("") is None and locate(None) is None and locate("Nothing here") is None
    assert locate("visited the UK")["name"] == "United Kingdom"  # alias


def test_normalise_country_handles_feed_wording():
    assert normalise_country("United States of America") == "United States"
    assert normalise_country("india") == "India" and normalise_country("Narnia") is None
    assert normalise_country(None) is None


def test_country_of_uses_hint_then_table_then_tld_then_suffix():
    assert country_of("example.test", "India") == "India"  # feed said so
    assert country_of("thehindu.com") == "India"  # domain table
    assert country_of("news.bbc.co.uk") == "United Kingdom"  # sub-domain of a listed domain
    assert country_of("somepaper.co.jp") == "Japan"  # country-code TLD
    assert country_of("lab.example.edu") == "United States"  # suffix rule
    assert country_of("blog.example.xyz") is None and country_of("") is None


def doc(domain, score=None, tier=None, **extra):
    return {"domain": domain, "score": score, "tier": tier, **extra}


def test_source_points_group_by_country_and_skip_unknown():
    pts = source_points([doc("thehindu.com", 80, 2), doc("pib.gov.in", 100, 1),
                         doc("bbc.com", 80, 2), doc("blog.example.xyz", 30, 4)])
    assert [p["country"] for p in pts] == ["India", "United Kingdom"]
    india = pts[0]
    assert (india["count"], india["avg_score"], india["best_tier"]) == (2, 90, 1)
    assert india["domains"] == ["pib.gov.in", "thehindu.com"]
    assert source_points([]) == []


def test_source_points_honour_a_feed_country_hint():
    pts = source_points([doc("odd.example.xyz", 50, 3, country_hint="Kenya"),
                         doc("x.example.xyz", None, None, metadata={"sourcecountry": "Kenya"})])
    assert len(pts) == 1 and pts[0]["country"] == "Kenya" and pts[0]["count"] == 2


def assumption(aid, text, location=None, claim="c1"):
    return {"assumption_id": aid, "claim_id": claim, "text": text, "location": location}


def test_claim_places_fall_back_from_location_to_text_to_claim():
    places = claim_places(
        [assumption("c1.a1", "Company X launched a model.", "Hyderabad"),
         assumption("c1.a2", "The launch took place in Hyderabad."),
         assumption("c1.a3", "A model was launched."),  # nothing here: uses the claim text
         assumption("c2.a1", "It rained.", claim="c2")],
        [{"claim_id": "c1", "text": "Company X launched a model in Hyderabad."},
         {"claim_id": "c2", "text": "It rained."}])
    assert len(places) == 1 and places[0]["name"] == "Hyderabad"
    assert places[0]["assumption_ids"] == ["c1.a1", "c1.a2", "c1.a3"]


def result_dict():
    """A tiny InvestigationResult-shaped dict: two Indian docs, one UK doc."""
    def d(i, domain):
        return {"doc_id": f"d{i}", "domain": domain, "metadata": {}}

    return {
        "source_scores": [{"doc_id": "d1", "score": 100, "tier": 1},
                          {"doc_id": "d2", "score": 80, "tier": 2},
                          {"doc_id": "d3", "score": 30, "tier": 4}],
        "final": {
            "claims": [{"claim_id": "c1", "text": "Model launched in Hyderabad."}],
            "assumptions": [assumption("c1.a1", "A model was launched in Hyderabad.", "Hyderabad")],
            "docs": [d(1, "pib.gov.in"), d(2, "thehindu.com"), d(3, "bbc.com")],
            "passages": [{"passage_id": "d1#0", "doc_id": "d1", "assumption_id": "c1.a1"},
                         {"passage_id": "d1#1", "doc_id": "d1", "assumption_id": "c1.a1"},
                         {"passage_id": "d2#0", "doc_id": "d2", "assumption_id": "c1.a1"},
                         {"passage_id": "d3#0", "doc_id": "d3", "assumption_id": "c1.a1"}],
            "nli_results": [
                {"passage_id": "d1#0", "assumption_id": "c1.a1", "label": "NEUTRAL",
                 "p_entailment": 0.1, "p_contradiction": 0.1, "p_neutral": 0.8},
                {"passage_id": "d1#1", "assumption_id": "c1.a1", "label": "ENTAILMENT",
                 "p_entailment": 0.95, "p_contradiction": 0.02, "p_neutral": 0.03},
                {"passage_id": "d2#0", "assumption_id": "c1.a1", "label": "ENTAILMENT",
                 "p_entailment": 0.9, "p_contradiction": 0.05, "p_neutral": 0.05},
                {"passage_id": "d3#0", "assumption_id": "c1.a1", "label": "CONTRADICTION",
                 "p_entailment": 0.05, "p_contradiction": 0.9, "p_neutral": 0.05}]}}


def test_build_globe_points_places_and_arcs():
    globe = build_globe(result_dict())
    assert {p["country"]: p["count"] for p in globe["points"]} == {"India": 2,
                                                                  "United Kingdom": 1}
    assert [p["name"] for p in globe["places"]] == ["Hyderabad"]
    arcs = {(a["from"]["country"], a["label"]): a for a in globe["arcs"]}
    # doc d1 has two passages: its strongest one (ENTAILMENT) decides, so India has ONE support arc
    assert arcs[("India", "ENTAILMENT")]["count"] == 2 and ("India", "NEUTRAL") not in arcs
    assert arcs[("United Kingdom", "CONTRADICTION")]["kind"] == "contradicts"
    assert arcs[("India", "ENTAILMENT")]["to"]["name"] == "Hyderabad"
    assert globe["unplaced_sources"] == 0
    json.dumps(globe)


def test_build_globe_on_empty_or_partial_input_never_fails():
    assert build_globe({}) == {"points": [], "places": [], "arcs": [], "unplaced_sources": 0}
    assert evidence_arcs({}, [], []) == []
    partial = result_dict()
    partial["final"]["assumptions"] = [assumption("c1.a1", "Something vague happened.")]
    partial["final"]["claims"] = []
    globe = build_globe(partial)
    assert globe["points"] and globe["places"] == [] and globe["arcs"] == []


def test_missing_gazetteer_degrades_to_an_empty_globe(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GAZETTEER_PATH", tmp_path / "missing.json")
    geo.load_gazetteer.cache_clear()
    geo._place_regex.cache_clear()
    try:
        assert locate("Hyderabad") is None and country_of("thehindu.com") is None
        assert source_points([{"domain": "thehindu.com"}]) == []
    finally:
        geo.load_gazetteer.cache_clear()
        geo._place_regex.cache_clear()
