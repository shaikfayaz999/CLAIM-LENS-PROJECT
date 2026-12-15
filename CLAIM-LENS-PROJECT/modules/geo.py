"""Where things are: sources and claim places for the globe (v2 extension, DISPLAY layer only).

STATUS: Prototype (unit-tested offline). Coordinates are approximate (data/geo_gazetteer.json).

Input : plain dicts (the JSON form of an investigation: docs, assumptions, passages, scores).
Output: JSON-ready dicts for the web globe: source points, claim places, evidence arcs.
Used by: server.py. Nothing here influences a verdict, a tier or a score.

Rules of thumb
* A source's country is the country the news feed stated (GDELT "sourcecountry"), else the
  domain table, else the country-code TLD (.in, .co.uk ...), else .gov / .mil / .edu -> United
  States, else unknown. Unknown sources are listed in the interface but not drawn on the globe.
* A claim's place is found by matching the longest city / region / country name in the
  assumption's location, then in the assumption text, then in the claim text.
"""
from __future__ import annotations

import functools
import json
import logging
import re
from typing import Any

import config

logger = logging.getLogger(__name__)

LABEL_COLOURS = {"ENTAILMENT": "supports", "CONTRADICTION": "contradicts", "NEUTRAL": "neutral"}


@functools.lru_cache(maxsize=1)
def load_gazetteer() -> dict[str, Any]:
    """Read data/geo_gazetteer.json once. An unreadable file means 'nothing can be placed'."""
    try:
        return json.loads(config.GAZETTEER_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("could not read %s: %s; the globe will be empty", config.GAZETTEER_PATH, exc)
        return {"countries": {}, "aliases": {}, "cctld": {}, "suffix_country": {},
                "domains": {}, "places": {}}


@functools.lru_cache(maxsize=1)
def _place_regex() -> re.Pattern[str] | None:
    """One regex over every known place / country / alias name, longest names first."""
    g = load_gazetteer()
    names = set(g["places"]) | {c.lower() for c in g["countries"]} | {
        a.lower() for a in g["aliases"]}
    if not names:
        return None
    ordered = sorted(names, key=len, reverse=True)
    body = "|".join(re.escape(n) for n in ordered)
    return re.compile(r"(?<![A-Za-z])(" + body + r")(?![A-Za-z])", re.IGNORECASE)


def normalise_country(name: str | None) -> str | None:
    """Canonical country name from a feed's wording ('United States of America' -> ...), or None."""
    if not name:
        return None
    g = load_gazetteer()
    wanted = " ".join(str(name).split()).lower()
    for country in g["countries"]:
        if country.lower() == wanted:
            return country
    for alias, target in g["aliases"].items():
        if alias.lower() == wanted:
            return target
    return None


def country_centroid(country: str | None) -> tuple[float, float] | None:
    c = normalise_country(country)
    if not c:
        return None
    lat, lng = load_gazetteer()["countries"][c]
    return lat, lng


def country_of(domain: str, hint: str | None = None) -> str | None:
    """Best-guess publisher country for a domain (see module docstring for the order)."""
    g = load_gazetteer()
    hinted = normalise_country(hint)
    if hinted:
        return hinted
    d = (domain or "").lower().strip(".")
    for known, country in g["domains"].items():
        if d == known or d.endswith("." + known):
            return country
    last = d.rsplit(".", 1)[-1] if "." in d else ""
    if last in g["cctld"]:
        return g["cctld"][last]
    for suffix, country in g["suffix_country"].items():
        if d.endswith(suffix):
            return country
    return None


def locate(text: str | None) -> dict[str, Any] | None:
    """Find the first-longest known place in `text` -> {name, lat, lng, country}, else None."""
    if not text:
        return None
    rx = _place_regex()
    if rx is None:
        return None
    g = load_gazetteer()
    best: re.Match[str] | None = None
    for m in rx.finditer(text):
        if best is None or len(m.group(1)) > len(best.group(1)):
            best = m
    if best is None:
        return None
    key = best.group(1).lower()
    if key in g["places"]:
        p = g["places"][key]
        return {"name": p["name"], "lat": p["lat"], "lng": p["lng"], "country": p["country"]}
    country = normalise_country(key)
    centre = country_centroid(country)
    if country and centre:
        return {"name": country, "lat": centre[0], "lng": centre[1], "country": country}
    return None


def _hint(meta: dict[str, Any] | None) -> str | None:
    meta = meta or {}
    return meta.get("sourcecountry") or meta.get("country")


def source_points(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group sources by country: {country, lat, lng, count, avg_score, best_tier, domains}.

    Each doc dict needs `domain`; `score`, `tier` and `country_hint` / `metadata` are optional.
    """
    groups: dict[str, dict[str, Any]] = {}
    for d in docs:
        country = country_of(d.get("domain", ""), d.get("country_hint") or _hint(d.get("metadata")))
        centre = country_centroid(country)
        if not country or not centre:
            continue
        g = groups.setdefault(country, {"country": country, "lat": centre[0], "lng": centre[1],
                                        "count": 0, "scores": [], "best_tier": 4, "domains": []})
        g["count"] += 1
        if d.get("score") is not None:
            g["scores"].append(d["score"])
        if d.get("tier"):
            g["best_tier"] = min(g["best_tier"], int(d["tier"]))
        if d.get("domain") and d["domain"] not in g["domains"]:
            g["domains"].append(d["domain"])
    out = []
    for g in groups.values():
        scores = g.pop("scores")
        g["avg_score"] = round(sum(scores) / len(scores)) if scores else None
        g["domains"] = sorted(g["domains"])[:8]
        out.append(g)
    return sorted(out, key=lambda g: (-g["count"], g["country"]))


def claim_places(assumptions: list[dict[str, Any]],
                 claims: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Places named by the claims: {name, lat, lng, country, assumption_ids}, one per place."""
    claim_text = {c["claim_id"]: c.get("text", "") for c in claims or []}
    places: dict[str, dict[str, Any]] = {}
    for a in assumptions:
        found = (locate(a.get("location")) or locate(a.get("text"))
                 or locate(claim_text.get(a.get("claim_id", ""))))
        if not found:
            continue
        p = places.setdefault(found["name"], {**found, "assumption_ids": []})
        p["assumption_ids"].append(a["assumption_id"])
    return list(places.values())


def evidence_arcs(final: dict[str, Any], places: list[dict[str, Any]],
                  points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Arcs from a source country to a claim place, coloured by what the evidence says.

    One arc per (source country, claim place, NLI label), with a count of documents. A document's
    label for an assumption is that of its strongest passage.
    """
    place_of = {aid: p for p in places for aid in p["assumption_ids"]}
    point_of = {p["country"]: p for p in points}
    doc_country = {}
    for d in final.get("docs", []):
        country = country_of(d.get("domain", ""), _hint(d.get("metadata")))
        if country in point_of:
            doc_country[d["doc_id"]] = country
    passage = {p["passage_id"]: p for p in final.get("passages", [])}
    best: dict[tuple[str, str], tuple[float, str]] = {}
    for r in final.get("nli_results", []):
        p = passage.get(r["passage_id"])
        if not p or p["doc_id"] not in doc_country or r["assumption_id"] not in place_of:
            continue
        strength = max(r["p_entailment"], r["p_contradiction"], r["p_neutral"])
        key = (p["doc_id"], r["assumption_id"])
        if key not in best or strength > best[key][0]:
            best[key] = (strength, r["label"])
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (doc_id, aid), (_s, label) in best.items():
        country, place = doc_country[doc_id], place_of[aid]
        a = agg.setdefault((country, place["name"], label), {
            "from": {"country": country, "lat": point_of[country]["lat"],
                     "lng": point_of[country]["lng"]},
            "to": {"name": place["name"], "lat": place["lat"], "lng": place["lng"]},
            "label": label, "kind": LABEL_COLOURS.get(label, "neutral"), "count": 0,
            "assumption_ids": []})
        a["count"] += 1
        if aid not in a["assumption_ids"]:
            a["assumption_ids"].append(aid)
    return sorted(agg.values(), key=lambda a: (-a["count"], a["from"]["country"]))


def build_globe(result: dict[str, Any]) -> dict[str, Any]:
    """Everything the globe draws, from the JSON form of an InvestigationResult."""
    final = result.get("final", {})
    scores = {s["doc_id"]: s for s in result.get("source_scores", [])}
    docs = []
    for d in final.get("docs", []):
        s = scores.get(d["doc_id"], {})
        docs.append({"domain": d.get("domain", ""), "metadata": d.get("metadata"),
                     "score": s.get("score"), "tier": s.get("tier")})
    points = source_points(docs)
    places = claim_places(final.get("assumptions", []), final.get("claims", []))
    return {"points": points, "places": places, "arcs": evidence_arcs(final, places, points),
            "unplaced_sources": sum(1 for d in docs
                                    if not country_of(d["domain"], _hint(d.get("metadata"))))}


if __name__ == "__main__":
    config.setup_logging()
    for text in ("Company X launched a model in Hyderabad", "Floods hit Kerala", "Nothing here"):
        print(text, "->", locate(text))  # noqa: T201
    for dom in ("thehindu.com", "bbc.co.uk", "news.example.ac.in", "nasa.gov", "unknown.xyz"):
        print(dom, "->", country_of(dom))  # noqa: T201
