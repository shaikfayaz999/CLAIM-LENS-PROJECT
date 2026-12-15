"""0-100 reliability score + label for every evidence source (v2 extension, display layer).

STATUS: Prototype (unit-tested offline).

Input : the docs and the SourceInfo list that reliability.score_sources already produced.
Output: list[SourceScore], one per doc, in doc order.
Used by: investigation.py and the web interface.

The VERDICT is untouched: aggregation still uses the tier weight from data/source_tiers.json
exactly as in Master Prompt Section 9. This module only turns that same weight into a number:

    score = round(tier_weight * 100) - small penalty for an insecure (http://) URL

and uses the tier name from the JSON as the label. There are no domain lists here; the lists
live in data/source_tiers.json (Master Prompt Section 13).
"""
from __future__ import annotations

import logging
from typing import Any

import config
from modules.reliability import load_tier_config
from schemas import EvidenceDoc, SourceInfo
from schemas_ext import SourceScore

logger = logging.getLogger(__name__)


def _tier_name(cfg: dict[str, Any], tier: int) -> str:
    names = cfg.get("tier_names") or {}
    return str(names.get(str(tier)) or f"Tier {tier}")


def score_for(info: SourceInfo, doc: EvidenceDoc | None, cfg: dict[str, Any]) -> SourceScore:
    """Build the SourceScore of one source. Pure function."""
    score = int(round(info.weight * 100))
    reasons = [f"Tier {info.tier} ({_tier_name(cfg, info.tier)}): {info.reason}"]
    if doc is not None and doc.url.lower().startswith("http://"):
        score -= config.SOURCE_SCORE_INSECURE_PENALTY
        reasons.append(f"Insecure http:// link (-{config.SOURCE_SCORE_INSECURE_PENALTY})")
    if doc is not None and doc.source_kind == "fact_check":
        reasons.append("Fact-checker record" + (f": rated '{doc.fact_check_rating}'"
                                               if doc.fact_check_rating else ""))
    provider = (doc.metadata or {}).get("provider") if doc is not None else None
    if provider:
        reasons.append(f"Found via {provider}")
    return SourceScore(doc_id=info.doc_id, domain=info.domain, tier=info.tier,
                       score=max(0, min(100, score)), label=_tier_name(cfg, info.tier),
                       reasons=reasons)


def score_sources_0_100(docs: list[EvidenceDoc], sources: list[SourceInfo]) -> list[SourceScore]:
    """One SourceScore per SourceInfo (matched to its doc by doc_id)."""
    cfg = load_tier_config()
    by_id = {d.doc_id: d for d in docs}
    out = [score_for(s, by_id.get(s.doc_id), cfg) for s in sources]
    logger.info("score_sources_0_100 -> %d score(s)", len(out))
    return out


def summarise_by_domain(scores: list[SourceScore]) -> list[dict[str, Any]]:
    """Group scores by domain for the "Sources" panel: best-scoring domains first."""
    groups: dict[str, dict[str, Any]] = {}
    for s in scores:
        g = groups.setdefault(s.domain, {"domain": s.domain, "tier": s.tier, "score": s.score,
                                         "label": s.label, "documents": 0})
        g["documents"] += 1
    return sorted(groups.values(), key=lambda g: (-g["score"], g["domain"]))


if __name__ == "__main__":
    config.setup_logging()
    demo_docs = [EvidenceDoc("a1b2c3d4e5f6", "https://reuters.com/x", "t", "reuters.com", "x" * 50)]
    demo_src = [SourceInfo("a1b2c3d4e5f6", "reuters.com", 2, 0.8, "listed domain reuters.com")]
    for sc in score_sources_0_100(demo_docs, demo_src):
        print(sc)  # noqa: T201
