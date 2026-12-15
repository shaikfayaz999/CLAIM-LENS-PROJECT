"""Conflict-aware aggregation, verdicts and explanations (Phases 10-12, Sections 8.7 and 9).

STATUS: Prototype (unit-tested offline on fixtures and hand-built cases).

Pure functions: no network, no models. Only this module decides verdicts.

Algorithm (Section 9), per passage p for assumption a:
    nli_strength(p)  = p_entailment - p_contradiction                    in [-1, 1]
    w(p)             = tier weight of p's source (1.0 when use_reliability is False)
    contribution(p)  = relevance(p) x w(p) x nli_strength(p)             (+ supports, - refutes)
Copy-collapsing: passages are grouped by independence cluster of their document; each cluster
keeps ONLY its strongest supporting and strongest refuting contribution. If
cfg.cluster_copy_bonus > 0 the strongest value is multiplied by 1 + bonus x (extra documents
of that cluster agreeing with it), a deliberately tiny corroboration credit (default 0.0).
    S = sum over clusters of the max positive contribution
    R = sum over clusters of the max |negative contribution|
    evidence_strength = |S - R| / (S + R)        (0 if S + R == 0; NOT a probability)
Assumption verdict:
    max(S, R) < min_evidence     -> UNVERIFIED  (INSUFFICIENT_EVIDENCE)
    S / (S + R) >= decision_ratio -> SUPPORTED   (SUPPORTED_STRONG)
    R / (S + R) >= decision_ratio -> REFUTED     (REFUTED_STRONG)
    otherwise                    -> UNVERIFIED  (UNRESOLVED_CONFLICT)
Claim / final verdict: any assumption REFUTED -> REFUTED; all SUPPORTED -> SUPPORTED; else
UNVERIFIED. Ablations via AggregationConfig: use_reliability, use_independence, conflict_aware
(False = one NLI-label vote per cluster, majority wins, no thresholds).
Explanations are templated from real fields only (titles, URLs, tiers, scores): never LLM text.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import config
from schemas import (
    AggregationConfig,
    Assumption,
    AssumptionVerdict,
    Claim,
    ClaimVerdict,
    EvidenceUsed,
    IndependenceCluster,
    NLIResult,
    Passage,
    SourceInfo,
    Verdict,
)

logger = logging.getLogger(__name__)

PASSAGE_PREVIEW_CHARS = 240  # passages are shortened in the explanation only


@dataclass
class _Scored:
    """One passage with everything needed to score it."""

    passage: Passage
    nli: NLIResult
    tier: int
    cluster_id: str
    contribution: float


# --------------------------------------------------------------------------- #
# Phase 10: evidence aggregation
# --------------------------------------------------------------------------- #
def _score_passages(
    assumption: Assumption,
    passages: list[Passage],
    nli_by_passage: dict[str, NLIResult],
    source_by_doc: dict[str, SourceInfo],
    cluster_of: dict[str, str],
    cfg: AggregationConfig,
) -> list[_Scored]:
    """Join passages with their NLI result, source tier and cluster. Skips incomplete joins."""
    scored: list[_Scored] = []
    for p in passages:
        if p.assumption_id != assumption.assumption_id:
            continue
        nli = nli_by_passage.get(p.passage_id)
        if nli is None or nli.assumption_id != p.assumption_id:
            logger.debug("passage %s has no matching NLI result; ignored", p.passage_id)
            continue
        source = source_by_doc.get(p.doc_id)
        if source is None:
            logger.warning("doc %s has no SourceInfo; treated as tier 4", p.doc_id)
        tier = source.tier if source else config.DEFAULT_TIER
        weight = 1.0
        if cfg.use_reliability:
            weight = source.weight if source else config.FALLBACK_TIER_WEIGHTS[config.DEFAULT_TIER]
        nli_strength = nli.p_entailment - nli.p_contradiction
        cluster_id = cluster_of.get(p.doc_id, f"doc:{p.doc_id}") if cfg.use_independence \
            else f"doc:{p.doc_id}"
        scored.append(_Scored(p, nli, tier, cluster_id, p.relevance * weight * nli_strength))
    return scored


def _cluster_scores(scored: list[_Scored], cfg: AggregationConfig) -> tuple[
    dict[str, _Scored], dict[str, _Scored], dict[str, float], dict[str, float]
]:
    """Per cluster: strongest supporting / refuting passage and its (bonus-adjusted) score."""
    best_pos: dict[str, _Scored] = {}
    best_neg: dict[str, _Scored] = {}
    for s in scored:
        if s.contribution > 0 and (s.cluster_id not in best_pos
                                   or s.contribution > best_pos[s.cluster_id].contribution):
            best_pos[s.cluster_id] = s
        elif s.contribution < 0 and (s.cluster_id not in best_neg
                                     or s.contribution < best_neg[s.cluster_id].contribution):
            best_neg[s.cluster_id] = s

    def adjusted(best: dict[str, _Scored], sign: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for cid, top in best.items():
            agreeing = {x.passage.doc_id for x in scored
                        if x.cluster_id == cid and x.contribution * sign > 0}
            extra = max(0, len(agreeing) - 1)
            out[cid] = abs(top.contribution) * (1.0 + cfg.cluster_copy_bonus * extra)
        return out

    return best_pos, best_neg, adjusted(best_pos, 1), adjusted(best_neg, -1)


def _majority_votes(scored: list[_Scored]) -> tuple[dict[str, _Scored], dict[str, _Scored]]:
    """Ablation: one vote per cluster = label of its most relevant non-NEUTRAL passage."""
    chosen: dict[str, _Scored] = {}
    for s in scored:
        if s.nli.label == "NEUTRAL":
            continue
        cur = chosen.get(s.cluster_id)
        if cur is None or s.passage.relevance > cur.passage.relevance:
            chosen[s.cluster_id] = s
    ent = {c: s for c, s in chosen.items() if s.nli.label == "ENTAILMENT"}
    con = {c: s for c, s in chosen.items() if s.nli.label == "CONTRADICTION"}
    return ent, con


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _best_tier(items: dict[str, _Scored]) -> str:
    return f"tier {min(s.tier for s in items.values())}" if items else "none"


def _why(
    verdict: Verdict, reason: str, s_score: float, r_score: float, strength: float,
    n_docs: int, n_origins: int, pos: dict[str, _Scored], neg: dict[str, _Scored],
    cfg: AggregationConfig,
) -> str:
    """One templated sentence built only from numbers computed above."""
    if n_docs == 0:
        return "No relevant evidence passages were found for this assumption."
    scope = f"{_plural(n_docs, 'document')} from {_plural(n_origins, 'independent origin')}"
    sides = (f"support {s_score:.2f} (from {_plural(len(pos), 'origin')}, best {_best_tier(pos)}) "
             f"vs refutation {r_score:.2f} (from {_plural(len(neg), 'origin')}, "
             f"best {_best_tier(neg)})")
    if reason == "INSUFFICIENT_EVIDENCE":
        return (f"{scope}: {sides}; the stronger side is below the minimum of "
                f"{cfg.min_evidence:.2f}, so the evidence is insufficient.")
    if reason == "UNRESOLVED_CONFLICT":
        return (f"{scope}: {sides}; neither side reaches {cfg.decision_ratio:.0%} of the total, "
                "so the conflict is unresolved.")
    return f"{scope}: {sides}; evidence balance {strength:.2f} (not a probability)."


def _decide(
    assumption: Assumption, scored: list[_Scored], cfg: AggregationConfig
) -> AssumptionVerdict:
    n_docs = len({s.passage.doc_id for s in scored})
    n_origins = len({s.cluster_id for s in scored})

    if cfg.conflict_aware:
        best_pos, best_neg, pos_scores, neg_scores = _cluster_scores(scored, cfg)
        s_score, r_score = sum(pos_scores.values()), sum(neg_scores.values())
        total = s_score + r_score
        if max(s_score, r_score) < cfg.min_evidence:
            verdict, reason = "UNVERIFIED", "INSUFFICIENT_EVIDENCE"
        elif s_score / total >= cfg.decision_ratio:
            verdict, reason = "SUPPORTED", "SUPPORTED_STRONG"
        elif r_score / total >= cfg.decision_ratio:
            verdict, reason = "REFUTED", "REFUTED_STRONG"
        else:
            verdict, reason = "UNVERIFIED", "UNRESOLVED_CONFLICT"
    else:  # ablation baseline: simple majority vote of NLI labels, one vote per cluster
        best_pos, best_neg = _majority_votes(scored)
        s_score, r_score = float(len(best_pos)), float(len(best_neg))
        total = s_score + r_score
        if total == 0:
            verdict, reason = "UNVERIFIED", "INSUFFICIENT_EVIDENCE"
        elif s_score > r_score:
            verdict, reason = "SUPPORTED", "SUPPORTED_MAJORITY"
        elif r_score > s_score:
            verdict, reason = "REFUTED", "REFUTED_MAJORITY"
        else:
            verdict, reason = "UNVERIFIED", "UNRESOLVED_CONFLICT"

    strength = abs(s_score - r_score) / total if total > 0 else 0.0
    used = [
        EvidenceUsed(passage_id=s.passage.passage_id, doc_id=s.passage.doc_id, label=s.nli.label,
                     contribution=round(s.contribution, 4), cluster_id=s.cluster_id)
        for s in [*best_pos.values(), *best_neg.values()]
    ]
    used.sort(key=lambda e: (-abs(e.contribution), e.passage_id))
    return AssumptionVerdict(
        assumption_id=assumption.assumption_id, verdict=verdict,  # type: ignore[arg-type]
        support_score=round(s_score, 4), refute_score=round(r_score, 4),
        evidence_strength=round(strength, 4), used_evidence=used, reason_code=reason,
        explanation=_why(verdict, reason, s_score, r_score, strength,  # type: ignore[arg-type]
                         n_docs, n_origins, best_pos, best_neg, cfg),
    )


def aggregate_evidence(
    assumptions: list[Assumption],
    passages: list[Passage],
    nli_results: list[NLIResult],
    sources: list[SourceInfo],
    clusters: list[IndependenceCluster],
    cfg: AggregationConfig | None = None,
) -> list[AssumptionVerdict]:
    """Weigh evidence per assumption: reliability x independence x relevance x NLI.

    Input : outputs of ranker, nli_verifier and reliability (joined by IDs only).
    Output: exactly one AssumptionVerdict per assumption, in input order. An assumption without
            usable evidence is UNVERIFIED (INSUFFICIENT_EVIDENCE); lack of evidence is never
            REFUTED. Never mutates its inputs.
    """
    cfg = cfg or AggregationConfig()
    nli_by_passage = {n.passage_id: n for n in nli_results}
    source_by_doc = {s.doc_id: s for s in sources}
    cluster_of = {d: c.cluster_id for c in clusters for d in c.doc_ids}
    out = []
    for a in assumptions:
        scored = _score_passages(a, passages, nli_by_passage, source_by_doc, cluster_of, cfg)
        out.append(_decide(a, scored, cfg))
    logger.info("aggregate_evidence -> %d verdict(s): %s", len(out),
                {v: sum(1 for x in out if x.verdict == v)
                 for v in ("SUPPORTED", "REFUTED", "UNVERIFIED")})
    return out


# --------------------------------------------------------------------------- #
# Phase 11: claim and final verdicts
# --------------------------------------------------------------------------- #
def _combine(verdicts: list[str]) -> Verdict:
    """Any REFUTED -> REFUTED; all SUPPORTED -> SUPPORTED; otherwise UNVERIFIED."""
    if "REFUTED" in verdicts:
        return "REFUTED"
    if verdicts and all(v == "SUPPORTED" for v in verdicts):
        return "SUPPORTED"
    return "UNVERIFIED"


def aggregate_claims(
    claims: list[Claim], assumptions: list[Assumption], verdicts: list[AssumptionVerdict]
) -> tuple[list[ClaimVerdict], Verdict]:
    """Combine assumption verdicts into claim verdicts and one final verdict.

    A claim with no assumptions, or an assumption with no verdict, counts as UNVERIFIED.
    """
    by_id = {v.assumption_id: v.verdict for v in verdicts}
    claim_verdicts: list[ClaimVerdict] = []
    for c in claims:
        a_ids = [a.assumption_id for a in assumptions if a.claim_id == c.claim_id]
        claim_verdicts.append(
            ClaimVerdict(c.claim_id, _combine([by_id.get(i, "UNVERIFIED") for i in a_ids]), a_ids)
        )
    return claim_verdicts, _combine([cv.verdict for cv in claim_verdicts])


# --------------------------------------------------------------------------- #
# Phase 12: explanation
# --------------------------------------------------------------------------- #
def _tier_names() -> dict[str, str]:
    try:
        with open(config.SOURCE_TIERS_PATH, encoding="utf-8") as fh:
            names = json.load(fh).get("tier_names", {})
        return {str(k): str(v) for k, v in names.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _shorten(text: str, limit: int = PASSAGE_PREVIEW_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _evidence_lines(
    used: EvidenceUsed, parts: dict[str, Any], tier_names: dict[str, str]
) -> list[str]:
    docs = {d.doc_id: d for d in parts.get("docs", [])}
    passages = {p.passage_id: p for p in parts.get("passages", [])}
    sources = {s.doc_id: s for s in parts.get("sources", [])}
    clusters = {c.cluster_id: c for c in parts.get("clusters", [])}
    doc, passage, source = docs.get(used.doc_id), passages.get(used.passage_id), \
        sources.get(used.doc_id)

    title = doc.title if doc and doc.title else (doc.domain if doc else used.doc_id)
    url = doc.url if doc else ""
    lines = [f"  Evidence:  [{title}]  {url}".rstrip()]
    if passage:
        lines.append(f'    "{_shorten(passage.text)}"')
    relevance = f"{passage.relevance:.2f}" if passage else "n/a"
    lines.append(f"    NLI: {used.label} | Relevance: {relevance} | "
                 f"Contribution: {used.contribution:+.2f}")
    if source:
        name = tier_names.get(str(source.tier), "")
        lines.append(f"    Source reliability: Tier {source.tier}"
                     f"{f' ({name})' if name else ''} - {source.reason}")
    cluster = clusters.get(used.cluster_id)
    if cluster and len(cluster.doc_ids) > 1:
        rep = docs.get(cluster.representative_doc_id)
        rep_name = rep.domain if rep else cluster.representative_doc_id
        lines.append(f"    Independence: 1 of {len(cluster.doc_ids)} documents counted as one "
                     f"origin; representative: {rep_name} ({cluster.reason})")
    else:
        lines.append("    Independence: independent")
    if doc and doc.fact_check_rating:
        lines.append(f"    Fact-check rating: {doc.fact_check_rating}")
    return lines


def generate_explanation(result_parts: dict) -> str:
    """Build the human-readable evidence trail from real fields only (Section 9 template).

    Input : dict with final_verdict, claims, assumptions, docs, passages, nli_results, sources,
            clusters, assumption_verdicts (and optionally claim_verdicts). Missing keys are
            treated as empty. Output: multi-line text; never raises on partial input.
    """
    final = result_parts.get("final_verdict", "UNVERIFIED")
    assumptions: list[Assumption] = result_parts.get("assumptions", []) or []
    verdicts = {v.assumption_id: v for v in result_parts.get("assumption_verdicts", []) or []}
    claims = {c.claim_id: c for c in result_parts.get("claims", []) or []}
    claim_verdicts = {c.claim_id: c for c in result_parts.get("claim_verdicts", []) or []}
    tier_names = _tier_names()

    lines = [f"FINAL VERDICT: {final}"]
    if not assumptions:
        lines.append("No checkable factual claim was found in the input, so nothing was verified.")
        return "\n".join(lines)

    last_claim = None
    for n, a in enumerate(assumptions, start=1):
        if len(claims) > 1 and a.claim_id != last_claim and a.claim_id in claims:
            cv = claim_verdicts.get(a.claim_id)
            suffix = f" -> {cv.verdict}" if cv else ""
            lines.append(f"Claim {a.claim_id}: {claims[a.claim_id].text}{suffix}")
        last_claim = a.claim_id
        v = verdicts.get(a.assumption_id)
        if v is None:
            lines.append(f"Assumption {n}: {a.text}   Verdict: UNVERIFIED (NO_VERDICT)")
            continue
        code = f" ({v.reason_code})" if v.reason_code else ""
        lines.append(f"Assumption {n}: {a.text}   Verdict: {v.verdict}{code}")
        if v.used_evidence:
            for used in v.used_evidence:
                lines.extend(_evidence_lines(used, result_parts, tier_names))
        else:
            lines.append("  Evidence:  none retrieved or none relevant")
        if v.explanation:
            lines.append(f"  Why: {v.explanation}")
    return "\n".join(lines)


if __name__ == "__main__":
    from schemas import EvidenceDoc
    from tests.helpers import load_list

    config.setup_logging()
    A = load_list("02_assumptions", Assumption)
    D = load_list("04_docs", EvidenceDoc)
    P = load_list("05_passages", Passage)
    N = load_list("06_nli_results", NLIResult)
    S = load_list("07_sources", SourceInfo)
    K = load_list("08_clusters", IndependenceCluster)
    C = [Claim("c1", "Company X launched a new AI model in Hyderabad in March 2026.")]
    AV = aggregate_evidence(A, P, N, S, K)
    CV, FINAL = aggregate_claims(C, A, AV)
    print(generate_explanation({  # noqa: T201
        "final_verdict": FINAL, "claims": C, "assumptions": A, "docs": D, "passages": P,
        "nli_results": N, "sources": S, "clusters": K, "assumption_verdicts": AV,
        "claim_verdicts": CV}))
