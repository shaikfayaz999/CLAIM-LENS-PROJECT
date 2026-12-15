"""Regenerate tests/fixtures/01..09 from the Master Prompt Appendix B worked example.

Hand-written, illustrative data. Replace with real module outputs as modules mature.
Run: python scripts/make_fixtures.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from schemas import (  # noqa: E402
    Assumption,
    AssumptionVerdict,
    Claim,
    ClaimVerdict,
    EvidenceDoc,
    EvidenceUsed,
    IndependenceCluster,
    NLIResult,
    Passage,
    Query,
    SourceInfo,
)

D1, D2 = "a1b2c3d4e5f6", "b2c3d4e5f6a1"
TXT = "Company X announced Model Y at an event in Hyderabad on 12 March 2026."

claims = [Claim("c1", "Company X launched a new AI model in Hyderabad in March 2026.",
                "Company X launched a new AI model in Hyderabad in March 2026.")]
assumptions = [
    Assumption("c1.a1", "c1", "Company X launched a new AI model.", entity="Company X",
               action="launched", object="AI model"),
    Assumption("c1.a2", "c1", "Company X's AI model launch took place in Hyderabad.",
               entity="Company X", location="Hyderabad"),
    Assumption("c1.a3", "c1", "Company X's AI model launch took place in March 2026.",
               entity="Company X", date="March 2026"),
]
queries = [
    Query("c1.a1.q1", "c1.a1", "Company X new AI model launch", "keyword"),
    Query("c1.a1.q2", "c1.a1", "Company X AI model official announcement", "official"),
    Query("c1.a2.q1", "c1.a2", "Company X AI model launch Hyderabad", "keyword"),
]
all_a = [a.assumption_id for a in assumptions]
all_q = [q.query_id for q in queries]
docs = [
    EvidenceDoc(D1, "https://company-x.example/news/model-y", "Company X announces Model Y",
                "company-x.example", TXT, "web", all_q, all_a, "2026-03-12"),
    EvidenceDoc(D2, "https://news-one.example/tech/model-y", "News One: Model Y launched",
                "news-one.example", TXT + " (News One)", "web", all_q, all_a, "2026-03-13"),
]
passages, nli = [], []
for a in assumptions:
    for _i, d in enumerate((D1, D2)):
        pid = f"{d}#{all_a.index(a.assumption_id)}"
        passages.append(Passage(pid, d, a.assumption_id, TXT, 0.87))
        nli.append(NLIResult(pid, a.assumption_id, "ENTAILMENT", 0.92, 0.02, 0.06))
sources = [SourceInfo(D1, "company-x.example", 1, 1.0, "Official company site (example)"),
           SourceInfo(D2, "news-one.example", 2, 0.8, "Established news (example)")]
clusters = [IndependenceCluster("k1", [D1, D2], D1, "near-duplicate text (Jaccard >= 0.6)")]
verdicts = [
    AssumptionVerdict(
        a.assumption_id, "SUPPORTED", 0.783, 0.0, 1.0,
        [EvidenceUsed(f"{D1}#{n}", D1, "ENTAILMENT", 0.783, "k1")],
        "SUPPORTED_STRONG", "2 documents, 1 independent origin")
    for n, a in enumerate(assumptions)
]
claim_verdicts = [ClaimVerdict("c1", "SUPPORTED", all_a)]

files = {"01_claims": claims, "02_assumptions": assumptions, "03_queries": queries,
         "04_docs": docs, "05_passages": passages, "06_nli_results": nli,
         "07_sources": sources, "08_clusters": clusters,
         "09_verdicts": {"assumption_verdicts": verdicts, "claim_verdicts": claim_verdicts,
                         "final_verdict": "SUPPORTED"}}


def _plain(obj):
    if isinstance(obj, list):
        return [_plain(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    return dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj


if __name__ == "__main__":
    config.FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, obj in files.items():
        path = config.FIXTURES_DIR / f"{name}.json"
        path.write_text(json.dumps(_plain(obj), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print("wrote", path.relative_to(config.ROOT_DIR))
