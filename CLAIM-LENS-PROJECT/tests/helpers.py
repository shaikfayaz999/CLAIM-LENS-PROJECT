"""Shared test helpers: fixture loading and the Section 11.2 seam checks."""
from __future__ import annotations

import json
from typing import Any

import config
from schemas import FinalResult, from_dict


def load_json(name: str) -> Any:
    return json.loads((config.FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def load_list(name: str, cls: type) -> list:
    return [from_dict(cls, d) for d in load_json(name)]


def seam_problems(r: FinalResult) -> list[str]:
    """Return a list of contract violations (empty list = all seam checks pass)."""
    problems: list[str] = []
    a_ids = {a.assumption_id for a in r.assumptions}
    d_ids = {d.doc_id for d in r.docs}
    for p in r.passages:
        if p.assumption_id not in a_ids:
            problems.append(f"passage {p.passage_id}: unknown assumption {p.assumption_id}")
        if p.doc_id not in d_ids:
            problems.append(f"passage {p.passage_id}: unknown doc {p.doc_id}")
    in_clusters = [d for c in r.clusters for d in c.doc_ids]
    if sorted(in_clusters) != sorted(d_ids):
        problems.append("every doc must be in exactly one cluster")
    nli_ids = [n.passage_id for n in r.nli_results]
    if sorted(nli_ids) != sorted(p.passage_id for p in r.passages):
        problems.append("every passage needs exactly one NLI result")
    if sorted(s.doc_id for s in r.sources) != sorted(d_ids):
        problems.append("every doc needs exactly one SourceInfo")
    return problems
