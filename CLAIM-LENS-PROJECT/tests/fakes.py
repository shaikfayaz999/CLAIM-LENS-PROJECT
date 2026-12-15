"""Offline test doubles for the four external dependencies (LLM, search, SBERT, NLI).

They let the REAL pipeline wiring, ranker windows, reliability, independence and aggregator code
run in tests without network or model downloads. They are crude on purpose (word overlap), so
they prove the plumbing and the decision logic, NOT the quality of the real models.
"""
from __future__ import annotations

import json
import re
import zlib
from typing import Any

import numpy as np

from modules import llm_client, nli_verifier, ranker
from schemas import EvidenceDoc, Query, make_doc_id

_STOP = {"a", "an", "the", "in", "at", "on", "of", "to", "and", "is", "was", "s", "it", "for"}
_DIM = 512


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


# ---------- LLM ----------
def fake_llm(prompt: str, **_kw: Any) -> str:
    """Answer the three prompt kinds like a well-behaved model would."""
    if "extract checkable factual claims" in prompt:
        text = prompt.split("TEXT\n", 1)[1].strip()
        return json.dumps([{"claim": text, "span": text}])
    if "break ONE factual claim" in prompt:
        claim = prompt.split("CLAIM\n", 1)[1].strip().rstrip(".")
        if claim.startswith("Company X launched"):
            return json.dumps([
                {"text": "Company X launched a new AI model.", "entity": "Company X",
                 "action": "launched", "object": "AI model", "date": None, "location": None},
                {"text": "Company X's AI model launch took place in Hyderabad.",
                 "entity": "Company X", "action": None, "object": None, "date": None,
                 "location": "Hyderabad"},
                {"text": "Company X's AI model launch took place in March 2026.",
                 "entity": "Company X", "action": None, "object": None, "date": "March 2026",
                 "location": None}])
        return json.dumps([{"text": claim + ".", "entity": None, "action": None, "object": None,
                            "date": None, "location": None}])
    if "write web search queries" in prompt:
        a = prompt.split("ASSUMPTION\n", 1)[1].strip().rstrip(".")
        return json.dumps([{"text": " ".join(words(a)), "kind": "keyword"},
                           {"text": a + " official statement", "kind": "official"}])
    return ""


# ---------- SBERT ----------
_SHARED = 0.35  # shared component: lifts related pairs to ~0.55-0.8 like a real sentence model,
#                  while unrelated texts stay near 0.26, below config.MIN_RELEVANCE (0.30)


def fake_embed(texts: list[str]) -> np.ndarray:
    """Hashed bag-of-words plus a shared component, L2-normalised (cosine ~ word overlap)."""
    out = np.zeros((len(texts), _DIM + 1), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in set(words(t)):
            out[i, zlib.crc32(w.encode()) % _DIM] = 1.0
        norm = np.linalg.norm(out[i, :_DIM])
        if norm:
            out[i, :_DIM] /= norm
        out[i, _DIM] = _SHARED ** 0.5
        out[i] /= np.linalg.norm(out[i])
    return out


# ---------- NLI ----------
def fake_nli_probabilities(premises: list[str], hypotheses: list[str]) -> np.ndarray:
    """Columns [ENTAILMENT, CONTRADICTION, NEUTRAL]. Enough word overlap = entailment, unless the
    premise contains a denial word, then contradiction; otherwise neutral."""
    rows = []
    for prem, hyp in zip(premises, hypotheses, strict=True):
        h, p = set(words(hyp)), set(words(prem))
        overlap = len(h & p) / len(h) if h else 0.0
        if overlap >= 0.45:
            denial = {"denied", "never", "false", "not"} & p
            rows.append([0.03, 0.94, 0.03] if denial else [0.94, 0.03, 0.03])
        else:
            rows.append([0.1, 0.1, 0.8])
    return np.array(rows, dtype=np.float64)


# ---------- search ----------
def make_doc(url: str, text: str, title: str = "", *, kind: str = "web") -> EvidenceDoc:
    from urllib.parse import urlsplit

    host = urlsplit(url).netloc.lower().removeprefix("www.")
    return EvidenceDoc(doc_id=make_doc_id(url), url=url, title=title or f"Page at {host}",
                       domain=host, text=text, source_kind=kind)  # type: ignore[arg-type]


def fake_retriever(docs: list[EvidenceDoc]):
    """retrieve_evidence stand-in: every doc is found by every query (IDs set like the real one)."""

    def retrieve(queries: list[Query], max_results_per_query: int = 5) -> list[EvidenceDoc]:
        if not queries:
            return []
        a_ids = sorted({q.assumption_id for q in queries})
        q_ids = [q.query_id for q in queries]
        return [
            EvidenceDoc(**{**d.__dict__, "retrieved_by": list(q_ids),
                           "assumption_ids": list(a_ids)})
            for d in docs
        ]

    return retrieve


def install(monkeypatch, docs: list[EvidenceDoc]) -> None:
    """Replace the four external dependencies for one test."""
    import evaluate
    import pipeline

    monkeypatch.setattr(llm_client, "complete", fake_llm)
    monkeypatch.setattr(ranker, "_embed", fake_embed)
    monkeypatch.setattr(nli_verifier, "_probabilities", fake_nli_probabilities)
    monkeypatch.setattr(pipeline, "retrieve_evidence", fake_retriever(docs))
    monkeypatch.setattr(evaluate, "retrieve_evidence", fake_retriever(docs))


ANNOUNCE = "Company X announced Model Y at an event in Hyderabad on 12 March 2026."
DENIAL = ("Company X denied that it launched a new AI model; the Hyderabad event on "
          "12 March 2026 never took place.")
CLAIM = "Company X launched a new AI model in Hyderabad in March 2026."
