"""Semantic ranking + passage extraction with SBERT (Phase 6, Section 8.4).

STATUS: Prototype (unit-tested offline with a fake embedder; the real SBERT model has not been
run in the build sandbox because model downloads are blocked there).

Input : assumptions + docs.  Output: list[Passage] sorted by (assumption_id, -relevance).
Used by: nli_verifier.verify_with_nli.  Must NOT decide truth: relevance is not support.

* Each document is split into windows of 1-3 consecutive sentences (config.PASSAGE_*).
* Windows and assumptions are embedded with SBERT; relevance = cosine similarity.
* For each assumption only the docs retrieved for THAT assumption are ranked. Windows below
  config.MIN_RELEVANCE are dropped; at most top_k are kept, and at most
  config.MAX_PASSAGES_PER_DOC per document so one long page cannot crowd out other sources.
* passage_id = <doc_id>#<n> with n counting that document's kept passages.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

import config
from schemas import Assumption, EvidenceDoc, Passage

logger = logging.getLogger(__name__)

_model: Any = None  # lazily loaded SentenceTransformer (the only module-level mutable state)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def _get_model() -> Any:
    """Load the SBERT model once (lazy singleton). Raises if it cannot be loaded."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("loading SBERT model %s", config.SBERT_MODEL)
        _model = SentenceTransformer(config.SBERT_MODEL)
    return _model


def _embed(texts: list[str]) -> np.ndarray:
    """L2-normalised embeddings, shape (len(texts), dim); cosine similarity = dot product."""
    vectors = _get_model().encode(
        texts, batch_size=config.SBERT_BATCH_SIZE, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


# ---------- passage extraction ----------
def split_into_windows(text: str) -> list[str]:
    """Split text into windows of up to PASSAGE_WINDOW_SENTENCES sentences (stride PASSAGE_STRIDE).

    Windows are clipped to PASSAGE_MAX_CHARS and very short ones are dropped.
    """
    flat = " ".join((text or "").split())
    sentences = [s.strip() for s in _SENT_SPLIT.split(flat) if s.strip()]
    if not sentences:
        return []
    size, stride = config.PASSAGE_WINDOW_SENTENCES, max(1, config.PASSAGE_STRIDE)
    windows: list[str] = []
    start = 0
    while True:
        chunk = " ".join(sentences[start : start + size])[: config.PASSAGE_MAX_CHARS]
        if len(chunk) >= config.MIN_PASSAGE_CHARS:
            windows.append(chunk)
        if start + size >= len(sentences):
            break
        start += stride
    return windows


def _natural_key(assumption_id: str) -> tuple[int, ...]:
    """'c1.a10' sorts after 'c1.a2'."""
    return tuple(int(n) for n in re.findall(r"\d+", assumption_id))


# ---------- public API (frozen signature, Section 8.4) ----------
def rank_evidence(
    assumptions: list[Assumption], docs: list[EvidenceDoc], top_k: int = config.TOP_K_PASSAGES
) -> list[Passage]:
    """Rank evidence passages by semantic relevance to each assumption.

    Input : assumptions, retrieved docs, top_k per assumption.
    Output: Passages (relevance = cosine similarity >= config.MIN_RELEVANCE), sorted by
            (assumption_id, -relevance). [] when nothing is relevant or SBERT fails (logged).
    """
    if not assumptions or not docs or top_k < 1:
        return []

    windows: list[tuple[int, str]] = []  # (doc index, text)
    for di, doc in enumerate(docs):
        windows.extend((di, w) for w in split_into_windows(doc.text))
    if not windows:
        return []

    try:
        w_vec = _embed([w for _, w in windows])
        a_vec = _embed([a.text for a in assumptions])
    except Exception as exc:  # model missing, out of memory ...
        logger.error("SBERT ranking failed: %s", exc)
        return []

    sims = a_vec @ w_vec.T  # (n_assumptions, n_windows)
    order = sorted(
        range(len(assumptions)), key=lambda i: _natural_key(assumptions[i].assumption_id)
    )
    per_doc_count: dict[str, int] = {}
    out: list[Passage] = []
    for ai in order:
        a = assumptions[ai]
        allowed = {di for di, d in enumerate(docs) if a.assumption_id in d.assumption_ids}
        ranked = sorted(
            (wi for wi, (di, _) in enumerate(windows) if di in allowed),
            key=lambda wi: (-float(sims[ai, wi]), wi),  # ties: earlier doc / earlier window
        )
        taken_per_doc: dict[int, int] = {}
        kept = 0
        for wi in ranked:
            score = float(sims[ai, wi])
            if score < config.MIN_RELEVANCE or kept >= top_k:
                break
            di, text = windows[wi]
            if taken_per_doc.get(di, 0) >= config.MAX_PASSAGES_PER_DOC:
                continue
            taken_per_doc[di] = taken_per_doc.get(di, 0) + 1
            doc_id = docs[di].doc_id
            n = per_doc_count.get(doc_id, 0)
            per_doc_count[doc_id] = n + 1
            out.append(Passage(passage_id=f"{doc_id}#{n}", doc_id=doc_id,
                               assumption_id=a.assumption_id, text=text,
                               relevance=round(min(score, 1.0), 4)))
            kept += 1
    logger.info("rank_evidence -> %d passage(s) for %d assumption(s)", len(out), len(assumptions))
    return out


if __name__ == "__main__":
    config.setup_logging()
    demo_a = [Assumption("c1.a1", "c1", "Company X launched a new AI model in Hyderabad.")]
    demo_d = [EvidenceDoc("a1b2c3d4e5f6", "https://x.example/a", "t", "x.example",
                          "Company X announced Model Y at an event in Hyderabad. It rained.",
                          assumption_ids=["c1.a1"])]
    for p in rank_evidence(demo_a, demo_d):
        print(p)  # noqa: T201
