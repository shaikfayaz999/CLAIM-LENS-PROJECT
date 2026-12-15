"""NLI verification with a DeBERTa cross-encoder (Phase 7, Section 8.5).

STATUS: Prototype (tested offline with a tiny randomly-initialised model and fake probabilities;
the real cross-encoder/nli-deberta-v3-base has not been run in the build sandbox because model
downloads are blocked there).

Premise = passage text, hypothesis = assumption text. Exactly one NLIResult per passage.
Used by: aggregator. Must NOT produce a final verdict (NLI is one signal).

* Label order is read from model.config.id2label (never hard-coded).
* Softmax over logits, batched inference, inputs truncated to config.NLI_MAX_TOKENS.
* If the model cannot be loaded or a batch fails, the problem is logged and [] / the affected
  passages are omitted; the aggregator ignores passages without an NLI result.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

import config
from schemas import Assumption, NLIResult, Passage

logger = logging.getLogger(__name__)

_bundle: Any = None  # lazily loaded (tokenizer, model, label_index); only mutable module state
_CANONICAL = {"entailment": "ENTAILMENT", "contradiction": "CONTRADICTION", "neutral": "NEUTRAL"}


def label_index(id2label: dict[Any, str]) -> dict[str, int]:
    """Map ENTAILMENT / CONTRADICTION / NEUTRAL to output column using the model's own config."""
    found: dict[str, int] = {}
    for idx, name in id2label.items():
        canonical = _CANONICAL.get(str(name).strip().lower())
        if canonical:
            found[canonical] = int(idx)
    if set(found) != set(_CANONICAL.values()):
        raise ValueError(
            f"model id2label does not name entailment/contradiction/neutral: {id2label}"
        )
    return found


def _load() -> tuple[Any, Any, dict[str, int]]:
    """Load tokenizer + model once (lazy singleton). Raises if they cannot be loaded."""
    global _bundle
    if _bundle is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info("loading NLI model %s", config.NLI_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(config.NLI_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
        model.eval()
        _bundle = (tokenizer, model, label_index(model.config.id2label))
    return _bundle


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise, numerically stable softmax."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _probabilities(premises: list[str], hypotheses: list[str]) -> np.ndarray:
    """Model probabilities in canonical column order [ENTAILMENT, CONTRADICTION, NEUTRAL]."""
    import torch

    tokenizer, model, idx = _load()
    enc = tokenizer(premises, hypotheses, truncation=True, max_length=config.NLI_MAX_TOKENS,
                    padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.detach().cpu().numpy().astype(np.float64)
    probs = softmax(logits)
    return probs[:, [idx["ENTAILMENT"], idx["CONTRADICTION"], idx["NEUTRAL"]]]


def _to_result(passage: Passage, p: np.ndarray) -> NLIResult:
    labels = ("ENTAILMENT", "CONTRADICTION", "NEUTRAL")
    return NLIResult(
        passage_id=passage.passage_id, assumption_id=passage.assumption_id,
        label=labels[int(np.argmax(p))],  # type: ignore[arg-type]
        p_entailment=float(p[0]), p_contradiction=float(p[1]), p_neutral=float(p[2]))


# ---------- public API (frozen signature, Section 8.5) ----------
def verify_with_nli(assumptions: list[Assumption], passages: list[Passage]) -> list[NLIResult]:
    """Run NLI for every passage (premise) against its assumption (hypothesis).

    Input : assumptions, ranked passages.
    Output: one NLIResult per passage (same order). Passages whose assumption is unknown, or whose
            batch failed, are omitted (logged); [] if the model cannot be loaded. Never raises.
    """
    hypothesis_of = {a.assumption_id: a.text for a in assumptions}
    usable = [p for p in passages if p.assumption_id in hypothesis_of]
    if len(usable) < len(passages):
        logger.warning("%d passage(s) reference unknown assumptions; skipped",
                       len(passages) - len(usable))
    results: list[NLIResult] = []
    step = max(1, config.NLI_BATCH_SIZE)
    for start in range(0, len(usable), step):
        batch = usable[start : start + step]
        try:
            probs = _probabilities([p.text for p in batch],
                                   [hypothesis_of[p.assumption_id] for p in batch])
        except Exception as exc:
            logger.error("NLI batch %d-%d failed: %s", start, start + len(batch), exc)
            continue
        results.extend(_to_result(p, row) for p, row in zip(batch, probs, strict=True))
    logger.info("verify_with_nli -> %d result(s) for %d passage(s)", len(results), len(passages))
    return results


if __name__ == "__main__":
    config.setup_logging()
    a = [Assumption("c1.a1", "c1", "Company X launched a new AI model.")]
    p = [Passage("a1b2c3d4e5f6#0", "a1b2c3d4e5f6", "c1.a1", "Company X announced Model Y.", 0.8)]
    for r in verify_with_nli(a, p):
        print(r)  # noqa: T201
