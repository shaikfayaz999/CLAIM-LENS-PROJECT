"""Assumption generation and query generation (Phases 3-4, Master Prompt Section 8.2).

STATUS: Prototype (unit-tested offline with a fake LLM; not yet run against the live API).

generate_assumptions: list[Claim] -> list[Assumption]  (used by generate_queries / ranker / NLI)
generate_queries:     list[Assumption] -> list[Query]  (used by retriever)
Must NOT: decide whether anything is true. Queries must be neutral.

Design
* One LLM call per claim (assumptions) and one per assumption (queries), prompts in prompts/.
* Replies are parsed defensively and cleaned: standalone sentences only, no duplicates, optional
  fields are None (never ""), caps from config.py.
* If the LLM fails, assumptions fall back to the claim text itself (a claim is already a
  standalone sentence) and queries fall back to deterministic templates, so the pipeline keeps
  working. Queries are topped up with templates for any missing kind, so every assumption gets
  at least one fact_check and one official-source query when the cap allows.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import config
from modules import llm_client
from schemas import Assumption, Claim, Query

logger = logging.getLogger(__name__)

ASSUMPTION_PROMPT = "assumption_generation.txt"
QUERY_PROMPT = "query_generation.txt"
QUERY_KINDS = ("keyword", "natural", "official", "fact_check")
_OPTIONAL_FIELDS = ("entity", "action", "object", "date", "location")
_BIASED_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in config.BIASED_QUERY_WORDS) + r")\b", re.IGNORECASE
)


def _norm(text: str) -> str:
    """Key for duplicate detection."""
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def _opt(value: Any) -> str | None:
    """Optional field -> stripped string or None (never an empty string)."""
    if value is None or isinstance(value, (dict, list)):
        return None
    text = " ".join(str(value).split())
    return text if text and text.lower() not in ("null", "none", "n/a") else None


# --------------------------------------------------------------------------- #
# Phase 3: assumptions
# --------------------------------------------------------------------------- #
def parse_assumptions(raw: str) -> list[dict[str, Any]] | None:
    """Parse a reply into dicts with keys text + optional fields. None = unparseable."""
    data = llm_client.extract_json(raw)
    if isinstance(data, dict):
        data = data.get("assumptions", data.get("result"))
    if not isinstance(data, list):
        return None
    out: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, str):
            out.append({"text": item})
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            out.append(item)
    return out


def clean_assumptions(items: list[dict[str, Any]], claim: Claim, max_n: int) -> list[Assumption]:
    """Turn parsed dicts into numbered Assumption objects. Pure function."""
    out: list[Assumption] = []
    seen: set[str] = set()
    for item in items:
        text = " ".join(str(item.get("text", "")).split())
        if text.endswith("?") or len(text.split()) < config.ASSUMPTION_MIN_WORDS:
            continue
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        fields = {name: _opt(item.get(name)) for name in _OPTIONAL_FIELDS}
        out.append(
            Assumption(
                assumption_id=f"{claim.claim_id}.a{len(out) + 1}",
                claim_id=claim.claim_id,
                text=text,
                **fields,
            )
        )
        if len(out) >= max_n:
            break
    return out


def _assumptions_for_claim(claim: Claim) -> list[Assumption]:
    prompt = llm_client.load_prompt(
        ASSUMPTION_PROMPT, claim=claim.text, max_assumptions=config.MAX_ASSUMPTIONS_PER_CLAIM
    )
    try:
        raw = llm_client.complete(prompt, max_tokens=config.ASSUMPTION_LLM_MAX_TOKENS)
    except Exception as exc:  # llm_client should not raise, but never crash the pipeline
        logger.warning("assumption LLM call raised for %s: %s", claim.claim_id, exc)
        raw = ""
    items = parse_assumptions(raw) if raw else None
    cleaned = (
        clean_assumptions(items, claim, config.MAX_ASSUMPTIONS_PER_CLAIM) if items else []
    )
    if not cleaned:
        logger.warning("no usable assumptions for %s; using the claim itself", claim.claim_id)
        cleaned = [Assumption(assumption_id=f"{claim.claim_id}.a1", claim_id=claim.claim_id,
                              text=" ".join(claim.text.split()))]
    return cleaned


def generate_assumptions(claims: list[Claim]) -> list[Assumption]:
    """Break each claim into standalone, testable assumptions.

    Input : claims from claim_extractor.
    Output: Assumptions with ids cN.aM (text = standalone sentence, optional entity / action /
            object / date / location). Never empty for a non-empty claim; never raises.
    """
    out: list[Assumption] = []
    for claim in claims:
        if not claim.text.strip():
            continue
        out.extend(_assumptions_for_claim(claim))
    logger.info("generate_assumptions -> %d assumption(s) from %d claim(s)", len(out), len(claims))
    return out


# --------------------------------------------------------------------------- #
# Phase 4: queries
# --------------------------------------------------------------------------- #
def is_neutral(query_text: str) -> bool:
    """True when the query contains no word that presupposes a verdict."""
    return _BIASED_RE.search(query_text) is None


def template_queries(assumption: Assumption) -> list[tuple[str, str]]:
    """Deterministic (text, kind) queries built from the assumption alone. No LLM."""
    text = assumption.text.rstrip(".! ")
    key_terms = " ".join(t for t in (assumption.entity, assumption.action, assumption.object,
                                     assumption.location, assumption.date) if t)
    return [
        ("keyword", key_terms or text),
        ("natural", text),
        ("official", f"{text} official statement"),
        ("fact_check", f"{text} fact check"),
    ]


def parse_queries(raw: str) -> list[tuple[str, str]] | None:
    """Parse a reply into (text, kind) pairs. None = unparseable."""
    data = llm_client.extract_json(raw)
    if isinstance(data, dict):
        data = data.get("queries", data.get("result"))
    if not isinstance(data, list):
        return None
    pairs: list[tuple[str, str]] = []
    for item in data:
        if isinstance(item, str):
            pairs.append((item, "keyword"))
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            kind = str(item.get("kind", "keyword")).strip().lower().replace(" ", "_")
            pairs.append((item["text"], kind if kind in QUERY_KINDS else "keyword"))
    return pairs


def clean_queries(
    llm_pairs: list[tuple[str, str]], assumption: Assumption, max_n: int
) -> list[Query]:
    """Neutral, de-duplicated queries (LLM first, then template top-up). Pure function."""
    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(text: str, kind: str) -> None:
        text = " ".join(text.split())
        key = _norm(text)
        if not key or key in seen or len(chosen) >= max_n:
            return
        if not is_neutral(text):
            logger.debug("dropped non-neutral query: %r", text)
            return
        seen.add(key)
        chosen.append((text, kind))

    for text, kind in llm_pairs:
        add(text, kind)
    present = {k for _, k in chosen}
    for kind, text in template_queries(assumption):  # cover kinds the model left out
        if kind not in present:
            add(text, kind)
            present.add(kind)
    return [
        Query(query_id=f"{assumption.assumption_id}.q{n}", assumption_id=assumption.assumption_id,
              text=text, kind=kind)  # type: ignore[arg-type]
        for n, (text, kind) in enumerate(chosen, start=1)
    ]


def _queries_for_assumption(a: Assumption, max_n: int) -> list[Query]:
    prompt = llm_client.load_prompt(QUERY_PROMPT, assumption=a.text, max_queries=max_n)
    try:
        raw = llm_client.complete(prompt, max_tokens=config.QUERY_LLM_MAX_TOKENS)
    except Exception as exc:
        logger.warning("query LLM call raised for %s: %s", a.assumption_id, exc)
        raw = ""
    pairs = parse_queries(raw) if raw else None
    if pairs is None:
        logger.warning("no usable queries for %s; using templates", a.assumption_id)
    return clean_queries(pairs or [], a, max_n)


def generate_queries(
    assumptions: list[Assumption],
    max_per_assumption: int = config.MAX_QUERIES_PER_ASSUMPTION,
) -> list[Query]:
    """Generate neutral search queries for every assumption.

    Input : assumptions. Output: Queries with ids cN.aM.qK (kinds keyword / natural / official /
            fact_check), at most max_per_assumption each. Never raises.
    """
    if max_per_assumption < 1:
        return []
    out: list[Query] = []
    for a in assumptions:
        out.extend(_queries_for_assumption(a, max_per_assumption))
    logger.info("generate_queries -> %d query(ies)", len(out))
    return out


if __name__ == "__main__":
    config.setup_logging()
    demo = generate_assumptions([Claim("c1", "Company X launched a new AI model in Hyderabad.")])
    for q in generate_queries(demo):
        print(q)  # noqa: T201
