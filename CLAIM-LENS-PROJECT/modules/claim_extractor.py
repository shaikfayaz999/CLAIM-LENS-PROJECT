"""Claim extraction + decomposition (Phase 2, Master Prompt Section 8.1).

STATUS: Prototype (unit-tested offline with a fake LLM; not yet run against the live API).

Input : raw text (article / post / statement) and an optional reference date.
Output: list[Claim] with IDs c1, c2 ... (atomic, self-contained factual sentences).
Used by: assumptions.generate_assumptions.
Must NOT: web search, NLI, verdicts.

How it works
1. Build the prompt from prompts/claim_extraction.txt and call llm_client.complete().
2. Parse the reply defensively (code fences, extra prose, strings or {"claim","span"} objects).
3. Clean: resolve leftover "yesterday/today/tomorrow", drop questions / opinions / fragments,
   de-duplicate, cap at config.MAX_CLAIMS.
4. If the LLM is unavailable or returns nothing usable, fall back to plain sentence splitting
   (logged as a WARNING). That fallback is NOT decomposition: pronouns stay unresolved.
"""
from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import config
from modules import llm_client
from schemas import Claim

logger = logging.getLogger(__name__)

PROMPT_NAME = "claim_extraction.txt"

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_OPINION_RE = re.compile(
    r"^\s*(i think|i believe|i feel|in my opinion|imo|i guess|personally|i hope|i wish)\b",
    re.IGNORECASE,
)
_RELATIVE_DAYS = {"yesterday": -1, "today": 0, "tomorrow": 1}
_RELATIVE_RE = re.compile(r"\b(yesterday|today|tomorrow)\b", re.IGNORECASE)


# ---------- prompt ----------
def build_prompt(text: str, reference_date: date, max_claims: int) -> str:
    """Fill prompts/claim_extraction.txt."""
    return llm_client.load_prompt(
        PROMPT_NAME,
        reference_date=reference_date.isoformat(),
        max_claims=max_claims,
        text=text,
    )


# ---------- parsing the LLM reply ----------
def parse_llm_output(raw: str) -> list[tuple[str, str]] | None:
    """Parse the reply into (claim_text, span) pairs.

    Returns None when nothing JSON-like could be parsed (caller falls back), and [] when the
    model validly answered "no claims".
    """
    data = llm_client.extract_json(raw)
    if isinstance(data, dict):  # tolerate {"claims": [...]}
        data = data.get("claims", data.get("result"))
    if not isinstance(data, list):
        return None
    pairs: list[tuple[str, str]] = []
    for item in data:
        if isinstance(item, str):
            pairs.append((item, ""))
        elif isinstance(item, dict):
            text = item.get("claim") or item.get("text") or ""
            span = item.get("span") or item.get("original_span") or ""
            if isinstance(text, str) and isinstance(span, str):
                pairs.append((text, span))
    return pairs


# ---------- cleaning ----------
def resolve_relative_dates(text: str, reference_date: date) -> str:
    """Replace leftover 'yesterday' / 'today' / 'tomorrow' with 'on <ISO date>'.

    The LLM is asked to do this already; this is a deterministic safety net.
    """

    def _sub(match: re.Match[str]) -> str:
        offset = _RELATIVE_DAYS[match.group(1).lower()]
        return f"on {(reference_date + timedelta(days=offset)).isoformat()}"

    return _RELATIVE_RE.sub(_sub, text)


def _normalise(text: str) -> str:
    """Key used for duplicate detection."""
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def _is_checkable(text: str) -> bool:
    """Reject questions, opinion openers and fragments that are too short."""
    if text.endswith("?"):
        return False
    if _OPINION_RE.match(text):
        return False
    return len(text.split()) >= config.CLAIM_MIN_WORDS


def clean_claims(
    pairs: list[tuple[str, str]], input_text: str, reference_date: date, max_claims: int
) -> list[Claim]:
    """Turn (text, span) pairs into numbered Claim objects. Pure function."""
    claims: list[Claim] = []
    seen: set[str] = set()
    for raw_text, raw_span in pairs:
        text = resolve_relative_dates(" ".join(raw_text.split()), reference_date)
        if not _is_checkable(text):
            logger.debug("dropped non-checkable claim: %r", text)
            continue
        key = _normalise(text)
        if key in seen:
            continue
        seen.add(key)
        span = " ".join(raw_span.split())
        if span and span.lower() not in " ".join(input_text.split()).lower():
            span = ""  # the model paraphrased; only keep spans that really occur in the input
        claims.append(Claim(claim_id=f"c{len(claims) + 1}", text=text, original_span=span))
        if len(claims) >= max_claims:
            break
    return claims


# ---------- fallback ----------
def split_sentences(text: str) -> list[str]:
    """Very simple sentence splitter (no NLP library; frozen stack)."""
    flat = " ".join(text.split())
    return [s.strip() for s in _SENTENCE_RE.split(flat) if s.strip()]


def _fallback_claims(input_text: str, reference_date: date, max_claims: int) -> list[Claim]:
    """No-LLM fallback: one claim per sentence; original_span is the sentence itself."""
    pairs = [(s, s) for s in split_sentences(input_text)]
    return clean_claims(pairs, input_text, reference_date, max_claims)


# ---------- public API (frozen signature, Section 8.1) ----------
def extract_claims(input_text: str, reference_date: date | None = None) -> list[Claim]:
    """Extract up to config.MAX_CLAIMS atomic, self-contained claims from input_text.

    Input : free text; reference_date (default: today) used to resolve relative dates.
    Output: list[Claim] with ids c1..cN; [] for empty input or when no checkable claim exists.
    Never raises: LLM / parsing problems are logged and degrade to the sentence-split fallback.
    """
    text = (input_text or "").strip()
    if not text:
        return []
    ref = reference_date or date.today()
    max_claims = config.MAX_CLAIMS

    if len(text) > config.CLAIM_INPUT_MAX_CHARS:
        limit = config.CLAIM_INPUT_MAX_CHARS
        logger.warning("input truncated from %d to %d chars", len(text), limit)
        text = text[:limit]

    try:
        raw = llm_client.complete(
            build_prompt(text, ref, max_claims), max_tokens=config.CLAIM_LLM_MAX_TOKENS
        )
    except Exception as exc:  # llm_client should never raise, but the pipeline must not crash
        logger.warning("claim extraction LLM call raised: %s", exc)
        raw = ""

    pairs = parse_llm_output(raw) if raw else None
    if pairs is None:
        logger.warning("no usable LLM output; using sentence-split fallback (not decomposed)")
        claims = _fallback_claims(text, ref, max_claims)
    else:
        claims = clean_claims(pairs, text, ref, max_claims)

    logger.info("extract_claims -> %d claim(s)", len(claims))
    return claims


if __name__ == "__main__":
    config.setup_logging()
    demo = "NASA launched a new satellite yesterday from Florida and it will provide free internet."
    for c in extract_claims(demo, reference_date=date(2026, 3, 14)):
        print(c)  # noqa: T201
