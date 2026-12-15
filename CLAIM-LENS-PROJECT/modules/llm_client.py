"""The ONLY file that talks to the LLM provider (Decision D1: Hugging Face).

STATUS: Prototype (unit-tested offline with a fake client; not yet run against the live API).

Input : a prompt string (templates live in prompts/), optional system message.
Output: raw model text, or "" on any failure (never raises into the pipeline).
Used by: claim_extractor.py, assumptions.py.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import config

logger = logging.getLogger(__name__)

_client: Any = None  # lazily created huggingface_hub.InferenceClient (only mutable global)


def _get_client() -> Any:
    """Create the Hugging Face client once. Raises if the package/token is missing."""
    global _client
    if _client is None:
        from huggingface_hub import InferenceClient  # lazy: keeps imports cheap and offline-safe

        _client = InferenceClient(token=config.HF_TOKEN, timeout=config.LLM_TIMEOUT_SECONDS)
    return _client


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def load_prompt(name: str, **values: object) -> str:
    """Read prompts/<name>, drop its '# prompt:' header line and fill {placeholders}.

    Uses str.replace (not str.format) because prompts contain literal JSON braces.
    """
    raw = (config.PROMPTS_DIR / name).read_text(encoding="utf-8")
    text = "\n".join(ln for ln in raw.splitlines() if not ln.startswith("# prompt:")).strip()
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def extract_json(raw: str) -> Any | None:
    """Best-effort JSON parse of a model reply (fences, chatter around it). None if none found."""
    raw = raw or ""
    candidates = [m.strip() for m in _FENCE_RE.findall(raw)]
    candidates.append(raw.strip())
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start, end = raw.find(open_ch), raw.rfind(close_ch)
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1])
    for snippet in candidates:
        try:
            data = json.loads(snippet)
        except (ValueError, TypeError):
            continue
        if data is not None:
            return data
    return None


def is_configured() -> bool:
    """True when both the token and the model name are set in the environment."""
    return bool(config.HF_TOKEN and config.LLM_MODEL)


def _extract_text(response: Any) -> str:
    """Pull the assistant text out of a chat-completion response (object or dict)."""
    choices = response["choices"] if isinstance(response, dict) else response.choices
    first = choices[0]
    message = first["message"] if isinstance(first, dict) else first.message
    content = message["content"] if isinstance(message, dict) else message.content
    return (content or "").strip()


def complete(prompt: str, *, system: str | None = None, max_tokens: int = 800) -> str:
    """Return the model's text completion, or "" on any failure (logged, never raised)."""
    if not prompt.strip():
        return ""
    if not is_configured():
        logger.warning("LLM not configured (set HF_TOKEN and LLM_MODEL in .env); returning ''")
        return ""

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    attempts = config.LLM_MAX_RETRIES + 1
    for attempt in range(1, attempts + 1):
        try:
            response = _get_client().chat_completion(
                messages=messages,
                model=config.LLM_MODEL,
                max_tokens=max_tokens,
                temperature=config.LLM_TEMPERATURE,
                seed=config.RANDOM_SEED,
            )
            text = _extract_text(response)
            logger.debug("LLM returned %d chars (attempt %d)", len(text), attempt)
            return text
        except Exception as exc:  # network, auth, rate limit, malformed response ...
            logger.warning("LLM call failed (attempt %d/%d): %s", attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(config.LLM_BACKOFF_SECONDS * attempt)
    logger.error("LLM call gave up after %d attempts; returning ''", attempts)
    return ""


if __name__ == "__main__":
    config.setup_logging()
    print(repr(complete("Reply with the single word: hello.", max_tokens=10)))  # noqa: T201
