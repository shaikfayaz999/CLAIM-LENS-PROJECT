"""Live end-to-end smoke test: real LLM, real Tavily / Fact Check, real SBERT + DeBERTa models.

Run this ONCE on a machine with internet access after filling in .env. It checks the
*structure* of every stage's output (not the verdicts, which depend on live data) and prints a
PASS / FAIL line per stage so you know which STATUS.md phases can be promoted to "Tested".

Run:  python scripts/smoke_live.py            (3 demo claims)
      python scripts/smoke_live.py "your own claim here"
Exit code: 0 = all structural checks passed, 1 = a check failed, 2 = missing configuration.
Costs a few API calls per claim; the first run downloads the SBERT and NLI models (~500 MB).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from pipeline import verify_claim  # noqa: E402
from schemas import FinalResult, is_valid_id  # noqa: E402
from tests.helpers import seam_problems  # noqa: E402

logger = logging.getLogger("smoke_live")

DEMO_CLAIMS = [
    "The Eiffel Tower is located in Paris, France.",
    "Water boils at 50 degrees Celsius at sea level.",
    "Company X launched a new AI model in Hyderabad in March 2026.",
]


def missing_config() -> list[str]:
    """Names of required environment settings that are not set."""
    needed = {
        "HF_TOKEN": config.HF_TOKEN,
        "LLM_MODEL": config.LLM_MODEL,
        "TAVILY_API_KEY": config.TAVILY_API_KEY,
    }
    return [name for name, value in needed.items() if not value]


def check_result(r: FinalResult) -> list[tuple[str, bool, str]]:
    """Structural checks on one FinalResult: (check name, passed, detail)."""
    stages = r.debug.get("errors", {}) if isinstance(r.debug, dict) else {}
    return [
        ("claims extracted (LLM)", bool(r.claims), f"{len(r.claims)} claim(s)"),
        ("claim ids valid", all(is_valid_id("claim", c.claim_id) for c in r.claims), ""),
        ("assumptions generated", bool(r.assumptions), f"{len(r.assumptions)} assumption(s)"),
        ("queries generated", bool(r.queries), f"{len(r.queries)} query(ies)"),
        ("evidence retrieved (Tavily)", bool(r.docs), f"{len(r.docs)} doc(s)"),
        ("passages ranked (SBERT)", bool(r.passages), f"{len(r.passages)} passage(s)"),
        ("one NLI result per passage", len(r.nli_results) == len(r.passages),
         f"{len(r.nli_results)} NLI result(s)"),
        ("one SourceInfo per doc", len(r.sources) == len(r.docs), f"{len(r.sources)} source(s)"),
        ("seam checks (Section 11.2)", not seam_problems(r), "; ".join(seam_problems(r))),
        ("verdict is valid", r.final_verdict in ("SUPPORTED", "REFUTED", "UNVERIFIED"),
         r.final_verdict),
        ("no stage reported an error", not stages, str(stages) if stages else ""),
    ]


def main(argv: list[str] | None = None) -> int:
    config.setup_logging()
    logging.getLogger().setLevel(logging.WARNING)  # keep the report readable
    missing = missing_config()
    if missing:
        print("Missing settings in .env: " + ", ".join(missing))  # noqa: T201
        print("Fill them in (see .env.example) and run again.")  # noqa: T201
        return 2

    claims = (argv if argv is not None else sys.argv[1:]) or DEMO_CLAIMS
    failed = 0
    for text in claims:
        print(f"\n=== {text}")  # noqa: T201
        result = verify_claim(text)
        for name, ok, detail in check_result(result):
            print(f"  [{'PASS' if ok else 'FAIL'}] {name} {('- ' + detail) if detail else ''}")  # noqa: T201
            failed += 0 if ok else 1
        print(f"  verdict: {result.final_verdict}")  # noqa: T201
        print("  " + result.explanation.replace("\n", "\n  "))  # noqa: T201
        print(f"  timings: {result.debug.get('timings_s', {})}")  # noqa: T201
    print(f"\n{'ALL CHECKS PASSED' if not failed else f'{failed} CHECK(S) FAILED'}")  # noqa: T201
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
