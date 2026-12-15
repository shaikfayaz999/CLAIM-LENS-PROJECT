"""Record the SAMPLE investigations shown by the web interface's "Load sample" button.

Runs the REAL investigation code (investigation.investigate) but with offline stand-ins for the
LLM, search, SBERT and NLI, so the sample works without keys or internet. The sources are
fictional (".example" names, "-sample" domains) and the text is invented: the interface labels
every replay "SAMPLE DATA". It shows what an investigation looks like; it proves nothing about
the real models. Writes web/demo.json.

Run:  python scripts/make_demo_recording.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import investigation  # noqa: E402
import server  # noqa: E402
from modules import llm_client, nli_verifier, ranker, reliability, source_scoring  # noqa: E402
from tests import fakes  # noqa: E402

OUT = config.WEB_DIR / "demo.json"
NOTICE = ("SAMPLE DATA: invented text, fictional '.example' sources and offline stand-ins for the "
          "models. It only shows what an investigation looks like.")

ARTICLE_A = ("Company X launched a new AI model in Hyderabad in March 2026. "
             "The model was trained on 200 billion tokens. "
             "Company X opened a research lab in Nairobi that employs 400 researchers. "
             "Company X plans to open a lab in Lagos next year.")
ARTICLE_B = ("Company X launched a new AI model in Hyderabad in March 2026. "
             "Company X's model was trained on 1 trillion tokens.")

LAUNCH = "Company X announced Model Y at an event in Hyderabad on 12 March 2026"
TIERS = {"dailysample.example": 2, "globewire-sample.example": 2, "nairobi-sample.example": 2,
         "kenya-daily-sample.example": 2}
COUNTRY = {"ministry-sample.gov.in": "India", "regulator-sample.gov.in": "India",
           "dailysample.example": "United Kingdom", "globewire-sample.example": "United States",
           "randomblog.example": "Brazil", "nairobi-sample.example": "Kenya",
           "checks-sample.example": "South Africa", "kenya-daily-sample.example": "Kenya",
           "lagosnews-sample.example": "Nigeria"}


def doc(host, path, text, title, kind="web", date="2026-03-13"):
    d = fakes.make_doc(f"https://{host}/{path}", text, title, kind=kind)
    d.published_date = date
    d.metadata = {"provider": "demo", "country": COUNTRY[host]}
    return d


GOV_A = doc("ministry-sample.gov.in", "press/model-y",
            f"{LAUNCH}. The Company X model was trained on 200 billion tokens, officials said.",
            "Sample press note: Model Y announced")
GOV_B = doc("ministry-sample.gov.in", "press/model-y-launch", f"{LAUNCH}.",
            "Sample press note: Model Y launch event")
WIRE_A = doc("dailysample.example", "tech/model-y", f"{LAUNCH}, the company said.",
             "Sample Daily: Company X unveils Model Y")
WIRE_B = doc("globewire-sample.example", "wire/model-y",
             f"{LAUNCH}, the company said. (Globe Wire)",
             "Globe Wire (sample): Company X unveils Model Y")
BLOG = doc("randomblog.example", "post/x", "Is Company X really launching things? Some thoughts "
           "on cloud pricing and weekend plans.", "Random blog (sample)")
KENYA_A = doc("nairobi-sample.example", "tech/lab",
              "Company X opened a research lab in Nairobi, Kenya, local reports said.",
              "Nairobi Sample: new research lab opens", date="2025-11-02")
CHECK = doc("checks-sample.example", "check/lab",
            "Fact-check: a Nairobi research facility opened last year, according to local reports.",
            "Sample fact-check: Nairobi research facility", kind="fact_check", date="2026-01-10")
LAGOS = doc("lagosnews-sample.example", "events", "Lagos hosts a technology conference this year.",
            "Lagos news (sample): tech conference", date="2026-02-01")
KENYA_B = doc("kenya-daily-sample.example", "business/lab",
              "Company X's Nairobi lab employs 400 researchers, its director told reporters.",
              "Kenya Daily (sample): inside the Nairobi lab", date="2026-02-20")
GOV_DENIAL = doc("regulator-sample.gov.in", "notice/tokens",
                 "Company X said the model was not trained on 1 trillion tokens; training used "
                 "200 billion tokens.", "Sample regulator notice: training data")

CLAIMS_A = {  # claim text -> assumptions (text, entity, location)
    "Company X launched a new AI model in Hyderabad in March 2026.": [
        ("Company X launched a new AI model.", "Company X", None),
        ("Company X's AI model launch took place in Hyderabad.", "Company X", "Hyderabad"),
        ("Company X's AI model launch took place in March 2026.", "Company X", None)],
    "The model was trained on 200 billion tokens.": [
        ("The model was trained on 200 billion tokens.", None, None)],
    "Company X opened a research lab in Nairobi that employs 400 researchers.": [
        ("Company X opened a research lab in Nairobi that employs 400 researchers.",
         "Company X", "Nairobi")],
    "Company X plans to open a lab in Lagos next year.": [
        ("Company X plans to open a lab in Lagos next year.", "Company X", "Lagos")],
    "Company X's model was trained on 1 trillion tokens.": [
        ("Company X's model was trained on 1 trillion tokens.", "Company X", None)],
}


def demo_llm(prompt: str, **_kw) -> str:
    """Answers the four prompt kinds the way a well-behaved model would, for the two articles."""
    if "extract checkable factual claims" in prompt:
        text = prompt.split("TEXT\n", 1)[1].strip()
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        return json.dumps([{"claim": s.rstrip(".") + ".", "span": s.rstrip(".")}
                           for s in sentences])
    if "break ONE factual claim" in prompt:
        claim = prompt.split("CLAIM\n", 1)[1].strip()
        return json.dumps([{"text": t, "entity": e, "action": None, "object": None, "date": None,
                            "location": loc} for t, e, loc in CLAIMS_A.get(claim, [])])
    if "write web search queries" in prompt:
        a = prompt.split("ASSUMPTION\n", 1)[1].strip().rstrip(".")
        return json.dumps([{"text": " ".join(fakes.words(a)), "kind": "keyword"},
                           {"text": a + " official statement", "kind": "official"}])
    if "You are an investigator" in prompt:
        a = prompt.split("ASSUMPTION\n", 1)[1].split("\nSTATUS", 1)[0].strip()
        if "Nairobi" in a:
            return json.dumps({
                "queries": [{"text": "Company X Nairobi research lab opening", "kind": "natural"}],
                "sub_assumptions": [
                    {"text": "Company X opened a research lab in Nairobi.", "entity": "Company X",
                     "action": "opened", "object": "research lab", "date": None,
                     "location": "Nairobi"},
                    {"text": "Company X's Nairobi lab employs 400 researchers.",
                     "entity": "Company X", "action": "employs", "object": "researchers",
                     "date": None, "location": "Nairobi"}]})
        return json.dumps({"queries": [{"text": "Company X Lagos laboratory plans interview",
                                        "kind": "natural"}], "sub_assumptions": []})
    return ""


def staged_retriever(*per_call):
    calls = []

    def retrieve(queries, max_results_per_query=5):
        calls.append(1)
        docs = per_call[min(len(calls) - 1, len(per_call) - 1)]
        return fakes.fake_retriever(docs)(queries)

    return retrieve


def record(article: str, *per_call) -> list[dict]:
    events: list[dict] = []

    def on_event(e):
        events.append(server.decorate(e))

    tier_cfg = reliability.load_tier_config()
    tier_cfg = {**tier_cfg, "domains": {**tier_cfg.get("domains", {}), **{k: v for k, v in
                                                                         TIERS.items()}}}
    with mock.patch.object(llm_client, "complete", demo_llm), \
            mock.patch.object(llm_client, "is_configured", lambda: True), \
            mock.patch.object(ranker, "_embed", fakes.fake_embed), \
            mock.patch.object(nli_verifier, "_probabilities", fakes.fake_nli_probabilities), \
            mock.patch.object(reliability, "load_tier_config", lambda: tier_cfg), \
            mock.patch.object(source_scoring, "load_tier_config", lambda: tier_cfg), \
            mock.patch.object(config, "TAVILY_API_KEY", "demo"), \
            mock.patch.object(investigation, "retrieve_evidence", staged_retriever(*per_call)):
        investigation.investigate(article, max_rounds=3, on_event=on_event)
    for i, e in enumerate(events):
        e["seq"], e["t"] = i, 0
    events[0]["demo"] = True
    return events


def main() -> int:
    samples = [
        {"id": "sample-pass", "title": "Sample A: an article that passes (3 of 4 claims supported)",
         "input": ARTICLE_A,
         "events": record(ARTICLE_A, [GOV_A, WIRE_A, WIRE_B, BLOG], [KENYA_A, CHECK, LAGOS],
                          [KENYA_B])},
        {"id": "sample-fail", "title": "Sample B: an article that fails (a claim is contradicted)",
         "input": ARTICLE_B, "events": record(ARTICLE_B, [GOV_B, GOV_DENIAL])},
    ]
    for s in samples:
        done = s["events"][-1]["result"]
        print(s["id"], done["article_score"]["status"], done["article_score"]["supported_percent"],  # noqa: T201
              "rounds", len(done["rounds"]), "|", done["rounds"][-1]["verdicts"] and
              {k: v for k, v in done["rounds"][-1]["verdicts"].items()})
    OUT.write_text(json.dumps({"notice": NOTICE, "samples": samples}), encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size, "bytes")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
