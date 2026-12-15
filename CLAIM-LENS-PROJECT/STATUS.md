# ClaimLens — Build Status

> Source of truth for progress. Update at the end of every session / PR.
> Only call a component "implemented" if it is **Tested** (Master Prompt §14).

## Phase table
Status values: Not started / Stub / Prototype / Tested. "Prototype" = complete code, unit-tested OFFLINE
with fakes; it has not yet been run against the real services or models. A phase becomes **Tested** only
after `python scripts/smoke_live.py` (and, for retrieval / ranking / NLI, a few manual claims) pass.
| # | Phase | Module | Status |
|---|-------|--------|--------|
| 1 | Project setup (env, imports, stubs) | repo | Tested (266 offline tests green, `ruff` clean, pipeline runs, UIs run headless) |
| 2 | Claim extraction / decomposition | `claim_extractor.py` | Prototype |
| 3 | Assumption generation | `assumptions.py` | Prototype |
| 4 | Query generation | `assumptions.py` | Prototype |
| 5 | Evidence retrieval | `retriever.py` | Prototype (Tavily / Fact Check not run live) |
| 6 | Ranking + passage extraction | `ranker.py` | Prototype (real SBERT not run in sandbox) |
| 7 | NLI verification | `nli_verifier.py` | Prototype (real DeBERTa not run in sandbox) |
| 8 | Source reliability | `reliability.py` | Prototype (88 curated domains in `source_tiers.json`) |
| 9 | Source independence | `reliability.py` | Prototype |
| 10 | Evidence aggregation | `aggregator.py` | Prototype |
| 11 | Final verdict | `aggregator.py` | Prototype |
| 12 | Explanation generation | `aggregator.py` | Prototype |
| 13 | Pipeline integration + evaluation | `pipeline.py`, `evaluate.py` | Prototype (no real dataset has been run) |
| 14 | Streamlit UI | `app.py` | Prototype (headless AppTest only) |
| 15 | Final testing + docs | all | In progress (smoke script added; report not written) |

Also: `modules/llm_client.py` (Hugging Face client) - Prototype; `scripts/smoke_live.py` (live check) and
`scripts/make_fever_subset.py` (FEVER subset builder) - Prototype.

### v2 extensions (added ON TOP of the phases above; see `docs/EXTENSIONS.md`)
Nothing in the original spec or `schemas.py` was changed. Same status meaning: "Prototype" = offline-tested only.
| Requirement | Files | Status |
|---|---|---|
| URL as input | `modules/article_fetcher.py` | Prototype (never fetched a real site from the sandbox) |
| Free multi-source news (GDELT + RSS) | `modules/news_sources.py`, `data/news_feeds.json`, `modules/retriever.py` | Prototype (feed URLs unverified; network not reachable from sandbox) |
| Reliability score 0-100 + label per source | `modules/source_scoring.py` | Prototype |
| Investigation loop (strike off, add sub-assumptions, up to N rounds) | `investigation.py`, `prompts/followup_investigation.txt`, `schemas_ext.py` | Prototype (offline stand-ins only) |
| Article passes at >= 70% claims supported (no REFUTED) | `investigation.compute_article_score` | Tested offline (pure function, unit tests) |
| Globe data (source countries, claim places, evidence arcs) | `modules/geo.py`, `data/geo_gazetteer.json` | Prototype |
| Local server + JSON API + saved history | `server.py`, `data/history/` | Prototype (unit-tested; not used with live APIs) |
| "Eye" interface (3D globe, live trail, strike-through claims, tabs, history, sample runs) | `web/index.html`, `web/static/{css,js}/`, vendored globe.gl | Prototype (driven in headless Chromium: desktop + phone layout, no console errors; not seen on real hardware or other browsers) |
| Sample recordings | `scripts/make_demo_recording.py`, `web/demo.json` | Done (clearly labelled SAMPLE DATA; invented content) |
| Original Streamlit UI | `app.py` | Kept, unchanged, still tested |

## Decisions
| ID | Decision | Choice |
|----|----------|--------|
| D1 | LLM provider | **Hugging Face** (hosted inference via `llm_client.py` only). Model: TBD (`LLM_MODEL`) |
| D2 | SBERT | all-MiniLM-L6-v2 |
| D3 | NLI | cross-encoder/nli-deberta-v3-base |
| D4 | FEVER subset | 1,000 claims, seed 42 |
| D5 | B1 baseline dataset | TBD (e.g. LIAR) |
| D6 | GPU | CPU-only assumed |

Deviations from Master Prompt v2.0: D1 = Hugging Face (`HF_TOKEN`, `LLM_MODEL` in `.env.example`;
`huggingface_hub` added to requirements). `AggregationConfig` lives in `schemas.py`.

## Last session
- Found v2 backend work already on disk (URL fetch, GDELT/RSS, source scores, investigation loop, geo, server)
  with its tests, but NO browser front end and no `docs/EXTENSIONS.md`. Audited it against the requirements.
- Built the front end: `web/index.html`, `web/static/css/style.css`, `web/static/js/{util,globe,app}.js`.
  Dark "satellite" HUD over a 3D globe; live investigation trail; claims with assumptions that get struck
  through as evidence settles; round-by-round progress; 70% gauge with threshold tick; evidence, sources
  (reliability + copy groups) and report tabs; per-assumption quotes; history; sample runs; keyboard support;
  phone layout. Server text is only ever inserted as text nodes (tested).
- Verified in headless Chromium with software WebGL: found and fixed a skip-button bug, a banner covering the
  score card, strike-through that did not wrap, tall arcs, a hexagon-library error on North Korea's shape,
  and a horizontal overflow on phones.
- Fixed the sample B recording, which was titled "fails" but showed NOT VERIFIED; it now FAILS because a tier-1
  notice contradicts a claim. A test now checks every sample's title against its recorded outcome.
- Added `tests/test_web_assets.py`, `docs/EXTENSIONS.md`, v2 options in `.env.example`.
- `pytest -q`: 266 passed (2 live deselected); `ruff check .` clean. No new dependencies; `schemas.py` unchanged.

## Next steps (all need the owner's machine, keys or people)
1. Fill `.env` (HF_TOKEN, LLM_MODEL, TAVILY_API_KEY, optional GOOGLE_FACTCHECK_API_KEY).
2. `python scripts/smoke_live.py` -> fix whatever FAILS -> promote passing phases to Tested here.
2b. `python server.py`, open http://127.0.0.1:8765, run 5-10 real claims/URLs; note wrong or ugly results.
    Check which RSS feeds in `data/news_feeds.json` actually respond; fix or remove dead ones.
3. `pip freeze` on the team's Python 3.11 venv and commit exact pins to `requirements.txt` (Master Prompt 6).
4. Build the FEVER subset: `python scripts/make_fever_subset.py --input shared_task_dev.jsonl`.
5. Annotate 100-500 self-curated claims (`data/self_curated/README.md`); check with
   `python evaluate.py --validate-data`. Choose the B1 dataset (D5, e.g. LIAR).
6. Tune thresholds on the dev split only, run `evaluate.py`, touch the test split once (`--allow-test`).
7. Write the report section per module; keep wording in sync with the phase table above.

## Blockers / needs from owner
- Hugging Face token + chosen instruct model; Tavily key; Google Fact Check key.
- Hand-annotated self-curated set (cannot be generated honestly by an AI) and the FEVER dev file download.
