# ClaimLens v2 extensions (additive)

Nothing in the original design was removed or changed. Master Prompt v2.0 still defines the pipeline,
the data contracts (`schemas.py`), the frozen module signatures and the aggregation rules. Everything
below is **added on top**. If this file and the Master Prompt ever disagree, the Master Prompt wins.

## What was added

| Requirement | Where | How it fits the original architecture |
|---|---|---|
| Input can be a URL | `modules/article_fetcher.py` | Runs *before* `extract_claims`. Output is plain text, so claim extraction is unchanged |
| "Sherlock Holmes" investigation loop | `investigation.py`, `prompts/followup_investigation.txt` | Round 1 *is* `pipeline.verify_claim`'s stages. Later rounds add queries / sub-assumptions for assumptions still UNVERIFIED, then re-run the unchanged module functions on all evidence |
| Strike off assumptions, add new ones | `investigation.py` (events `strike`, `followup`) | A sub-assumption is an ordinary `Assumption` (id `c1.a4`, ...). A split parent takes its verdict from its children with the same rule as claims |
| Article passes at 70% of claims supported | `investigation.compute_article_score`, `config.ARTICLE_PASS_THRESHOLD` | A separate extra number. It does **not** replace the final verdict (still "any REFUTED -> REFUTED; all SUPPORTED -> SUPPORTED; else UNVERIFIED") |
| Free multi-source news | `modules/news_sources.py`, `data/news_feeds.json`, `modules/retriever.py` | GDELT + publisher RSS become ordinary `EvidenceDoc`s inside `retrieve_evidence` (same signature). Tavily and Fact Check stay primary |
| Reliability score per source | `modules/source_scoring.py` | 0-100 display score + label derived from the tier. The verdict still uses the tier weight from `source_tiers.json` |
| God's-Eye-style interface | `server.py`, `web/` (+ `modules/geo.py`) | Reads only `investigation.investigate()` events. Contains no verification logic. The Streamlit `app.py` is kept and still works |
| Research notes on feeds | `docs/NEWS_SOURCES_RESEARCH.md` | Which GitHub tools were studied and which were adopted |

## Contract addendum (for the team's approval)

* `schemas.py` is **unchanged** (byte-identical to the original).
* No frozen signature in Master Prompt Section 8 changed. `retrieve_evidence(queries,
  max_results_per_query)` returns the same type; it just may include more documents.
* New types live in `schemas_ext.py` and only *wrap* `FinalResult`: `FetchedArticle`, `SourceScore`,
  `ArticleScore`, `RoundSummary`, `AssumptionNode`, `InvestigationResult`.
* New constants are in `config.py` under the "v2 EXTENSIONS" banner (nothing above it was edited).
* **No new dependencies.** The new code uses the standard library and `requests`, which are already
  in the frozen stack (Section 6). The globe uses two vendored JavaScript files in `web/static/vendor/`
  (globe.gl, MIT, and topojson-client, ISC) plus Natural Earth country outlines; nothing is loaded from a CDN.
* Per Master Prompt Section 11.3 these additions should be reviewed by all members as a CONTRACT-labelled PR.

## Master Prompt rules, and how v2 keeps them

| Rule | How |
|---|---|
| Not a fake-news classifier | The article score counts *claims backed by evidence*, never writing style |
| Lack of evidence is not false | UNVERIFIED stays a first-class answer; the interface says so wherever it shows the 70% score |
| NLI is one signal; only `aggregator.py` decides | The loop only adds evidence and re-calls the same aggregator; the server and interface only display |
| No simple majority vote | Unchanged (Section 9 algorithm) |
| Retrieval never scores or filters by truth | The new sources only fetch; reliability is applied later in `reliability.py` |
| Explanations templated from real fields | `format_report` and the interface show real fields only; the LLM never writes explanation text |
| No secrets in code | Keys only from `.env`; `/api/health` reports configured / not configured, never values |
| Never claim a feature works until tested | See `STATUS.md`: everything is "Prototype" until `scripts/smoke_live.py` passes on a machine with keys |

## The article score (exact rule)

`supported_percent = SUPPORTED claims / all claims x 100`.

* `PASS`: at least 70% supported **and** no claim REFUTED.
* `FAIL`: at least one claim REFUTED (whatever the percentage).
* `NOT_VERIFIED`: not enough claims supported, none refuted. This never means the article is false.

It is a share of claims, **not** a probability that the article is true. Claim verdicts come from the
original rules, so "3 of 4 supported" can still show the strict verdict UNVERIFIED (one claim lacks evidence).

## Interface and API (local only)

`python server.py` serves `web/` and a small JSON API on `127.0.0.1:8765`:
`GET /api/health`, `POST /api/investigate`, `GET /api/jobs/<id>?since=N`, `POST /api/jobs/<id>/cancel`,
`GET|DELETE /api/history[/<id>]`, `GET /api/demo`. It checks `Host` / `Origin` headers, limits request
size and runs one investigation at a time. There is no login, so do not expose it to a network.

The globe is a display aid: sources are placed by their domain's country (or the country GDELT reports),
claim places by names found in the claim text (`data/geo_gazetteer.json`). Sources that cannot be placed are
counted, not guessed.

## Honest limits

* No live service has been called from the build sandbox (network allowlist): GDELT, the RSS feeds, Tavily,
  Hugging Face and the real SBERT / DeBERTa models are all unproven until you run `scripts/smoke_live.py`.
* The RSS feed URLs in `data/news_feeds.json` are unverified; a broken feed is skipped and logged.
* The loop can only find what the free sources contain. GDELT matches keywords, not meaning.
* The two sample runs in the interface are recordings with invented data and offline stand-ins for the models.
* The browser interface was checked with a headless Chromium (software WebGL) in the build sandbox, not on
  real hardware or other browsers.
