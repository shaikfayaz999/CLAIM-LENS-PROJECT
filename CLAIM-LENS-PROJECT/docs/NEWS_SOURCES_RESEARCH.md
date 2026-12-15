# Free multi-source news: what was researched and what was adopted

Goal (from the team): feed a large, free network of news into ClaimLens and label every source with a
reliability score. Rule from the Master Prompt that still holds: **retrieval never scores, filters by
truth or assumes evidence is true.** Reliability is applied later, in `reliability.py` / `source_scoring.py`.

## Verified candidates (found by web search on 2026-10-25)
| Tool | What it is | Cost / limits | Verdict |
|---|---|---|---|
| [GDELT DOC 2.0 API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) | Global news index (65 translated languages). One HTTP endpoint `https://api.gdeltproject.org/api/v2/doc/doc` with `query`, `mode=ArtList`, `format=json`, `maxrecords` (max 250), `timespan` (up to 3 months), `sort`; filters `sourcelang:`, `sourcecountry:`, `domainis:` | Free, no key. The page documents no quota; the service is known to throttle bursts, so the client spaces calls out and caches | **Adopted** (`modules/news_sources.py`). Returns titles/URLs only, so article text is fetched separately |
| [gdeltdoc](https://pypi.org/project/gdeltdoc/) / [kepler471/gdelt-doc-api](https://github.com/kepler471/gdelt-doc-api) | Python clients for the same API | Free | **Studied, not adopted.** The raw endpoint needs only `requests`, so no new dependency (Master Prompt Section 6 freezes the stack) |
| [news-please](https://github.com/metou3/news-please) (fhamborg) | Crawler + article extractor; can read the Common Crawl news archive | Free, open source; heavy dependencies | **Technique adopted** (fetch URL, strip boilerplate, take title/date/body) with a small stdlib extractor in `modules/article_fetcher.py`. The library itself is not added |
| [Common Crawl CC-NEWS](https://blog.commoncrawl.org/blog/news-dataset-available) | Monthly archives of crawled news (WARC files) | Free but very large | **Not adopted** for live checking (too heavy for a laptop). Good for offline research corpora |
| Publisher RSS/Atom feeds | Latest items from each outlet | Free | **Adopted** (`data/news_feeds.json`, `modules/news_sources.py`). Feed URLs were NOT reachable from the build sandbox, so each entry is unverified; broken feeds are skipped and logged |
| [GitHub topic: fact-checking](https://github.com/topics/fact-checking) | Index of claim-verification projects (for example FacTool) | n/a | Reading list for the report; not code we depend on |

## How the adopted pieces fit the existing architecture
1. `retriever.retrieve_evidence` keeps its frozen signature. When `config.NEWS_SOURCES_ENABLED` is true,
   each query also asks `news_sources.search_news()`; its results become ordinary `EvidenceDoc` objects
   (`source_kind="web"`, `metadata.provider = "gdelt" | "rss"`) and are merged and de-duplicated with Tavily
   results by canonical URL.
2. Because every provider yields the same `EvidenceDoc`, ranking, NLI, independence (MinHash) and aggregation
   are untouched. Copies of one wire story arriving through GDELT *and* Tavily still collapse into one cluster.
3. Reliability: `reliability.score_sources` still gives the tier (1-4) and weight. `modules/source_scoring.py`
   turns that into a 0-100 score and a label for display, and adds a small bounded context adjustment
   (fact-check rating present, very short text). It never changes the tier used for the verdict.

## Honest limits
* GDELT matches keywords in titles/URLs/summaries; it is a good *discovery* source, not a fact database.
* RSS feeds only list recent items, so they help for fresh claims and little for old ones.
* No source list here has been run live from the build sandbox (network allowlist). Run
  `python scripts/smoke_live.py` and the "Sources" panel of the web UI on your own machine.
