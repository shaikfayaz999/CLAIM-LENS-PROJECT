# Self-curated evaluation set (Master Prompt 10.1)

Put the annotated claims in `data/self_curated/claims.jsonl`, one JSON object per line.
Aim for 100-500 claims, with all three verdicts and deliberately include **conflicting evidence**,
**too-new** claims and **copied wire stories**. Every claim is annotated by one member and
cross-checked by a different member; disagreements are logged by the loader and must be adjudicated
(`gold_verdict` = the adjudicated answer, `cross_checker_verdict` = the second annotator's answer).

Check your file at any time with `python evaluate.py --validate-data`.

## Record format
```json
{
  "id": "sc-001",
  "claim": "the claim or short article text that is fed to the system",
  "source_article": "URL or text it came from, or null",
  "assumptions": [{"text": "standalone sentence", "gold_verdict": "SUPPORTED"}],
  "gold_verdict": "SUPPORTED | REFUTED | UNVERIFIED",
  "gold_evidence_urls": ["https://..."],
  "gold_independence_groups": [["https://copy-a", "https://copy-b"], ["https://other-origin"]],
  "source_reliability": {"https://copy-a": 1},
  "conflicting_evidence": false,
  "case_type": "normal | conflicting | too_new | copied_wire",
  "annotator": "M1",
  "cross_checker": "M2",
  "cross_checker_verdict": "SUPPORTED",
  "date_checked": "2026-10-20",
  "notes": "why this verdict"
}
```
Rules: `annotator` and `cross_checker` must differ; SUPPORTED / REFUTED claims need at least one
gold evidence URL; `gold_independence_groups` lists URLs that share one origin (copies of the same
press release or wire story share a group). Do not fabricate evidence: every URL must have been
opened and read by the annotator on `date_checked`.
Split: `evaluate.py` creates a deterministic, label-stratified 40/60 dev/test split from `id`.
