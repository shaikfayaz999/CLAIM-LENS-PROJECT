"""Create the fixed, seeded, label-balanced FEVER subset used by evaluate.py (Decision D4).

Input : the official FEVER shared-task dev file (shared_task_dev.jsonl), downloaded from
        https://fever.ai/dataset/fever.html (records: id, label, claim, evidence).
Output: data/fever/fever_subset.jsonl with {"id", "claim", "label", "gold_pages"} per line, where
        label is SUPPORTED / REFUTED / UNVERIFIED and gold_pages are Wikipedia page titles.
The dev file is used on purpose: it is not part of the FEVER training data.

Run:  python scripts/make_fever_subset.py --input shared_task_dev.jsonl [--size 1000 --seed 42]
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

logger = logging.getLogger(__name__)

LABEL_MAP = {"SUPPORTS": "SUPPORTED", "REFUTES": "REFUTED", "NOT ENOUGH INFO": "UNVERIFIED"}
_BRACKETS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-COLON-": ":",
             "-LCB-": "{", "-RCB-": "}"}


def decode_title(title: str) -> str:
    """FEVER escapes punctuation in page titles (Kate_Winslet_-LRB-actress-RRB-)."""
    for token, char in _BRACKETS.items():
        title = title.replace(token, char)
    return title


def gold_pages(evidence: list) -> list[str]:
    """Unique Wikipedia page titles in a FEVER evidence field (order preserved)."""
    pages: list[str] = []
    for group in evidence or []:
        for item in group:
            page = item[2] if len(item) > 2 else None
            if page:
                title = decode_title(page)
                if title not in pages:
                    pages.append(title)
    return pages


def build_subset(rows: list[dict], size: int, seed: int) -> list[dict]:
    """Label-balanced sample (size // 3 per class, remainder to the first classes), seeded."""
    by_label: dict[str, list[dict]] = {v: [] for v in LABEL_MAP.values()}
    for row in rows:
        label = LABEL_MAP.get(row.get("label", ""))
        if label and row.get("claim"):
            by_label[label].append({
                "id": f"fever-{row['id']}", "claim": row["claim"], "label": label,
                "gold_pages": [] if label == "UNVERIFIED" else gold_pages(row.get("evidence"))})
    rng = random.Random(seed)
    labels = list(by_label)
    per_class = [size // 3 + (1 if i < size % 3 else 0) for i in range(3)]
    subset: list[dict] = []
    for label, n in zip(labels, per_class, strict=True):
        pool = sorted(by_label[label], key=lambda r: r["id"])
        if len(pool) < n:
            raise ValueError(f"only {len(pool)} {label} claims available, need {n}")
        subset.extend(rng.sample(pool, n))
    rng.shuffle(subset)
    return subset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=config.FEVER_SUBSET_PATH)
    parser.add_argument("--size", type=int, default=config.FEVER_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args(argv)
    config.setup_logging()

    with open(args.input, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    subset = build_subset(rows, args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for rec in subset:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("wrote %d claims to %s", len(subset), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
