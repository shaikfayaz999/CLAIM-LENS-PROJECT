"""Source reliability tiers + MinHash independence clusters (Phases 8-9, Section 8.6).

STATUS: Prototype (unit-tested offline on fixtures and synthetic documents).

score_sources:        list[EvidenceDoc] -> list[SourceInfo]          (exactly one per doc)
detect_independence:  list[EvidenceDoc] -> list[IndependenceCluster] (every doc in one cluster)
Used by: aggregator.aggregate_evidence. Must NOT run NLI or decide the verdict.

Reliability (tier 1 best .. 4 weakest), in this order:
  1. domain lookup in data/source_tiers.json (exact host, then each parent domain);
  2. longest matching suffix rule (.gov, .gov.in, .edu, ...);
  3. fact-check records default to config.FACT_CHECK_DEFAULT_TIER;
  4. everything else is config.DEFAULT_TIER.
Weights come from the JSON; there are no domain lists in Python.

Independence: 5-word shingles -> MinHash -> LSH candidates -> verified pairs -> union-find.
Two documents share a cluster when their estimated Jaccard similarity >= config.JACCARD_THRESHOLD
OR they have the same registered domain (one publisher = one origin). The representative is the
best-tier document, ties broken by longest text, then input order.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import config
from schemas import EvidenceDoc, IndependenceCluster, SourceInfo

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_tld: Any = None  # lazily built tldextract extractor (bundled suffix list, no network)


# --------------------------------------------------------------------------- #
# Tier data
# --------------------------------------------------------------------------- #
def load_tier_config() -> dict[str, Any]:
    """Read data/source_tiers.json. On any problem log it and return an empty config."""
    try:
        with open(config.SOURCE_TIERS_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("top level must be an object")
        return data
    except (OSError, ValueError) as exc:
        logger.error("cannot read %s (%s); every source becomes tier %d",
                     config.SOURCE_TIERS_PATH, exc, config.DEFAULT_TIER)
        return {}


def _weight(cfg: dict[str, Any], tier: int) -> float:
    try:
        return float(cfg["tier_weights"][str(tier)])
    except (KeyError, TypeError, ValueError):
        return float(config.FALLBACK_TIER_WEIGHTS[tier])


def _clean_host(domain: str) -> str:
    """Lower-case host without port, 'www.' prefix or trailing dot."""
    host = (domain or "").strip().lower().split("/")[0].split(":")[0].rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _tier_from_value(value: Any) -> int | None:
    try:
        tier = int(value)
    except (TypeError, ValueError):
        return None
    return tier if 1 <= tier <= 4 else None


def classify_domain(domain: str, is_fact_check: bool, cfg: dict[str, Any]) -> tuple[int, str]:
    """Return (tier, reason) for one domain following the lookup order in the module docstring."""
    host = _clean_host(domain)
    labels = host.split(".") if host else []

    domains = cfg.get("domains", {}) or {}
    for i in range(len(labels)):  # exact host first, then each parent domain
        candidate = ".".join(labels[i:])
        tier = _tier_from_value(domains.get(candidate))
        if tier:
            return tier, f"listed domain {candidate}"

    suffixes = cfg.get("suffix_rules", {}) or {}
    for suffix in sorted(suffixes, key=len, reverse=True):  # longest suffix wins
        bare = suffix.lstrip(".").lower()
        tier = _tier_from_value(suffixes[suffix])
        if tier and bare and (host == bare or host.endswith("." + bare)):
            return tier, f"suffix rule {suffix}"

    if is_fact_check:
        return config.FACT_CHECK_DEFAULT_TIER, "fact-check record (default)"
    return config.DEFAULT_TIER, "unknown or weak source (default)"


def score_sources(docs: list[EvidenceDoc]) -> list[SourceInfo]:
    """Assign a reliability tier and weight to every document.

    Input : evidence docs. Output: exactly one SourceInfo per distinct doc_id, in input order.
    """
    cfg = load_tier_config()
    out: list[SourceInfo] = []
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            continue
        seen.add(doc.doc_id)
        tier, reason = classify_domain(doc.domain, doc.source_kind == "fact_check", cfg)
        out.append(SourceInfo(doc_id=doc.doc_id, domain=doc.domain, tier=tier,
                              weight=_weight(cfg, tier), reason=reason))
    logger.info("score_sources -> %d source(s)", len(out))
    return out


# --------------------------------------------------------------------------- #
# Independence
# --------------------------------------------------------------------------- #
def registered_domain(domain: str) -> str:
    """Publisher identity: 'news.bbc.co.uk' -> 'bbc.co.uk'. Falls back to the cleaned host."""
    global _tld
    host = _clean_host(domain)
    if not host:
        return ""
    try:
        if _tld is None:
            import tldextract

            _tld = tldextract.TLDExtract(suffix_list_urls=())  # bundled snapshot, offline
        parts = _tld(host)
        if parts.domain and parts.suffix:
            return f"{parts.domain}.{parts.suffix}"
    except Exception as exc:  # pragma: no cover - library problems must not crash the stage
        logger.debug("tldextract failed for %r: %s", host, exc)
    return host


def shingles(text: str, size: int = config.SHINGLE_SIZE) -> set[str]:
    """Set of word n-grams (default 5-word shingles). Texts shorter than `size` give one shingle."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return set()
    if len(tokens) <= size:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _minhash(shingle_set: set[str]) -> Any:
    from datasketch import MinHash

    m = MinHash(num_perm=config.MINHASH_PERMUTATIONS, seed=config.RANDOM_SEED)
    for s in sorted(shingle_set):
        m.update(s.encode("utf-8"))
    return m


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # smaller index = earlier doc stays the root


def _text_pairs(docs: list[EvidenceDoc]) -> list[tuple[int, int]]:
    """Index pairs of near-duplicate documents (LSH candidates verified by estimated Jaccard)."""
    from datasketch import MinHashLSH

    sets = [shingles(d.text) for d in docs]
    hashes = {i: _minhash(s) for i, s in enumerate(sets) if s}
    lsh = MinHashLSH(threshold=config.JACCARD_THRESHOLD, num_perm=config.MINHASH_PERMUTATIONS)
    for i, m in hashes.items():
        lsh.insert(str(i), m)
    pairs: set[tuple[int, int]] = set()
    for i, m in hashes.items():
        for key in lsh.query(m):
            j = int(key)
            if j != i and hashes[i].jaccard(hashes[j]) >= config.JACCARD_THRESHOLD:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def detect_independence(docs: list[EvidenceDoc]) -> list[IndependenceCluster]:
    """Group documents that are copies or come from the same publisher.

    Input : evidence docs. Output: IndependenceClusters (k1, k2, ... in order of first document);
            every distinct doc_id is in exactly one cluster, singletons included. Never raises
            into the pipeline: if hashing fails, every document becomes its own cluster.
    """
    unique: list[EvidenceDoc] = []
    seen: set[str] = set()
    for d in docs:
        if d.doc_id not in seen:
            seen.add(d.doc_id)
            unique.append(d)
    if not unique:
        return []

    uf = _UnionFind(len(unique))
    reasons: dict[int, set[str]] = {}  # root index -> why members were merged
    link_reason: list[tuple[int, int, str]] = []

    try:
        why_text = f"near-duplicate text (Jaccard >= {config.JACCARD_THRESHOLD})"
        link_reason = [(i, j, why_text) for i, j in _text_pairs(unique)]
    except Exception as exc:
        logger.error("MinHash independence failed (%s); every document stays independent", exc)
        link_reason = []

    by_publisher: dict[str, list[int]] = {}
    for i, d in enumerate(unique):
        pub = registered_domain(d.domain)
        if pub:
            by_publisher.setdefault(pub, []).append(i)
    for pub, members in by_publisher.items():
        for other in members[1:]:
            link_reason.append((members[0], other, f"same registered domain ({pub})"))

    for i, j, _why in link_reason:
        uf.union(i, j)
    for i, _j, why in link_reason:
        reasons.setdefault(uf.find(i), set()).add(why)

    cfg = load_tier_config()
    tiers = [classify_domain(d.domain, d.source_kind == "fact_check", cfg)[0] for d in unique]

    groups: dict[int, list[int]] = {}
    for i in range(len(unique)):
        groups.setdefault(uf.find(i), []).append(i)

    clusters: list[IndependenceCluster] = []
    for n, root in enumerate(sorted(groups), start=1):
        members = groups[root]
        best = min(members, key=lambda i: (tiers[i], -len(unique[i].text), i))
        why = "; ".join(sorted(reasons.get(root, set()))) or "independent origin"
        clusters.append(IndependenceCluster(
            cluster_id=f"k{n}", doc_ids=[unique[i].doc_id for i in members],
            representative_doc_id=unique[best].doc_id, reason=why))
    logger.info("detect_independence -> %d cluster(s) for %d doc(s)", len(clusters), len(unique))
    return clusters


if __name__ == "__main__":
    config.setup_logging()
    demo = [
        EvidenceDoc("a1b2c3d4e5f6", "https://pib.gov.in/x", "t", "pib.gov.in",
                    "Company X announced Model Y at an event in Hyderabad on 12 March 2026."),
        EvidenceDoc("b2c3d4e5f6a1", "https://news-one.example/y", "t", "news-one.example",
                    "Company X announced Model Y at an event in Hyderabad on 12 March 2026 (News)"),
        EvidenceDoc("c3d4e5f6a1b2", "https://other.example/z", "t", "other.example",
                    "Heavy rain is expected across the coastal districts through the weekend."),
    ]
    for s in score_sources(demo):
        print(s)  # noqa: T201
    for c in detect_independence(demo):
        print(c)  # noqa: T201
