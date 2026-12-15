"""Offline tests for evaluate.py and scripts/make_fever_subset.py."""
import json
import logging
import sys
from pathlib import Path

import pytest

import config
import evaluate as ev
from schemas import EvidenceDoc, IndependenceCluster
from tests import fakes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_fever_subset as mfs  # noqa: E402

OFFICIAL = "https://pib.gov.in/pressrelease/model-y"
NEWS = "https://www.thehindu.com/tech/model-y"
CLAIM = fakes.CLAIM


# ---------- metrics ----------
def test_classification_report():
    y_true = ["SUPPORTED", "SUPPORTED", "REFUTED", "UNVERIFIED"]
    y_pred = ["SUPPORTED", "REFUTED", "REFUTED", "UNVERIFIED"]
    rep = ev.classification_report(y_true, y_pred)
    assert rep["n"] == 4 and rep["accuracy"] == 0.75
    assert rep["per_class"]["SUPPORTED"]["precision"] == 1.0
    assert rep["per_class"]["SUPPORTED"]["recall"] == 0.5
    assert rep["per_class"]["REFUTED"]["precision"] == 0.5
    assert rep["confusion"]["SUPPORTED"] == {"SUPPORTED": 1, "REFUTED": 1, "UNVERIFIED": 0}
    assert rep["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3)
    assert ev.classification_report([], [])["accuracy"] is None


def test_norm_url_equivalences():
    a = "https://en.wikipedia.org/wiki/Kate_Winslet_(actress)"
    b = "https://en.m.wikipedia.org/wiki/Kate%20Winslet%20(actress)/?utm_source=x#History"
    assert ev.norm_url(a) == ev.norm_url(b)
    assert ev.norm_url("https://www.BBC.com/news/") == ev.norm_url("https://bbc.com/news")


def test_precision_recall_at_k():
    gold = ["https://a.example/1", "https://a.example/2"]
    ranked = ["https://a.example/1", "https://x.example/9", "https://a.example/2",
              "https://a.example/1"]  # duplicate ignored
    p, r = ev.precision_recall_at_k(ranked, gold, 3)
    assert p == pytest.approx(2 / 3) and r == 1.0
    assert ev.precision_recall_at_k(ranked, gold, 1) == (1.0, 0.5)
    assert ev.precision_recall_at_k([], gold, 5) == (0.0, 0.0)
    assert ev.precision_recall_at_k(ranked, [], 5)[1] == 0.0


def doc(i: int, url: str) -> EvidenceDoc:
    return EvidenceDoc(f"{i:012x}", url, "t", "d.example", "x")


def test_independence_pair_counts_and_prf():
    docs = [doc(1, "https://a.example/1"), doc(2, "https://b.example/2"),
            doc(3, "https://c.example/3"), doc(4, "https://unlisted.example/4")]
    clusters = [IndependenceCluster("k1", [docs[0].doc_id, docs[1].doc_id], docs[0].doc_id, ""),
                IndependenceCluster("k2", [docs[2].doc_id], docs[2].doc_id, ""),
                IndependenceCluster("k3", [docs[3].doc_id], docs[3].doc_id, "")]
    gold = [["https://a.example/1", "https://b.example/2"], ["https://c.example/3"]]
    counts = ev.independence_pair_counts(docs, clusters, gold)
    assert counts == {"tp": 1, "fp": 0, "fn": 0, "tn": 2}  # unlisted doc is ignored
    assert ev.prf_from_counts(counts) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    wrong = [IndependenceCluster("k1", [d.doc_id for d in docs[:3]], docs[0].doc_id, "")]
    c2 = ev.independence_pair_counts(docs, wrong, gold)
    assert c2["fp"] == 2 and ev.prf_from_counts(c2)["precision"] == pytest.approx(1 / 3)
    assert ev.prf_from_counts({"tp": 0, "fp": 0, "fn": 0, "tn": 0})["f1"] is None


# ---------- datasets ----------
def record(i: int, verdict: str = "SUPPORTED") -> ev.EvalRecord:
    return ev.EvalRecord(id=f"r{i}", text=f"claim {i}", gold_verdict=verdict, dataset="t")


def test_split_is_deterministic_stratified_disjoint_and_keeps_order():
    recs = [record(i, ev.LABELS[i % 3]) for i in range(30)]
    dev, test = ev.split_records(recs)
    assert (dev, test) == ev.split_records(recs)
    assert {r.id for r in dev}.isdisjoint({r.id for r in test})
    assert len(dev) + len(test) == 30 and len(dev) == 12
    for label in ev.LABELS:
        assert sum(r.gold_verdict == label for r in dev) == 4
    assert [r.id for r in dev] == [r.id for r in recs if r.id in {x.id for x in dev}]


def test_load_fever(tmp_path):
    f = tmp_path / "fever.jsonl"
    f.write_text(json.dumps({"id": "1", "claim": "Paris is in France.", "label": "SUPPORTED",
                             "gold_pages": ["Paris"]}) + "\n\n")
    (rec,) = ev.load_fever(f)
    assert rec.gold_evidence_urls == ["https://en.wikipedia.org/wiki/Paris"]
    f.write_text(json.dumps({"id": "2", "claim": "x", "label": "MAYBE"}) + "\n")
    with pytest.raises(ValueError, match="invalid label"):
        ev.load_fever(f)
    with pytest.raises(FileNotFoundError, match="make_fever_subset"):
        ev.load_fever(tmp_path / "missing.jsonl")


def good(**over):
    d = {"id": "sc-1", "claim": "Company X launched Model Y.", "gold_verdict": "SUPPORTED",
         "assumptions": [{"text": "Company X launched Model Y.", "gold_verdict": "SUPPORTED"}],
         "gold_evidence_urls": [OFFICIAL], "gold_independence_groups": [[OFFICIAL, NEWS]],
         "annotator": "M1", "cross_checker": "M2", "cross_checker_verdict": "SUPPORTED",
         "date_checked": "2026-10-20", "case_type": "copied_wire"}
    d.update(over)
    return d


def test_validate_self_curated_record():
    assert ev.validate_self_curated_record(good()) == []
    assert "missing field 'claim'" in ev.validate_self_curated_record(
        {k: v for k, v in good().items() if k != "claim"})[0]
    problems = ev.validate_self_curated_record(good(
        gold_verdict="MAYBE", cross_checker="M1", assumptions=[], case_type="odd"))
    joined = " | ".join(problems)
    for needle in ("gold_verdict", "must be different", "non-empty", "case_type"):
        assert needle in joined
    assert ev.validate_self_curated_record(good(gold_evidence_urls=[]))  # needs evidence
    assert ev.validate_self_curated_record(
        good(gold_verdict="UNVERIFIED", cross_checker_verdict="UNVERIFIED",
             gold_evidence_urls=[])) == []


def test_load_self_curated_logs_disagreements(tmp_path, caplog):
    f = tmp_path / "claims.jsonl"
    f.write_text(json.dumps(good()) + "\n" + json.dumps(
        good(id="sc-2", cross_checker_verdict="REFUTED")) + "\n")
    with caplog.at_level(logging.WARNING):
        recs = ev.load_self_curated(f)
    assert len(recs) == 2 and recs[0].case_type == "copied_wire"
    assert recs[0].gold_assumptions == [("Company X launched Model Y.", "SUPPORTED")]
    assert "annotator disagreement on sc-2" in caplog.text
    f.write_text(json.dumps(good(annotator="M2")) + "\n")
    with pytest.raises(ValueError, match="sc-1"):
        ev.load_self_curated(f)


# ---------- FEVER subset script ----------
def test_decode_title_and_gold_pages():
    assert mfs.decode_title("Kate_Winslet_-LRB-actress-RRB-") == "Kate_Winslet_(actress)"
    evidence = [[[1, 2, "Paris", 0], [1, 3, None, None]], [[2, 4, "Paris", 1], [2, 5, "France", 0]]]
    assert mfs.gold_pages(evidence) == ["Paris", "France"]
    assert mfs.gold_pages(None) == []


def test_build_subset_balanced_seeded_and_unverifiable_has_no_pages():
    rows = []
    for i in range(30):
        label = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"][i % 3]
        rows.append({"id": i, "label": label, "claim": f"claim {i}",
                     "evidence": [[[0, 0, f"Page_{i}", 0]]]})
    subset = mfs.build_subset(rows, 10, 42)
    counts = {lab: sum(r["label"] == lab for r in subset) for lab in ev.LABELS}
    assert counts == {"SUPPORTED": 4, "REFUTED": 3, "UNVERIFIED": 3}
    assert subset == mfs.build_subset(rows, 10, 42)
    assert all(r["gold_pages"] == [] for r in subset if r["label"] == "UNVERIFIED")
    with pytest.raises(ValueError, match="only"):
        mfs.build_subset(rows, 100, 42)


def test_make_fever_subset_cli(tmp_path):
    src, out = tmp_path / "dev.jsonl", tmp_path / "out" / "subset.jsonl"
    src.write_text("\n".join(json.dumps(
        {"id": i, "label": ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"][i % 3], "claim": f"c{i}",
         "evidence": [[[0, 0, "P", 0]]]}) for i in range(12)))
    assert mfs.main(["--input", str(src), "--output", str(out), "--size", "6"]) == 0
    assert len(ev.load_fever(out)) == 6


# ---------- B1 ----------
def test_b1_trains_on_csv_and_maps_labels(tmp_path):
    f = tmp_path / "b1.csv"
    f.write_text("text,label\n" + "\n".join(
        [f"the minister confirmed the official budget report number {i},REAL" for i in range(20)]
        + [f"shocking miracle cure doctors hate secret hoax number {i},FAKE" for i in range(20)]))
    model = ev.train_b1(f)
    assert ev.b1_predict(model, "the minister confirmed the official budget") == "SUPPORTED"
    assert ev.b1_predict(model, "shocking miracle cure secret hoax") == "REFUTED"


def test_liar_tsv_parsing_and_errors(tmp_path):
    f = tmp_path / "train.tsv"
    f.write_text("\n".join([
        "1.json\ttrue\tTax rose in 2019.\tx\ty",
        "2.json\tpants-fire\tThe moon is cheese.\tx\ty",
        "3.json\thalf-true\tMixed claim here.\tx\ty",
        "bad row"]))
    texts, labels = ev.load_b1_training_data(f)
    assert labels == ["REAL", "FAKE", "REAL"] and texts[1] == "The moon is cheese."
    f.write_text("1.json\ttrue\tonly real\tx\ty")
    with pytest.raises(ValueError, match="both REAL and FAKE"):
        ev.load_b1_training_data(f)
    with pytest.raises(FileNotFoundError):
        ev.train_b1(tmp_path / "nope.tsv")


# ---------- running systems ----------
def test_unranked_passages_use_first_window_and_fixed_relevance():
    from schemas import Assumption

    d = fakes.make_doc(OFFICIAL, "First fact is here today. Second fact follows now. "
                                 "Third fact ends it.")
    d.assumption_ids = ["c1.a1"]
    out = ev.unranked_passages([Assumption("c1.a1", "c1", "x"), Assumption("c1.a2", "c1", "y")],
                               [d])
    assert len(out) == 1 and out[0].relevance == 1.0 and out[0].assumption_id == "c1.a1"


def test_run_systems_gives_every_system_a_valid_verdict(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE),
            fakes.make_doc(NEWS, fakes.ANNOUNCE + " (via)")]
    fakes.install(monkeypatch, docs)
    run = ev.run_systems(record_with_claim())
    for name in ("B2", "B3", "B4", "proposed", "no_reliability", "no_independence",
                 "no_conflict_aware"):
        assert run.predictions[name] in ev.LABELS, name
    assert run.predictions["proposed"] == "SUPPORTED" and "B1" not in run.predictions
    assert run.ranked_urls[0] == OFFICIAL  # tier-1 doc ordered first only if equally relevant
    assert len(run.ranked_urls) == 2


def record_with_claim(**kw) -> ev.EvalRecord:
    base = dict(id="x1", text=CLAIM, gold_verdict="SUPPORTED", dataset="self_curated",
                gold_assumptions=[("Company X launched a new AI model.", "SUPPORTED"),
                                  ("Company X's AI model launch took place in Hyderabad.",
                                   "SUPPORTED")],
                gold_evidence_urls=[OFFICIAL], gold_independence_groups=[[OFFICIAL, NEWS]],
                case_type="copied_wire")
    base.update(kw)
    return ev.EvalRecord(**base)


def test_gold_assumption_run_and_nli_only(monkeypatch):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE), fakes.make_doc(NEWS, fakes.ANNOUNCE)]
    fakes.install(monkeypatch, docs)
    run = ev.run_systems(record_with_claim())
    ev.run_gold_assumptions(run)
    ga = run.gold_assumption
    assert ga["gold"] == ["SUPPORTED", "SUPPORTED"]
    assert len(ga["pred"]) == 2 and ga["nli_only"] == ["SUPPORTED", "SUPPORTED"]
    ev.run_gold_assumptions(ev.RecordRun(record_with_claim(gold_assumptions=[]), run.base))


def test_evaluate_dataset_writes_all_outputs(monkeypatch, tmp_path):
    docs = [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE),
            fakes.make_doc(NEWS, fakes.ANNOUNCE + " (via)")]
    fakes.install(monkeypatch, docs)
    liar = tmp_path / "b1.csv"
    liar.write_text("text,label\n" + "\n".join(
        [f"official report number {i},REAL" for i in range(10)]
        + [f"secret hoax number {i},FAKE" for i in range(10)]))
    records = [record_with_claim(),
               record_with_claim(id="x2", gold_verdict="UNVERIFIED", case_type="too_new",
                                 gold_evidence_urls=[], gold_independence_groups=[])]
    out_dir, summary = ev.evaluate_dataset(records, dataset="self_curated", split="dev",
                                           out_root=tmp_path / "results", b1_path=liar)
    for name in ("config_snapshot.json", "metrics.json", "predictions.jsonl", "results.md"):
        assert (out_dir / name).exists(), name
    assert summary["n_records"] == 2 and summary["pipeline_errors"] == 0
    assert set(summary["claim_level"]) == set(ev.SYSTEM_ORDER)
    assert summary["claim_level"]["B1"]["n"] == 1  # UNVERIFIED gold claims are excluded for B1
    assert summary["claim_level"]["proposed"]["accuracy"] == 0.5  # x2 is UNVERIFIED but supported
    assert summary["retrieval"]["precision@5"] is not None
    assert summary["independence"]["f1"] == 1.0
    assert summary["assumption_level"]["n"] >= 2 and set(summary["by_case_type"]) == {
        "copied_wire", "too_new"}
    snap = json.loads((out_dir / "config_snapshot.json").read_text())
    assert "TAVILY_API_KEY" not in snap and "HF_TOKEN" not in snap and snap["RANDOM_SEED"] == 42
    md = (out_dir / "results.md").read_text()
    assert "| proposed |" in md and "not a like-for-like task" in md
    rows = [json.loads(x) for x in (out_dir / "predictions.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["x1", "x2"] and "FINAL VERDICT" in rows[0]["explanation"]


def test_evaluate_without_b1_data_still_works(monkeypatch, tmp_path):
    fakes.install(monkeypatch, [])
    out_dir, summary = ev.evaluate_dataset([record_with_claim()], dataset="d", split="dev",
                                           out_root=tmp_path, b1_path=tmp_path / "none.tsv",
                                           assumption_level=False)
    assert "B1" not in summary["claim_level"]
    assert json.loads((out_dir / "metrics.json").read_text())["meta"]["b1_available"] is False


# ---------- CLI ----------
def test_cli_refuses_test_split_without_flag():
    assert ev.main(["--split", "test"]) == 2
    assert ev.main(["--split", "all"]) == 2


def test_cli_validate_data(monkeypatch):
    monkeypatch.setattr(ev, "load_self_curated", lambda: [record(1)])
    assert ev.main(["--validate-data"]) == 0


def test_cli_dev_run_writes_to_results_dir(monkeypatch, tmp_path, capsys):
    fakes.install(monkeypatch, [fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)])
    recs = [record_with_claim(id=f"f{i}", gold_verdict=ev.LABELS[i % 3], dataset="fever")
            for i in range(6)]
    monkeypatch.setattr(ev, "load_fever", lambda: recs)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "B1_TRAIN_PATH", tmp_path / "none.tsv")
    monkeypatch.setattr(config, "FEVER_MODE", False)
    assert ev.main(["--dataset", "fever", "--split", "dev", "--limit", "2"]) == 0
    assert "Claim-level" in capsys.readouterr().out
    assert config.FEVER_MODE is True  # FEVER restricts retrieval to Wikipedia
    assert len(list(tmp_path.glob("*-fever-dev"))) == 1
