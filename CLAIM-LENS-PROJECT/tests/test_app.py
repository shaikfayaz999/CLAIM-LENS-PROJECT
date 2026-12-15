"""Headless UI tests: helper functions plus Streamlit's AppTest running the real app.py."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app
import pipeline
from tests import fakes

APP = str(Path(__file__).resolve().parents[1] / "app.py")
DOCS = [fakes.make_doc("https://pib.gov.in/pressrelease/model-y", fakes.ANNOUNCE, "PIB: Model Y"),
        fakes.make_doc("https://www.thehindu.com/tech/model-y", fakes.ANNOUNCE + " (via)",
                       "The Hindu: Model Y")]


@pytest.fixture
def result(monkeypatch):
    fakes.install(monkeypatch, DOCS)
    return pipeline.verify_claim(fakes.CLAIM)


def test_row_builders_join_by_ids(result):
    ev, ps, cl = app.evidence_rows(result), app.passage_rows(result), app.cluster_rows(result)
    assert len(ev) == 2 and {r["tier"][:1] for r in ev} == {"1", "2"}
    assert sum(r["representative"] for r in ev) == 1 and ev[0]["cluster_size"] == 2
    assert ps and all(p["NLI"] != "(none)" for p in ps)
    assert len(cl) == 1 and cl[0]["documents"] == 2
    assert app.summary_counts(result)["Independent origins"] == 1
    assert '"final_verdict": "SUPPORTED"' in app.result_as_json(result)
    assert app.df([]) == {} and list(app.df(ev)) == list(ev[0])


def test_configuration_warnings(monkeypatch):
    for name in ("HF_TOKEN", "LLM_MODEL", "TAVILY_API_KEY", "GOOGLE_FACTCHECK_API_KEY"):
        monkeypatch.setattr(app.config, name, "")
    assert len(app.configuration_warnings()) == 3
    for name in ("HF_TOKEN", "LLM_MODEL", "TAVILY_API_KEY", "GOOGLE_FACTCHECK_API_KEY"):
        monkeypatch.setattr(app.config, name, "x")
    assert app.configuration_warnings() == []


def test_app_runs_and_shows_the_evidence_trail(monkeypatch):
    fakes.install(monkeypatch, DOCS)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.text_area[0].set_value(fakes.CLAIM)
    at.button[0].click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    captions = " ".join(c.value for c in at.caption)
    assert "Final verdict: :green[SUPPORTED]" in text
    assert "Assumption 1" in text and "PIB: Model Y" in text
    assert "Tier 1 (Primary / official)" in captions
    assert "1 of 2 documents in one origin" in captions
    assert len(at.tabs) == 7


def test_ablation_toggle_changes_the_run(monkeypatch):
    fakes.install(monkeypatch, [fakes.make_doc("https://someblog.example/p", fakes.ANNOUNCE)])
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].set_value(fakes.CLAIM)
    at.button[0].click().run()
    assert "UNVERIFIED" in " ".join(m.value for m in at.markdown)  # tier 4 is too weak
    at.checkbox[0].uncheck()  # switch reliability weighting off
    at.button[0].click().run()
    assert "Final verdict: :green[SUPPORTED]" in " ".join(m.value for m in at.markdown)


def test_empty_input_does_not_run_the_pipeline(monkeypatch):
    fakes.install(monkeypatch, DOCS)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button[0].click().run()
    assert not at.exception and any("Enter a claim" in i.value for i in at.info)


def test_stage_failure_is_reported_not_fatal(monkeypatch):
    fakes.install(monkeypatch, DOCS)

    def boom(*_a, **_k):
        raise RuntimeError("search down")

    monkeypatch.setattr(pipeline, "retrieve_evidence", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].set_value(fakes.CLAIM)
    at.button[0].click().run()
    assert not at.exception
    assert any("retrieve_evidence" in e.value for e in at.error)
