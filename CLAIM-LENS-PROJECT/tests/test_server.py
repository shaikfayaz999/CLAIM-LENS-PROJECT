"""Tests for server.py: API, safety checks, jobs, cancel, history (real HTTP on a free port)."""
import http.client
import json
import threading
import time

import pytest

import config
import investigation
import server
from modules.article_fetcher import ArticleFetchError
from tests import fakes

OFFICIAL = "https://pib.gov.in/pressrelease/model-y"


class Api:
    """Tiny HTTP client for the test server."""

    def __init__(self, port):
        self.port = port

    def call(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = raw if raw is not None else (json.dumps(body) if body is not None else None)
        conn.request(method, path, body=payload, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(data)
        except ValueError:
            return resp.status, data

    def wait(self, job_id, status=("done", "error", "cancelled"), timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            code, snap = self.call("GET", f"/api/jobs/{job_id}")
            assert code == 200
            if snap["status"] in status:
                return snap
            time.sleep(0.02)
        raise AssertionError("job did not finish")


@pytest.fixture
def make_server(tmp_path):
    started = []

    def make(investigate=None, web_files=None):
        web = tmp_path / "web"
        web.mkdir(exist_ok=True)
        (web / "index.html").write_text("<h1>eye</h1>", encoding="utf-8")
        (web / "app.js").write_text("console.log(1)", encoding="utf-8")
        for name, content in (web_files or {}).items():
            (web / name).write_text(content, encoding="utf-8")
        hist = server.History(tmp_path / "history", limit=3)
        srv = server.create_server("127.0.0.1", 0, store=server.JobStore(), history=hist,
                                   web_dir=web, investigate=investigate)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return Api(srv.server_address[1]), hist

    yield make
    for srv in started:
        srv.shutdown()
        srv.server_close()


def scripted(events, result=None, delay=0.0):
    """An `investigate` replacement that emits `events`, then returns."""

    def run(text, *, max_rounds=3, on_event=None, **_kw):
        run.calls.append((text, max_rounds))
        for e in events:
            time.sleep(delay)
            on_event(dict(e))
        return result

    run.calls = []
    return run


DONE_RESULT = {"final": {"docs": [], "assumptions": [], "claims": [],
                         "final_verdict": "UNVERIFIED"},
               "source_scores": [], "article_score": {"status": "NOT_VERIFIED",
                                                      "supported_percent": 0.0, "total_claims": 1},
               "rounds": [{}]}


# ----- basics and safety -----
def test_health_reports_configuration_but_never_secrets(make_server, monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "super-secret-key")
    monkeypatch.setattr(config, "HF_TOKEN", "hf_secret")
    api, _ = make_server()
    code, h = api.call("GET", "/api/health")
    assert code == 200 and h["tavily"] is True and h["search_ready"] is True
    assert h["threshold_percent"] == 70.0 and h["max_rounds_limit"] == config.WEB_MAX_ROUNDS
    text = json.dumps(h)
    assert "super-secret-key" not in text and "hf_secret" not in text


def test_static_files_and_path_traversal(make_server):
    api, _ = make_server()
    code, body = api.call("GET", "/")
    assert code == 200 and b"eye" in body
    assert api.call("GET", "/app.js")[0] == 200
    assert api.call("GET", "/../config.py")[0] == 404
    assert api.call("GET", "/%2e%2e/config.py")[0] == 404
    assert api.call("GET", "/nope.html")[0] == 404
    assert api.call("GET", "/api/unknown")[0] == 404


def test_foreign_host_and_origin_are_rejected(make_server):
    api, _ = make_server(investigate=scripted([]))
    assert api.call("GET", "/api/health", headers={"Host": "evil.example"})[0] == 403
    code, body = api.call("POST", "/api/investigate", {"input": "x"},
                          headers={"Origin": "http://evil.example"})
    assert code == 403 and "Cross-origin" in body["error"]
    ok = api.call("POST", "/api/investigate", {"input": "x"},
                  headers={"Origin": "http://localhost:8765"})
    assert ok[0] == 202


def test_bad_requests(make_server, monkeypatch):
    api, _ = make_server(investigate=scripted([]))
    assert api.call("POST", "/api/investigate", {"input": "   "})[0] == 400
    assert api.call("POST", "/api/investigate", raw="not json")[0] == 400
    assert api.call("POST", "/api/investigate", raw="[1,2]")[0] == 400
    monkeypatch.setattr(config, "WEB_MAX_INPUT_CHARS", 10)
    assert api.call("POST", "/api/investigate", {"input": "x" * 11})[0] == 400
    monkeypatch.setattr(config, "SERVER_MAX_BODY_BYTES", 5)
    assert api.call("POST", "/api/investigate", {"input": "hello"})[0] == 413
    assert api.call("GET", "/api/jobs/doesnotexist")[0] == 404
    assert api.call("POST", "/api/nothing", {})[0] == 404


# ----- jobs -----
def test_job_lifecycle_events_since_and_round_clamp(make_server):
    events = [{"type": "start"}, {"type": "evidence", "docs": [
        {"domain": "thehindu.com", "score": 80, "tier": 2}]},
        {"type": "done", "result": DONE_RESULT, "report": "r"}]
    fake = scripted(events)
    api, hist = make_server(investigate=fake)
    code, started = api.call("POST", "/api/investigate", {"input": " claim ", "max_rounds": 99})
    assert code == 202 and started["max_rounds"] == config.WEB_MAX_ROUNDS
    snap = api.wait(started["job_id"])
    assert snap["status"] == "done" and fake.calls == [("claim", config.WEB_MAX_ROUNDS)]
    kinds = [e["type"] for e in snap["events"]]
    assert kinds == ["start", "evidence", "done"]
    assert [e["seq"] for e in snap["events"]] == [0, 1, 2]
    assert snap["events"][1]["points"][0]["country"] == "India"  # globe data attached
    assert "globe" in snap["events"][2]
    _, later = api.call("GET", f"/api/jobs/{started['job_id']}?since=2")
    assert [e["type"] for e in later["events"]] == ["done"] and later["next"] == 3
    assert api.call("GET", f"/api/jobs/{started['job_id']}?since=abc")[1]["next"] == 3
    assert api.call("POST", "/api/investigate", {"input": "x", "max_rounds": "bad"})[0] == 202


def test_url_errors_are_shown_but_unexpected_errors_are_not_leaked(make_server):
    def bad_url(text, **kw):
        raise ArticleFetchError("The page could not be downloaded (HTTP 404).")

    api, _ = make_server(investigate=bad_url)
    snap = api.wait(api.call("POST", "/api/investigate", {"input": "https://x.example"})[1]["job_id"])
    assert snap["status"] == "error" and "HTTP 404" in snap["error"]
    assert snap["events"][-1]["type"] == "error"

    def crash(text, **kw):
        raise RuntimeError("secret path /etc/passwd exploded")

    api2, _ = make_server(investigate=crash)
    snap = api2.wait(api2.call("POST", "/api/investigate", {"input": "x"})[1]["job_id"])
    assert snap["status"] == "error" and "passwd" not in json.dumps(snap)


def test_cancel_a_running_investigation(make_server):
    events = [{"type": "round_start", "round": 1}] * 200
    api, hist = make_server(investigate=scripted(events, delay=0.02))
    job_id = api.call("POST", "/api/investigate", {"input": "x"})[1]["job_id"]
    api.wait(job_id, status=("running",))
    code, out = api.call("POST", f"/api/jobs/{job_id}/cancel")
    assert code == 200
    snap = api.wait(job_id)
    assert snap["status"] == "cancelled" and snap["events"][-1]["type"] == "cancelled"
    assert hist.list() == []  # cancelled runs are not saved
    assert api.call("POST", "/api/jobs/abcdef123456/cancel")[0] == 404


# ----- history -----
def test_history_save_list_get_delete_and_limit(make_server):
    done = [{"type": "done", "result": DONE_RESULT, "report": "r"}]
    api, hist = make_server(investigate=scripted(done))
    ids = []
    for i in range(4):  # limit is 3
        ids.append(api.call("POST", "/api/investigate", {"input": f"claim {i}"})[1]["job_id"])
        api.wait(ids[-1])
    _, listing = api.call("GET", "/api/history")
    items = listing["items"]
    assert [i["id"] for i in items] == ids[::-1][:3]  # newest first, oldest dropped
    assert items[0]["input"] == "claim 3" and items[0]["status"] == "NOT_VERIFIED"
    code, rec = api.call("GET", f"/api/history/{ids[3]}")
    assert code == 200 and rec["events"][-1]["type"] == "done" and rec["input"] == "claim 3"
    assert api.call("GET", f"/api/history/{ids[0]}")[0] == 404  # evicted from disk too
    assert api.call("DELETE", f"/api/history/{ids[3]}")[0] == 200
    assert api.call("DELETE", f"/api/history/{ids[3]}")[0] == 404
    assert api.call("GET", "/api/history/..%2f..%2fconfig")[0] == 404
    assert len(api.call("GET", "/api/history")[1]["items"]) == 2


def test_history_rebuilds_a_corrupt_index(tmp_path):
    h = server.History(tmp_path)
    job = server.Job("claim", 3)
    job.add({"type": "done"})
    h.save(job, DONE_RESULT)
    (tmp_path / "index.json").write_text("{broken", encoding="utf-8")
    assert [s["id"] for s in h.list()] == [job.id]
    assert h.get("not-an-id!") is None and h.delete("../x") is False


def test_demo_route(make_server):
    api, _ = make_server()
    assert api.call("GET", "/api/demo")[0] == 404
    api2, _ = make_server(web_files={"demo.json": json.dumps({"events": [{"type": "start"}]})})
    assert api2.call("GET", "/api/demo") == (200, {"events": [{"type": "start"}]})


# ----- end to end with the REAL investigation code (offline doubles) -----
def test_real_investigation_through_the_server(make_server, monkeypatch):
    fakes.install(monkeypatch, [])
    monkeypatch.setattr(investigation, "retrieve_evidence",
                        fakes.fake_retriever([fakes.make_doc(OFFICIAL, fakes.ANNOUNCE)]))
    api, hist = make_server()  # default investigate = investigation.investigate
    job_id = api.call("POST", "/api/investigate", {"input": fakes.CLAIM})[1]["job_id"]
    snap = api.wait(job_id)
    assert snap["status"] == "done", snap
    kinds = [e["type"] for e in snap["events"]]
    assert kinds[0] == "start" and kinds[-1] == "done" and kinds.count("strike") == 3
    done = snap["events"][-1]
    assert done["result"]["article_score"]["status"] == "PASS"
    globe = done["globe"]
    assert [p["country"] for p in globe["points"]] == ["India"]
    assert [p["name"] for p in globe["places"]] == ["Hyderabad"]
    assert {a["label"] for a in globe["arcs"]} == {"ENTAILMENT"}
    assert hist.list()[0]["status"] == "PASS" and hist.list()[0]["supported_percent"] == 100.0
