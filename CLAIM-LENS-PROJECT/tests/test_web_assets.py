"""Static checks on the browser interface (web/): no browser needed, so they run offline in CI.

They catch the typical front-end breakages: a script that looks for an element id that
index.html does not have, a missing asset, a JavaScript syntax error, and a stale or
mislabelled sample recording.
"""
import json
import re
import shutil
import subprocess

import pytest

import config

WEB = config.WEB_DIR
INDEX = (WEB / "index.html").read_text(encoding="utf-8")
JS_FILES = sorted((WEB / "static" / "js").glob("*.js"))


def test_index_references_only_existing_local_files():
    refs = re.findall(r'(?:src|href)="(/static/[^"]+)"', INDEX)
    assert refs, "index.html should load its scripts and styles from /static/"
    for ref in refs:
        assert (WEB / ref.lstrip("/")).is_file(), f"index.html references missing file {ref}"


def test_no_external_network_resources():
    """The interface must work offline and must not leak anything to third-party hosts."""
    assert not re.search(r'(?:src|href)="https?://', INDEX)
    for path in JS_FILES + [WEB / "static" / "css" / "style.css"]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"""(?:fetch\(|url\()\s*['"]?https?://""", text), path.name


def test_every_element_id_used_by_the_scripts_exists_in_the_page():
    ids_in_html = set(re.findall(r'\bid="([^"]+)"', INDEX))
    used: set[str] = set()
    for path in JS_FILES:
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"""\$\(\s*['"]#([A-Za-z0-9_-]+)['"]""", text))
        used |= set(re.findall(r"""getElementById\(\s*['"]([^'"]+)['"]""", text))
    used |= {f"{k}" for k in ("dl-txt", "dl-json", "copy-report")}  # built from a list in app.js
    assert used, "expected the scripts to look up elements"
    missing = sorted(used - ids_in_html)
    assert not missing, f"scripts use ids that index.html does not define: {missing}"


def test_tabs_have_matching_panes():
    tabs = re.findall(r'data-tab="([a-z]+)"', INDEX)
    assert tabs
    for name in tabs:
        assert f'id="pane-{name}"' in INDEX


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("path", JS_FILES, ids=lambda p: p.name)
def test_javascript_syntax(path):
    result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_server_text_is_never_inserted_as_html():
    """Server-supplied text must go in as text nodes, never parsed as HTML (app.js)."""
    app = (WEB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "insertAdjacentHTML", "document.write"):
        assert banned not in app, banned


def test_demo_recording_is_valid_and_labelled_honestly():
    demo = json.loads((WEB / "demo.json").read_text(encoding="utf-8"))
    assert "SAMPLE DATA" in demo["notice"]
    expected = {"sample-pass": "PASS", "sample-fail": "FAIL"}
    assert {s["id"] for s in demo["samples"]} == set(expected)
    for sample in demo["samples"]:
        events = sample["events"]
        assert events[0]["type"] == "start" and events[0].get("demo") is True
        assert events[-1]["type"] == "done"
        # the title must not promise an outcome the recording does not show
        status = events[-1]["result"]["article_score"]["status"]
        assert status == expected[sample["id"]], (sample["id"], status)
        for e in events:
            assert "seq" in e
