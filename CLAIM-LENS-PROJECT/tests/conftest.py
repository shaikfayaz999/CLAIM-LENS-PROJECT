"""Keep every non-live test offline: the LLM is replaced by a stub returning '' by default.

Individual tests override this with their own monkeypatch (e.g. a canned JSON reply).
Tests marked @pytest.mark.live are excluded by default and may call real APIs.
"""
import pytest

import config
from modules import llm_client


@pytest.fixture(autouse=True)
def _offline_llm(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setattr(llm_client, "complete", lambda *a, **k: "")
    # v2: the free news sources would hit the network; tests that need them switch them on
    monkeypatch.setattr(config, "NEWS_SOURCES_ENABLED", False)
