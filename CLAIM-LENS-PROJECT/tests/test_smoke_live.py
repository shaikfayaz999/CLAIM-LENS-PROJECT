"""Offline tests for scripts/smoke_live.py (no live calls)."""
import importlib.util
from pathlib import Path

import config
from pipeline import verify_claim

SPEC = importlib.util.spec_from_file_location(
    "smoke_live", Path(__file__).resolve().parents[1] / "scripts" / "smoke_live.py"
)
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


def test_unconfigured_exits_with_code_2(monkeypatch, capsys):
    monkeypatch.setattr(config, "HF_TOKEN", "")
    assert smoke.main(["any claim"]) == 2
    assert "HF_TOKEN" in capsys.readouterr().out


def test_missing_config_lists_only_unset(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "x")
    monkeypatch.setattr(config, "LLM_MODEL", "m")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    assert smoke.missing_config() == ["TAVILY_API_KEY"]


def test_checks_flag_an_empty_offline_result():
    """With no keys the pipeline returns no evidence, so the live checks must FAIL, not pass."""
    result = verify_claim("Paris is the capital of France.")
    outcome = {name: ok for name, ok, _ in smoke.check_result(result)}
    assert outcome["evidence retrieved (Tavily)"] is False
    assert outcome["seam checks (Section 11.2)"] is True
    assert outcome["verdict is valid"] is True
