from flowco.llm.models import DEFAULT_MODEL, supported_models
from flowco.util.config import Config


def test_default_model_is_supported():
    c = Config()
    assert c.model == DEFAULT_MODEL
    assert c.model in supported_models()
    assert c.reasoning_effort == "medium"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("FLOWCO_MODEL", "gpt-6.1-terra")
    monkeypatch.setenv("FLOWCO_REASONING_EFFORT", "low")
    c = Config()
    assert (c.model, c.reasoning_effort) == ("gpt-6.1-terra", "low")


def test_old_model_name_in_env_is_mapped(monkeypatch):
    monkeypatch.setenv("FLOWCO_MODEL", "gpt-4o-mini")
    assert Config().model == "gpt-6-luna"


def test_cli_options():
    c = Config()
    c.parser().parse_known_args(["--model", "o4-mini", "--reasoning-effort", "high"])
    assert c.model == "gpt-6.1-terra"
    assert c.reasoning_effort == "high"
