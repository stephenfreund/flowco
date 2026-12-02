"""Request parameters the Assistant sends for each model."""

import pytest

from flowco.llm import models
from flowco.llm.assistant import Assistant, ToolCallResult

ALL = list(models._models)


def f(x: int) -> ToolCallResult:
    """A tool."""
    return ToolCallResult(user_message=str(x))


@pytest.fixture
def make(fake_openai, no_proxy, rec_logger):
    def _make(name, **kwargs):
        return Assistant(name, api_key="k", logger=rec_logger, **kwargs)

    return _make


@pytest.mark.parametrize("name", ALL)
def test_no_temperature_for_current_models(make, name):
    assert "temperature" not in make(name, temperature=0)._args()


@pytest.mark.parametrize("name", ALL)
def test_max_completion_tokens_not_max_tokens(make, name):
    args = make(name, max_tokens=500)._args()
    assert args["max_completion_tokens"] == 500
    assert "max_tokens" not in args


@pytest.mark.parametrize("name", ALL)
def test_no_limit_when_unset(make, name):
    args = make(name)._args()
    assert "max_completion_tokens" not in args and "max_tokens" not in args


@pytest.mark.parametrize("name", ALL)
def test_reasoning_effort_passed(make, name):
    assert make(name, reasoning_effort="high")._args()["reasoning_effort"] == "high"
    assert "reasoning_effort" not in make(name)._args()


@pytest.mark.parametrize("name", ALL)
def test_reasoning_none_falls_back_when_unsupported(make, name):
    effort = make(name, reasoning_effort="none")._args()["reasoning_effort"]
    expected = "none" if models.get_model(name).supports_no_reasoning else "low"
    assert effort == expected


@pytest.mark.parametrize("name", ALL)
def test_prediction_never_sent(make, name):
    assert "prediction" not in make(name)._args(prediction="old code")


@pytest.mark.parametrize("name", ALL)
def test_tools_included_only_with_functions(make, name):
    assert "tools" not in make(name)._args()
    tools = make(name, functions=[f])._args()["tools"]
    assert tools[0]["function"]["name"] == "f"
    assert "tool_choice" not in make(name, functions=[f])._args()


def test_temperature_warning_logged_once(make, rec_logger, monkeypatch):
    monkeypatch.setattr(Assistant, "_warned", set())
    make("gpt-6.2-sol", temperature=0)
    make("gpt-6.2-sol", temperature=0)
    assert len([w for w in rec_logger.warnings if "temperature" in w]) == 1
