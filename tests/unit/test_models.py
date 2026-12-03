"""The model table in flowco.llm.models, checked against litellm's metadata."""

import datetime
import os
import warnings

import pytest
import yaml

from flowco.llm import models
from flowco.llm.models import (
    DEFAULT_MODEL,
    FAST_MODEL,
    MODEL_ALIASES,
    Model,
    canonical_model_name,
    get_model,
    supported_models,
)
from tests import fakes

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import litellm

ALL = list(models._models)
PROXIED = [n for n, m in models._models.items() if m.use_proxy]


def litellm_entry(model: Model) -> dict:
    return litellm.model_cost[model.name]


@pytest.mark.parametrize("name", ALL)
def test_model_known_to_litellm(name):
    assert get_model(name).name in litellm.model_cost


@pytest.mark.parametrize("name", ALL)
def test_prices_match_litellm(name):
    m = get_model(name)
    e = litellm_entry(m)
    assert m.prompt_token_rate == pytest.approx(e["input_cost_per_token"])
    assert m.completion_token_rate == pytest.approx(e["output_cost_per_token"])
    assert m.cached_token_rate == pytest.approx(e["cache_read_input_token_cost"])


@pytest.mark.parametrize("name", ALL)
def test_capabilities_match_litellm(name):
    m = get_model(name)
    e = litellm_entry(m)
    assert m.supports_vision == bool(e.get("supports_vision"))
    assert m.supports_reasoning_effort == bool(e.get("supports_reasoning"))
    if m.supports_no_reasoning:
        assert e.get("supports_none_reasoning_effort"), "litellm says 'none' is unsupported"
    assert e.get("supports_response_schema"), "structured output is required"
    assert e.get("supports_function_calling"), "tool calls are required"


@pytest.mark.parametrize("name", ALL)
def test_not_deprecated_within_90_days(name):
    e = litellm_entry(get_model(name))
    date = e.get("deprecation_date")
    if date:
        cutoff = datetime.date.today() + datetime.timedelta(days=90)
        assert datetime.date.fromisoformat(date) > cutoff, f"{name} deprecated {date}"


def test_default_and_fast_models_exist():
    assert DEFAULT_MODEL == "gpt-6.2-sol"
    assert FAST_MODEL == "gpt-6-luna"
    assert get_model(FAST_MODEL).supports_no_reasoning


def test_aliases_resolve_to_real_models():
    for old, new in MODEL_ALIASES.items():
        assert old not in models._models
        assert get_model(old) is get_model(new)


def test_canonical_name_passthrough():
    assert canonical_model_name("gpt-6.2-astra") == "gpt-6.2-astra"
    assert canonical_model_name("gpt-4o") == "gpt-6.2-sol"


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="not found"):
        get_model("gpt-0")


def test_supported_models_hides_anthropic_without_key():
    names = supported_models()
    assert DEFAULT_MODEL in names
    assert not any(n in names for n in PROXIED)


def test_supported_models_uses_given_key_lookup():
    # The UI passes the user's key store; the environment isn't consulted.
    names = supported_models(lambda name: name == "ANTHROPIC_API_KEY")
    assert set(PROXIED) <= set(names)
    assert not set(PROXIED) & set(supported_models(lambda name: False))


def test_supported_models_shows_anthropic_with_key(anthropic_key):
    names = supported_models()
    assert set(PROXIED) <= set(names)
    assert {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"} == set(PROXIED)


def test_effort_for():
    sol, luna = get_model("gpt-6.2-sol"), get_model("gpt-6-luna")
    assert sol.effort_for(None) is None
    assert sol.effort_for("high") == "high"
    assert sol.effort_for("none") == "low"  # sol can't switch reasoning off
    assert luna.effort_for("none") == "none"


def test_cost_with_cached_tokens():
    m = get_model("gpt-6.2-sol")
    cost = m.cost(fakes.usage(prompt=1_000_000, completion=1_000_000, cached=400_000))
    # 600K uncached * $2/M + 400K cached * $0.10/M + 1M out * $10/M
    assert cost == pytest.approx(1.2 + 0.04 + 10.0)


def test_cost_without_prompt_details():
    from openai.types.completion_usage import CompletionUsage

    m = get_model("claude-haiku-5-5")
    u = CompletionUsage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000)
    assert m.cost(u) == pytest.approx(0.10)


def test_litellm_proxy_config_matches_models():
    path = os.path.join(os.path.dirname(models.__file__), "litellm-config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    names = {entry["model_name"] for entry in cfg["model_list"]}
    assert names == set(PROXIED)
    for entry in cfg["model_list"]:
        target = entry["litellm_params"]["model"]
        assert target == f"anthropic/{entry['model_name']}"
        # No server-wide key: each request brings its user's key, and only that.
        assert "api_key" not in entry["litellm_params"]
        assert entry["litellm_params"]["configurable_clientside_auth_params"] == ["api_key"]
