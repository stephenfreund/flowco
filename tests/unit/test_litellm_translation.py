"""How litellm turns our OpenAI-style requests into Anthropic requests.

This calls litellm's request conversion directly (no network).  The conversion
classes are litellm internals, so if they move, these tests skip with a note
instead of failing: update the imports for the new litellm version.
"""

import warnings

import pytest
from pydantic import BaseModel

from flowco.llm import models

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import litellm

try:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
except ImportError:  # pragma: no cover
    AnthropicConfig = None

pytestmark = pytest.mark.skipif(
    AnthropicConfig is None, reason="litellm moved AnthropicConfig; update this test"
)

CLAUDE = [n for n, m in models._models.items() if m.use_proxy]


class Answer(BaseModel):
    value: int


def anthropic_request(model: str, **params) -> dict:
    optional = litellm.get_optional_params(
        model=model, custom_llm_provider="anthropic", **params
    )
    return AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional),
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("model", CLAUDE)
def test_reasoning_effort_becomes_output_config_effort(model):
    req = anthropic_request(model, reasoning_effort="medium")
    assert req["output_config"]["effort"] == "medium"
    assert req["thinking"]["type"] == "adaptive"


@pytest.mark.parametrize("model", CLAUDE)
def test_max_completion_tokens_becomes_max_tokens(model):
    assert anthropic_request(model, max_completion_tokens=1234)["max_tokens"] == 1234


@pytest.mark.parametrize("model", CLAUDE)
def test_structured_output_uses_native_json_schema(model):
    req = anthropic_request(model, response_format=Answer)
    fmt = req.get("output_format") or req.get("output_config", {}).get("format")
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["properties"]["value"]["type"] == "integer"


@pytest.mark.parametrize("model", CLAUDE)
def test_tools_sent_without_forced_tool_choice(model):
    # Claude Opus/Sonnet 5.5 reject forced tool_choice ("any"/"tool").
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    req = anthropic_request(model, tools=tools)
    assert [t["name"] for t in req["tools"]] == ["f"]
    assert req.get("tool_choice") in (None, {"type": "auto"})


@pytest.mark.parametrize("model", CLAUDE)
def test_no_sampling_params(model):
    req = anthropic_request(model, reasoning_effort="low")
    assert "temperature" not in req and "top_p" not in req


@pytest.mark.parametrize("model", CLAUDE)
def test_temperature_zero_is_rejected(model):
    # Why the Assistant never sends temperature to these models.
    with pytest.raises(litellm.UnsupportedParamsError):
        anthropic_request(model, temperature=0)
