from dataclasses import dataclass
import os
from typing import Callable, Dict, List, Literal

from openai.types.completion_usage import CompletionUsage

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
REASONING_EFFORTS: List[str] = ["none", "low", "medium", "high", "xhigh", "max"]


@dataclass
class Model:
    name: str
    use_proxy: bool
    api_key_name: str

    supports_vision: bool
    supports_audio: bool
    supports_temperature: bool
    supports_prediction: bool

    # completion token costs
    completion_token_rate: float  # Rate per completion token
    prompt_token_rate: float  # Rate per prompt token
    cached_token_rate: float  # Rate per cached token

    # Reasoning models take `reasoning_effort` instead of `temperature`.
    supports_reasoning_effort: bool = True
    # Whether `reasoning_effort="none"` (reasoning switched off) is accepted.
    supports_no_reasoning: bool = False

    def cost(self, usage: CompletionUsage) -> float:
        completion_cost = usage.completion_tokens * self.completion_token_rate

        if usage.prompt_tokens_details:
            prompt_details = usage.prompt_tokens_details
            full_cost_tokens = usage.prompt_tokens - (prompt_details.cached_tokens or 0)

            prompt_cost = (
                full_cost_tokens * self.prompt_token_rate
                + (prompt_details.cached_tokens or 0) * self.cached_token_rate
            )
        else:
            prompt_cost = usage.prompt_tokens * self.prompt_token_rate

        return completion_cost + prompt_cost

    def effort_for(self, requested: str | None) -> str | None:
        """The reasoning effort to actually send for a requested level."""
        if requested is None or not self.supports_reasoning_effort:
            return None
        if requested == "none" and not self.supports_no_reasoning:
            return "low"
        return requested


DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_REASONING_EFFORT = "medium"

# Used for quick, small requests (short labels, key checks, quick replies).
FAST_MODEL = "gpt-6-luna"


def _openai(
    name: str, prompt: float, completion: float, cached: float, no_reasoning: bool
) -> Model:
    # Rates are $ per 1M tokens, matching litellm's model_cost table.
    return Model(
        name=name,
        use_proxy=False,
        api_key_name="OPENAI_API_KEY",
        supports_vision=True,
        supports_audio=False,
        supports_temperature=False,
        supports_prediction=False,
        prompt_token_rate=prompt / 10**6,
        completion_token_rate=completion / 10**6,
        cached_token_rate=cached / 10**6,
        supports_reasoning_effort=True,
        supports_no_reasoning=no_reasoning,
    )


def _anthropic(name: str, prompt: float, completion: float, cached: float) -> Model:
    # Served through the local litellm proxy (see litellm-config.yaml).
    # Claude 5.5 models reject sampling parameters and can't switch thinking off.
    return Model(
        name=name,
        use_proxy=True,
        api_key_name="ANTHROPIC_API_KEY",
        supports_vision=True,
        supports_audio=False,
        supports_temperature=False,
        supports_prediction=False,
        prompt_token_rate=prompt / 10**6,
        completion_token_rate=completion / 10**6,
        cached_token_rate=cached / 10**6,
        supports_reasoning_effort=True,
        supports_no_reasoning=False,
    )


_models: Dict[str, Model] = {
    "gpt-6.2-sol": _openai("gpt-6.2-sol", 2.00, 10.00, 0.10, no_reasoning=False),
    "gpt-6.2-astra": _openai("gpt-6.2-astra", 8.00, 40.00, 0.40, no_reasoning=False),
    "gpt-6.1-terra": _openai("gpt-6.1-terra", 1.00, 5.00, 0.05, no_reasoning=True),
    "gpt-6-luna": _openai("gpt-6-luna", 0.10, 0.50, 0.01, no_reasoning=True),
    "claude-opus-5-5": _anthropic("claude-opus-5-5", 4.00, 20.00, 0.20),
    "claude-sonnet-5-5": _anthropic("claude-sonnet-5-5", 2.00, 10.00, 0.10),
    "claude-haiku-5-5": _anthropic("claude-haiku-5-5", 0.10, 0.50, 0.01),
}

# Retired or replaced model names, mapped to their replacements so that old
# --model values, FLOWCO_MODEL settings and scripts keep working.
MODEL_ALIASES: Dict[str, str] = {
    "gpt-4o": "gpt-6.2-sol",
    "gpt-4o-2024-11-20": "gpt-6.2-sol",
    "gpt-4.1": "gpt-6.2-sol",
    "gpt-4o-mini": "gpt-6-luna",
    "gpt-4.1-mini": "gpt-6.1-terra",
    "o1-mini": "gpt-6.1-terra",
    "o3-mini": "gpt-6.1-terra",
    "o4-mini": "gpt-6.1-terra",
    "claude-opus-4": "claude-opus-5-5",
    "claude-sonnet-4": "claude-sonnet-5-5",
    "claude-3-7-sonnet": "claude-sonnet-5-5",
    "claude-3-sonnet": "claude-sonnet-5-5",
    "claude-3-haiku": "claude-haiku-5-5",
}


def canonical_model_name(model_name: str) -> str:
    """Map an old model name to its replacement; other names are unchanged."""
    return MODEL_ALIASES.get(model_name, model_name)


def models_for_config() -> Dict[str, Model]:
    return _models


def supported_models(has_key: Callable[[str], bool] | None = None) -> List[str]:
    """Models to offer.  OpenAI models are always offered (a default key may be
    supplied later); other providers only when `has_key(api_key_name)` is true.
    By default that checks the environment; the UI passes the user's key store."""
    if has_key is None:
        has_key = lambda name: name in os.environ  # noqa: E731
    return [
        name
        for name, model in _models.items()
        if model.api_key_name == "OPENAI_API_KEY" or has_key(model.api_key_name)
    ]


def get_model(model_name: str) -> Model:
    model_name = canonical_model_name(model_name)
    by_name = _models.get(model_name, None)
    if by_name is not None:
        return by_name
    for model in _models.values():
        if model.name == model_name:
            return model
    raise ValueError(
        f"Model {model_name} not found.  Supported models: {', '.join(_models)}"
    )
