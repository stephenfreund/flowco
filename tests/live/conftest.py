"""Live tests: real API calls.  Run with `pytest -m live`.

Each provider's tests skip when its key isn't set.  Prompts are tiny and
reasoning effort is low, so a full run costs a few cents.
"""

import os

import pytest

from flowco.llm import models
from flowco.llm.assistant import Assistant, AssistantLogger

OPENAI = [n for n, m in models._models.items() if m.api_key_name == "OPENAI_API_KEY"]
CLAUDE = [n for n, m in models._models.items() if m.api_key_name == "ANTHROPIC_API_KEY"]


def pytest_collection_modifyitems(items):
    for item in items:
        if "/tests/live/" in str(item.fspath):
            item.add_marker(pytest.mark.live)


class CostLogger(AssistantLogger):
    total = 0.0

    def log(self, message):
        pass

    def debug(self, message):
        pass

    def charge_cost(self, cost):
        CostLogger.total += cost


def key_for(model_name: str) -> str:
    name = models.get_model(model_name).api_key_name
    key = os.environ.get(name)
    if not key:
        pytest.skip(f"{name} not set")
    return key


@pytest.fixture
def assistant():
    """Build an Assistant for a model, skipping if its key is missing."""

    def make(model_name: str, **kwargs) -> Assistant:
        kwargs.setdefault("reasoning_effort", "low")
        return Assistant(model_name, api_key=key_for(model_name), logger=CostLogger(), **kwargs)

    return make


@pytest.fixture(scope="session", autouse=True)
def stop_proxy_at_end():
    yield
    Assistant.stop_proxy()
    print(f"\nLive test LLM cost: ${CostLogger.total:.4f}")
