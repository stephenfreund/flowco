"""Token counting and history trimming work offline for every model name."""

import pytest

from flowco.assistant.trim import sandwich_tokens, trim_messages
from flowco.llm import models

ALL = list(models._models)


@pytest.mark.parametrize("name", ALL)
def test_short_history_untouched(name):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert trim_messages(msgs, name) == msgs


@pytest.mark.parametrize("name", ALL)
def test_long_history_trimmed_to_fit(name, monkeypatch):
    import litellm

    # Pretend the context window is tiny so trimming kicks in.
    entry = dict(litellm.model_cost[name], max_input_tokens=400)
    monkeypatch.setitem(litellm.model_cost, name, entry)
    msgs = [{"role": "system", "content": "sys"}] + [
        {"role": "user", "content": f"message {i} " + "word " * 40} for i in range(20)
    ]
    out = trim_messages(msgs, name)
    assert out[0]["role"] == "system"
    assert out[-1] == msgs[-1]
    assert len(out) < len(msgs)
    assert litellm.utils.token_counter(name, messages=out) < 300


@pytest.mark.parametrize("name", ALL)
def test_sandwich_tokens(name):
    text = "alpha " * 500
    out = sandwich_tokens(text, name, max_tokens=50)
    assert " [...] " in out and len(out) < len(text)
