"""Behaviour of llm.Assistant against a scripted fake OpenAI client.

These tests are model-agnostic: they use whatever the default model is.
"""

import openai
import pytest
from httpx import Request, Response
from pydantic import BaseModel

from flowco.llm import models
from flowco.llm.assistant import Assistant, AssistantError, ToolCallResult
from flowco.util.config import Config
from tests import fakes


def default_model() -> str:
    return Config().model


def make(rec_logger, **kwargs) -> Assistant:
    a = Assistant(default_model(), api_key="sk-test", logger=rec_logger, **kwargs)
    a.add_text("user", "hello")
    return a


def make_chat_tools(rec_logger, **kwargs) -> Assistant:
    """A tool-using assistant on the chat-completions path (Claude, via the proxy)."""
    a = Assistant("claude-haiku-5-5", api_key="sk-ant-test", logger=rec_logger, **kwargs)
    a.add_text("user", "hello")
    return a


def last_call(fake_openai):
    return fake_openai.calls[-1]


# ---- plain completion ----


def test_completion_returns_text_and_charges_cost(fake_openai, rec_logger):
    fake_openai.queue(fakes.completion("hi there", use=fakes.usage(1000, 100)))
    a = make(rec_logger)

    assert a.completion() == "hi there"

    method, kwargs = last_call(fake_openai)
    assert method == "chat.completions.create"
    assert kwargs["model"] == a.model.name
    assert kwargs["messages"][0]["role"] == "user"
    assert rec_logger.costs == [pytest.approx(a.model.cost(fakes.usage(1000, 100)))]
    assert rec_logger.costs[0] > 0
    # reply is appended to the conversation
    assert a.messages[-1]["role"] == "assistant"
    assert a.messages[-1]["content"] == "hi there"


def test_completion_uses_api_key(fake_openai, rec_logger):
    fake_openai.queue(fakes.completion("x"))
    make(rec_logger).completion()
    assert fake_openai.clients[0].client_kwargs["api_key"] == "sk-test"


# ---- tool calls ----


def add_numbers(a: int, b: int) -> ToolCallResult:
    """Add two numbers."""
    return ToolCallResult(user_message=f"sum={a + b}")


def test_tool_call_loop(fake_openai, rec_logger, no_proxy, anthropic_key):
    fake_openai.queue(
        fakes.completion(tool_calls=[fakes.tool_call("call_1", "add_numbers", {"a": 2, "b": 3})]),
        fakes.completion("done"),
    )
    a = make_chat_tools(rec_logger, functions=[add_numbers])

    text = a.completion()

    assert "sum=5" in text and text.endswith("done")
    assert len(fake_openai.calls) == 2
    first = fake_openai.calls[0][1]
    assert first["tools"][0]["function"]["name"] == "add_numbers"
    roles = [m["role"] for m in a.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    tool_msg = a.messages[2]
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["content"] == "sum=5"
    assert len(rec_logger.costs) == 2


def test_tool_error_is_reported_to_model(fake_openai, rec_logger, no_proxy, anthropic_key):
    def boom() -> ToolCallResult:
        """Always fails."""
        raise RuntimeError("kaput")

    fake_openai.queue(
        fakes.completion(tool_calls=[fakes.tool_call("c", "boom", {})]),
        fakes.completion("ok"),
    )
    a = make_chat_tools(rec_logger, functions=[boom])
    a.completion()
    assert "kaput" in a.messages[2]["content"]


def test_no_tools_key_without_functions(fake_openai, rec_logger):
    fake_openai.queue(fakes.completion("x"))
    make(rec_logger).completion()
    assert "tools" not in last_call(fake_openai)[1]


# ---- streaming ----


def test_stream_text(fake_openai, rec_logger):
    fake_openai.queue(fakes.stream(["Hel", "lo"]))
    a = make(rec_logger)

    pieces = list(a.stream())

    assert "".join(pieces) == "Hello"
    kwargs = last_call(fake_openai)[1]
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert len(rec_logger.costs) == 1
    assert a.messages[-1]["content"] == "Hello"


def test_stream_tool_call_split_across_chunks(fake_openai, rec_logger, no_proxy, anthropic_key):
    fake_openai.queue(
        fakes.stream(tool=("call_9", "add_numbers", {"a": 40, "b": 2})),
        fakes.stream(["answer"]),
    )
    a = make_chat_tools(rec_logger, functions=[add_numbers])

    out = "".join(a.stream())

    assert "sum=42" in out and out.endswith("answer")
    assert a.messages[2]["role"] == "tool"
    assert a.messages[2]["tool_call_id"] == "call_9"


# ---- tool calls on OpenAI models: Responses API ----
#
# OpenAI's reasoning models reject function tools with reasoning on
# /v1/chat/completions, so tool-using requests go to /v1/responses.


def test_openai_tool_requests_use_responses_api(fake_openai, rec_logger):
    fake_openai.queue(
        fakes.response(calls=[("call_1", "add_numbers", {"a": 2, "b": 3})]),
        fakes.response("done", use=fakes.usage(1000, 100, cached=200)),
    )
    a = make(rec_logger, functions=[add_numbers])

    text = a.completion()

    assert "sum=5" in text and text.endswith("done")
    assert [m for m, _ in fake_openai.calls] == ["responses.create"] * 2
    first = fake_openai.calls[0][1]
    assert first["model"] == a.model.name
    assert first["store"] is False
    assert "reasoning" not in first  # no effort requested
    assert "reasoning_effort" not in first and "messages" not in first
    tool = first["tools"][0]
    assert tool["type"] == "function" and tool["name"] == "add_numbers"
    assert tool["parameters"]["properties"].keys() == {"a", "b"}
    assert first["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]

    # The second request replays the call and its output.
    second = fake_openai.calls[1][1]["input"]
    assert second[1] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "add_numbers",
        "arguments": '{"a": 2, "b": 3}',
    }
    assert second[2] == {"type": "function_call_output", "call_id": "call_1", "output": "sum=5"}

    # The conversation is kept in chat form.
    assert [m["role"] for m in a.messages] == ["user", "assistant", "tool", "assistant"]
    assert a.messages[-1]["content"] == "done"
    assert rec_logger.costs[1] == pytest.approx(a.model.cost(fakes.usage(1000, 100, cached=200)))


def test_openai_tool_requests_send_effort_and_limit(fake_openai, rec_logger):
    fake_openai.queue(fakes.response("ok"))
    a = Assistant(
        "gpt-6.2-sol",
        api_key="sk-test",
        logger=rec_logger,
        functions=[add_numbers],
        reasoning_effort="high",
        max_tokens=500,
    )
    a.add_text("system", "be brief")
    a.add_image("user", "data:image/png;base64,AAAA")
    a.completion()
    kwargs = last_call(fake_openai)[1]
    assert kwargs["reasoning"] == {"effort": "high"}
    assert kwargs["max_output_tokens"] == 500
    assert "temperature" not in kwargs
    assert kwargs["input"][0]["role"] == "system"
    assert kwargs["input"][1]["content"][0] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,AAAA",
        "detail": "high",
    }


def test_openai_stream_with_tools_uses_responses_api(fake_openai, rec_logger):
    fake_openai.queue(
        fakes.response_stream(["Let me add. "], calls=[("call_9", "add_numbers", {"a": 40, "b": 2})]),
        fakes.response_stream(["The ", "answer"]),
    )
    a = make(rec_logger, functions=[add_numbers])

    pieces = list(a.stream())

    assert pieces[0] == "Let me add. "
    out = "".join(pieces)
    assert "sum=42" in out and out.endswith("The answer")
    assert fake_openai.calls[0][1]["stream"] is True
    assert a.messages[1]["content"] == "Let me add. "
    assert a.messages[1]["tool_calls"][0]["id"] == "call_9"
    assert a.messages[2] == {"role": "tool", "tool_call_id": "call_9", "content": "sum=42"}
    assert len(rec_logger.costs) == 2


def test_openai_stream_without_tools_stays_on_chat(fake_openai, rec_logger):
    fake_openai.queue(fakes.stream(["hi"]))
    "".join(make(rec_logger).stream())
    assert last_call(fake_openai)[0] == "chat.completions.create"


def test_responses_api_truncated_reply_raises(fake_openai, rec_logger):
    fake_openai.queue(fakes.response_stream(["par"], status="incomplete", incomplete_reason="max_output_tokens"))
    a = make(rec_logger, functions=[add_numbers])
    with pytest.raises(AssistantError, match="output token limit"):
        list(a.stream())


def test_responses_api_errors_become_assistant_errors(fake_openai, rec_logger):
    fake_openai.queue(_api_error(openai.BadRequestError, 400))
    a = make(rec_logger, functions=[add_numbers])
    with pytest.raises(AssistantError, match="Bad Request"):
        a.completion()


def test_responses_api_tool_image_result(fake_openai, rec_logger):
    def plot() -> ToolCallResult:
        """Make a plot."""
        return ToolCallResult(
            user_message="plotted",
            content={"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
        )

    fake_openai.queue(fakes.response(calls=[("c", "plot", {})]), fakes.response("see image"))
    a = make(rec_logger, functions=[plot])
    a.completion()
    second = fake_openai.calls[1][1]["input"]
    assert second[2]["type"] == "function_call_output"
    assert second[3]["role"] == "user"
    assert second[3]["content"][1]["type"] == "input_image"


# ---- structured output ----


class Answer(BaseModel):
    value: int
    reason: str


def test_model_completion_returns_parsed(fake_openai, rec_logger):
    fake_openai.queue(fakes.parsed(Answer(value=7, reason="because")))
    a = make(rec_logger)

    result = a.model_completion(Answer)

    assert result == Answer(value=7, reason="because")
    method, kwargs = last_call(fake_openai)
    assert method.endswith("completions.parse")
    assert kwargs["response_format"] is Answer
    assert len(rec_logger.costs) == 1


def test_model_completion_with_tool_call_then_parsed(fake_openai, rec_logger):
    fake_openai.queue(
        fakes.parsed(tool_calls=[fakes.tool_call("c1", "add_numbers", {"a": 1, "b": 1})]),
        fakes.parsed(Answer(value=2, reason="added")),
    )
    a = make(rec_logger, functions=[add_numbers])
    assert a.model_completion(Answer).value == 2
    assert len(fake_openai.calls) == 2


def test_model_n_completions_forks_assistants(fake_openai, rec_logger):
    fake_openai.queue(fakes.parsed(Answer(value=1, reason="r"), n=3))
    a = make(rec_logger, functions=[add_numbers])

    results = a.model_n_completions(Answer, n=3)

    assert [r.t.value for r in results] == [1, 1, 1]
    for r in results:
        assert r.assistant is not a
        assert r.assistant.messages[-1]["role"] == "assistant"
        assert list(r.assistant.functions) == ["add_numbers"]
    assert len(a.messages) == 1  # original conversation untouched


# ---- errors ----


def _api_error(cls, status):
    req = Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls("bad", response=Response(status, request=req), body=None)


@pytest.mark.parametrize(
    "error, fragment",
    [
        (_api_error(openai.AuthenticationError, 401), "API key"),
        (_api_error(openai.RateLimitError, 429), "rate limit"),
        (_api_error(openai.BadRequestError, 400), "Bad Request"),
    ],
)
def test_openai_errors_become_assistant_errors(fake_openai, rec_logger, error, fragment):
    fake_openai.queue(error)
    with pytest.raises(AssistantError) as info:
        make(rec_logger).completion()
    assert fragment in info.value.message


def test_stream_error_becomes_assistant_error(fake_openai, rec_logger):
    fake_openai.queue(_api_error(openai.RateLimitError, 429))
    with pytest.raises(AssistantError):
        list(make(rec_logger).stream())


# ---- images ----


def test_images_dropped_for_models_without_vision(fake_openai, rec_logger, monkeypatch):
    import dataclasses

    blind = dataclasses.replace(models.get_model(default_model()), name="blind", supports_vision=False)
    monkeypatch.setitem(models._models, "blind", blind)
    a = Assistant("blind", api_key="k", logger=rec_logger)
    a.add_image("user", "data:image/png;base64,AAAA")
    a.add_text("user", "describe")
    contents = [part for m in a.messages for part in m["content"]]
    assert all(p["type"] != "image_url" for p in contents)
    assert rec_logger.warnings


def test_images_kept_for_vision_models(fake_openai, rec_logger):
    a = make(rec_logger)
    assert a.model.supports_vision
    a.add_image("user", "data:image/png;base64,AAAA")
    assert a.messages[-1]["content"][0]["type"] == "image_url"


# ---- litellm proxy (Anthropic models) ----


def test_proxy_models_go_through_local_proxy(fake_openai, rec_logger, no_proxy, anthropic_key):
    proxied = [n for n, m in models._models.items() if m.use_proxy]
    assert proxied, "expected at least one proxied (Anthropic) model"
    Assistant(proxied[0], api_key="sk-ant-test", logger=rec_logger)
    kwargs = fake_openai.clients[-1].client_kwargs
    assert kwargs["base_url"] == "http://127.0.0.1:4001"
    # The client authenticates to the proxy, never sends the Anthropic key itself.
    assert kwargs["api_key"] == Assistant.proxy_master_key
    assert no_proxy == [proxied[0]]


def test_proxy_requests_carry_the_users_key(fake_openai, rec_logger, no_proxy, anthropic_key):
    # The proxy is shared by all users of a server; each request must carry
    # its own user's Anthropic key.
    fake_openai.queue(fakes.completion("a"), fakes.completion("b"))
    for key in ["sk-ant-alice", "sk-ant-bob"]:
        a = Assistant("claude-haiku-5-5", api_key=key, logger=rec_logger)
        a.add_text("user", "hi")
        a.completion()
    sent = [kwargs["extra_body"]["api_key"] for _, kwargs in fake_openai.calls]
    assert sent == ["sk-ant-alice", "sk-ant-bob"]
    assert no_proxy == ["claude-haiku-5-5"]  # launched once, shared


def test_openai_requests_do_not_put_key_in_body(fake_openai, rec_logger):
    fake_openai.queue(fakes.completion("x"))
    make(rec_logger).completion()
    assert "extra_body" not in last_call(fake_openai)[1]


def test_proxy_launched_with_same_interpreter(monkeypatch, rec_logger, anthropic_key):
    import subprocess
    import sys

    launched = {}

    class FakePopen:
        def __init__(self, args, env):
            launched["args"], launched["env"] = args, env

        def poll(self):
            return None

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr("flowco.llm.assistant._port_open", lambda h, p: True)
    a = Assistant.__new__(Assistant)
    a.model = models.get_model("claude-haiku-5-5")
    a._launch_proxy(4001)
    assert launched["args"][:3] == [sys.executable, "-m", "litellm.proxy.proxy_cli"]
    assert launched["args"][launched["args"].index("--config") + 1].endswith("litellm-config.yaml")
    args = launched["args"]
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "4001"
    # No server-wide Anthropic key for the shared proxy to fall back on.
    assert "ANTHROPIC_API_KEY" not in launched["env"]
    assert launched["env"]["LITELLM_MASTER_KEY"] == Assistant.proxy_master_key
    assert Assistant.proxy_master_key.startswith("sk-flowco-")


def test_proxy_that_dies_raises_clear_error(monkeypatch, anthropic_key):
    import subprocess

    class DeadPopen:
        returncode = 1

        def __init__(self, args, env):
            pass

        def poll(self):
            return 1

    monkeypatch.setattr(subprocess, "Popen", DeadPopen)
    monkeypatch.setattr("flowco.llm.assistant._port_open", lambda h, p: False)
    a = Assistant.__new__(Assistant)
    a.model = models.get_model("claude-haiku-5-5")
    with pytest.raises(AssistantError, match="failed to start"):
        a._launch_proxy(4001)


def test_busy_proxy_port_gets_own_proxy(fake_openai, rec_logger, no_proxy, anthropic_key, monkeypatch):
    # A proxy left on the port by another Flowco process only accepts that
    # process's master key, so never reuse it: start ours on a free port.
    monkeypatch.setattr("flowco.llm.assistant._port_open", lambda h, p: p == 4001)
    monkeypatch.setattr("flowco.llm.assistant._free_port", lambda h: 51234)
    Assistant("claude-haiku-5-5", api_key="sk-ant-test", logger=rec_logger)
    assert no_proxy == ["claude-haiku-5-5"]
    assert fake_openai.clients[-1].client_kwargs["base_url"] == "http://127.0.0.1:51234"
    assert Assistant.proxy_port == 51234
