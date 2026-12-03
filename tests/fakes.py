"""A fake OpenAI client that returns scripted responses and records requests.

Responses are built from the openai SDK's own types so an SDK upgrade that
changes those types breaks the tests instead of the app.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ParsedChatCompletion,
    ParsedChatCompletionMessage,
    ParsedChoice,
    ParsedFunctionToolCall,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import (
    Choice as ChunkChoice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

try:  # openai >= 1.99: the concrete class for function tool calls
    from openai.types.chat import (
        ChatCompletionMessageFunctionToolCall as FunctionToolCall,
    )
except ImportError:  # older SDKs
    from openai.types.chat import ChatCompletionMessageToolCall as FunctionToolCall

from openai.types.chat.chat_completion_message_tool_call import Function


def usage(prompt: int = 100, completion: int = 20, cached: int = 0) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
    )


def tool_call(id: str, name: str, args: Dict[str, Any]) -> FunctionToolCall:
    return FunctionToolCall(
        id=id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


def completion(
    content: Optional[str] = None,
    tool_calls: Optional[List[FunctionToolCall]] = None,
    finish_reason: Optional[str] = None,
    use: Optional[CompletionUsage] = None,
) -> ChatCompletion:
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    return ChatCompletion(
        id="chatcmpl-test",
        created=0,
        model="fake",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason=finish_reason,
                message=ChatCompletionMessage(
                    role="assistant", content=content, tool_calls=tool_calls
                ),
            )
        ],
        usage=use or usage(),
    )


def parsed(
    value: Any = None,
    tool_calls: Optional[List[FunctionToolCall]] = None,
    finish_reason: Optional[str] = None,
    n: int = 1,
    use: Optional[CompletionUsage] = None,
) -> ParsedChatCompletion:
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    choices = [
        ParsedChoice(
            index=i,
            finish_reason=finish_reason,
            message=ParsedChatCompletionMessage(
                role="assistant",
                content=value.model_dump_json() if value is not None else None,
                parsed=value,
                tool_calls=(
                    [ParsedFunctionToolCall.model_validate(t.model_dump()) for t in tool_calls]
                    if tool_calls
                    else None
                ),
            ),
        )
        for i in range(n)
    ]
    return ParsedChatCompletion(
        id="chatcmpl-test",
        created=0,
        model="fake",
        object="chat.completion",
        choices=choices,
        usage=use or usage(),
    )


def _chunk(delta: ChoiceDelta | None, use: CompletionUsage | None = None):
    return ChatCompletionChunk(
        id="chatcmpl-test",
        created=0,
        model="fake",
        object="chat.completion.chunk",
        choices=(
            [ChunkChoice(index=0, delta=delta, finish_reason=None)] if delta else []
        ),
        usage=use,
    )


def stream(
    text_pieces: List[str] = (),
    tool: Optional[tuple[str, str, Dict[str, Any]]] = None,
    use: Optional[CompletionUsage] = None,
) -> List[ChatCompletionChunk]:
    """Chunks for a streamed reply: text pieces, optionally one tool call split
    across two chunks, then a final usage-only chunk."""
    chunks = [_chunk(ChoiceDelta(role="assistant", content=p)) for p in text_pieces]
    if tool:
        id, name, args = tool
        arguments = json.dumps(args)
        half = len(arguments) // 2
        chunks.append(
            _chunk(
                ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            id=id,
                            type="function",
                            function=ChoiceDeltaToolCallFunction(
                                name=name, arguments=arguments[:half]
                            ),
                        )
                    ]
                )
            )
        )
        chunks.append(
            _chunk(
                ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            function=ChoiceDeltaToolCallFunction(
                                arguments=arguments[half:]
                            ),
                        )
                    ]
                )
            )
        )
    chunks.append(_chunk(None, use or usage()))
    return chunks


# ---- Responses API (/v1/responses) ----


def response(
    text: Optional[str] = None,
    calls: List[tuple[str, str, Dict[str, Any]]] = (),
    status: str = "completed",
    incomplete_reason: Optional[str] = None,
    use: Optional[CompletionUsage] = None,
):
    """A Responses API reply: optional text, then function calls (id, name, args)."""
    from openai.types.responses import Response

    u = use or usage()
    output: List[Dict[str, Any]] = []
    if text is not None:
        output.append(
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for call_id, name, args in calls:
        output.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(args),
            }
        )
    return Response.model_validate(
        {
            "id": "resp_test",
            "created_at": 0,
            "model": "fake",
            "object": "response",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": status,
            "incomplete_details": (
                {"reason": incomplete_reason} if incomplete_reason else None
            ),
            "usage": {
                "input_tokens": u.prompt_tokens,
                "output_tokens": u.completion_tokens,
                "total_tokens": u.total_tokens,
                "input_tokens_details": {
                    "cached_tokens": u.prompt_tokens_details.cached_tokens or 0,
                    "cache_write_tokens": 0,
                },
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
    )


def response_stream(text_pieces: List[str] = (), **kwargs) -> List[Any]:
    """Events for a streamed Responses API reply ending in response.completed
    (or response.incomplete, for status="incomplete")."""
    from openai.types.responses import (
        ResponseCompletedEvent,
        ResponseIncompleteEvent,
        ResponseTextDeltaEvent,
    )

    final = response("".join(text_pieces) if text_pieces else None, **kwargs)
    events: List[Any] = [
        ResponseTextDeltaEvent(
            type="response.output_text.delta",
            delta=p,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            sequence_number=i,
            logprobs=[],
        )
        for i, p in enumerate(text_pieces)
    ]
    if final.status == "incomplete":
        events.append(
            ResponseIncompleteEvent(
                type="response.incomplete", response=final, sequence_number=len(events)
            )
        )
    else:
        events.append(
            ResponseCompletedEvent(
                type="response.completed", response=final, sequence_number=len(events)
            )
        )
    return events


class _Responses:
    def __init__(self, client: "FakeOpenAIClient"):
        self._client = client

    def create(self, **kwargs):
        return self._client._next("responses.create", kwargs)


class _Completions:
    def __init__(self, client: "FakeOpenAIClient", kind: str):
        self._client = client
        self._kind = kind

    def create(self, **kwargs):
        return self._client._next(f"{self._kind}.create", kwargs)

    def parse(self, **kwargs):
        return self._client._next(f"{self._kind}.parse", kwargs)


class _Transcriptions:
    def __init__(self, client: "FakeOpenAIClient"):
        self._client = client

    def create(self, **kwargs):
        return self._client._next("audio.transcriptions.create", kwargs)


class FakeOpenAIClient:
    """Stands in for openai.Client.

    `queue` holds scripted replies: each API call pops the next item. An item may be a
    response object, a list of chunks (returned as an iterator, for stream=True),
    or an exception instance (raised).
    """

    def __init__(self, responses: List[Any] | None = None, **client_kwargs):
        self.client_kwargs = client_kwargs
        self.queue = list(responses or [])
        self.calls: List[tuple[str, Dict[str, Any]]] = []
        self.chat = SimpleNamespace(completions=_Completions(self, "chat.completions"))
        self.audio = SimpleNamespace(transcriptions=_Transcriptions(self))
        self.responses = _Responses(self)

    def _next(self, method: str, kwargs: Dict[str, Any]):
        self.calls.append((method, kwargs))
        assert self.queue, f"Unexpected extra API call: {method}"
        r = self.queue.pop(0)
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, list):
            return iter(r)
        return r


class FakeOpenAIFactory:
    """Replaces openai.Client; every client it builds shares one response queue."""

    def __init__(self):
        self._queue: List[Any] = []
        self.clients: List[FakeOpenAIClient] = []

    def queue(self, *responses):
        self._queue.extend(responses)

    @property
    def calls(self):
        return [c for client in self.clients for c in client.calls]

    def __call__(self, **kwargs) -> FakeOpenAIClient:
        client = FakeOpenAIClient(**kwargs)
        client.queue = self._queue  # shared queue
        self.clients.append(client)
        return client
