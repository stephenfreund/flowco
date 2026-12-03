from copy import deepcopy
from dataclasses import dataclass
import inspect
import os
import secrets
import socket
import subprocess
import sys
import time
import threading
from time import sleep
from typing import Any, Callable, Dict, Iterator, List, Literal, Type, TypeVar


import openai
from flowco.util.output import logger
from flowco.llm.message_format import process_chat_message
from flowco.llm.models import Model, get_model
from pydantic import BaseModel

from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionContentPartParam,
    ChatCompletionMessageToolCall,
    ParsedChoice,
    ParsedChatCompletionMessage,
    ParsedFunctionToolCall,
)


from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from openai.types.chat.chat_completion_message_function_tool_call import Function
from openai.types.responses import Response
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import (
    ChoiceDeltaToolCall,
)

from openai.types.chat.chat_completion_prediction_content_param import (
    ChatCompletionPredictionContentParam,
)

from openai.types.chat.chat_completion_content_part_text_param import (
    ChatCompletionContentPartTextParam,
)
from openai.types.chat.chat_completion_content_part_image_param import (
    ChatCompletionContentPartImageParam,
    ImageURL,
)
from openai.types.chat.chat_completion_content_part_input_audio_param import (
    ChatCompletionContentPartInputAudioParam,
    InputAudio,
)

from openai.types.chat.chat_completion_tool_message_param import (
    ChatCompletionToolMessageParam,
)
from openai.types.chat.chat_completion_user_message_param import (
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_system_message_param import (
    ChatCompletionSystemMessageParam,
)
from openai.types.chat.chat_completion_assistant_message_param import (
    ChatCompletionAssistantMessageParam,
)
from openai.types.chat.chat_completion_developer_message_param import (
    ChatCompletionDeveloperMessageParam,
)


import json

from typing import Annotated, Callable, get_args, get_origin
from inspect import signature, Parameter
import openai
from pydantic import BaseModel, Field, create_model

from openai.types.chat import ChatCompletionToolParam


def to_base_model(func: Callable) -> Type[BaseModel]:
    """
    Create a Pydantic BaseModel class representing the parameters of `func`.

    For parameters whose type is Annotated with a string, that string is used as the field description.
    """
    from flowco.dataflow.extended_type import ExtendedType

    sig = signature(func)
    fields = {}

    for name, param in sig.parameters.items():
        # Start with the parameter's annotation.
        ann = param.annotation

        field_description = None

        # If the annotation is an Annotated type, extract the inner type and description.
        if get_origin(ann) is Annotated:
            inner_type, *extras = get_args(ann)
            ann = inner_type
            # Look for the first string in the extras to use as the description.
            for extra in extras:
                if isinstance(extra, str):
                    field_description = extra
                    break

        # Determine the default value: if the parameter has no default, mark it as required.
        default = param.default if param.default is not Parameter.empty else ...

        # If we have a description, use Field to attach it.
        if field_description:
            fields[name] = (ann, Field(default, description=field_description))
        else:
            fields[name] = (ann, default)

    # Create a model whose name is based on the function name.
    model_name = func.__name__
    return create_model(model_name, **fields, __module__=func.__module__)


def function_to_schema(func: Callable) -> ChatCompletionToolParam:
    """
    Create a JSON schema representing the parameters of `func`.

    For parameters whose type is Annotated with a string, that string is used as the field description.
    """
    model = to_base_model(func)
    return openai.pydantic_function_tool(model)


class ToolCallResult(BaseModel):
    user_message: str
    content: ChatCompletionContentPartParam | None = None


class ToolDefinition(BaseModel):
    name: str
    description: str
    function_schema: ChatCompletionToolParam
    function: Callable[..., ToolCallResult]


T = TypeVar("T", bound=BaseModel)


@dataclass
class NthCompletion:
    t: T
    assistant: "Assistant"


class AssistantError(Exception):
    messages = {
        openai.APIConnectionError: "Issue connecting to the LLM.  Try again.",
        openai.APITimeoutError: "LLM request timed out.  Try again.",
        openai.AuthenticationError: "Your API key or token was invalid, expired, or revoked.  Add a valid API key under Settings.  For OpenAI, you can find your API key at https://platform.openai.com/account/api-keys.",
        openai.BadRequestError: "Internal error.  Bad Request.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.ConflictError: "Internal error.  Conflict Error.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.InternalServerError: "LLM Server error.  Try again.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.NotFoundError: "Internal Error.  Requested resource does not exist.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.PermissionDeniedError: "Internal Error.  You don't have access to the requested resource. Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.RateLimitError: "You have hit your LLM rate limit.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
        openai.UnprocessableEntityError: "The request was well-formed but was unable to be followed due to semantic errors.  Please click the 'Report Bug' button, and refresh the browser tab to try again.",
    }

    def __init__(self, message: str) -> None:
        self.message = message

    @staticmethod
    def from_openai_error(e: openai.OpenAIError) -> "AssistantError":
        return AssistantError(
            AssistantError.messages.get(type(e), "An unknown error occurred.")
        )


class AssistantLogger:
    def log(self, message: str) -> None:
        print(message)

    def warn(self, message: str) -> None:
        print(f"Warning: {message}")

    def error(self, message: str) -> None:
        print(f"Error: {message}")

    def debug(self, message: str) -> None:
        print(f"Debug: {message}")

    def charge_cost(self, cost: float) -> None:
        print(f"Charged cost: {cost}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass


proxy_host = "127.0.0.1"  # local only: the proxy holds the Anthropic key
proxy_url = f"http://{proxy_host}"
default_proxy_port = 4001
proxy_startup_timeout = 90  # seconds


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class Assistant:

    def __init__(
        self,
        model: str,
        api_key: str,
        functions: List[Callable[..., ToolCallResult]] = [],
        logger: AssistantLogger = AssistantLogger(),
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = get_model(model)
        self.api_key = api_key
        self.messages: List[ChatCompletionMessageParam] = []
        self.set_functions(functions)
        self.cached_images = {}
        self.logger = logger
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

        if temperature is not None and not self.model.supports_temperature:
            Assistant._warn_once(
                self.logger,
                f"Model {self.model.name} does not support temperature; ignoring temperature={temperature}.",
            )

        if self.model.use_proxy:
            self.logger.warn(
                f"Using proxy model {self.model.name}. This model is not suitable for production use."
            )
            self.start_proxy()
            # Clients authenticate to the proxy with its master key; the
            # user's Anthropic key travels in each request body (see _args).
            self.client = openai.Client(
                base_url=f"{proxy_url}:{Assistant.proxy_port}",
                api_key=Assistant.proxy_master_key,
            )
        else:
            self.client = openai.Client(api_key=api_key)

    _warned: set = set()

    @staticmethod
    def _warn_once(logger: "AssistantLogger", message: str) -> None:
        if message not in Assistant._warned:
            Assistant._warned.add(message)
            logger.warn(message)

    proxy_lock = threading.Lock()
    proxy_process: subprocess.Popen | None = None
    proxy_port: int = default_proxy_port
    # litellm requires a master key; a fresh random one per Flowco process.
    proxy_master_key: str = "sk-flowco-" + secrets.token_hex(24)

    def start_proxy(self) -> None:
        with Assistant.proxy_lock:
            if Assistant.proxy_process and Assistant.proxy_process.poll() is None:
                self.logger.log("Proxy model already running")
                return
            # Each Flowco process runs its own proxy (it only accepts this
            # process's master key), so never reuse one found on the port.
            port = default_proxy_port
            if _port_open(proxy_host, port):
                port = _free_port(proxy_host)
            self.logger.log(f"Starting proxy model on port {port}")
            Assistant.proxy_process = self._launch_proxy(port)
            Assistant.proxy_port = port

    def _launch_proxy(self, port: int) -> subprocess.Popen:
        config_file = os.path.dirname(__file__) + "/litellm-config.yaml"
        env = os.environ.copy()
        # The proxy is shared by all users of this process, so it must not
        # fall back to a server-wide provider key.
        env.pop(self.model.api_key_name, None)
        env["LITELLM_MASTER_KEY"] = Assistant.proxy_master_key
        # Run the proxy with this interpreter so it uses the same litellm
        # version as Flowco, not whichever `litellm` is first on PATH.
        p = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "litellm.proxy.proxy_cli",
                "--host",
                proxy_host,
                "--port",
                str(port),
                "--config",
                config_file,
            ],
            env=env,
        )
        # Wait until the proxy accepts connections.
        deadline = time.monotonic() + proxy_startup_timeout
        while not _port_open(proxy_host, port):
            if p.poll() is not None:
                raise AssistantError(
                    f"The LLM proxy for {self.model.name} failed to start (exit code {p.returncode})."
                )
            if time.monotonic() > deadline:
                p.terminate()
                raise AssistantError(f"The LLM proxy for {self.model.name} did not start in time.")
            sleep(0.25)
        return p

    @staticmethod
    def stop_proxy() -> None:
        with Assistant.proxy_lock:
            if Assistant.proxy_process:
                Assistant.proxy_process.terminate()
                Assistant.proxy_process.wait(timeout=5)
                Assistant.proxy_process = None

    def append(self, message: ChatCompletionMessageParam) -> None:
        self.messages.append(message)
        self.logger.log(json.dumps(process_chat_message(message), indent=2))

    def set_functions(self, functions: List[Callable[..., ToolCallResult]]) -> None:
        defs = [self.function_def(f) for f in functions]
        self.functions = {def_.name: def_ for def_ in defs}

    def function_def(self, function: Callable[..., ToolCallResult]) -> ToolDefinition:
        schema = function_to_schema(function)
        return ToolDefinition(
            name=schema["function"]["name"],
            description=inspect.getdoc(function) or "",
            function_schema=schema,
            function=function,
        )

    def add_text(self, role: str, text: str) -> None:
        self.add_content_parts(
            role, ChatCompletionContentPartTextParam(type="text", text=text)
        )

    def add_image(self, role: str, url: str) -> None:
        self.add_content_parts(
            role,
            ChatCompletionContentPartImageParam(
                type="image_url", image_url=ImageURL(url=url, detail="high")
            ),
        )

    def add_json(self, role: str, content: Dict[str, Any]) -> None:
        text = json.dumps(content, indent=2)
        self.add_content_parts(
            role,
            ChatCompletionContentPartTextParam(type="text", text=text),
        )

    def add_audio(
        self, role: str, base64_audio: str, format: Literal["wav", "mp3"]
    ) -> None:
        self.add_content_parts(
            role,
            ChatCompletionContentPartInputAudioParam(
                type="input_audio",
                input_audio=InputAudio(data=base64_audio, format=format),
            ),
        )

    def add_list_of_text_or_json(
        self, role: str, items: List[str | Dict[str, Any]]
    ) -> None:
        for item in items:
            if isinstance(item, str):
                self.add_text(role, item)
            else:
                self.add_json(role, item)

    def make_call(
        self, tool_call: ChatCompletionMessageToolCall | ParsedFunctionToolCall
    ) -> str:
        call_text = ""
        call_id = tool_call.id
        function = tool_call.function
        function_name = function.name
        try:
            args = json.loads(function.arguments)
            function_def = self.functions[function_name]

            self.logger.log(f"Tool call: {function_name}")

            result = function_def.function(**args)
        except Exception as e:
            self.logger.error(f"Error in tool call {function_name}: {e}")
            result = ToolCallResult(user_message=f"An error occurred: {e}")

        self.logger.log(f"Tool result: {result}")

        if result.user_message:
            call_text += result.user_message

        user_parts = []
        content = result.content
        if content:
            content_type = content["type"]
            if content_type == "text":
                response = str(content["text"])  # type: ignore
            elif content_type == "image_url":
                n = len(self.messages)
                key = f"image{n}"
                image_url = content["image_url"]["url"]  # type: ignore
                self.cached_images[key] = image_url
                user_parts = [
                    ChatCompletionContentPartTextParam(
                        type="text", text=f"Here is the image `{key}.png`"
                    ),
                    ChatCompletionContentPartImageParam(
                        type="image_url",
                        image_url=ImageURL(url=image_url, detail="high"),
                    ),
                ]

                response = f"The result is the image `{key}.png`."
                call_text += f"![tool_result]({key}.png)"
            else:
                raise AssistantError(f"Unknown result type: {content_type}")
        else:
            response = result.user_message

        response = self._sandwich(response, 8192 * 2, 0.5)

        message_param = ChatCompletionToolMessageParam(
            role="tool", tool_call_id=call_id, content=response
        )
        self.append(message_param)

        if user_parts:
            self.add_content_parts("user", user_parts)

        return f"\n\n{call_text}\n\n"

    def _sandwich(self, text: str, max_chars: int, trim_ratio: float) -> str:
        if len(text) <= max_chars:
            return text
        else:
            total_len = max_chars - 5  # some slop for the ...
            top_len = int(trim_ratio * total_len)
            bot_start = len(text) - (total_len - top_len)
            return text[0:top_len] + " [...] " + text[bot_start:]

    def _add_completion(self, message: ChatCompletionMessage) -> None:
        message_param = message.model_dump()
        if (
            message_param["tool_calls"] is not None
            and len(message_param["tool_calls"]) == 0
        ):
            del message_param["tool_calls"]
        self.append(ChatCompletionAssistantMessageParam(**message_param))

    def add_content_parts(
        self,
        role: str,
        content: ChatCompletionContentPartParam | List[ChatCompletionContentPartParam],
    ):
        if not isinstance(content, List):
            content = [content]

        if not self.model.supports_vision:
            image_exists = any(message["type"] == "image_url" for message in content)
            if image_exists:
                self.logger.warn(
                    f"Skipping image message because model {self.model} does not support vision."
                )

            content = [
                message for message in content if not (message["type"] == "image_url")
            ]

        role_to_param = {
            "user": ChatCompletionUserMessageParam,
            "assistant": ChatCompletionAssistantMessageParam,
            "system": ChatCompletionSystemMessageParam,
            "tool": ChatCompletionToolMessageParam,
            "developer": ChatCompletionDeveloperMessageParam,
        }

        T = role_to_param.get(role)
        assert T is not None, f"Unknown role: {role}"

        # Remove any text message that is empty
        content = [
            message
            for message in content
            if not (message["type"] == "text" and not message["text"])
        ]

        self.append(
            T(
                role=role,
                content=content,
            )
        )

    # def add_prompt_by_key(self, key: str, **prompt_substitutions) -> None:
    #     self.add_text("system", config().get_prompt(key, **prompt_substitutions))

    def compute_and_log_cost(self, usage: CompletionUsage | None) -> None:
        assert usage is not None, "No usage"
        cost = self.model.cost(usage)
        self.logger.charge_cost(cost)

    def _check_finish_reason(self, finish_reason: str | None, allowed: List[str]) -> None:
        if finish_reason in allowed:
            return
        if finish_reason == "length":
            raise AssistantError(
                "The LLM response was cut off because it reached the output token limit.  Try again."
            )
        if finish_reason == "content_filter":
            raise AssistantError("The LLM declined to answer this request.")
        raise AssistantError(f"Unexpected LLM finish reason: {finish_reason}")

    def _args(self, prediction: str | None = None) -> Dict[str, Any]:
        args = {}
        if self.model.supports_temperature and self.temperature is not None:
            args["temperature"] = self.temperature

        effort = self.model.effort_for(self.reasoning_effort)
        if effort is not None:
            args["reasoning_effort"] = effort

        if self.model.supports_prediction and prediction is not None:
            args["prediction"] = ChatCompletionPredictionContentParam(
                type="content", content=prediction
            )
        if self.max_tokens is not None:
            # Reasoning models reject `max_tokens`; this limit includes reasoning tokens.
            args["max_completion_tokens"] = self.max_tokens

        if len(self.functions) > 0:
            args["tools"] = [tool.function_schema for tool in self.functions.values()]

        if self.model.use_proxy:
            # This user's provider key, per request (the proxy holds none).
            args["extra_body"] = {"api_key": self.api_key}
        return args

    # ---- OpenAI Responses API ----
    #
    # Current OpenAI reasoning models reject function tools combined with
    # reasoning on /v1/chat/completions, so requests that offer tools go to
    # /v1/responses instead.  self.messages stays in chat-completions form;
    # it is translated for each request.

    def _use_responses_api(self) -> bool:
        return not self.model.use_proxy and len(self.functions) > 0

    def _responses_tools(self) -> List[Dict[str, Any]]:
        tools = []
        for tool in self.functions.values():
            f = tool.function_schema["function"]
            t: Dict[str, Any] = {
                "type": "function",
                "name": f["name"],
                "parameters": f.get("parameters", {}),
            }
            if f.get("description"):
                t["description"] = f["description"]
            if "strict" in f:
                t["strict"] = f["strict"]
            tools.append(t)
        return tools

    @staticmethod
    def _responses_content(content: Any) -> str | List[Dict[str, Any]]:
        if isinstance(content, str):
            return content
        parts = []
        for part in content or []:
            kind = part["type"]
            if kind == "text":
                parts.append({"type": "input_text", "text": part["text"]})
            elif kind == "image_url":
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": part["image_url"]["url"],
                        "detail": part["image_url"].get("detail") or "auto",
                    }
                )
            else:
                raise AssistantError(f"Unsupported message content for this model: {kind}")
        return parts

    def _responses_input(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for m in self.messages:
            role = m["role"]
            if role == "tool":
                content = m["content"]
                if not isinstance(content, str):
                    content = "".join(p.get("text", "") for p in content)
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m["tool_call_id"],
                        "output": content,
                    }
                )
            elif role == "assistant":
                content = m.get("content")
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content)
                if content:
                    items.append({"role": "assistant", "content": content})
                for tool_call in m.get("tool_calls") or []:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"],
                        }
                    )
            else:
                items.append(
                    {"role": role, "content": self._responses_content(m["content"])}
                )
        return items

    def _responses_args(self) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "model": self.model.name,
            "input": self._responses_input(),
            "tools": self._responses_tools(),
            "store": False,
        }
        if self.model.supports_temperature and self.temperature is not None:
            args["temperature"] = self.temperature
        effort = self.model.effort_for(self.reasoning_effort)
        if effort is not None:
            args["reasoning"] = {"effort": effort}
        if self.max_tokens is not None:
            args["max_output_tokens"] = self.max_tokens
        return args

    def _responses_finish(self, response: Response | None) -> List[ChatCompletionMessageToolCall]:
        """Charge for, check, and record a finished response; return its tool calls."""
        if response is None:
            raise AssistantError("The LLM response ended unexpectedly.  Try again.")
        usage = response.usage
        if usage is not None:
            cached = (
                usage.input_tokens_details.cached_tokens
                if usage.input_tokens_details
                else 0
            )
            self.compute_and_log_cost(
                CompletionUsage(
                    prompt_tokens=usage.input_tokens,
                    completion_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
                )
            )
        if response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details else None
            self._check_finish_reason(
                "length" if reason == "max_output_tokens" else reason, []
            )
        elif response.status == "failed":
            message = response.error.message if response.error else "unknown error"
            raise AssistantError(f"The LLM request failed: {message}")

        tool_calls = [
            ChatCompletionMessageToolCall(
                id=item.call_id,
                type="function",
                function=Function(name=item.name, arguments=item.arguments),
            )
            for item in response.output
            if item.type == "function_call"
        ]
        self._add_completion(
            ChatCompletionMessage(
                role="assistant",
                content=response.output_text or None,
                tool_calls=tool_calls,
            )
        )
        return tool_calls

    def _responses_loop(self, stream: bool) -> Iterator[str]:
        """Run tool-using turns until the model stops calling tools, yielding text."""
        with self.logger:
            try:
                while True:
                    if stream:
                        response = None
                        for event in self.client.responses.create(
                            **self._responses_args(), stream=True
                        ):
                            if event.type == "response.output_text.delta":
                                yield event.delta
                            elif event.type in (
                                "response.completed",
                                "response.incomplete",
                                "response.failed",
                            ):
                                response = event.response
                        tool_calls = self._responses_finish(response)
                    else:
                        response = self.client.responses.create(**self._responses_args())
                        tool_calls = self._responses_finish(response)
                        if response.output_text:
                            yield response.output_text
                    if not tool_calls:
                        return
                    for tool_call in tool_calls:
                        yield self.make_call(tool_call)
            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)

    def completion(self, prediction: str | None = None) -> str:
        if self._use_responses_api():
            return "".join(self._responses_loop(stream=False))
        with self.logger:
            try:
                full_completion_text = ""
                while True:
                    client = self.client
                    completion = client.chat.completions.create(
                        model=self.model.name,
                        messages=self.messages,
                        **self._args(prediction),
                    )
                    # cost
                    self.compute_and_log_cost(completion.usage)

                    # message
                    choice: Choice = completion.choices[0]
                    message: ChatCompletionMessage = choice.message
                    assert message is not None, "Message is None"
                    self._add_completion(message)

                    # yield any text
                    content = message.content
                    if content is not None:
                        full_completion_text += content

                    # stop or do tool calls
                    self._check_finish_reason(choice.finish_reason, ["stop", "tool_calls"])
                    if choice.finish_reason == "stop":
                        break
                    assert choice.message.tool_calls, "No tool calls"
                    for tool_call in choice.message.tool_calls:
                        full_completion_text += self.make_call(tool_call)
                return full_completion_text
            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)

    def stream(self, prediction: str | None = None) -> Iterator[str]:
        if self._use_responses_api():
            yield from self._responses_loop(stream=True)
            return
        with self.logger:
            try:
                while True:
                    client = self.client
                    stream = client.chat.completions.create(
                        model=self.model.name,
                        messages=self.messages,
                        **self._args(prediction),
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                    final_tool_calls: Dict[int, ChoiceDeltaToolCall] = {}
                    final_content = ""
                    for chunk in stream:
                        if chunk.choices:
                            choice = chunk.choices[0]
                            delta = choice.delta
                            if delta.content is not None:
                                final_content += delta.content
                                yield delta.content
                            for tool_call in chunk.choices[0].delta.tool_calls or []:
                                index = tool_call.index

                                if index not in final_tool_calls:
                                    # Copy, so appending later argument pieces
                                    # doesn't also double the first piece.
                                    final_tool_calls[index] = tool_call.model_copy(
                                        deep=True
                                    )
                                    continue

                                if tool_call.function:
                                    function = final_tool_calls[index].function
                                    assert function is not None, "No function"
                                    if tool_call.function.name:
                                        function.name = tool_call.function.name
                                    if function.arguments is None:
                                        function.arguments = ""
                                    if tool_call.function.arguments:
                                        function.arguments += (
                                            tool_call.function.arguments
                                        )
                        if chunk.usage:
                            self.compute_and_log_cost(chunk.usage)

                    message = ChatCompletionMessage(
                        role="assistant",
                        content=final_content,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                **tool_call.model_dump(),
                            )
                            for tool_call in final_tool_calls.values()
                        ],
                    )

                    self._add_completion(message)

                    if message.tool_calls:
                        for tool_call in message.tool_calls:
                            yield self.make_call(tool_call)
                    else:
                        return

            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)

    T = TypeVar("T", bound=BaseModel)

    def model_completion(self, response_model: Type[T]) -> T:
        with self.logger:
            try:
                while True:
                    client = self.client
                    completion = client.chat.completions.parse(
                        model=self.model.name,
                        messages=self.messages,
                        response_format=response_model,  # type: ignore
                        **self._args(),
                    )

                    # cost
                    self.compute_and_log_cost(completion.usage)

                    # message
                    choice: ParsedChoice = completion.choices[0]
                    message: ParsedChatCompletionMessage = choice.message
                    assert message is not None, "Message is None"

                    self._add_completion(message)

                    # stop or do tool calls
                    self._check_finish_reason(choice.finish_reason, ["stop", "tool_calls"])
                    if choice.finish_reason == "stop":
                        parsed = completion.choices[0].message.parsed
                        assert parsed is not None, "parsed is None"
                        return parsed
                    else:
                        assert choice.message.tool_calls, "No tool calls"
                        for tool_call in choice.message.tool_calls:
                            _ = self.make_call(tool_call)

            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)

    def model_k_completions(self, response_model: Type[T], k: int = 1) -> List[T]:
        with self.logger:
            try:
                while True:
                    client = self.client
                    completion = client.chat.completions.parse(
                        model=self.model.name,
                        messages=self.messages,
                        response_format=response_model,  # type: ignore
                        n=1,
                        **self._args(),
                    )

                    # cost
                    self.compute_and_log_cost(completion.usage)

                    # message
                    choice: ParsedChoice = completion.choices[0]
                    message: ParsedChatCompletionMessage = choice.message
                    assert message is not None, "Message is None"

                    self._add_completion(message)

                    # stop or do tool calls
                    self._check_finish_reason(choice.finish_reason, ["stop", "tool_calls"])
                    if choice.finish_reason == "stop":
                        parsed = completion.choices[0].message.parsed
                        assert parsed is not None, "parsed is None"
                        return parsed
                    else:
                        assert choice.message.tool_calls, "No tool calls"
                        for tool_call in choice.message.tool_calls:
                            _ = self.make_call(tool_call)

            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)

    def replace_placeholders_with_base64_images(self, markdown: str) -> str:
        for key, image_url in self.cached_images.items():
            markdown = markdown.replace(
                f"![tool_result]({key}.png)", f'\n\n<img src="{image_url}"/>\n\n'
            )
        return markdown

    def model_n_completions(
        self, response_model: Type[T], n: int = 1
    ) -> List[NthCompletion]:
        with self.logger:
            try:
                while True:
                    client = self.client
                    completion = client.chat.completions.parse(
                        model=self.model.name,
                        messages=self.messages,
                        response_format=response_model,  # type: ignore
                        n=n,
                        **self._args(),
                    )

                    # cost
                    self.compute_and_log_cost(completion.usage)

                    results = []
                    print(len(completion.choices))
                    for choice in completion.choices:
                        parsed_choice: ParsedChoice = choice
                        message: ParsedChatCompletionMessage = parsed_choice.message
                        assert message is not None, "Message is None"

                        # make new assistant, preserving all fields and extending the messages to have message
                        assistant = Assistant(
                            model=self.model.name,
                            api_key=self.api_key,
                            functions=[d.function for d in self.functions.values()],
                            logger=self.logger,
                            temperature=self.temperature,
                            max_tokens=self.max_tokens,
                            reasoning_effort=self.reasoning_effort,
                        )
                        assistant.messages = deepcopy(self.messages)
                        assistant._add_completion(message)

                        # stop or do tool calls
                        self._check_finish_reason(choice.finish_reason, ["stop"])

                        parsed = parsed_choice.message.parsed
                        assert parsed is not None, "parsed is None"
                        results.append(NthCompletion(t=parsed, assistant=assistant))
                    return results

            except openai.OpenAIError as e:
                self.logger.error(str(e))
                for i, m in enumerate(self.messages):
                    self.logger.error(f"Message {i}:")
                    self.logger.error(json.dumps(m, indent=2))
                raise AssistantError.from_openai_error(e)
