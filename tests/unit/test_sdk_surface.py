"""Every part of the openai SDK that Flowco relies on still exists.

A quick guard for future SDK upgrades: these names are imported or called
across flowco (assistant.py, ama.py, output.py, shell.py, extended_type.py).
"""

import importlib

import openai
import pytest

TYPES = [
    ("openai.types.chat", "ChatCompletionMessage"),
    ("openai.types.chat", "ChatCompletionMessageParam"),
    ("openai.types.chat", "ChatCompletionContentPartParam"),
    ("openai.types.chat", "ChatCompletionMessageToolCall"),
    ("openai.types.chat", "ChatCompletionToolParam"),
    ("openai.types.chat", "ParsedChoice"),
    ("openai.types.chat", "ParsedChatCompletionMessage"),
    ("openai.types.chat", "ParsedFunctionToolCall"),
    ("openai.types.chat.chat_completion", "Choice"),
    ("openai.types.chat.chat_completion_chunk", "ChoiceDeltaToolCall"),
    ("openai.types.chat.chat_completion_prediction_content_param", "ChatCompletionPredictionContentParam"),
    ("openai.types.chat.chat_completion_content_part_text_param", "ChatCompletionContentPartTextParam"),
    ("openai.types.chat.chat_completion_content_part_image_param", "ChatCompletionContentPartImageParam"),
    ("openai.types.chat.chat_completion_content_part_image_param", "ImageURL"),
    ("openai.types.chat.chat_completion_content_part_input_audio_param", "InputAudio"),
    ("openai.types.chat.chat_completion_tool_message_param", "ChatCompletionToolMessageParam"),
    ("openai.types.chat.chat_completion_user_message_param", "ChatCompletionUserMessageParam"),
    ("openai.types.chat.chat_completion_system_message_param", "ChatCompletionSystemMessageParam"),
    ("openai.types.chat.chat_completion_assistant_message_param", "ChatCompletionAssistantMessageParam"),
    ("openai.types.chat.chat_completion_developer_message_param", "ChatCompletionDeveloperMessageParam"),
    ("openai.types.completion_usage", "CompletionUsage"),
    ("openai.types.audio.transcription", "Transcription"),
]


@pytest.mark.parametrize("module, name", TYPES)
def test_type_exists(module, name):
    assert hasattr(importlib.import_module(module), name)


def test_client_methods_exist():
    client = openai.Client(api_key="sk-test")
    assert callable(client.chat.completions.create)
    assert callable(client.chat.completions.parse)
    assert callable(client.audio.transcriptions.create)


def test_pydantic_function_tool():
    from pydantic import BaseModel

    class f(BaseModel):
        x: int

    tool = openai.pydantic_function_tool(f)
    assert tool["function"]["name"] == "f"


@pytest.mark.parametrize(
    "error",
    [
        "APIConnectionError", "APITimeoutError", "AuthenticationError", "BadRequestError",
        "ConflictError", "InternalServerError", "NotFoundError", "PermissionDeniedError",
        "RateLimitError", "UnprocessableEntityError",
    ],
)
def test_error_classes_exist(error):
    assert issubclass(getattr(openai, error), openai.OpenAIError)
