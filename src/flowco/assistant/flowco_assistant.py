import os
import datetime
import json
import sqlite3
import sys
import wave
from typing import Any, Dict, Type, TypeVar

import openai
from pydantic import BaseModel

from flowco.assistant.flowco_keys import get_api_key
from flowco.llm.assistant import Assistant, AssistantLogger
from flowco.llm.models import FAST_MODEL, get_model

ANTHROPIC_KEY_CHECK_MODEL = "claude-haiku-5-5"
from flowco.util.config import config
from flowco.util.costs import add_cost, decrement_inflight, increment_inflight
from flowco.util.output import debug, error, log, warn


# ---- single SQLite DB setup ----

# DB_PATH = "responses.db"


# def _init_db():
#     conn = sqlite3.connect(DB_PATH)
#     c = conn.cursor()
#     c.execute(
#         """
#         CREATE TABLE IF NOT EXISTS responses (
#             id TEXT,
#             timestamp REAL,
#             model TEXT,
#             response_model TEXT,
#             messages TEXT
#         )
#     """
#     )
#     conn.commit()
#     conn.close()


# _init_db()


# ---- logger ----


class FlowcoLogger(AssistantLogger):
    def log(self, message: str):
        log(message)

    def error(self, message: str):
        error(message)

    def warn(self, message: str):
        warn(message)

    def debug(self, message: str):
        debug(message)

    def charge_cost(self, cost: float) -> None:
        log("Charging cost:", cost)
        add_cost(cost)

    def __enter__(self):
        increment_inflight()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        decrement_inflight()


class FlowcoCompletion(BaseModel):
    model: str
    response_model: Dict[str, Any] | None = None
    messages: list[Dict[str, str]] | None = None


class FlowcoAssistant(Assistant):

    def __init__(self, id: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.id = id

    def _dump(self, info: dict) -> None:
        pass
        # """Insert one record into the SQLite database."""
        # conn = sqlite3.connect(DB_PATH)
        # c = conn.cursor()
        # c.execute(
        #     "INSERT INTO responses (id, timestamp, model, response_model, messages) VALUES (?, ?, ?, ?, ?)",
        #     (
        #         self.id,
        #         info["timestamp"],
        #         info["model"],
        #         json.dumps(info.get("response_model")),
        #         json.dumps(info.get("messages")),
        #     ),
        # )
        # conn.commit()
        # conn.close()

    T = TypeVar("T", bound=BaseModel)

    def model_completion(self, response_model: Type[T]) -> T:
        result: T = super().model_completion(response_model)
        info = {
            "model": self.model.name,
            "response_model": response_model.model_json_schema(),
            "messages": self.messages,
            "timestamp": datetime.datetime.now().timestamp(),
        }
        self._dump(info)
        return result

    def completion(self, prediction: str | None = None) -> str:
        result = super().completion()
        info = {
            "model": self.model.name,
            "messages": self.messages,
            "timestamp": datetime.datetime.now().timestamp(),
        }
        self._dump(info)
        return result


def _temperature() -> float | None:
    # Only sent to models that accept it; others log a one-time warning.
    return 0 if config().zero_temp else None


def flowco_assistant(
    id: str, prompt_key: str | None = None, **prompt_substitutions
) -> Assistant:
    model_name = config().model
    model = get_model(model_name)
    api_key = get_api_key(model.api_key_name)
    assert "functions" not in prompt_substitutions, "functions is a reserved key"

    assistant = FlowcoAssistant(
        id,
        model.name,
        api_key=api_key,
        logger=FlowcoLogger(),
        temperature=_temperature(),
        reasoning_effort=config().reasoning_effort,
    )
    assistant.add_text("system", config().get_prompt("system-prompt"))
    if prompt_key:
        assistant.add_text(
            "user", config().get_prompt(prompt_key, **prompt_substitutions)
        )
    return assistant


def _fast_assistant(id: str, **kwargs) -> FlowcoAssistant:
    model = get_model(FAST_MODEL)
    api_key = get_api_key(model.api_key_name)
    return FlowcoAssistant(
        id,
        model.name,
        api_key=api_key,
        logger=FlowcoLogger(),
        reasoning_effort="none",  # quick replies: no reasoning
        **kwargs,
    )


def flowco_assistant_fast(
    id: str, prompt_key: str | None = None, **prompt_substitutions
) -> Assistant:
    assert "functions" not in prompt_substitutions, "functions is a reserved key"

    assistant = _fast_assistant(id, temperature=_temperature())
    if prompt_key:
        assistant.add_text(
            "user", config().get_prompt(prompt_key, **prompt_substitutions)
        )
    return assistant


# Output-token limit for short completions.  Reasoning tokens count against
# this limit, so it is larger than the visible answer needs.
FAST_MAX_TOKENS = 256


def fast_text_complete(id: str, prompt: str) -> str:
    assistant = _fast_assistant(id, max_tokens=FAST_MAX_TOKENS)
    assistant.add_text("user", prompt)
    return assistant.completion()


TRANSCRIPTION_MODEL = "gpt-transcribe"
TRANSCRIPTION_COST_PER_SECOND = 0.0045 / 60  # $0.0045 per minute


def _wav_seconds(voice) -> float | None:
    """Duration of a WAV file-like object, or None if it isn't a readable WAV."""
    try:
        pos = voice.tell()
        with wave.open(voice, "rb") as w:
            seconds = w.getnframes() / float(w.getframerate())
        voice.seek(pos)
        return seconds
    except Exception:
        try:
            voice.seek(0)
        except Exception:
            pass
        return None


def fast_transcription(voice):
    api_key = get_api_key("OPENAI_API_KEY")
    client = openai.Client(api_key=api_key)
    wav_seconds = _wav_seconds(voice)
    transcription = client.audio.transcriptions.create(
        model=TRANSCRIPTION_MODEL, file=voice, response_format="json"
    )

    # Billed by audio duration.  Prefer the duration the API reports; fall
    # back to the length of the recording.
    usage = getattr(transcription, "usage", None)
    seconds = getattr(usage, "seconds", None) if usage is not None else None
    if seconds is None:
        seconds = wav_seconds
    if seconds is None:
        warn("Could not determine audio duration; transcription cost not recorded.")
    else:
        add_cost(float(seconds) * TRANSCRIPTION_COST_PER_SECOND)
    return transcription.text


def _check_key(model_name: str) -> bool:
    model = get_model(model_name)
    api_key = get_api_key(model.api_key_name)
    assistant = Assistant(
        model.name,
        api_key=api_key,
        logger=FlowcoLogger(),
        max_tokens=FAST_MAX_TOKENS,
        reasoning_effort="none",
    )
    assistant.add_text("user", "Say hello")
    assistant.completion()
    return True


def test_openai_key() -> bool:
    try:
        return _check_key(FAST_MODEL)
    except Exception as e:
        error(e)
        return False


def test_anthropic_key() -> bool:
    try:
        return _check_key(ANTHROPIC_KEY_CHECK_MODEL)
    except Exception as e:
        error(e)
        return False
