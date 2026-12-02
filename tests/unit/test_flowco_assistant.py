"""Flowco-level helpers: assistant factories, fast path, key checks, speech."""

import io
import wave

import pytest
from openai.types.audio.transcription import Transcription, UsageDuration, UsageTokens

from flowco.assistant import flowco_assistant as fa
from flowco.llm.models import DEFAULT_MODEL, FAST_MODEL
from flowco.util.config import config
from flowco.util.costs import total_cost
from tests import fakes


def test_flowco_assistant_uses_configured_model_and_effort(fake_openai):
    config().model = "gpt-6.2-astra"
    config().reasoning_effort = "high"
    fake_openai.queue(fakes.completion("ok"))

    a = fa.flowco_assistant("t")
    a.completion()

    kwargs = fake_openai.calls[-1][1]
    assert kwargs["model"] == "gpt-6.2-astra"
    assert kwargs["reasoning_effort"] == "high"
    assert "temperature" not in kwargs  # zero_temp is on by default but ignored
    assert a.messages[0]["role"] == "system"


def test_flowco_assistant_default_model(fake_openai):
    fake_openai.queue(fakes.completion("ok"))
    fa.flowco_assistant("t").completion()
    kwargs = fake_openai.calls[-1][1]
    assert kwargs["model"] == DEFAULT_MODEL
    assert kwargs["reasoning_effort"] == "medium"


def test_flowco_assistant_resolves_old_model_name(fake_openai):
    config().model = "gpt-4o"
    fake_openai.queue(fakes.completion("ok"))
    fa.flowco_assistant("t").completion()
    assert fake_openai.calls[-1][1]["model"] == DEFAULT_MODEL


def test_fast_assistant_uses_fast_model_without_reasoning(fake_openai):
    fake_openai.queue(fakes.completion("ok"))
    a = fa.flowco_assistant_fast("t")
    a.add_text("user", "hi")
    a.completion()
    kwargs = fake_openai.calls[-1][1]
    assert kwargs["model"] == FAST_MODEL
    assert kwargs["reasoning_effort"] == "none"


def test_fast_text_complete(fake_openai):
    fake_openai.queue(fakes.completion("Load-Data"))
    assert fa.fast_text_complete("pill", "make a pill") == "Load-Data"
    kwargs = fake_openai.calls[-1][1]
    assert kwargs["model"] == FAST_MODEL
    # leaves room for any reasoning tokens, unlike the old max_tokens=10
    assert kwargs["max_completion_tokens"] >= 64
    assert total_cost() > 0


# ---- key checks ----


def test_openai_key_ok(fake_openai):
    fake_openai.queue(fakes.completion("hello"))
    assert fa.test_openai_key() is True
    assert fake_openai.calls[-1][1]["model"] == FAST_MODEL


def test_openai_key_bad(fake_openai):
    from tests.unit.test_assistant_flow import _api_error
    import openai

    fake_openai.queue(_api_error(openai.AuthenticationError, 401))
    assert fa.test_openai_key() is False


def test_anthropic_key_ok_and_not_printed(fake_openai, no_proxy, anthropic_key, capsys):
    fake_openai.queue(fakes.completion("hello"))
    assert fa.test_anthropic_key() is True
    assert fake_openai.calls[-1][1]["model"] == "claude-haiku-5-5"
    out = capsys.readouterr()
    assert "sk-ant-test" not in out.out + out.err


def test_anthropic_key_missing(fake_openai, no_proxy):
    assert fa.test_anthropic_key() is False


# ---- transcription ----


def wav_bytes(seconds: float, rate: int = 16000) -> io.BytesIO:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    buf.seek(0)
    return buf


def test_transcription_request_and_duration_cost(fake_openai):
    fake_openai.queue(
        Transcription(text="add a node", usage=UsageDuration(seconds=60, type="duration"))
    )
    voice = wav_bytes(1)

    assert fa.fast_transcription(voice) == "add a node"

    method, kwargs = fake_openai.calls[-1]
    assert method == "audio.transcriptions.create"
    assert kwargs["model"] == "gpt-transcribe"
    assert kwargs["response_format"] == "json"
    assert kwargs["file"] is voice
    assert voice.tell() == 0  # measuring the WAV didn't consume the file
    assert total_cost() == pytest.approx(0.0045)


def test_transcription_token_usage_falls_back_to_wav_length(fake_openai):
    fake_openai.queue(
        Transcription(
            text="hi",
            usage=UsageTokens(input_tokens=50, output_tokens=2, total_tokens=52, type="tokens"),
        )
    )
    fa.fast_transcription(wav_bytes(30))
    assert total_cost() == pytest.approx(0.0045 / 2)


def test_transcription_unknown_duration_records_no_cost(fake_openai):
    fake_openai.queue(Transcription(text="hi"))
    assert fa.fast_transcription(io.BytesIO(b"not a wav")) == "hi"
    assert total_cost() == 0
