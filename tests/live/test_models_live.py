"""Every model answers text, streams, returns structured output, calls a
tool, and reads an image."""

import base64
import io

import pytest
from PIL import Image
from pydantic import BaseModel

from flowco.llm.assistant import ToolCallResult
from tests.live.conftest import CLAUDE, OPENAI

ALL = OPENAI + CLAUDE


@pytest.mark.parametrize("model", ALL)
def test_text(assistant, model):
    a = assistant(model, max_tokens=2000)
    a.add_text("user", "What is the capital of France?  Answer with one word.")
    assert "paris" in a.completion().lower()


@pytest.mark.parametrize("model", ALL)
def test_stream(assistant, model):
    a = assistant(model)
    a.add_text("user", "Count from 1 to 5, separated by spaces.  Nothing else.")
    pieces = list(a.stream())
    text = "".join(pieces)
    assert "1" in text and "5" in text


class City(BaseModel):
    city: str
    country: str


@pytest.mark.parametrize("model", ALL)
def test_structured_output(assistant, model):
    a = assistant(model)
    a.add_text("user", "The windy city in the USA.")
    result = a.model_completion(City)
    assert isinstance(result, City)
    assert "chicago" in result.city.lower()


@pytest.mark.parametrize("model", ALL)
def test_tool_call(assistant, model):
    calls = []

    def multiply(a: int, b: int) -> ToolCallResult:
        """Multiply two integers exactly."""
        calls.append((a, b))
        return ToolCallResult(user_message=str(a * b))

    a = assistant(model, functions=[multiply])
    a.add_text("user", "Use the multiply tool to compute 1234 * 5678, then tell me the result.")
    text = a.completion()
    assert calls, "the model never called the tool"
    assert "7006652" in text.replace(",", "")


def red_square_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("model", ALL)
def test_image(assistant, model):
    a = assistant(model)
    a.add_image("user", red_square_url())
    a.add_text("user", "What color is this image?  Answer with one word.")
    assert "red" in a.completion().lower()


@pytest.mark.parametrize("model", ALL)
def test_structured_output_with_tool_call(assistant, model):
    # The pattern Flowco's builder uses: tools available during model_completion.
    def lookup_country(city: str) -> ToolCallResult:
        """Return the country a city is in."""
        return ToolCallResult(user_message="Japan" if "tokyo" in city.lower() else "unknown")

    a = assistant(model, functions=[lookup_country])
    a.add_text("user", "Use lookup_country to find which country Tokyo is in, then answer.")
    result = a.model_completion(City)
    assert result.country.lower() == "japan"
