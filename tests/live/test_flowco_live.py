"""Flowco-level features end to end: key checks, speech, and a small build."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from flowco.assistant import flowco_assistant as fa
from flowco.util.costs import total_cost
from tests.live.conftest import key_for

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).parents[2]


def test_openai_key_check():
    key_for("gpt-6-luna")
    assert fa.test_openai_key()


def test_anthropic_key_check():
    key_for("claude-haiku-5-5")
    assert fa.test_anthropic_key()


def test_fast_text_complete():
    key_for("gpt-6-luna")
    text = fa.fast_text_complete("live", "Reply with exactly the word: ready")
    assert "ready" in text.lower()


def test_transcription():
    key_for("gpt-6-luna")
    with open(DATA / "speech.wav", "rb") as voice:
        text = fa.fast_transcription(voice)
    words = text.lower()
    assert "node" in words and "data" in words
    assert total_cost() > 0


def test_build_simple_flowco(tmp_path):
    key_for("gpt-6.2-sol")
    page = tmp_path / "simple.flowco"
    shutil.copy(REPO / "test" / "simple" / "simple.flowco", page)
    env = dict(os.environ, FLOWCO_ENVIRONMENT="cli")
    result = subprocess.run(
        [sys.executable, "-m", "flowco.cli", "--reasoning-effort", "low", str(page.name), "build"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    nodes = json.loads(page.read_text())["dfg"]["nodes"]
    for node in nodes:
        assert node.get("code"), f"{node['pill']} has no code:\n{result.stdout[-3000:]}"
