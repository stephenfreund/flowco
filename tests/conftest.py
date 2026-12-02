"""Shared pytest setup for Flowco tests.

FLOWCO_ENVIRONMENT must be set before any flowco module is imported, otherwise
flowco.session.session imports Streamlit and binds to st.session_state.
"""

import os

os.environ.setdefault("FLOWCO_ENVIRONMENT", "cli")

import pytest  # noqa: E402

from flowco.assistant.flowco_keys import KeyEnv  # noqa: E402
from flowco.session.session import session  # noqa: E402
from flowco.util.config import Config  # noqa: E402
from flowco.util.costs import CostTracker  # noqa: E402
from flowco.util.output import Output  # noqa: E402


@pytest.fixture(autouse=True)
def flowco_session(tmp_path, monkeypatch):
    """Give each test a fresh Flowco session (config, output, costs, keys).

    Runs in a temp dir because Output writes logging.txt to the cwd.
    """
    monkeypatch.chdir(tmp_path)
    session.set(
        config=Config(),
        output=Output(),
        costs=CostTracker(),
        keys=KeyEnv(),
    )
    yield session
