import openai
import pytest

from tests.fakes import FakeOpenAIFactory


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Unit tests never see real API keys; they get obviously fake ones."""
    for name in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv("DEFAULT_" + name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")


@pytest.fixture
def anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


@pytest.fixture
def fake_openai(monkeypatch):
    """Replace openai.Client everywhere with a scripted fake."""
    factory = FakeOpenAIFactory()
    monkeypatch.setattr(openai, "Client", factory)
    return factory


@pytest.fixture
def no_proxy(monkeypatch):
    """Stop the litellm proxy from actually being launched."""
    from flowco.llm.assistant import Assistant

    launched = []

    class RunningProxy:
        def poll(self):
            return None  # still running

    def fake_launch(self, port):
        launched.append(self.model.name)
        return RunningProxy()

    monkeypatch.setattr(Assistant, "_launch_proxy", fake_launch)
    monkeypatch.setattr(Assistant, "proxy_process", None)
    monkeypatch.setattr(Assistant, "proxy_port", 4001)
    monkeypatch.setattr("flowco.llm.assistant._port_open", lambda host, port: False)
    return launched


class RecordingLogger:
    def __init__(self):
        self.costs = []
        self.warnings = []
        self.errors = []
        self.logs = []

    def log(self, m):
        self.logs.append(m)

    def warn(self, m):
        self.warnings.append(m)

    def error(self, m):
        self.errors.append(m)

    def debug(self, m):
        pass

    def charge_cost(self, c):
        self.costs.append(c)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


@pytest.fixture
def rec_logger():
    return RecordingLogger()
