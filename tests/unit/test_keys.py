"""Per-user API keys (the server stores keys entered in Settings per user)."""

from datetime import datetime, timedelta

from flowco.assistant.flowco_keys import ApiKey, FlowcoKeys, KeyFile, has_api_key
from flowco.llm.models import supported_models
from flowco.session.session import session


class MemoryKeys(FlowcoKeys):
    """Like the server's UserKeys, but in memory instead of keys.json."""

    def __init__(self, keys):
        self.file = KeyFile(keys=keys)

    def get_api_key(self, name):
        return self.file.get_api_key(name)

    def set_api_key(self, name, value):
        self.file.keys[name] = ApiKey(key=value, expiration=datetime.now() + timedelta(days=1))


def test_key_entered_in_settings_counts_without_env(monkeypatch):
    # Regression: Settings reported "Anthropic API key is not set" because it
    # checked os.environ, while the server stores user keys in a key file.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    keys = MemoryKeys({})
    session.set(keys=keys)
    assert not has_api_key("ANTHROPIC_API_KEY")

    keys.set_api_key("ANTHROPIC_API_KEY", "sk-ant-user")

    assert has_api_key("ANTHROPIC_API_KEY")
    assert "claude-sonnet-5-5" in supported_models(has_api_key)


def test_expired_key_is_not_set(monkeypatch):
    monkeypatch.setattr(KeyFile, "save", lambda self: None)  # normally writes keys.json
    expired = ApiKey(key="sk-old", expiration=datetime.now() - timedelta(minutes=1))
    session.set(keys=MemoryKeys({"OPENAI_API_KEY": expired}))
    assert not has_api_key("OPENAI_API_KEY")
