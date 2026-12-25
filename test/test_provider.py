import pytest

from waifu.config import ProviderConfig
from waifu.waifu import _build_provider, build_utility_provider

pytestmark = pytest.mark.unit

OLD_OPENAI = "https://api.openai.com/v1/chat/completions"
OLD_ANTHROPIC = "https://api.anthropic.com/v1/chat/completions"
BUILDERS = pytest.mark.parametrize("build", [_build_provider, build_utility_provider])


def _payload(provider) -> dict:
    return provider._build_payload([{"role": "user", "content": "hi"}], None)


@BUILDERS
@pytest.mark.parametrize(("provider", "api_key"), [("openai", "sk-test"), ("openai_compatible", "")])
def test_provider_uses_configured_base_url(build, provider, api_key):
    url = "http://localhost:8080/v1/chat/completions"
    config = ProviderConfig(provider=provider, model="local", api_key=api_key, base_url=url)
    assert build(config).base_url == url


@BUILDERS
@pytest.mark.parametrize(
    ("provider", "old_url", "new_url"),
    [
        ("openai", OLD_OPENAI, "https://api.openai.com/v1/responses"),
        ("anthropic", OLD_ANTHROPIC, "https://api.anthropic.com/v1/messages"),
    ],
)
def test_old_official_url_follows_hai_default(build, provider, old_url, new_url):
    config = ProviderConfig(provider=provider, model="m", api_key="k", base_url=old_url)
    assert config.base_url is None
    assert build(config).base_url == new_url


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("openai", OLD_OPENAI + "/"),
        ("openai", "https://proxy.example/v1/chat/completions"),
        ("openai", OLD_ANTHROPIC),
        ("anthropic", "https://proxy.example/v1/chat/completions"),
        ("openai_compatible", OLD_OPENAI),
        ("custom", OLD_OPENAI),
    ],
)
def test_other_urls_are_kept(provider, url):
    assert ProviderConfig(provider=provider, model="m", api_key="k", base_url=url).base_url == url


@BUILDERS
@pytest.mark.parametrize("provider", ["openai", "anthropic", "google", "ollama"])
def test_temperature_is_sent_only_when_configured(build, provider):
    config = ProviderConfig(provider=provider, model="m", api_key="k")
    assert config.temperature is None
    assert "temperature" not in _payload(build(config))
    assert _payload(build(config.model_copy(update={"temperature": 0.7})))["temperature"] == 0.7


@BUILDERS
def test_reasoning_effort_is_passed_through(build):
    def payload(provider, effort):
        return _payload(
            build(
                ProviderConfig(
                    provider=provider, model="m", api_key="k", base_url="http://local", reasoning_effort=effort
                )
            )
        )

    assert payload("openai", "xhigh")["reasoning"] == {"effort": "xhigh"}
    assert payload("anthropic", "max")["output_config"] == {"effort": "max"}
    assert payload("openai_compatible", "anything")["reasoning_effort"] == "anything"
    assert "reasoning" not in payload("openai", None)
    assert "output_config" not in payload("anthropic", None)
    assert "reasoning_effort" not in payload("openai_compatible", None)


@pytest.fixture()
def service(tmp_dir):
    """真的 ConfigSync + 資料庫，供應商沿用設定建立。"""
    from unittest.mock import MagicMock

    from waifu.agent.runner import AgentRunner
    from waifu.config.sync import ConfigSync
    from waifu.service.config import AppConfigService
    from waifu.store.models import Database
    from waifu.store.repositories import AppConfigRepository

    db = Database(tmp_dir / "waifu.db")
    db.init()
    path = tmp_dir / "config.toml"
    path.write_text('[provider]\nprovider = "openai"\napi_key = "k"\nmodel = "m"\n', encoding="utf-8")
    repo = AppConfigRepository()
    sync = ConfigSync(repo, path)
    runner = AgentRunner(_build_provider(sync.load().provider))
    yield AppConfigService(repo, MagicMock(), runner, sync, MagicMock()), runner, path
    db.close()


@pytest.mark.parametrize("empty", [None, ""])
def test_temperature_and_reasoning_effort_apply_and_clear_at_runtime(service, empty):
    svc, runner, path = service

    for key, value in (("provider.temperature", 1), ("provider.reasoning_effort", "high")):
        assert "note" not in svc.set(key, value)
    assert _payload(runner.provider)["temperature"] == 1
    assert _payload(runner.provider)["reasoning"] == {"effort": "high"}

    for key in ("provider.temperature", "provider.reasoning_effort"):
        assert "note" not in svc.set(key, empty)
        assert svc.get(key) is None
    assert not {"temperature", "reasoning"} & set(_payload(runner.provider))
    text = path.read_text(encoding="utf-8")
    assert "temperature" not in text and "reasoning_effort" not in text
