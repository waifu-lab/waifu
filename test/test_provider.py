import pytest

from waifu.config import ProviderConfig
from waifu.waifu import _build_provider, _build_utility_provider

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("build", [_build_provider, _build_utility_provider])
@pytest.mark.parametrize(("provider", "api_key"), [("openai", "sk-test"), ("openai_compatible", "")])
def test_provider_uses_configured_base_url(build, provider, api_key):
    url = "http://localhost:8080/v1/chat/completions"
    config = ProviderConfig(provider=provider, model="local", api_key=api_key, base_url=url)
    assert build(config).base_url == url
