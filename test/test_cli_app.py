import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from waifu._version import __version__
from waifu.cli.start import build_default_app
from waifu.config import ProviderConfig, WaifuConfig, WaifuNodeConfig
from waifu.config.gateway import GatewayRuntimeConfig
from waifu.store import AppPaths

pytestmark = pytest.mark.offline


def test_cli_mounts_adapter_and_management_routes(tmp_dir, monkeypatch):
    import waifu._cli_app as entry

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    monkeypatch.delenv("WAIFU_GATEWAY_CONFIG", raising=False)
    monkeypatch.delenv("WAIFU_CONFIG", raising=False)
    monkeypatch.setattr(entry, "setup_logging", lambda level: None)
    app = FastAPI(lifespan=entry._lifespan)
    monkeypatch.setattr(entry, "app", app)

    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", model="offline", api_key="test"),
        node=WaifuNodeConfig(),
    )
    gateway = GatewayRuntimeConfig(adapters={"custom": {"enabled": False}})
    assert build_default_app(config, gateway, paths, paths.config_file) == "waifu._cli_app:app"

    with TestClient(app) as client:
        routes = [route.path for route in app.routes]
        for path in ("/chat/", "/ws", "/node", "/skills/{skill_id}/files/{path:path}"):
            assert routes.count(path) == 1
        assert client.get("/health").json() == {"status": "ok", "version": __version__}
        saved = GatewayRuntimeConfig.load(paths.gateway_config_file).model_dump()
        assert saved == app.state.gateway_config == client.get("/gateway/config").json()["config"]
        assert saved["adapters"]["custom"] == {"enabled": False}
        adapters = client.get("/gateway/adapters").json()["items"]
        assert [adapter["name"] for adapter in adapters] == ["websocket", "http", "discord", "telegram", "custom"]
        assert client.get("/status").json()["gateway"]["adapters"] == adapters
