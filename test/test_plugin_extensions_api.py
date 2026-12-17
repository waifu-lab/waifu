import json
import sys
from contextlib import asynccontextmanager

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from waifu.config import NoMemoryConfig, PluginMemoryConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import AssistantMessage, BaseMessage, BasePlugin, PluginContext

pytestmark = pytest.mark.offline


class _RouterPlugin(BasePlugin):
    name = "ext_demo"

    async def on_load(self, ctx: PluginContext) -> None:
        router = APIRouter()

        @router.get("/ping")
        async def ping() -> dict[str, bool]:
            return {"pong": True}

        ctx.register_router(router)


def test_plugin_router_mount_disable_enable_and_unload(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True, app=app)
        app.state.waifu = w
        include_routers(app, plugin_service=w.plugin_service)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w = client.app.state.waifu
        assert client.get("/ext/ext_demo/ping").status_code == 404

        client.portal.call(w.plugin, _RouterPlugin())
        assert client.get("/ext/ext_demo/ping").json() == {"pong": True}

        client.portal.call(w.plugin_manager.disable, "ext_demo")
        assert client.get("/ext/ext_demo/ping").status_code == 404

        client.portal.call(w.plugin_manager.enable, "ext_demo")
        assert client.get("/ext/ext_demo/ping").json() == {"pong": True}

        client.portal.call(w.plugin_manager.unload, "ext_demo")
        assert client.get("/ext/ext_demo/ping").status_code == 404


async def test_plugin_memory_backend_through_waifu(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=PluginMemoryConfig(name="kv", options={"namespace": "ns1"}),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        with pytest.raises(LookupError, match="kv"):
            await w._memory_hook.store.load("conv:1")

        seen_options: list[dict] = []

        class KVStore:
            def __init__(self, options: dict) -> None:
                seen_options.append(options)
                self._data: dict[str, list[BaseMessage]] = {}

            async def load(self, key: str) -> list[BaseMessage]:
                return list(self._data.get(key, []))

            async def save(self, key: str, messages: list[BaseMessage]) -> None:
                self._data[key] = list(messages)

        class KVMemoryPlugin(BasePlugin):
            name = "kv_plugin"

            async def on_load(self, ctx: PluginContext) -> None:
                ctx.register_memory_backend("kv", KVStore)

        await w.plugin(KVMemoryPlugin())
        await w._memory_hook.store.save("conv:1", [AssistantMessage(content="saved")])
        loaded = await w._memory_hook.store.load("conv:1")
        assert [m.content for m in loaded] == ["saved"]
        assert seen_options == [{"namespace": "ns1"}]

        await w.plugin_manager.disable("kv_plugin")
        with pytest.raises(LookupError, match="kv"):
            await w._memory_hook.store.load("conv:1")

        await w.plugin_manager.enable("kv_plugin")
        assert await w._memory_hook.store.load("conv:1") == []
    finally:
        await w.stop()


def test_incompatible_framework_version_rejected_and_reported_in_api(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
    )

    folder = paths.plugins_dir / "future_plug"
    folder.mkdir()
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                "name": "future_plug",
                "version": "1.0.0",
                "description": "Needs newer core",
                "entry": "future_plug.FuturePlugin",
                "framework_version": ">=99.0",
            }
        ),
        encoding="utf-8",
    )
    (folder / "__init__.py").write_text(
        "from waifu_types import BasePlugin\n"
        "class FuturePlugin(BasePlugin):\n"
        "    name = 'future_plug'\n"
        "    async def on_load(self, ctx):\n"
        "        pass\n",
        encoding="utf-8",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True, app=app)
        app.state.waifu = w
        include_routers(app, plugin_service=w.plugin_service)
        yield
        await w.stop()

    try:
        with TestClient(FastAPI(lifespan=lifespan)) as client:
            res = client.post("/plugins/", json={"plugin_name": "future_plug", "config": {}})
            assert res.status_code == 400
            assert ">=99.0" in res.json()["detail"]

            w = client.app.state.waifu

            # peewee 連線綁定執行緒，DB 操作須在事件迴圈執行緒上進行，stop() 才能關閉它
            async def restore_with_row() -> None:
                w._plugin_repo.create("future_plug", "future_plug", {})
                await w._restore_persistent_state()

            client.portal.call(restore_with_row)
            assert not w.plugin_manager.is_loaded("future_plug")

            (row,) = client.get("/plugins/").json()
            assert row["name"] == "future_plug"
            assert row["state"] == "error"
            assert ">=99.0" in row["error"]
            assert "future_plug" not in sys.modules
    finally:
        sys.modules.pop("future_plug", None)
