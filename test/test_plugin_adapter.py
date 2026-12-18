import pytest

from waifu.config import NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.gateway import GroupBatcher
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import BaseGatewayAdapter, BasePlugin, GatewayProtocol, PluginContext, ServiceProvider

pytestmark = pytest.mark.offline


async def test_plugin_adapter_lifecycle(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
    )

    class FakeAdapter(BaseGatewayAdapter):
        name = "fake_plugin_adapter"

        def __init__(self) -> None:
            self.events: list[str] = []
            self.services: ServiceProvider | None = None
            self.core: GatewayProtocol | None = None

        def on_mount(self, services: ServiceProvider) -> None:
            self.events.append("on_mount")
            self.services = services

        async def start(self, core: GatewayProtocol) -> None:
            self.events.append("start")
            self.core = core

        async def stop(self) -> None:
            self.events.append("stop")

    adapter = FakeAdapter()

    class AdapterPlugin(BasePlugin):
        name = "adapter_demo"

        async def on_load(self, ctx: PluginContext) -> None:
            await ctx.register_adapter(adapter)

    w = Waifu(config, paths=paths)
    await w.start()
    try:
        await w.plugin(AdapterPlugin())
        assert adapter.events == ["on_mount", "start"]
        assert adapter.services is w.services
        assert adapter.services.get(GroupBatcher) is w.group_batcher
        assert adapter.core is w.gateway
        assert adapter in w.gateway.adapters

        await w.plugin_manager.disable("adapter_demo")
        assert adapter.events == ["on_mount", "start", "stop"]
        assert adapter not in w.gateway.adapters

        await w.plugin_manager.enable("adapter_demo")
        assert adapter.events == ["on_mount", "start", "stop", "start"]
        assert adapter in w.gateway.adapters

        await w.plugin_manager.unload("adapter_demo")
        assert adapter.events == ["on_mount", "start", "stop", "start", "stop"]
        assert adapter not in w.gateway.adapters
    finally:
        await w.stop()
