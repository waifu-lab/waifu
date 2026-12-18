import json
import sys
from unittest.mock import Mock

import pytest
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import PluginMemoryConfig
from waifu.hook import HookRegistry
from waifu.plugin import PluginManager, PluginRegistry
from waifu.plugin.deps import PluginDependencyInstaller
from waifu.plugin.loader import PluginIncompatibleError, PluginLoader
from waifu.plugin.memory import PluginMemoryStore
from waifu.service.registry import ServiceRegistry
from waifu_types import AssistantMessage, BaseMessage, BasePlugin, PluginContext


class FakeProvider(ProviderText):
    def __init__(self, reply: str) -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._reply = reply
        self.calls: list[dict] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        self.calls.append({"messages": messages, "tools": tools, "system_prompt": system_prompt, "on_chunk": on_chunk})
        return TurnResult(
            content=self._reply,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 1, "output": 1, "total": 2},
        )


class DictMemoryStore:
    def __init__(self, options: dict) -> None:
        self.options = options
        self.data: dict[str, list[BaseMessage]] = {}

    async def load(self, key: str) -> list[BaseMessage]:
        return list(self.data.get(key, []))

    async def save(self, key: str, messages: list[BaseMessage]) -> None:
        self.data[key] = list(messages)


@pytest.mark.unit
async def test_plugin_memory_store_proxies_and_errors_when_unregistered(tmp_dir):
    cfg = PluginMemoryConfig(name="custom_mem", options={"prefix": "P:"})
    registry = PluginRegistry()
    store = cfg.build(memory_dir=tmp_dir, plugins=registry)
    assert isinstance(store, PluginMemoryStore)

    with pytest.raises(LookupError, match="custom_mem"):
        await store.load("room:1")
    with pytest.raises(LookupError, match="custom_mem"):
        await store.save("room:1", [])

    created: list[DictMemoryStore] = []

    def factory(options: dict) -> DictMemoryStore:
        instance = DictMemoryStore(options)
        created.append(instance)
        return instance

    registry.add_memory_backend("custom_mem", factory)
    await store.save("room:1", [AssistantMessage(content="hello")])
    loaded = await store.load("room:1")
    assert [m.content for m in loaded] == ["hello"]
    assert len(created) == 1
    assert created[0].options == {"prefix": "P:"}

    registry.remove_memory_backend("custom_mem", factory)
    with pytest.raises(LookupError, match="custom_mem"):
        await store.load("room:1")


@pytest.mark.unit
async def test_plugin_context_call_llm_uses_utility_provider():
    provider = FakeProvider("  summarized  ")
    conv_store = Mock()
    pm = PluginManager(
        hook_registry=HookRegistry(),
        plugin_registry=PluginRegistry(),
        store=conv_store,
        sessions=Mock(),
        gateway=Mock(),
        services=ServiceRegistry(),
        utility_provider=provider,
    )
    captured: list[str] = []

    class LLMCallerPlugin(BasePlugin):
        name = "llm_caller"

        async def on_load(self, ctx: PluginContext) -> None:
            captured.append(await ctx.call_llm("hello world", system_prompt="be brief"))

    await pm.load(LLMCallerPlugin())
    assert captured == ["summarized"]
    assert provider.calls == [
        {
            "messages": [{"role": "user", "content": "hello world"}],
            "tools": None,
            "system_prompt": "be brief",
            "on_chunk": None,
        }
    ]
    conv_store.assert_not_called()


@pytest.mark.unit
def test_plugin_loader_framework_version_check(tmp_dir):
    for folder_name, spec in (("ok_plug", ">=0.2,<0.3"), ("bad_plug", ">=0.3")):
        folder = tmp_dir / folder_name
        folder.mkdir()
        (folder / "metadata.json").write_text(
            json.dumps(
                {
                    "name": folder_name,
                    "version": "1.0.0",
                    "entry": f"{folder_name}.Plug",
                    "framework_version": spec,
                }
            ),
            encoding="utf-8",
        )
        (folder / "__init__.py").write_text(
            "from waifu_types import BasePlugin\n"
            f"class Plug(BasePlugin):\n"
            f"    name = '{folder_name}'\n"
            "    async def on_load(self, ctx):\n"
            "        pass\n",
            encoding="utf-8",
        )

    loader = PluginLoader(tmp_dir, PluginDependencyInstaller(constraints={}), framework_version="0.2.5")
    try:
        assert loader.check_compatibility(loader.read_meta("ok_plug")) is None
        plugin = loader.resolve("ok_plug")
        assert plugin.name == "ok_plug"

        reason = loader.check_compatibility(loader.read_meta("bad_plug"))
        assert reason is not None
        assert "bad_plug" in reason and ">=0.3" in reason and "0.2.5" in reason
        with pytest.raises(PluginIncompatibleError, match=">=0.3"):
            loader.resolve("bad_plug")
        assert "bad_plug" not in sys.modules
    finally:
        sys.modules.pop("ok_plug", None)
        sys.modules.pop("bad_plug", None)
