import json
import sqlite3
from contextlib import asynccontextmanager
from random import Random
from unittest.mock import Mock

import pytest
from conftest import make_request
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import ContextConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.store import AppPaths, ConversationStore, Database
from waifu.waifu import Waifu
from waifu_types import RequestMeta

pytestmark = pytest.mark.offline


def test_existing_database_adds_lore_table_without_replacing_conversations(tmp_dir):
    path = tmp_dir / "existing.db"
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY, title TEXT, title_status TEXT, created_at DATETIME, updated_at DATETIME
            );
            INSERT INTO conversations VALUES ('old', 'Existing chat', 'set', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
        """)
    connection.close()
    database = Database(path)
    database.init()
    try:
        store = ConversationStore()
        assert store.get("old").title == "Existing chat"
        state = store.lore_state("old", "Sky")
        state.effects["key"] = (2, 4)
        store.save_lore_state("old", "Sky", state)
        assert store.lore_state("old", "Sky").effects == {"key": (2, 4)}
        assert store.lore_state("old", "Moon").effects == {}
    finally:
        database.close()


class RecordingProvider(ProviderText):
    def __init__(self):
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self.calls = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None):
        del tools, on_chunk
        self.calls.append((system_prompt, messages))
        return TurnResult(
            content="reply", tool_calls=[], finish_reason="stop", usage={"input": 10, "output": 5, "total": 15}
        )


@pytest.fixture
def runtime(tmp_dir, monkeypatch):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    provider = RecordingProvider()
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)
    monkeypatch.setattr("waifu.waifu._build_utility_provider", lambda _cfg: RecordingProvider())

    @asynccontextmanager
    async def start(card, *, rng=None, context=None):
        folder = paths.characters_dir / "World"
        folder.mkdir(exist_ok=True)
        data = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "World", **card}}
        (folder / "card.json").write_text(json.dumps(data), encoding="utf-8")
        config = WaifuConfig(
            provider=ProviderConfig(provider="openai", api_key="test", model="test"),
            memory=NoMemoryConfig(),
            character="World",
            context=context or ContextConfig(),
        )
        w = Waifu(config, paths=paths, localmode=True, rng=rng)
        try:
            yield w, provider.calls
        finally:
            await w.stop()

    return start


async def _send(w, text, *, cid="chat", greeting=None):
    request = make_request(text, conversation_id=cid)
    request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
    if greeting is not None:
        request.metadata[RequestMeta.GREETING] = greeting
    await w.dispatch(request)


def _entry(text, position=1, order=100, **ext):
    return {"content": text, "constant": True, "insertion_order": order, "extensions": {"position": position, **ext}}


def _visible(messages):
    return [(m["role"], m["content"][0]["text"] if m["role"] == "user" else m["content"]) for m in messages]


async def test_character_edit_and_export_preserve_wire_fields(runtime):
    async with runtime({}) as (w, _calls):
        service = w.character_service
        entry = _entry("@@activate\nold", 0, useProbability=False, selectiveLogic=3, custom="kept")
        entry["position"] = "before_char"
        detail = service.create_from_card(
            {
                "name": "Atlas",
                "nickname": "Map",
                "character_book": {"entries": [entry]},
                "extensions": {"depth_prompt": {"prompt": "old", "role": "user"}},
            }
        )
        data = service.get_detail(detail["id"])["card"]
        data["character_book"]["entries"][0]["content"] = "@@activate\nnew"
        data["extensions"]["depth_prompt"]["depth"] = 0
        service.update_from_card(detail["id"], data)
        payload, _, _ = service.export_card(detail["id"], "json")
        exported = json.loads(payload)["data"]
        assert exported["nickname"] == "Map"
        assert exported["extensions"]["depth_prompt"] == {"prompt": "old", "role": "user", "depth": 0}
        saved = exported["character_book"]["entries"][0]
        assert saved["position"] == "before_char"
        assert saved["content"] == "@@activate\nnew"
        assert saved["extensions"] == entry["extensions"]
        assert "decorators" not in saved


async def test_injections_only_reach_provider_after_windowing(runtime):
    rng = Mock(spec=Random)
    rng.choice.side_effect = ["red", "blue"]
    pick = "{{pick:red,blue}}"
    card = {
        "nickname": "Sky",
        "first_mes": "hello " + pick,
        "description": "DEFINITION " + pick,
        "system_prompt": "HOST " + pick,
        "post_history_instructions": "{{original}}PHI " + pick,
        "extensions": {"depth_prompt": {"prompt": "CARD <bot> " + pick, "depth": 0, "role": "assistant"}},
        "character_book": {
            "entries": [
                _entry("AFTER6", 6, 20),
                _entry("BEFORE5", 5, 10),
                _entry("BEFORE0", 0, 20),
                _entry("AFTER1", 1, 10),
                _entry("SKIP2", 2),
                _entry("SKIP3", 3),
                _entry("SKIP7", 7),
                _entry("B " + pick, 4, 20, depth=1, role=1),
                _entry("@@depth 1\n@@role system\nA " + pick, 1, 10),
                _entry("DEEP", 4, depth=9, role=2),
            ]
        },
    }
    context = ContextConfig(history_strategy="sliding", max_history_messages=3)
    async with runtime(card, rng=rng, context=context) as (w, calls):
        await _send(w, "one")
        await _send(w, "two")
        for (prompt, _), color in zip(calls, ("red", "blue"), strict=True):
            assert f"HOST {color}\n\n## Sky\nDEFINITION {color}" in prompt
            order = [f"DEFINITION {color}", "## Current Context", "BEFORE5", "BEFORE0", "AFTER1", "AFTER6"]
            assert [prompt.index(s) for s in order] == sorted(prompt.index(s) for s in order)
            assert "SKIP" not in prompt and "DEEP" not in prompt
            assert prompt.endswith(f"PHI {color}")
        assert _visible(calls[0][1]) == [
            ("assistant", "DEEP"),
            ("assistant", "hello red"),
            ("system", "A red"),
            ("user", "B red"),
            ("user", "one"),
            ("assistant", "CARD Sky red"),
        ]
        assert _visible(calls[1][1]) == [
            ("assistant", "DEEP"),
            ("user", "one"),
            ("assistant", "reply"),
            ("system", "A blue"),
            ("user", "B blue"),
            ("user", "two"),
            ("assistant", "CARD Sky blue"),
        ]
        assert rng.choice.call_count == 2
        expected = [
            ("assistant", "hello red"),
            ("user", "one"),
            ("assistant", "reply"),
            ("user", "two"),
            ("assistant", "reply"),
        ]
        assert _visible(w.conversation_store.get_llm_messages("chat", limit=0)) == expected
        assert _visible([m.model_dump() for m in w.gateway.session_manager.get("chat").history]) == expected


async def test_delay_greeting_and_assistant_counts_survive_compaction_and_reset(runtime):
    card = {
        "first_mes": "hello",
        "alternate_greetings": ["welcome"],
        "character_book": {
            "entries": [
                _entry("DELAYED", delay=6),
                _entry("@@activate_only_after 3\nTHREE"),
                _entry("@@is_greeting 1\nALTERNATE"),
            ]
        },
    }
    context = ContextConfig(history_strategy="summary", max_history_messages=4, compact_keep_messages=1)
    async with runtime(card, context=context) as (w, calls):
        await _send(w, "one", greeting=1)
        await _send(w, "two")
        await _send(w, "three")
        assert all("DELAYED" not in p and "THREE" not in p for p, _ in calls[:2])
        assert "DELAYED" in calls[2][0] and "THREE" in calls[2][0]
        assert all("ALTERNATE" in p for p, _ in calls)
        assert _visible(calls[2][1])[0][1].startswith("[先前對話摘要]")
        store = w.conversation_store
        store.add_llm_message("chat", {"role": "tool", "content": "result", "tool_call_id": "t"})
        state = store.lore_state("chat", "World")
        assert (state.message_count, state.assistant_count) == (7, 4)
        await _send(w, "/new")
        await _send(w, "again")
        assert all(s not in calls[-1][0] for s in ("DELAYED", "THREE", "ALTERNATE"))
        state = store.lore_state("chat", "World")
        assert (state.message_count, state.assistant_count, state.greeting) == (3, 2, 0)


async def test_timers_and_greeting_persist_across_restarts_and_reset(runtime):
    rain = {
        "id": 0,
        "keys": ["rain"],
        "content": "STORM",
        "extensions": {"scan_depth": 0, "sticky": 2, "cooldown": 2, "probability": 50},
    }
    card = {
        "first_mes": "hello",
        "alternate_greetings": ["welcome"],
        "character_book": {"entries": [rain, _entry("@@is_greeting 1\nALTERNATE")]},
    }
    rng = Mock(spec=Random)
    rng.random.side_effect = [0.1, 0.2]
    async with runtime(card, rng=rng) as (w, calls):
        await _send(w, "rain", greeting=1)
        assert "STORM" in calls[-1][0]
    card["character_book"]["entries"].reverse()
    async with runtime(card, rng=rng) as (w, calls):
        await _send(w, "dry")
        assert "STORM" in calls[-1][0] and "ALTERNATE" in calls[-1][0]
        await _send(w, "dry", cid="different")
        assert "STORM" not in calls[-1][0] and "ALTERNATE" not in calls[-1][0]
    async with runtime(card, rng=rng) as (w, calls):
        await _send(w, "rain")
        assert "STORM" not in calls[-1][0]
        rng.random.assert_called_once()
        await _send(w, "rain")
        assert "STORM" in calls[-1][0]
        assert rng.random.call_count == 2
        await _send(w, "/new")
        await _send(w, "dry")
        assert "STORM" not in calls[-1][0] and "ALTERNATE" not in calls[-1][0]
