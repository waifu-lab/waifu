"""連續多輪實際送給供應商的 HTTP 請求必須是逐字前綴，快取才能命中。"""

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta

import httpx
import pytest
from conftest import make_request
from hai.tool import Tool

from waifu.config import ContextConfig, FileMemoryConfig, MoodConfig, ProviderConfig, WaifuConfig
from waifu.store import AppPaths
from waifu.store.models import Database, Message
from waifu.waifu import Waifu
from waifu_types import (
    Attachment,
    BaseHook,
    ConversationMode,
    Feature,
    RequestMeta,
    Sender,
)

pytestmark = pytest.mark.offline

CID = "chat"
PNG = b"\x89PNG fake"
CARD = {
    "name": "Sky",
    "description": "{{char}} likes {{random:tea,coffee,milk,juice}} and {{pick:red,blue,green,gold}} {{roll:d1000}}.",
    "first_mes": "Hi, I wear {{pick:red,blue,green,gold}}.",
    "post_history_instructions": "PHI stay in character",
    "extensions": {"depth_prompt": {"prompt": "DEPTH-PROMPT", "depth": 4, "role": "system"}},
    "character_book": {
        "entries": [
            {"keys": ["castle"], "content": "LORE-CASTLE", "enabled": True, "insertion_order": 1},
            {
                "keys": ["castle"],
                "content": "LORE-AT-DEPTH",
                "enabled": True,
                "insertion_order": 2,
                "extensions": {"position": 4, "depth": 2, "role": 0},
            },
        ]
    },
}


class FakeApi:
    """攔截 hai 的 HTTP 請求；依序回覆 script，用完後回 "reply"。"""

    def __init__(self, monkeypatch) -> None:
        self.bodies: list[dict] = []
        self.script: list = []
        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            "hai.providers.providers.AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(self._handle), **kw),
        )

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if not body["stream"]:  # utility：標題與摘要
            return httpx.Response(200, json={"choices": [{"message": {"content": "SUMMARY"}, "finish_reason": "stop"}]})
        self.bodies.append(body)
        reply = self.script.pop(0) if self.script else "reply"
        if callable(reply):
            reply = await reply()
        if isinstance(reply, httpx.Response):
            return reply
        delta = {"content": reply} if isinstance(reply, str) else {"tool_calls": [reply]}
        finish = "stop" if isinstance(reply, str) else "tool_calls"
        chunk = {"choices": [{"delta": delta, "finish_reason": finish}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")


def tool_call(name: str, arguments: str) -> dict:
    return {"index": 0, "id": "c1", "function": {"name": name, "arguments": arguments}}


@pytest.fixture()
def api(monkeypatch):
    return FakeApi(monkeypatch)


@pytest.fixture()
def clock(monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 3, 1, 9, 0)

        @classmethod
        def now(cls, tz=None):
            return cls.current if tz is None else cls.current.astimezone(tz)

    monkeypatch.setattr("waifu.agent.context.datetime", Clock)
    return Clock


@pytest.fixture()
def start(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()

    def _start(*, card=None, **config) -> Waifu:
        if card is not None:
            folder = paths.characters_dir / card["name"]
            folder.mkdir(parents=True, exist_ok=True)
            data = {"spec": "chara_card_v3", "spec_version": "3.0", "data": card}
            (folder / "card.json").write_text(json.dumps(data), encoding="utf-8")
            config["character"] = card["name"]
        w = Waifu(
            WaifuConfig(
                provider=ProviderConfig(
                    provider="openai_compatible", api_key="k", model="m", base_url="http://llm/chat/completions"
                ),
                memory=FileMemoryConfig(),
                **config,
            ),
            paths=paths,
            localmode=True,
        )

        async def echo(text: str) -> str:
            return f"echo {text}"

        params = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
        w.plugin_registry.add_tool(Tool(name="echo", description="echo", parameters=params, func=echo))
        return w

    return _start


async def send(w: Waifu, text: str, *, attachments=(), **metadata):
    request = make_request(text, conversation_id=CID)
    request.attachments = list(attachments)
    request.metadata.update({RequestMeta.SKIP_AUTO_TITLE: True, **metadata})
    return await w.dispatch(request)


def remember(w: Waifu, fact: str) -> None:
    path = w.paths.memory_dir / "_users" / "owner.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"## 記住的事\n{fact}\n", encoding="utf-8")


def assert_prefix(previous: dict, following: dict) -> None:
    assert json.dumps(following["messages"][0]) == json.dumps(previous["messages"][0])  # system
    assert json.dumps(following["tools"]) == json.dumps(previous["tools"])
    count = len(previous["messages"])
    assert len(following["messages"]) > count
    assert json.dumps(following["messages"][:count]) == json.dumps(previous["messages"])


def latest_text(body: dict) -> list[str]:
    """最新使用者訊息的文字段落：[背景資料, 使用者原話]。"""
    message = [m for m in body["messages"] if m["role"] == "user"][-1]
    return [p["text"] for p in message["content"] if p["type"] == "text"]


@pytest.mark.parametrize("restart", [False, True])
async def test_requests_stay_prefixes_while_everything_around_changes(api, clock, start, restart):
    config = {"card": CARD, "mood": MoodConfig(enabled=True)}
    w = start(**config)
    remember(w, "FACT-ONE")
    image = Attachment(filename="a.png", content_type="image/png", data=PNG)
    await send(w, "look at the castle", attachments=[image])

    remember(w, "FACT-TWO")
    clock.current += timedelta(hours=3)
    w.mood_tracker.on_idle(CID, idle_seconds=9999)
    w.plan_store.save(CID, [{"content": "STEP", "status": "pending"}])
    if restart:
        await w.stop()
        w = start(**config)
    api.script = [tool_call("echo", '{"text":"嗨"}'), "done"]
    await send(w, "second")

    remember(w, "FACT-THREE")
    clock.current += timedelta(days=1)
    w.plan_store.save(CID, [{"content": "STEP", "status": "completed"}])
    if restart:
        await w.stop()
        w = start(**config)
    await send(w, "third")
    await w.stop()

    first, second, second_loop, third = api.bodies
    assert_prefix(first, second)
    assert_prefix(second, second_loop)
    assert_prefix(second_loop, third)

    system = first["messages"][0]["content"]
    for changing in ("FACT", "2026-03", "STEP", "LORE", "PHI", "DEPTH-PROMPT"):
        assert changing not in system
    background, said = latest_text(first)
    assert said == "look at the castle"
    assert "2026-03-01 09:00" in background and "FACT-ONE" in background
    assert "LORE-CASTLE" in background and "LORE-AT-DEPTH" in background and "DEPTH-PROMPT" in background
    assert background.removesuffix("\n</background>").endswith("PHI stay in character")  # 歷史之後、最靠近使用者訊息
    background, said = latest_text(second)
    assert said == "second"
    assert "2026-03-01 12:00" in background and "FACT-TWO" in background and "STEP" in background
    assert "FACT-ONE" not in background and "LORE-CASTLE" in background  # castle 仍在世界書掃描範圍內
    background, said = latest_text(third)
    assert "2026-03-02 12:00" in background and "FACT-THREE" in background and "STEP" not in background


async def test_background_never_leaves_the_provider_request(api, start):
    seen: list = []

    class Spy(BaseHook):
        name = "spy"

        async def post(self, ctx):
            seen.append(ctx)
            return ctx

    w = start()
    w.use(Spy())
    remember(w, "FACT-ONE")
    request = make_request("hello", conversation_id=CID)
    titles: list = []

    async def generate_title(user, assistant):
        titles.append((user, assistant))
        return "title"

    w._auto_title._utility_ai.generate_title = generate_title
    await w.dispatch(request)
    await w._auto_title.wait_idle()
    await send(w, "again")
    assert "FACT-ONE" in latest_text(api.bodies[-1])[0]

    store = w.conversation_store
    exported = store.export_markdown(CID, w.paths.data_dir / "out.md").read_text(encoding="utf-8")
    synced = "".join(p.read_text(encoding="utf-8") for p in w.paths.conversations_dir.glob("*.md"))
    summary_inputs: list = []

    async def complete_strict(text, **_):
        summary_inputs.append(text)
        return "SUMMARY"

    w.compactor._utility_ai.complete_strict = complete_strict
    history = w.gateway.session_manager.get(CID).history
    messages = [m.model_dump() for m in history] + [repr(m) for m in history]
    await w.compactor.compact(CID, keep=1)
    places = [
        store.get_messages_as_dicts(CID),
        [m.model_dump() for m in w._plugin_manager._store.get_messages(CID)],
        exported,
        synced,
        summary_inputs,
        titles,
        messages,
        [ctx.request.content for ctx in seen],
    ]
    await w.stop()
    assert titles and summary_inputs and synced
    for place in places:
        text = json.dumps(place, ensure_ascii=False, default=str)
        assert "hello" in text or "again" in text
        assert "FACT-ONE" not in text and "background" not in text and "Current time" not in text


async def test_group_speakers_replay_verbatim_after_restart_without_personal_memory(api, start):
    async def say(w, name, text):
        request = make_request(text, conversation_id=CID, source="discord")
        request.mode = ConversationMode.group
        request.sender = Sender(user_id=name, display_name=name)
        request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.gateway.dispatch_and_wait(request)

    w = start()
    remember(w, "FACT-ONE")
    await say(w, "Alice", "one")
    await say(w, "Bob", "two")
    await w.stop()
    w = start()
    await say(w, "Alice", "three")
    parts = [m["parts"][0]["text"] for m in w.conversation_store.get_messages_as_dicts(CID) if m["role"] == "user"]
    await w.stop()
    assert parts == ["one", "two", "three"]
    assert_prefix(api.bodies[0], api.bodies[1])
    assert_prefix(api.bodies[1], api.bodies[2])
    assert [latest_text(b)[1] for b in api.bodies] == ["[Alice]: one", "[Bob]: two", "[Alice]: three"]
    assert "FACT-ONE" not in json.dumps(api.bodies)


@pytest.mark.parametrize("restart", [False, True])
async def test_world_does_not_replay_one_visitors_memory_to_another(api, start, restart):
    async def say(w, name):
        request = make_request(f"from {name}", conversation_id=CID, source="vrchat", user_id=name)
        request.mode = ConversationMode.world
        request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.gateway.dispatch_and_wait(request)

    w = start()
    users = w.paths.memory_dir / "_users"
    users.mkdir(parents=True, exist_ok=True)
    (users / "vrchat_alice.md").write_text("## 記住的事\nALICE-SECRET\n", encoding="utf-8")
    await say(w, "alice")
    if restart:
        await w.stop()
        w = start()
    await say(w, "bob")
    await w.stop()
    assert "ALICE-SECRET" in json.dumps(api.bodies[0])
    assert "ALICE-SECRET" not in json.dumps(api.bodies[1])
    assert "from alice" in json.dumps(api.bodies[1])


@pytest.mark.parametrize("failure", ["error", "interrupt"])
@pytest.mark.parametrize("restart", [False, True])
async def test_failed_turn_replays_what_was_sent(api, clock, start, failure, restart):
    w = start()
    if failure == "error":
        api.script = [httpx.Response(400, json={"error": "bad"})]
        await send(w, "lost?")
    else:
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        api.script = [hang]
        task = asyncio.create_task(send(w, "lost?"))
        await started.wait()
        await w.gateway.interrupt(CID)
        with pytest.raises((asyncio.CancelledError, Exception)):
            await task
    clock.current += timedelta(hours=1)
    if restart:
        await w.stop()
        w = start()
    await send(w, "next")
    await w.stop()
    assert_prefix(api.bodies[0], api.bodies[-1])


async def test_overflow_retry_replays_the_request_that_succeeded(api, clock, start):
    w = start()
    for text in ("one", "two", "three", "four"):
        await send(w, text)

    async def overflow():
        clock.current += timedelta(minutes=5)
        return httpx.Response(400, json={"error": "context_length_exceeded"})

    api.script = [overflow]
    await send(w, "five")
    await w.stop()
    w = start()
    await send(w, "six")
    await w.stop()
    assert "2026-03-01 09:05" in latest_text(api.bodies[-2])[0]
    assert_prefix(api.bodies[-2], api.bodies[-1])


@pytest.mark.parametrize("source", ["heartbeat", "cron"])
async def test_system_trigger_reuses_the_prefix_and_leaves_no_trace(api, clock, start, source):
    w = start()
    await send(w, "one")
    clock.current += timedelta(hours=1)
    request = make_request("INTERNAL", conversation_id=CID, source=source)
    request.features = {Feature.LIVE2D} if source == "heartbeat" else set()
    before = make_request("two", conversation_id=CID)
    before.features = set(request.features)
    before.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
    request.metadata.update({RequestMeta.SYSTEM_TRIGGER: True, RequestMeta.SKIP_AUTO_TITLE: True})
    await w.dispatch(before)
    await w.dispatch(request)
    after = before.model_copy(update={"request_id": "after", "content": "three"})
    await w.dispatch(after)
    rows = [(m.role, m.background) for m in Message.select()]
    await w.stop()

    _, two, trigger, three = api.bodies
    assert_prefix(two, trigger)
    background, said = latest_text(trigger)
    assert said == "INTERNAL" and "2026-03-01 10:00" in background
    assert json.dumps(two["messages"]) == json.dumps(three["messages"][: len(two["messages"])])
    assert "INTERNAL" not in json.dumps(three)
    assert [role for role, background in rows if background] == ["user"] * 3


async def test_requests_stay_prefixes_between_compactions(api, start):
    context = ContextConfig(max_history_messages=6, compact_keep_messages=2)
    w = start(context=context)
    for i in range(5):
        await send(w, f"m{i}")
    await w.stop()
    broken = 0
    for previous, following in zip(api.bodies, api.bodies[1:], strict=False):
        assert previous["messages"][0] == following["messages"][0]
        if following["messages"][: len(previous["messages"])] != previous["messages"]:
            broken += 1
            assert "[先前對話摘要]" in json.dumps(following["messages"][1], ensure_ascii=False)
    assert broken == 1


async def test_tool_order_survives_reconnect(api, start):
    w = start()
    await send(w, "one")
    tool = w.plugin_registry.get_tool("skill")  # 最早註冊的工具，重新加入後會排到最後
    w.plugin_registry.remove_tool("skill")
    w.plugin_registry.add_tool(tool)
    await send(w, "two")
    await w.stop()
    assert len(api.bodies[0]["tools"]) > 1
    assert_prefix(*api.bodies)


async def test_custom_template_with_changing_fields_keeps_system_fixed(api, clock, start):
    w = start(context=ContextConfig(system_prompt_template="Now {now} {UTC} for {display_name} in {config_dir}"))
    await send(w, "one")
    clock.current += timedelta(hours=1)
    await send(w, "two")
    config_dir = str(w.paths.config_dir)
    await w.stop()
    assert_prefix(*api.bodies)
    system = api.bodies[0]["messages"][0]["content"]
    assert "2026-03" not in system and config_dir in system


async def test_plugin_runtime_layer_goes_to_background_and_other_layers_stay(api, start):
    class Plugin(BaseHook):
        name = "plugin"
        turn = 0

        def contribute_prompt(self, ctx, layers):  # noqa: ARG002
            self.turn += 1
            layers.user_custom.append("PLUGIN-FIXED")
            layers.runtime.append(f"PLUGIN-TURN-{self.turn}")

    w = start()
    w.use(Plugin())
    await send(w, "one")
    await send(w, "two")
    await w.stop()
    assert_prefix(*api.bodies)
    assert "PLUGIN-FIXED" in api.bodies[0]["messages"][0]["content"]
    assert "PLUGIN-TURN-2" in latest_text(api.bodies[1])[0]


async def test_old_database_upgrades_and_old_messages_replay_as_before(api, start, tmp_dir):
    db_path = tmp_dir / "config" / "waifu.db"
    w = start()
    assert w.paths.db_file == db_path
    await send(w, "old message")
    await w.stop()
    con = sqlite3.connect(db_path)
    con.execute("ALTER TABLE messages DROP COLUMN background")
    con.execute("ALTER TABLE messages DROP COLUMN speaker")
    con.commit()
    con.close()

    w = start()
    await send(w, "new message")
    await w.stop()
    old, _, new = api.bodies[1]["messages"][1:]
    assert old["content"] == [{"type": "text", "text": "old message"}]
    assert [p["text"] for p in new["content"]][1:] == ["new message"]
    db = Database(db_path)
    db.init()  # 再次初始化不會重複升級
    db.close()
