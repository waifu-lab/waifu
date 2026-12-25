import asyncio
import json
from uuid import UUID

import pytest
from fastapi import WebSocket
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import MoodConfig, NoMemoryConfig, OpenAITTSConfig, ProviderConfig, VoiceConfig, WaifuConfig
from waifu.gateway.adapters.websocket import WebSocketAdapter
from waifu.store import AppPaths
from waifu.waifu import Waifu

pytestmark = pytest.mark.offline


class FakeProvider(ProviderText):
    def __init__(self):
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self.block = False
        self.cancelled = 0
        self.calls = 0

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None):
        del messages, tools, system_prompt
        self.calls += 1
        content = "[emotion:happy]你好！再摸一下。"
        await on_chunk(content)
        if self.block:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return TurnResult(
            content=content, tool_calls=[], finish_reason="stop", usage={"input": 1, "output": 1, "total": 2}
        )


class FakeTTS:
    response_format = "mp3"
    fail = False

    async def synthesize(self, text):
        if self.fail:
            raise RuntimeError(text)
        return b"abc"


class Socket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.provider = FakeProvider()
        self.tts = FakeTTS()

    def send(self, **frame):
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    async def receive(self):
        frame = await asyncio.wait_for(self.outgoing.get(), 3)
        return json.loads(frame["text"])


@pytest.fixture
async def ws(tmp_dir, monkeypatch, request):
    socket = Socket()
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _config: socket.provider)
    monkeypatch.setattr(OpenAITTSConfig, "build", lambda _self: socket.tts)
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="test", model="test"),
        memory=NoMemoryConfig(),
        mood=MoodConfig(enabled=True),
        voice=VoiceConfig(tts=OpenAITTSConfig(api_key="test")) if request.param else None,
    )
    waifu = Waifu(config, paths=paths, localmode=True)
    adapter = WebSocketAdapter()
    waifu.mount(adapter)
    await waifu.gateway.start()
    connection = WebSocket(
        {"type": "websocket", "client": ("127.0.0.1", 1234)}, socket.incoming.get, socket.outgoing.put
    )
    socket.incoming.put_nowait({"type": "websocket.connect"})
    task = asyncio.create_task(adapter.handle(connection))
    assert (await socket.outgoing.get())["type"] == "websocket.accept"
    assert (await socket.receive())["type"] == "connected"
    yield socket
    socket.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
    await task
    await waifu.stop()


def _status(event, name="pet"):
    return {"type": "event", "event": event, "data": {"event": name}}


@pytest.mark.parametrize("ws", [True], indirect=True)
@pytest.mark.parametrize("segment", ["audio", "subtitle"])
async def test_pet_uses_segments_without_dialogue(ws, segment):
    ws.tts.fail = segment == "subtitle"
    ws.send(type="event", name="pet")
    assert await ws.receive() == _status("heartbeat_started")
    for text in ("你好！", "再摸一下。"):
        assert (await ws.receive())["event"] == "emotion"
        data = {"text": text, "dialogue_name": "Assistant"}
        if segment == "audio":
            data.update(audio="YWJj", format="mp3")
        assert await ws.receive() == {"type": "event", "event": segment, "data": data}
    assert await ws.receive() == _status("heartbeat_finished")


@pytest.mark.parametrize("ws", [False], indirect=True)
async def test_pet_without_tts_sends_full_dialogue(ws):
    ws.send(type="event", name="pet")
    assert await ws.receive() == _status("heartbeat_started")
    assert (await ws.receive())["event"] == "emotion"
    assert await ws.receive() == {
        "type": "event",
        "event": "dialogue",
        "data": {"name": "Assistant", "text": "你好！再摸一下。"},
    }
    assert await ws.receive() == _status("heartbeat_finished")


@pytest.mark.parametrize("ws", [True], indirect=True)
@pytest.mark.parametrize(
    ("name", "room", "chat"),
    [("pet", None, False), ("idle", "mood-room", False), ("idle", None, False), ("pet", "pet-room", True)],
)
async def test_stop_during_generation(ws, name, room, chat):
    ws.provider.block = True
    if chat:
        ws.send(type="chat", request_id="chat-id", content="hi")
        assert (await ws.receive())["type"] == "chunk"
    ws.send(type="event", name=name, conversation_id=room, data={"idle_seconds": 901})
    assert await ws.receive() == _status("heartbeat_started", name)
    assert (await ws.receive())["event"] == "emotion"
    assert (await ws.receive())["event"] == "audio"
    ws.send(type="event", name="pet")
    ws.send(type="stop")
    frames = [await ws.receive(), await ws.receive()]
    frames.remove(_status("heartbeat_finished", name))
    assert frames[0]["type"] == "stopped"
    if chat:
        assert frames[0]["request_id"] == "chat-id"
    else:
        assert UUID(frames[0]["request_id"]).version == 4
    assert ws.provider.cancelled == 1 + int(chat)

    ws.provider.block = False
    ws.send(type="event", name="pet")
    assert await ws.receive() == _status("heartbeat_started")
    for event in ("emotion", "audio", "emotion", "audio", "heartbeat_finished"):
        assert (await ws.receive())["event"] == event


@pytest.mark.parametrize("ws", [True], indirect=True)
async def test_stop_immediately_after_pet(ws):
    ws.send(type="event", name="pet")
    ws.send(type="stop")
    assert await ws.receive() == _status("heartbeat_started")
    frames = [await ws.receive(), await ws.receive()]
    frames.remove(_status("heartbeat_finished"))
    assert frames[0]["type"] == "stopped"
    assert UUID(frames[0]["request_id"]).version == 4
    assert ws.provider.calls == 0


@pytest.mark.parametrize("ws", [True], indirect=True)
@pytest.mark.parametrize("name", ["idle", "pet"])
async def test_stop_drops_mood_queued_behind_chat(ws, name):
    ws.provider.block = True
    ws.send(type="chat", request_id="chat-id", content="hi")
    assert (await ws.receive())["type"] == "chunk"
    ws.send(type="event", name=name, data={"idle_seconds": 901})
    assert await ws.receive() == _status("heartbeat_started", name)
    ws.send(type="stop")
    frames = [await ws.receive(), await ws.receive()]
    assert _status("heartbeat_finished", name) in frames
    assert {"type": "stopped", "request_id": "chat-id"} in frames
    assert ws.provider.cancelled == 1
    assert ws.provider.calls == 1
