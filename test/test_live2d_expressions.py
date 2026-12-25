import asyncio
import base64
import json

import pytest
from fastapi import WebSocket
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.gateway.adapters.websocket import WebSocketAdapter
from waifu.hook.builtin import EmotionHook
from waifu.store import AppPaths
from waifu.waifu import Waifu


class _CaptureProvider(ProviderText):
    def __init__(self, reply: str = "[emotion:F01_Smile]你好！") -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self.reply = reply
        self.system_prompts: list[str] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None):
        del messages, tools
        self.system_prompts.append(system_prompt or "")
        if on_chunk is not None:
            await on_chunk(self.reply)
        return TurnResult(
            content=self.reply,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 1, "output": 1, "total": 2},
        )


class _FakeVoiceService:
    has_stt = True

    def __init__(self, transcript: str = "語音你好") -> None:
        self.transcript = transcript

    async def transcribe(self, audio_bytes: bytes, format: str = "webm") -> str:
        del audio_bytes, format
        return self.transcript


class _Socket:
    def __init__(self, provider: _CaptureProvider) -> None:
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.outgoing: asyncio.Queue = asyncio.Queue()
        self.provider = provider

    def send(self, **frame) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    async def receive(self) -> dict:
        frame = await asyncio.wait_for(self.outgoing.get(), 3)
        return json.loads(frame["text"])

    async def receive_until_done(self) -> list[dict]:
        frames: list[dict] = []
        while True:
            frame = await self.receive()
            frames.append(frame)
            if frame.get("type") == "done":
                return frames


@pytest.fixture
async def ws_client(tmp_path, monkeypatch):
    provider = _CaptureProvider()
    socket = _Socket(provider)
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _config: provider)

    paths = AppPaths(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="test", model="test"),
        memory=NoMemoryConfig(),
    )
    waifu = Waifu(config, paths=paths, localmode=True)
    adapter = WebSocketAdapter(voice_service=_FakeVoiceService())  # type: ignore[arg-type]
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


@pytest.mark.offline
async def test_ws_chat_with_conversation_id_passes_live2d_expressions_to_prompt(ws_client):
    ws_client.send(type="live2dsync", expressions=["F01_Smile", "F02_Blush"])
    ack = await ws_client.receive()
    assert ack == {"type": "live2dsync_ack", "count": 2}

    ws_client.send(
        type="chat",
        conversation_id="conv-selected-1",
        request_id="req-1",
        content="哈囉",
        live2d=True,
    )
    frames = await ws_client.receive_until_done()

    prompt = ws_client.provider.system_prompts[-1]
    assert "F01_Smile, F02_Blush" in prompt
    assert "angry, happy" not in prompt
    emotion_events = [f["data"]["emotion"] for f in frames if f.get("type") == "event" and f.get("event") == "emotion"]
    assert emotion_events == ["F01_Smile"]


@pytest.mark.offline
async def test_ws_existing_conversation_and_model_switch_updates_expressions(ws_client):
    ws_client.send(type="live2dsync", expressions=["F01_Smile", "F02_Blush"])
    assert (await ws_client.receive())["type"] == "live2dsync_ack"

    ws_client.send(type="chat", conversation_id="conv-shared", content="第一句", live2d=True)
    await ws_client.receive_until_done()
    assert "F01_Smile, F02_Blush" in ws_client.provider.system_prompts[-1]

    # Switch Live2D model on the same connection, then continue the existing conversation
    ws_client.provider.reply = "[emotion:Exp_Wink]換造型了！"
    ws_client.send(type="live2dsync", expressions=["Exp_Wink", "Exp_Cry"])
    assert (await ws_client.receive())["type"] == "live2dsync_ack"

    ws_client.send(type="chat", conversation_id="conv-shared", content="第二句", live2d=True)
    frames = await ws_client.receive_until_done()

    prompt = ws_client.provider.system_prompts[-1]
    assert "Exp_Wink, Exp_Cry" in prompt
    assert "F01_Smile" not in prompt
    emotion_events = [f["data"]["emotion"] for f in frames if f.get("type") == "event" and f.get("event") == "emotion"]
    assert emotion_events == ["Exp_Wink"]


@pytest.mark.offline
async def test_ws_voice_with_conversation_id_passes_live2d_expressions_to_prompt(ws_client):
    ws_client.send(type="live2dsync", expressions=["F01_Smile", "F02_Blush"])
    assert (await ws_client.receive())["type"] == "live2dsync_ack"

    ws_client.send(
        type="voice",
        conversation_id="conv-voice-1",
        request_id="req-voice",
        audio=base64.b64encode(b"fake-audio").decode("ascii"),
        format="webm",
        live2d=True,
    )
    transcript = await ws_client.receive()
    assert transcript == {"type": "transcript", "request_id": "req-voice", "content": "語音你好"}
    frames = await ws_client.receive_until_done()

    prompt = ws_client.provider.system_prompts[-1]
    assert "F01_Smile, F02_Blush" in prompt
    assert "angry, happy" not in prompt
    emotion_events = [f["data"]["emotion"] for f in frames if f.get("type") == "event" and f.get("event") == "emotion"]
    assert emotion_events == ["F01_Smile"]


@pytest.mark.unit
def test_emotion_hook_matches_mixed_case_allowed_expressions():
    hook = EmotionHook()
    allowed = ["F01_Smile", "F02_Blush"]
    assert hook.detect_all("[emotion:F01_Smile]開心！[emotion:f02_blush]害羞", allowed) == [
        "F01_Smile",
        "F02_Blush",
    ]
    assert hook.detect("[emotion:f02_blush]害羞", allowed) == "F02_Blush"


@pytest.mark.offline
async def test_ws_live2d_empty_expressions_clears_previous_list(ws_client):
    ws_client.send(type="live2dsync", expressions=["F01_Smile", "F02_Blush"])
    assert (await ws_client.receive())["type"] == "live2dsync_ack"

    ws_client.send(type="chat", conversation_id="conv-clear", content="第一句", live2d=True)
    await ws_client.receive_until_done()
    assert "F01_Smile, F02_Blush" in ws_client.provider.system_prompts[-1]

    ws_client.send(type="live2dsync", expressions=[])
    assert await ws_client.receive() == {"type": "live2dsync_ack", "count": 0}

    ws_client.send(type="chat", conversation_id="conv-clear", content="第二句", live2d=True)
    await ws_client.receive_until_done()
    prompt = ws_client.provider.system_prompts[-1]
    assert "F01_Smile" not in prompt
    assert "angry, happy" in prompt
