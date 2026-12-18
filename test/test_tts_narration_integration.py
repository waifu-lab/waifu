import pytest
import tomlkit
from conftest import make_request
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import NoMemoryConfig, OpenAITTSConfig, ProviderConfig, VoiceConfig, WaifuConfig
from waifu.config.sync import ConfigSync
from waifu.store import AppPaths, Database
from waifu.store.repositories import AppConfigRepository
from waifu.waifu import Waifu
from waifu_types import EventName, Feature, RequestMeta

pytestmark = pytest.mark.offline


class FakeProvider(ProviderText):
    def __init__(self):
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None):
        del messages, tools, system_prompt
        chunks = ["[emotion:happy]**D-7341**[emotion:sad]走。", "*她停", "下。低頭*「小心」！"]
        for chunk in chunks:
            await on_chunk(chunk)
        return TurnResult(
            content="".join(chunks), tool_calls=[], finish_reason="stop", usage={"input": 1, "output": 1, "total": 2}
        )


class FakeTTS:
    response_format = "mp3"

    def __init__(self):
        self.inputs = []

    async def synthesize(self, text):
        self.inputs.append(text)
        return b"audio"


@pytest.mark.parametrize(
    ("mode", "spoken", "kinds"),
    [
        ("skip_asterisks", ["D-7341走。", "「小心」！"], ["audio", "subtitle", "audio"]),
        ("quotes_only", ["小心"], ["subtitle", "subtitle", "audio"]),
        ("all", ["D-7341走。", "她停下。", "低頭「小心」！"], ["audio", "audio", "audio"]),
    ],
)
async def test_tts_narration_keeps_display_text_and_emotion_positions(tmp_dir, monkeypatch, mode, spoken, kinds):
    tts = FakeTTS()
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _config: FakeProvider())
    monkeypatch.setattr(OpenAITTSConfig, "build", lambda _self: tts)
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="test", model="test"),
        memory=NoMemoryConfig(),
        voice=VoiceConfig(tts=OpenAITTSConfig(api_key="test"), narration=mode),
    )
    w = Waifu(config, paths=paths, localmode=True)
    events = []

    def reply(_response=None, *, event=None, **_kwargs):
        if event is not None:
            events.append(event)

    try:
        request = make_request("繼續")
        request.features.add(Feature.LIVE2D)
        request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        request.reply_fn = reply
        response = await w.dispatch(request)
        assert tts.inputs == spoken
        assert [e.event for e in events] == ["emotion", "emotion", kinds[0], "emotion", kinds[1], "emotion", kinds[2]]
        assert events[0].data == {"emotion": "happy", "at": 0.0}
        assert events[1].data == {"emotion": "sad", "at": 10 / 12}
        displayed = [e.data["text"] for e in events if e.event in (EventName.AUDIO, EventName.SUBTITLE)]
        assert displayed == ["**D-7341**走。", "*她停下。", "低頭*「小心」！"]
        assert response.content == "".join(displayed)
    finally:
        await w.stop()


def test_config_sync_writes_narration_default_and_selected_mode(tmp_dir):
    db = Database(tmp_dir / "waifu.db")
    db.init()
    try:
        path = tmp_dir / "config.toml"
        path.write_text(
            '[provider]\nprovider = "openai"\napi_key = "test"\nmodel = "test"\n[voice.tts]\napi_key = "test"\n',
            encoding="utf-8",
        )
        sync = ConfigSync(AppConfigRepository(), path)
        assert sync.load().voice.narration == "skip_asterisks"
        assert tomlkit.parse(path.read_text(encoding="utf-8"))["voice"]["narration"] == "skip_asterisks"
        sync.set("voice.narration", "quotes_only")
        assert sync.load().voice.narration == "quotes_only"
        assert tomlkit.parse(path.read_text(encoding="utf-8"))["voice"]["narration"] == "quotes_only"
    finally:
        db.close()
