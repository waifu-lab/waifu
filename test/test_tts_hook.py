import asyncio
from typing import List

import pytest

from waifu_types import ConversationMode, Event, EventName, Feature, HookContext, IncomingRequest, Sender


class _FakeVoice:
    def __init__(self) -> None:
        self.spoken: List[str] = []

    def sentence_stream(self, need_lipsync=False, clean=None):  # noqa: ARG002
        from waifu.voice.service import SentenceStream, SynthesisResult

        async def _one(sentence: str):
            text = clean(sentence).strip() if clean else sentence
            if not text:
                return None
            self.spoken.append(text)
            return SynthesisResult(b"", "mp3", [], sentence=sentence, text=text)

        return SentenceStream(_one, 1, clean=clean)

    def build_audio_events(self, result):
        return [Event(event=EventName.AUDIO, data={"audio": "", "format": result.format, "text": result.text})]


def _ctx(events: List[Event] | None = None) -> HookContext:
    from waifu.gateway.session import SessionManager

    def reply(_response=None, *, chunk=None, event=None):
        del chunk
        if event is not None and events is not None:
            events.append(event)

    request = IncomingRequest(
        conversation_id="c",
        mode=ConversationMode.session,
        sender=Sender(user_id="u", display_name="U"),
        source="test",
        content="x",
        features={Feature.LIVE2D},
        reply_fn=reply,
    )
    return HookContext(request=request, session=SessionManager().get_or_create("c"), messages=[])


async def _speak(chunks: List[str]) -> List[str]:
    from waifu.agent.output import OutputPipeline
    from waifu.hook import HookRegistry
    from waifu.hook.builtin import TTSHook

    voice = _FakeVoice()
    registry = HookRegistry()
    pipeline = OutputPipeline(registry)
    hook = TTSHook(voice, clean=pipeline.apply)  # type: ignore[arg-type]
    registry.register(hook)
    observer = hook.stream_observer(_ctx())
    assert observer is not None
    for chunk in chunks:
        observer.feed(chunk)
    await asyncio.wait_for(observer.finish(), 1)
    await observer.aclose()
    return voice.spoken


@pytest.mark.unit
async def test_tts_speaks_everything_without_speak_tag():
    assert await _speak(["你好！", "今天想", "聊什麼？"]) == ["你好！", "今天想聊什麼？"]


@pytest.mark.unit
async def test_tts_speaks_only_speak_spans_when_reply_starts_with_tag():
    chunks = [
        "  [spe",
        "ak]查到了，重點",
        "有三個。[/speak]\n1. `pip install x`\n",
        "2. https://a.b\n",
        "[speak]還要說明嗎[/speak]",
    ]
    assert await _speak(chunks) == ["查到了，", "重點有三個。", "還要說明嗎"]


@pytest.mark.unit
async def test_tts_late_speak_tag_falls_back_to_speaking_all():
    assert await _speak(["好的。", "[speak]這段[/speak]"]) == ["好的。", "這段"]


@pytest.mark.unit
async def test_tts_decision_is_per_turn():
    from waifu.agent.output import OutputPipeline
    from waifu.hook import HookRegistry
    from waifu.hook.builtin import TTSHook

    voice = _FakeVoice()
    registry = HookRegistry()
    hook = TTSHook(voice, clean=OutputPipeline(registry).apply)  # type: ignore[arg-type]
    registry.register(hook)
    observer = hook.stream_observer(_ctx())
    assert observer is not None
    observer.feed("[speak]我查一下。[/speak]工具參數")
    observer.end_turn()
    observer.feed("結果是晴天。")
    await asyncio.wait_for(observer.finish(), 1)
    assert voice.spoken == ["我查一下。", "結果是晴天。"]


async def _collect_sentences(chunks: List[str], *, first_clause_min_chars: int = 4) -> List[str]:
    from waifu.voice.service import SentenceStream, SynthesisResult

    async def _one(sentence: str):
        return SynthesisResult(b"", "mp3", [], sentence=sentence)

    stream = SentenceStream(_one, 1, first_clause_min_chars=first_clause_min_chars)
    for chunk in chunks:
        stream.feed(chunk)
    stream.close()
    return [r.sentence async for r in stream.results()]


@pytest.mark.unit
async def test_sentence_stream_splits_first_long_clause_on_comma():
    assert await _collect_sentences(["今天天氣", "真好，我們一起", "去散步吧。"]) == [
        "今天天氣真好，",
        "我們一起去散步吧。",
    ]


@pytest.mark.unit
async def test_sentence_stream_skips_too_short_first_clause():
    assert await _collect_sentences(["嗯，我們出去玩吧。"]) == ["嗯，我們出去玩吧。"]
    assert await _collect_sentences(["你好，我們出去玩吧。"]) == ["你好，我們出去玩吧。"]


@pytest.mark.unit
async def test_sentence_stream_only_splits_later_sentences_on_sentence_end():
    assert await _collect_sentences(["今天天氣真好，我們去玩吧！第二句，也很長，不會在逗號切。"]) == [
        "今天天氣真好，",
        "我們去玩吧！",
        "第二句，也很長，不會在逗號切。",
    ]
    assert await _collect_sentences(["你好！第二句，不會在逗號切。"]) == [
        "你好！",
        "第二句，不會在逗號切。",
    ]


@pytest.mark.unit
async def test_sentence_stream_resets_first_clause_on_new_turn():
    from waifu.voice.service import SentenceStream, SynthesisResult

    async def _one(sentence: str):
        return SynthesisResult(b"", "mp3", [], sentence=sentence)

    stream = SentenceStream(_one, 1)
    stream.feed("第一輪結束。")
    stream.end_turn()
    stream.feed("第二輪的第一句，也會在逗號切開。")
    stream.end_turn()
    stream.feed("被取消的第一段，還沒講完")
    stream.reset()
    stream.feed("重講之後的第一句，一樣會在逗號切開。")
    stream.close()
    assert [r.sentence async for r in stream.results()] == [
        "第一輪結束。",
        "第二輪的第一句，",
        "也會在逗號切開。",
        "重講之後的第一句，",
        "一樣會在逗號切開。",
    ]


@pytest.mark.unit
async def test_tts_emits_positioned_emotion_events_before_audio():
    from waifu.agent.output import OutputPipeline
    from waifu.hook import HookRegistry
    from waifu.hook.builtin import EmotionHook, TTSHook

    events: List[Event] = []
    voice = _FakeVoice()
    registry = HookRegistry()
    emotion_hook = EmotionHook()
    pipeline = OutputPipeline(registry)
    tts_hook = TTSHook(voice, clean=pipeline.apply, emotion_hook=emotion_hook)  # type: ignore[arg-type]
    registry.register(emotion_hook)
    registry.register(tts_hook)

    observer = tts_hook.stream_observer(_ctx(events))
    assert observer is not None
    observer.feed("[emotion:happy]今天[emotion:sad]難過！")
    observer.feed("沒有標籤的句子。")
    await asyncio.wait_for(observer.finish(), 1)
    await observer.aclose()

    assert [(e.event, e.data) for e in events] == [
        (EventName.EMOTION, {"emotion": "happy", "at": 0.0}),
        (EventName.EMOTION, {"emotion": "sad", "at": 0.4}),
        (EventName.AUDIO, {"audio": "", "format": "mp3", "text": "今天難過！"}),
        (EventName.EMOTION, {"emotion": "neutral", "at": 0.0}),
        (EventName.AUDIO, {"audio": "", "format": "mp3", "text": "沒有標籤的句子。"}),
    ]


@pytest.mark.unit
async def test_emotion_hook_post_includes_at_zero():
    from waifu.hook.builtin import EmotionHook

    hook = EmotionHook()
    ctx = _ctx()
    ctx.response = "[emotion:happy]你好！[emotion:sad]掰掰"
    await hook.post(ctx)
    assert [(e.event, e.data) for e in ctx.events] == [
        (EventName.EMOTION, {"emotion": "happy", "at": 0.0}),
        (EventName.EMOTION, {"emotion": "sad", "at": 0.0}),
    ]


@pytest.mark.unit
async def test_tts_audio_text_and_subtitle_fallback_on_failure():
    from waifu.agent.output import OutputPipeline
    from waifu.hook import HookRegistry
    from waifu.hook.builtin import EmotionHook, TTSHook
    from waifu.voice.service import VoiceService

    class _FakeTTS:
        response_format = "mp3"

        def __init__(self) -> None:
            self.inputs: List[str] = []

        async def synthesize(self, text: str) -> bytes:
            self.inputs.append(text)
            if "失敗" in text:
                raise RuntimeError("tts error")
            return b"abc"

        async def synthesize_stream(self, text: str, chunk_size: int = 4096):  # noqa: ARG002
            yield b"abc"

    class _FakeTranslator:
        async def translate(self, text: str) -> str:
            return f"TR:{text}"

    tts = _FakeTTS()
    voice = VoiceService(tts=tts, tts_timeout_retries=0, translator=_FakeTranslator())  # type: ignore[arg-type]
    events: List[Event] = []
    registry = HookRegistry()
    emotion_hook = EmotionHook()
    pipeline = OutputPipeline(registry)
    tts_hook = TTSHook(voice, clean=pipeline.apply, emotion_hook=emotion_hook)
    registry.register(emotion_hook)
    registry.register(tts_hook)

    observer = tts_hook.stream_observer(_ctx(events))
    assert observer is not None
    observer.feed("[emotion:happy]第一句。")
    observer.feed("[emotion:sad]這句失敗。")
    observer.feed("[emotion:surprised]第三句。")
    await asyncio.wait_for(observer.finish(), 1)
    await observer.aclose()

    assert tts.inputs == ["TR:第一句。", "TR:這句失敗。", "TR:第三句。"]
    assert [(e.event, e.data) for e in events] == [
        (EventName.EMOTION, {"emotion": "happy", "at": 0.0}),
        (EventName.AUDIO, {"audio": "YWJj", "format": "mp3", "text": "第一句。"}),
        (EventName.EMOTION, {"emotion": "sad", "at": 0.0}),
        (EventName.SUBTITLE, {"text": "這句失敗。"}),
        (EventName.EMOTION, {"emotion": "surprised", "at": 0.0}),
        (EventName.AUDIO, {"audio": "YWJj", "format": "mp3", "text": "第三句。"}),
    ]


@pytest.mark.unit
def test_tts_hook_capabilities_reports_tts():
    from waifu.hook import HookRegistry
    from waifu.hook.builtin import TTSHook

    registry = HookRegistry()
    assert registry.capabilities() == {}

    registry.register(TTSHook(_FakeVoice(), clean=lambda s: s))  # type: ignore[arg-type]
    assert registry.capabilities() == {"tts": True}


@pytest.mark.unit
async def test_voice_service_synthesize_per_call_format():
    from waifu.voice.service import VoiceService

    class _FormatTTS:
        response_format = "mp3"

        def __init__(self) -> None:
            self.calls: List[tuple[str, str | None]] = []

        async def synthesize(self, text: str, response_format: str | None = None) -> bytes:
            self.calls.append((text, response_format))
            return f"{response_format or self.response_format}:{text}".encode()

        async def synthesize_stream(self, text: str, chunk_size: int = 4096):  # noqa: ARG002
            yield b""

    tts = _FormatTTS()
    voice = VoiceService(tts=tts)  # type: ignore[arg-type]

    default_res = await voice.synthesize("hi")
    assert default_res.format == "mp3"
    assert default_res.audio_bytes == b"mp3:hi"

    wav_res = await voice.synthesize("hi", format="WAV")
    assert wav_res.format == "wav"
    assert wav_res.audio_bytes == b"wav:hi"
    assert tts.response_format == "mp3"
    assert tts.calls == [("hi", None), ("hi", "wav")]


@pytest.mark.unit
async def test_openai_tts_per_call_format(monkeypatch):
    import httpx

    from waifu.config import OpenAITTSConfig

    payloads: List[dict] = []

    async def fake_post(self, url, *, headers=None, json=None, **_kwargs):  # noqa: ARG001
        payloads.append(json)
        content = f"audio:{json['response_format']}".encode()
        return httpx.Response(200, content=content, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    tts = OpenAITTSConfig(api_key="test", response_format="mp3").build()

    assert await tts.synthesize("a") == b"audio:mp3"
    assert await tts.synthesize("b", response_format="wav") == b"audio:wav"
    assert await tts.synthesize("c") == b"audio:mp3"
    assert tts.response_format == "mp3"
    assert [p["response_format"] for p in payloads] == ["mp3", "wav", "mp3"]


@pytest.mark.unit
async def test_gptsovits_tts_accepts_wav_and_rejects_other_formats(monkeypatch):
    import httpx

    from waifu.config import GPTSoVITSTTSConfig

    async def fake_post(self, url, *, json=None, **_kwargs):  # noqa: ARG001
        return httpx.Response(200, content=b"RIFFwav", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    tts = GPTSoVITSTTSConfig().build()

    assert await tts.synthesize("hi") == b"RIFFwav"
    assert await tts.synthesize("hi", response_format="wav") == b"RIFFwav"
    assert await tts.synthesize("hi", response_format="WAV") == b"RIFFwav"
    with pytest.raises(ValueError, match="wav"):
        await tts.synthesize("hi", response_format="mp3")
