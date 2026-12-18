from unittest.mock import AsyncMock, Mock

import pytest

from waifu.config import VoiceConfig
from waifu.voice.narration import NarrationFilter
from waifu.voice.service import SentenceStream, SubtitleResult, SynthesisResult, VoiceService

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("mode", "action", "dialogue"),
    [
        ("skip_asterisks", "那、那是什麼意思呢？", "「起来。」他说。D-7341"),
        ("quotes_only", "", "起来。"),
        ("all", "她別過頭 那、那是什麼意思呢？", "「起来。」他说。D-7341"),
    ],
)
def test_narration_modes(mode, action, dialogue):
    narration = NarrationFilter(mode)
    assert narration.spoken("*她別過頭* 那、那是什麼意思呢？") == action
    assert narration.spoken("「起来。」他说。**D-7341**") == dialogue


@pytest.mark.parametrize(("opening", "closing"), [('"', '"'), ("“", "”"), ("「", "」"), ("『", "』")])
def test_quotes_span_sentences(opening, closing):
    narration = NarrationFilter("quotes_only")
    assert narration.spoken(f"他說：{opening}聽我說。") == "聽我說。"
    assert narration.spoken(f"**快走**！{closing}她離開。") == "快走！"
    assert narration.spoken("無人回答。") == ""


@pytest.mark.parametrize("sentence", ["*她別過頭*", "*", "……", "*沉默* ！？"])
async def test_silent_sentence_is_subtitle_only(sentence):
    synthesize = AsyncMock()
    stream = SentenceStream(synthesize, 1)
    stream.feed(sentence)
    stream.close()
    results = [result async for result in stream.results()]
    synthesize.assert_not_called()
    assert all(isinstance(result, SubtitleResult) for result in results)
    assert "".join(result.text for result in results) == sentence


async def test_action_and_bold_across_chunks_and_sentences():
    assert VoiceConfig().narration == "skip_asterisks"
    synthesize = AsyncMock(side_effect=lambda _text: SynthesisResult(b"audio", "mp3", []))
    stream = SentenceStream(synthesize, 2)
    for chunk in ["*她停", "步。四處", "張望。低頭* *", "*回家", "**吧！"]:
        stream.feed(chunk)
    stream.close()
    results = [result async for result in stream.results()]
    synthesize.assert_awaited_once_with("回家吧！")
    assert [type(result) for result in results] == [SubtitleResult, SubtitleResult, SynthesisResult]
    assert [result.text for result in results] == ["*她停步。", "四處張望。", "低頭* **回家**吧！"]


async def test_retry_restores_quote_state_at_turn_start():
    synthesize = AsyncMock(side_effect=lambda _text: SynthesisResult(b"audio", "mp3", []))
    stream = SentenceStream(synthesize, 1, narration="quotes_only")
    stream.feed("他說「等我。")
    stream.end_turn()
    stream.feed("取消」")
    stream.break_sentence()
    stream.reset()
    stream.feed("別走！」他喊道。")
    stream.close()
    results = [result async for result in stream.results()]
    assert [call.args[0] for call in synthesize.await_args_list] == ["等我。", "別走！"]
    assert [result.text for result in results] == ["他說「等我。", "別走！", "」他喊道。"]


async def test_concurrent_replies_have_independent_state_and_translate_only_speech():
    backend = Mock(response_format="mp3", synthesize=AsyncMock(return_value=b"audio"))
    translator = Mock(translate=AsyncMock(side_effect=lambda text: "TR:" + text))
    voice = VoiceService(tts=backend, translator=translator)
    first = voice.sentence_stream()
    second = voice.sentence_stream()
    first.feed("*抬頭。")
    first.break_sentence()
    second.feed("早安！")
    second.close()
    first.feed("微笑* 你好！")
    first.close()
    assert [item.text async for item in second.results()] == ["早安！"]
    assert [item.text async for item in first.results()] == ["*抬頭。", "微笑* 你好！"]
    assert [call.args[0] for call in translator.translate.await_args_list] == ["早安！", "你好！"]
    assert [call.args[0] for call in backend.synthesize.await_args_list] == ["TR:早安！", "TR:你好！"]
