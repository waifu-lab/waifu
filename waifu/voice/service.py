import asyncio
import base64
import re
from copy import copy
from typing import TYPE_CHECKING, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Protocol, Set, Tuple, Union

import httpx

from waifu.logger import logger
from waifu_types import Event, EventName

from .lipsync import build_lipsync_events
from .narration import NarrationFilter

if TYPE_CHECKING:
    from hai.providers.providers import ProviderSTT

    from waifu.config import NarrationMode, VoiceConfig

    from .translator import DeepLTranslator

_SENTENCE_SPLIT = re.compile(
    r"(?<=[。！？!?…])\s+|(?<=[。！？!?…])(?=\S)|(?<=\.)\s+(?=(?:['\"([{<]|[A-Z0-9\u4e00-\u9fff]))"
)
_CLAUSE_SPLIT = re.compile(r"(?<=[，、；：])\s+|(?<=[，、；：])(?=\S)|(?<=[,;:])\s+|(?<=[,;])(?=[^\x00-\x7f])")


class TTSProvider(Protocol):
    response_format: str

    async def synthesize(self, text: str) -> bytes: ...

    def synthesize_stream(self, text: str, chunk_size: int = 4096) -> AsyncIterator[bytes]: ...


class VoiceService:
    @classmethod
    def from_config(cls, config: "VoiceConfig") -> "VoiceService":
        return cls(
            stt=config.stt.build() if config.stt else None,
            tts=config.tts.build() if config.tts else None,
            lipsync_fps=config.lipsync_fps,
            tts_timeout_retries=config.tts.timeout_retries if config.tts else 0,
            tts_retry_backoff_s=config.tts.retry_backoff_s if config.tts else 0.0,
            tts_max_concurrency=config.tts.max_concurrency if config.tts else 1,
            first_clause_min_chars=config.tts.first_clause_min_chars if config.tts else 4,
            narration=config.narration,
            translator=config.translation.build() if config.translation else None,
        )

    def __init__(
        self,
        stt: Optional["ProviderSTT"] = None,
        tts: Optional[TTSProvider] = None,
        lipsync_fps: int = 20,
        tts_timeout_retries: int = 2,
        tts_retry_backoff_s: float = 0.5,
        tts_max_concurrency: int = 2,
        first_clause_min_chars: int = 4,
        translator: Optional["DeepLTranslator"] = None,
        narration: "NarrationMode" = "skip_asterisks",
    ) -> None:
        self._stt = stt
        self._tts = tts
        self._lipsync_fps = lipsync_fps
        self._tts_timeout_retries = max(0, tts_timeout_retries)
        self._tts_retry_backoff_s = max(0.0, tts_retry_backoff_s)
        self._tts_max_concurrency = max(1, tts_max_concurrency)
        self._first_clause_min_chars = first_clause_min_chars
        self._translator = translator
        self._narration = narration

    @property
    def has_stt(self) -> bool:
        return self._stt is not None

    @property
    def has_tts(self) -> bool:
        return self._tts is not None

    async def transcribe(self, audio: bytes, format: str = "webm", language: Optional[str] = None) -> str:
        if self._stt is None:
            raise RuntimeError("VoiceService: STT provider not configured")
        return await self._stt.transcribe(audio, format=format, language=language)

    async def _translate(self, text: str) -> str:
        if self._translator is None:
            return text
        try:
            return await self._translator.translate(text)
        except Exception as exc:
            logger.warning("DeepL translation failed, using original text: {}", exc)
            return text

    async def synthesize(self, text: str, need_lipsync: bool = False) -> "SynthesisResult":
        if self._tts is None:
            raise RuntimeError("VoiceService: TTS provider not configured")

        tts_text = await self._translate(text)
        audio_bytes = await self._tts.synthesize(tts_text)
        fmt = self._tts.response_format
        visemes = build_lipsync_events(tts_text, frames=self._lipsync_fps) if need_lipsync else []

        return SynthesisResult(
            audio_bytes=audio_bytes,
            format=fmt,
            lipsync_events=visemes,
            text=text,
        )

    async def synthesize_stream(self, text: str, chunk_size: int = 4096) -> AsyncIterator[bytes]:
        """逐塊 yield 音訊 bytes，不緩衝整段音頻。"""
        if self._tts is None:
            raise RuntimeError("VoiceService: TTS provider not configured")
        text = await self._translate(text)
        async for chunk in self._tts.synthesize_stream(text, chunk_size=chunk_size):
            yield chunk

    def sentence_stream(
        self,
        need_lipsync: bool = False,
        clean: Optional[Callable[[str], str]] = None,
    ) -> "SentenceStream":
        """邊收 LLM 文字邊切句合成；各句並行（上限 tts_max_concurrency），依原句順序取得結果"""
        if self._tts is None:
            raise RuntimeError("VoiceService: TTS provider not configured")

        async def _one(spoken: str) -> "SynthesisResult":
            return await self._synthesize_sentence(spoken, need_lipsync)

        return SentenceStream(
            _one, self._tts_max_concurrency, self._first_clause_min_chars, clean=clean, narration=self._narration
        )

    # TODO: 尚未使用 synthesize_stream
    async def _synthesize_sentence(self, spoken: str, need_lipsync: bool) -> "SynthesisResult":
        tts_text = await self._translate(spoken)
        audio_bytes = await self._synthesize_with_retry(spoken, tts_text)
        visemes = build_lipsync_events(spoken, frames=self._lipsync_fps) if need_lipsync else []
        return SynthesisResult(
            audio_bytes=audio_bytes,
            format=self._tts.response_format,
            lipsync_events=visemes,
        )

    async def _synthesize_with_retry(self, sentence: str, tts_text: str) -> bytes:
        if self._tts is None:
            raise RuntimeError("VoiceService: TTS provider not configured")
        attempts = self._tts_timeout_retries + 1

        for attempt in range(1, attempts + 1):
            try:
                return await self._tts.synthesize(tts_text)
            except httpx.TimeoutException:
                if attempt >= attempts:
                    raise

                logger.warning(
                    "VoiceService: timeout synthesizing sentence {!r} (attempt {}/{}), retrying",
                    sentence[:80],
                    attempt,
                    attempts,
                )
                if self._tts_retry_backoff_s > 0:
                    await asyncio.sleep(self._tts_retry_backoff_s)

        raise RuntimeError("VoiceService: TTS retry loop exited without result")

    def build_audio_events(self, result: "SynthesisResult") -> List[Event]:
        audio_b64 = base64.b64encode(result.audio_bytes).decode()
        events = [Event(event=EventName.AUDIO, data={"audio": audio_b64, "format": result.format, "text": result.text})]
        if result.lipsync_events:
            events.append(Event(event=EventName.LIPSYNC, data={"visemes": result.lipsync_events}))
        return events


class SynthesisResult:
    __slots__ = ("audio_bytes", "format", "lipsync_events", "sentence", "text")

    def __init__(
        self,
        audio_bytes: bytes,
        format: str,
        lipsync_events: List[Dict],
        sentence: str = "",
        text: str = "",
    ) -> None:
        self.audio_bytes = audio_bytes
        self.format = format
        self.lipsync_events = lipsync_events
        self.sentence = sentence
        self.text = text


class SubtitleResult:
    __slots__ = ("sentence", "text")

    def __init__(self, sentence: str, text: str) -> None:
        self.sentence = sentence
        self.text = text


class _PendingSentence:
    __slots__ = ("sentence", "text", "task", "dropped")

    def __init__(self, sentence: str, text: str, task: "asyncio.Task[SynthesisResult | None]") -> None:
        self.sentence = sentence
        self.text = text
        self.task = task
        self.dropped = False


class SentenceStream:
    def __init__(
        self,
        synthesize: Callable[[str], Awaitable["SynthesisResult | None"]],
        max_concurrency: int,
        first_clause_min_chars: int = 4,
        clean: Optional[Callable[[str], str]] = None,
        narration: "NarrationMode" = "skip_asterisks",
    ) -> None:
        self._synthesize = synthesize

        self._sem = asyncio.Semaphore(max_concurrency)
        self._first_clause_min_chars = first_clause_min_chars
        self._clean = clean
        self._narration = NarrationFilter(narration)
        self._turn_start = copy(self._narration)
        self._buf = ""
        self._turn: List[_PendingSentence] = []
        self._tasks: Set["asyncio.Task[SynthesisResult | None]"] = set()
        self._queue: "asyncio.Queue[Optional[_PendingSentence]]" = asyncio.Queue()
        self._closed = False

    def feed(self, text: str) -> None:
        if self._closed:
            return

        *complete, self._buf = _SENTENCE_SPLIT.split(self._buf + text)
        for sentence in complete:
            if not self._turn and (split := self._split_first_clause(sentence)):
                self._submit(split[0])
                self._submit(split[1])
            else:
                self._submit(sentence)
        if not self._turn and (split := self._split_first_clause(self._buf)):
            self._submit(split[0])
            self._buf = split[1]

    def _split_first_clause(self, text: str) -> Optional[Tuple[str, str]]:
        for match in _CLAUSE_SPLIT.finditer(text):
            head = text[: match.start()]
            if len("".join(head.split())) >= self._first_clause_min_chars:
                return head, text[match.end() :]
        return None

    def break_sentence(self) -> None:
        """目前 buffer 視為完整一句送出，不與後續文字接在一起"""
        if self._closed:
            return
        self._submit(self._buf)
        self._buf = ""

    def end_turn(self) -> None:
        self.break_sentence()
        self._turn_start = copy(self._narration)
        self._turn = []

    def reset(self) -> None:
        """丟棄本輪：buffer 與尚未送出的句子；已 yield 的結果收不回"""
        self._buf = ""
        self._narration = copy(self._turn_start)
        for pending in self._turn:
            pending.dropped = True
            pending.task.cancel()
        self._turn = []

    def close(self) -> None:
        """不再有新文字；剩餘 buffer 視為最後一句，results() 送完後結束"""
        if self._closed:
            return
        self.end_turn()
        self._closed = True
        self._queue.put_nowait(None)

    async def aclose(self) -> None:
        """取消所有尚未完成的合成"""
        self._closed = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def results(self) -> AsyncIterator[Union["SynthesisResult", "SubtitleResult"]]:
        while True:
            pending = await self._queue.get()
            if pending is None:
                return
            # 用 wait 而非直接 await：該句被 reset 取消時不會把 CancelledError 拋給呼叫端
            await asyncio.wait([pending.task])
            if pending.dropped or pending.task.cancelled():
                continue
            exc = pending.task.exception()
            if exc is not None:
                logger.warning("VoiceService: failed to synthesize sentence {!r}: {}", pending.sentence[:80], exc)
                result = None
            else:
                result = pending.task.result()
            if result is None:
                yield SubtitleResult(sentence=pending.sentence, text=pending.text)
            else:
                result.sentence = pending.sentence
                result.text = pending.text
                yield result

    def _submit(self, sentence: str) -> None:
        sentence = sentence.strip()
        text = self._clean(sentence).strip() if self._clean is not None else sentence
        if not text:
            return
        # 先按原文順序更新旁白狀態，再並行翻譯、合成。情緒時間點仍以 sentence 計算。
        spoken = self._narration.spoken(text)
        task = asyncio.create_task(self._run(spoken))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        pending = _PendingSentence(sentence, text, task)
        self._turn.append(pending)
        self._queue.put_nowait(pending)

    async def _run(self, spoken: str) -> "SynthesisResult | None":
        if not spoken:
            return None
        async with self._sem:
            return await self._synthesize(spoken)


__all__ = ["VoiceService", "SynthesisResult", "SubtitleResult", "SentenceStream"]
