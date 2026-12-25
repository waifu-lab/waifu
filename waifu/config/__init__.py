from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import override

if TYPE_CHECKING:
    from hai.providers import ProviderSTT
    from waifu_types.memory import MemoryBackendRegistry, MemoryStore
    from waifu_types.services import Translator, TTSProvider


class MemoryBackendConfig(BaseModel):
    """記憶後端共用設定；子類以 backend 欄位區分，並負責 build() 出 MemoryStore"""

    backend: str

    def build(self, *, memory_dir: Path, plugins: "MemoryBackendRegistry") -> "MemoryStore":
        """建構對應的 MemoryStore 實例（停用外部記憶時回傳 NullMemoryStore）"""
        raise NotImplementedError


class NoMemoryConfig(MemoryBackendConfig):
    """不使用外部記憶"""

    backend: Literal["none"] = "none"

    @override
    def build(self, *, memory_dir: Path, plugins: "MemoryBackendRegistry") -> "MemoryStore":
        from waifu.hook.memory import NullMemoryStore

        return NullMemoryStore()


class FileMemoryConfig(MemoryBackendConfig):
    """以 markdown 檔保存各使用者的事實。"""

    backend: Literal["file"] = "file"

    @override
    def build(self, *, memory_dir: Path, plugins: "MemoryBackendRegistry") -> "MemoryStore":
        from waifu.store import FileMemoryStore

        return FileMemoryStore(memory_dir=memory_dir)


class AutoMemoryConfig(FileMemoryConfig):
    """預設使用 file 後端。"""

    backend: Literal["auto"] = "auto"  # type: ignore[assignment]


class HistoryTreeMemoryConfig(MemoryBackendConfig):
    """HistoryTree 服務（向量 / 圖記憶）"""

    backend: Literal["history_tree"] = "history_tree"
    base_url: str = "http://localhost:8000"
    timeout_s: float = 10.0
    top_k: int = 5
    rerank: bool = False
    analyze_query: bool = True
    query_graph: Literal["world", "self", "all"] = "world"
    ingest_graph: Literal["world", "self"] = "world"

    @override
    def build(self, *, memory_dir: Path, plugins: "MemoryBackendRegistry") -> "MemoryStore":
        from waifu.store import HistoryTreeStore

        return HistoryTreeStore(
            base_url=self.base_url,
            timeout_s=self.timeout_s,
            top_k=self.top_k,
            rerank=self.rerank,
            analyze_query=self.analyze_query,
            query_graph=self.query_graph,
            ingest_graph=self.ingest_graph,
        )


class PluginMemoryConfig(MemoryBackendConfig):
    """由 plugin 註冊的記憶後端"""

    backend: Literal["plugin"] = "plugin"
    name: str
    options: Dict[str, Any] = Field(default_factory=dict)

    @override
    def build(self, *, memory_dir: Path, plugins: "MemoryBackendRegistry") -> "MemoryStore":
        from waifu.plugin.memory import PluginMemoryStore

        return PluginMemoryStore(self.name, self.options, plugins)


# 新增記憶後端：繼承 MemoryBackendConfig、實作 build()，並加入此 Union
MemoryConfig = Annotated[
    Union[AutoMemoryConfig, NoMemoryConfig, FileMemoryConfig, HistoryTreeMemoryConfig, PluginMemoryConfig],
    Field(discriminator="backend"),
]


def _normalize_memory(data: Any) -> Any:
    """
    backend 省略時視為 auto；
    並轉換舊格式 backend + [memory.file] / [memory.history_tree]（DB 與 config.toml 同步後即寫回新格式）
    """
    if not isinstance(data, dict):
        return data
    data = dict(data)
    backend = data.setdefault("backend", "auto")
    legacy_file = data.pop("file", None)
    legacy_tree = data.pop("history_tree", None)
    section = legacy_tree if backend == "history_tree" else legacy_file if backend in ("auto", "file") else None
    if isinstance(section, dict):
        data = {**section, **data}
    data.pop("share_direct_memories", None)
    return data


class GroupBatchConfig(BaseModel):
    enabled: bool = False
    window_s: float = 15.0
    max_reply: int = 3
    prefix: str = "#"
    max_buffer: int = 30


class GatewayConfig(BaseModel):
    host: str = "localhost"
    port: int = 8765
    session_ttl: int = 3600
    lane_max_queue: int = 10
    group_batch: GroupBatchConfig = GroupBatchConfig()


class ContextConfig(BaseModel):
    builtin_prompt: bool = True  # False = 不使用內建的人設 / CLI 說明 prompt，只用 system_prompt_template 與角色卡
    system_prompt_template: str = ""
    max_history_messages: int = 20
    history_strategy: Literal["sliding", "summary", "full"] = "summary"
    context_token_budget: Optional[int] = None  # None = 不限 token；summary 策略改依 max_history_messages 觸發
    compact_threshold: float = 0.85  # 超過 budget * threshold 時觸發壓縮
    compact_keep_messages: int = 6  # 壓縮時保留最後 N 則完整訊息


# 舊版 init 寫進設定的官方網址，hai 已改用其他端點
_OLD_OFFICIAL_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/chat/completions",
}


class ProviderConfig(BaseModel):
    provider: str
    api_key: str
    base_url: Optional[str] = None  # 完整端點網址；None = 由 hai 決定，openai_compatible 必填
    model: str
    temperature: Optional[float] = None  # None = 不送，由 API 決定
    max_tokens: Optional[int] = None
    reasoning_effort: Optional[str] = None  # 原樣交給 hai，可用值依模型而定

    @model_validator(mode="before")
    @classmethod
    def _migrate_provider(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        provider = data.get("provider")
        if provider == "custom":
            return {**data, "provider": "openai_compatible"}
        if provider in _OLD_OFFICIAL_URLS and data.get("base_url") == _OLD_OFFICIAL_URLS[provider]:
            return {**data, "base_url": None}
        return data

    @field_validator("temperature", "reasoning_effort", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        return None if value == "" else value


class STTConfig(BaseModel):
    """語音辨識設定（OpenAI Whisper compatible）"""

    api_key: str
    base_url: str = "https://api.openai.com/v1/audio/transcriptions"
    model: str = "whisper-1"
    language: Optional[str] = None  # None = 自動偵測；"zh"、"en" 等 BCP-47
    temperature: float = 0.0

    def build(self) -> "ProviderSTT":
        from hai.providers import ProviderSTT

        return ProviderSTT(
            name="waifu-stt",
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            language=self.language,
            temperature=self.temperature,
        )


class TTSBackendConfig(BaseModel):
    """TTS 後端共用設定；子類以 backend 欄位區分，並負責 build() 出 provider"""

    backend: str
    timeout_retries: int = 1  # 單句合成逾時的重試次數
    retry_backoff_s: float = 0.1
    max_concurrency: int = 2
    first_clause_min_chars: int = 4

    def build(self) -> "TTSProvider":
        raise NotImplementedError


class OpenAITTSConfig(TTSBackendConfig):
    """OpenAI TTS compatible"""

    backend: Literal["openai"] = "openai"
    api_key: str
    base_url: str = "https://api.openai.com/v1/audio/speech"
    model: str = "tts-1"
    voice: str = "nova"  # alloy / echo / fable / onyx / nova / shimmer
    response_format: str = "mp3"
    speed: float = 1.0

    def build(self) -> "TTSProvider":
        from hai.providers import OpenAITTS

        class _OpenAITTS(OpenAITTS):
            async def synthesize(self, text: str, response_format: Optional[str] = None) -> bytes:
                if response_format is None or response_format.lower() == self.response_format.lower():
                    return await super().synthesize(text)
                return await OpenAITTS(
                    name=self.name,
                    api_key=self.api_key,
                    base_url=self.base_url,
                    model=self.model,
                    voice=self.voice,
                    response_format=response_format.lower(),
                    speed=self.speed,
                    timeout=self.timeout,
                ).synthesize(text)

        return _OpenAITTS(
            name="waifu-tts",
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            voice=self.voice,
            response_format=self.response_format,
            speed=self.speed,
        )


class GPTSoVITSTTSConfig(TTSBackendConfig):
    """GPT-SoVITS local server"""

    backend: Literal["gptsovits"] = "gptsovits"
    base_url: str = "http://127.0.0.1:9880"
    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = "zh"
    text_lang: str = "zh"
    text_split_method: str = "cut5"
    batch_size: int = 1
    speed_factor: float = 1.0
    streaming_mode: int = 0  # 0=停用; 1=最佳品質; 2=中; 3=最快
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    timeout: float = 60.0

    def build(self) -> "TTSProvider":
        from hai.providers.gptsovits import GPTSoVITSTTS

        class _GPTSoVITSTTS(GPTSoVITSTTS):
            # GPT-SoVITS /tts always returns WAV; VoiceService reads response_format
            response_format: str = "wav"

            async def synthesize(self, text: str, response_format: Optional[str] = None) -> bytes:
                if response_format is not None and response_format.lower() != self.response_format:
                    raise ValueError(f"GPTSoVITSTTS only supports {self.response_format!r}, got {response_format!r}")
                return await super().synthesize(text)

        return _GPTSoVITSTTS(
            base_url=self.base_url,
            ref_audio_path=self.ref_audio_path,
            prompt_text=self.prompt_text,
            prompt_lang=self.prompt_lang,
            text_lang=self.text_lang,
            text_split_method=self.text_split_method,
            batch_size=self.batch_size,
            speed_factor=self.speed_factor,
            streaming_mode=self.streaming_mode,
            top_k=self.top_k,
            top_p=self.top_p,
            temperature=self.temperature,
            timeout=self.timeout,
        )


# 新增 TTS 後端：繼承 TTSBackendConfig、實作 build()，並加入此 Union
TTSConfig = Annotated[Union[OpenAITTSConfig, GPTSoVITSTTSConfig], Field(discriminator="backend")]


class DeepLConfig(BaseModel):
    """DeepL 翻譯設定（TTS 合成前自動翻譯）"""

    api_key: str
    target_lang: str = "JA"  # 目標語言，預設日文

    def build(self) -> "Translator":
        from waifu.voice.translator import DeepLTranslator

        return DeepLTranslator(api_key=self.api_key, target_lang=self.target_lang)


NarrationMode = Literal["skip_asterisks", "quotes_only", "all"]


class VoiceConfig(BaseModel):
    """語音功能設定（STT + TTS，皆可選）"""

    stt: Optional[STTConfig] = None
    tts: Optional[TTSConfig] = None  # [voice.tts] backend = "openai" | "gptsovits"（省略時為 openai）
    narration: NarrationMode = "skip_asterisks"
    lipsync_fps: int = 20  # 口型 viseme 取樣幀率
    translation: Optional[DeepLConfig] = None  # 設定後 TTS 前自動翻譯

    @model_validator(mode="before")
    @classmethod
    def _normalize_tts(cls, data: Any) -> Any:
        """
        tts.backend 省略時視為 openai；
        並轉換舊格式 tts_backend + tts / gptsovits_tts（DB 與 config.toml 同步後即寫回新格式）
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        backend = data.pop("tts_backend", None)
        legacy_gptsovits = data.pop("gptsovits_tts", None)
        tts = data.get("tts")
        if backend == "gptsovits" and isinstance(legacy_gptsovits, dict):
            data["tts"] = {**legacy_gptsovits, "backend": "gptsovits"}
        elif isinstance(tts, dict) and "backend" not in tts:
            data["tts"] = {**tts, "backend": backend or "openai"}
        return data


class HooksConfig(BaseModel):
    """內建 hook 開關"""

    emotion: bool = True  # 解析 [emotion:xxx] 並送出情緒事件（僅 live2d 請求）
    tts: bool = True  # 需同時設定 voice 的 TTS
    logging: bool = True
    rate_limit_rpm: Optional[int] = None  # 設定後啟用 per-conversation 限流


class HeartbeatEventConfig(BaseModel):
    """單一 heartbeat 事件的設定。"""

    event_name: str
    kind: Literal["llm", "greeting_pool", "mood"]
    prompt: Optional[str] = None  # kind=llm / mood 時使用
    pool: Optional[List[str]] = None  # kind=greeting_pool 時使用


class MoodBandConfig(BaseModel):
    name: str
    min_score: float
    interval_s: float


def _default_mood_bands() -> List[MoodBandConfig]:
    return [
        MoodBandConfig(name="excited", min_score=90, interval_s=300),
        MoodBandConfig(name="normal", min_score=80, interval_s=900),
        MoodBandConfig(name="low", min_score=60, interval_s=2700),
    ]


class MoodConfig(BaseModel):
    enabled: bool = False
    baseline: float = 80.0
    user_response: float = 5.0
    no_response: float = -10.0
    response_timeout_s: float = 60.0
    regression_per_min: float = 1.0
    bands: List[MoodBandConfig] = Field(default_factory=_default_mood_bands)
    prompt: str = "請根據上下文，自然地主動找使用者聊點什麼。"


# TODO: node_tokens: dict[str, str]
class WaifuNodeConfig(BaseModel):
    """Waifu-Node (本機電腦控制節點) 設定"""

    enabled: bool = True
    path: str = "/node"
    token: str = ""  # 空字串 = 不驗證
    invoke_timeout_ms: int = 10000
    ping_interval_s: int = 30


class WorkerConfig(BaseModel):
    name: str
    kind: Literal["claude_code", "codex", "command"]
    description: str = ""
    command: Optional[str] = None
    args: List[str] = Field(default_factory=list)
    cwd: Optional[str] = None
    timeout_s: int = 3600


class PermissionsConfig(BaseModel):
    owners: List[str] = []
    public_tools: List[str] = ["websearch", "webfetch"]
    source_tools: Dict[str, List[str]] = Field(default_factory=dict)
    confirm_tools: List[str] = ["shell", "write", "file_edit", "file_patch"]
    approval_timeout_s: float = 300


class WaifuConfig(BaseModel):
    gateway: GatewayConfig = GatewayConfig()
    permissions: PermissionsConfig = PermissionsConfig()
    context: ContextConfig = ContextConfig()
    memory: MemoryConfig = AutoMemoryConfig()  # [memory] backend = "auto" | "none" | "file" | "history_tree"
    hooks: HooksConfig = HooksConfig()
    mood: MoodConfig = MoodConfig()
    heartbeat: Optional[List[HeartbeatEventConfig]] = None  # None = 使用內建預設事件
    provider: ProviderConfig
    utility_provider: Optional[ProviderConfig] = None

    voice: Optional[VoiceConfig] = None  # None = 語音功能停用
    node: Optional[WaifuNodeConfig] = None  # None = 停用 waifu-node
    character: Optional[str] = None  # character name
    workers: List[WorkerConfig] = Field(default_factory=list)

    @field_validator("memory", mode="before")
    @classmethod
    def _migrate_memory(cls, data: Any) -> Any:
        return _normalize_memory(data)
