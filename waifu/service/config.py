from typing import Any, Callable, Optional

from waifu.agent.context import ContextBuilder
from waifu.agent.runner import AgentRunner
from waifu.config.sync import ConfigSync, flatten
from waifu.store.repositories.config import AppConfigRepository


class AppConfigService:
    _HOT_KEYS = {
        "character",
        "provider.model",
        "provider.temperature",
        "provider.max_tokens",
        "provider.reasoning_effort",
        "context.builtin_prompt",
        "context.system_prompt_template",
        "context.max_history_messages",
        "context.history_strategy",
    }

    def __init__(
        self,
        repo: AppConfigRepository,
        context_builder: ContextBuilder,
        agent_runner: AgentRunner,
        sync: ConfigSync,
        on_character_change: Callable[[Optional[str]], None],
    ) -> None:
        self._repo = repo
        self._cb = context_builder
        self._ar = agent_runner
        self._sync = sync
        self._on_character_change = on_character_change

    def get_all(self) -> dict:
        return self._repo.get_all()

    def get(self, key: str, default: Any = None) -> Any:
        return self._repo.get(key, default)

    def set(self, key: str, value: Any) -> dict:
        if key == "character" and value == "":
            value = None
        config = self._sync.set(key, value)
        result: dict = {"key": key, "status": "saved", "path": str(self._sync.path)}
        if key in self._HOT_KEYS:
            self._apply_hot(key, flatten(config.model_dump()).get(key))
        else:
            result["note"] = "requires restart"
        return result

    def _apply_hot(self, key: str, value: Any) -> None:
        if key == "character":
            self._on_character_change(value)
            return
        section, field = key.split(".", 1)
        if section == "context":
            setattr(self._cb.config, field, value)
        elif section == "provider":
            setattr(self._ar.provider, field, value)
