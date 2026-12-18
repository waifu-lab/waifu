import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Dict, Optional, cast

from waifu.config import MoodBandConfig, MoodConfig
from waifu_types import BaseHook, HookContext

_INTERNAL_SOURCES = frozenset({"heartbeat", "cron", "waifu_node"})


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


@dataclass
class MoodState:
    score: float
    last_updated: float
    last_interaction: float
    last_proactive: Optional[float] = None
    awaiting_response: bool = False


class MoodTracker:
    """Per-conversation mood score tracker with lazy regression toward baseline."""

    def __init__(self, config: MoodConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._config = config
        self._clock = clock
        self._bands = sorted(config.bands, key=lambda b: b.min_score, reverse=True)
        self._states: Dict[str, MoodState] = {}

    @property
    def config(self) -> MoodConfig:
        return self._config

    def _get_state(self, conversation_id: str, now: float) -> MoodState:
        state = self._states.get(conversation_id)
        if state is None:
            state = MoodState(score=_clamp(self._config.baseline), last_updated=now, last_interaction=now)
            self._states[conversation_id] = state
            return state

        elapsed_s = max(0.0, now - state.last_updated)
        if elapsed_s > 0.0 and self._config.regression_per_min > 0.0:
            delta = (elapsed_s / 60.0) * self._config.regression_per_min
            baseline = _clamp(self._config.baseline)
            if state.score > baseline:
                state.score = max(baseline, state.score - delta)
            elif state.score < baseline:
                state.score = min(baseline, state.score + delta)
            state.last_updated = now
        return state

    def _band_for(self, score: float) -> Optional[MoodBandConfig]:
        for band in self._bands:
            if score >= band.min_score:
                return band
        return None

    def score(self, conversation_id: str) -> float:
        return self._get_state(conversation_id, self._clock()).score

    def band(self, conversation_id: str) -> Optional[MoodBandConfig]:
        return self._band_for(self.score(conversation_id))

    def status(self, conversation_id: str) -> dict[str, Any]:
        state = self._get_state(conversation_id, self._clock())
        band = self._band_for(state.score)
        return {
            "conversation_id": conversation_id,
            "score": round(state.score, 2),
            "band": band.name if band is not None else "silent",
            "awaiting_response": state.awaiting_response,
        }

    def record_user_message(self, conversation_id: str) -> float:
        now = self._clock()
        state = self._get_state(conversation_id, now)
        if state.awaiting_response:
            state.score = _clamp(state.score + self._config.user_response)
            state.awaiting_response = False
        state.last_interaction = now
        state.last_updated = now
        return state.score

    def on_idle(self, conversation_id: str, *, idle_seconds: Optional[float] = None) -> bool:
        now = self._clock()
        state = self._get_state(conversation_id, now)
        if idle_seconds is not None:
            # 前端回報的閒置時間才是使用者實際的最後活動時間
            state.last_interaction = now - idle_seconds

        if state.awaiting_response:
            if now - cast(float, state.last_proactive) >= self._config.response_timeout_s:
                state.score = _clamp(state.score + self._config.no_response)
                state.awaiting_response = False
                state.last_updated = now
            return False

        band = self._band_for(state.score)
        if band is None:
            return False

        last_activity = (
            max(state.last_interaction, state.last_proactive)
            if state.last_proactive is not None
            else state.last_interaction
        )
        if now - last_activity < band.interval_s:
            return False

        state.last_proactive = now
        state.awaiting_response = True
        state.last_updated = now
        return True


class MoodHook(BaseHook):
    """Updates MoodTracker on user messages; ignores heartbeat and internal requests."""

    name = "mood"
    priority = 15

    def __init__(self, tracker: MoodTracker) -> None:
        self._tracker = tracker

    async def pre(self, ctx: HookContext) -> HookContext:
        if ctx.request.source not in _INTERNAL_SOURCES:
            self._tracker.record_user_message(ctx.request.conversation_id)
        return ctx


__all__ = ["MoodHook", "MoodState", "MoodTracker"]
