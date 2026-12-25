import asyncio
import inspect

import pytest
from conftest import make_request
from hai.providers.providers import ProviderText, TurnResult

from waifu.agent.utilai import UtilityAI
from waifu.config import GroupBatchConfig, MoodConfig, PermissionsConfig
from waifu.gateway.batcher import BufferedGroupMessage, GroupBatcher
from waifu.gateway.core import GatewayCore
from waifu.gateway.session import Session
from waifu.service.approval import ApprovalService
from waifu.service.mood import MoodHook, MoodTracker
from waifu.service.permission import PermissionService
from waifu_types import ConversationMode, HookContext, IncomingRequest, OutgoingResponse, RequestMeta, Sender

pytestmark = pytest.mark.unit


class FakeProvider(ProviderText):
    def __init__(self, handler) -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._handler = handler
        self.calls: list[dict] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        entry = {"messages": messages, "tools": tools, "system_prompt": system_prompt, "on_chunk": on_chunk}
        self.calls.append(entry)
        res = self._handler(entry, len(self.calls))
        if inspect.isawaitable(res):
            return await res
        return res


def _turn(content: str) -> TurnResult:
    return TurnResult(content=content, tool_calls=[], finish_reason="stop", usage={"input": 1, "output": 1, "total": 2})


def test_mood_bands_response_timeout_and_lazy_regression():
    now = [1000.0]
    tracker = MoodTracker(MoodConfig(enabled=True), clock=lambda: now[0])

    assert tracker.status("c1") == {
        "conversation_id": "c1",
        "score": 80.0,
        "band": "normal",
        "awaiting_response": False,
    }

    # Normal band requires 900s idle
    now[0] += 899.0
    assert tracker.on_idle("c1") is False
    now[0] += 1.0
    assert tracker.on_idle("c1") is True
    assert tracker.status("c1")["awaiting_response"] is True

    # User responds -> +5 (85)
    now[0] += 10.0
    assert tracker.record_user_message("c1") == 85.0
    assert tracker.status("c1")["awaiting_response"] is False

    # Lazy regression toward baseline (80) at 1/min: 2 min -> 83
    now[0] += 120.0
    assert tracker.score("c1") == 83.0
    # Wait another 10 min -> stops at baseline 80
    now[0] += 600.0
    assert tracker.score("c1") == 80.0

    # Timeout with no response -> -10 (70, low band = 2700s)
    now[0] += 900.0
    assert tracker.on_idle("c1") is True
    now[0] += 30.0
    assert tracker.on_idle("c1") is False  # still waiting (< 60s)
    now[0] += 30.0
    assert tracker.on_idle("c1") is False  # timed out -> -10
    assert tracker.status("c1")["score"] == 70.0
    assert tracker.status("c1")["band"] == "low"
    assert tracker.status("c1")["awaiting_response"] is False

    # Low band interval is 2700s (from last_proactive)
    now[0] += 100.0
    assert tracker.on_idle("c1") is False


def test_mood_excited_interval_clamping_and_silent_band():
    now = [0.0]
    tracker = MoodTracker(
        MoodConfig(enabled=True, baseline=95, user_response=10, no_response=-40, regression_per_min=0),
        clock=lambda: now[0],
    )
    assert tracker.status("c1")["band"] == "excited"
    now[0] = 300.0
    assert tracker.on_idle("c1") is True

    # Clamps at 100
    assert tracker.record_user_message("c1") == 100.0

    # Drop below 60 -> silent, no longer initiates speech
    now[0] += 300.0
    assert tracker.on_idle("c1") is True
    now[0] += 60.0
    assert tracker.on_idle("c1") is False  # 100 - 40 = 60 (low)
    now[0] += 2700.0
    assert tracker.on_idle("c1") is True
    now[0] += 60.0
    assert tracker.on_idle("c1") is False  # 60 - 40 = 20 (silent)
    assert tracker.status("c1")["score"] == 20.0
    assert tracker.status("c1")["band"] == "silent"
    now[0] += 10000.0
    assert tracker.on_idle("c1") is False


async def test_mood_hook_ignores_heartbeat_and_counts_user():
    now = [0.0]
    tracker = MoodTracker(MoodConfig(enabled=True, regression_per_min=0), clock=lambda: now[0])
    hook = MoodHook(tracker)

    assert tracker.on_idle("c1", idle_seconds=900) is True
    assert tracker.status("c1")["awaiting_response"] is True

    hb_req = make_request("proactive", conversation_id="c1", source="heartbeat")
    await hook.pre(HookContext(request=hb_req, session=Session("c1"), messages=[]))
    assert tracker.score("c1") == 80.0
    assert tracker.status("c1")["awaiting_response"] is True

    user_req = make_request("hey!", conversation_id="c1", source="websocket")
    await hook.pre(HookContext(request=user_req, session=Session("c1"), messages=[]))
    assert tracker.score("c1") == 85.0
    assert tracker.status("c1")["awaiting_response"] is False


async def test_group_batcher_selection_merge_and_empty_result():
    dispatched: list[IncomingRequest] = []

    async def dispatch_fn(req: IncomingRequest) -> None:
        dispatched.append(req)

    answers = iter(["[0, 2]", "[]"])
    utility = UtilityAI(FakeProvider(lambda _c, _n: _turn(next(answers))))
    batcher = GroupBatcher(
        GroupBatchConfig(enabled=True, window_s=60, max_reply=3, prefix="#", max_buffer=30),
        selector=lambda lines, limit: utility.select_group_messages(lines, max_reply=limit),
        dispatch_fn=dispatch_fn,
    )
    try:

        def reply_a(*_a, **_kw):
            return None

        for name, text in (("Alice", "hello"), ("Bob", "noise"), ("Carol", "question?")):
            batcher.add(
                BufferedGroupMessage(
                    conversation_id="discord:channel:1",
                    source="discord",
                    sender=Sender(user_id=f"u:{name}", display_name=name),
                    content=text,
                    reply_fn=reply_a,
                )
            )

        req = await batcher.flush("discord:channel:1")
        assert req is not None
        assert len(dispatched) == 1
        assert req.content == "[群組訊息]\n[Alice]: hello\n[Carol]: question?"
        assert req.sender == Sender(user_id="discord:group_batch", display_name="Alice, Carol", stable=False)
        assert req.metadata[RequestMeta.PRIORITY] == "low"
        assert req.metadata[RequestMeta.BATCH_MESSAGES] == [
            {"user_id": "u:Alice", "display_name": "Alice", "content": "hello"},
            {"user_id": "u:Carol", "display_name": "Carol", "content": "question?"},
        ]
        assert req.mode == ConversationMode.group

        # Empty selection -> no dispatch
        batcher.add(
            BufferedGroupMessage(
                conversation_id="discord:channel:1",
                source="discord",
                sender=Sender(user_id="u:Dan", display_name="Dan"),
                content="meh",
                reply_fn=reply_a,
            )
        )
        assert await batcher.flush("discord:channel:1") is None
        assert len(dispatched) == 1
    finally:
        await batcher.stop()


async def test_group_batcher_buffer_cap_prefix_clear_and_disabled():
    async def noop_select(_lines, _limit):
        return [0]

    async def noop_dispatch(_req):
        return None

    def msg(text: str) -> BufferedGroupMessage:
        return BufferedGroupMessage(
            conversation_id="discord:channel:2",
            source="discord",
            sender=Sender(user_id="u:1", display_name="Alice"),
            content=text,
            reply_fn=lambda *_a, **_kw: None,
        )

    batcher = GroupBatcher(
        GroupBatchConfig(enabled=True, window_s=60, max_reply=2, prefix="#", max_buffer=2),
        selector=noop_select,
        dispatch_fn=noop_dispatch,
    )
    try:
        # max_buffer=2 drops oldest
        assert batcher.handle_group(msg("m1"), direct_trigger=False) is None
        assert batcher.handle_group(msg("m2"), direct_trigger=False) is None
        assert batcher.handle_group(msg("m3"), direct_trigger=False) is None
        assert [m.content for m in batcher.pending("discord:channel:2")] == ["m2", "m3"]

        # prefix strips prefix and clears pending batch
        assert batcher.handle_group(msg("# urgent"), direct_trigger=False) == "urgent"
        assert batcher.pending("discord:channel:2") == []

        # @bot / direct_trigger clears pending batch and dispatches immediately
        assert batcher.handle_group(msg("buffered"), direct_trigger=False) is None
        assert len(batcher.pending("discord:channel:2")) == 1
        assert batcher.handle_group(msg("@bot hi"), direct_trigger=True) == "@bot hi"
        assert batcher.pending("discord:channel:2") == []
    finally:
        await batcher.stop()

    disabled = GroupBatcher(
        GroupBatchConfig(enabled=False, prefix="#"),
        selector=noop_select,
        dispatch_fn=noop_dispatch,
    )
    assert disabled.handle_group(msg("plain"), direct_trigger=False) is None
    assert disabled.handle_group(msg("#hello"), direct_trigger=False) is None
    assert disabled.pending("discord:channel:2") == []
    assert disabled.handle_group(msg("@bot hi"), direct_trigger=True) == "@bot hi"


def _lane_core(handler):
    cfg = PermissionsConfig()
    return GatewayCore(
        PermissionService(cfg), ApprovalService(cfg.approval_timeout_s), dispatch_handler=handler
    )


async def test_lane_normal_drops_queued_low_and_interrupts_active_low():
    low1_started = asyncio.Event()
    executed: list[str] = []
    cancelled: list[str] = []

    async def handler(req: IncomingRequest) -> OutgoingResponse:
        executed.append(req.content)
        if req.content == "low-1":
            low1_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.append(req.content)
                raise
        return OutgoingResponse(
            request_id=req.request_id, conversation_id=req.conversation_id, source="test", content=req.content
        )

    core = _lane_core(handler)
    low1 = make_request("low-1", conversation_id="room:p")
    low1.metadata[RequestMeta.PRIORITY] = "low"
    low2 = make_request("low-2", conversation_id="room:p")
    low2.metadata[RequestMeta.PRIORITY] = "low"
    normal = make_request("normal", conversation_id="room:p")

    low1_task = asyncio.create_task(core.dispatch_and_wait(low1))
    await low1_started.wait()
    low2_task = asyncio.create_task(core.dispatch_and_wait(low2))
    await asyncio.sleep(0)

    response = await core.dispatch_and_wait(normal)
    assert response.content == "normal"

    with pytest.raises(asyncio.CancelledError):
        await low1_task
    with pytest.raises(asyncio.CancelledError):
        await low2_task

    assert cancelled == ["low-1"]
    assert executed == ["low-1", "normal"]


async def test_lane_low_does_not_preempt_normal():
    normal1_started = asyncio.Event()
    release_normal1 = asyncio.Event()
    executed: list[str] = []

    async def handler(req: IncomingRequest) -> OutgoingResponse:
        executed.append(req.content)
        if req.content == "normal-1":
            normal1_started.set()
            await release_normal1.wait()
        return OutgoingResponse(
            request_id=req.request_id, conversation_id=req.conversation_id, source="test", content=req.content
        )

    core = _lane_core(handler)
    n1 = make_request("normal-1", conversation_id="room:n")
    n2 = make_request("normal-2", conversation_id="room:n")
    low = make_request("low-1", conversation_id="room:n")
    low.metadata[RequestMeta.PRIORITY] = "low"

    t1 = asyncio.create_task(core.dispatch_and_wait(n1))
    await normal1_started.wait()
    t2 = asyncio.create_task(core.dispatch_and_wait(n2))
    t3 = asyncio.create_task(core.dispatch_and_wait(low))
    await asyncio.sleep(0)

    release_normal1.set()
    results = await asyncio.gather(t1, t2, t3)
    assert [r.content for r in results] == ["normal-1", "normal-2", "low-1"]
    assert executed == ["normal-1", "normal-2", "low-1"]
