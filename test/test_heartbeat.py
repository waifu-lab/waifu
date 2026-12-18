import asyncio
from unittest.mock import AsyncMock

import pytest
from conftest import make_request

from waifu.config import HeartbeatEventConfig, MoodConfig
from waifu.heartbeat import HeartbeatHandler, HeartbeatManager
from waifu.service.mood import MoodTracker
from waifu_types import Event, EventName, OutgoingResponse

pytestmark = pytest.mark.unit


def _lifecycle(name):
    return [
        Event(event=EventName.HEARTBEAT_STARTED, data={"event": name}),
        Event(event=EventName.HEARTBEAT_FINISHED, data={"event": name}),
    ]


async def test_start_reserves_session_before_background_task_runs():
    dispatch = AsyncMock()
    reply = AsyncMock()
    manager = HeartbeatManager(dispatch_fn=dispatch, is_paused=lambda: False)

    first = manager.start("pet", {}, "s", "c", reply)
    assert manager.start("pet", {}, "s", "c", reply) is None
    finished = manager.interrupt("s")
    assert finished is not None
    await first
    assert await finished
    dispatch.assert_not_called()
    assert [call.kwargs["event"] for call in reply.await_args_list] == _lifecycle("pet")
    await manager.dispatch("pet", {}, "s", "c", reply)
    dispatch.assert_awaited_once()


async def test_dispatch_is_bound_to_session_independently_of_sender():
    class CustomHandler(HeartbeatHandler):
        async def handle(self, _name, _data, _token, conversation_id, reply_fn, dispatch, request_id):
            request = make_request("hi", user_id="another-user", conversation_id=conversation_id)
            request.request_id = request_id
            request.reply_fn = reply_fn
            await dispatch(request)

    started = asyncio.Event()

    async def generate(_request):
        started.set()
        await asyncio.Event().wait()

    dispatch = AsyncMock(side_effect=generate)
    manager = HeartbeatManager(dispatch_fn=dispatch, is_paused=lambda: False)
    manager.register("custom", CustomHandler())
    task = manager.start("custom", {}, "session", "room", AsyncMock())
    await asyncio.wait_for(started.wait(), 2)
    finished = manager.interrupt("session")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await finished == dispatch.await_args.args[0].request_id


@pytest.mark.parametrize("name", ["pet", "greet", "idle"])
async def test_single_heartbeat_per_session_across_kinds(name):
    manager = HeartbeatManager(
        dispatch_fn=AsyncMock(),
        is_paused=lambda: False,
        events=[
            HeartbeatEventConfig(event_name="greet", kind="greeting_pool", pool=["hi"]),
            HeartbeatEventConfig(event_name="pet", kind="llm", prompt="pet"),
            HeartbeatEventConfig(event_name="idle", kind="mood"),
        ],
        mood_tracker=MoodTracker(MoodConfig(enabled=True)),
    )
    started = asyncio.Event()
    release = asyncio.Event()
    events = []

    async def hold(_response=None, *, event=None, **_kwargs):
        if event is not None:
            events.append(event)
            if event.event == EventName.HEARTBEAT_STARTED:
                started.set()
                await release.wait()

    first = asyncio.create_task(manager.dispatch(name, {"idle_seconds": 901}, "a", "room", hold))
    await asyncio.wait_for(started.wait(), 2)
    ignored = AsyncMock()
    await manager.dispatch("pet", {}, "a", "other", ignored)
    ignored.assert_not_called()
    other = AsyncMock()
    await manager.dispatch("pet", {}, "b", "room", other)
    assert [call.kwargs["event"] for call in other.await_args_list] == _lifecycle("pet")
    release.set()
    await first
    await manager.dispatch("pet", {}, "a", "room", hold)
    assert events == _lifecycle(name) + _lifecycle("pet")


async def test_handler_error_finishes_and_releases_session():
    manager = HeartbeatManager(dispatch_fn=AsyncMock(side_effect=[ValueError("boom"), None]), is_paused=lambda: False)
    events = []

    def reply(*, event):
        events.append(event)

    with pytest.raises(ValueError, match="boom"):
        await manager.dispatch("pet", {}, "s", "c", reply)
    await manager.dispatch("pet", {}, "s", "c", reply)
    assert events == _lifecycle("pet") * 2


async def test_interrupt_blocks_late_replies_but_finishes():
    started = asyncio.Event()

    async def dispatch(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            for name in (EventName.EMOTION, EventName.AUDIO, EventName.SUBTITLE):
                await request.reply_event(Event(event=name))
            await request.reply(
                OutgoingResponse(
                    request_id=request.request_id,
                    conversation_id=request.conversation_id,
                    source=request.source,
                    content="late",
                )
            )

    manager = HeartbeatManager(dispatch_fn=dispatch, is_paused=lambda: False)
    reply = AsyncMock()
    task = asyncio.create_task(manager.dispatch("pet", {}, "s", "c", reply))
    await asyncio.wait_for(started.wait(), 2)
    manager.interrupt("s")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [call.kwargs["event"] for call in reply.await_args_list] == _lifecycle("pet")


async def test_ignored_events_are_silent():
    paused = True
    manager = HeartbeatManager(
        dispatch_fn=AsyncMock(),
        is_paused=lambda: paused,
        events=[
            HeartbeatEventConfig(event_name="pet", kind="llm"),
            HeartbeatEventConfig(event_name="empty", kind="greeting_pool", pool=[]),
            HeartbeatEventConfig(event_name="idle", kind="mood"),
        ],
        mood_tracker=MoodTracker(MoodConfig(enabled=True)),
    )
    reply = AsyncMock()
    await manager.dispatch("pet", {}, "s", "c", reply)
    paused = False
    await manager.dispatch("unknown", {}, "s", "c", reply)
    await manager.dispatch("empty", {}, "s", "c", reply)
    await manager.dispatch("idle", {"idle_seconds": 1}, "s", "c", reply)
    reply.assert_not_called()
