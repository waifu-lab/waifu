import json
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import make_request
from hai.providers.providers import TurnResult

from waifu.agent.context import ContextBuilder
from waifu.config import (
    AutoMemoryConfig,
    ContextConfig,
    GroupBatchConfig,
    PermissionsConfig,
    ProviderConfig,
    WaifuConfig,
)
from waifu.gateway.batcher import BufferedGroupMessage, GroupBatcher
from waifu.gateway.session import Session
from waifu.service.permission import PermissionService
from waifu.store import AppPaths, ConversationStore, Database, FileMemoryStore, HistoryTreeStore
from waifu.store.plan import PlanStore
from waifu.store.repositories.character import RelationshipRepository
from waifu.tool.memory import make_memory_tools
from waifu.waifu import Waifu
from waifu_types import (
    AssistantMessage,
    CharacterInfo,
    ConversationMode,
    HookContext,
    RequestMeta,
    Sender,
)


@pytest.mark.unit
def test_group_user_key_is_always_none_for_owner_and_member():
    permissions = PermissionService(PermissionsConfig(owners=["discord:discord:user:1", "telegram:telegram:user:1"]))

    owner_discord = make_request("hi", source="discord", user_id="discord:user:1")
    owner_discord.mode = ConversationMode.group
    assert permissions.is_owner(owner_discord) is True
    assert permissions.user_key(owner_discord) is None

    meta_owner = make_request("hi", source="discord", user_id="discord:user:99")
    meta_owner.mode = ConversationMode.group
    meta_owner.metadata[RequestMeta.OWNER] = True
    assert permissions.user_key(meta_owner) is None

    member_tg = make_request("hi", source="telegram", user_id="telegram:user:2")
    member_tg.mode = ConversationMode.group
    assert permissions.user_key(member_tg) is None


@pytest.mark.unit
def test_world_user_key_preserves_owner_and_stable_speaker():
    permissions = PermissionService(PermissionsConfig(owners=["vrchat:usr_owner"]))

    owner_req = make_request("hi", source="vrchat", user_id="usr_owner")
    owner_req.mode = ConversationMode.world
    assert permissions.user_key(owner_req) == "owner"

    guest_req = make_request("hi", source="vrchat", user_id="usr_yun")
    guest_req.mode = ConversationMode.world
    assert permissions.user_key(guest_req) == "vrchat:usr_yun"

    unstable_req = make_request("hi", source="vrchat", user_id="vrchat:voice")
    unstable_req.mode = ConversationMode.world
    unstable_req.sender = Sender(user_id="vrchat:voice", display_name="VRChat", stable=False)
    assert permissions.user_key(unstable_req) is None


@pytest.mark.unit
def test_context_builder_group_privacy_world_prefix_and_messaging_style(tmp_dir):
    db = Database(tmp_dir / "ctx.db")
    db.init()
    try:
        paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
        builder = ContextBuilder(
            ContextConfig(),
            RelationshipRepository(),
            PlanStore(),
            ConversationStore(),
            paths=paths,
        )

        def build_layers(source: str, mode: ConversationMode, display_name: str = "Alice", user_id: str = "u1"):
            req = make_request(
                "hello", conversation_id="room:1", source=source, user_id=user_id, display_name=display_name
            )
            req.mode = mode
            ctx = HookContext(request=req, session=Session(conversation_id="room:1"), messages=[])
            layers = builder.build_system_prompt_layers(ctx)
            cm = builder.build_context_manager(ctx)
            return layers, cm

        # Discord group: privacy rule + messaging style in output_discipline, speaker prefix on message
        dc_group_layers, dc_group_cm = build_layers("discord", ConversationMode.group)
        dc_group_out = "\n".join(dc_group_layers.output_discipline)
        assert "公開" in dc_group_out and "私訊" in dc_group_out
        assert "Markdown" in dc_group_out and "一兩句" in dc_group_out
        assert dc_group_cm.history[-1].content == [{"type": "text", "text": "[Alice]: hello"}]

        # Telegram direct: messaging style present, NO group privacy rule, NO speaker prefix
        tg_dm_layers, tg_dm_cm = build_layers("telegram", ConversationMode.direct)
        tg_dm_out = "\n".join(tg_dm_layers.output_discipline)
        assert "Markdown" in tg_dm_out and "一兩句" in tg_dm_out
        assert "公開" not in tg_dm_out
        assert tg_dm_cm.history[-1].content == [{"type": "text", "text": "hello"}]

        # VRChat world: speaker prefix present, NO group privacy rule, NO messaging style
        vr_layers, vr_cm = build_layers("vrchat", ConversationMode.world, display_name="小雲", user_id="usr_yun")
        vr_out = "\n".join(vr_layers.output_discipline)
        assert "公開" not in vr_out
        assert "Markdown" not in vr_out
        assert vr_cm.history[-1].content == [{"type": "text", "text": "[小雲]: hello"}]

        # WebSocket session: NO group privacy rule, NO messaging style
        ws_layers, _ = build_layers("websocket", ConversationMode.session)
        ws_out = "\n".join(ws_layers.output_discipline)
        assert "公開" not in ws_out
        assert "Markdown" not in ws_out

        # Prompt cache stability: behavior_rules and identity are identical across platforms/modes
        assert (
            dc_group_layers.behavior_rules
            == tg_dm_layers.behavior_rules
            == vr_layers.behavior_rules
            == ws_layers.behavior_rules
        )
        assert dc_group_layers.identity == tg_dm_layers.identity == vr_layers.identity == ws_layers.identity

        # Same Discord group across different speakers: the system prompt is identical
        bob_layers, _ = build_layers("discord", ConversationMode.group, display_name="Bob", user_id="u2")
        assert dc_group_layers.render() == bob_layers.render()
        assert "User: Alice (u1)" in dc_group_layers.render_runtime()
        assert "User: Bob (u2)" in bob_layers.render_runtime()
    finally:
        db.close()


@pytest.mark.unit
async def test_group_batcher_records_each_speaker_without_attributing_to_first(tmp_dir):
    dispatched = []

    async def dispatch_fn(req):
        dispatched.append(req)

    async def select_all(lines, _limit):
        return list(range(len(lines)))

    batcher = GroupBatcher(
        GroupBatchConfig(enabled=True, window_s=60, max_reply=5, prefix="#", max_buffer=30),
        selector=select_all,
        dispatch_fn=dispatch_fn,
    )
    try:
        owner = Sender(user_id="discord:user:1", display_name="主人")
        xiaoming = Sender(user_id="discord:user:2", display_name="小明")
        batcher.add(
            BufferedGroupMessage(
                conversation_id="discord:channel:10",
                source="discord",
                sender=owner,
                content="早安",
                reply_fn=AsyncMock(),
            )
        )
        batcher.add(
            BufferedGroupMessage(
                conversation_id="discord:channel:10",
                source="discord",
                sender=xiaoming,
                content="我對花生過敏",
                reply_fn=AsyncMock(),
            )
        )

        req = await batcher.flush("discord:channel:10")
        assert req is not None
        assert req.mode == ConversationMode.group
        # 多人批次不可歸屬給第一個人（避免主人權限與身分外洩到其他人的訊息）
        assert req.sender.user_id != owner.user_id
        assert req.sender.stable is False
        permissions = PermissionService(PermissionsConfig(owners=["discord:discord:user:1"]))
        assert permissions.is_owner(req) is False
        assert permissions.user_key(req) is None
        assert req.metadata[RequestMeta.BATCH_MESSAGES] == [
            {"user_id": "discord:user:1", "display_name": "主人", "content": "早安"},
            {"user_id": "discord:user:2", "display_name": "小明", "content": "我對花生過敏"},
        ]

        # ContextBuilder 不重複加前綴，且 Current Context 列出所有說話者
        db = Database(tmp_dir / "batch.db")
        db.init()
        try:
            builder = ContextBuilder(
                ContextConfig(),
                RelationshipRepository(),
                PlanStore(),
                ConversationStore(),
                paths=AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config"),
            )
            ctx = HookContext(request=req, session=Session(conversation_id=req.conversation_id), messages=[])
            sp = builder.build_system_prompt_layers(ctx).render_runtime()
            cm = builder.build_context_manager(ctx)
            assert cm.history[-1].content == [
                {"type": "text", "text": "[群組訊息]\n[主人]: 早安\n[小明]: 我對花生過敏"}
            ]
            assert "主人 (discord:user:1)" in sp and "小明 (discord:user:2)" in sp
        finally:
            db.close()

        # HistoryTree 群組文件逐則記錄說話者，且不寫個人 profile
        captured = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={"status": "ok"})

        store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
        ctx = HookContext(
            request=req,
            session=Session(conversation_id=req.conversation_id),
            messages=[],
            character=CharacterInfo(name="Shuvi"),
            user_key=permissions.user_key(req),
            new_messages=[AssistantMessage(content="早安，知道了！")],
            response="早安，知道了！",
        )
        await store.save_for_context(ctx, req.conversation_id, [])
        assert len(captured) == 1
        doc = captured[0]
        assert doc["scope"] == "discord_channel_10"
        assert "profile" not in doc
        assert "User (主人): 早安" in doc["text"]
        assert "User (小明): 我對花生過敏" in doc["text"]
        assert "User (主人): [群組訊息]" not in doc["text"]
    finally:
        await batcher.stop()


@pytest.mark.unit
async def test_group_memory_tools_do_not_touch_personal_scopes():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params)))
        return httpx.Response(404, json={"detail": "not found"})

    permissions = PermissionService(PermissionsConfig(owners=["discord:discord:user:1"]))
    req = make_request("forget", conversation_id="discord:channel:9", source="discord", user_id="discord:user:1")
    req.mode = ConversationMode.group
    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    tools = {
        t.name: t
        for t in make_memory_tools(
            store,
            req.conversation_id,
            character_name="Shuvi",
            user_key=permissions.user_key(req),
        )
    }
    await tools["memory_forget"].invoke('{"fact_id": "f-9"}')
    scopes = [params.get("scope") for _, _, params in seen]
    assert scopes == ["discord_channel_9", "char_Shuvi"]
    assert all(not s.startswith(("user_", "rel_")) for s in scopes)


@pytest.mark.offline
async def test_group_excludes_personal_memory_for_owner_and_member(tmp_dir, monkeypatch):
    """W4 驗收：主人與一般成員在群組各說一句話，prompt 無個人記憶、也無個人檔案寫入。"""
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="fake", model="fake"),
        memory=AutoMemoryConfig(),
        permissions=PermissionsConfig(owners=["discord:discord:user:1"]),
    )
    w = Waifu(config, paths=paths, localmode=True)
    calls = []

    async def record(messages, tools=None, system_prompt=None, on_chunk=None):
        del tools, on_chunk
        calls.append((system_prompt, messages))
        return TurnResult(
            content="收到",
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 10, "output": 5, "total": 15},
        )

    monkeypatch.setattr(w._provider, "call_once", record)
    try:
        assert isinstance(w._memory_hook.store, FileMemoryStore)
        card = w.character_service.create_from_card({"name": "花火", "description": "陪伴角色"})
        w.character_service.activate(card["id"])

        # 預先建立主人與一般成員的關係筆記與檔案記憶
        w.character_service.get_relationship(card["id"], "owner", "主人")
        w.character_service.update_relationship(card["id"], "owner", notes="主人的秘密筆記")
        w.character_service.get_relationship(card["id"], "discord:discord:user:2", "小明")
        w.character_service.update_relationship(card["id"], "discord:discord:user:2", notes="小明的秘密筆記")

        users_dir = paths.memory_dir / "_users"
        users_dir.mkdir(parents=True, exist_ok=True)
        (users_dir / "owner.md").write_text("# Memory: owner\n\n## 記住的事\n主人怕黑\n", encoding="utf-8")

        owner_req = make_request(
            "大家好",
            conversation_id="discord:channel:77",
            source="discord",
            user_id="discord:user:1",
            display_name="主人",
        )
        owner_req.mode = ConversationMode.group
        owner_req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True

        member_req = make_request(
            "我對花生過敏",
            conversation_id="discord:channel:77",
            source="discord",
            user_id="discord:user:2",
            display_name="小明",
        )
        member_req.mode = ConversationMode.group
        member_req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True

        await w.gateway.dispatch_and_wait(owner_req)
        await w.gateway.dispatch_and_wait(member_req)

        assert len(calls) == 2
        for system_prompt, _messages in calls:
            assert "主人的秘密筆記" not in system_prompt
            assert "小明的秘密筆記" not in system_prompt
            assert "主人怕黑" not in system_prompt
            assert "公開" in system_prompt and "私訊" in system_prompt
            assert "Markdown" in system_prompt and "一兩句" in system_prompt

        # 一般成員在群組發言不應建立個人檔案
        assert not (users_dir / "discord_discord_user_2.md").exists()
        assert {p.name for p in users_dir.iterdir()} == {"owner.md"}
    finally:
        await w.stop()
