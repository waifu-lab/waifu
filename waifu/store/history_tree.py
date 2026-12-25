from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote

import httpx

from waifu.logger import logger
from waifu_types import AssistantMessage, BaseMessage, CharacterInfo, HookContext, RequestMeta, SystemMessage

_MEMORY_MARKER = "[history_tree_memory]"
_SCOPE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")


def _dump_for_log(payload: Any) -> str:
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except TypeError:
        return str(payload)


def _safe_scope(key: str) -> str:
    """把任意識別碼轉成合法 scope；含非 ASCII（如中文名）時加短 hash 避免碰撞。"""
    cleaned = _SCOPE_UNSAFE_RE.sub("_", key).strip("._")
    if _NON_ASCII_RE.search(key):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned}_{digest}" if cleaned else digest
    return cleaned or "document"


def _character_scope(name: str) -> str:
    return _safe_scope(f"char_{name}")


def _safe_document_name(key: str) -> str:
    cleaned = _safe_scope(key)
    if not cleaned.endswith(".md"):
        cleaned = f"{cleaned}.md"
    return cleaned


def _describe_request_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        body = response.text.strip().replace("\n", " ")
        if len(body) > 240:
            body = body[:237] + "..."
        suffix = f"; body={body}" if body else ""
        return f"{type(exc).__name__}: {response.status_code} {response.reason_phrase}{suffix}"

    if isinstance(exc, httpx.TimeoutException):
        request = getattr(exc, "request", None)
        method = getattr(request, "method", "request")
        url = getattr(request, "url", "?")
        return f"{type(exc).__name__}: timed out calling {method} {url}"

    detail = str(exc).strip()
    if detail:
        return f"{type(exc).__name__}: {detail}"
    return type(exc).__name__


def _message_text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                chunks.append(str(part["text"]).strip())
        return "\n".join(filter(None, chunks))
    return str(content).strip()


def _format_fact_line(fact: Dict[str, Any]) -> str:
    fact_id = fact.get("id")
    subject = fact.get("subject") or "?"
    predicate = fact.get("predicate") or "related_to"
    obj = fact.get("object") or "?"
    description = (fact.get("description") or "").strip()
    status = fact.get("status")
    prefix = f"[{fact_id}] " if fact_id else ""
    line = f"- {prefix}{subject} {predicate} {obj}"
    if description:
        line = f"{line}: {description}"
    if status:
        line = f"{line} ({status})"
    return line


def _format_entity_line(entity: Dict[str, Any]) -> str:
    name = entity.get("name") or entity.get("id") or "unknown"
    entity_type = entity.get("type") or entity.get("entity_type")
    description = entity.get("description")
    extra = f" ({entity_type})" if entity_type else ""
    return f"- {name}{extra}: {description}" if description else f"- {name}{extra}"


def _format_chunk_line(chunk: Dict[str, Any]) -> Optional[str]:
    text = str(chunk.get("content") or chunk.get("text") or "").strip()
    if not text:
        return None
    if len(text) > 280:
        text = text[:277] + "..."
    source = chunk.get("source")
    return f"- {text} [source: {source}]" if source else f"- {text}"


def render_query_summary(payload: Dict[str, Any]) -> str:
    lines: List[str] = []

    facts = payload.get("facts") or []
    if facts:
        lines.append("## Relevant Facts")
        lines.extend(_format_fact_line(fact) for fact in facts[:8])
        lines.append("")

    entities = payload.get("entities") or []
    if entities:
        lines.append("## Relevant Entities")
        lines.extend(_format_entity_line(entity) for entity in entities[:8])
        lines.append("")

    chunks = payload.get("chunks") or []
    chunk_lines = [line for chunk in chunks[:4] if (line := _format_chunk_line(chunk))]
    if chunk_lines:
        lines.append("## Supporting Excerpts")
        lines.extend(chunk_lines)

    return "\n".join(lines).strip()


def _profile_scopes(ctx: HookContext) -> tuple[str | None, tuple[str, str] | None]:
    user_key = ctx.user_key
    if user_key is None or (ctx.character is not None and ctx.character.memory_mode == "story"):
        return None, None
    traits = _safe_scope(f"user_{user_key}")
    if ctx.character is None:
        return traits, None
    return traits, (_safe_scope(f"rel_{ctx.character.name}_{user_key}"), ctx.character.name)


def _render_profile_summary(payload: Dict[str, Any], field: str) -> str:
    facts = payload.get(field, [])
    if not facts:
        return ""
    heading = "## User Traits" if field == "traits" else "## Relationship"
    return "\n".join([heading, *map(_format_fact_line, facts)])


def _render_turn_document(
    ctx: HookContext,
    *,
    memory_key: str,
    assistant_messages: Iterable[BaseMessage],
) -> str:
    now = datetime.now(timezone.utc).isoformat()
    batch = ctx.request.metadata.get(RequestMeta.BATCH_MESSAGES)
    lines = [
        "## Metadata",
        f"- memory_key: {memory_key}",
        f"- recorded_at: {now}",
    ]
    if batch:
        speakers = ", ".join(dict.fromkeys(f"{m['display_name']} ({m['user_id']})" for m in batch))
        lines.append(f"- speakers: {speakers}")
    else:
        lines.extend(
            [
                f"- user_id: {ctx.request.sender.user_id}",
                f"- display_name: {ctx.request.sender.display_name}",
            ]
        )
    if ctx.character is not None:
        lines.append(f"- character: {ctx.character.name}")

    lines.extend(["", "## Dialogue"])
    if batch:
        for item in batch:
            lines.append(f"User ({item['display_name']}): {item['content'].strip()}")
    else:
        lines.append(f"User ({ctx.request.sender.display_name}): {ctx.request.content.strip()}")

    for message in assistant_messages:
        text = _message_text(message)
        if text:
            lines.append(f"Assistant: {text}")

    return "\n".join(lines).strip() + "\n"


def _character_memory(ctx: HookContext) -> tuple[CharacterInfo, Dict[str, Any]] | None:
    """自主回合 + companion 角色時回傳 (character, world)；否則 None（story 模式不用）。"""
    character = ctx.character
    if character is None or character.memory_mode == "story":
        return None
    if not ctx.request.metadata.get(RequestMeta.AUTONOMOUS):
        return None
    return character, (ctx.request.metadata.get(RequestMeta.WORLD) or {})


# 查詢類工具：只讀、不改變世界狀態、不與人互動。其餘工具呼叫都算「做了事」。
# 用後綴比對相容 vrchat_ 前綴（如 vrchat_snapshot）與無前綴（如 memory_search）。
_QUERY_ONLY_TOOLS = frozenset(
    {
        "snapshot",
        "status",
        "detect_people",
        "pixel_to_world",
        "social_query",
        "memory_search",
    }
)


def _is_query_only_tool(name: str) -> bool:
    if name.startswith("vrchat_"):
        name = name[len("vrchat_"):]
    return name in _QUERY_ONLY_TOOLS


def _turn_did_something(ctx: HookContext) -> bool:
    """這輪是否真的做了事：呼叫了非查詢工具，或對人說了話。"""
    for message in ctx.new_messages:
        if not isinstance(message, AssistantMessage):
            continue
        if message.tool_calls and any(
            not _is_query_only_tool(call.function.name) for call in message.tool_calls
        ):
            return True
        if _message_text(message):
            return True
    return bool((ctx.response or "").strip())


def _render_experience(ctx: HookContext, character: CharacterInfo, world: Dict[str, Any]) -> str:
    """把這輪自主回合整理成一段經歷日誌（非對話格式，讓事實抽取器記住 AI 自己的行動）。"""
    name = world.get("name") or world.get("world_id") or "未知世界"
    players = world.get("players") or []
    lines = [f"# {character.name} 的經歷", f"世界: {name}"]
    if players:
        lines.append(f"在場: {', '.join(players)}")
    actions: List[str] = []
    spoken: List[str] = []
    for message in ctx.new_messages:
        if not isinstance(message, AssistantMessage):
            continue
        if message.tool_calls:
            actions.extend(call.function.name for call in message.tool_calls)
        text = _message_text(message)
        if text:
            spoken.append(text)
    if actions:
        lines.append(f"{character.name} 做了: {', '.join(actions)}")
    for text in spoken:
        lines.append(f"{character.name} 說: {text}")
    if not spoken and (ctx.response or "").strip():
        lines.append(f"{character.name} 說: {ctx.response.strip()}")
    return "\n".join(lines).strip() + "\n"


class HistoryTreeStore:
    def __init__(
        self,
        *,
        base_url: str,
        timeout_s: float = 10.0,
        top_k: int = 5,
        rerank: bool = False,
        analyze_query: bool = True,
        query_graph: str = "world",
        ingest_graph: str = "world",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._top_k = top_k
        self._rerank = rerank
        self._analyze_query = analyze_query
        self._query_graph = query_graph
        self._ingest_graph = ingest_graph
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport)

    def _query_payload(self, key: str, query: str) -> Dict[str, Any]:
        return {
            "query": query,
            "top_k": self._top_k,
            "rerank": self._rerank,
            "graph": self._query_graph,
            "scope": _safe_scope(key),
            "analyze": self._analyze_query,
        }

    async def load(self, key: str) -> List[BaseMessage]:  # noqa: ARG002
        return []

    async def load_for_context(self, ctx: HookContext, key: str) -> List[BaseMessage]:
        query = ctx.request.content.strip()
        trait_scope, rel = _profile_scopes(ctx)
        user_key = ctx.user_key

        query_payload = self._query_payload(key, query) if query else None
        if query_payload is not None:
            logger.debug(
                "HistoryTree query request for key {} -> POST {}/query\n{}",
                key,
                self._base_url,
                _dump_for_log(query_payload),
            )

        async def fetch_query(client: httpx.AsyncClient) -> Dict[str, Any]:
            if query_payload is None:
                return {}
            resp = await client.post(f"{self._base_url}/query", json=query_payload)
            resp.raise_for_status()
            return resp.json()

        async def fetch_profile(client: httpx.AsyncClient, field: str, params: dict[str, str]) -> str:
            resp = await client.get(f"{self._base_url}/profile", params=params)
            resp.raise_for_status()
            return _render_profile_summary(resp.json(), field)

        char_memory = _character_memory(ctx)

        try:
            async with self._client() as client:
                profiles = []
                if user_key is not None:
                    relationship = {"scope": rel[0] if rel is not None else _safe_scope(key), "user": user_key}
                    if ctx.character is not None:
                        relationship["agent"] = ctx.character.name
                    profiles.append(fetch_profile(client, "relationship", relationship))
                    if trait_scope is not None:
                        profiles.append(fetch_profile(client, "traits", {"scope": trait_scope, "user": user_key}))
                char_block = (
                    await self._load_character_block(client, *char_memory) if char_memory is not None else ""
                )
                query_data, summaries = await asyncio.gather(fetch_query(client), asyncio.gather(*profiles))
        except Exception as exc:
            logger.warning("HistoryTree query failed for key {}: {}", key, _describe_request_error(exc))
            return []

        sections = [section for section in (*summaries, char_block, render_query_summary(query_data)) if section]
        if not sections:
            return []

        body = "\n\n".join(sections)
        return [
            SystemMessage(
                content=(
                    f"{_MEMORY_MARKER}\n"
                    "以下是與當前問題相關的長期記憶，僅供參考；若與使用者最新訊息衝突，以最新訊息為準。\n"
                    f"{body}"
                )
            )
        ]

    async def _load_character_block(
        self, client: httpx.AsyncClient, character: CharacterInfo, world: Dict[str, Any]
    ) -> str:
        """查角色 scope 取回這角色自己的經歷與喜好 facts，拼成獨立區塊。"""
        scope = _character_scope(character.name)
        hint = " ".join(filter(None, [world.get("name"), world.get("world_id")])).strip()
        experience_query = f"{character.name} 在 {hint} 的經歷" if hint else f"{character.name} 的經歷"
        try:
            blocks = []
            for label, q in (
                ("經歷", experience_query),
                ("喜好", f"{character.name} 喜歡 感興趣 討厭"),
            ):
                resp = await client.post(f"{self._base_url}/query", json=self._query_payload(scope, q))
                resp.raise_for_status()
                facts = (resp.json().get("facts") or [])[:4]
                if facts:
                    blocks.append("\n".join([f"## {character.name} 的{label}", *map(_format_fact_line, facts)]))
            return "\n\n".join(blocks)
        except Exception as exc:
            logger.warning(
                "HistoryTree character memory failed for {}: {}",
                character.name,
                _describe_request_error(exc),
            )
            return ""

    async def save(self, key: str, messages: List[BaseMessage]) -> None:  # noqa: ARG002
        return None

    async def save_for_context(self, ctx: HookContext, key: str, _messages: List[BaseMessage]) -> None:
        if ctx.request.metadata.get(RequestMeta.SYSTEM_TRIGGER):
            return
        assistant_messages = [msg for msg in ctx.new_messages if isinstance(msg, AssistantMessage)]
        if not assistant_messages and not (ctx.response or "").strip():
            return
        if not assistant_messages and (ctx.response or "").strip():
            assistant_messages = [AssistantMessage(content=ctx.response)]

        document = _render_turn_document(
            ctx,
            memory_key=key,
            assistant_messages=assistant_messages,
        )
        ingest_payload: Dict[str, Any] = {
            "text": document,
            "name": _safe_document_name(key),
            "graph": self._ingest_graph,
            "scope": _safe_scope(key),
            "kind": "conversation",
        }
        trait_scope, rel = _profile_scopes(ctx)
        user_key = ctx.user_key
        if trait_scope is not None and user_key:
            profile: Dict[str, str] = {
                "user": user_key,
                "trait_scope": trait_scope,
            }
            if rel is not None:
                relationship_scope, agent_name = rel
                profile["agent"] = agent_name
                profile["relationship_scope"] = relationship_scope
            ingest_payload["profile"] = profile
        try:
            logger.debug(
                "HistoryTree ingest request for key {} -> POST {}/documents\npayload={}\ndocument=\n{}",
                key,
                self._base_url,
                _dump_for_log(ingest_payload),
                document,
            )
            async with self._client() as client:
                resp = await client.post(f"{self._base_url}/documents", json=ingest_payload)
                resp.raise_for_status()
        except Exception as exc:
            logger.warning(
                "HistoryTree ingest failed for key {} (graph={}, name={}): {}",
                key,
                self._ingest_graph,
                ingest_payload["name"],
                _describe_request_error(exc),
            )

        char_memory = _character_memory(ctx)
        if char_memory is not None:
            character, world = char_memory
            await self._save_experience(character, world, ctx)

    async def _save_experience(self, character: CharacterInfo, world: Dict[str, Any], ctx: HookContext) -> None:
        """自主回合結束後，只有這輪真的做了事，才把經歷以 kind=document 寫進角色 scope。"""
        if not _turn_did_something(ctx):
            return
        payload = {
            "text": _render_experience(ctx, character, world),
            "name": _safe_document_name(f"char_{character.name}"),
            "graph": self._ingest_graph,
            "scope": _character_scope(character.name),
            "kind": "document",
        }
        try:
            async with self._client() as client:
                resp = await client.post(f"{self._base_url}/documents", json=payload)
                resp.raise_for_status()
        except Exception as exc:
            logger.warning(
                "HistoryTree experience ingest failed for {}: {}",
                character.name,
                _describe_request_error(exc),
            )

    async def query(self, key: str, query: str) -> Dict[str, Any]:
        async with self._client() as client:
            resp = await client.post(f"{self._base_url}/query", json=self._query_payload(key, query))
            resp.raise_for_status()
            return resp.json()

    async def remember(self, key: str, text: str, kind: str = "conversation") -> Dict[str, Any]:
        payload = {
            "text": text,
            "name": _safe_document_name(key),
            "graph": self._ingest_graph,
            "scope": _safe_scope(key),
            "kind": kind,
        }
        async with self._client() as client:
            resp = await client.post(f"{self._base_url}/documents", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def list_facts(self, key: str, status: str = "ACTIVE", limit: int = 50) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"scope": _safe_scope(key), "status": status, "limit": limit}
        if self._query_graph != "world":
            params["graph"] = self._query_graph
        async with self._client() as client:
            resp = await client.get(f"{self._base_url}/facts", params=params)
            resp.raise_for_status()
            data = resp.json()
            return data["facts"] if isinstance(data, dict) else data

    async def list_conflicts(self, key: str) -> Any:
        params: Dict[str, Any] = {"scope": _safe_scope(key)}
        if self._ingest_graph != "world":
            params["graph"] = self._ingest_graph
        async with self._client() as client:
            resp = await client.get(f"{self._base_url}/facts/conflicts", params=params)
            resp.raise_for_status()
            return resp.json()

    async def fact_history(self, key: str, fact_id: str) -> Any:
        encoded = quote(fact_id, safe="")
        params: Dict[str, Any] = {"scope": _safe_scope(key)}
        if self._ingest_graph != "world":
            params["graph"] = self._ingest_graph
        async with self._client() as client:
            resp = await client.get(
                f"{self._base_url}/facts/{encoded}/history",
                params=params,
            )
            resp.raise_for_status()
            return resp.json()

    async def archive_fact(self, key: str, fact_id: str) -> Any:
        encoded = quote(fact_id, safe="")
        params: Dict[str, Any] = {"scope": _safe_scope(key)}
        if self._ingest_graph != "world":
            params["graph"] = self._ingest_graph
        async with self._client() as client:
            resp = await client.delete(
                f"{self._base_url}/facts/{encoded}",
                params=params,
            )
            resp.raise_for_status()
            return resp.json() if resp.content else {"id": fact_id, "status": "ARCHIVED"}

    async def archive_fact_in_scopes(self, keys: Iterable[str], fact_id: str) -> bool:
        """在候選 scope 中依序嘗試封存 fact（注入的 fact 可能來自 user_*/rel_*/char_*）。"""
        for key in keys:
            try:
                await self.archive_fact(key, fact_id)
                return True
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    raise
        return False

    async def clear(self, key: str) -> None:
        scope = _safe_scope(key)
        async with self._client() as client:
            resp = await client.delete(f"{self._base_url}/scopes/{scope}")
            resp.raise_for_status()


__all__ = ["HistoryTreeStore", "_safe_scope", "render_query_summary"]
