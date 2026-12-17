import asyncio
import base64
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Dict, List, Union

from hai.tool import ImageResult, Tool

from waifu_types import IncomingRequest, OutgoingResponse

if TYPE_CHECKING:
    from waifu.gateway.adapters.waifu_node import NodeSession, WaifuNodeAdapter
    from waifu.gateway.core import GatewayCore
    from waifu.plugin import PluginRegistry
    from waifu.service.permission import ToolCallService

from waifu.logger import logger
from waifu.node.skill_sync import NodeSkillSync
from waifu.skill import SkillManifest


def _tool_suffix(session: "NodeSession") -> str:
    return (session.display_name or session.node_id).replace("-", "_").replace(" ", "_")


class NodeManager:
    def __init__(self, plugin_registry: "PluginRegistry", skill_sync: NodeSkillSync) -> None:
        self._registry = plugin_registry
        self._skill_sync = skill_sync
        self._node_tools: Dict[str, List[str]] = {}  # node_id → registered tool names
        self._sessions: Dict[str, "NodeSession"] = {}  # node_id → NodeSession（用於重複名稱偵測）

    def wire(self, adapter: "WaifuNodeAdapter") -> None:
        adapter.set_node_manager(self)

    def on_node_connect(self, session: "NodeSession") -> None:
        suffix = _tool_suffix(session)

        existing_suffixes = {_tool_suffix(s) for nid, s in self._sessions.items() if nid != session.node_id}
        if suffix in existing_suffixes:
            logger.warning(
                "NodeManager: node {!r} has duplicate display_name {!r} — tool names will collide",
                session.node_id,
                session.display_name or session.node_id,
            )

        self._sessions[session.node_id] = session
        names: List[str] = []

        for schema in session.tools:
            action = schema.get("name", "")
            if not action:
                continue
            tool_name = f"node_{action}__{suffix}"
            self._registry.add_tool(self._build_tool(tool_name, action, schema, session))
            names.append(tool_name)

        self._node_tools[session.node_id] = names
        self._skill_sync.sync(session)
        logger.info(
            "NodeManager: node {!r} ({}) connected, registered tools={}",
            session.node_id,
            session.display_name,
            names,
        )

    def on_node_disconnect(self, node_id: str) -> None:
        self._sessions.pop(node_id, None)
        for name in self._node_tools.pop(node_id, []):
            self._registry.remove_tool(name)
        logger.info("NodeManager: node {!r} disconnected, tools removed", node_id)

    def sync_skills(self) -> None:
        for session in self._sessions.values():
            self._skill_sync.sync(session)

    async def remove_skill(self, skill_id: str) -> None:
        removals = [
            self._skill_sync.remove(session, skill_id)
            for session in self._sessions.values()
            if any(skill["skill_id"] == skill_id for skill in session.installed_skills)
        ]
        await asyncio.gather(*removals)

    def skill_locations(self, manifest: SkillManifest) -> list[tuple[str, str, str]]:
        locations = []
        for session in self._sessions.values():
            if not session.skills_dir:
                continue
            installed = {"skill_id": manifest.name, "version": manifest.package.version}
            if installed not in session.installed_skills or not manifest.package.files:
                continue
            path = PureWindowsPath if session.platform == "windows" else PurePosixPath
            directory = str(path(session.skills_dir) / manifest.name)
            tool_name = f"node_exec__{_tool_suffix(session)}"
            locations.append((session.display_name or session.node_id, directory, tool_name))
        return locations

    @staticmethod
    def _build_tool(tool_name: str, action: str, schema: Dict[str, Any], session: "NodeSession") -> Tool:
        def make_func(s: "NodeSession", act: str):
            async def _call(**kwargs: Any) -> Union[str, ImageResult]:
                data = await s.invoke(act, kwargs)
                if isinstance(data, dict) and data.get("__type") == "image":
                    raw = base64.b64decode(data["bytes"])
                    return ImageResult(
                        data=raw,
                        media_type=data.get("media_type", "image/png"),
                        description=data.get("description", ""),
                    )
                if isinstance(data, str):
                    return data
                return json.dumps(data, ensure_ascii=False)

            return _call

        return Tool(
            name=tool_name,
            description=schema.get("description", f"Node capability: {action}"),
            parameters=schema.get("parameters", {"type": "object", "properties": {}}),
            func=make_func(session, action),
        )


class NodeToolExecutor:
    def __init__(self, gateway: "GatewayCore", registry: "PluginRegistry", calls: "ToolCallService") -> None:
        self._gateway = gateway
        self._registry = registry
        self._calls = calls

    async def __call__(self, request: IncomingRequest, name: str, params: dict) -> str:
        async def execute(req: IncomingRequest) -> OutgoingResponse:
            tool = self._registry.get_tool(name)
            if tool is None:
                raise KeyError(f"tool '{name}' not found in waifu registry")
            result = await self._calls.invoke(req, tool, params)
            return OutgoingResponse(
                request_id=req.request_id, conversation_id=req.conversation_id, source=req.source, content=result
            )

        response = await self._gateway.dispatch_and_wait(request, handler=execute)
        return response.content
