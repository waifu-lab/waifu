from typing import Any, Protocol


class NodeSessionProtocol(Protocol):
    node_id: str
    platform: str
    display_name: str | None
    skills_dir: str | None
    http_base_url: str
    installed_skills: list[dict[str, Any]]
    tools: list[dict[str, Any]]

    async def invoke(self, action: str, params: dict[str, Any]) -> dict[str, Any]: ...
    async def sync_skill(self, skill_id: str, version: str, base_url: str, files: list[dict[str, Any]]) -> None: ...
    async def remove_skill(self, skill_id: str) -> None: ...
