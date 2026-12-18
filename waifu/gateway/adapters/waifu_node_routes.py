from typing import TYPE_CHECKING

from fastapi import APIRouter, Header, HTTPException, WebSocket
from fastapi.responses import FileResponse

from waifu.skill import SkillRegistry

if TYPE_CHECKING:
    from waifu.gateway.adapters.waifu_node import WaifuNodeAdapter


def make_waifu_node_router(
    adapter: "WaifuNodeAdapter", skills: SkillRegistry, token: str, path: str = "/node"
) -> APIRouter:
    """建立並回傳綁定特定 WaifuNodeAdapter 的 router"""
    router = APIRouter(tags=["waifu-node"])

    @router.websocket(path)
    async def waifu_node_endpoint(websocket: WebSocket) -> None:
        await adapter.handle(websocket)

    @router.get("/skills/{skill_id}/files/{path:path}")
    def download_skill_file(skill_id: str, path: str, authorization: str = Header("")) -> FileResponse:
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Invalid node token")
        manifest = skills.get(skill_id)
        if manifest is None or not any(item["path"] == path for item in manifest.package.files):
            raise HTTPException(status_code=404, detail="Skill file not found")
        return FileResponse(manifest.path.parent / path)

    return router
