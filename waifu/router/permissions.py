from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, StrictBool

from waifu.gateway.core import GatewayCore
from waifu.service.approval import Approval, ApprovalConflict, ApprovalService
from waifu.store.repositories.audit import ToolAuditRepository


class ApprovalDecision(BaseModel):
    approve: StrictBool
    action_hash: str


def make_approval_router(approvals: ApprovalService) -> APIRouter:
    router = APIRouter(prefix="/approvals", tags=["approvals"])

    @router.get("")
    async def list_approvals(status: str = "pending") -> list[Approval]:
        return approvals.list_approvals(status)

    @router.post("/{id}/decide")
    async def decide(id: str, body: ApprovalDecision) -> Approval:
        try:
            return approvals.decide(id, body.approve, body.action_hash)
        except KeyError as exc:
            raise HTTPException(404, "Unknown approval") from exc
        except ApprovalConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    return router


def make_audit_router(audit: ToolAuditRepository) -> APIRouter:
    router = APIRouter(prefix="/audit", tags=["audit"])

    @router.get("/tool-calls")
    async def tool_calls(conversation_id: str | None = None, limit: int = Query(50, ge=1)) -> list[dict]:
        return audit.recent(conversation_id, limit)

    return router


def make_admin_router(gateway: GatewayCore) -> APIRouter:
    router = APIRouter(prefix="/admin", tags=["admin"])

    @router.get("/state")
    async def state() -> dict:
        return {"paused": gateway.paused}

    @router.post("/pause")
    async def pause() -> dict:
        await gateway.pause()
        return {"paused": gateway.paused}

    @router.post("/resume")
    async def resume() -> dict:
        gateway.resume()
        return {"paused": gateway.paused}

    return router
