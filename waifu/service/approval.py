import asyncio
import hashlib
import json
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from waifu_types import Event, EventName, IncomingRequest


def canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ApprovalConflict(ValueError):
    pass


class Approval(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    conversation_id: str
    tool: str
    arguments: dict[str, Any]
    action_hash: str
    expires_at: float
    status: Literal["pending", "approved", "rejected", "expired", "cancelled"] = "pending"
    _done: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    def expire(self) -> None:
        if self.status == "pending":
            self.status = "expired"
            self._done.set()

    def decide(self, approve: bool, action_hash: str) -> None:
        if time.time() >= self.expires_at:
            self.expire()
        if self.status != "pending":
            raise ApprovalConflict(f"Approval {self.id} is already {self.status}")
        if action_hash != self.action_hash:
            raise ApprovalConflict("action_hash mismatch")
        self.status = "approved" if approve is True else "rejected"
        self._done.set()

    async def wait(self, request: IncomingRequest) -> None:
        try:
            data = self.model_dump(exclude={"conversation_id", "status"})
            await request.reply_event(Event(event=EventName.APPROVAL_REQUESTED, data=data))
            await self._done.wait()
        finally:
            if self.status == "pending":
                self.status = "cancelled"


class ApprovalService:
    def __init__(self, timeout_s: float) -> None:
        self._timeout_s = timeout_s
        self._approvals: dict[str, Approval] = {}

    def create(self, conversation_id: str, tool: str, arguments: dict) -> Approval:
        action = {"tool": tool, "arguments": arguments, "conversation_id": conversation_id}
        approval = Approval(
            **action, action_hash=sha256(canonical_json(action)), expires_at=time.time() + self._timeout_s
        )
        self._approvals[approval.id] = approval
        loop = asyncio.get_running_loop()
        loop.call_later(self._timeout_s, approval.expire)
        # 決定後只短暫保留參數供查詢，長期紀錄由稽核表保存。
        loop.call_later(self._timeout_s * 2, self._approvals.pop, approval.id)
        return approval

    def list_approvals(self, status: str) -> list[Approval]:
        return [a for a in self._approvals.values() if a.status == status]

    def decide(self, approval_id: str, approve: bool, action_hash: str) -> Approval:
        approval = self._approvals[approval_id]
        approval.decide(approve, action_hash)
        return approval

    def decide_by_id(self, approval_id: str, approve: bool) -> Approval:
        return self.decide(approval_id, approve, self._approvals[approval_id].action_hash)
