from typing import Any

from waifu.store.models import ToolCallAudit


class ToolAuditRepository:
    def record(self, **fields: Any) -> None:
        ToolCallAudit.create(**fields)

    def recent(self, conversation_id: str | None = None, limit: int = 50) -> list[dict]:
        query = ToolCallAudit.select()
        if conversation_id:
            query = query.where(ToolCallAudit.conversation_id == conversation_id)
        return list(query.order_by(ToolCallAudit.id.desc()).limit(limit).dicts())
