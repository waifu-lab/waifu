from typing import Any, Dict, List

from hai.tool import Tool

from waifu.store.plan import VALID_PLAN_STATUSES, PlanStore
from waifu_types import Event, EventName, IncomingRequest


def make_plan_tools(plan_store: PlanStore, request: IncomingRequest) -> List[Tool]:
    async def _plan(items: List[Dict[str, Any]]) -> str:
        try:
            saved = plan_store.save(request.conversation_id, items)
        except ValueError as exc:
            return f"Error: {exc}"
        await request.reply_event(Event(event=EventName.PLAN_UPDATED, data={"items": saved}))
        if not saved:
            return "Plan cleared."
        lines = [f"- [{item['status']}] {item['content']}" for item in saved]
        return "Plan updated:\n" + "\n".join(lines)

    return [
        Tool(
            name="plan",
            description=(
                "Create or overwrite the current conversation's task plan. "
                "Pass the complete list of items each time. At most one item may be 'in_progress' at a time."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "Full ordered list of plan items.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string", "description": "Short task description."},
                                "status": {
                                    "type": "string",
                                    "enum": list(VALID_PLAN_STATUSES),
                                    "description": "Task status: pending, in_progress, or completed.",
                                },
                            },
                            "required": ["content", "status"],
                        },
                    }
                },
                "required": ["items"],
            },
            func=_plan,
        )
    ]
