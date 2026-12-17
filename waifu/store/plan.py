import json
from datetime import datetime
from typing import Any, Dict, List, Sequence, cast

from waifu.store.models import ConversationPlan

VALID_PLAN_STATUSES = ("pending", "in_progress", "completed")


def validate_plan_items(items: Any) -> List[Dict[str, str]]:
    if not isinstance(items, list):
        raise ValueError("'items' must be a list of plan items.")

    validated: List[Dict[str, str]] = []
    in_progress_count = 0
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Plan item #{idx} must be an object with 'content' and 'status'.")
        content = str(item.get("content", "")).strip()
        status = str(item.get("status", "")).strip()
        if not content:
            raise ValueError(f"Plan item #{idx} has empty 'content'.")
        if status not in VALID_PLAN_STATUSES:
            raise ValueError(f"Plan item #{idx} has invalid status {status!r}; expected one of {VALID_PLAN_STATUSES}.")
        if status == "in_progress":
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("At most one plan item may have status 'in_progress' at a time.")
    return validated


def format_plan_prompt(items: Sequence[Dict[str, str]]) -> str:
    if not items or all(item["status"] == "completed" for item in items):
        return ""
    lines = ["## Current plan"]
    for item in items:
        lines.append(f"- [{item['status']}] {item['content']}")
    return "\n".join(lines)


class PlanStore:
    def get(self, conversation_id: str) -> List[Dict[str, str]]:
        row = ConversationPlan.get_or_none(ConversationPlan.conversation == conversation_id)
        if row is None:
            return []
        return json.loads(cast(str, row.items_json))

    def save(self, conversation_id: str, items: List[Dict[str, str]]) -> List[Dict[str, str]]:
        validated = validate_plan_items(items)
        payload = json.dumps(validated, ensure_ascii=False)
        existing = ConversationPlan.get_or_none(ConversationPlan.conversation == conversation_id)
        if existing is None:
            ConversationPlan.create(conversation=conversation_id, items_json=payload)
        else:
            ConversationPlan.update(items_json=payload, updated_at=datetime.utcnow()).where(
                ConversationPlan.conversation == conversation_id
            ).execute()
        return validated
