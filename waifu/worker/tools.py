from typing import List, Optional

from hai.tool import Tool

from waifu.worker.service import WorkerNotFoundError, WorkerService, WorkerTaskNotFoundError
from waifu_types import IncomingRequest


def _format_task_detail(info: dict) -> str:
    recent = info["log"][-5:]
    lines = [
        f"Task {info['id']} ({info['worker']}): {info['status']}",
        f"cwd: {info['cwd']}",
    ]
    if info["result"]:
        lines.append(f"result: {info['result'][:500]}")
    if info["error"]:
        lines.append(f"error: {info['error'][:500]}")
    if recent:
        lines.append("recent progress:")
        lines.extend(f"- {entry['text'][:200]}" for entry in recent)
    return "\n".join(lines)


def _make_assign_tool(
    worker_service: WorkerService, request: IncomingRequest, names: list[str], worker_lines: str
) -> Tool:
    async def _assign_worker(worker: str, task: str, cwd: Optional[str] = None) -> str:
        try:
            task_id = worker_service.assign(worker, task, cwd, request)
        except (WorkerNotFoundError, FileNotFoundError, ValueError) as exc:
            return f"Error: {exc}"
        return f"Assigned task {task_id} to worker '{worker}'. It is running in the background."

    return Tool(
        name="assign_worker",
        description=(
            "Delegate a coding/engineering task to an external background worker and return task_id immediately. "
            "Before calling, clarify requirements with the user and write a complete, self-contained task "
            "specification (goal, scope, constraints, acceptance criteria, and relevant file paths).\n"
            f"Available workers:\n{worker_lines}"
        ),
        parameters={
            "type": "object",
            "properties": {
                "worker": {"type": "string", "enum": names, "description": "Name of the configured worker."},
                "task": {
                    "type": "string",
                    "description": "Complete task spec: goal, scope, constraints, acceptance criteria, and paths.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory, relative to the worker's default directory.",
                },
            },
            "required": ["worker", "task"],
        },
        func=_assign_worker,
    )


def _make_status_tool(worker_service: WorkerService, request: IncomingRequest) -> Tool:
    async def _worker_status(task_id: Optional[str] = None) -> str:
        if task_id:
            try:
                return _format_task_detail(worker_service.get_task(task_id))
            except WorkerTaskNotFoundError as exc:
                return f"Error: {exc}"

        tasks = worker_service.list_tasks(conversation_id=request.conversation_id)[:10]
        if not tasks:
            return "No worker tasks in this conversation."
        return "\n".join(f"- {t['id']} [{t['status']}] ({t['worker']}): {t['task'][:80]}" for t in tasks)

    return Tool(
        name="worker_status",
        description="Check status and progress of a worker task (or list recent tasks in this conversation).",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Optional worker task ID. Omit to list recent tasks for this conversation.",
                }
            },
        },
        func=_worker_status,
    )


def _make_cancel_tool(worker_service: WorkerService) -> Tool:
    async def _cancel_worker(task_id: str) -> str:
        try:
            status = await worker_service.cancel(task_id)
        except WorkerTaskNotFoundError as exc:
            return f"Error: {exc}"
        if status == "cancelled":
            return f"Cancelled worker task {task_id}."
        return f"Worker task {task_id} is already {status}."

    return Tool(
        name="cancel_worker",
        description="Cancel a running background worker task.",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "ID of the worker task to cancel."},
            },
            "required": ["task_id"],
        },
        func=_cancel_worker,
    )


def make_worker_tools(worker_service: WorkerService, request: IncomingRequest) -> List[Tool]:
    workers = worker_service.workers
    if not workers:
        return []

    names = [w.name for w in workers]
    worker_lines = "\n".join(f"- {w.name} ({w.kind}): {w.description}" for w in workers)
    return [
        _make_assign_tool(worker_service, request, names, worker_lines),
        _make_status_tool(worker_service, request),
        _make_cancel_tool(worker_service),
    ]
