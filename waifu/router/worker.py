from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from waifu.worker.service import WorkerService, WorkerTaskNotFoundError


def make_worker_router(worker_service: WorkerService) -> APIRouter:
    router = APIRouter(prefix="/workers", tags=["workers"])

    @router.get("")
    async def list_workers() -> List[Dict[str, Any]]:
        return worker_service.list_workers()

    @router.get("/tasks")
    async def list_tasks(conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return worker_service.list_tasks(conversation_id=conversation_id)

    @router.get("/tasks/{id}")
    async def get_task(id: str) -> Dict[str, Any]:
        try:
            return worker_service.get_task(id)
        except WorkerTaskNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/tasks/{id}/cancel")
    async def cancel_task(id: str) -> Dict[str, Any]:
        try:
            status = await worker_service.cancel(id)
        except WorkerTaskNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": id, "status": status}

    return router
