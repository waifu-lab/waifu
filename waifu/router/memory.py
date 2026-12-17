from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from waifu.service.memory import MemoryService


def make_memory_router(service: MemoryService) -> APIRouter:
    router = APIRouter(prefix="/memory", tags=["memory"])

    @router.get("/")
    async def memory_info() -> Dict[str, Any]:
        return service.info()

    @router.get("/{key:path}/facts/{fact_id}/history")
    async def fact_history(key: str, fact_id: str) -> Any:
        try:
            return await service.fact_history(key, fact_id)
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e

    @router.delete("/{key:path}/facts/{fact_id}")
    async def archive_fact(key: str, fact_id: str) -> Any:
        try:
            return await service.archive_fact(key, fact_id)
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e

    @router.get("/{key:path}/conflicts")
    async def list_conflicts(key: str) -> Any:
        try:
            return await service.list_conflicts(key)
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e

    @router.get("/{key:path}")
    async def get_memory(key: str, status: str = "ACTIVE", limit: int = 50) -> Dict[str, Any]:
        try:
            return await service.load(key, status=status, limit=limit)
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e

    @router.delete("/{key:path}")
    async def clear_memory(key: str) -> Dict[str, str]:
        try:
            await service.clear(key)
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e
        return {"status": "cleared", "key": key}

    return router
