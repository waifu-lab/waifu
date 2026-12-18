from fastapi import APIRouter

from waifu._version import __version__


def make_health_router() -> APIRouter:
    router = APIRouter(tags=["health"])

    @router.get("/health")
    async def health() -> dict:
        return {"status": "ok", "version": __version__}

    return router
