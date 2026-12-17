from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from waifu.agent.subagent import AgentParseError, AgentRegistry, SubAgentSpec


class PutAgentRequest(BaseModel):
    description: str
    model: Literal["main", "utility"] = "main"
    tools: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=8, ge=1)
    verifier: Optional[str] = None
    prompt: str = ""


def _serialize(spec: SubAgentSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "model": spec.model,
        "tools": list(spec.tools),
        "max_iterations": spec.max_iterations,
        "verifier": spec.verifier,
        "prompt": spec.prompt,
    }


def make_agents_router(registry: AgentRegistry) -> APIRouter:
    router = APIRouter(prefix="/agents", tags=["agents"])

    @router.get("")
    async def list_agents() -> list[dict[str, Any]]:
        return [_serialize(spec) for spec in registry.list()]

    @router.post("/reload")
    async def reload_agents() -> dict[str, Any]:
        return {"status": "reloaded", "count": registry.reload()}

    @router.get("/{name}")
    async def get_agent(name: str) -> dict[str, Any]:
        spec = registry.get(name)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent not found: {name}")
        return _serialize(spec)

    @router.put("/{name}")
    async def put_agent(name: str, body: PutAgentRequest) -> dict[str, Any]:
        spec = SubAgentSpec(
            name=name,
            description=body.description,
            model=body.model,
            tools=list(body.tools),
            max_iterations=body.max_iterations,
            verifier=body.verifier,
            prompt=body.prompt,
        )
        try:
            stored = registry.put(spec)
        except AgentParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _serialize(stored)

    @router.delete("/{name}")
    async def delete_agent(name: str) -> dict[str, str]:
        if not registry.delete(name):
            raise HTTPException(status_code=404, detail=f"Agent not found: {name}")
        return {"status": "deleted", "name": name}

    return router
