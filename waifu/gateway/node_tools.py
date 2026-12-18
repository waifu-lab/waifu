from typing import TYPE_CHECKING

from waifu_types import IncomingRequest, OutgoingResponse

if TYPE_CHECKING:
    from waifu.gateway.core import GatewayCore
    from waifu.plugin import PluginRegistry
    from waifu.service.permission import ToolCallService


class NodeToolExecutor:
    def __init__(self, gateway: "GatewayCore", registry: "PluginRegistry", calls: "ToolCallService") -> None:
        self._gateway = gateway
        self._registry = registry
        self._calls = calls

    async def __call__(self, request: IncomingRequest, name: str, params: dict) -> str:
        async def execute(req: IncomingRequest) -> OutgoingResponse:
            tool = self._registry.get_tool(name)
            if tool is None:
                raise KeyError(f"tool '{name}' not found in waifu registry")
            result = await self._calls.invoke(req, tool, params)
            return OutgoingResponse(
                request_id=req.request_id, conversation_id=req.conversation_id, source=req.source, content=result
            )

        response = await self._gateway.dispatch_and_wait(request, handler=execute)
        return response.content
