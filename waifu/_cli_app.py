import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from waifu._version import __version__
from waifu.config import WaifuConfig
from waifu.config.gateway import GatewayRuntimeConfig
from waifu.logger import setup_logging
from waifu.router import include_routers
from waifu.service.gateway import GatewayConfigService
from waifu.store.paths import AppPaths
from waifu.waifu import Waifu


@dataclass(frozen=True)
class StartupSettings:
    config: WaifuConfig
    gateway_config: GatewayRuntimeConfig
    paths: AppPaths
    config_path: Path | None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    setup_logging(level=os.getenv("WAIFU_LOG_LEVEL", "INFO"))

    settings: StartupSettings = app.state.settings
    waifu = Waifu(
        settings.config,
        paths=settings.paths,
        gateway_config=settings.gateway_config,
        config_path=settings.config_path,
        app=app,
    )

    gateway_config_service = cast(GatewayConfigService, waifu.gateway_config_service)
    for adapter in gateway_config_service.build_runtime_adapters(voice_service=waifu.voice_service):
        waifu.mount(adapter)

    node = settings.config.node
    if node is not None and node.enabled:
        from waifu.gateway.adapters import WaifuNodeAdapter

        waifu.mount(
            WaifuNodeAdapter(
                token=node.token,
                invoke_timeout_ms=node.invoke_timeout_ms,
                ping_interval_s=node.ping_interval_s,
                path=node.path,
            )
        )

    for adapter in waifu.gateway.adapters:
        for router in adapter.routers():
            app.include_router(router)

    include_routers(
        app,
        plugin_service=waifu.plugin_service,
        mcp_service=waifu.mcp_service,
        memory_service=waifu.memory_service,
        skill_service=waifu.skill_service,
        config_service=waifu.config_service,
        gateway_config_service=gateway_config_service,
        character_service=waifu.character_service,
        cards_dir=waifu.paths.cards_dir,
        conversation_store=waifu.conversation_store,
        compactor=waifu.compactor,
        plan_store=waifu.plan_store,
        worker_service=waifu.worker_service,
        attachments_dir=waifu.paths.attachments_dir,
        plugin_registry=waifu.plugin_registry,
        session_manager=waifu.gateway.session_manager,
        token_analytics=waifu.token_analytics,
        status_service=waifu.status_service,
        approval_service=waifu.approval_service,
        tool_audit=waifu.tool_audit,
        gateway=waifu.gateway,
        agent_registry=waifu.agent_registry,
        mood_tracker=waifu.mood_tracker,
        cron_store=waifu.cron_store,
        cron_scheduler=waifu.cron_scheduler,
    )

    app.state.waifu = waifu
    app.state.gateway_config = gateway_config_service.get_config()

    await waifu.start()

    yield

    await waifu.stop()


app = FastAPI(title="Waifu", version=__version__, lifespan=_lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
