from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI

from .health import make_health_router

if TYPE_CHECKING:
    from waifu.agent.compaction import ContextCompactor
    from waifu.agent.subagent import AgentRegistry
    from waifu.cron import CronScheduler
    from waifu.gateway.core import GatewayCore
    from waifu.gateway.session import SessionManager
    from waifu.plugin import PluginRegistry
    from waifu.service.approval import ApprovalService
    from waifu.service.character import CharacterService
    from waifu.service.config import AppConfigService
    from waifu.service.gateway import GatewayConfigService
    from waifu.service.mcp import MCPService
    from waifu.service.memory import MemoryService
    from waifu.service.mood import MoodTracker
    from waifu.service.plugin import PluginService
    from waifu.service.skill import SkillService
    from waifu.service.status import StatusService
    from waifu.store.conversation import ConversationStore
    from waifu.store.cron import CronStore
    from waifu.store.plan import PlanStore
    from waifu.store.repositories.analytics import TokenAnalyticsRepository
    from waifu.store.repositories.audit import ToolAuditRepository
    from waifu.worker.service import WorkerService


def include_routers(
    app: FastAPI,
    *,
    plugin_service: "PluginService | None" = None,
    mcp_service: "MCPService | None" = None,
    memory_service: "MemoryService | None" = None,
    skill_service: "SkillService | None" = None,
    config_service: "AppConfigService | None" = None,
    gateway_config_service: "GatewayConfigService | None" = None,
    character_service: "CharacterService | None" = None,
    cards_dir: "Path | None" = None,
    conversation_store: "ConversationStore | None" = None,
    compactor: "ContextCompactor | None" = None,
    plan_store: "PlanStore | None" = None,
    worker_service: "WorkerService | None" = None,
    attachments_dir: "Path | None" = None,
    plugin_registry: "PluginRegistry | None" = None,
    session_manager: "SessionManager | None" = None,
    token_analytics: "TokenAnalyticsRepository | None" = None,
    status_service: "StatusService | None" = None,
    approval_service: "ApprovalService | None" = None,
    tool_audit: "ToolAuditRepository | None" = None,
    gateway: "GatewayCore | None" = None,
    agent_registry: "AgentRegistry | None" = None,
    mood_tracker: "MoodTracker | None" = None,
    cron_store: "CronStore | None" = None,
    cron_scheduler: "CronScheduler | None" = None,
) -> None:
    """掛載管理 API；adapter 的 endpoint（/ws、/chat、/node）由 BaseGatewayAdapter.routers() 提供"""
    from .plugin import make_plugin_router

    app.include_router(make_health_router())

    if plugin_service is not None:
        app.include_router(make_plugin_router(plugin_service))

    if mcp_service is not None:
        from .mcp import make_mcp_router

        app.include_router(make_mcp_router(mcp_service))

    if memory_service is not None:
        from .memory import make_memory_router

        app.include_router(make_memory_router(memory_service))

    if skill_service is not None:
        from .skill import make_skill_router

        app.include_router(make_skill_router(skill_service))

    if config_service is not None:
        from .config import make_config_router

        app.include_router(make_config_router(config_service))

    if gateway_config_service is not None:
        from waifu.router.gateway import make_gateway_router

        app.include_router(make_gateway_router(gateway_config_service))

    if character_service is not None:
        from .character import make_character_router

        app.include_router(make_character_router(character_service, cards_dir=cards_dir))

    if conversation_store is not None:
        if compactor is not None and plan_store is not None:
            from .conversation import make_conversation_router

            app.include_router(make_conversation_router(conversation_store, compactor, plan_store))

        if attachments_dir is not None:
            from .attachments import make_attachments_router

            app.include_router(make_attachments_router(conversation_store, attachments_dir))

    if plugin_registry is not None:
        from .tools import make_tools_router

        app.include_router(make_tools_router(plugin_registry))

    if session_manager is not None:
        from .session import make_session_router

        app.include_router(make_session_router(session_manager))

    if token_analytics is not None:
        from .analytics import make_analytics_router

        app.include_router(make_analytics_router(token_analytics))

    if status_service is not None:
        from .status import make_status_router

        app.include_router(make_status_router(status_service))

    if approval_service is not None:
        from .permissions import make_approval_router

        app.include_router(make_approval_router(approval_service))

    if tool_audit is not None:
        from .permissions import make_audit_router

        app.include_router(make_audit_router(tool_audit))

    if gateway is not None:
        from .permissions import make_admin_router

        app.include_router(make_admin_router(gateway))

    if agent_registry is not None:
        from .agents import make_agents_router

        app.include_router(make_agents_router(agent_registry))

    if mood_tracker is not None:
        from .mood import make_mood_router

        app.include_router(make_mood_router(mood_tracker))

    if worker_service is not None:
        from .worker import make_worker_router

        app.include_router(make_worker_router(worker_service))

    if cron_store is not None and cron_scheduler is not None:
        from .cron import make_cron_router

        app.include_router(make_cron_router(cron_store, cron_scheduler))


__all__ = ["include_routers"]
