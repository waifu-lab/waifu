import asyncio
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from waifu.logger import logger
from waifu.skill import SkillManifest, SkillRegistry

if TYPE_CHECKING:
    from waifu.gateway.adapters.waifu_node import NodeSession


class NodeSkillSync:
    def __init__(self, registry: SkillRegistry) -> None:
        self._registry = registry
        self._tasks: set[asyncio.Task] = set()
        self._locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()

    def sync(self, session: "NodeSession") -> None:
        for manifest in self._registry.list():
            task = asyncio.create_task(self._sync_skill(session, manifest))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _sync_skill(self, session: "NodeSession", manifest: SkillManifest) -> None:
        skill_id = manifest.name
        try:
            # NodeSession matches acknowledgements by skill_id, so updates for one skill must run in order.
            async with self._locks.setdefault((session.node_id, skill_id), asyncio.Lock()):
                package = await asyncio.to_thread(lambda: manifest.package)
                installed = {"skill_id": skill_id, "version": package.version}
                if not package.files or installed in session.installed_skills:
                    return
                await session.sync_skill(skill_id, package.version, session.http_base_url, package.files)
                session.installed_skills[:] = [s for s in session.installed_skills if s["skill_id"] != skill_id]
                session.installed_skills.append(installed)
        except Exception:
            logger.exception("Failed to sync skill {} to node {}", skill_id, session.node_id)

    async def remove(self, session: "NodeSession", skill_id: str) -> None:
        async with self._locks.setdefault((session.node_id, skill_id), asyncio.Lock()):
            await session.remove_skill(skill_id)
            session.installed_skills[:] = [s for s in session.installed_skills if s["skill_id"] != skill_id]

    async def wait_idle(self) -> None:
        await asyncio.gather(*self._tasks)
