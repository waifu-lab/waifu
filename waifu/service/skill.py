import asyncio
from pathlib import Path
from typing import Any, Dict, List, Protocol

from waifu.skill.installer import install as install_source
from waifu.skill.installer import uninstall as uninstall_dir
from waifu.skill.loader import scan_skills
from waifu.skill.manifest import parse_skill_md
from waifu.skill.registry import SkillRegistry


class SkillChangeListener(Protocol):
    def sync_skills(self) -> None: ...
    async def remove_skill(self, skill_id: str) -> None: ...


class SkillService:
    def __init__(self, registry: SkillRegistry, skills_dir: Path, listener: SkillChangeListener) -> None:
        self._registry = registry
        self._skills_dir = skills_dir
        self._listener = listener

    def list(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "allowed_tools": s.allowed_tools,
                "path": str(s.path),
            }
            for s in self._registry.list()
        ]

    async def install(self, source: str, *, overwrite: bool = False) -> Dict[str, Any]:
        target = await asyncio.to_thread(install_source, source, self._skills_dir, overwrite=overwrite)
        manifest = await asyncio.to_thread(parse_skill_md, target / "SKILL.md")
        self._registry.add(manifest)
        self._listener.sync_skills()
        return {
            "name": manifest.name,
            "description": manifest.description,
            "path": str(target),
        }

    async def uninstall(self, name: str) -> None:
        await asyncio.to_thread(uninstall_dir, name, self._skills_dir)
        self._registry.remove(name)
        await self._listener.remove_skill(name)

    async def reload(self) -> int:
        manifests = await asyncio.to_thread(scan_skills, self._skills_dir)
        removed = {s.name for s in self._registry.list()} - {s.name for s in manifests}
        self._registry.clear()
        for m in manifests:
            self._registry.add(m)
        for name in removed:
            await self._listener.remove_skill(name)
        self._listener.sync_skills()
        return len(manifests)
