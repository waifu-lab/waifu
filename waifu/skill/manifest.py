from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import List

from waifu.frontmatter import FrontmatterError, parse_frontmatter, parse_inline_list
from waifu.skill.package import SkillPackage, build_package


@dataclass
class SkillManifest:
    name: str
    description: str
    body: str
    path: Path
    allowed_tools: List[str] = field(default_factory=list)

    @cached_property
    def package(self) -> SkillPackage:
        return build_package(self.path.parent)


class SkillParseError(FrontmatterError):
    pass


def parse_skill_md(path: Path) -> SkillManifest:
    text = path.read_text(encoding="utf-8")
    try:
        data, body = parse_frontmatter(text)
    except FrontmatterError as exc:
        raise SkillParseError(str(exc)) from exc

    name = data.get("name")
    description = data.get("description")
    if not isinstance(name, str) or not name:
        raise SkillParseError(f"{path}: frontmatter missing 'name'")
    if not isinstance(description, str) or not description:
        raise SkillParseError(f"{path}: frontmatter missing 'description'")

    allowed = data.get("allowed-tools") or data.get("allowed_tools") or []
    if isinstance(allowed, str):
        allowed = parse_inline_list(allowed)
    if not isinstance(allowed, list):
        allowed = []

    return SkillManifest(
        name=name,
        description=description,
        body=body,
        path=path,
        allowed_tools=[str(t) for t in allowed],
    )
