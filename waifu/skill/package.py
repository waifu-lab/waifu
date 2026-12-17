import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SkillPackage:
    files: list[dict[str, Any]]
    version: str


def build_package(root: Path) -> SkillPackage:
    files = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.name in {"SKILL.md", "installed.json"} or any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
            size = stream.tell()
        files.append({"path": relative.as_posix(), "sha256": digest.hexdigest(), "size": size})

    files.sort(key=lambda item: item["path"])
    version = hashlib.sha256()
    for item in files:
        version.update((item["path"] + item["sha256"]).encode())
    return SkillPackage(files, version.hexdigest()[:16])
