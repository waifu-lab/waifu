import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

DEPS_DIRNAME = ".deps"
_STAMP = ".waifu-deps.json"


class PluginDependencyError(RuntimeError):
    pass


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(req: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
    if not match:
        raise PluginDependencyError(f"Invalid requirement: {req!r}")
    return normalize(match.group(1))


def host_constraints() -> Dict[str, str]:
    """``{normalized name: version}`` of packages the host provides."""
    result = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or dist.read_text("direct_url.json"):
            continue
        result[normalize(name)] = dist.version
    return result


def find_uv() -> Optional[str]:
    return os.environ.get("WAIFU_UV") or shutil.which("uv")


class PluginDependencyInstaller:
    def __init__(self, uv: Optional[str] = None, constraints: Optional[Dict[str, str]] = None) -> None:
        self._uv = uv
        self._constraints = constraints

    def _host(self) -> Dict[str, str]:
        if self._constraints is None:
            self._constraints = host_constraints()
        return self._constraints

    def ensure(self, plugin_dir: Path, dependencies: List[str]) -> Optional[Path]:
        """Install ``dependencies`` if not already satisfied; return the deps dir (None if nothing to add)."""
        deps_dir = plugin_dir / DEPS_DIRNAME
        host = self._host()

        extra: List[str] = []
        for req in dependencies:
            name = _requirement_name(req)
            if name in host:
                logger.debug("Plugin dependency {} is provided by host ({})", req, host[name])
            else:
                extra.append(req)

        if not extra:
            if deps_dir.exists():
                shutil.rmtree(deps_dir)
            return None

        stamp = {"dependencies": sorted(extra), "python": sys.implementation.cache_tag, "host": self._host_hash()}
        if self._read_stamp(deps_dir) == stamp:
            return deps_dir

        self._install(deps_dir, extra)
        (deps_dir / _STAMP).write_text(json.dumps(stamp), encoding="utf-8")
        return deps_dir

    def _host_hash(self) -> str:
        data = "\n".join(f"{k}=={v}" for k, v in sorted(self._host().items()))
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    @staticmethod
    def _read_stamp(deps_dir: Path) -> Optional[dict]:
        try:
            return json.loads((deps_dir / _STAMP).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _install(self, deps_dir: Path, requirements: List[str]) -> None:
        uv = self._uv or find_uv()
        if uv is None:
            raise PluginDependencyError("uv not found (install uv or set WAIFU_UV)")

        staging = deps_dir.with_name(DEPS_DIRNAME + ".tmp")
        if staging.exists():
            shutil.rmtree(staging)

        with tempfile.TemporaryDirectory() as tmp:
            constraints_file = Path(tmp) / "constraints.txt"
            constraints_file.write_text(
                "\n".join(f"{k}=={v}" for k, v in sorted(self._host().items())) + "\n", encoding="utf-8"
            )
            cmd = [
                uv, "pip", "install",
                "--target", str(staging),
                "--python", sys.executable,
                "--constraint", str(constraints_file),
                *requirements,
            ]  # fmt: skip
            logger.info("Installing plugin dependencies: {}", " ".join(requirements))
            proc = subprocess.run(cmd, capture_output=True, text=True)  # noqa: S603
        if proc.returncode != 0:
            shutil.rmtree(staging, ignore_errors=True)
            raise PluginDependencyError(f"uv pip install failed:\n{proc.stderr.strip()}")

        self._prune_host_packages(staging)
        if deps_dir.exists():
            shutil.rmtree(deps_dir)
        staging.rename(deps_dir)

    def _prune_host_packages(self, target: Path) -> None:
        """Remove distributions the host already provides (same pinned version, host copy wins anyway)."""
        host = self._host()
        for dist_info in target.glob("*.dist-info"):
            name = dist_info.name[: -len(".dist-info")].rsplit("-", 1)[0]
            if normalize(name) not in host:
                continue
            record = dist_info / "RECORD"
            if record.exists():
                for line in record.read_text(encoding="utf-8").splitlines():
                    rel = line.split(",", 1)[0]
                    path = target / rel
                    if rel and path.is_file():
                        path.unlink()
            shutil.rmtree(dist_info, ignore_errors=True)

        for path in sorted(target.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
