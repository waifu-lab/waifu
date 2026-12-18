"""Static dependencies include lazy imports and TYPE_CHECKING branches."""

import ast
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]

LAYERS = {
    0: {"waifu_types"},
    1: {"_version", "logger", "frontmatter", "config", "store"},
    2: {
        "card", "skill", "voice", "mcp", "plugin", "hook", "heartbeat",
        "cron", "worker", "agent", "node", "tool",
    },
    3: {"service"},
    4: {"gateway", "router"},
    5: {"__init__", "waifu", "_cli_app", "cli"},
}
LEVEL = {name: level for level, names in LAYERS.items() for name in names}
# Only these implementation imports inside the named config factories may point up.
BUILD_IMPORTS = {
    ("NoMemoryConfig", "waifu.hook.memory", "NullMemoryStore"),
    ("PluginMemoryConfig", "waifu.plugin.memory", "PluginMemoryStore"),
    ("DeepLConfig", "waifu.voice.translator", "DeepLTranslator"),
}


@dataclass(frozen=True)
class Dependency:
    module: str
    name: str
    factory: str | None
    location: str

    @property
    def target(self):
        if self.module == "waifu":
            return "__init__"
        if self.module.startswith("waifu."):
            return self.module.split(".")[1]
        return self.module.partition(".")[0]

    @property
    def private(self):
        if (self.module, self.name) == ("waifu._version", "__version__"):
            return False
        parts = self.module.split(".")
        package_depth = 2 if parts[0] == "waifu" else 1
        return self.name.startswith("_") or any(part.startswith("_") for part in parts[package_depth:])


def build_imports(tree):
    return {
        statement: cls.name
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for method in cls.body
        if isinstance(method, ast.FunctionDef) and method.name == "build"
        for statement in method.body
        if isinstance(statement, ast.ImportFrom)
    }


def imports(path, root):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = ".".join(path.relative_to(root).parent.parts)
    factories = build_imports(tree) if path == ROOT / "waifu/config/__init__.py" else {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        location = f"{path.relative_to(ROOT)}:{node.lineno}: {ast.unparse(node)}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield Dependency(alias.name, "", None, location)
        else:
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield Dependency(module, alias.name, factories.get(node), location)


def cycle_errors(edges):
    # An edge belongs to a cycle exactly when its destination can reach its source.
    reachable = {pkg: set() for pkg in LAYERS[2]}
    for source, target in edges:
        reachable[source].add(target)
    for via in reachable:
        for targets in reachable.values():
            if via in targets:
                targets.update(reachable[via])
    for (source, target), locations in edges.items():
        if source in reachable[target]:
            for line in locations:
                yield f"{line} (L2 cycle: {source} -> {target})"


def violations(source, dep):
    target = dep.target
    if dep.module == "waifu":
        yield "root import"
    elif target not in LEVEL:
        yield "unclassified package"
    elif LEVEL[source] < LEVEL[target] and (dep.factory, dep.module, dep.name) not in BUILD_IMPORTS:
        yield f"L{LEVEL[source]} -> L{LEVEL[target]}"
    elif source == "gateway" and target == "router":
        yield "gateway -> router"
    if dep.private:
        yield "private import"


def test_import_layers():
    errors = set()
    edges = defaultdict(set)
    for path in sorted((ROOT / "waifu").rglob("*.py")):
        relative = path.relative_to(ROOT)
        source = relative.with_suffix("").parts[1]
        if source not in LEVEL:
            errors.add(f"{relative}:1: unclassified package {source}")
            continue
        for dep in imports(path, ROOT):
            if dep.module.partition(".")[0] not in {"waifu", "waifu_types"}:
                continue
            if dep.target == source and dep.module != "waifu":
                continue
            errors.update(f"{dep.location} ({reason})" for reason in violations(source, dep))
            if source in LAYERS[2] and dep.target in LAYERS[2]:
                edges[source, dep.target].add(dep.location)

    errors.update(cycle_errors(edges))
    assert not errors, "\n" + "\n".join(sorted(errors))


def test_waifu_types_dependencies():
    allowed = sys.stdlib_module_names | {"pydantic", "waifu_types"}
    root = ROOT / "waifu_types"
    errors = {
        dep.location
        for path in root.rglob("*.py")
        for dep in imports(path, root)
        if dep.module.partition(".")[0] not in allowed
    }
    assert not errors, "\n" + "\n".join(sorted(errors))
