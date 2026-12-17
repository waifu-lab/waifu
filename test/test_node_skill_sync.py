from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from waifu.gateway.adapters import WaifuNodeAdapter
from waifu.node import NodeManager
from waifu.node.skill_sync import NodeSkillSync
from waifu.plugin import PluginRegistry
from waifu.service.registry import ServiceRegistry
from waifu.service.skill import SkillService
from waifu.skill import SkillRegistry, make_skill_tool, parse_skill_md

pytestmark = pytest.mark.offline


def _skill(root, name):
    folder = root / name
    folder.mkdir(parents=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\nname: {name}\ndescription: Test\n---\nRun the script.", encoding="utf-8")
    return parse_skill_md(path)


def _session(name, platform, skills_dir):
    return SimpleNamespace(
        node_id=name,
        display_name=name,
        platform=platform,
        skills_dir=skills_dir,
        installed_skills=[],
        tools=[{"name": "exec"}],
        http_base_url="https://example.test:8123",
        sync_skill=AsyncMock(),
        remove_skill=AsyncMock(),
    )


async def test_connect_syncs_only_changed_files_and_reports_locations(tmp_dir):
    registry = SkillRegistry()
    registry.add(_skill(tmp_dir, "docs"))
    demo = _skill(tmp_dir, "demo")
    (demo.path.parent / "run.py").write_bytes(b"print(1)")
    registry.add(demo)
    sync = NodeSkillSync(registry)
    manager = NodeManager(PluginRegistry(), sync)
    tool = make_skill_tool(registry, manager.skill_locations)
    assert tool.func(name="demo") == demo.body
    win = _session("Home PC", "windows", r"C:\Node\skills")
    linux = _session("dev-box", "linux", "/srv/skills")
    win.installed_skills.append({"skill_id": "demo", "version": "old"})
    linux.installed_skills.append({"skill_id": "demo", "version": demo.package.version})
    manager.on_node_connect(win)
    manager.on_node_connect(linux)
    assert "Home PC" not in tool.func(name="demo")
    await sync.wait_idle()

    win.sync_skill.assert_awaited_once_with("demo", demo.package.version, win.http_base_url, demo.package.files)
    linux.sync_skill.assert_not_awaited()
    assert win.installed_skills == linux.installed_skills
    body = tool.func(name="demo")
    assert body.startswith(demo.body)
    assert "Home PC" in body and "node_exec__Home_PC" in body and r"cwd=C:\Node\skills\demo" in body
    assert "dev-box" in body and "node_exec__dev_box" in body and "cwd=/srv/skills/demo" in body
    manager.on_node_disconnect(win.node_id)
    assert "Home PC" not in tool.func(name="demo")


async def test_install_overwrite_reload_and_uninstall(tmp_dir, monkeypatch):
    monkeypatch.setattr("waifu.skill.loader.SKILLSSH_GLOBAL_DIR", tmp_dir / "global")
    registry = SkillRegistry()
    sync = NodeSkillSync(registry)
    manager = NodeManager(PluginRegistry(), sync)
    service = SkillService(registry, tmp_dir / "installed", manager)
    nodes = [_session(name, "linux", "/skills") for name in ("one", "two")]
    for node in nodes:
        manager.on_node_connect(node)

    src = _skill(tmp_dir / "source", "demo").path.parent
    (src / "run.py").write_bytes(b"one")
    await service.install(str(src))
    await sync.wait_idle()
    (src / "run.py").write_bytes(b"two")
    await service.install(str(src), overwrite=True)
    await sync.wait_idle()
    (tmp_dir / "installed/demo/run.py").write_bytes(b"three")
    await service.reload()
    await sync.wait_idle()
    await service.uninstall("demo")
    for node in nodes:
        assert len({call.args[1] for call in node.sync_skill.await_args_list}) == 3
        node.remove_skill.assert_awaited_once_with("demo")
        assert node.installed_skills == []


async def test_remove_skill_only_notifies_nodes_with_that_skill():
    manager = NodeManager(PluginRegistry(), NodeSkillSync(SkillRegistry()))
    installed = _session("installed", "linux", "/skills")
    other = _session("other", "linux", "/skills")
    empty = _session("empty", "linux", "/skills")
    installed.installed_skills.append({"skill_id": "demo", "version": "old"})
    other.installed_skills.append({"skill_id": "another", "version": "old"})
    for node in (installed, other, empty):
        manager.on_node_connect(node)

    await manager.remove_skill("demo")

    installed.remove_skill.assert_awaited_once_with("demo")
    assert installed.installed_skills == []
    other.remove_skill.assert_not_awaited()
    assert other.installed_skills == [{"skill_id": "another", "version": "old"}]
    empty.remove_skill.assert_not_awaited()


@pytest.mark.parametrize("token", ["", "secret"])
def test_download_skill_files(tmp_dir, token):
    registry = SkillRegistry()
    demo = _skill(tmp_dir, "demo")
    folder = demo.path.parent
    (folder / "scripts").mkdir()
    (folder / "scripts/run.py").write_bytes(b"print(1)")
    (folder / ".secret").write_bytes(b"private")
    (folder / "installed.json").write_bytes(b"{}")
    registry.add(demo)
    services = ServiceRegistry()
    services.register(SkillRegistry, registry)
    services.register(NodeManager, NodeManager(PluginRegistry(), NodeSkillSync(registry)))
    adapter = WaifuNodeAdapter(token=token)
    adapter.on_mount(services)
    app = FastAPI()
    for router in adapter.routers():
        app.include_router(router)
    base = "/skills/demo/files/"
    with TestClient(app) as client:
        if token:
            assert client.get(base + "scripts/run.py").status_code == 401
            client.headers["Authorization"] = "Bearer wrong"
            assert client.get(base + "scripts/run.py").status_code == 401
            client.headers["Authorization"] = f"Bearer {token}"
        response = client.get(base + "scripts/run.py")
        assert response.status_code == 200
        assert response.content == b"print(1)"
        for path in ("SKILL.md", "installed.json", ".secret", "unknown", "scripts/%2e%2e/SKILL.md"):
            assert client.get(base + path).status_code == 404
        assert client.get("/skills/unknown/files/scripts/run.py").status_code == 404
