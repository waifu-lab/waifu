import hashlib

import pytest

from waifu.skill.package import build_package

pytestmark = pytest.mark.unit


def test_skill_package_paths_and_version(tmp_dir):
    for path in ("SKILL.md", "installed.json", ".env", ".git/config", "scripts/.cache/x", "scripts/.secret"):
        target = tmp_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"excluded")
    assert build_package(tmp_dir).files == []

    (tmp_dir / "scripts/run.py").write_bytes(b"print(1)")
    (tmp_dir / "asset.bin").write_bytes(b"\x00\xff")
    package = build_package(tmp_dir)
    asset = hashlib.sha256(b"\x00\xff").hexdigest()
    script = hashlib.sha256(b"print(1)").hexdigest()
    assert package.files == [
        {"path": "asset.bin", "sha256": asset, "size": 2},
        {"path": "scripts/run.py", "sha256": script, "size": 8},
    ]
    assert package.version == hashlib.sha256(f"asset.bin{asset}scripts/run.py{script}".encode()).hexdigest()[:16]
    (tmp_dir / "SKILL.md").write_bytes(b"changed")
    assert build_package(tmp_dir) == package
    (tmp_dir / "scripts/run.py").write_bytes(b"print(2)")
    assert build_package(tmp_dir).version != package.version
