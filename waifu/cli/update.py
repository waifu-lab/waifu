import argparse
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from typing import List, NoReturn, Optional

import httpx
from packaging.version import Version

from waifu._version import __version__
from waifu.cli._console import console, err_console

PACKAGE = "waifucore"
_PYPI_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
_TIMEOUT_S = 3.0


def cmd_update(args: List[str]) -> None:
    parser = argparse.ArgumentParser(prog="waifu update", description="Update waifu to the latest release")
    parser.add_argument("--check", action="store_true", help="Only check for a new version")
    parser.add_argument("--yes", "-y", action="store_true", help="Update without asking")
    ns = parser.parse_args(args)

    try:
        version = newer_version()
    except httpx.HTTPError as exc:
        err_console.print(f"[red]Could not check for updates:[/red] {exc}")
        sys.exit(1)
    if version is None:
        console.print(f"[green]waifu {__version__} is up to date[/green]")
        return
    console.print(f"Update available: [cyan]{__version__}[/cyan] → [bold green]{version}[/bold green]")
    if ns.check:
        return
    if not _is_from_index():
        err_console.print("waifu is installed from local source or git; update that source instead.")
        sys.exit(1)
    if ns.yes or _confirm():
        _install_and_exit(version)


def offer_update() -> None:
    """啟動前詢問是否更新；非互動環境、從原始碼安裝或連不上 PyPI 時直接略過。"""
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or not _is_from_index():
        return
    try:
        version = newer_version()
    except httpx.HTTPError:
        return
    if version is None:
        return
    console.print(f"Update available: [cyan]{__version__}[/cyan] → [bold green]{version}[/bold green]")
    if _confirm():
        _install_and_exit(version)


def newer_version() -> Optional[str]:
    response = httpx.get(_PYPI_URL, timeout=_TIMEOUT_S)
    response.raise_for_status()
    latest: str = response.json()["info"]["version"]
    return latest if Version(latest) > Version(__version__) else None


def _is_from_index() -> bool:
    return distribution(PACKAGE).read_text("direct_url.json") is None


def _confirm() -> bool:
    return console.input("Update now? \\[y/N] ").strip().lower() in ("y", "yes")


def _install_and_exit(version: str) -> NoReturn:
    command = _install_command(version)
    if sys.platform == "win32":
        subprocess.Popen(
            [sys.executable, "-m", "waifu.cli._update_worker", *command],
            stdin=subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        console.print("The update continues in a new window.")
        sys.exit(0)
    returncode = subprocess.run(command).returncode
    if returncode == 0:
        console.print(f"[green][OK][/green] Updated to waifu {version}. Run [bold]waifu start[/bold] to use it.")
    else:
        err_console.print("[red]Update failed.[/red]")
    sys.exit(returncode)


def _install_command(version: str) -> List[str]:
    requirement = f"{PACKAGE}=={version}"
    uv = shutil.which("uv")
    if (distribution(PACKAGE).read_text("INSTALLER") or "").strip() == "uv" and uv is not None:
        return [uv, "pip", "install", "--python", sys.executable, requirement]
    return [sys.executable, "-m", "pip", "install", requirement]
