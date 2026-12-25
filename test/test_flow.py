"""
之後刪除
"""

import pytest
from conftest import dispatch_with_approvals, make_request

from waifu.plugin.builtin import ToolPlugin
from waifu.tool.read import read_tool
from waifu.tool.shell import shell_tool
from waifu.tool.webfetch import webfetch_tool
from waifu.tool.write import write_tool
from waifu.waifu import Waifu


pytestmark = pytest.mark.online


@pytest.fixture(scope="module")
async def waifu(waifu_config, isolated_paths):
    """建立真實 Waifu 實例，掛載所有基礎工具"""
    w = Waifu(waifu_config, paths=isolated_paths)
    await w.plugin(ToolPlugin("basic", [read_tool, write_tool, shell_tool, webfetch_tool]))
    yield w
    await w.stop()


async def test_plain_qa(waifu):
    """基本問答，不需要工具"""
    req = make_request("請用一句話回答：1 + 1 等於多少？")
    response = await waifu.dispatch(req)

    assert response.content.strip() != ""
    assert "2" in response.content


async def test_tool_read(waifu, tmp_dir):
    """讓 LLM 讀取一個測試檔案，驗證 read tool 被正確呼叫"""
    test_file = tmp_dir / "secret.txt"
    test_file.write_text("waifu_read_ok", encoding="utf-8")

    req = make_request(f"請使用 read 工具讀取這個檔案並告訴我裡面的內容：{test_file}")
    response = await waifu.dispatch(req)

    assert "waifu_read_ok" in response.content


async def test_tool_write(waifu, tmp_dir):
    """讓 LLM 寫入一個檔案，驗證 write tool 被正確呼叫且檔案存在"""
    dest = tmp_dir / "waifu_out.txt"

    req = make_request(f"請使用 write 工具將文字 'hello_from_waifu' 寫入這個路徑：{dest}")
    response = await dispatch_with_approvals(waifu, req, write_path=dest)

    assert dest.exists(), "write tool 沒有建立檔案"
    assert "hello_from_waifu" in dest.read_text(encoding="utf-8")


async def test_tool_shell(waifu):
    """讓 LLM 執行 shell 指令，驗證 shell tool 回傳結果"""
    req = make_request("請使用 shell 工具執行 'echo waifu_shell_test'，並告訴我輸出結果")
    response = await dispatch_with_approvals(waifu, req, commands=("echo waifu_shell_test",))

    assert "waifu_shell_test" in response.content
