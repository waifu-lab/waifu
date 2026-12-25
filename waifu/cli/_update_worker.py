"""在獨立視窗完成更新：Windows 不能替換執行中的 waifu.exe，所以要等它結束後才安裝。"""

import msvcrt
import subprocess
import sys
import time


def main() -> None:
    sys.stdin.read()  # 原本的 waifu 結束時管線會關閉
    time.sleep(1)  # waifu.exe 比它啟動的 Python 晚一點結束
    result = subprocess.run(sys.argv[1:], stdin=subprocess.DEVNULL)
    print("\nwaifu updated. Run `waifu start` to use it." if result.returncode == 0 else "\nUpdate failed.")
    print("Press any key to close this window.")
    msvcrt.getch()


if __name__ == "__main__":
    main()
