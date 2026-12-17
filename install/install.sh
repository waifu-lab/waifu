#!/bin/sh
set -e

if ! command -v uv >/dev/null 2>&1; then
    echo "waifu requires uv to install waifu and its plugin dependencies."
    printf 'Install uv now? [y/N] ' >&2
    IFS= read -r answer 2>/dev/null </dev/tty || answer=n
    if [ "$answer" = y ] || [ "$answer" = Y ]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "Install uv manually with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
        echo "https://docs.astral.sh/uv/" >&2
        exit 1
    fi
fi

uv tool install --upgrade waifucore
uv tool update-shell
"$(uv tool dir --bin)/waifu" completion install || echo "Run 'waifu completion install <shell>' to enable tab completion."

echo "waifu installed. Open a new terminal and run 'waifu init' to get started."
