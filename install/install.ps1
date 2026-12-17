#Requires -Version 5.1
$ErrorActionPreference = 'Stop'

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "waifu requires uv to install waifu and its plugin dependencies."
    if ((Read-Host 'Install uv now? [y/N]') -ne 'y') {
        throw "Install uv manually with: irm https://astral.sh/uv/install.ps1 | iex`nhttps://docs.astral.sh/uv/"
    }
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$HOME\.local\bin;$env:Path"
}

uv tool install --upgrade waifucore
if ($LASTEXITCODE -ne 0) {
    throw "uv tool install failed with exit code $LASTEXITCODE."
}
uv tool update-shell
& (Join-Path (uv tool dir --bin) 'waifu.exe') completion install powershell
if ($LASTEXITCODE -ne 0) {
    Write-Host "Run 'waifu completion install <shell>' to enable tab completion."
}

Write-Host "waifu installed. Open a new terminal and run 'waifu init' to get started."
