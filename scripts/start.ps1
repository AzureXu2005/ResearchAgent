param([switch]$Install)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '创建 Python 虚拟环境失败' }
    $Install = $true
}
if ($Install) {
    & ./.venv/Scripts/python.exe -m pip install -e '.[dev]'
    if ($LASTEXITCODE -ne 0) { throw 'Python 依赖安装失败' }
    Push-Location frontend
    try {
        npm ci
        if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败' }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败' }
    } finally { Pop-Location }
}
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
    Write-Host '已创建 .env。配置 DeepSeek / Qdrant / 嵌入服务后重启即可启用相应功能。'
}
if (-not (Test-Path -LiteralPath 'frontend/dist/index.html')) {
    throw '请先运行 scripts/start.ps1 -Install 完成前端构建'
}
Write-Host '本地应用：http://127.0.0.1:8000  API 文档：http://127.0.0.1:8000/docs'
& ./.venv/Scripts/python.exe -m uvicorn research_agent.main:app --host 127.0.0.1 --port 8000
