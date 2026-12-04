<#
    Build a portable (no Python install required) MiaChat bundle.

    What it does
    ------------
    1. dist\MiaChat\runtime\   <- a copy of the vanilla CPython that runs .venv
                                  plus every package from .venv\Lib\site-packages
    2. dist\MiaChat\miachat\   <- application source (app.py, requirements.txt)
    3. dist\MiaChat\models\    <- BAAI/bge-small-zh-v1.5 copied out of the HF cache,
                                  so the first start works offline
    4. dist\MiaChat\.env       <- generated from your current .env
                                  (same DEEPSEEK_API_KEY, fresh AUTH_TOKEN,
                                   QDRANT_PATH=data/qdrant, OPEN_BROWSER=1)
    5. dist\MiaChat\启动 MiaChat.bat + 使用说明.txt

    Usage
    -----
      powershell -ExecutionPolicy Bypass -File build_portable.ps1
      powershell -ExecutionPolicy Bypass -File build_portable.ps1 -Zip 1
      powershell -ExecutionPolicy Bypass -File build_portable.ps1 -LoginPassword "8888"

    Notes
    -----
    * Never copies my_qdrant_db (your own memories) into the bundle.
    * The bundle is fully self-contained; nothing is written to the registry.
    * Keep this file saved as UTF-8 WITH BOM: Windows PowerShell 5.1 reads
      BOM-less scripts as ANSI, and the Chinese strings below would break
      the parser. Re-save with BOM after editing.
#>
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "dist\MiaChat"),
    [int]$Zip = 0,
    [string]$LoginPassword = "0000"
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$SitePackages = Join-Path $Root ".venv\Lib\site-packages"
$HfModel = Join-Path $env:USERPROFILE ".cache\huggingface\hub\models--BAAI--bge-small-zh-v1.5"

function Copy-Tree {
    param(
        [string]$Source,
        [string]$Destination,
        [string[]]$ExcludeDirs = @()
    )
    $rc = @($Source, $Destination, "/E", "/MT:8", "/NFL", "/NDL", "/NJH", "/NJS", "/nc", "/ns", "/np")
    if ($ExcludeDirs.Count -gt 0) {
        $rc += "/XD"
        $rc += $ExcludeDirs
    }
    & robocopy @rc | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed (exit $LASTEXITCODE) copying $Source"
    }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $enc)
}

function Get-TreeSizeMb {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return 0 }
    $sum = (Get-ChildItem $Path -Recurse -File -ErrorAction SilentlyContinue |
            Measure-Object Length -Sum).Sum
    return [math]::Round($sum / 1MB, 0)
}

# ---------------------------------------------------------------- 0. preflight
Write-Host "[0/7] preflight ..." -ForegroundColor Cyan
foreach ($p in @($Py, $SitePackages, $HfModel, (Join-Path $Root "app.py"))) {
    if (-not (Test-Path $p)) { throw "missing: $p" }
}

$BasePython = (& $Py -c "import sys; print(sys.base_prefix)").Trim()
if (-not (Test-Path $BasePython)) { throw "python base_prefix not found: $BasePython" }

$current = @{}
$envPath = Join-Path $Root ".env"
if (Test-Path $envPath) {
    foreach ($line in [System.IO.File]::ReadAllLines($envPath)) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') {
            $current[$matches[1]] = $matches[2].Trim()
        }
    }
}
$apiKey = $current["DEEPSEEK_API_KEY"]
if ([string]::IsNullOrWhiteSpace($apiKey) -or $apiKey -like "sk-xxx*") {
    throw "请在 .env 里填好 DEEPSEEK_API_KEY 再打包"
}
$authToken = (& $Py -c "import secrets; print(secrets.token_urlsafe(32))").Trim()
$model = if ($current["DEEPSEEK_MODEL"]) { $current["DEEPSEEK_MODEL"] } else { "deepseek-flash" }
$baseUrl = if ($current["DEEPSEEK_BASE_URL"]) { $current["DEEPSEEK_BASE_URL"] } else { "https://api.deepseek.com" }

# ---------------------------------------------------------------- 1. clean
Write-Host "[1/7] clean output ..." -ForegroundColor Cyan
if (Test-Path $OutDir) { Remove-Item $OutDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# ---------------------------------------------------------------- 2. runtime
Write-Host "[2/7] copy python runtime ($BasePython) ..." -ForegroundColor Cyan
$Runtime = Join-Path $OutDir "runtime"
Copy-Tree $BasePython $Runtime
# 标准库里用不到的部分：文档、Tk 图形库、头文件、自带测试
$waste = @("Doc", "tcl", "include", "Lib\test", "Lib\idlelib", "Lib\lib2to3", "Lib\turtledemo", "Lib\site-packages")
foreach ($d in $waste) {
    $p = Join-Path $Runtime $d
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}

Write-Host "[3/7] copy site-packages (this is the big one) ..." -ForegroundColor Cyan
Copy-Tree $SitePackages (Join-Path $Runtime "Lib\site-packages") @("__pycache__", (Join-Path $SitePackages "torch\include"))

# ---------------------------------------------------------------- 4. source
Write-Host "[4/7] copy application source ..." -ForegroundColor Cyan
Copy-Tree (Join-Path $Root "miachat") (Join-Path $OutDir "miachat") @("__pycache__")
Copy-Item (Join-Path $Root "app.py") $OutDir
Copy-Item (Join-Path $Root "requirements.txt") $OutDir
Copy-Item (Join-Path $Root ".env.example") $OutDir
Copy-Item (Join-Path $Root "packaging\使用说明.txt") (Join-Path $OutDir "使用说明.txt")

# ---------------------------------------------------------------- 5. model
Write-Host "[5/7] copy embedding model ..." -ForegroundColor Cyan
$modelsHub = Join-Path $OutDir "models\hub"
New-Item -ItemType Directory -Force -Path $modelsHub | Out-Null
Copy-Tree $HfModel (Join-Path $modelsHub "models--BAAI--bge-small-zh-v1.5")
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "data") | Out-Null

# ---------------------------------------------------------------- 6. config
Write-Host "[6/7] write .env and launcher ..." -ForegroundColor Cyan
$envLines = @(
    "# MiaChat 配置文件（由 build_portable.ps1 生成）",
    "# 改完保存，关掉窗口重新双击启动 MiaChat.bat 生效。",
    "",
    "DEEPSEEK_API_KEY=$apiKey",
    "DEEPSEEK_MODEL=$model",
    "DEEPSEEK_BASE_URL=$baseUrl",
    "MAX_TOKENS=1024",
    "MAX_HISTORY_MESSAGES=12",
    "",
    "LOGIN_USERNAME=mia",
    "LOGIN_PASSWORD=$LoginPassword",
    "SESSION_TTL_SECONDS=43200",
    "",
    "AUTH_TOKEN=$authToken",
    "",
    "QDRANT_COLLECTION=chat_memories",
    "QDRANT_PATH=data/qdrant",
    "MEMORY_TOP_K=3",
    "MEMORY_MIN_SCORE=0.35",
    "MEMORY_FULL_INJECT=1",
    "MEMORY_INJECT_MAX=30",
    "MEMORY_INFER=1",
    "MEM0_LLM_MAX_TOKENS=1024",
    "EXPOSE_MEMORIES=0",
    "",
    "APP_TIMEZONE=Asia/Shanghai",
    "",
    "APP_HOST=127.0.0.1",
    "APP_PORT=8000",
    "OPEN_BROWSER=1"
)
Write-Utf8NoBom (Join-Path $OutDir ".env") ($envLines -join "`r`n")

$launcher = @'
@echo off
chcp 65001 >nul
title MiaChat
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

if not exist "runtime\python.exe" (
    echo [ERROR] runtime\python.exe is missing. Please extract the archive again.
    pause
    exit /b 1
)
if not exist ".env" (
    echo [ERROR] .env is missing. Please extract the archive again.
    pause
    exit /b 1
)

"runtime\python.exe" app.py
if errorlevel 1 pause
'@
Write-Utf8NoBom (Join-Path $OutDir "启动 MiaChat.bat") $launcher

# ---------------------------------------------------------------- 7. verify
Write-Host "[7/7] verify runtime ..." -ForegroundColor Cyan
$packedPy = Join-Path $Runtime "python.exe"
# 子进程会把 DeprecationWarning 打到 stderr，这里必须吞掉，否则会被当成本脚本的异常
$ErrorActionPreference = "Continue"
$probe = & $packedPy -W ignore -c "import torch, transformers, fastapi, mem0, fitz; print(torch.__version__)" 2>$null
$probeRc = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($probeRc -ne 0) {
    throw "打包出的 runtime 无法导入依赖（退出码 $probeRc），先修好再发出去"
}
Write-Host "      OK: torch $(@($probe) | Where-Object { $_ } | Select-Object -Last 1)" -ForegroundColor Green

$sizeMb = Get-TreeSizeMb $OutDir
Write-Host ""
Write-Host "done: $OutDir  ($sizeMb MB)" -ForegroundColor Green
Write-Host "next: run  dist\MiaChat\启动 MiaChat.bat  to test it locally"

if ($Zip -eq 1) {
    Write-Host "compressing ..." -ForegroundColor Cyan
    $zipPath = "$OutDir.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    $sevenZip = "C:\Program Files\7-Zip\7z.exe"
    # 在父目录里压缩，包里才会有一个 MiaChat\ 顶层目录，解压出来不至于散一地
    $packParent = Split-Path $OutDir -Parent
    $packName = Split-Path $OutDir -Leaf
    Push-Location $packParent
    try {
        if (Test-Path $sevenZip) {
            & $sevenZip a -tzip -mx=5 $zipPath $packName | Out-Null
        } else {
            Compress-Archive -Path $packName -DestinationPath $zipPath -CompressionLevel Optimal
        }
    } finally {
        Pop-Location
    }
    $zipMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 0)
    Write-Host "done: $zipPath  ($zipMb MB)" -ForegroundColor Green
}
