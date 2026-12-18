# 启动鸭子实验室（lab 8788）。这个窗口就是服务本身：关掉窗口 = 关掉服务。
# 双击「启动实验室.cmd」等价于：powershell -ExecutionPolicy Bypass -File tools\start-lab.ps1
#
# 可选参数（给了就不再抢默认值）：
#   -Port 8790            换端口（教室一台机器想开两个 lab 时用）
#   -NoBrowser            不自动打开浏览器
param(
    [int]$Port = 8788,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot          # 包根目录
$proj = Join-Path $root "microduck-lab\microduck_local"
$venv = Join-Path $proj ".venv\Scripts\python.exe"
$web  = Join-Path $root "microduck-lab\duck-viewer\out\index.html"

# 0) 已经在跑就直接开页面
$listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listening) {
    Write-Host "  $Port 已经有服务在跑，直接打开页面。" -ForegroundColor Yellow
    Start-Process "http://127.0.0.1:$Port/lab/"
    Start-Sleep -Seconds 3
    exit 0
}

# 1) 环境没装就先装
if (-not (Test-Path $venv)) {
    Write-Host "  还没装运行环境，先装（只做一次）。" -ForegroundColor Yellow
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "install-env.ps1")
    if (-not (Test-Path $venv)) { Write-Host "  环境没装上，退出。" -ForegroundColor Red; pause; exit 1 }
}
if (-not (Test-Path $web)) {
    Write-Host "  缺前端构建 microduck-lab\duck-viewer\out\index.html —— 包不完整。" -ForegroundColor Red
    pause; exit 1
}

# 2) 运行时环境变量（都指向包内，不依赖机器上别的东西）
$env:PYTHONPATH = Join-Path $proj "src"
$env:MICRODUCK_RUNS_DIR = Join-Path $proj "runs"
if (-not $env:DUCK_LAB_ALLOWED_ORIGINS) { $env:DUCK_LAB_ALLOWED_ORIGINS = "localhost,127.0.0.1" }
# MJCF 引擎资产放在 microduck-lab\microduck_rl（源码会自己找到），显式指一下更保险
$env:MICRODUCK_RL_DIR = Join-Path $root "microduck-lab\microduck_rl"

# 3) 打印地址
$ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Ignore |
    Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress)

Write-Host ""
Write-Host "  Microduck 鸭子实验室" -ForegroundColor Cyan
Write-Host "  ---------------------------------------------"
Write-Host "  老师机（本机）：  http://127.0.0.1:$Port/lab/"
if ($ip) { Write-Host "  学生：            http://${ip}:$Port/lab/    （同一个 WiFi）" -ForegroundColor Green }
else     { Write-Host "  这台机器暂时没有局域网 IP，只有本机能开。" -ForegroundColor Yellow }
Write-Host "  ---------------------------------------------"
Write-Host "  关掉这个窗口 = 关掉服务。"
Write-Host ""

# 4) 12 秒后自动开浏览器，再起服务（前台，日志滚在这窗口里）
if (-not $NoBrowser) {
    Start-Process -FilePath "cmd.exe" -ArgumentList '/c', "timeout /t 12 >nul & start `"`" http://127.0.0.1:$Port/lab/" -WindowStyle Hidden
}
Set-Location $proj
& $venv -u -m microduck_local.viz_server --host 0.0.0.0 --port $Port

Write-Host ""
Write-Host "  $Port 已停止。" -ForegroundColor Yellow
pause
