# 把 Duck Lab（8788）以"后台脱离"的方式启动：不挂在任何控制台窗口上。
#
# 为什么需要它：`启动鸭子实验室-8788.cmd` 是前台进程——窗口就是服务，关窗口 /
# 注销 / 远程桌面断开都会把 python 一起带走，日志里连一行结束语都没有。这正是
# "开一整天，第二天进来连不上"最常见的死法。这里用 Start-Process 起一个独立
# 进程（Hidden，无控制台），再把 stdout/stderr 重定向到 _logs\lab.out.log /
# lab.err.log，于是关掉任何窗口都不影响它。
#
# 用法：
#   pwsh -File tools\lab-daemon.ps1                 # 没在跑就启动
#   pwsh -File tools\lab-daemon.ps1 -Restart        # 先停掉旧的再起（改了 .py 之后）
#   pwsh -File tools\lab-daemon.ps1 -Status         # 只看状态
param(
    [switch]$Restart,
    [switch]$Status,
    [int]$Port = 8788
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))   # …\microduck
$labDir = Join-Path $root 'microduck-lab\microduck_local'
$py = Join-Path $labDir '.venv\Scripts\python.exe'
$logs = Join-Path $root '_logs'
$outLog = Join-Path $logs 'lab.out.log'
$errLog = Join-Path $logs 'lab.err.log'

function Get-LabPid {
    (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1).OwningProcess
}

if (-not (Test-Path $py)) {
    Write-Host "找不到 Python 环境：$py" -ForegroundColor Red
    Write-Host "先跑 microduck-lab\scripts\win\start-lab.ps1 装一次环境。" -ForegroundColor Yellow
    exit 1
}
if (-not (Test-Path $logs)) { New-Item -ItemType Directory -Path $logs | Out-Null }

$running = Get-LabPid
if ($Status) {
    if ($running) {
        Write-Host "8788 在跑：pid $running  $((Get-Process -Id $running).StartTime)" -ForegroundColor Green
    } else {
        Write-Host "8788 没有在监听。" -ForegroundColor Yellow
    }
    exit 0
}

if ($running -and $Restart) {
    Write-Host "停掉旧的 pid $running …"
    $parent = (Get-CimInstance Win32_Process -Filter "ProcessId=$running").ParentProcessId
    Stop-Process -Id $running -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

if (Get-LabPid) {
    Write-Host "8788 已经在跑（pid $(Get-LabPid)），不重复启动。" -ForegroundColor Green
    exit 0
}

Write-Host "启动（后台、脱离窗口）…"
$proc = Start-Process -FilePath $py `
    -ArgumentList '-u', '-m', 'microduck_local.viz_server', '--host', '0.0.0.0' `
    -WorkingDirectory $labDir `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
    -WindowStyle Hidden -PassThru

for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    if (Get-LabPid) { break }
    if ($proc.HasExited) {
        Write-Host "启动失败，退出码 $($proc.ExitCode)。看 $errLog" -ForegroundColor Red
        Get-Content $errLog -Tail 20
        exit 1
    }
}

if (-not (Get-LabPid)) {
    Write-Host "等了 30 秒 8788 还没监听，看日志：$outLog / $errLog" -ForegroundColor Red
    exit 1
}

Write-Host "8788 已就绪：pid $((Get-LabPid))" -ForegroundColor Green
Write-Host "老师机： http://127.0.0.1:$Port/lab/" -ForegroundColor Cyan
$classLine = Select-String -Path $outLog -Pattern '\[lab\] class:' -ErrorAction SilentlyContinue |
    Select-Object -Last 1
if ($classLine) { Write-Host $classLine.Line.Trim() -ForegroundColor Cyan }
Write-Host "日志：$outLog" -ForegroundColor DarkGray
