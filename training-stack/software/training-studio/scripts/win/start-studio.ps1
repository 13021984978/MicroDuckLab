# Start Microduck Training Studio on Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\win\start-studio.ps1
#
# Modes:
#   -Demo      full UI, synthetic curves, no GPU, no training engine.
#              This is what a machine without a discrete GPU gets.
#   (default)  real mode: needs the mjlab engine and a CUDA GPU. The script
#              refuses early with a readable message instead of failing inside
#              the trainer.
#   -NoLab     do not auto-start duck-lab (8788). The 🦆 鸭子实验室 page then
#              shows "后端没有运行" until you start it yourself.
#   -LAN       classroom mode: listen on 0.0.0.0 so the other 12 machines on
#              the LAN can open http://<this-ip>:8094/lab and log in with
#              their seat number. Without it the studio is 127.0.0.1-only.

param([switch]$Demo, [switch]$NoLab, [switch]$LAN)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
# scripts\win -> training-studio (two levels up: win/, then scripts/)
$studio = Split-Path -Parent (Split-Path -Parent $here)
Set-Location $studio

# 本项目的 git / uv 用的是便携版本，放在 ~\.local 下，不在系统 PATH 里。
# 如果这个脚本是从一个 PATH 被裁剪过的进程拉起的（例如别的程序调用它），
# rsl_rl 导入时会因为找不到 git 报 "Bad git executable"。这里先把它们补进去。
$portableDirs = @((Join-Path $env:USERPROFILE ".local\git\cmd"), (Join-Path $env:USERPROFILE ".local\bin"))
foreach ($dir in $portableDirs) {
  if ((Test-Path -LiteralPath $dir) -and ($env:Path -notlike "*$dir*")) { $env:Path = "$dir;$env:Path" }
}
if (-not $env:GIT_PYTHON_GIT_EXECUTABLE) {
  $gitExe = Join-Path $env:USERPROFILE ".local\git\cmd\git.exe"
  if (Test-Path -LiteralPath $gitExe) { $env:GIT_PYTHON_GIT_EXECUTABLE = $gitExe }
}

$python = Join-Path $studio "..\training\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if (-not $Demo) {
  & $python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)" 2>$null
  if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "这台机器没有可用的 CUDA GPU，真实训练模式无法启动。" -ForegroundColor Yellow
    Write-Host "可以直接用演示模式（界面、导出、DLC 打包都可用）：" -ForegroundColor Yellow
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\win\start-studio.ps1 -Demo"
    Write-Host ""
    Write-Host "要做 CPU 训练，请用 duck-lab 那一侧（脚本 scripts\win\start-lab.ps1），"
    Write-Host "它的 PPO 更新可以跑在 CPU 上。"
    exit 2
  }
}

$argsList = @("run.py", "--port", "8094", "--state-dir", (Join-Path $studio "state-real"))
if ($Demo) { $argsList = @("run.py", "--demo", "--port", "8094", "--state-dir", (Join-Path $studio "state")) }
if ($LAN) { $argsList += "--lan" }

# One entry point: the studio serves the whole duck stack. If duck-lab (8788) is
# not up, the 🦆 鸭子实验室 page has nothing to draw, so start it here in the
# background and wait for its port. The studio forwards /labapi/* to it.
$labPort = 8788
# 合并仓库布局：training-studio\..\..\.. = 仓库根（training-stack\software\training-studio）
$repo = (Resolve-Path -LiteralPath (Join-Path $studio "..\..\..")).Path
$labScript = Join-Path $repo "scripts\win\start-lab.ps1"
$labUp = Get-NetTCPConnection -LocalPort $labPort -State Listen -ErrorAction SilentlyContinue
if (-not $NoLab -and -not $labUp) {
  if (Test-Path -LiteralPath $labScript) {
    Write-Host "Starting duck-lab (8788)..."
    # Hidden on purpose: a minimized console window is one stray click away from
    # killing the lab (closing the window ends the python process silently, the
    # 🦆 page then says 未连接). Keep the window invisible and log to _logs so a
    # dead lab still leaves evidence to read.
    $labLogs = Join-Path $repo "_logs"
    $labOut = Join-Path $labLogs "lab.out.log"
    $labErr = Join-Path $labLogs "lab.err.log"
    if (-not (Test-Path -LiteralPath $labLogs)) { New-Item -ItemType Directory -Path $labLogs -Force | Out-Null }
    # Absolute path: this session's PATH may not carry powershell.exe.
    $psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    Start-Process -FilePath $psExe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $labScript) -WindowStyle Hidden -RedirectStandardOutput $labOut -RedirectStandardError $labErr
    for ($i = 0; $i -lt 60; $i++) {
      Start-Sleep -Seconds 2
      if (Get-NetTCPConnection -LocalPort $labPort -State Listen -ErrorAction SilentlyContinue) { break }
    }
    if (-not (Get-NetTCPConnection -LocalPort $labPort -State Listen -ErrorAction SilentlyContinue)) {
      Write-Host "duck-lab did not come up within 2 minutes; the duck-lab page will say the backend is down." -ForegroundColor Yellow
      Write-Host "see $labOut / $labErr" -ForegroundColor Yellow
    }
  } else {
    Write-Host "missing $labScript - the duck lab page needs it." -ForegroundColor Yellow
  }
}

Write-Host "studio on http://127.0.0.1:8094  (demo=$Demo)   duck lab: http://127.0.0.1:8094/lab/"
if ($LAN) {
  $ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
         Where-Object { $_.IPAddress -match '^(192\.168|10\.|172\.(1[6-9]|2\d|3[01]))\.' } |
         Select-Object -First 1).IPAddress
  if ($ip) {
    Write-Host "教室模式：学生打开 http://${ip}:8094/lab/ ，输入座位号登录（0=老师主机，1-12=学生）。" -ForegroundColor Cyan
  } else {
    Write-Host "教室模式：监听 0.0.0.0:8094（未找到局域网 IPv4，用 ipconfig 查本机地址）。" -ForegroundColor Yellow
  }
}

& $python @argsList