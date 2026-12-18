# Start duck-lab (the Python side) on Windows.
#
# CPU-only machines are first class: training runs with --update-device cpu,
# which the lab picks automatically when torch sees no CUDA device.
#
#   powershell -ExecutionPolicy Bypass -File scripts\win\start-lab.ps1
#
# Optional env:
#   DUCK_LAB_RUNS   where runs live (default: .\runs)
#   MICRODUCK_RL_DIR  MJCF checkout (default: sibling microduck-replica\software\training)

param([switch]$LocalOnly)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
Set-Location $here

# The Python project lives in microduck_local/, so its venv does too (that is
# where scripts/setup.sh runs `uv sync` too — keep the two paths identical).
$project = Join-Path $here "microduck_local"
$venv = Join-Path $project ".venv\Scripts\python.exe"
if (-not (Test-Path $venv)) {
  Write-Host "Creating the venv (first run only)…"
  Push-Location $project
  try {
    uv venv .venv
    uv sync --frozen
  } finally { Pop-Location }
}

# Trainings land in microduck_local/runs (that is the working directory of the
# trainer), so look for checkpoints there, not in the repo root.
if (-not $env:MICRODUCK_RUNS_DIR) { $env:MICRODUCK_RUNS_DIR = Join-Path $project "runs" }
if (-not $env:DUCK_LAB_ALLOWED_ORIGINS) { $env:DUCK_LAB_ALLOWED_ORIGINS = "localhost,127.0.0.1" }

Write-Host "duck-lab on http://127.0.0.1:8788/lab/  (runs: $env:MICRODUCK_RUNS_DIR)"
& $venv -m microduck_local.viz_server --help | Out-Null

# The page is served BY THE LAB (no training studio in front). The build is the
# static export in duck-viewer\out; without it the lab still answers the API
# but opening the URL shows a directory error.
$web = Join-Path $here "duck-viewer\out\index.html"
if (-not (Test-Path $web)) {
  Write-Host "还没有前端构建：在 duck-viewer 里跑  `$env:DUCK_VIEWER_BASE_PATH='/lab'; npm run build"
}

# 0.0.0.0 so the class can open http://<this machine's IP>:8788/lab/ — the lab
# answers /labapi itself, so nothing else needs to be running. -LocalOnly for
# a private session.
$bind = if ($LocalOnly) { "127.0.0.1" } else { "0.0.0.0" }
if (-not $LocalOnly) {
  $ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Ignore |
    Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and
                   $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress)
  if ($ip) { Write-Host "教室模式：学生打开 http://${ip}:8788/lab/ （这台机器只跑这一个服务）" }
}

# --checkpoints wants ONE run dir, so hand every finished run in runs/ to the
# positional roster instead (each run dir carries its own policy.onnx).
$runs = @(Get-ChildItem -LiteralPath $env:MICRODUCK_RUNS_DIR -Directory -ErrorAction Ignore |
  Where-Object { Test-Path (Join-Path $_.FullName "policy.onnx") } |
  ForEach-Object FullName)
$lab = Join-Path $project ".venv\Scripts\duck-lab.exe"
if ($runs.Count -gt 0) {
  Write-Host "ducks: $($runs.Count) run(s) -> $([string]::Join(', ', ($runs | ForEach-Object { Split-Path -Leaf $_ })))"
  & $lab --host $bind @runs
} else {
  Write-Host "runs/ 里还没有带 policy.onnx 的训练结果，先用内置 playroom 场景启动（界面仍可用）。"
  & $lab --host $bind --world playroom
}