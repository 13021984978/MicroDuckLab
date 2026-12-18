# Build duck-viewer as the studio's /lab page (same origin, same port).
#
#   powershell -ExecutionPolicy Bypass -File microduck-lab\scripts\win\build-viewer-embed.ps1
#
# Produces a static export under duck-viewer\out (basePath /lab) and copies it
# into microduck-replica\software\training-studio\web\lab, where the studio's
# server.py serves it at http://127.0.0.1:8094/lab/ and tunnels its API at
# /labapi/*. Re-run this after changing any duck-viewer code; the dev server
# (start-viewer.ps1, port 63317) is still the fast loop for development.

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$lab = Split-Path -Parent (Split-Path -Parent $here)          # microduck-lab
$repo = Split-Path -Parent $lab                               # microduck-win
$viewer = Join-Path $lab "duck-viewer"
$target = Join-Path $repo "microduck-replica\software\training-studio\web\lab"

$node = "C:\Program Files\nodejs"
if (Test-Path $node) { $env:PATH = "$node;$env:PATH" }

$env:DUCK_VIEWER_BASE_PATH = "/lab"
Set-Location $viewer
& "$node\npx.cmd" next build
if ($LASTEXITCODE -ne 0) { throw "next build 失败" }

if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
New-Item -ItemType Directory -Path $target | Out-Null
Copy-Item -Path (Join-Path $viewer "out\*") -Destination $target -Recurse -Force

$count = (Get-ChildItem -LiteralPath $target -Recurse -File | Measure-Object).Count
Write-Host "鸭子实验室前端已导出到 $target（$count 个文件）"
Write-Host "训练台会把它挂在 http://127.0.0.1:8094/lab/ ，与训练台同端口。"
