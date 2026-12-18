# Start the duck-viewer (3D front end) on Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\win\start-viewer.ps1
#
# Optional env:
#   PORT                      dev port (default 63317)
#   DUCK_VIEWER_DEV_ORIGINS   extra hosts allowed to load dev chunks
#                             (default *.trycloudflare.com, for tunnels)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$viewer = Join-Path $here "duck-viewer"
Set-Location $viewer

if (-not (Test-Path (Join-Path $viewer "node_modules"))) {
  Write-Host "Installing node dependencies (first run only)…"
  npm install
}

$port = if ($env:PORT) { $env:PORT } else { "63317" }
if (-not $env:DUCK_VIEWER_DEV_ORIGINS) { $env:DUCK_VIEWER_DEV_ORIGINS = "*.trycloudflare.com" }

Write-Host "duck-viewer on http://127.0.0.1:$port"
npx next dev -p $port