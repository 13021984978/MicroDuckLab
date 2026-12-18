# 打「鸭子实验室一键部署包」（只含 lab，不含训练台）。
#
# 用法（在 microduck-lab 仓库根目录）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\win\make-deploy-bundle.ps1
#   ... -OutDir D:\dist -SkipBuild          # 换输出目录 / 跳过一次前端构建
#
# 产出：<OutDir>\MicroduckLab-一键部署包-<yyyy-MM-dd>.zip
#
# 包里的目录结构不是随便排的，它跟着源码里的路径约定走：
#   microduck_local/src/microduck_local/lab/robots.py   POLICIES_DIR = <repo>/microduck/policies
#   microduck_local/src/microduck_local/contract.py     MICRODUCK_RL_DIR = <repo>/microduck_rl
#   microduck_local/src/microduck_local/brain/brain_env.py  POLICIES_DIR = microduck_rl/../microduck/policies
# 所以 microduck-lab/ 下必须是 microduck_local + duck-viewer + microduck + microduck_rl 四个平级目录。
param(
    [string]$OutDir = "",
    [string]$EngineDir = "",
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # microduck-lab
if (-not (Test-Path (Join-Path $repo "microduck_local\src\microduck_local\viz_server.py"))) {
    Write-Host "  这个脚本要在 microduck-lab 仓库里跑（找不到 microduck_local\src\microduck_local\viz_server.py）。" -ForegroundColor Red
    exit 1
}
if (-not $OutDir) { $OutDir = Split-Path -Parent $repo }        # 默认丢在仓库的上一级
$name = "MicroduckLab-一键部署包-" + (Get-Date -Format "yyyy-MM-dd")
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$stage = Join-Path ([IO.Path]::GetTempPath()) "microduck-bundle-$stamp"
$pkg = Join-Path $stage "MicroduckLab"
$lab = Join-Path $pkg "microduck-lab"

# MJCF 引擎：仓库里有 microduck_rl 就用它，否则找 replica 里那份（同一批文件）
if (-not $EngineDir) {
    foreach ($cand in @(
        (Join-Path $repo "microduck_rl"),
        (Join-Path (Split-Path -Parent $repo) "microduck-replica\software\training")
    )) {
        if (Test-Path (Join-Path $cand "src\mjlab_microduck\robot\microduck\scene_walk.xml")) {
            $EngineDir = $cand; break
        }
    }
}
if (-not $EngineDir) {
    Write-Host "  找不到 MJCF 引擎（microduck_rl），用 -EngineDir 指一下。" -ForegroundColor Red
    exit 1
}

Write-Host "  仓库：   $repo"
Write-Host "  引擎：   $EngineDir"
Write-Host "  输出：   $OutDir"

# ---------------------------------------------------------------- 1) 前端构建
if (-not $SkipBuild) {
    Write-Host "  构建前端（basePath=/lab）…" -ForegroundColor Cyan
    Push-Location (Join-Path $repo "duck-viewer")
    $env:DUCK_VIEWER_BASE_PATH = "/lab"
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Host "  前端构建失败。" -ForegroundColor Red; exit 1 }
    Pop-Location
}
$out = Join-Path $repo "duck-viewer\out"
if (-not (Test-Path (Join-Path $out "index.html"))) {
    Write-Host "  没有 duck-viewer\out\index.html —— 先构建前端。" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------- 2) 铺目录
Write-Host "  铺目录…" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $lab | Out-Null

# 2a) 启动器 / 说明书（deploy\lab-bundle 是模板，原样搬）
Copy-Item (Join-Path $repo "deploy\lab-bundle\*") $pkg -Recurse -Force

# 2b) 后端源码（runs 只要一个空壳，训练记录留在原机器）
$dstLocal = Join-Path $lab "microduck_local"
New-Item -ItemType Directory -Force -Path $dstLocal | Out-Null
foreach ($item in @("src", "clips", "scenarios", "brains", "policies")) {
    $src = Join-Path $repo "microduck_local\$item"
    if (Test-Path $src) { Copy-Item $src (Join-Path $dstLocal $item) -Recurse -Force }
}
foreach ($f in @("pyproject.toml", "uv.lock", "README.md", "teach-weights.json")) {
    $src = Join-Path $repo "microduck_local\$f"
    if (Test-Path $src) { Copy-Item $src (Join-Path $dstLocal $f) -Force }
}
New-Item -ItemType Directory -Force -Path (Join-Path $dstLocal "runs") | Out-Null
Set-Content -Path (Join-Path $dstLocal "runs\README.txt") -Encoding utf8 -Value `
    "训练记录目录（本机生成）。包内留空：训练台不在这个包里，实验室自己不需要历史 runs。"

# 2c) 前端静态产物
$dstViewer = Join-Path $lab "duck-viewer"
New-Item -ItemType Directory -Force -Path $dstViewer | Out-Null
Copy-Item $out (Join-Path $dstViewer "out") -Recurse -Force

# 2d) 动作库（出厂走路 + 官方动作 + 自己训练的）
$dstPolicies = Join-Path $lab "microduck\policies"
New-Item -ItemType Directory -Force -Path $dstPolicies | Out-Null
Copy-Item (Join-Path $repo "microduck\policies\*") $dstPolicies -Recurse -Force

# 2e) MJCF 引擎（只要 robot/：模型 + 网格；tasks/ 要装 mjlab，包里用不上）
$dstRobot = Join-Path $lab "microduck_rl\src\mjlab_microduck"
New-Item -ItemType Directory -Force -Path $dstRobot | Out-Null
Copy-Item (Join-Path $EngineDir "src\mjlab_microduck\robot") (Join-Path $dstRobot "robot") -Recurse -Force

# 2f) 瘦身：缓存、日志、字节码
Get-ChildItem $pkg -Recurse -Directory -Include "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules" -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $pkg -Recurse -File -Include "*.pyc", "*.log", ".DS_Store", "MUJOCO_LOG.TXT" -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue

# 2g) 时间戳归位：zip 只认 1980–2107。alpha_walking.onnx 是从上游 tar 里解出来的，
#     时间戳是 1970-01-01，Compress-Archive 会直接报 "DateTimeOffset ... cannot be
#     converted into a Zip file timestamp" 然后整个包打不出来。
$lo = Get-Date "1980-01-02"; $hi = Get-Date "2107-01-01"; $now = Get-Date
Get-ChildItem $pkg -Recurse -File | Where-Object { $_.LastWriteTime -lt $lo -or $_.LastWriteTime -gt $hi } |
    ForEach-Object { $_.LastWriteTime = $now }

# ---------------------------------------------------------------- 3) 压包
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$zip = Join-Path $OutDir "$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Write-Host "  压缩…" -ForegroundColor Cyan
Add-Type -AssemblyName System.IO.Compression.FileSystem
# $stage 作为根目录，包内顶层就是 MicroduckLab\
[IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [IO.Compression.CompressionLevel]::Optimal, $false)
Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue

$f = Get-Item $zip
Write-Host ""
Write-Host ("  完成： {0}  ({1:N1} MB)" -f $f.FullName, ($f.Length / 1MB)) -ForegroundColor Green
Write-Host "  校验： 解开后双击「安装环境.cmd」→「启动实验室.cmd」"
