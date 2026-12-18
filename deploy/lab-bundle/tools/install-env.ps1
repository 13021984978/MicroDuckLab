# 安装 lab 的 Python 环境（只做一次）。
# 双击「安装环境.cmd」等价于：powershell -ExecutionPolicy Bypass -File tools\install-env.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot          # 包根目录
$proj = Join-Path $root "microduck-lab\microduck_local"
$venv = Join-Path $proj ".venv\Scripts\python.exe"
$req  = Join-Path $root "requirements-lab.txt"

Write-Host ""
Write-Host "  Microduck 实验室 —— 安装运行环境（只做一次）" -ForegroundColor Cyan
Write-Host "  ---------------------------------------------"

# 1) 找 Python 3.12：torch 2.9.1 / mujoco 3.10 的轮子只认 3.12
function Find-Py312 {
    foreach ($cand in @(@("py", "-3.12"), @("python3.12"), @("python"))) {
        $exe = $cand[0]; $pre = @($cand[1..($cand.Count - 1)] | Where-Object { $_ })
        try {
            $out = & $exe @pre -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq "3.12") {
                return ,@($exe, $pre)
            }
        } catch { }
    }
    return $null
}

$found = Find-Py312
if (-not $found) {
    Write-Host "  没找到 Python 3.12。" -ForegroundColor Yellow
    Write-Host "  去 python.org 装 3.12.x（安装时勾 Add python.exe to PATH），装完再双击本文件。"
    Write-Host "  已经装了但没进 PATH：把 python.exe 的目录加进 PATH，或用 py -3.12 启动器。"
    pause; exit 1
}
$pyExe = $found[0]; $pyPre = $found[1]
Write-Host "  用这个 Python： $pyExe $($pyPre -join ' ')"

# 2) 建 venv（就在 microduck_local\.venv，和源码里约定的路径一致）
if (-not (Test-Path $venv)) {
    Write-Host "  建虚拟环境（第一次，约 30 秒）…"
    & $pyExe @pyPre -m venv (Join-Path $proj ".venv")
    if (-not (Test-Path $venv)) { Write-Host "  建 venv 失败。" -ForegroundColor Red; pause; exit 1 }
}
& $venv -m pip install --upgrade pip wheel --quiet

# 3) 装依赖。先走默认源，失败再换清华源（国内常见）
Write-Host "  装依赖（第一次要下 300-400 MB，几分钟，别关窗口）…"
& $venv -m pip install -r $req
if ($LASTEXITCODE -ne 0) {
    Write-Host "  默认源失败，换清华源重试…" -ForegroundColor Yellow
    & $venv -m pip install -r $req -i https://pypi.tuna.tsinghua.edu.cn/simple
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "  依赖没装成功。把上面最后几行报错发出来再排查。" -ForegroundColor Red
    pause; exit 1
}

# 4) 自检：关键库能不能 import
Write-Host "  自检…"
$check = & $venv -c "import mujoco,onnxruntime,fastapi,stable_baselines3,numpy;print('mujoco',mujoco.__version__);print('onnxruntime',onnxruntime.__version__);print('fastapi',fastapi.__version__);print('sb3',stable_baselines3.__version__)"
if ($LASTEXITCODE -ne 0) { Write-Host "  自检失败：上面有报错。" -ForegroundColor Red; pause; exit 1 }
$check | ForEach-Object { Write-Host "    $_" }

Write-Host ""
Write-Host "  好了。现在双击「启动实验室.cmd」。" -ForegroundColor Green
pause
