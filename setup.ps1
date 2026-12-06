# Real-time voice converter setup (Windows).
# Seed-VC is installed as a pip package; model weights download on first run.
param(
    [switch]$SkipModels,
    [string]$Proxy = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = "1"
$Py = Join-Path $Root ".venv\Scripts\python.exe"

function Ensure-Git {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "找不到 git，请先安装 Git for Windows 并加入 PATH。"
    }
}

function Invoke-Pip {
    param([string[]]$Arguments)
    Write-Host "`n>>> pip $($Arguments -join ' ')" -ForegroundColor Cyan
    & $Py -m pip install @Arguments
    if ($LASTEXITCODE -ne 0) { throw "pip install 失败" }
}

function Get-File {
    param(
        [string]$Url,
        [string]$OutFile,
        [switch]$UseProxy,
        [long]$ExpectedSize = 0
    )
    if (Test-Path $OutFile) {
        $len = (Get-Item $OutFile).Length
        if ($len -gt 0 -and ($ExpectedSize -eq 0 -or $len -eq $ExpectedSize)) {
            Write-Host "已存在，跳过：$OutFile"
            return
        }
        Remove-Item -Force $OutFile
    }
    $dir = Split-Path -Parent $OutFile
    if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $tmp = "$OutFile.part"
    $curlArgs = @("-L", "--fail", "--retry", "3", "-C", "-", "-o", $tmp, $Url)
    if ($UseProxy -and $Proxy) { $curlArgs = @("-x", $Proxy) + $curlArgs }
    Write-Host "下载：$Url"
    & curl.exe @curlArgs
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -Force $tmp -ErrorAction SilentlyContinue
        $curlArgs = @("-L", "--fail", "--retry", "3", "-o", $tmp, $Url)
        if ($UseProxy -and $Proxy) { $curlArgs = @("-x", $Proxy) + $curlArgs }
        & curl.exe @curlArgs
        if ($LASTEXITCODE -ne 0) { throw "下载失败：$Url" }
    }
    Move-Item -Force $tmp $OutFile
    $actual = (Get-Item $OutFile).Length
    if ($ExpectedSize -gt 0 -and $actual -ne $ExpectedSize) {
        Remove-Item -Force $OutFile
        throw "文件大小校验失败：$OutFile ($actual != $ExpectedSize)"
    }
}

Write-Host "=== 1/4 Python 3.10 虚拟环境 ===" -ForegroundColor Green
if (-not (Test-Path $Py)) {
    py -3.10 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "无法创建 .venv，请确认已安装 Python 3.10（py -3.10 --version）" }
}
& $Py -m pip install -q -U pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip 升级失败" }

Write-Host "=== 2/4 PyTorch 2.3.1 + cu121（本地 wheel） ===" -ForegroundColor Green
New-Item -ItemType Directory -Force -Path wheels | Out-Null
$torchWheel = "wheels\torch-2.3.1+cu121-cp310-cp310-win_amd64.whl"
$audioWheel = "wheels\torchaudio-2.3.1+cu121-cp310-cp310-win_amd64.whl"
Get-File -Url "https://mirrors.nju.edu.cn/pytorch/whl/cu121/torch-2.3.1%2Bcu121-cp310-cp310-win_amd64.whl" -OutFile $torchWheel -ExpectedSize 2423503526
Get-File -Url "https://mirrors.nju.edu.cn/pytorch/whl/cu121/torchaudio-2.3.1%2Bcu121-cp310-cp310-win_amd64.whl" -OutFile $audioWheel -ExpectedSize 4062356
Get-File -Url "https://mirrors.nju.edu.cn/pytorch/whl/cu121/torchvision-0.18.1%2Bcu121-cp310-cp310-win_amd64.whl" -OutFile $visionWheel -ExpectedSize 5678698
Invoke-Pip -Arguments @("--find-links=wheels", "--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple",
    "torch==2.3.1+cu121", "torchaudio==2.3.1+cu121", "torchvision==0.18.1+cu121")

Write-Host "=== 3/4 Seed-VC 及实时音频依赖 ===" -ForegroundColor Green
Invoke-Pip -Arguments @("-r", "requirements.txt", "-c", "constraints.txt",
    "--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple",
    "--extra-index-url", "https://mirrors.nju.edu.cn/pytorch/whl/cu121")
Invoke-Pip -Arguments @("--no-deps", "-e", ".")

Write-Host "=== 4/4 目录与配置 ===" -ForegroundColor Green
New-Item -ItemType Directory -Force -Path checkpoints | Out-Null
New-Item -ItemType Directory -Force -Path outputs | Out-Null
if (-not (Test-Path "config.yaml")) { Copy-Item "config.example.yaml" "config.yaml" }
if (-not $SkipModels) {
    Write-Host "模型会在首次 convert/stream 时自动下载到 checkpoints/。" -ForegroundColor Yellow
    Write-Host "首次下载包含 wav2vec2-xls-r-300m（约 1.2 GB），请耐心等待。"
}
Write-Host ""
Write-Host "安装完成。下一步：" -ForegroundColor Green
Write-Host "  1. 放一个 3–30 秒参考音频到 voices/reference.wav"
Write-Host "  2. 编辑 config.yaml 的 vc.ref_audio / audio.output_device"
Write-Host "  3. 文件转换：.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli convert input.wav -o out.wav"
Write-Host "  4. 实时转换：.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli stream --seconds 10"
