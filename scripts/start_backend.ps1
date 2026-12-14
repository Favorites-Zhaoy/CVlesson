<#
.SYNOPSIS
  一键启动 CV Atlas 本地 FastAPI 后端。

.DESCRIPTION
  依次探测 .venv、PATH 中的 python 与 py 启动器下的各个 Python，选用第一个已安装
  fastapi / uvicorn / opencv / torch 的解释器，在 8000 起的空闲端口启动 uvicorn。端口不是 8000 时，会打印在浏览器控制台
  设置自定义后端地址的命令（前端从 localStorage 的 cv_api_base 读取）。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/start_backend.ps1
  powershell -ExecutionPolicy Bypass -File scripts/start_backend.ps1 -Port 8010 -BindHost 0.0.0.0
#>
param(
  [int]$Port = 8000,
  [string]$BindHost = '127.0.0.1',
  [switch]$Reload,
  [switch]$Install
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root 'backend'

$probe = 'import fastapi, uvicorn, cv2, torch, torchvision'

function Get-PythonCandidates {
  $list = @()
  foreach ($path in @((Join-Path $root '.venv\Scripts\python.exe'), (Join-Path $backend '.venv\Scripts\python.exe'))) {
    if (Test-Path $path) { $list += ,@($path) }
  }
  if (Get-Command python -ErrorAction SilentlyContinue) { $list += ,@('python') }
  if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($line in (& py -0p 2>$null)) {
      if ($line -match '-V:(\d+\.\d+)') { $list += ,@('py', "-$($Matches[1])") }
    }
  }
  return $list
}

function Test-Python([string[]]$candidate) {
  $exe = $candidate[0]
  $rest = @()
  if ($candidate.Count -gt 1) { $rest = $candidate[1..($candidate.Count - 1)] }
  & $exe @rest -c $probe *> $null
  return ($LASTEXITCODE -eq 0)
}

function Test-PortFree([int]$candidate) {
  $listener = $null
  try {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $candidate)
    $listener.Start()
    return $true
  } catch {
    return $false
  } finally {
    if ($listener) { $listener.Stop() }
  }
}

$candidates = @(Get-PythonCandidates)
if ($candidates.Count -eq 0) { throw '未找到 Python。请安装 Python 3.10+，或在 CV/.venv 中创建虚拟环境。' }
$python = $null
foreach ($candidate in $candidates) {
  if (Test-Python $candidate) { $python = $candidate; break }
}
if (-not $python) {
  $python = $candidates[0]
  $hint = "$($python -join ' ') -m pip install -r `"$(Join-Path $backend 'requirements.txt')`" ultralytics"
  if (-not $Install) {
    throw "没有找到已安装 fastapi / uvicorn / opencv / torch 的 Python。请先执行：$hint（或加 -Install 参数自动安装）"
  }
  Write-Host "[CV Atlas] 正在安装依赖：$hint" -ForegroundColor Yellow
  $exe = $python[0]
  $prefix = @()
  if ($python.Count -gt 1) { $prefix = $python[1..($python.Count - 1)] }
  & $exe @prefix -m pip install -r (Join-Path $backend 'requirements.txt') ultralytics
  if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请检查网络后重试。' }
}
$exe = $python[0]
$prefix = @()
if ($python.Count -gt 1) { $prefix = $python[1..($python.Count - 1)] }
Write-Host "[CV Atlas] Python：$($python -join ' ')"
& $exe @prefix -c "import ultralytics" *> $null
if ($LASTEXITCODE -ne 0) {
  Write-Host '[CV Atlas] 未安装 ultralytics：Ch.5 YOLO、Ch.7 跟踪与 Ch.8 姿态上传实验不可用（pip install ultralytics）。' -ForegroundColor Yellow
}

$chosen = $Port
while (-not (Test-PortFree $chosen)) {
  if ($chosen -ge $Port + 10) { throw "端口 $Port-$($Port + 10) 均被占用，请用 -Port 指定其他端口。" }
  $chosen++
}
if ($chosen -ne $Port) { Write-Host "[CV Atlas] 端口 $Port 已占用，改用 $chosen。" -ForegroundColor Yellow }

$url = "http://127.0.0.1:$chosen"
Write-Host "[CV Atlas] 后端地址：$url  （健康检查 $url/api/health）" -ForegroundColor Green
if ($chosen -ne 8000) {
  Write-Host "[CV Atlas] 前端默认连接 8000。请在实时实验台的后端地址栏填入 $url，"
  Write-Host "           或在浏览器控制台执行：localStorage.setItem('cv_api_base', '$url')"
}
Write-Host '[CV Atlas] 按 Ctrl+C 停止。'

$arguments = @('-m', 'uvicorn', 'app:app', '--host', $BindHost, '--port', "$chosen")
if ($Reload) { $arguments += '--reload' }
Push-Location $backend
try {
  & $exe @prefix @arguments
} finally {
  Pop-Location
}
