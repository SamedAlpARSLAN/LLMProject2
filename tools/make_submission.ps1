# tools/make_submission.ps1
param(
  [string]$PackName = "SINEGRAF_SUBMISSION",
  [string]$ModelDirName = "SINEGRAF_CAUSAL_LM"
)

$ErrorActionPreference = "Stop"

# tools klasörünün bir üstü: dış SINEGRAF_CAUSAL_LM klasörü
$projectRoot = Split-Path -Parent $PSScriptRoot
$parentRoot  = Split-Path -Parent $projectRoot

# MODEL KÖKÜNÜ BUL (önce iç SINEGRAF_CAUSAL_LM, sonra dış)
$innerCandidate = Join-Path $projectRoot $ModelDirName
$outerCandidate = $projectRoot

function Test-ModelRoot([string] $path) {
  $need = @(
    (Join-Path $path 'config.json'),
    (Join-Path $path 'pytorch_model.bin'),
    (Join-Path $path 'modeling_sinegraf.py'),
    (Join-Path $path 'tokenization_sinegraf.py')
  )
  foreach ($p in $need) { if (-not (Test-Path -LiteralPath $p)) { return $false } }
  return $true
}

$modelRoot = $null
if (Test-ModelRoot $innerCandidate) { $modelRoot = $innerCandidate }
if (-not $modelRoot -and (Test-ModelRoot $outerCandidate)) { $modelRoot = $outerCandidate }
if (-not $modelRoot) {
  # Son çare: yakınlarda ara
  $cfgs = Get-ChildItem -LiteralPath $projectRoot -Recurse -Filter 'config.json' -File -ErrorAction SilentlyContinue
  foreach ($c in $cfgs) {
    $try = Split-Path -Parent $c.FullName
    if (Test-ModelRoot $try) { $modelRoot = $try; break }
  }
}
if (-not $modelRoot) {
  throw @"
Model kökü bulunamadı.
Aranan imzalar: config.json, pytorch_model.bin, modeling_sinegraf.py, tokenization_sinegraf.py
Denediğim:
 - $innerCandidate
 - $outerCandidate
"@
}

# README'Yİ BUL (öncelik: dış klasör)
$readmePath = $null
if (Test-Path -LiteralPath (Join-Path $projectRoot 'PROJE_KODU_README.txt')) {
  $readmePath = Join-Path $projectRoot 'PROJE_KODU_README.txt'
}
if (-not $readmePath -and $parentRoot -and (Test-Path -LiteralPath (Join-Path $parentRoot 'PROJE_KODU_README.txt'))) {
  $readmePath = Join-Path $parentRoot 'PROJE_KODU_README.txt'
}
if (-not $readmePath -and (Test-Path -LiteralPath (Join-Path $modelRoot 'PROJE_KODU_README.txt'))) {
  $readmePath = Join-Path $modelRoot 'PROJE_KODU_README.txt'
}
if (-not $readmePath) { throw "Eksik: PROJE_KODU_README.txt" }

# ÇIKIŞ YOLLARI
$stamp   = Get-Date -Format 'yyyyMMdd_HHmm'
$packDir = Join-Path $projectRoot 'submit_pack'
$stage   = Join-Path $packDir $ModelDirName
$zipOut  = Join-Path $projectRoot "$($PackName)_$stamp.zip"
$sumFile = Join-Path $projectRoot "SHA256SUMS_$stamp.txt"

if (Test-Path -LiteralPath $packDir) { Remove-Item -Recurse -Force -LiteralPath $packDir }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

# MODEL KOPYALAMA (pycache/pyc/outputs/.git/.venv hariç)
Get-ChildItem -LiteralPath $modelRoot -Recurse -File |
  Where-Object {
    $_.FullName -notmatch '\\__pycache__\\' -and
    $_.FullName -notmatch '\\outputs\\' -and
    $_.FullName -notmatch '\\\.git\\' -and
    $_.FullName -notmatch '\\\.venv\\' -and
    $_.Name -notmatch '\.pyc$'
  } |
  ForEach-Object {
    $rel  = $_.FullName.Substring($modelRoot.Length).TrimStart('\')
    $dest = Join-Path $stage $rel
    New-Item -ItemType Directory -Force -Path ([System.IO.Path]::GetDirectoryName($dest)) | Out-Null
    Copy-Item -LiteralPath $_.FullName -Destination $dest -Force
  }

# ÜSTTEKİ DESTEK DOSYALARI
Copy-Item -LiteralPath $readmePath -Destination (Join-Path $packDir 'PROJE_KODU_README.txt') -Force

# server.py (varsa parent > project > yoksa geç)
$serverSrc = $null
if ($parentRoot -and (Test-Path -LiteralPath (Join-Path $parentRoot 'server.py'))) {
  $serverSrc = Join-Path $parentRoot 'server.py'
}
if (-not $serverSrc -and (Test-Path -LiteralPath (Join-Path $projectRoot 'server.py'))) {
  $serverSrc = Join-Path $projectRoot 'server.py'
}
if ($serverSrc) {
  Copy-Item -LiteralPath $serverSrc -Destination (Join-Path $packDir 'server.py') -Force
}

# Dockerfile (varsa parent > project > yoksa geç)
$dockerfileSrc = $null
if ($parentRoot -and (Test-Path -LiteralPath (Join-Path $parentRoot 'Dockerfile'))) {
  $dockerfileSrc = Join-Path $parentRoot 'Dockerfile'
}
if (-not $dockerfileSrc -and (Test-Path -LiteralPath (Join-Path $projectRoot 'Dockerfile'))) {
  $dockerfileSrc = Join-Path $projectRoot 'Dockerfile'
}
if ($dockerfileSrc) {
  Copy-Item -LiteralPath $dockerfileSrc -Destination (Join-Path $packDir 'Dockerfile') -Force
}

# REQUIREMENTS LOCK (opsiyonel)
try {
  $lockPath = Join-Path $packDir 'requirements_lock.txt'
  try { pip freeze | Set-Content -Path $lockPath -Encoding UTF8 }
  catch { python -m pip freeze | Set-Content -Path $lockPath -Encoding UTF8 }
} catch {
  Write-Warning "pip freeze alınamadı: $($_.Exception.Message)"
}

# ZIP + SHA256
if (Test-Path -LiteralPath $zipOut) { Remove-Item -LiteralPath $zipOut -Force }
Compress-Archive -Path "$packDir\*" -DestinationPath $zipOut -Force

$hash = Get-FileHash -Algorithm SHA256 -LiteralPath $zipOut
"$($hash.Hash) *$([IO.Path]::GetFileName($zipOut))" | Set-Content -Path $sumFile -Encoding ASCII

Write-Host "==> Model kökü: $modelRoot"
Write-Host "==> Paket:       $zipOut"
Write-Host "==> SHA256:      $($hash.Hash)"
Write-Host "==> Özet:        $sumFile"
