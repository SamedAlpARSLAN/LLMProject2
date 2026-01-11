# tools/bom_sweep.ps1
param([string]$Root=".")

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$patterns = @('*.py','*.json','*.txt','*.md','*.ini','*.cfg','*.toml','*.yml','*.yaml','*.ps1','*.psm1')

$files = foreach ($pat in $patterns) {
  Get-ChildItem -Path $Root -Recurse -Include $pat -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch '\\\.venv\\' }
}

$fixed = 0
foreach ($f in $files) {
  $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
  if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
    $text = [System.Text.Encoding]::UTF8.GetString($bytes,3,$bytes.Length-3)
    [System.IO.File]::WriteAllText($f.FullName,$text,$utf8NoBom)
    Write-Host "FIXED (BOM removed): $($f.FullName)"
    $fixed++
  }
}
Write-Host "==> BOM temizlik bitti. Düzeltilen dosya sayısı: $fixed"
