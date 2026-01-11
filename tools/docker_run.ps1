param(
  [string]$CheckpointRel = "model/checkpoints/Sinegraf_step010841.pth",
  [string]$TokenizerRel  = "SINEGRAF_CAUSAL_LM/sinegraf_vocab.json",
  [string]$RunRel        = "SINEGRAF_CAUSAL_LM/scripts/run_inference.py",
  [string]$PromptRel     = "data/prompts/ornek.txt",
  [int]$MaxNewTokens     = 64,
  [double]$Temperature   = 1.0,
  [int]$TopK             = 32,
  [double]$TopP          = 0.9
)

$ErrorActionPreference = "Stop"

# Proje kökü = bu scriptin bir üst klasörü
$projectRoot = Split-Path -Parent $PSScriptRoot

# Yerel dizinleri garanti et
New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot "model/checkpoints") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot "data/prompts")      | Out-Null

# Absoluteleri çöz
$absCheckpoint = Join-Path $projectRoot $CheckpointRel
$absTokenizer  = Join-Path $projectRoot $TokenizerRel
$absRun        = Join-Path $projectRoot $RunRel
$absPrompt     = Join-Path $projectRoot $PromptRel
$absDockerfile = Join-Path $projectRoot "Dockerfile"

# Yukarıdaki TR-LLM\TR-LLM kökünden fallback kopyalar (gerekirse)
if (!(Test-Path $absCheckpoint)) {
  $fb = Join-Path $projectRoot "..\..\model\checkpoints\Sinegraf_step010841.pth"
  if (Test-Path $fb) { Copy-Item $fb $absCheckpoint -Force }
}
if (!(Test-Path $absPrompt)) {
  $fb = Join-Path $projectRoot "..\..\data\prompts\ornek.txt"
  if (Test-Path $fb) { Copy-Item $fb $absPrompt -Force }
}
if (!(Test-Path (Join-Path $projectRoot "requirements.txt"))) {
  $fb = Join-Path $projectRoot "..\..\requirements.txt"
  if (Test-Path $fb) { Copy-Item $fb (Join-Path $projectRoot "requirements.txt") -Force }
}

# Kontrol
$missing=@()
foreach($p in @($absCheckpoint,$absTokenizer,$absRun,$absPrompt,$absDockerfile,(Join-Path $projectRoot "requirements.txt"))){
  if(!(Test-Path $p)){ $missing += $p }
}
if($missing.Count){
  Write-Error "Eksik yol(lar):`n - " + ($missing -join "`n - ")
  throw "Eksikleri tamamlayın (script yerel kopyayı da oluşturmaya çalıştı)."
}

# Docker build & run
$img="sinegraf:cpu"
Write-Host "==> Build: $img"
docker build -t $img -f "$absDockerfile" "$projectRoot"

Write-Host "==> Run"
docker run --rm -v "${projectRoot}:/app" $img `
  python "$RunRel" `
    --checkpoint "$CheckpointRel" `
    --tokenizer "$TokenizerRel" `
    --prompt_file "$PromptRel" `
    --max_new_tokens $MaxNewTokens --temperature $Temperature --top_k $TopK --top_p $TopP
