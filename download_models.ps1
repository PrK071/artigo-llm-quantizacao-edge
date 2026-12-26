<#
.SYNOPSIS
    Baixa os modelos GGUF oficiais (Q8_0, Q4_K_M, IQ2_M) direto para D:\...\models com hash SHA-256.
.EXAMPLE
    # Piloto leve (~5,9 GB total - baixa rapido e cabe 100% na RX 580):
    .\download_models.ps1 -Pack qwen3b
    # Experimento principal 7B (~14,5 GB total - testa o VRAM cliff real dos 8 GB da RX 580!):
    .\download_models.ps1 -Pack qwen7b
    # Segunda familia 8B (~15,3 GB total):
    .\download_models.ps1 -Pack llama8b
#>
param(
    [ValidateSet("qwen3b", "qwen7b", "llama8b")]
    [string]$Pack = "qwen3b"
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$packs = @{
    "qwen3b" = @{
        repo = "bartowski/Qwen2.5-3B-Instruct-GGUF"
        files = @(
            "Qwen2.5-3B-Instruct-IQ2_M.gguf",
            "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            "Qwen2.5-3B-Instruct-Q8_0.gguf"
        )
    }
    "qwen7b" = @{
        repo = "bartowski/Qwen2.5-7B-Instruct-GGUF"
        files = @(
            "Qwen2.5-7B-Instruct-IQ2_M.gguf",
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "Qwen2.5-7B-Instruct-Q8_0.gguf"
        )
    }
    "llama8b" = @{
        repo = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"
        files = @(
            "Meta-Llama-3.1-8B-Instruct-IQ2_M.gguf",
            "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"
        )
    }
}

$modelsDir = Join-Path $PSScriptRoot "models"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

$cfg = $packs[$Pack]
$manifestPath = Join-Path $modelsDir "MODELS_SHA256.json"
$manifest = @{}
if (Test-Path $manifestPath) {
    $existing = Get-Content $manifestPath -Raw | ConvertFrom-Json
    $existing.PSObject.Properties | ForEach-Object { $manifest[$_.Name] = $_.Value }
}

function Get-GgufMagic([string]$path) {
    $fs = [System.IO.File]::OpenRead($path)
    try {
        $buf = New-Object byte[] 4
        $read = $fs.Read($buf, 0, 4)
        if ($read -lt 4) { return "" }
        return [System.Text.Encoding]::ASCII.GetString($buf)
    } finally {
        $fs.Dispose()
    }
}

foreach ($f in $cfg.files) {
    $dest = Join-Path $modelsDir $f
    $url = "https://huggingface.co/$($cfg.repo)/resolve/main/${f}?download=true"
    $needsDownload = $true
    if (Test-Path $dest) {
        $hdr = Get-GgufMagic $dest
        if ($hdr -ne "GGUF") {
            Write-Warning "Arquivo invalido detectado (hdr='$hdr'), removendo: $f"
            Remove-Item $dest -Force
        }
    }
    Write-Host "[DOWN] Baixando/retomando $f de $($cfg.repo)..." -ForegroundColor Cyan
    curl.exe -f -L -C - --progress-bar -o $dest $url
    if ($LASTEXITCODE -ne 0) { throw "Falha ao baixar $f ($url)" }
    $hdr = Get-GgufMagic $dest
    if ($hdr -ne "GGUF") {
        Remove-Item $dest -Force
        throw "Arquivo baixado nao e um GGUF valido (cabecalho='$hdr'): $f"
    }
    Write-Host "[HASH] Calculando SHA-256 de $f..." -ForegroundColor DarkGray
    $sha = (Get-FileHash -Path $dest -Algorithm SHA256).Hash.ToLower()
    $manifest[$f] = @{ repo = $cfg.repo; bytes = (Get-Item $dest).Length; sha256 = $sha }
}

$manifest | ConvertTo-Json -Depth 4 | Set-Content -Path $manifestPath -Encoding UTF8
Write-Host "[OK] Pack '$Pack' pronto em $modelsDir (manifesto salvo em MODELS_SHA256.json)." -ForegroundColor Green
