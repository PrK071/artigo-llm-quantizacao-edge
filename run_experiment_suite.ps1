<#
.SYNOPSIS
    Automatiza a bateria completa de um modelo (Q8_0, Q4_K_M, IQ2_M):
    sobe llama-server.exe (Vulkan RX 580 ou CPU AVX2), aguarda /health,
    executa runner.py, encerra o servidor com seguranca e ao final gera estatisticas + graficos 300 DPI.
.EXAMPLE
    .\run_experiment_suite.ps1 -ModelPrefix Qwen2.5-3B-Instruct -Backend rx580_vulkan -DatasetDir data\sample -OutDir results\piloto_qwen3b
    .\run_experiment_suite.ps1 -ModelPrefix Qwen2.5-7B-Instruct -Backend rx580_vulkan -DatasetDir data\full -OutDir results\oficial_qwen7b
#>
param(
    [string]$ModelPrefix = "Qwen2.5-3B-Instruct",
    [ValidateSet("rx580_vulkan", "cpu_avx2")]
    [string]$Backend = "rx580_vulkan",
    [string]$DatasetDir = "data\sample",
    [string]$OutDir = "results\piloto_real",
    [int]$LimitPerBlock = 0,
    [int]$Port = 8081
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$serverExe = Join-Path $root "bin\llama.cpp\llama-server.exe"
if (-not (Test-Path $serverExe)) {
    throw "llama-server.exe nao encontrado em $serverExe. Rode setup_llamacpp_vulkan.ps1 primeiro."
}

# Roda IQ2_M e Q4_K_M primeiro (100% GPU VRAM) e Q8_0 por ultimo (VRAM cliff c/ CPU ociosa)
$quants = @("IQ2_M", "Q4_K_M", "Q8_0")
foreach ($q in $quants) {
    $modelPath = Join-Path $root "models\$ModelPrefix-$q.gguf"
    if (-not (Test-Path $modelPath)) {
        Write-Warning "Modelo nao encontrado, pulando: $modelPath"
        continue
    }

    $outFull = Join-Path $root $OutDir
    New-Item -ItemType Directory -Force -Path $outFull | Out-Null
    $logOut = Join-Path $outFull "server_${ModelPrefix}_${q}_${Backend}.out.log"
    $logErr = Join-Path $outFull "server_${ModelPrefix}_${q}_${Backend}.err.log"

    $serverArgs = @("-m", $modelPath, "-c", "4096", "-np", "1", "--port", "$Port", "--host", "127.0.0.1")
    if ($Backend -eq "rx580_vulkan") {
        # --fit on ajusta automaticamente o numero maximo de camadas na VRAM (evita OOM em Q8_0 e registra o VRAM cliff real!)
        $serverArgs += @("--device", "Vulkan0", "--fit", "on", "--fit-target", "512")
    } else {
        $serverArgs += @("-ngl", "0", "-t", "4")
    }

    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "Iniciando $ModelPrefix [$q] em $Backend..." -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    $proc = Start-Process -FilePath $serverExe -ArgumentList $serverArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr
    try {
        $ready = $false
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Seconds 2
            if ($proc.HasExited) { throw "llama-server.exe encerrou inesperadamente (exit $($proc.ExitCode))." }
            try {
                $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
                if ($h.status -eq "ok") { $ready = $true; break }
            } catch {}
        }
        if (-not $ready) { throw "Timeout aguardando llama-server ficar pronto na porta $Port." }

        python (Join-Path $root "src\runner.py") `
            --endpoint "http://127.0.0.1:$Port/v1" `
            --model-name $ModelPrefix `
            --quant $q `
            --backend $Backend `
            --dataset-dir (Join-Path $root $DatasetDir) `
            --out-dir (Join-Path $root $OutDir) `
            --limit-per-block $LimitPerBlock
    }
    finally {
        if ($proc -and -not $proc.HasExited) {
            Stop-Process -Id $proc.Id -Force
            Start-Sleep -Seconds 2
        }
    }
}

Write-Host "`n[ANALISE] Gerando estatisticas pareadas (McNemar + Bootstrap) e graficos 300 DPI..." -ForegroundColor Green
python (Join-Path $root "src\analyze.py") --results-dir (Join-Path $root $OutDir)
