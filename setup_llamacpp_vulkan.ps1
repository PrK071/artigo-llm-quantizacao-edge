<#
.SYNOPSIS
    Baixa automaticamente o release oficial mais recente do llama.cpp para Windows x64 com backend Vulkan
    (ideal para GPUs AMD Polaris como RX 580 8 GB sem ROCm/CUDA no Windows).
#>
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$destDir = Join-Path $PSScriptRoot "bin\llama.cpp"
New-Item -ItemType Directory -Force -Path $destDir | Out-Null

Write-Host "[1/4] Consultando releases recentes de ggml-org/llama.cpp (builds Vulkan x64)..." -ForegroundColor Cyan
$headers = @{ 'User-Agent' = 'Pesquisa-IA-FatecRL' }
$releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15" -Headers $headers
$release = $null
$asset = $null
foreach ($r in $releases) {
    $cand = $r.assets | Where-Object { $_.name -match 'bin-win-vulkan-x64\.zip$' } | Select-Object -First 1
    if ($cand) {
        $release = $r
        $asset = $cand
        break
    }
}
if (-not $asset) {
    throw "Asset bin-win-vulkan-x64.zip nao encontrado nos ultimos releases. Verifique https://github.com/ggml-org/llama.cpp/releases"
}
$tag = $release.tag_name
Write-Host "      Versao selecionada: $tag ($($asset.name))" -ForegroundColor Green

$zipPath = Join-Path $destDir $asset.name
Write-Host "[2/4] Baixando $($asset.name) ($([math]::Round($asset.size/1MB,1)) MB)..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -Headers $headers

Write-Host "[3/4] Extraindo binarios em $destDir..." -ForegroundColor Cyan
Expand-Archive -Path $zipPath -DestinationPath $destDir -Force
Remove-Item $zipPath -Force

# Salva manifesto da versao para reprodutibilidade cientifica
$manifest = @{
    repo = "ggml-org/llama.cpp"
    tag = $tag
    asset = $asset.name
    downloaded_at = (Get-Date).ToString("o")
} | ConvertTo-Json -Depth 3
Set-Content -Path (Join-Path $destDir "RELEASE_MANIFEST.json") -Value $manifest -Encoding UTF8

$cli = Get-ChildItem -Path $destDir -Recurse -Filter "llama-cli.exe" | Select-Object -First 1
if ($cli) {
    Write-Host "[4/4] Verificando dispositivos detectados (procure Vulkan0: AMD Radeon RX 580):" -ForegroundColor Cyan
    & $cli.FullName --list-devices
} else {
    Write-Warning "llama-cli.exe nao encontrado automaticamente; verifique o conteudo de $destDir."
}
