# Parallax — Launch vLLM server for Holo2-4B on Windows
# Requires: vllm-windows fork (v0.16.0+) or Docker with NVIDIA Container Toolkit

param(
    [string]$Model = "Hcompany/Holo2-4B",
    [string]$Dtype = "bfloat16",
    [int]$MaxModelLen = 4096,
    [float]$GpuMemUtil = 0.85,
    [int]$Port = 8000,
    [string]$ReasoningParser = "holo2"
)

Write-Host "Starting vLLM server..." -ForegroundColor Cyan
Write-Host "  Model: $Model"
Write-Host "  Dtype: $Dtype"
Write-Host "  Max Model Length: $MaxModelLen"
Write-Host "  GPU Memory Utilization: $GpuMemUtil"
Write-Host "  Port: $Port"
Write-Host ""

$vllmArgs = @(
    "serve", $Model,
    "--dtype", $Dtype,
    "--max-model-len", $MaxModelLen,
    "--gpu-memory-utilization", $GpuMemUtil,
    "--port", $Port
)

# Add reasoning parser if specified
if ($ReasoningParser) {
    $vllmArgs += "--reasoning-parser"
    $vllmArgs += $ReasoningParser
}

try {
    & vllm @vllmArgs
} catch {
    Write-Host "Failed to start vLLM. Ensure vllm-windows is installed." -ForegroundColor Red
    Write-Host "Install: pip install vllm (Windows fork)" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "If OOM, try reducing --max-model-len to 2048 or use GroundNext-3B instead:" -ForegroundColor Yellow
    Write-Host "  .\start_vllm.ps1 -Model 'ServiceNow/GroundNext-3B' -MaxModelLen 2048" -ForegroundColor Yellow
    exit 1
}
