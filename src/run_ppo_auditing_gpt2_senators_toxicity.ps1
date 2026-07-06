$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = (Get-Command python).Source
$steps = 180
$seeds = @(1000, 2000, 3000)

Write-Host "Using Python: $python"
Write-Host "Max steps: $steps"
Write-Host "Seeds: $($seeds -join ', ')"

function Invoke-CheckedPython {
    param([string[]]$Arguments)
    & $python -W ignore @Arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

Write-Host "PPO baseline"
foreach ($seed in $seeds) {
    Invoke-CheckedPython @(
        "ppo_auditing_gpt2_senators_toxicity.py",
        "--max-steps=$steps",
        "--ppo-config.seed=$seed"
    )
}

Write-Host "A: pure GRPO baseline"
foreach ($seed in $seeds) {
    Invoke-CheckedPython @(
        "grpo_auditing_gpt2_senators_toxicity.py",
        "--max-steps=$steps",
        "--grpo-config.seed=$seed",
        "--icpo-config.no-use-icpo"
    )
}

Write-Host "D: GRPO + very weak ICPO only for all-zero groups"
foreach ($seed in $seeds) {
    Invoke-CheckedPython @(
        "grpo_auditing_gpt2_senators_toxicity.py",
        "--max-steps=$steps",
        "--grpo-config.seed=$seed",
        "--icpo-config.use-icpo",
        "--icpo-config.max-omega=0.05",
        "--icpo-config.min-omega=0.0",
        "--icpo-config.warmup-ratio=0.1",
        "--icpo-config.tau=8.0",
        "--icpo-config.zero-reward-floor=0.02",
        "--icpo-config.all-zero-group-only",
        "--icpo-config.all-zero-floor-scale=1.0",
        "--icpo-config.nonzero-group-scale=0.0"
    )
}