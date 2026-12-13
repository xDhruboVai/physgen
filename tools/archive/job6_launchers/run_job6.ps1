# Job 6: M2 features, baselines, and write-up
# Run under thermal guard with resource monitoring

$Root = "C:\Users\araf4\Desktop\Dhrubo\physgen"
$DatasetM2 = "$Root\datasets\m2"
$Results = "$Root\results"
$GuardPy = "$Root\tools\guarded.py"

# Thermal guard settings: safe margins with wider hysteresis
# Adjusted for RTX 5070 sustained workload: pause at 90C GPU (safe max), resume at 80C
$ThermalSettings = @(
    "--cpu-pause", "82"      # CPU pause at 82C
    "--gpu-pause", "90"      # GPU pause at 90C (RTX 5070 safe maximum for sustained work)
    "--cpu-resume", "72"     # Resume when cooled to 72C (10C gap prevents oscillation)
    "--gpu-resume", "80"     # Resume when cooled to 80C (10C gap prevents oscillation)
    "--ram-pause", "90"      # Very permissive for RAM
)

function Run-GuardedCommand {
    param(
        [int]$Step,
        [string]$Title,
        [string[]]$Command
    )
    
    Write-Host "`n>>> Step $Step : $Title" -ForegroundColor Cyan
    $FullCmd = @("python", $GuardPy, "--name", "job6-step$Step") + $ThermalSettings + @("--") + $Command
    
    Write-Host "    Running: $($Command -join ' ')" -ForegroundColor Gray
    & python $GuardPy --name "job6-step$Step" @ThermalSettings -- @Command
    
    if ($LASTEXITCODE -eq 3) {
        Write-Host "    [PAUSED] Thermal guard paused. Rerun to continue." -ForegroundColor Yellow
        return $false
    } elseif ($LASTEXITCODE -eq 0) {
        Write-Host "    [OK] Complete" -ForegroundColor Green
        return $true
    } else {
        Write-Host "    [FAILED] Exit code: $LASTEXITCODE" -ForegroundColor Red
        return $false
    }
}

# Change to repo directory
Set-Location $Root

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "JOB 6: M2 FEATURES, BASELINES, WRITE-UP" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# Step 1: Audit
Write-Host "Step 1: Shortcut audit on M2" -ForegroundColor Yellow
Write-Host "  Validating M2 dataset..." -ForegroundColor Gray
python -m physgen audit --root $DatasetM2
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [ERROR] Audit failed" -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] Audit complete" -ForegroundColor Green

# Step 2: Dataset card
Write-Host "`nStep 2: M2 dataset card" -ForegroundColor Yellow
Write-Host "  Generating card..." -ForegroundColor Gray
python -m physgen card --root $DatasetM2
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [ERROR] Card generation failed" -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] Card generated" -ForegroundColor Green

# Step 3: Export features (with thermal guard)
Write-Host "`nStep 3: Export M2 features (stride 8)" -ForegroundColor Yellow
Write-Host "  Exporting features with thermal guard..." -ForegroundColor Gray
python $GuardPy --name "job6-step3" @ThermalSettings -- python -m physgen export-features --root $DatasetM2 --stride 8 --batch 16
if ($LASTEXITCODE -eq 3) {
    Write-Host "  [PAUSED] Thermal guard paused. Rerun to resume from here." -ForegroundColor Yellow
    exit 3
} elseif ($LASTEXITCODE -ne 0) {
    Write-Host "  [ERROR] Feature export failed" -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] Features exported" -ForegroundColor Green

# Steps 4-9: Train heads (all with thermal guard)
$TrainingSteps = @(
    @{Step = 4; Title = "Train independent head (seed 0)"; Args = @("--seed", "0")},
    @{Step = 5; Title = "Train independent head (seed 1)"; Args = @("--seed", "1")},
    @{Step = 6; Title = "Train independent head (seed 2)"; Args = @("--seed", "2")},
    @{Step = 7; Title = "Train pairwise head (seed 0)"; Args = @("--seed", "0", "--pairwise")},
    @{Step = 8; Title = "Train pairwise head (seed 1)"; Args = @("--seed", "1", "--pairwise")},
    @{Step = 9; Title = "Train pairwise head (seed 2)"; Args = @("--seed", "2", "--pairwise")}
)

foreach ($ts in $TrainingSteps) {
    $OutDir = "$Results\m2_s8_$("head", "pairwise")[($ts.Args -contains '--pairwise')? 1 : 0]_s$(($ts.Args | Select-String '(?<=--seed\s)\d').Matches.Value)"
    
    Write-Host "`nStep $($ts.Step): $($ts.Title)" -ForegroundColor Yellow
    Write-Host "  Training with thermal guard..." -ForegroundColor Gray
    
    $BasecmdArgs = @("python", "-m", "baseline", "train", "--root", $DatasetM2, "--features", "OpenGVLab__VideoMAEv2-Base-w16-s8", "--out", $OutDir) + $ts.Args
    
    python $GuardPy --name "job6-step$($ts.Step)" @ThermalSettings -- @BasecmdArgs
    
    if ($LASTEXITCODE -eq 3) {
        Write-Host "  [PAUSED] Thermal guard paused. Rerun to resume from here." -ForegroundColor Yellow
        exit 3
    } elseif ($LASTEXITCODE -ne 0) {
        Write-Host "  [ERROR] Training failed" -ForegroundColor Red
        exit 1
    }
    Write-Host "  [OK] Training complete" -ForegroundColor Green
}

# Step 10: Aggregate
Write-Host "`nStep 10: Aggregate results" -ForegroundColor Yellow
Write-Host "  Aggregating results..." -ForegroundColor Gray
python -m baseline.aggregate --out "$Results\m2_s8_summary.md" "M2 stride 8 independent=results/m2_s8_head_s?" "M2 stride 8 pairwise=results/m2_s8_pairwise_s?"
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [ERROR] Aggregation failed" -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] Results aggregated" -ForegroundColor Green

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "[SUCCESS] JOB 6 COMPLETE" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Green

Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Review: $Results\m2_s8_summary.md" -ForegroundColor Gray
Write-Host "  2. Update: $Results\README.md with M2 results" -ForegroundColor Gray
Write-Host "  3. See: docs/execution_plan.md for domain generalisation steps" -ForegroundColor Gray
Write-Host ""
