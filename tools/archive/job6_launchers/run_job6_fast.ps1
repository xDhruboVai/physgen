# Job 6: M2 features, baselines, and write-up (FAST VERSION)
# Skips audit and card (already complete), goes directly to feature export and training

$Root = "C:\Users\araf4\Desktop\Dhrubo\physgen"
$DatasetM2 = "$Root\datasets\m2"
$Results = "$Root\results"
$GuardPy = "$Root\tools\guarded.py"

# Thermal guard settings: adjusted for sustained GPU work
$ThermalSettings = @(
    "--cpu-pause", "82"
    "--gpu-pause", "90"
    "--cpu-resume", "72"
    "--gpu-resume", "80"
    "--ram-pause", "90"
)

Set-Location $Root

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "JOB 6 (FAST): M2 FEATURES & BASELINES" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

Write-Host "✓ Step 1-2: Audit and card already complete" -ForegroundColor Green

# Step 3: Export features (with thermal guard)
Write-Host "`nStep 3: Export M2 features (stride 8)" -ForegroundColor Yellow
Write-Host "  Exporting features with thermal guard..." -ForegroundColor Gray

$featureDir = "$DatasetM2\features_s8"
if (Test-Path $featureDir) {
    Write-Host "  ✓ Features already exported, skipping" -ForegroundColor Green
}
else {
    python $GuardPy --name "job6-step3" @ThermalSettings -- python -m physgen export-features --root $DatasetM2 --stride 8 --batch 16
    if ($LASTEXITCODE -eq 3) {
        Write-Host "  [PAUSED] Thermal guard paused. Rerun to resume from here." -ForegroundColor Yellow
        exit 3
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [ERROR] Feature export failed" -ForegroundColor Red
        exit 1
    }
    Write-Host "  [OK] Features exported" -ForegroundColor Green
}

# Steps 4-9: Train heads
$heads = @(
    @("4", "head", "0", ""),
    @("5", "head", "1", ""),
    @("6", "head", "2", ""),
    @("7", "pairwise", "0", "--pairwise"),
    @("8", "pairwise", "1", "--pairwise"),
    @("9", "pairwise", "2", "--pairwise")
)

foreach ($head in $heads) {
    $step, $htype, $seed, $pairf = $head
    $outdir = "$Results\m2_s8_${htype}_s${seed}"
    
    Write-Host "`nStep $step : Train $htype head (seed $seed)" -ForegroundColor Yellow
    
    if (Test-Path $outdir) {
        Write-Host "  ✓ Already trained, skipping" -ForegroundColor Green
        continue
    }
    
    Write-Host "  Training with thermal guard..." -ForegroundColor Gray
    
    $args = @("python", "-m", "baseline", "train", "--root", $DatasetM2, "--features", "OpenGVLab__VideoMAEv2-Base-w16-s8", "--out", $outdir, "--seed", $seed)
    if ($pairf) { $args += $pairf }
    
    python $GuardPy --name "job6-step$step" @ThermalSettings -- @args
    
    if ($LASTEXITCODE -eq 3) {
        Write-Host "  [PAUSED] Rerun to continue." -ForegroundColor Yellow
        exit 3
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [ERROR] Training failed" -ForegroundColor Red
        exit 1
    }
    
    Write-Host "  [OK] Training complete" -ForegroundColor Green
}

# Step 10: Aggregate results
Write-Host "`nStep 10: Aggregate results" -ForegroundColor Yellow
python "$Root\aggregate_results.py"

if ($LASTEXITCODE -eq 0) {
    Write-Host "  [OK] Aggregated" -ForegroundColor Green
} else {
    Write-Host "  [ERROR] Aggregation failed" -ForegroundColor Red
    exit 1
}

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "JOB 6 COMPLETE!" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Green

Write-Host "Results:" -ForegroundColor Cyan
Get-ChildItem "$Results" -Filter "m2_s8_*" -Directory
