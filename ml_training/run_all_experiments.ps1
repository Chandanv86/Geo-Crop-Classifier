$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = 'utf-8'

Set-Location "$PSScriptRoot\experiments"

$experiments = @(
    "exp2_catboost_india_scratch.py",
    "exp3_catboost_india_finetune.py",
    "exp4_hyperparam_sweep_depth.py",
    "exp5_hyperparam_sweep_lr_iterations.py",
    "exp6_class_imbalance_handling.py",
    "exp7_feature_ablation.py",
    "exp8_regional_spatial_cv.py",
    "exp9_temporal_robustness.py",
    "exp10_ordered_vs_plain_boosting.py"
)

foreach ($exp in $experiments) {
    Write-Host "`n============================================================`n"
    Write-Host "Running $exp..."
    python $exp
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error running $exp. Exiting."
        exit $LASTEXITCODE
    }
}
Write-Host "`nAll experiments completed successfully!`n"
