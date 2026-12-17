# Rebuilds headline.csv from scratch for German + Diabetes, into a brand-new empty folder,
# and opens it. Compare it with the paper's Table 3 by eye.
#
#   powershell -ExecutionPolicy Bypass -File tools\rebuild_headline.ps1
#
# Nothing in runs\v2 or paper\ is touched. Output goes to demo_rebuild\ (deleted first).

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "demo_rebuild"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Path $out | Out-Null

$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = "1"
# trained models + processed data are read from the saved run; every RESULT goes to the new folder
$env:CAC_DATA_PROCESSED = Join-Path $root "runs\v2\data\processed"
$env:CAC_MODELS_DIR     = Join-Path $root "runs\v2\models"
$env:CAC_RESULTS_DIR    = Join-Path $out "results"
$env:CAC_FIGURES_DIR    = Join-Path $out "figures"
$env:CAC_TABLES_DIR     = Join-Path $out "tables"
$env:CAC_LOG_DIR        = Join-Path $out "logs"

Write-Host ""
Write-Host "Empty folder created: $out"
Write-Host "Running every method on German and Diabetes applicants. This takes a few minutes..."
Write-Host ""
python experiments\02_compare_methods.py -d german diabetes *> (Join-Path $out "run_log.txt")

$csv = Join-Path $out "results\headline.csv"
if (-not (Test-Path $csv)) { Write-Host "FAILED: headline.csv was not created. See $out\run_log.txt"; exit 1 }
Write-Host "headline.csv was just created:"
Write-Host "   $csv"
start $csv
