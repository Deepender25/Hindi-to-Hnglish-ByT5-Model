$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$splitsFolder = Join-Path $scriptDir "mega_splits"
$mainCsvPath = Join-Path (Split-Path -Parent $scriptDir) "hindi_hinglish_dataset_comma.csv"
$pythonExe = Join-Path $scriptDir "venv\Scripts\python.exe"
$progressFile = Join-Path $scriptDir "training_progress.txt"

Write-Host "=================================================="
Write-Host "    STARTING 25-PART MEGA DATASET TRAINING        "
Write-Host "=================================================="
Write-Host ""

# Get all part files sorted logically
$parts = Get-ChildItem -Path $splitsFolder -Filter "mega_part_*.csv" | Sort-Object Name

if ($parts.Count -eq 0) {
    Write-Host "ERROR: No split files found in $splitsFolder!" -ForegroundColor Red
    Write-Host "Run 'python split_mega_dataset.py' to generate them."
    Exit
}

# Determine which part we left off on based on the progress file
$completedParts = @()
if (Test-Path $progressFile) {
    $completedParts = Get-Content $progressFile
    Write-Host "--> Found existing progress! Already completed $($completedParts.Count) parts." -ForegroundColor Yellow
}

$totalParts = $parts.Count
$counter = 1

foreach ($partFile in $parts) {
    if ($completedParts -contains $partFile.Name) {
        Write-Host ">>> Skipping Part $counter ($($partFile.Name)) - Already completed!" -ForegroundColor DarkGray
        $counter++
        continue
    }

    Write-Host "`n>>> Starting training for Part $counter of $totalParts ($($partFile.Name))" -ForegroundColor Cyan
    
    # 1. Copy the current part over the main training file
    Write-Host "  -> Active Dataset: $($partFile.Name)"
    Copy-Item -Path $partFile.FullName -Destination $mainCsvPath -Force
    
    # 2. Run Preprocessing to clean up the new processed_data folder
    Write-Host "  -> Preprocessing data..."
    & $pythonExe "$scriptDir\preprocess_data.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Preprocessing failed on $($partFile.Name). Stopping." -ForegroundColor Red
        Exit
    }
    
    # 3. Run the Training script
    Write-Host "  -> Running training loop (GPU)..."
    & $pythonExe "$scriptDir\train_model.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Training failed on $($partFile.Name). Stopping." -ForegroundColor Red
        Exit
    }
    
    # 4. Mark this part as permanently completed
    Add-Content -Path $progressFile -Value $partFile.Name
    Write-Host "`n  -> Finished Part $counter! Saved to progress tracker." -ForegroundColor Green
    
    # We also empty out the model_output directory so the next chunk starts fresh on its own checkpoints, 
    # while inheriting the completed model weights saved in hindi_hinglish_model
    $modelOutputDir = Join-Path $scriptDir "model_output"
    if (Test-Path $modelOutputDir) {
        Remove-Item -Path "$modelOutputDir\*" -Recurse -Force
    }

    $counter++
}

Write-Host "`n=================================================="
Write-Host "    ALL PARTS COMPLETED SUCCESSFULLY!             "
Write-Host "    Your model has processed the entire 25k set.  "
Write-Host "=================================================="
