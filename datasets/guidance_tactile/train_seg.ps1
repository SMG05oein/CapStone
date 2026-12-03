param(
    [string]$Python,
    [string]$Model,
    [int]$Epochs = 75,
    [int]$Batch = 12,
    [string]$Device = '0',
    [string]$RunName = 'unified_yolo11n_seg'
)

$ErrorActionPreference = 'Stop'

if (-not $Python) {
    $installedPython = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'
    $Python = if (Test-Path -LiteralPath $installedPython) { $installedPython } else { 'python' }
}

$runs = Join-Path $PSScriptRoot 'runs'
if (-not $Model) {
    $localWeights = Join-Path $runs 'pretrained/yolo11n-seg.pt'
    $Model = if (Test-Path -LiteralPath $localWeights) { $localWeights } else { 'yolo11n-seg.pt' }
}

$data = Join-Path $PSScriptRoot 'data.yaml'
& $Python -c 'from ultralytics.cfg import entrypoint; entrypoint()' segment train `
    "data=$data" "model=$Model" "project=$runs" "name=$RunName" `
    "epochs=$Epochs" "batch=$Batch" "device=$Device" 'imgsz=640' `
    'mask_ratio=2' 'cache=ram' 'workers=0' 'amp=True' `
    'channels_last=True' 'deterministic=False' `
    'mosaic=0.5' 'close_mosaic=12' 'patience=25'

if ($LASTEXITCODE -ne 0) {
    throw "YOLO segmentation training exited with code $LASTEXITCODE."
}
