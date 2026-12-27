$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$workDir = Join-Path $repoRoot "build_desktop"
$distRoot = Join-Path $repoRoot "dist"
$finalDir = Join-Path $distRoot "血糖小助手_桌面版"
$iconPath = Join-Path $repoRoot "app\static\app.ico"
$entryPy = Join-Path $repoRoot "app\desktop_app.py"

Get-Process -Name "血糖小助手" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

if (Test-Path $finalDir) { Remove-Item -LiteralPath $finalDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $workDir, $distRoot | Out-Null

python -m PyInstaller `
    --noconfirm --clean --onedir --windowed `
    --name "血糖小助手" `
    --icon "$iconPath" `
    --paths "$repoRoot" `
    --add-data "$repoRoot\app\static;app/static" `
    --collect-submodules webview --collect-data webview `
    --collect-submodules clr_loader --collect-data clr_loader `
    --collect-submodules pythonnet --collect-data pythonnet `
    --exclude-module pandas --exclude-module numpy --exclude-module scipy `
    --exclude-module matplotlib --exclude-module fitz --exclude-module pymupdf `
    --exclude-module streamlit --exclude-module plotly --exclude-module pytest `
    --exclude-module tkinter --exclude-module unittest `
    --workpath "$workDir" `
    --specpath "$workDir" `
    --distpath "$distRoot" `
    "$entryPy"

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

$builtDir = Join-Path $distRoot "血糖小助手"
if (Test-Path $builtDir) {
    Move-Item -LiteralPath $builtDir -Destination $finalDir
}

# Copy ONLY de-identified public seed data so first launch creates a clean local SQLite DB
$targetData = Join-Path $finalDir "data"
New-Item -ItemType Directory -Force -Path $targetData | Out-Null
foreach ($f in @("real_t2d_3min_deid.csv", "bgm_real_t2d_3min_deid.json", "meals_real_t2d_3min_deid.json")) {
    $src = Join-Path $repoRoot "data\$f"
    if (Test-Path $src) { Copy-Item -LiteralPath $src -Destination $targetData -Force }
}
$srcSh = Join-Path $repoRoot "data\shanghai_t2dm"
if (Test-Path $srcSh) {
    Copy-Item -LiteralPath $srcSh -Destination (Join-Path $targetData "shanghai_t2dm") -Recurse -Force
}

$totalBytes = (Get-ChildItem -LiteralPath $finalDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$totalMB = [math]::Round($totalBytes / 1MB, 2)
Write-Host "BUILD COMPLETE: $finalDir ($totalMB MB)"
