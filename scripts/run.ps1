$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $repoRoot 'backend'
$frontendDir = Join-Path $repoRoot 'frontend'
$backendPython = Join-Path $backendDir 'venv\Scripts\python.exe'
$envFile = Join-Path $backendDir '.env'
$textModel = Join-Path $backendDir 'models\text_roberta\model.safetensors'
$faceModel = Join-Path $backendDir 'models\face_ferplus\ferplus_v2_8class_float32.tflite'

if (-not (Test-Path -LiteralPath $backendPython)) {
    throw 'Backend virtual environment is missing. Run .\scripts\setup.ps1 first.'
}
if (-not (Test-Path -LiteralPath (Join-Path $frontendDir 'node_modules'))) {
    throw 'Frontend dependencies are missing. Run .\scripts\setup.ps1 first.'
}
if (-not (Test-Path -LiteralPath $envFile)) {
    throw 'backend/.env is missing. Run setup and configure GROQ_API_KEY.'
}
if (-not (Test-Path -LiteralPath $textModel)) {
    throw "Text model is missing: $textModel"
}
if (-not (Test-Path -LiteralPath $faceModel)) {
    throw "Face model is missing: $faceModel"
}

$backendCommand = "& '$backendPython' app.py"
$frontendCommand = 'npm run dev'

Write-Host 'Starting FastAPI at http://127.0.0.1:8000 ...' -ForegroundColor Cyan
Start-Process -FilePath 'powershell.exe' -WorkingDirectory $backendDir -ArgumentList @(
    '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', $backendCommand
)

Write-Host 'Starting React/Vite at http://localhost:5173 ...' -ForegroundColor Cyan
Start-Process -FilePath 'powershell.exe' -WorkingDirectory $frontendDir -ArgumentList @(
    '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', $frontendCommand
)

Write-Host 'Both development servers were launched in separate windows.' -ForegroundColor Green
