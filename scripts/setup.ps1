$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $repoRoot 'backend'
$frontendDir = Join-Path $repoRoot 'frontend'
$venvDir = Join-Path $backendDir 'venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
$envFile = Join-Path $backendDir '.env'
$envExample = Join-Path $backendDir '.env.example'

Write-Host 'MindPulse AI setup' -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw 'Python was not found on PATH. Install Python 3.10-3.12 and try again.'
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw 'npm was not found on PATH. Install a supported Node.js version and try again.'
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host 'Creating backend virtual environment...'
    & python -m venv $venvDir
}

Write-Host 'Installing backend dependencies...'
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $backendDir 'requirements.txt')

Write-Host 'Installing frontend dependencies...'
Push-Location $frontendDir
try {
    & npm install
} finally {
    Pop-Location
}

if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath $envExample -Destination $envFile
    Write-Host 'Created backend/.env. Add your GROQ_API_KEY before using speech transcription.' -ForegroundColor Yellow
} else {
    Write-Host 'Preserved the existing backend/.env file.'
}

$requiredModels = @(
    (Join-Path $backendDir 'models\text_roberta\model.safetensors'),
    (Join-Path $backendDir 'models\face_ferplus\ferplus_v2_8class_float32.tflite')
)
$missingModels = @($requiredModels | Where-Object { -not (Test-Path -LiteralPath $_) })

if ($missingModels.Count -gt 0) {
    Write-Host 'Setup finished, but these separately distributed model files are missing:' -ForegroundColor Yellow
    $missingModels | ForEach-Object { Write-Host "  - $_" }
    Write-Host 'Follow the model-layout section in the root README before running inference.' -ForegroundColor Yellow
} else {
    Write-Host 'Required local model weights were found.' -ForegroundColor Green
}

Write-Host 'Setup complete. Run .\scripts\run.ps1 from the repository root.' -ForegroundColor Green
