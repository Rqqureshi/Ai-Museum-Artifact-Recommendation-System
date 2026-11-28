# Start Museum Explorer (React website + Python API) on http://localhost:8000
# Usage (PowerShell, inside the museum-recommender folder):   .\start_website.ps1
# Add -Dev to also start the React development server with live reload on http://localhost:5173
param([switch]$Dev)
$root = $PSScriptRoot
$env:PATH = "$root\tools\node;$env:PATH"          # portable Node.js, nothing installed system-wide

# Python finds the backend modules (backend\server, engine, ai_models, ...) through one small .pth file.
$pth = "$root\.venv\Lib\site-packages\museum_backend.pth"
if (-not (Test-Path $pth)) {
    $dirs = "server", "engine", "data_pipeline", "ai_models", "evaluation", "legacy" | ForEach-Object { "$root\backend\$_" }
    [IO.File]::WriteAllLines($pth, $dirs)
}

if (-not (Test-Path "$root\frontend\dist\index.html")) {
    Write-Host "Building the React website (first time only)..."
    Push-Location "$root\frontend"; npm install; npm run build; Pop-Location
}
if ($Dev) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:PATH='$root\tools\node;'+`$env:PATH; cd '$root\frontend'; npm run dev"
    Write-Host "React dev server: http://localhost:5173 (live reload)"
}
Write-Host "Starting the API + website on http://localhost:8000 (about 20 s to load the AI models). Stop with Ctrl + C."
& "$root\.venv\Scripts\python.exe" "$root\backend\server\api_server.py"
