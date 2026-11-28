# Start the blind judging page on http://localhost:8001 (your ticks are saved in results\eval_judgments.csv)
# After judging:  .\.venv\Scripts\python.exe backend\evaluation\evaluate.py --report
$root = $PSScriptRoot
Write-Host "Blind judging page: http://localhost:8001   (stop with Ctrl + C)"
& "$root\.venv\Scripts\python.exe" "$root\backend\evaluation\evaluate.py"
