# Serve Inkling-2-Mini (SHI4 + DSpark drafter) on http://127.0.0.1:8000/v1.
# Windows counterpart of serve-inkling.sh. Extra flags are forwarded to serve.py.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$port = if ($env:PORT) { $env:PORT } else { "8000" }
& .venv\Scripts\python.exe serve.py `
  --model models/inkling2/Inkling-2-Mini-SHI4.gguf `
  --draft models/inkling2/Inkling-2-Mini-DSpark.gguf `
  --port $port @args
exit $LASTEXITCODE
