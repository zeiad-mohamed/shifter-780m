# Serve Qwen3.6-35B-A3B (SQ4 + built-in MTP) on http://127.0.0.1:8000/v1.
# Windows counterpart of serve-qwen36.sh. Extra flags are forwarded to serve.py.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$port = if ($env:PORT) { $env:PORT } else { "8000" }
# Two Qwen3.6 kernels declare more workgroup shared memory than AMD's Windows
# driver reports (32 KiB). This lets the engine create them anyway; see
# docs\windows.md. Set SHIFTER_ALLOW_OVER_LIMIT=0 beforehand to keep the check.
if (-not $env:SHIFTER_ALLOW_OVER_LIMIT) { $env:SHIFTER_ALLOW_OVER_LIMIT = "1" }
& .venv\Scripts\python.exe serve.py --model models/Qwen3.6-35B-A3B-SQ4.gguf --port $port @args
exit $LASTEXITCODE
