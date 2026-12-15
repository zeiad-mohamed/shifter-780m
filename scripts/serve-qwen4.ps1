# Serve Qwen4-35B-A3B (SHI4 + external Q8_0 engram + built-in MTP) on http://127.0.0.1:8000/v1.
# Windows counterpart of serve-qwen4.sh. Extra flags (e.g. --port 8001, --no-thinking)
# are forwarded to serve.py.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$model = "models/qwen4/Qwen4-35B-A3B-SHI4-SQ6Head.gguf"
if (-not (Test-Path $model)) { $model = "models/qwen4/Qwen4-35B-A3B-SHI4.gguf" }
$engram = "models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
if (-not (Test-Path $model)) {
  Write-Error "$model does not exist yet (still downloading/converting?)"
  exit 1
}
$port = if ($env:PORT) { $env:PORT } else { "8000" }
& .venv\Scripts\python.exe serve.py --model $model --engram $engram --port $port @args
exit $LASTEXITCODE
