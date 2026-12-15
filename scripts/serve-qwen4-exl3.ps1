# Serve Qwen4-35B-A3B (native EXL3 safetensors + built-in MTP) on http://127.0.0.1:8000/v1.
# Windows counterpart of serve-qwen4-exl3.sh. Defaults to the 4.17bpw_h5_ng8 checkout; set
# $env:MODEL to models/qwen4-exl3-3.17bpw for the smaller one. The engram and mmproj-F16.gguf
# are auto-detected in models/qwen4/. Extra flags are forwarded to serve.py.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$model = if ($env:MODEL) { $env:MODEL } else { "models/qwen4-exl3-4.17bpw" }
if (-not (Test-Path $model -PathType Container)) {
  Write-Error "$model does not exist yet (download it with .venv\Scripts\hf.exe, see README.md)"
  exit 1
}
$port = if ($env:PORT) { $env:PORT } else { "8000" }
& .venv\Scripts\python.exe serve.py --model $model --port $port @args
exit $LASTEXITCODE
