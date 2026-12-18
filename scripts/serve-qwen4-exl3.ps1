# Serve Qwen4-35B-A3B (native EXL3 safetensors + built-in MTP) on http://127.0.0.1:8000/v1.
# Windows counterpart of serve-qwen4-exl3.sh. Extra flags (e.g. --no-thinking) are
# forwarded to serve.py.
#
# -Model is the model folder. It defaults to models/qwen4-exl3-4.17bpw (the
# 4.17bpw_h5_ng8 download); point it at another drive or at the 3.17bpw download:
#   .\scripts\serve-qwen4-exl3.ps1 -Model D:\models\qwen4-exl3-4.17bpw -Port 8001
# $env:MODEL and $env:PORT are used when the parameters are not given.
[CmdletBinding(PositionalBinding = $false)]
param(
  [string]$Model = $(if ($env:MODEL) { $env:MODEL } else { "models/qwen4-exl3-4.17bpw" }),
  [string]$Port = $(if ($env:PORT) { $env:PORT } else { "8000" }),
  # Everything else goes to serve.py unchanged.
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$ServeArgs = @()
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path $model -PathType Container)) {
  Write-Error "$model does not exist yet (download it with .venv\Scripts\hf.exe, see README.md)"
  exit 1
}

# Three Qwen4 kernels declare more workgroup shared memory than AMD's Windows
# driver reports (32 KiB). This lets the engine create them anyway; see
# docs\windows.md. Set SHIFTER_ALLOW_OVER_LIMIT=0 beforehand to keep the check.
if (-not $env:SHIFTER_ALLOW_OVER_LIMIT) { $env:SHIFTER_ALLOW_OVER_LIMIT = "1" }

# Qwen4 reads an n-gram embedding table (the "engram") from disk for every token. It is
# a separate 21.76 GB download. Without it the engine still runs, but its answers turn
# into nonsense after a few words, so this launcher refuses to start. Look where the
# engine looks (the model folder, ..\qwen4, the parent folder), and also in the
# engram\ subfolder that `hf download` creates. Pass --engram yourself to skip this.
$engramArgs = @()
if ($ServeArgs -notcontains "--engram") {
  $modelDir = (Resolve-Path $model).Path
  $parent = Split-Path -Parent $modelDir
  $engram = $null
  foreach ($dir in @($modelDir, (Join-Path $parent "qwen4"), $parent)) {
    foreach ($folder in @($dir, (Join-Path $dir "engram"))) {
      foreach ($quant in @("Q8_0", "Q5_1", "IQ4_NL", "BF16")) {
        $candidate = Join-Path $folder "Qwen4-35B-A3B-engram-$quant.gguf_file"
        if (-not $engram -and (Test-Path $candidate -PathType Leaf)) { $engram = $candidate }
      }
    }
  }
  if ($engram) {
    $engramArgs = @("--engram", $engram)
  } else {
    $target = Join-Path $parent "qwen4"
    Write-Host "Qwen4's n-gram table was not found. Download it (21.76 GB), then start again:" -ForegroundColor Red
    Write-Host "  .venv\Scripts\hf.exe download unsloth/Qwen4-35B-A3B-GGUF engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --local-dir `"$target`""
    exit 1
  }
}

& .venv\Scripts\python.exe serve.py --model $Model --port $Port @engramArgs @ServeArgs
exit $LASTEXITCODE
