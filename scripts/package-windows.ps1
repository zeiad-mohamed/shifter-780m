# Build a Release engine and zip everything needed to run it on another
# Windows machine: dist\shifter-780m-windows-x64.zip.
#
# Run from a shell that has MSVC, CMake, Ninja and glslc on PATH (the
# "x64 Native Tools Command Prompt", then `powershell`). The MSVC runtime is
# linked statically, so the package needs no Visual C++ redistributable.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
foreach ($tool in "cl", "cmake", "ninja", "glslc") {
  if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
    throw "$tool is not on PATH. Start from the x64 Native Tools Command Prompt with the Vulkan SDK installed."
  }
}

$build = Join-Path $root "build-release"
cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
if ($LASTEXITCODE) { throw "configure failed" }
cmake --build $build
if ($LASTEXITCODE) { throw "build failed" }

$name = "shifter-780m-windows-x64"
$dist = Join-Path $root "dist"
$stage = Join-Path $dist $name
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force (Join-Path $stage "build\spv"), (Join-Path $stage "tools"), (Join-Path $stage "scripts") | Out-Null

# Same layout as a source build, so the docs' commands and serve.py work as written.
Copy-Item (Join-Path $build "engine.exe"), (Join-Path $build "bench_*.exe") (Join-Path $stage "build")
Copy-Item (Join-Path $build "spv\*.spv") (Join-Path $stage "build\spv")
Copy-Item serve.py, compaction.py, LICENSE, README.md, SERVING.md, ARCHITECTURE.md, PERFORMANCE.md $stage
Copy-Item tools\*.py (Join-Path $stage "tools")
Copy-Item scripts\*.ps1 (Join-Path $stage "scripts")
Copy-Item -Recurse docs (Join-Path $stage "docs")
$commit = (git rev-parse --short HEAD)
"shifter-780m for Windows x64, built from commit $commit.`r`nStart with docs\windows.md (Quick start with the prebuilt package).`r`nLicensed under Apache-2.0, see LICENSE. Modified from https://github.com/busterwood/shifter-780m." |
  Set-Content (Join-Path $stage "PACKAGE.txt")

$zip = Join-Path $dist "$name.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $stage -DestinationPath $zip
"{0}  {1:N1} MiB" -f $zip, ((Get-Item $zip).Length / 1MB)
