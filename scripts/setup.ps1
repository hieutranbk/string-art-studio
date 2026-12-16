# One-time setup on Windows (PowerShell):  .\scripts\setup.ps1
# Options:  .\scripts\setup.ps1 -Python "C:\Path\To\python.exe"   (use a specific interpreter)
#           .\scripts\setup.ps1 -Recreate                         (delete and rebuild .venv)
#           .\scripts\setup.ps1 -User                             (end user: UI extra only, no tests; used by run.bat)
param(
    [string]$Python = "",
    [switch]$Recreate,
    [switch]$User
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($CmdArgs -join ' ')" }
}

function Test-PythonExe([string]$Exe) {
    # True if $Exe runs and is CPython 3.11-3.13, 64-bit
    try {
        $out = & $Exe -c "import sys,struct;print(sys.version_info[0],sys.version_info[1],struct.calcsize('P')*8)" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $false }
        $maj, $min, $bits = ($out -split ' ')
        return ([int]$maj -eq 3 -and [int]$min -ge 11 -and [int]$min -le 13 -and [int]$bits -eq 64)
    } catch { return $false }
}

function Find-BasePython {
    if ($Python) {
        if (Test-PythonExe $Python) { return $Python }
        throw "The -Python interpreter '$Python' is not a working 64-bit Python 3.11-3.13."
    }
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.12", "3.13", "3.11") {
            try {
                $p = & py "-$v" -c "import sys;print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $p) { $candidates += $p.Trim() }
            } catch {}
        }
    }
    foreach ($name in "python3.12", "python") {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike "*WindowsApps*") { $candidates += $cmd.Source }
    }
    $candidates += Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python31[123]\python.exe", "C:\Program Files\Python31[123]\python.exe" -ErrorAction SilentlyContinue | ForEach-Object FullName
    foreach ($c in $candidates | Select-Object -Unique) {
        if (Test-PythonExe $c) { return $c }
    }
    throw @"
No working 64-bit Python 3.11-3.13 found.
Install Python 3.12 (64-bit) from https://www.python.org/downloads/windows/ (tick 'Add python.exe to PATH'),
or: winget install Python.Python.3.12
Then reopen the terminal and run this script again.
"@
}

Write-Host "== Machine: $env:PROCESSOR_ARCHITECTURE, PowerShell $($PSVersionTable.PSVersion)"
$base = Find-BasePython
Write-Host "== Base Python: $base"
& $base --version

$venvPy = ".\.venv\Scripts\python.exe"
if ((Test-Path ".venv") -and ($Recreate -or -not (Test-PythonExe $venvPy))) {
    Write-Host "== Existing .venv is broken or -Recreate given -> removing it"
    Remove-Item -Recurse -Force ".venv"
}
if (-not (Test-Path ".venv")) {
    Write-Host "== Creating .venv"
    Invoke-Checked $base @("-m", "venv", ".venv")
}
if (-not (Test-PythonExe $venvPy)) {
    throw ".venv was created but $venvPy still does not run. See docs/06-setup-windows.md section 8 (troubleshooting)."
}

Invoke-Checked $venvPy @("-m", "pip", "install", "--upgrade", "pip")
# ensure_env.py installs the package and writes the stamp run.bat checks on every start
if ($User) { Invoke-Checked $venvPy @("scripts\ensure_env.py", "--extras", "ui") } else { Invoke-Checked $venvPy @("scripts\ensure_env.py", "--extras", "dev,ui", "--force") }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not in PATH: using the copy bundled with imageio-ffmpeg. System ffmpeg (optional): winget install Gyan.FFmpeg"
}

if ($User) {
    Write-Host "== Setup done."
    exit 0
}
Invoke-Checked $venvPy @("-m", "pytest", "-q")
Write-Host "== Setup done. Activate with: .\.venv\Scripts\Activate.ps1"
