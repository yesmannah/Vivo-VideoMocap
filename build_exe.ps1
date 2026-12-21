# Builds "dist\Vivo VideoMocap\Vivo VideoMocap.exe" (the window program) and a desktop shortcut.
# The exe looks for the engine (this folder: GVHMR, WiLoR, pipeline\) in its parent folders, so keep dist\ here,
# or set "Engine Folder" in the program once.
# Usage:
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1            (build)
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1 -Shortcut  (build and put a shortcut on the desktop)
param([switch]$Shortcut)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    py -3.12 -m venv .venv
    & $py -m pip install --upgrade pip
}
& $py -m pip install -q -r requirements-app.txt pyinstaller
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $py tools\make_icon.py
& $py -m PyInstaller --noconfirm --clean VivoVideoMocap.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$exe = Join-Path $PSScriptRoot "dist\Vivo VideoMocap\Vivo VideoMocap.exe"
Write-Host "Built $exe"

# shortcut next to the project (and on the desktop with -Shortcut)
$shell = New-Object -ComObject WScript.Shell
$targets = @(Join-Path $PSScriptRoot "Vivo VideoMocap.lnk")
if ($Shortcut) { $targets += Join-Path ([Environment]::GetFolderPath("Desktop")) "Vivo VideoMocap.lnk" }
foreach ($t in $targets) {
    $link = $shell.CreateShortcut($t)
    $link.TargetPath = $exe
    $link.WorkingDirectory = Split-Path $exe
    $link.IconLocation = "$exe,0"
    $link.Description = "Vivo VideoMocap: video to 3D motion (body + fingers)"
    $link.Save()
    Write-Host "Shortcut: $t"
}
