# Builds the release zip: the window program plus the engine scripts and the setup, without any model or weight.
#   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1 [-SkipBuild]
# Result: release\Vivo-VideoMocap-<version>-win64.zip, holding one folder "Vivo-VideoMocap".
param([switch]$SkipBuild)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

$version = (Select-String -Path vivo_mocap\__init__.py -Pattern '__version__ = "(.+)"').Matches[0].Groups[1].Value
if (-not $SkipBuild) { & powershell -ExecutionPolicy Bypass -File build_exe.ps1; if ($LASTEXITCODE -ne 0) { throw "build failed" } }

$out = Join-Path $Root "release"
$stage = Join-Path $out "Vivo-VideoMocap"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

Copy-Item -Recurse "dist\Vivo VideoMocap\*" $stage
New-Item -ItemType Directory -Force "$stage\pipeline", "$stage\setup", "$stage\models" | Out-Null
Copy-Item pipeline\*.py "$stage\pipeline"
Copy-Item setup\install_engine.ps1, setup\requirements-engine.txt "$stage\setup"
Copy-Item "Setup Engine.bat", run_vivo.bat, README.md, README.ko.md, LICENSE, THIRD_PARTY.md $stage
Copy-Item setup\models_README.txt "$stage\models\README.txt"

$zip = Join-Path $out "Vivo-VideoMocap-$version-win64.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal
"{0}  ({1:N0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
