# Vivo VideoMocap - engine setup.
# Puts everything the extraction needs next to the program, in this folder:
#   engine\conda   Miniforge (conda-forge), only used to make the environment below
#   engine\env     Python 3.10 + torch (CUDA 12.8) + the packages of GVHMR and WiLoR, ffmpeg
#   engine\blender portable Blender 3.6 LTS for the FBX export (skipped when Blender 3.6 is installed); the same
#                  Blender as the other Actorsmith Studio tools (Rigsmith AutoRig, Lissom, One Click Retarget)
#   GVHMR\, WiLoR\ the original sources of the two models (unchanged), with their downloaded weights
# The SMPL-X and MANO models need a free sign-up on their sites, so they are not downloaded here: put the zip files
# you downloaded (or the extracted files) into the "models" folder and run this again.
# Safe to run again: finished steps are skipped. Nothing is installed outside this folder.
#
#   powershell -ExecutionPolicy Bypass -File setup\install_engine.ps1 [-NoBlender]
param([switch]$NoBlender)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is very slow with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path $PSScriptRoot -Parent
$Engine = Join-Path $Root "engine"
$Conda = Join-Path $Engine "conda"
$Env = Join-Path $Engine "env"
$Py = Join-Path $Env "python.exe"
$Downloads = Join-Path $Engine "downloads"
$Models = Join-Path $Root "models"

$GVHMR_COMMIT = "ee960bb6e2ea2d381aa97f08e9b71ef320b624b1"
$WILOR_COMMIT = "fcb911312a38fa8badd30d9656a167485d61b8f9"
$RELEASE = "https://github.com/yesmannah/Vivo-VideoMocap/releases/download/engine-deps"
$PYTORCH3D_WHEEL = "pytorch3d-0.7.9-cp310-cp310-win_amd64.whl"
$BLENDER_ZIP = "blender-3.6.23-windows-x64.zip"

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Done($text) { Write-Host "   $text" -ForegroundColor Green }
function Warn($text) { Write-Host "   $text" -ForegroundColor Yellow }

function Get-File($url, $dest) {
    if (Test-Path $dest) { return }
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    Write-Host "   downloading $(Split-Path $dest -Leaf) ..."
    $part = "$dest.part"
    for ($try = 1; $try -le 3; $try++) {
        try {
            & curl.exe -L --fail --retry 3 --silent --show-error -o $part $url
            if ($LASTEXITCODE -eq 0) { Move-Item -Force $part $dest; return }
        } catch { }
        Start-Sleep -Seconds 3
    }
    throw "download failed: $url"
}

function Run($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $($arguments -join ' ')" }
}

function Expand-Source($zip, $dest, $top) {
    # GitHub source zips hold one folder "<repo>-<commit>": unpack it as $dest
    if (Test-Path (Join-Path $dest ".vivo_source")) { return }
    $tmp = Join-Path $Downloads "unzip_$top"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Expand-Archive -Path $zip -DestinationPath $tmp
    $inner = Get-ChildItem $tmp | Select-Object -First 1
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item -Recurse -Force (Join-Path $inner.FullName "*") $dest
    Remove-Item -Recurse -Force $tmp
    Set-Content (Join-Path $dest ".vivo_source") "$top"
}

Write-Host "Vivo VideoMocap engine setup" -ForegroundColor White
Write-Host "Folder: $Root"

# ---------------------------------------------------------------- 0. checks
if ($Root -match "\s" -or $Root -match "[^\x00-\x7F]") {
    Write-Host ""
    Write-Host "This folder's path has spaces or non-English letters:" -ForegroundColor Red
    Write-Host "  $Root" -ForegroundColor Red
    Write-Host "The AI tools do not work from such a path. Move the whole folder somewhere simple, for example" -ForegroundColor Red
    Write-Host "  C:\Vivo-VideoMocap   or   D:\Tools\Vivo-VideoMocap" -ForegroundColor Red
    Write-Host "and run Setup Engine again." -ForegroundColor Red
    exit 1
}
$gpu = $null
try { $gpu = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1) } catch { }
if ($gpu) { Done "GPU: $gpu" } else { Warn "No NVIDIA GPU found (nvidia-smi). The extraction needs an NVIDIA GPU with a recent driver." }
$free = (Get-PSDrive -Name $Root.Substring(0, 1)).Free / 1GB
if ($free -lt 20) { Warn ("Only {0:N0} GB free on this drive; the engine needs about 15 GB." -f $free) }

# ---------------------------------------------------------------- 1. Miniforge + environment
Step "1/6  Python environment (engine\env)"
if (-not (Test-Path $Py)) {
    $condaExe = Join-Path $Conda "Scripts\conda.exe"
    if (-not (Test-Path $condaExe)) {
        $installer = Join-Path $Downloads "Miniforge3-Windows-x86_64.exe"
        Get-File "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe" $installer
        Write-Host "   installing Miniforge into engine\conda ..."
        $p = Start-Process -FilePath $installer -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/NoRegistry=1", "/NoShortcuts=1", "/S", "/D=$Conda" -Wait -PassThru
        if (-not (Test-Path $condaExe)) { throw "Miniforge install failed (exit $($p.ExitCode))" }
    }
    Write-Host "   creating the environment (Python 3.10, ffmpeg) ..."
    Run $condaExe @("create", "-y", "-p", $Env, "-c", "conda-forge", "--override-channels", "python=3.10", "ffmpeg=*=gpl*", "pip")
}
Done "Python: $Py"
$env:PATH = "$Env;$Env\Library\bin;$Env\Scripts;$env:PATH"
$env:PYTHONNOUSERSITE = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

# ---------------------------------------------------------------- 2. packages
Step "2/6  Packages (torch with CUDA, GVHMR / WiLoR requirements) - a few GB, takes a while"
$marker = Join-Path $Env "vivo_packages_ok.txt"
if (-not (Test-Path $marker)) {
    Run $Py @("-m", "pip", "install", "torch==2.7.1", "torchvision==0.22.1", "--index-url", "https://download.pytorch.org/whl/cu128")
    Run $Py @("-m", "pip", "install", "-r", (Join-Path $PSScriptRoot "requirements-engine.txt"))
    # chumpy (needed to read the SMPL / MANO pickles) imports pip in its setup.py: build it without isolation
    Run $Py @("-m", "pip", "install", "--no-build-isolation", "--no-deps", "chumpy @ https://github.com/mattloper/chumpy/archive/580566eafc9ac68b2614b64d6f7aaa84eebb70da.zip")
    $wheel = Join-Path $Downloads $PYTORCH3D_WHEEL
    Get-File "$RELEASE/$PYTORCH3D_WHEEL" $wheel
    Run $Py @("-m", "pip", "install", "--no-deps", $wheel)
    Set-Content $marker "ok"
}
Run $Py @("-c", "import torch; print('   torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())")

# ---------------------------------------------------------------- 3. model sources
Step "3/6  GVHMR and WiLoR sources (original, from GitHub)"
$gz = Join-Path $Downloads "GVHMR-$GVHMR_COMMIT.zip"
Get-File "https://github.com/zju3dv/GVHMR/archive/$GVHMR_COMMIT.zip" $gz
Expand-Source $gz (Join-Path $Root "GVHMR") "GVHMR $GVHMR_COMMIT"
$wz = Join-Path $Downloads "WiLoR-$WILOR_COMMIT.zip"
Get-File "https://github.com/rolpotamias/WiLoR/archive/$WILOR_COMMIT.zip" $wz
Expand-Source $wz (Join-Path $Root "WiLoR") "WiLoR $WILOR_COMMIT"
$gvhmrInstalled = Join-Path $Env "vivo_gvhmr_ok.txt"
if (-not (Test-Path $gvhmrInstalled)) {
    Run $Py @("-m", "pip", "install", "--no-deps", "-e", (Join-Path $Root "GVHMR"))
    Set-Content $gvhmrInstalled "ok"
}
Done "GVHMR\ and WiLoR\ ready"

# ---------------------------------------------------------------- 4. weights
Step "4/6  Model weights (GVHMR release files, WiLoR from Hugging Face)"
$ck = Join-Path $Root "GVHMR\inputs\checkpoints"
# GVHMR's own Google Drive first; Drive often refuses popular files for a day ("too many users"), so then the same
# files from a Hugging Face copy. Every file is checked against the SHA-256 of the official release.
$mirror = "https://huggingface.co/camenduru/GVHMR/resolve/main"
$weights = @(
    @("gvhmr\gvhmr_siga24_release.ckpt", "1c9iCeKFN4Kr6cMPJ9Ss6Jdc3SZFnO5NP", "4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91"),
    @("hmr2\epoch=10-step=25000.ckpt", "1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc", "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e"),
    @("vitpose\vitpose-h-multi-coco.pth", "1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5", "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc")
)
foreach ($w in $weights) {
    $dest = Join-Path $ck $w[0]
    if (Test-Path $dest) { continue }
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    $part = "$dest.part"
    Write-Host "   downloading $($w[0]) ..."
    $ErrorActionPreference = "Continue"
    & $Py -m gdown --quiet -O $part $w[1] 2>$null
    $ErrorActionPreference = "Stop"
    if (-not (Test-Path $part) -or (Get-FileHash $part -Algorithm SHA256).Hash -ne $w[2].ToUpper()) {
        if (Test-Path $part) { Remove-Item -Force $part }
        Write-Host "   (Google Drive refused it; using the Hugging Face copy)"
        & curl.exe -L --fail --retry 3 --silent --show-error -o $part "$mirror/$($w[0].Replace('\', '/'))"
    }
    if (-not (Test-Path $part) -or (Get-FileHash $part -Algorithm SHA256).Hash -ne $w[2].ToUpper()) {
        throw "could not download $($w[0]) (or it is not the official file). Try again later."
    }
    Move-Item -Force $part $dest
}
Get-File "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt" (Join-Path $ck "yolo\yolov8x.pt")
$hf = "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models"
Get-File "$hf/detector.pt" (Join-Path $Root "WiLoR\pretrained_models\detector.pt")
Get-File "$hf/wilor_final.ckpt" (Join-Path $Root "WiLoR\pretrained_models\wilor_final.ckpt")
Done "weights ready"

# ---------------------------------------------------------------- 5. SMPL-X and MANO (your own download)
Step "5/6  SMPL-X and MANO body / hand models (from the models folder)"
New-Item -ItemType Directory -Force $Models | Out-Null
$smplxDir = Join-Path $ck "body_models\smplx"
$manoDir = Join-Path $Root "WiLoR\mano_data"
New-Item -ItemType Directory -Force $smplxDir | Out-Null
# loose files first, then anything inside zip files in the models folder
$wanted = @{ "SMPLX_NEUTRAL.npz" = $smplxDir; "SMPLX_MALE.npz" = $smplxDir; "SMPLX_FEMALE.npz" = $smplxDir;
             "MANO_RIGHT.pkl" = $manoDir; "MANO_LEFT.pkl" = $manoDir }
Get-ChildItem $Models -Recurse -File | Where-Object { $wanted.ContainsKey($_.Name) } | ForEach-Object {
    $dest = Join-Path $wanted[$_.Name] $_.Name
    if (-not (Test-Path $dest)) { Copy-Item $_.FullName $dest; Write-Host "   copied $($_.Name)" }
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
Get-ChildItem $Models -Recurse -File -Filter *.zip | ForEach-Object {
    $zip = [IO.Compression.ZipFile]::OpenRead($_.FullName)
    try {
        foreach ($entry in $zip.Entries) {
            if ($wanted.ContainsKey($entry.Name)) {
                $dest = Join-Path $wanted[$entry.Name] $entry.Name
                if (-not (Test-Path $dest)) {
                    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest)
                    Write-Host "   unpacked $($entry.Name) from $($_.Name)"
                }
            }
        }
    } finally { $zip.Dispose() }
}
$missing = @()
if (-not (Test-Path (Join-Path $smplxDir "SMPLX_NEUTRAL.npz"))) { $missing += "SMPL-X" }
if (-not (Test-Path (Join-Path $manoDir "MANO_RIGHT.pkl"))) { $missing += "MANO" }
if ($missing.Count -eq 0) { Done "SMPL-X and MANO ready" }

# ---------------------------------------------------------------- 6. Blender (FBX export)
Step "6/6  Blender for the FBX export"
$installedBlender = Get-ChildItem "C:\Program Files\Blender Foundation\Blender 3.6" -Filter blender.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if ($env:BLENDER_EXE -and (Test-Path $env:BLENDER_EXE)) { $installedBlender = Get-Item $env:BLENDER_EXE }  # e.g. the one of Actorsmith Studio
$portable = Get-ChildItem (Join-Path $Engine "blender") -Recurse -Filter blender.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if ($portable) { Done "portable Blender: $($portable.FullName)" }
elseif ($installedBlender) { Done "installed Blender: $($installedBlender.FullName)" }
elseif ($NoBlender) { Warn "skipped (-NoBlender): BVH files are written, FBX files are not." }
else {
    $bz = Join-Path $Downloads $BLENDER_ZIP
    Get-File "https://download.blender.org/release/Blender3.6/$BLENDER_ZIP" $bz
    Write-Host "   unpacking Blender ..."
    Expand-Archive -Path $bz -DestinationPath (Join-Path $Engine "blender")
    Done "portable Blender in engine\blender"
}

# ---------------------------------------------------------------- done
Write-Host ""
if ($missing.Count -gt 0) {
    Write-Host "Almost done. Still needed: $($missing -join ' and ')" -ForegroundColor Yellow
    Write-Host "These models are free but need a sign-up on their sites (their license does not allow sharing them):"
    if ($missing -contains "SMPL-X") { Write-Host "  SMPL-X: https://smpl-x.is.tue.mpg.de  ->  Download  ->  'Download SMPL-X v1.1 (NPZ+PKL, 830 MB)'" }
    if ($missing -contains "MANO")   { Write-Host "  MANO:   https://mano.is.tue.mpg.de    ->  Download  ->  'Models & Code' (mano_v1_2.zip)" }
    Write-Host "Put the downloaded zip files in this folder, then run Setup Engine again:"
    Write-Host "  $Models"
    Start-Process explorer.exe $Models
    exit 2
}
Write-Host "Engine ready. Start 'Vivo VideoMocap.exe'." -ForegroundColor Green
exit 0
