@echo off
rem Builds the pytorch3d 0.7.9 wheel that "Setup Engine" installs, for RTX 20 to 50 series GPUs (sm_75 .. sm_120),
rem with CUDA 12.8 + torch 2.7.1 + Python 3.10.
rem Needs: Visual Studio 2022 (C++ workload), and a Python env with torch 2.7.1+cu128 and the conda-forge CUDA 12.8
rem compiler (conda install -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 ...).
rem   build_pytorch3d_wheel.bat [path\to\env]        (default: ..\engine\env)
rem Source: git clone https://github.com/facebookresearch/pytorch3d (commit 33824be), with the MSVC flags of
rem pytorch3d_msvc.patch applied to setup.py. Result: wheels\pytorch3d-0.7.9-cp310-cp310-win_amd64.whl
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set ENV=%~1
if "%ENV%"=="" set ENV=%~dp0..\engine\env
set CUDA_HOME=%ENV%\Library
set CUDA_PATH=%ENV%\Library
set PATH=%ENV%\Library\bin;%ENV%;%ENV%\Scripts;%PATH%
set DISTUTILS_USE_SDK=1
set FORCE_CUDA=1
set TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0;12.0
set MAX_JOBS=8
set NVCC_FLAGS=-allow-unsupported-compiler
rem conda's CUDA puts CCCL (cub/thrust/nv/target) under targets\x64
set CUB_HOME=%ENV%\Library\include\targets\x64
set INCLUDE=%ENV%\Library\include\targets\x64;%INCLUDE%
rem conda's CUDA puts cudart.lib in Library\lib (torch expects lib\x64)
set LIB=%ENV%\Library\lib;%LIB%
cd /d %~dp0pytorch3d
if exist build rmdir /s /q build
"%ENV%\python.exe" -m pip wheel --no-build-isolation --no-deps -w ..\wheels -v . > ..\pytorch3d_wheel.log 2>&1
echo BUILD_EXIT=%ERRORLEVEL%
