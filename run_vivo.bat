@echo off
rem Vivo VideoMocap from the command line - video to 3D body + finger motion
rem Usage: run_vivo.bat path\to\video.mp4 [extra options for pipeline\run_all.py]
rem Results: outputs\<video name>\  (<name>.fbx, <name>.bvh, overlay videos)
if "%~1"=="" (
  echo Usage: run_vivo.bat path\to\video.mp4 [--people 2] [--f_mm 24] [--start 10 --end 20] [--force wilor]
  exit /b 1
)
set PY=%~dp0engine\env\python.exe
if not exist "%PY%" (
  echo The engine is not set up yet: run "Setup Engine.bat" first.
  exit /b 1
)
set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
set PYTHONIOENCODING=utf-8
set PATH=%~dp0engine\env;%~dp0engine\env\Library\bin;%~dp0engine\env\Scripts;%PATH%
"%PY%" "%~dp0pipeline\run_all.py" --video "%~f1" %2 %3 %4 %5 %6 %7 %8 %9
