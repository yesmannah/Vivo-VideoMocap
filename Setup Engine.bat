@echo off
rem Sets up the AI engine of Vivo VideoMocap in this folder (about 15 GB, run once; safe to run again).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install_engine.ps1" %*
echo.
pause
