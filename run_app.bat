@echo off
rem Starts Vivo VideoMocap with the Python environment in .venv (the window program; the AI engine runs in the mocap conda env).
"%~dp0.venv\Scripts\pythonw.exe" "%~dp0run.py" %*
