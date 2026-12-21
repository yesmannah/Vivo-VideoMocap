# -*- mode: python ; coding: utf-8 -*-
# The window program only (PySide6 + OpenGL + OpenCV). The AI engine (GVHMR, WiLoR, torch) is set up next to it by
# "Setup Engine.bat" (engine\env); the program finds it on its own or asks for it.

a = Analysis(
    ['run.py'],
    pathex=[],
    binaries=[],
    datas=[('vivo_mocap/assets', 'vivo_mocap/assets')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'pytest', 'torch', 'scipy', 'matplotlib', 'pandas', 'IPython'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Vivo VideoMocap',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon='vivo_mocap/assets/icon.ico',
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='Vivo VideoMocap',
)
