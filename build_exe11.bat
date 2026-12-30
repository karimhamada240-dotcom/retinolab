@echo off
setlocal
cd /d "%~dp0"
title Building RetinoLab

if not exist RetinoLab.py (
  echo Put this file inside the RetinoLab folder, next to RetinoLab.py, then run it again.
  pause & exit /b 1
)

where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer is required. Install it from python.org and tick "Add Python to PATH".
  pause & exit /b 1
)

echo [1/3] Preparing a clean build environment (first time only takes a few minutes)...
if not exist .buildenv\Scripts\python.exe %PY% -m venv .buildenv
.buildenv\Scripts\python.exe -m pip install --upgrade pip -q
.buildenv\Scripts\python.exe -m pip install opencv-python numpy Pillow customtkinter pyinstaller -q
if errorlevel 1 ( echo Could not install the packages. Check your internet connection. & pause & exit /b 1 )

echo [2/3] Building RetinoLab (folder mode = opens fast)...
.buildenv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onedir --windowed --name RetinoLab --icon assets\app.ico --collect-all customtkinter --hidden-import PIL._tkinter_finder --exclude-module scipy --exclude-module matplotlib --exclude-module pandas --exclude-module IPython --exclude-module pytest RetinoLab.py
if errorlevel 1 ( echo Build failed. & pause & exit /b 1 )

echo [3/3] Creating a Desktop shortcut...
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\RetinoLab.lnk'); $s.TargetPath='%~dp0dist\RetinoLab\RetinoLab.exe'; $s.WorkingDirectory='%~dp0dist\RetinoLab'; $s.Save()"

echo.
echo Done!  Program folder:  dist\RetinoLab   (run RetinoLab.exe inside it, or use the Desktop shortcut)
echo To use it on another PC, copy the whole  dist\RetinoLab  folder.
start "" "dist\RetinoLab\RetinoLab.exe"
pause
