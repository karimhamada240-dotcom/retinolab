@echo off
REM Builds RetinoLab.exe  (needs Python 3.10+ installed with "Add to PATH")
cd /d "%~dp0"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --clean --onefile --windowed --name RetinoLab --icon assets\app.ico --collect-all customtkinter --hidden-import PIL._tkinter_finder RetinoLab.py
echo.
echo Done. Your program is in the "dist" folder:  dist\RetinoLab.exe
pause
